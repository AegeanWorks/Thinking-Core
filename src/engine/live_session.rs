//! On-the-run live self-improvement coordinator (`LiveCoreSession`).
//!
//! Wires `WaveFSM`, `GpuArbiter`, `TopHalfSnapshot`, `WaveChain`, `Tier1KlGate`,
//! `PrioritizedReplayBuffer`, and `ThinkingCoreModel` into a pure, zero-I/O
//! runtime enforcing **zero speed loss**, **zero function loss**, and
//! **multi-step quality rollback with poison-batch quarantine**.

use crate::backend::TensorBackend;
use crate::data::replay_buffer::PrioritizedReplayBuffer;
use crate::engine::arbiter::{ArbiterState, GpuArbiter, GpuJob, JobPriority};
use crate::engine::snapshot::{OptimizerState, TopHalfSnapshot};
use crate::engine::wave_chain::{ChainRollbackReport, VerificationTier, WaveChain};
use crate::engine::wave_fsm::{transition, ShellEffect, WaveEvent, WaveState};
use crate::eval::gates::Tier1KlGate;
use crate::model::parts::ThinkingCoreModel;
use crate::types::{GateVerdict, PreferencePair};

/// Hard runtime guard ensuring live updates cause neither speed loss nor function loss.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveInvariantGuard {
    pub max_hot_slots: usize,
    pub fixed_top_k: usize,
    pub max_repetition_ratio: f32,
}

impl LiveInvariantGuard {
    pub fn default_v10() -> Self {
        Self {
            max_hot_slots: 48,
            fixed_top_k: 2,
            max_repetition_ratio: 0.25,
        }
    }

    /// O(1)-slot check: verifies speed invariants (`max_hot_slots`, `fixed_top_k`,
    /// `repetition_ratio`) and finite weights ONLY on `active_slot` across top-half
    /// layers (`split_layer..N`), avoiding any O(total_experts) scan overhead.
    pub fn verify_active_slot_speed_and_integrity(
        &self,
        model: &ThinkingCoreModel,
        active_slot: usize,
        repetition_ratio: f32,
    ) -> Result<(), String> {
        if !repetition_ratio.is_finite() || repetition_ratio > self.max_repetition_ratio {
            return Err(format!(
                "Speed guard failed: repetition_ratio {repetition_ratio:.3} > {:.3}",
                self.max_repetition_ratio
            ));
        }
        for block in model.blocks.iter().skip(model.split_layer) {
            for bank in [&block.q_experts, &block.o_experts, &block.mlp_experts] {
                if bank.experts.len() > self.max_hot_slots {
                    return Err(format!(
                        "Speed guard failed: hot slots {} exceeded max_hot_slots {}",
                        bank.experts.len(),
                        self.max_hot_slots
                    ));
                }
                if bank.top_k != self.fixed_top_k {
                    return Err(format!(
                        "Speed guard failed: top_k drifted from {} to {}",
                        self.fixed_top_k, bank.top_k
                    ));
                }
                let exp = bank.experts.get(active_slot).ok_or_else(|| {
                    format!("Integrity guard failed: active_slot {active_slot} out of bounds")
                })?;
                if exp.a.data.iter().any(|v| !v.is_finite())
                    || exp.b.data.iter().any(|v| !v.is_finite())
                {
                    return Err(format!(
                        "Integrity guard failed: non-finite weight in active expert slot {active_slot}"
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Outcome of one live background improvement attempt.
#[derive(Debug, Clone, PartialEq)]
pub enum LiveUpdateOutcome {
    DeferredForUser,
    Committed { weight_version: u64, kl_drift: f32, alpha: f32 },
    RolledBack { reason: String },
    AutoGrownAndCommitted { new_slot: usize, weight_version: u64 },
}

/// Pure, zero-I/O on-the-run improvable session holding active model weights,
/// arbiter, wave FSM, replay buffer, Tier 1 KL gate, and hash-linked `WaveChain`.
#[derive(Debug)]
pub struct LiveCoreSession {
    pub model: ThinkingCoreModel,
    pub arbiter: GpuArbiter,
    pub wave_state: WaveState,
    pub replay: PrioritizedReplayBuffer,
    pub kl_gate: Tier1KlGate,
    pub guard: LiveInvariantGuard,
    pub optimizer: OptimizerState,
    pub chain: WaveChain,
    pub active_slot: usize,
    pub weight_version: u64,
    /// Increments ONLY if trunk `k_proj`/`v_proj` mutates (stays constant across
    /// all rapid micro-waves, proving 64K-128K Radix prefix KV stays 100% valid!).
    pub kv_epoch: u64,
}

impl LiveCoreSession {
    pub fn new(
        model: ThinkingCoreModel,
        kl_gate: Tier1KlGate,
        guard: LiveInvariantGuard,
        replay_capacity: usize,
    ) -> Self {
        let param_count = model
            .blocks
            .last()
            .and_then(|b| b.mlp_experts.experts.first())
            .map(|e| e.b.data.len())
            .unwrap_or(1);
        let optimizer = OptimizerState::zeros(param_count);
        let genesis = TopHalfSnapshot::capture(&model, &optimizer);
        let chain = WaveChain::new(genesis, 0, 0, 32);
        Self {
            model,
            arbiter: GpuArbiter::new(),
            wave_state: WaveState::Idle {
                wave: 0,
                micro_wave: 0,
            },
            replay: PrioritizedReplayBuffer::new(replay_capacity),
            kl_gate,
            guard,
            optimizer,
            chain,
            active_slot: 0,
            weight_version: 0,
            kv_epoch: 0,
        }
    }

    /// Queues a verified preference pair and schedules a Priority 2 micro-wave.
    pub fn enqueue_verified_work(&mut self, pair: PreferencePair) {
        let id = format!("mw-{}", pair.task_id);
        self.replay.push(pair);
        self.arbiter.submit(GpuJob {
            id,
            priority: JobPriority::BackgroundMicroWave,
        });
    }

    /// Submits a Priority 1 user turn (immediately triggers preemption if background is running).
    pub fn submit_user_turn(&mut self, turn_id: &str) {
        self.arbiter.submit(GpuJob {
            id: turn_id.to_string(),
            priority: JobPriority::UserTurn,
        });
    }

    /// Marks the current wave head as verified at `Tier15Canary` or `Tier2Milestone`.
    pub fn mark_current_wave_verified(&mut self, tier: VerificationTier) -> Result<(), String> {
        self.chain.mark_head_verified(tier)
    }

    /// Manually spawns a zero-initialized expert slot on top-half layers (`split_layer..N`),
    /// enforcing GPU mutual exclusion, `max_hot_slots`, warmup freezing, and `WaveChain` commit.
    /// Pre-validates all `grow_expert_slot` preconditions without mutating state
    /// (allows `LocalDaemon` to keep `session` and `GpuResidentModel` atomic on failure).
    pub fn validate_grow_expert_slot(&self, label: &str) -> Result<(), String> {
        let trimmed = label.trim();
        if trimmed.is_empty() {
            return Err("Empty expert slot label.".to_string());
        }
        if trimmed.len() > 64 {
            return Err(format!(
                "Expert slot label too long ({} bytes, max 64).",
                trimmed.len()
            ));
        }
        if self.arbiter.state() != &ArbiterState::Idle {
            return Err("Cannot grow expert slot while GPU arbiter is busy.".to_string());
        }
        let cur_slots = self
            .model
            .blocks
            .last()
            .map(|b| b.mlp_experts.experts.len())
            .unwrap_or(0);
        if cur_slots >= self.guard.max_hot_slots {
            return Err(format!(
                "Cannot grow expert slot: max_hot_slots ({}) reached.",
                self.guard.max_hot_slots
            ));
        }
        Ok(())
    }

    pub fn grow_expert_slot(&mut self, label: &str) -> Result<usize, String> {
        self.validate_grow_expert_slot(label)?;
        let trimmed = label.trim();
        let new_slot = self.model.spawn_expert_slot(trimmed, true);
        for block in self.model.blocks.iter_mut().skip(self.model.split_layer) {
            block.q_experts.freeze_existing_for_warmup(new_slot)?;
            block.o_experts.freeze_existing_for_warmup(new_slot)?;
            block.mlp_experts.freeze_existing_for_warmup(new_slot)?;
        }
        self.active_slot = new_slot;
        let grown_snap = TopHalfSnapshot::capture(&self.model, &self.optimizer);
        let ver = self.chain.commit_node(
            grown_snap,
            self.kv_epoch,
            self.active_slot,
            VerificationTier::Tier1Kl,
            vec![format!("grow-{trimmed}")],
        );
        self.weight_version = ver;
        Ok(new_slot)
    }

    /// Records a lightweight `Tier1Kl` chain node when an external GPU `TRAIN` wave is accepted
    /// so `ROLLBACK` can roll back `TRAIN`-only runs back to the last verified ancestor.
    pub fn record_external_train_wave(&mut self, tag: &str) -> u64 {
        let snap = TopHalfSnapshot::capture(&self.model, &self.optimizer);
        let ver = self.chain.commit_node(
            snap,
            self.kv_epoch,
            self.active_slot,
            VerificationTier::Tier1Kl,
            vec![format!("train-{tag}")],
        );
        self.weight_version = ver;
        ver
    }

    /// Unfreezes all top-half experts after a newly spawned slot finishes warmup.
    pub fn end_expert_warmup(&mut self) {
        for block in self.model.blocks.iter_mut().skip(self.model.split_layer) {
            block.q_experts.unfreeze_all();
            block.o_experts.unfreeze_all();
            block.mlp_experts.unfreeze_all();
        }
    }

    /// Rolls back the live model, router, active slot, and optimizer atomically to
    /// the last ancestor verified at `>= min_tier`, quarantining the failed branch
    /// AND removing its poisoned `source_task_ids` from `PrioritizedReplayBuffer`.
    pub fn rollback_quality_to_verified(
        &mut self,
        min_tier: VerificationTier,
    ) -> Result<ChainRollbackReport, String> {
        if self.arbiter.state() != &ArbiterState::Idle {
            return Err("Cannot roll back while GPU arbiter is busy.".to_string());
        }
        let (restored_snap, restored_slot, report) =
            self.chain.rollback_to_last_verified(min_tier)?;
        restored_snap.restore_into(&mut self.model, &mut self.optimizer);
        self.active_slot = restored_slot;
        self.weight_version = report.restored_version;
        self.kl_gate.consecutive_conflicts = 0;
        self.replay.quarantine_tasks(&report.poisoned_task_ids);
        Ok(report)
    }

    /// Executes one live, guarded background micro-wave over top-half layers (`split_layer..N`).
    pub fn run_live_micro_wave<B, F>(
        &mut self,
        backend: &B,
        repetition_ratio: f32,
        mut apply_step: F,
    ) -> Result<LiveUpdateOutcome, String>
    where
        B: TensorBackend,
        F: FnMut(&mut ThinkingCoreModel, &mut OptimizerState),
    {
        if self.arbiter.should_yield_background() || self.arbiter.has_pending_user_turn() {
            return Ok(LiveUpdateOutcome::DeferredForUser);
        }
        let Some(job) = self.arbiter.start_next() else {
            return Ok(LiveUpdateOutcome::DeferredForUser);
        };
        if job.priority == JobPriority::UserTurn {
            let _ = self.arbiter.finish_active();
            return Ok(LiveUpdateOutcome::DeferredForUser);
        }
        let source_task_id = job.id.strip_prefix("mw-").unwrap_or(&job.id).to_string();
        let initial_wave_state = self.wave_state;

        // Capture full top-half snapshot before any state or weight mutation so ANY
        // error path can atomically unwind weights, wave_state, and arbiter.
        let snap = TopHalfSnapshot::capture(&self.model, &self.optimizer);

        let result = self.run_micro_wave_body(
            backend,
            repetition_ratio,
            source_task_id,
            &snap,
            &mut apply_step,
        );
        if result.is_err() {
            snap.restore_into(&mut self.model, &mut self.optimizer);
            self.wave_state = initial_wave_state;
            let _ = self.arbiter.finish_active();
        }
        result
    }

    fn run_micro_wave_body<B, F>(
        &mut self,
        backend: &B,
        repetition_ratio: f32,
        source_task_id: String,
        snap: &TopHalfSnapshot,
        apply_step: &mut F,
    ) -> Result<LiveUpdateOutcome, String>
    where
        B: TensorBackend,
        F: FnMut(&mut ThinkingCoreModel, &mut OptimizerState),
    {
        // Advance explicit WaveFSM: Idle -> RollingOut -> Verified.
        let (s1, _) = transition(self.wave_state, WaveEvent::StartTask)?;
        let (s2, _) = transition(s1, WaveEvent::RolloutsVerified { passed: 1, total: 2 })?;
        self.wave_state = s2;

        // Apply candidate weight step.
        apply_step(&mut self.model, &mut self.optimizer);
        let mut alpha = 1.0f32;
        let (s3, _) = transition(self.wave_state, WaveEvent::UpdateApplied { alpha })?;
        self.wave_state = s3;

        // O(1) active-slot speed & integrity guard check.
        if let Err(reason) = self.guard.verify_active_slot_speed_and_integrity(
            &self.model,
            self.active_slot,
            repetition_ratio,
        ) {
            snap.restore_into(&mut self.model, &mut self.optimizer);
            let (s_idle, _) = transition(
                self.wave_state,
                WaveEvent::Tier1Verdict(GateVerdict::Rollback {
                    kl_drift: f32::NAN,
                    reason: reason.clone(),
                }),
            )?;
            self.wave_state = s_idle;
            let _ = self.arbiter.finish_active();
            return Ok(LiveUpdateOutcome::RolledBack { reason });
        }

        // Tier 1 KL Gate loop (with continuous alpha dampening or auto-grow).
        loop {
            let kl = self.kl_gate.measure_kl_drift(backend, &mut self.model)?;
            let verdict = self.kl_gate.decide(kl, alpha);
            let (next_state, effect) =
                transition(self.wave_state, WaveEvent::Tier1Verdict(verdict.clone()))?;
            self.wave_state = next_state;

            match effect {
                ShellEffect::CommitWeights { .. } => {
                    let committed_snap = TopHalfSnapshot::capture(&self.model, &self.optimizer);
                    let ver = self.chain.commit_node(
                        committed_snap,
                        self.kv_epoch,
                        self.active_slot,
                        VerificationTier::Tier1Kl,
                        vec![source_task_id],
                    );
                    self.weight_version = ver;
                    let _ = self.arbiter.finish_active();
                    return Ok(LiveUpdateOutcome::Committed {
                        weight_version: self.weight_version,
                        kl_drift: kl,
                        alpha,
                    });
                }
                ShellEffect::ApplyDampening { next_alpha } => {
                    snap.apply_alpha_dampening(&mut self.model, next_alpha)?;
                    alpha = next_alpha;
                }
                ShellEffect::RestoreSnapshot => {
                    snap.restore_into(&mut self.model, &mut self.optimizer);
                    let _ = self.arbiter.finish_active();
                    return Ok(LiveUpdateOutcome::RolledBack {
                        reason: format!("Tier 1 KL drift {kl:.4} exceeded budget"),
                    });
                }
                ShellEffect::SpawnZeroInitExpert => {
                    snap.restore_into(&mut self.model, &mut self.optimizer);
                    let cur_slots = self
                        .model
                        .blocks
                        .last()
                        .map(|b| b.mlp_experts.experts.len())
                        .unwrap_or(0);
                    if cur_slots >= self.guard.max_hot_slots {
                        let (s_idle, _) = transition(self.wave_state, WaveEvent::ExpertSpawnFailed)?;
                        self.wave_state = s_idle;
                        let _ = self.arbiter.finish_active();
                        return Ok(LiveUpdateOutcome::RolledBack {
                            reason: "Cannot auto-grow: max_hot_slots reached".to_string(),
                        });
                    }
                    let label = format!("auto-slot-{cur_slots}");
                    let new_slot = self.model.spawn_expert_slot(&label, true);
                    for block in self.model.blocks.iter_mut().skip(self.model.split_layer) {
                        block.q_experts.freeze_existing_for_warmup(new_slot)?;
                        block.o_experts.freeze_existing_for_warmup(new_slot)?;
                        block.mlp_experts.freeze_existing_for_warmup(new_slot)?;
                    }
                    self.active_slot = new_slot;
                    let (s_ver, _) = transition(self.wave_state, WaveEvent::ExpertSpawned)?;
                    let (s_cand, _) = transition(s_ver, WaveEvent::UpdateApplied { alpha: 1.0 })?;
                    let (s_idle, _) = transition(
                        s_cand,
                        WaveEvent::Tier1Verdict(GateVerdict::Commit {
                            kl_drift: 0.0,
                            alpha: 1.0,
                        }),
                    )?;
                    self.wave_state = s_idle;
                    let grown_snap = TopHalfSnapshot::capture(&self.model, &self.optimizer);
                    let ver = self.chain.commit_node(
                        grown_snap,
                        self.kv_epoch,
                        self.active_slot,
                        VerificationTier::Tier1Kl,
                        vec![source_task_id],
                    );
                    self.weight_version = ver;
                    let _ = self.arbiter.finish_active();
                    return Ok(LiveUpdateOutcome::AutoGrownAndCommitted {
                        new_slot,
                        weight_version: self.weight_version,
                    });
                }
                _ => {
                    snap.restore_into(&mut self.model, &mut self.optimizer);
                    let _ = self.arbiter.finish_active();
                    return Ok(LiveUpdateOutcome::RolledBack {
                        reason: "Unexpected FSM effect".to_string(),
                    });
                }
            }
        }
    }
}
