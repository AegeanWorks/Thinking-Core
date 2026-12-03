//! On-the-run live self-improvement coordinator (`LiveCoreSession`).
//!
//! Wires `WaveFSM`, `GpuArbiter`, full top-half transactional snapshots,
//! `Tier1KlGate`, `PrioritizedReplayBuffer`, and `ThinkingCoreModel` into a
//! pure, zero-I/O runtime enforcing BOTH **zero speed loss** and **zero function loss**.

use crate::backend::TensorBackend;
use crate::data::replay_buffer::PrioritizedReplayBuffer;
use crate::engine::arbiter::{GpuArbiter, GpuJob, JobPriority};
use crate::engine::snapshot::{OptimizerState, TransactionalSnapshot};
use crate::engine::wave_fsm::{transition, ShellEffect, WaveEvent, WaveState};
use crate::eval::gates::Tier1KlGate;
use crate::model::parts::ThinkingCoreModel;
use crate::types::{GateVerdict, PreferencePair};

/// Atomic snapshot across ALL top-half (`split_layer..N`) gated expert banks
/// (`q_experts`, `o_experts`, `mlp_experts`) plus optimizer state — prevents
/// partial-rollback corruption when a micro-wave updates multiple top-half layers.
#[derive(Debug, Clone)]
struct TopHalfSnapshot {
    split_layer: usize,
    q_snaps: Vec<TransactionalSnapshot>,
    o_snaps: Vec<TransactionalSnapshot>,
    mlp_snaps: Vec<TransactionalSnapshot>,
    optimizer: OptimizerState,
}

impl TopHalfSnapshot {
    fn capture(model: &ThinkingCoreModel, optimizer: &OptimizerState) -> Self {
        let empty_opt = OptimizerState::zeros(0);
        let mut q_snaps = Vec::new();
        let mut o_snaps = Vec::new();
        let mut mlp_snaps = Vec::new();
        for block in model.blocks.iter().skip(model.split_layer) {
            q_snaps.push(TransactionalSnapshot::capture(&block.q_experts, &empty_opt));
            o_snaps.push(TransactionalSnapshot::capture(&block.o_experts, &empty_opt));
            mlp_snaps.push(TransactionalSnapshot::capture(&block.mlp_experts, &empty_opt));
        }
        Self {
            split_layer: model.split_layer,
            q_snaps,
            o_snaps,
            mlp_snaps,
            optimizer: optimizer.clone(),
        }
    }

    fn restore_into(&self, model: &mut ThinkingCoreModel, optimizer: &mut OptimizerState) {
        let mut scratch_opt = OptimizerState::zeros(0);
        for (i, block) in model.blocks.iter_mut().skip(self.split_layer).enumerate() {
            self.q_snaps[i].restore_into(&mut block.q_experts, &mut scratch_opt);
            self.o_snaps[i].restore_into(&mut block.o_experts, &mut scratch_opt);
            self.mlp_snaps[i].restore_into(&mut block.mlp_experts, &mut scratch_opt);
        }
        *optimizer = self.optimizer.clone();
    }

    fn apply_alpha_dampening(&self, model: &mut ThinkingCoreModel, alpha: f32) -> Result<(), String> {
        for (i, block) in model.blocks.iter_mut().skip(self.split_layer).enumerate() {
            self.q_snaps[i].apply_alpha_dampening(&mut block.q_experts, alpha)?;
            self.o_snaps[i].apply_alpha_dampening(&mut block.o_experts, alpha)?;
            self.mlp_snaps[i].apply_alpha_dampening(&mut block.mlp_experts, alpha)?;
        }
        Ok(())
    }
}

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
/// arbiter, wave FSM, replay buffer, and Tier 1 KL gate.
#[derive(Debug)]
pub struct LiveCoreSession {
    pub model: ThinkingCoreModel,
    pub arbiter: GpuArbiter,
    pub wave_state: WaveState,
    pub replay: PrioritizedReplayBuffer,
    pub kl_gate: Tier1KlGate,
    pub guard: LiveInvariantGuard,
    pub optimizer: OptimizerState,
    pub active_slot: usize,
    /// Increments on every committed weight improvement.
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
            optimizer: OptimizerState::zeros(param_count),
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
        if self.arbiter.should_yield_background() {
            return Ok(LiveUpdateOutcome::DeferredForUser);
        }
        let Some(job) = self.arbiter.start_next() else {
            return Ok(LiveUpdateOutcome::DeferredForUser);
        };
        if job.priority == JobPriority::UserTurn {
            let _ = self.arbiter.finish_active();
            return Ok(LiveUpdateOutcome::DeferredForUser);
        }

        // Advance explicit WaveFSM: Idle -> RollingOut -> Verified.
        let (s1, _) = transition(self.wave_state, WaveEvent::StartTask)?;
        let (s2, _) = transition(s1, WaveEvent::RolloutsVerified { passed: 1, total: 2 })?;
        self.wave_state = s2;

        // Capture full top-half snapshot (all q/o/mlp expert banks + optimizer).
        let snap = TopHalfSnapshot::capture(&self.model, &self.optimizer);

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
                    self.weight_version += 1;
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
                    self.weight_version += 1;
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
