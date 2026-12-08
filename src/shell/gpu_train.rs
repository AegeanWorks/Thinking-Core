//! GPU verified-task micro-wave evaluator: teacher-forced NLL on procedural math
//! tasks, anchor-prompt KL drift, deterministic expert perturbations, and atomic
//! persistence of accepted deltas. Single-threaded like the daemon that owns it.

use std::path::Path;

use crate::backend_rocm::{
    GpuLayerKvCache, GpuResidentModel, GpuWorkspace, RocmBackend,
};
use crate::engine::micro_trainer::{run_micro_wave, MicroWaveEvaluator, MicroWaveReport};
use crate::engine::self_improve::{
    build_task_suite, kl_divergence_logits, log_softmax_inplace, AdaptivePerturbScale,
    MicroWavePolicy, TrainingTask, WaveScore,
};
use crate::model::expert_checkpoint::ExpertCheckpoint;
use crate::model::tokenizer::{format_smollm3_chat, BpeTokenizer};
use crate::shell::expert_store::{load_expert_checkpoint, save_expert_checkpoint};

const ANCHOR_PROMPT: &str = "Explain in one sentence why the sky appears blue.";
const DEFAULT_TASK_SEED: u64 = 7_000;

struct Committed {
    score: WaveScore,
    anchor_logits: Vec<f32>,
    /// Immutable Wave-0 anchor distribution captured once at baseline (bounds cumulative drift).
    wave0_anchor_logits: Vec<f32>,
    has_baseline: bool,
}

/// Owns training-only KV caches so serving state is never touched by a wave.
pub struct GpuTaskTrainer<'a> {
    pub model: &'a mut GpuResidentModel,
    pub gpu: &'a RocmBackend,
    pub tasks: Vec<TrainingTask>,
    pub waves: u64,
    pub accepted: u64,
    anchor_ids: Vec<u32>,
    caches: Vec<GpuLayerKvCache>,
    ws: GpuWorkspace,
    committed: Committed,
    pending: Option<Vec<Vec<f32>>>,
    last_score: WaveScore,
    last_anchor_logits: Vec<f32>,
    scale: AdaptivePerturbScale,
    persist_path: Option<std::path::PathBuf>,
}

impl<'a> GpuTaskTrainer<'a> {
    /// Builds a trainer over the live in-memory GPU model with a rotatable procedural task seed.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &'a mut GpuResidentModel,
        gpu: &'a RocmBackend,
        tok: &BpeTokenizer,
        task_count: usize,
        experts_path: Option<&Path>,
        scale: f32,
    ) -> Result<Self, String> {
        Self::with_task_seed(model, gpu, tok, task_count, DEFAULT_TASK_SEED, experts_path, scale)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_task_seed(
        model: &'a mut GpuResidentModel,
        gpu: &'a RocmBackend,
        tok: &BpeTokenizer,
        task_count: usize,
        task_seed: u64,
        experts_path: Option<&Path>,
        scale: f32,
    ) -> Result<Self, String> {
        let tasks = build_task_suite(task_count.max(1), task_seed, |t| tok.encode(t));
        if tasks.is_empty() {
            return Err(
                "Verified task suite is empty (tokenizer produced no usable tasks).".to_string(),
            );
        }
        let anchor_ids = tok.encode(&format_smollm3_chat(None, ANCHOR_PROMPT, false));
        if anchor_ids.is_empty() {
            return Err("Anchor prompt encoded to zero tokens.".to_string());
        }
        let max_len = tasks
            .iter()
            .map(|t| t.sequence().len())
            .max()
            .unwrap_or(0)
            .max(anchor_ids.len())
            + 4;
        let caches = model.new_gpu_kv_caches(max_len.max(64))?;
        let ws = GpuWorkspace::allocate(&model.config, max_len.max(64))?;

        Ok(Self {
            model,
            gpu,
            tasks,
            waves: 0,
            accepted: 0,
            anchor_ids,
            caches,
            ws,
            committed: Committed {
                score: WaveScore::new(f32::NAN, 0, 0),
                anchor_logits: Vec::new(),
                wave0_anchor_logits: Vec::new(),
                has_baseline: false,
            },
            pending: None,
            last_score: WaveScore::new(f32::NAN, 0, 0),
            last_anchor_logits: Vec::new(),
            scale: AdaptivePerturbScale::new(scale, 1e-4, 0.02),
            persist_path: experts_path.map(Path::to_path_buf),
        })
    }

    pub fn persist_path(&self) -> Option<&Path> {
        self.persist_path.as_deref()
    }

    pub fn slots(&self) -> usize {
        self.model.top_half_expert_slots()
    }

    /// Current adaptive perturbation magnitude after the latest accept/reject.
    pub fn current_scale(&self) -> f32 {
        self.scale.current()
    }

    /// Arms the committed baseline: score and anchor distribution of current weights.
    pub fn ensure_baseline(&mut self) -> Result<WaveScore, String> {
        if !self.committed.has_baseline {
            let anchor = self.forward_anchor()?;
            let score = self.evaluate()?;
            self.committed.score = score;
            if self.committed.wave0_anchor_logits.is_empty() {
                self.committed.wave0_anchor_logits = anchor.clone();
            }
            self.committed.anchor_logits = anchor;
            self.committed.has_baseline = true;
        }
        Ok(self.committed.score)
    }

    pub fn checkpoint(&self) -> ExpertCheckpoint {
        let mut checkpoint = self
            .model
            .export_top_half_expert_banks(self.waves, self.accepted);
        checkpoint.scale = self.scale.current();
        checkpoint
    }

    /// Saves the accepted state atomically; failures are returned, never ignored.
    pub fn persist(&self) -> Result<Option<&Path>, String> {
        let Some(path) = self.persist_path.as_deref() else {
            return Ok(None);
        };
        save_expert_checkpoint(path, &self.checkpoint())?;
        Ok(Some(path))
    }

    /// Runs one full wave against the committed baseline, counting it.
    pub fn run_wave(
        &mut self,
        policy: MicroWavePolicy,
        seed: u64,
    ) -> Result<MicroWaveReport, String> {
        let baseline = self.ensure_baseline()?;
        let report = run_micro_wave(self, baseline, policy, seed)?;
        self.waves += 1;
        if report.accepted {
            self.accepted += 1;
            self.scale.on_accepted();
        } else {
            self.scale.on_rejected();
        }
        Ok(report)
    }

    fn forward_anchor(&mut self) -> Result<Vec<f32>, String> {
        let anchor = self.anchor_ids.clone();
        let (rows, cols, logits) =
            self.model
                .forward_all_logits_gpu(self.gpu, &anchor, 0, &mut self.caches, &mut self.ws)?;
        let start = (rows - 1) * cols;
        Ok(logits[start..start + cols].to_vec())
    }
}

impl MicroWaveEvaluator for GpuTaskTrainer<'_> {
    fn evaluate(&mut self) -> Result<WaveScore, String> {
        let mut total = 0.0f64;
        let mut counted = 0usize;
        let mut matched = 0u32;
        for task in &self.tasks {
            let sequence = task.sequence();
            let prompt_len = task.prompt_ids.len();
            let (rows, cols, mut logits) = self.model.forward_all_logits_gpu(
                self.gpu,
                &sequence,
                0,
                &mut self.caches,
                &mut self.ws,
            )?;
            if rows != sequence.len() {
                return Err(format!(
                    "Teacher-forced logits returned {rows} rows for {} tokens.",
                    sequence.len()
                ));
            }
            for (j, &target) in task.answer_ids.iter().enumerate() {
                let row = prompt_len + j - 1;
                let start = row * cols;
                let row_logits = &mut logits[start..start + cols];
                let tid = target as usize;
                if tid >= cols {
                    return Err(format!(
                        "Answer token {tid} is outside vocab bounds {cols}."
                    ));
                }
                let mut best = 0usize;
                for (i, &v) in row_logits.iter().enumerate() {
                    if v > row_logits[best] {
                        best = i;
                    }
                }
                if best == tid {
                    matched += 1;
                }
                log_softmax_inplace(row_logits)?;
                total -= f64::from(row_logits[tid]);
                counted += 1;
            }
        }
        if counted == 0 {
            return Err("Verified task suite produced no answer tokens.".to_string());
        }
        let nll = (total / counted as f64) as f32;
        if !nll.is_finite() {
            return Err("Teacher-forced NLL is not finite.".to_string());
        }
        let score = WaveScore::new(nll, matched, counted as u32);
        self.last_score = score;
        Ok(score)
    }

    fn kl_drift(&mut self) -> Result<f32, String> {
        if !self.committed.has_baseline {
            return Err("KL drift requested before the committed baseline was captured.".to_string());
        }
        let anchor = self.forward_anchor()?;
        let step_kl = kl_divergence_logits(&self.committed.anchor_logits, &anchor)?;
        let cumulative_kl = if self.committed.wave0_anchor_logits.is_empty() {
            step_kl
        } else {
            kl_divergence_logits(&self.committed.wave0_anchor_logits, &anchor)?
        };
        let kl = step_kl.max(cumulative_kl);
        self.last_anchor_logits = anchor;
        Ok(kl)
    }

    fn perturb(&mut self, seed: u64) -> Result<(), String> {
        use crate::engine::self_improve::{direction_seed, direction_sign};
        if self.pending.is_some() {
            return Err(
                "Cannot perturb while a previous trial is still pending; call restore() or commit() first."
                    .to_string(),
            );
        }
        let snap = self.model.snapshot_active_slot_top_half_b();
        let stream_seed = direction_seed(seed);
        let signed_scale = self.scale.current() * direction_sign(seed);
        let touched = self
            .model
            .perturb_active_slot_top_half(stream_seed, signed_scale);
        if touched == 0 {
            return Err("No active expert slot weights to perturb.".to_string());
        }
        self.pending = Some(snap);
        Ok(())
    }

    fn restore(&mut self) {
        if let Some(snap) = self.pending.take() {
            self.model.restore_active_slot_top_half_b(&snap);
        }
        self.last_score = WaveScore::new(f32::NAN, 0, 0);
        self.last_anchor_logits.clear();
    }

    fn commit(&mut self) {
        self.pending = None;
        self.committed.score = self.last_score;
        self.committed.anchor_logits = std::mem::take(&mut self.last_anchor_logits);
    }
}

/// Runtime knobs for the automated verified-task loop.
#[derive(Debug, Clone)]
pub struct TrainingOptions {
    pub experts_path: std::path::PathBuf,
    pub kl_budget: f32,
    pub min_improvement: f32,
    pub scale: f32,
    pub task_count: usize,
}

impl Default for TrainingOptions {
    fn default() -> Self {
        Self {
            experts_path: std::path::PathBuf::new(),
            kl_budget: 0.05,
            min_improvement: 1e-4,
            scale: 0.002,
            task_count: 2,
        }
    }
}

/// Outcome of a batch of waves, for IPC/STATUS reporting.
#[derive(Debug, Clone, Copy, Default)]
pub struct TrainingSummary {
    pub waves_committed: u64,
    pub accepted_total: u64,
    pub accepted_now: usize,
    pub baseline: f32,
    pub candidate: f32,
    pub baseline_matched: u32,
    pub candidate_matched: u32,
    pub answer_tokens: u32,
    pub kl: f32,
    pub slots: usize,
    pub scale: f32,
    pub persisted: bool,
}

impl TrainingSummary {
    pub fn to_wire(&self) -> String {
        format!(
            "waves={} accepted={} accepted_now={} baseline={:.5} candidate={:.5} acc={}/{}->{}/{} kl={:.5} slots={} scale={:.5} persisted={}",
            self.waves_committed,
            self.accepted_total,
            self.accepted_now,
            self.baseline,
            self.candidate,
            self.baseline_matched,
            self.answer_tokens,
            self.candidate_matched,
            self.answer_tokens,
            self.kl,
            self.slots,
            self.scale,
            self.persisted
        )
    }
}

/// Restores persisted learned experts at daemon startup (no-op when absent).
pub fn restore_experts(
    model: &mut GpuResidentModel,
    path: &Path,
) -> Result<Option<TrainingSummary>, String> {
    let Some(checkpoint) = load_expert_checkpoint(path)? else {
        return Ok(None);
    };
    // A fused checkpoint can carry a higher rank than the model's default banks
    // (e.g. rank-32 from two rank-16 candidates). Grow the carrier first so shapes match;
    // expansion preserves the current output, and restore then overwrites it completely.
    let target_rank = checkpoint
        .banks
        .iter()
        .map(|record| record.bank.rank)
        .max()
        .unwrap_or(0);
    let current_rank = model.top_half_expert_rank();
    if target_rank > current_rank {
        model.expand_top_half_expert_rank(target_rank)?;
    } else if target_rank < current_rank && target_rank != 0 {
        return Err(format!(
            "Expert checkpoint rank {target_rank} is below the model's rank {current_rank}.\nWhy: rank cannot shrink.\nFix: load this checkpoint into a fresh model."
        ));
    }
    let slots = model.restore_top_half_expert_banks(&checkpoint)?;
    Ok(Some(TrainingSummary {
        waves_committed: checkpoint.waves,
        accepted_total: checkpoint.accepted,
        accepted_now: 0,
        baseline: f32::NAN,
        candidate: f32::NAN,
        baseline_matched: 0,
        candidate_matched: 0,
        answer_tokens: 0,
        kl: 0.0,
        slots,
        scale: checkpoint.scale,
        persisted: true,
    }))
}

/// Runs `waves` verified-task micro-waves and persists every accepted state.
///
/// When `prior` is supplied (e.g. across daemon `TRAIN` commands or periodic
/// turns), wave counters and the adaptive perturbation scale continue from the
/// prior in-memory summary even when earlier waves were rejected without
/// writing a new checkpoint.
pub fn run_training_waves(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    tok: &BpeTokenizer,
    options: &TrainingOptions,
    prior: Option<&TrainingSummary>,
    waves: usize,
) -> Result<TrainingSummary, String> {
    let task_seed = DEFAULT_TASK_SEED.wrapping_add(
        prior.map_or(0, |p| p.waves_committed).wrapping_mul(97),
    );
    let mut trainer = GpuTaskTrainer::with_task_seed(
        model,
        gpu,
        tok,
        options.task_count,
        task_seed,
        Some(&options.experts_path),
        options.scale,
    )?;
    if let Some(prev) = prior {
        trainer.waves = trainer.waves.max(prev.waves_committed);
        trainer.accepted = trainer.accepted.max(prev.accepted_total);
        if prev.scale.is_finite() && prev.scale > 0.0 {
            trainer.scale = AdaptivePerturbScale::new(prev.scale, 1e-4, 0.02);
        }
    }
    trainer.ensure_baseline()?;
    let policy = MicroWavePolicy {
        min_improvement: options.min_improvement,
        kl_budget: options.kl_budget,
    };
    let mut summary = TrainingSummary {
        waves_committed: trainer.waves,
        accepted_total: trainer.accepted,
        accepted_now: 0,
        baseline: f32::NAN,
        candidate: f32::NAN,
        baseline_matched: 0,
        candidate_matched: 0,
        answer_tokens: 0,
        kl: 0.0,
        slots: trainer.slots(),
        scale: trainer.current_scale(),
        persisted: false,
    };
    for wave in 0..waves.max(1) {
        let pre_wave_b = trainer.model.snapshot_active_slot_top_half_b();
        let pre_waves = trainer.waves;
        let pre_accepted = trainer.accepted;
        let pre_scale = trainer.scale;
        let seed = 0x5EED_0000u64 ^ (trainer.waves << 8) ^ wave as u64;
        let report = trainer.run_wave(policy, seed)?;
        if report.accepted {
            if let Err(e) = trainer.persist() {
                trainer.model.restore_active_slot_top_half_b(&pre_wave_b);
                trainer.waves = pre_waves;
                trainer.accepted = pre_accepted;
                trainer.scale = pre_scale;
                return Err(e);
            }
            summary.accepted_now += 1;
            summary.persisted = true;
        }
        summary.waves_committed = trainer.waves;
        summary.accepted_total = trainer.accepted;
        summary.baseline = report.baseline;
        summary.candidate = report.candidate;
        summary.baseline_matched = report.baseline_matched;
        summary.candidate_matched = report.candidate_matched;
        summary.answer_tokens = report.answer_tokens;
        summary.kl = report.kl;
        summary.slots = trainer.slots();
        summary.scale = trainer.current_scale();
    }
    summary.waves_committed = trainer.waves;
    summary.accepted_total = trainer.accepted;
    summary.slots = trainer.slots();
    summary.scale = trainer.current_scale();
    Ok(summary)
}