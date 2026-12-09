//! Verified-task self-improvement primitives for GPU micro-waves.
//!
//! A micro-wave perturbs the active top-half expert slot, re-scores a suite of
//! procedurally generated tasks whose exact answers are verified locally, and
//! keeps the candidate only when the score improves and the trunk KL drift stays
//! inside budget. Everything here is pure (no I/O) and deterministic per seed.

use crate::model::tokenizer::format_smollm3_chat;
use crate::verify::math_logic::generate_procedural_puzzle;

/// One teacher-forced training task: chat-formatted prompt plus canonical answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainingTask {
    pub id: String,
    pub prompt_ids: Vec<u32>,
    /// Canonical answer text (exact integer plus the assistant terminator).
    pub answer_text: String,
    pub answer_ids: Vec<u32>,
    pub expected: i64,
}

impl TrainingTask {
    /// Assistant prefill that conditions the model to emit the bare integer.
    ///
    /// Without it SmolLM3 answers with prose ("The answer is ..."), so the
    /// teacher-forced argmax over the full vocabulary never equals the integer
    /// token and accuracy carries no signal.
    pub const ANSWER_PREFILL: &'static str = "The answer is ";

    /// Builds a verified procedural math task from a seed.
    pub fn from_seed(seed: u64, encode: &mut impl FnMut(&str) -> Vec<u32>) -> Self {
        let puzzle = generate_procedural_puzzle(seed);
        let mut prompt_text = format_smollm3_chat(None, &puzzle.task.prompt, false);
        prompt_text.push_str(Self::ANSWER_PREFILL);
        let prompt_ids = encode(&prompt_text);
        let answer_text = format!("{}<|im_end|>", puzzle.exact_answer);
        let answer_ids = encode(&answer_text);
        Self {
            id: puzzle.task.id,
            prompt_ids,
            answer_text,
            answer_ids,
            expected: puzzle.exact_answer,
        }
    }

    /// True when the canonical answer text verifies against the exact answer.
    pub fn is_verified(&self) -> bool {
        crate::verify::math_logic::verify_integer_answer(&self.answer_text, self.expected).passed
    }

    /// Full teacher-forced token sequence (`prompt + answer`).
    pub fn sequence(&self) -> Vec<u32> {
        let mut ids = self.prompt_ids.clone();
        ids.extend_from_slice(&self.answer_ids);
        ids
    }
}

/// Builds `count` deterministic verified tasks starting at `base_seed`.
pub fn build_task_suite(
    count: usize,
    base_seed: u64,
    mut encode: impl FnMut(&str) -> Vec<u32>,
) -> Vec<TrainingTask> {
    (0..count)
        .map(|i| TrainingTask::from_seed(base_seed.wrapping_add(i as u64), &mut encode))
        .filter(|t| !t.prompt_ids.is_empty() && !t.answer_ids.is_empty() && t.is_verified())
        .collect()
}

/// Deterministic Rademacher (±`scale`) perturbation stream for one wave.
#[derive(Debug, Clone)]
pub struct RademacherStream {
    state: u64,
}

impl RademacherStream {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_bit(&mut self) -> bool {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) & 1 == 1
    }

    /// Adds the next `out.len()` direction entries to `out`.
    pub fn apply(&mut self, out: &mut [f32], scale: f32) {
        for value in out.iter_mut() {
            *value += if self.next_bit() { scale } else { -scale };
        }
    }

    /// Subtracts the same direction that `apply` would add (exact undo).
    pub fn undo(&mut self, out: &mut [f32], scale: f32) {
        for value in out.iter_mut() {
            *value -= if self.next_bit() { scale } else { -scale };
        }
    }
}

/// Accept/reject policy for one micro-wave.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicroWavePolicy {
    /// Minimum mean-NLL improvement required to accept (lower NLL is better).
    pub min_improvement: f32,
    /// Maximum allowed KL drift of the next-token distribution on anchor prompts.
    pub kl_budget: f32,
}

impl Default for MicroWavePolicy {
    fn default() -> Self {
        Self {
            min_improvement: 1e-4,
            kl_budget: 0.05,
        }
    }
}

/// Why a wave was accepted or rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveReason {
    Accepted,
    NoImprovement,
    KlBreach,
}

/// Verified-task quality: mean teacher-forced NLL plus teacher-forced argmax
/// answer-token accuracy. Accuracy is the primary signal; NLL breaks ties.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaveScore {
    pub nll: f32,
    pub matched: u32,
    pub total: u32,
}

impl WaveScore {
    pub fn new(nll: f32, matched: u32, total: u32) -> Self {
        Self {
            nll,
            matched: matched.min(total),
            total,
        }
    }

    pub fn accuracy(&self) -> f32 {
        if self.total == 0 {
            0.0
        } else {
            self.matched as f32 / self.total as f32
        }
    }

    pub fn is_finite(&self) -> bool {
        self.nll.is_finite()
    }
}

/// Task-aligned accept/reject: first prefer strictly higher verified-answer
/// accuracy, then equal accuracy with a strictly lower NLL beyond the threshold.
pub fn decide_wave_quality(
    baseline: WaveScore,
    candidate: WaveScore,
    kl: f32,
    policy: MicroWavePolicy,
) -> WaveReason {
    if !baseline.is_finite() || !candidate.is_finite() || kl.is_nan() {
        return WaveReason::NoImprovement;
    }
    if kl > policy.kl_budget {
        return WaveReason::KlBreach;
    }
    if candidate.matched > baseline.matched {
        return WaveReason::Accepted;
    }
    if candidate.matched == baseline.matched
        && candidate.total == baseline.total
        && candidate.nll < baseline.nll - policy.min_improvement
    {
        return WaveReason::Accepted;
    }
    WaveReason::NoImprovement
}

/// Pure accept/reject decision (both scores are mean NLL, lower is better).
pub fn decide_wave(
    baseline: f32,
    candidate: f32,
    kl: f32,
    policy: MicroWavePolicy,
) -> WaveReason {
    if candidate.is_nan() || baseline.is_nan() || kl.is_nan() {
        return WaveReason::NoImprovement;
    }
    if kl > policy.kl_budget {
        return WaveReason::KlBreach;
    }
    if candidate < baseline - policy.min_improvement {
        WaveReason::Accepted
    } else {
        WaveReason::NoImprovement
    }
}

/// Forward KL divergence `KL(p || q)` between two logit vectors.
pub fn kl_divergence_logits(p: &[f32], q: &[f32]) -> Result<f32, String> {
    if p.len() != q.len() {
        return Err(format!(
            "KL divergence length mismatch: {} vs {}.",
            p.len(),
            q.len()
        ));
    }
    if p.is_empty() {
        return Err("KL divergence on empty logits.".to_string());
    }
    if p.iter().any(|v| v.is_nan() || *v == f32::INFINITY)
        || q.iter().any(|v| !v.is_finite())
    {
        return Err("KL divergence on non-finite logits.".to_string());
    }
    let (p_max, q_max) = (
        p.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        q.iter().copied().fold(f32::NEG_INFINITY, f32::max),
    );
    if !p_max.is_finite() || !q_max.is_finite() {
        return Err("KL divergence on non-finite logits.".to_string());
    }
    let (mut p_sum, mut q_sum) = (0.0f64, 0.0f64);
    for (&pv, &qv) in p.iter().zip(q.iter()) {
        p_sum += ((pv - p_max) as f64).exp();
        q_sum += ((qv - q_max) as f64).exp();
    }
    let (p_lse, q_lse) = (p_sum.ln(), q_sum.ln());
    let mut kl = 0.0f64;
    for (&pv, &qv) in p.iter().zip(q.iter()) {
        if pv == f32::NEG_INFINITY {
            continue; // 0 * log(0 / q) = 0
        }
        let logp = (pv - p_max) as f64 - p_lse;
        let logq = (qv - q_max) as f64 - q_lse;
        let prob = logp.exp();
        kl += prob * (logp - logq);
    }
    if !kl.is_finite() {
        return Err("KL divergence produced a non-finite value.".to_string());
    }
    Ok(kl.max(0.0) as f32)
}

/// Writes `log_softmax(row)` in place; rejects non-finite rows.
pub fn log_softmax_inplace(row: &mut [f32]) -> Result<(), String> {
    if row.is_empty() {
        return Err("log_softmax on empty row.".to_string());
    }
    if row.iter().any(|v| !v.is_finite()) {
        return Err("log_softmax on non-finite logits.".to_string());
    }
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for value in row.iter_mut() {
        *value -= max;
        sum += (*value as f64).exp();
    }
    let lse = sum.ln() as f32;
    for value in row.iter_mut() {
        *value -= lse;
    }
    Ok(())
}

/// Adaptive perturbation magnitude: shrink after rejections, grow after accepts.
///
/// Fixed-scale random search stalls once the current point is locally optimal at
/// that radius; a multiplicative line search keeps narrowing toward improvements
/// and re-widens strictly after a committed step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptivePerturbScale {
    current: f32,
    min: f32,
    max: f32,
    grow: f32,
    shrink: f32,
}

impl AdaptivePerturbScale {
    pub fn new(initial: f32, min: f32, max: f32) -> Self {
        let (min, max) = if min <= max { (min, max) } else { (max, min) };
        Self {
            current: initial.clamp(min, max),
            min,
            max,
            grow: 1.5,
            shrink: 0.5,
        }
    }

    pub fn current(&self) -> f32 {
        self.current
    }

    /// Grows the radius after a committed improvement and returns the new value.
    pub fn on_accepted(&mut self) -> f32 {
        self.current = (self.current * self.grow).min(self.max);
        self.current
    }

    /// Halves the radius after a rejection and returns the new value.
    pub fn on_rejected(&mut self) -> f32 {
        self.current = (self.current * self.shrink).max(self.min);
        self.current
    }
}

/// Returns the first external gate that lost net tasks (`regressions > improvements`).
///
/// Used by the promotion path so internal gains cannot be bought with public-benchmark loss.
pub fn first_failed_external_gate(
    gates: &[(String, usize, usize)],
) -> Option<&(String, usize, usize)> {
    gates.iter().find(|(_, imp, reg)| reg > imp)
}

/// Adaptive radius for accuracy-aligned search, driven by KL headroom rather than luck.
///
/// A rejected trial whose KL stayed far below budget was too *small* to move any task, so
/// the radius doubles; a rejected trial that approached the budget was too disruptive and
/// halves; an accepted trial grows (1.5x). The result always stays inside `[min, max]`.
pub fn next_search_scale(current: f32, accepted: bool, kl: f32, budget: f32, min: f32, max: f32) -> f32 {
    let (min, max) = if min <= max { (min, max) } else { (max, min) };
    if !current.is_finite() || current <= 0.0 || !budget.is_finite() || budget <= 0.0 {
        return min;
    }
    let next = if accepted {
        current * 1.5
    } else if !kl.is_finite() || kl > budget * 0.5 {
        current * 0.5
    } else {
        current * 2.0
    };
    next.clamp(min, max)
}

/// Bit 63 of a wave seed selects the antithetic (negative) trial direction.
pub const DIRECTION_SIGN_BIT: u64 = 1 << 63;

/// Canonical Rademacher stream seed (sign bit cleared).
pub fn direction_seed(seed: u64) -> u64 {
    seed & !DIRECTION_SIGN_BIT
}

/// `+1.0` for the positive trial, `-1.0` for the antithetic trial.
pub fn direction_sign(seed: u64) -> f32 {
    if seed & DIRECTION_SIGN_BIT == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Builds a trial seed for one side of the antithetic pair.
pub fn trial_seed(base: u64, negative: bool) -> u64 {
    if negative {
        direction_seed(base) | DIRECTION_SIGN_BIT
    } else {
        direction_seed(base)
    }
}
