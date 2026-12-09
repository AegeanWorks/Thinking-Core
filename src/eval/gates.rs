//! Three-tier anti-collapse & anti-Goodhart evaluation gates:
//! - Tier 1: Cached layer-17 teacher-forced Anchor KL Gate (~40-70ms) + Auto-Grow trigger
//! - Tier 1.5: Rotating blind canary slice (zero Goodharting)
//! - Tier 2: SPRT early-stopping evaluator for fast milestone holdout verdicts

use crate::backend::{Tensor2D, TensorBackend};
use crate::model::parts::ThinkingCoreModel;
use crate::types::GateVerdict;

/// Pre-cached mid-layer hidden state + baseline log-probs for one compact Tier 1 anchor.
#[derive(Debug, Clone)]
pub struct CachedAnchor {
    pub id: String,
    pub mid_hidden: Tensor2D,
    pub baseline_log_probs: Tensor2D,
}

/// Tier 1 Teacher-Forced Anchor KL Gate running only top-half layers over cached
/// bottom-half hidden states (~40-70ms on RX 9060 XT).
#[derive(Debug, Clone)]
pub struct Tier1KlGate {
    pub anchors: Vec<CachedAnchor>,
    pub kl_budget: f32,
    pub conflict_threshold: usize,
    pub consecutive_conflicts: usize,
}

impl Tier1KlGate {
    /// Pre-caches bottom-half hidden states and baseline top-half log-probs for anchors.
    pub fn build<B: TensorBackend>(
        backend: &B,
        model: &mut ThinkingCoreModel,
        anchor_inputs: &[(String, Tensor2D)],
        kl_budget: f32,
        conflict_threshold: usize,
    ) -> Result<Self, String> {
        let mut anchors = Vec::with_capacity(anchor_inputs.len());
        for (id, x) in anchor_inputs {
            let mid = model.forward_bottom_half(backend, x, 0)?;
            let logits = model.forward_top_half(backend, &mid, 0)?;
            let baseline_log_probs = backend.log_softmax_rows(&logits);
            anchors.push(CachedAnchor {
                id: id.clone(),
                mid_hidden: mid,
                baseline_log_probs,
            });
        }
        Ok(Self {
            anchors,
            kl_budget,
            conflict_threshold: conflict_threshold.max(1),
            consecutive_conflicts: 0,
        })
    }

    /// Computes mean token-level KL(P_base || P_cand) across all cached anchors
    /// running ONLY the top-half layers (`split_layer..N`).
    pub fn measure_kl_drift<B: TensorBackend>(
        &self,
        backend: &B,
        candidate: &mut ThinkingCoreModel,
    ) -> Result<f32, String> {
        if self.anchors.is_empty() {
            return Err("Tier1KlGate has no cached anchors; refusing to report a vacuous KL drift.".to_string());
        }
        let mut total_kl = 0.0f32;
        let mut total_tokens = 0usize;

        for anchor in &self.anchors {
            let logits = candidate.forward_top_half(backend, &anchor.mid_hidden, 0)?;
            let cand_lp = backend.log_softmax_rows(&logits);
            for r in 0..cand_lp.rows {
                let mut row_kl = 0.0f32;
                for c in 0..cand_lp.cols {
                    let base_lp = anchor.baseline_log_probs.get(r, c);
                    let base_p = base_lp.exp();
                    row_kl += base_p * (base_lp - cand_lp.get(r, c));
                }
                total_kl += row_kl.max(0.0);
                total_tokens += 1;
            }
        }
        Ok(total_kl / (total_tokens.max(1) as f32))
    }

    /// Evaluates candidate drift and returns Commit, Dampen, Rollback, or AutoGrow.
    pub fn decide(&mut self, kl_drift: f32, current_alpha: f32) -> GateVerdict {
        if !kl_drift.is_finite() || kl_drift < 0.0 || !current_alpha.is_finite() {
            return GateVerdict::Rollback {
                kl_drift,
                reason: format!(
                    "Non-finite or invalid KL/alpha (kl={kl_drift}, alpha={current_alpha}); immediate rollback without AutoGrow"
                ),
            };
        }
        if kl_drift <= self.kl_budget {
            self.consecutive_conflicts = 0;
            return GateVerdict::Commit {
                kl_drift,
                alpha: current_alpha,
            };
        }
        // Try task-vector dampening before rejecting.
        if current_alpha > 0.30 {
            let next_alpha = if current_alpha >= 0.75 { 0.5 } else { 0.25 };
            return GateVerdict::Dampen {
                kl_drift,
                next_alpha,
            };
        }
        self.consecutive_conflicts += 1;
        if self.consecutive_conflicts >= self.conflict_threshold {
            let count = self.consecutive_conflicts;
            self.consecutive_conflicts = 0;
            return GateVerdict::AutoGrow {
                kl_drift,
                conflict_count: count,
            };
        }
        GateVerdict::Rollback {
            kl_drift,
            reason: format!(
                "KL drift {:.4} exceeded budget {:.4} even at alpha={:.2}",
                kl_drift, self.kl_budget, current_alpha
            ),
        }
    }
}

/// Tier 1.5 Rotating Blind Canary pool preventing Goodhart overfitting.
#[derive(Debug, Clone)]
pub struct RotatingCanaryPool {
    pool_ids: Vec<String>,
    cursor: usize,
}

impl RotatingCanaryPool {
    pub fn new(pool_ids: Vec<String>) -> Self {
        Self {
            pool_ids,
            cursor: 0,
        }
    }

    /// Draws the next rotating blind slice of `slice_len` unique problem IDs.
    pub fn next_slice(&mut self, slice_len: usize) -> Vec<String> {
        if self.pool_ids.is_empty() || slice_len == 0 {
            return Vec::new();
        }
        let take = slice_len.min(self.pool_ids.len());
        let mut out = Vec::with_capacity(take);
        for _ in 0..take {
            out.push(self.pool_ids[self.cursor].clone());
            self.cursor = (self.cursor + 1) % self.pool_ids.len();
        }
        out
    }
}

/// Tier 2 Sequential Probability Ratio Test (SPRT) verdict for early stopping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SprtDecision {
    AcceptImproved,
    RejectRegression,
    Continue,
}

/// Evaluates cumulative pass/fail observations against baseline rate `p0` vs target `p1`.
pub fn sprt_evaluate(passes: usize, total: usize, p0: f32, p1: f32) -> SprtDecision {
    if total == 0 || p0 <= 0.0 || p0 >= 1.0 || p1 >= 1.0 || p1 <= p0 {
        return SprtDecision::Continue;
    }
    let fails = total.saturating_sub(passes);
    let llr = (passes as f32) * (p1 / p0).ln() + (fails as f32) * ((1.0 - p1) / (1.0 - p0)).ln();
    // Standard alpha=0.05, beta=0.05 log-likelihood bounds: ln(0.95/0.05) ~= 2.944
    let upper = 2.944f32;
    let lower = -2.944f32;
    if llr >= upper {
        SprtDecision::AcceptImproved
    } else if llr <= lower {
        SprtDecision::RejectRegression
    } else {
        SprtDecision::Continue
    }
}
