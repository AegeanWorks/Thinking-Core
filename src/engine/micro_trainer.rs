//! One micro-wave orchestration: evaluate the committed baseline, try an
//! antithetic perturbation pair, gate each side on score + anchor KL, and keep
//! the better passing side or restore exactly. The evaluator owns all model
//! state, keeping this module pure and unit-testable with mocks.

use crate::engine::self_improve::{
    decide_wave_quality, trial_seed, MicroWavePolicy, WaveReason, WaveScore,
};

/// Side effects a micro-wave needs from the imperative shell.
pub trait MicroWaveEvaluator {
    /// Verified-task quality: mean NLL plus teacher-forced argmax accuracy.
    fn evaluate(&mut self) -> Result<WaveScore, String>;
    /// KL drift of anchor-prompt next-token distributions vs the committed state.
    fn kl_drift(&mut self) -> Result<f32, String>;
    /// Adds a deterministic perturbation to the active expert slot. Bit 63 of
    /// `seed` selects the antithetic (negative) direction.
    fn perturb(&mut self, seed: u64) -> Result<(), String>;
    /// Exactly undoes the latest perturbation.
    fn restore(&mut self);
    /// Marks the current perturbed state as the new committed baseline.
    fn commit(&mut self);
}

/// Evidence for one completed wave.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicroWaveReport {
    pub baseline: f32,
    pub candidate: f32,
    pub baseline_matched: u32,
    pub candidate_matched: u32,
    pub answer_tokens: u32,
    pub kl: f32,
    pub accepted: bool,
    pub reason: WaveReason,
}

impl MicroWaveReport {
    pub fn accuracy_gain(&self) -> i32 {
        self.candidate_matched as i32 - self.baseline_matched as i32
    }
}

struct Trial {
    seed: u64,
    matched: u32,
    score: f32,
}

/// Runs one antithetic wave (+scale and -scale, same underlying direction).
///
/// `baseline` is the evaluator's committed score, so callers can reuse it across
/// waves instead of recomputing the accepted state every time.
pub fn run_micro_wave<E: MicroWaveEvaluator>(
    evaluator: &mut E,
    baseline: WaveScore,
    policy: MicroWavePolicy,
    seed: u64,
) -> Result<MicroWaveReport, String> {
    let mut best: Option<Trial> = None;
    let mut best_reason = WaveReason::NoImprovement;
    let mut last = baseline;
    let mut last_kl = 0.0;

    for negative in [false, true] {
        let trial = trial_seed(seed, negative);
        if let Err(e) = evaluator.perturb(trial) {
            evaluator.restore();
            return Err(e);
        }
        let score = match evaluator.evaluate() {
            Ok(score) => score,
            Err(e) => {
                evaluator.restore();
                return Err(e);
            }
        };
        let kl = match evaluator.kl_drift() {
            Ok(kl) => kl,
            Err(e) => {
                evaluator.restore();
                return Err(e);
            }
        };
        let reason = decide_wave_quality(baseline, score, kl, policy);
        if reason == WaveReason::Accepted
            && best
                .as_ref()
                .is_none_or(|t| (score.matched, -score.nll) > (t.matched, -t.score))
        {
            best = Some(Trial {
                seed: trial,
                matched: score.matched,
                score: score.nll,
            });
        }
        if reason != WaveReason::Accepted {
            best_reason = reason;
        }
        last = score;
        last_kl = kl;
        evaluator.restore();
    }

    let Some(chosen) = best else {
        return Ok(MicroWaveReport {
            baseline: baseline.nll,
            candidate: last.nll,
            baseline_matched: baseline.matched,
            candidate_matched: last.matched,
            answer_tokens: last.total,
            kl: last_kl,
            accepted: false,
            reason: best_reason,
        });
    };

    // Re-apply the winning side and refresh evaluator caches before committing.
    if let Err(e) = evaluator.perturb(chosen.seed) {
        evaluator.restore();
        return Err(e);
    }
    let rescored = match evaluator.evaluate() {
        Ok(score) => score,
        Err(e) => {
            evaluator.restore();
            return Err(e);
        }
    };
    let rekl = match evaluator.kl_drift() {
        Ok(kl) => kl,
        Err(e) => {
            evaluator.restore();
            return Err(e);
        }
    };
    let reason = decide_wave_quality(baseline, rescored, rekl, policy);
    if reason == WaveReason::Accepted {
        evaluator.commit();
    } else {
        evaluator.restore();
    }
    Ok(MicroWaveReport {
        baseline: baseline.nll,
        candidate: rescored.nll,
        baseline_matched: baseline.matched,
        candidate_matched: rescored.matched,
        answer_tokens: rescored.total,
        kl: rekl,
        accepted: reason == WaveReason::Accepted,
        reason,
    })
}
