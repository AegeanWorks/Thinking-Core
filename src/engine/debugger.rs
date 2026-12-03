//! Error-guided debugging (first) and hindsight-checked STaR rationalization
//! fallback for 0%-pass failures (Pure Functional Core — zero I/O).

/// Builds an error-guided debugging prompt feeding ONLY the failing test
/// counterexample or patch error (never the final answer) so the core genuinely
/// debugs and derives the fix.
pub fn build_error_guided_debug_prompt(
    task_prompt: &str,
    failed_answer: &str,
    counterexample_error: &str,
) -> String {
    format!(
        "{task_prompt}\n\nPrevious attempt failed:\n{failed_answer}\n\nVerifier counterexample/error:\n{counterexample_error}\n\nDebug the root cause inside <think>...</think> and produce a corrected solution."
    )
}

/// Fallback prompt used ONLY if error-guided debugging still fails.
pub fn build_rationalization_fallback_prompt(task_prompt: &str, verified_answer: &str) -> String {
    format!(
        "{task_prompt}\n\nVerified target answer: {verified_answer}\n\nDerive a clean, self-contained <think>...</think> reasoning trace from the problem statement alone without referencing hints."
    )
}

/// Rejects rationalized traces that exhibit an abnormal unhinted-prompt NLL spike
/// (indicating post-hoc hindsight leaps rather than genuine derivation).
pub fn is_hindsight_leap(unhinted_nll: f32, baseline_nll: f32, max_ratio: f32) -> bool {
    if !unhinted_nll.is_finite() || !baseline_nll.is_finite() || !max_ratio.is_finite() {
        return true;
    }
    if baseline_nll <= 0.0 || max_ratio <= 1.0 {
        return unhinted_nll > baseline_nll;
    }
    unhinted_nll > baseline_nll * max_ratio
}
