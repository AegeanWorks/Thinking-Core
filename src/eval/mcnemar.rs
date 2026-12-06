//! Exact paired McNemar's test for comparing baseline vs. candidate binary task outcomes.
//!
//! Zero-I/O Functional Core: uses exact binomial tail probabilities computed in log-space
//! so small discordant counts (`b + c < 25`) are exact (no normal-approximation bias) and
//! large counts (`b + c > 1000`) never overflow `f64`.

/// Paired 2x2 contingency table for `baseline` vs. `candidate` binary pass/fail outcomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct McNemarCounts {
    /// Both baseline and candidate passed (`1 -> 1`).
    pub both_pass: usize,
    /// Both baseline and candidate failed (`0 -> 0`).
    pub both_fail: usize,
    /// Baseline passed, candidate failed (`1 -> 0`, regression `b`).
    pub regressions: usize,
    /// Baseline failed, candidate passed (`0 -> 1`, improvement `c`).
    pub improvements: usize,
}

impl McNemarCounts {
    pub fn total(&self) -> usize {
        self.both_pass + self.both_fail + self.regressions + self.improvements
    }

    pub fn discordant(&self) -> usize {
        self.regressions + self.improvements
    }

    pub fn net_gain(&self) -> isize {
        self.improvements as isize - self.regressions as isize
    }
}

/// Decision emitted by paired McNemar evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McNemarVerdict {
    /// Statistically significant improvement (`c > b` and `p_one_sided <= alpha`).
    SignificantImprovement,
    /// Statistically significant regression (`b > c` and `p_one_sided_regress <= alpha`).
    SignificantRegression,
    /// Difference is not statistically significant at `alpha`.
    Inconclusive,
}

impl McNemarVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SignificantImprovement => "SIGNIFICANT_IMPROVEMENT",
            Self::SignificantRegression => "SIGNIFICANT_REGRESSION",
            Self::Inconclusive => "INCONCLUSIVE",
        }
    }
}

/// Full paired McNemar test report with Wilson/Newcombe 95% confidence intervals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McNemarReport {
    pub counts: McNemarCounts,
    /// Edwards continuity-corrected chi-square statistic `(|c - b| - 1)^2 / (b + c)`.
    pub chi2_corrected: f64,
    /// Exact one-sided binomial p-value for `H1: candidate > baseline` (`P(X >= c | n = b + c, p = 0.5)`).
    pub p_one_sided_improve: f64,
    /// Exact one-sided binomial p-value for `H1: candidate < baseline` (`P(X >= b | n = b + c, p = 0.5)`).
    pub p_one_sided_regress: f64,
    /// Exact two-sided McNemar p-value.
    pub p_two_sided: f64,
    /// Effective significance level after any multiple-testing adjustment.
    pub alpha: f64,
    /// Paired difference `candidate_rate - baseline_rate = (c - b) / N`.
    pub delta_rate: f64,
    /// Newcombe Method 10 paired 95% confidence interval `(low, high)` on `delta_rate`.
    pub delta_ci_95: (f64, f64),
    pub verdict: McNemarVerdict,
}

impl McNemarReport {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"total\":{},\"both_pass\":{},\"both_fail\":{},\"regressions\":{},\"improvements\":{},\"discordant\":{},\"net_gain\":{},\"delta_rate\":{:.4},\"delta_ci_95\":[{:.4},{:.4}],\"chi2_corrected\":{:.6},\"p_one_sided_improve\":{:.6},\"p_one_sided_regress\":{:.6},\"p_two_sided\":{:.6},\"alpha\":{:.4},\"verdict\":\"{}\"}}",
            self.counts.total(),
            self.counts.both_pass,
            self.counts.both_fail,
            self.counts.regressions,
            self.counts.improvements,
            self.counts.discordant(),
            self.counts.net_gain(),
            self.delta_rate,
            self.delta_ci_95.0,
            self.delta_ci_95.1,
            self.chi2_corrected,
            self.p_one_sided_improve,
            self.p_one_sided_regress,
            self.p_two_sided,
            self.alpha,
            self.verdict.as_str(),
        )
    }
}

/// Wilson score 95% confidence interval `(low, high)` for a single binomial proportion `k / n`.
pub fn wilson_ci_95(passed: usize, total: usize) -> (f64, f64) {
    if total == 0 {
        return (0.0, 0.0);
    }
    const Z: f64 = 1.959_963_984_540_054;
    let z2 = Z * Z;
    let n = total as f64;
    let p = (passed.min(total) as f64) / n;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let margin = (Z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).max(0.0).sqrt()) / denom;
    ((center - margin).clamp(0.0, 1.0), (center + margin).clamp(0.0, 1.0))
}

/// Newcombe (1998) Method 10 paired 95% confidence interval on `delta = p_cand - p_base`.
/// Guards zero-marginal contingency tables (`phi = 0.0`) so `0/N` or `N/N` never produces `NaN`.
pub fn newcombe_paired_ci_95(counts: McNemarCounts) -> (f64, f64) {
    let total = counts.total();
    if total == 0 {
        return (0.0, 0.0);
    }
    let n = total as f64;
    let a = counts.both_pass as f64;
    let b = counts.regressions as f64;
    let c = counts.improvements as f64;
    let d = counts.both_fail as f64;

    let p1 = (a + b) / n;
    let p2 = (a + c) / n;
    let delta = p2 - p1;
    let (l1, u1) = wilson_ci_95(counts.both_pass + counts.regressions, total);
    let (l2, u2) = wilson_ci_95(counts.both_pass + counts.improvements, total);

    let m_prod = (a + b) * (c + d) * (a + c) * (b + d);
    let phi = if m_prod > 0.0 {
        let det = a * d - b * c;
        // Newcombe (1998) Method 10 applies the -n/2 continuity correction only when det > 0.
        let num = if det > 0.0 {
            (det - n / 2.0).max(0.0)
        } else {
            det
        };
        (num / m_prod.sqrt()).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    let dl2 = p2 - l2;
    let du1 = u1 - p1;
    let du2 = u2 - p2;
    let dl1 = p1 - l1;
    let lo_rad = (dl2 * dl2 - 2.0 * phi * dl2 * du1 + du1 * du1).max(0.0);
    let hi_rad = (du2 * du2 - 2.0 * phi * du2 * dl1 + dl1 * dl1).max(0.0);
    (
        (delta - lo_rad.sqrt()).clamp(-1.0, 1.0),
        (delta + hi_rad.sqrt()).clamp(-1.0, 1.0),
    )
}

/// Bonferroni multiple-testing adjustment (`alpha / num_comparisons`) to guard multi-wave peeking.
pub fn adjusted_alpha(alpha: f64, num_comparisons: usize) -> Result<f64, String> {
    if !alpha.is_finite() || !(0.0 < alpha && alpha < 1.0) {
        return Err(format!(
            "McNemar significance level alpha must be in (0, 1), got {alpha}."
        ));
    }
    if num_comparisons == 0 {
        return Err("McNemar num_comparisons must be >= 1.".to_string());
    }
    Ok(alpha / (num_comparisons as f64))
}

/// Computes `ln(n!)` exactly via direct summation for `n <= 256` and Stirling's series above.
fn ln_factorial(n: usize) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    if n <= 256 {
        let mut s = 0.0f64;
        for k in 2..=n {
            s += (k as f64).ln();
        }
        return s;
    }
    let nf = n as f64;
    nf * nf.ln() - nf + 0.5 * (2.0 * std::f64::consts::PI * nf).ln() + 1.0 / (12.0 * nf)
        - 1.0 / (360.0 * nf * nf * nf)
}

/// Computes exact upper-tail binomial probability `P(X >= k | X ~ Binomial(n, 0.5))` in log-space.
pub fn binomial_upper_tail_half(n: usize, k: usize) -> f64 {
    if k == 0 {
        return 1.0;
    }
    if k > n {
        return 0.0;
    }
    let ln_half_n = -(n as f64) * std::f64::consts::LN_2;
    let ln_n_fact = ln_factorial(n);
    let mut sum = 0.0f64;
    for i in k..=n {
        let ln_p = ln_n_fact - ln_factorial(i) - ln_factorial(n - i) + ln_half_n;
        sum += ln_p.exp();
    }
    sum.clamp(0.0, 1.0)
}

/// Runs the exact paired McNemar test on aligned `(baseline[i], candidate[i])` pass/fail vectors.
pub fn mcnemar_exact(
    baseline: &[bool],
    candidate: &[bool],
    alpha: f64,
) -> Result<McNemarReport, String> {
    if baseline.len() != candidate.len() {
        return Err(format!(
            "McNemar paired length mismatch: baseline has {}, candidate has {}.",
            baseline.len(),
            candidate.len()
        ));
    }
    if !alpha.is_finite() || !(0.0 < alpha && alpha < 1.0) {
        return Err(format!(
            "McNemar significance level alpha must be in (0, 1), got {alpha}."
        ));
    }
    let mut counts = McNemarCounts::default();
    for (&b_pass, &c_pass) in baseline.iter().zip(candidate.iter()) {
        match (b_pass, c_pass) {
            (true, true) => counts.both_pass += 1,
            (false, false) => counts.both_fail += 1,
            (true, false) => counts.regressions += 1,
            (false, true) => counts.improvements += 1,
        }
    }
    Ok(mcnemar_from_counts(counts, alpha))
}

/// Runs the exact paired McNemar test directly from contingency counts.
pub fn mcnemar_from_counts(counts: McNemarCounts, alpha: f64) -> McNemarReport {
    let valid_alpha = alpha.is_finite() && (0.0 < alpha && alpha < 1.0);
    let reported_alpha = if valid_alpha { alpha } else { 0.05 };
    let n = counts.discordant();
    let b = counts.regressions;
    let c = counts.improvements;
    let total = counts.total();
    let delta_rate = if total == 0 {
        0.0
    } else {
        counts.net_gain() as f64 / total as f64
    };
    let delta_ci_95 = newcombe_paired_ci_95(counts);
    if n == 0 {
        return McNemarReport {
            counts,
            chi2_corrected: 0.0,
            p_one_sided_improve: 1.0,
            p_one_sided_regress: 1.0,
            p_two_sided: 1.0,
            alpha: reported_alpha,
            delta_rate,
            delta_ci_95,
            verdict: McNemarVerdict::Inconclusive,
        };
    }
    let diff = (c as f64 - b as f64).abs();
    let chi2_corrected = if diff > 1.0 {
        (diff - 1.0).powi(2) / (n as f64)
    } else {
        0.0
    };
    let p_one_sided_improve = binomial_upper_tail_half(n, c);
    let p_one_sided_regress = binomial_upper_tail_half(n, b);
    let p_two_sided = (2.0 * binomial_upper_tail_half(n, b.max(c))).min(1.0);

    let verdict = if !valid_alpha {
        McNemarVerdict::Inconclusive
    } else if c > b && p_one_sided_improve <= alpha {
        McNemarVerdict::SignificantImprovement
    } else if b > c && p_one_sided_regress <= alpha {
        McNemarVerdict::SignificantRegression
    } else {
        McNemarVerdict::Inconclusive
    };

    McNemarReport {
        counts,
        chi2_corrected,
        p_one_sided_improve,
        p_one_sided_regress,
        p_two_sided,
        alpha: reported_alpha,
        delta_rate,
        delta_ci_95,
        verdict,
    }
}

/// Runs exact McNemar with Bonferroni multi-wave adjustment (`alpha / num_comparisons`).
pub fn mcnemar_by_task_id_adjusted(
    baseline: &[(String, bool)],
    candidate: &[(String, bool)],
    alpha: f64,
    num_comparisons: usize,
) -> Result<McNemarReport, String> {
    let eff_alpha = adjusted_alpha(alpha, num_comparisons)?;
    mcnemar_by_task_id(baseline, candidate, eff_alpha)
}

/// Aligns two `(task_id, passed)` outcome lists on their common task IDs and runs exact McNemar.
/// Rejects duplicate task IDs in either list so paired counts cannot be silently inflated.
pub fn mcnemar_by_task_id(
    baseline: &[(String, bool)],
    candidate: &[(String, bool)],
    alpha: f64,
) -> Result<McNemarReport, String> {
    use std::collections::{HashMap, HashSet};
    let mut base_map: HashMap<&str, bool> = HashMap::with_capacity(baseline.len());
    for (k, v) in baseline {
        if base_map.insert(k.as_str(), *v).is_some() {
            return Err(format!("Duplicate task_id '{k}' in baseline outcomes."));
        }
    }
    let mut seen_cand: HashSet<&str> = HashSet::with_capacity(candidate.len());
    let mut base_vec = Vec::new();
    let mut cand_vec = Vec::new();
    for (id, cand_pass) in candidate {
        if !seen_cand.insert(id.as_str()) {
            return Err(format!("Duplicate task_id '{id}' in candidate outcomes."));
        }
        if let Some(&base_pass) = base_map.get(id.as_str()) {
            base_vec.push(base_pass);
            cand_vec.push(*cand_pass);
        }
    }
    if base_vec.is_empty() {
        return Err(
            "McNemar comparison found zero overlapping task IDs between baseline and candidate."
                .to_string(),
        );
    }
    mcnemar_exact(&base_vec, &cand_vec, alpha)
}

/// Serializes `(task_id, passed)` outcomes as simple tab-separated lines (`<task_id>\t<0|1>`).
pub fn encode_task_outcomes(outcomes: &[(String, bool)]) -> String {
    let mut out = String::new();
    for (id, passed) in outcomes {
        for ch in id.chars() {
            match ch {
                '\t' | '\n' | '\r' => out.push('_'),
                c => out.push(c),
            }
        }
        out.push('\t');
        out.push(if *passed { '1' } else { '0' });
        out.push('\n');
    }
    out
}

/// Parses tab-separated `(task_id, passed)` outcomes produced by `encode_task_outcomes`.
pub fn decode_task_outcomes(text: &str) -> Result<Vec<(String, bool)>, String> {
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((id, flag)) = trimmed.split_once('\t') else {
            return Err(format!(
                "Invalid eval outcomes line {} (expected '<task_id>\\t<0|1>').",
                idx + 1
            ));
        };
        let passed = match flag.trim() {
            "1" => true,
            "0" => false,
            other => {
                return Err(format!(
                    "Invalid eval outcome value '{other}' on line {} (expected 0 or 1).",
                    idx + 1
                ));
            }
        };
        out.push((id.to_string(), passed));
    }
    Ok(out)
}
