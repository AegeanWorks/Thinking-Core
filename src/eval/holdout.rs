//! Tier 2 anti-gaming Milestone Holdout coordinator (Pure Functional Core).
//!
//! Aggregates dual `pass@1`/`pass@4`, counterfactual perturbation adaptation,
//! untrained transfer domain generalization, shared-repo multi-probe accuracy,
//! and gated expert routing/ablation health.

/// Outcome of one counterfactual perturbation pair (`original` + `flipped constraint`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PerturbationOutcome {
    pub original_passed: bool,
    pub perturbed_passed: bool,
}

/// Complete Tier 2 Milestone evaluation report for Wave W.
#[derive(Debug, Clone, PartialEq)]
pub struct HoldoutReport {
    pub unseen_pass_at_1: f32,
    pub unseen_pass_at_4: f32,
    pub anchor_retention: f32,
    pub perturbation_adaptation_rate: f32,
    pub transfer_domain_pass_at_1: f32,
    pub shared_repo_probe_rate: f32,
    pub expert_routing_entropy: f32,
    pub ablation_non_interference_ok: bool,
}

/// Computes the fraction of perturbation pairs where BOTH the original and
/// constraint-flipped variants passed (proves reasoning over memorization).
pub fn compute_perturbation_adaptation_rate(outcomes: &[PerturbationOutcome]) -> f32 {
    if outcomes.is_empty() {
        return 0.0;
    }
    let both_passed = outcomes
        .iter()
        .filter(|o| o.original_passed && o.perturbed_passed)
        .count();
    both_passed as f32 / outcomes.len() as f32
}

/// Computes unbiased pass rate over a slice of boolean probe results.
pub fn pass_rate(results: &[bool]) -> f32 {
    if results.is_empty() {
        return 0.0;
    }
    results.iter().filter(|&&ok| ok).count() as f32 / results.len() as f32
}

fn validate_report_finite(label: &str, r: &HoldoutReport) -> Result<(), String> {
    let vals = [
        ("unseen_pass_at_1", r.unseen_pass_at_1),
        ("unseen_pass_at_4", r.unseen_pass_at_4),
        ("anchor_retention", r.anchor_retention),
        ("perturbation_adaptation_rate", r.perturbation_adaptation_rate),
        ("transfer_domain_pass_at_1", r.transfer_domain_pass_at_1),
        ("shared_repo_probe_rate", r.shared_repo_probe_rate),
        ("expert_routing_entropy", r.expert_routing_entropy),
    ];
    for (name, v) in vals {
        if !v.is_finite() {
            return Err(format!("Tier 2 rejected: non-finite {label}.{name} ({v})."));
        }
    }
    Ok(())
}

/// Milestone promotion verdict comparing candidate Wave W+1 against Wave W baseline.
pub fn should_promote_milestone(
    baseline: &HoldoutReport,
    candidate: &HoldoutReport,
    max_anchor_drop: f32,
) -> Result<(), String> {
    if !max_anchor_drop.is_finite() || max_anchor_drop < 0.0 {
        return Err(format!(
            "Tier 2 rejected: invalid max_anchor_drop ({max_anchor_drop})."
        ));
    }
    validate_report_finite("baseline", baseline)?;
    validate_report_finite("candidate", candidate)?;
    if !candidate.ablation_non_interference_ok {
        return Err("Tier 2 rejected: gated expert ablation interference detected.".to_string());
    }
    if candidate.anchor_retention + max_anchor_drop < baseline.anchor_retention {
        return Err(format!(
            "Tier 2 rejected: Wave 0 anchor retention regressed ({:.3} -> {:.3}).",
            baseline.anchor_retention, candidate.anchor_retention
        ));
    }
    if candidate.unseen_pass_at_1 < baseline.unseen_pass_at_1
        && candidate.unseen_pass_at_4 < baseline.unseen_pass_at_4
    {
        return Err(format!(
            "Tier 2 rejected: both unseen pass@1 ({:.3} -> {:.3}) and pass@4 ({:.3} -> {:.3}) regressed.",
            baseline.unseen_pass_at_1,
            candidate.unseen_pass_at_1,
            baseline.unseen_pass_at_4,
            candidate.unseen_pass_at_4
        ));
    }
    if candidate.shared_repo_probe_rate + max_anchor_drop < baseline.shared_repo_probe_rate {
        return Err(format!(
            "Tier 2 rejected: long-context shared-repo probe accuracy regressed ({:.3} -> {:.3}).",
            baseline.shared_repo_probe_rate, candidate.shared_repo_probe_rate
        ));
    }
    Ok(())
}
