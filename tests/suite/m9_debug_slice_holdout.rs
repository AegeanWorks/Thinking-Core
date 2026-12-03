use std::collections::BTreeMap;

use thinking_core::data::context_slicer::{extract_import_stems, slice_repo_context, SliceRole};
use thinking_core::engine::debugger::{
    build_error_guided_debug_prompt, build_rationalization_fallback_prompt, is_hindsight_leap,
};
use thinking_core::eval::holdout::{
    compute_perturbation_adaptation_rate, pass_rate, should_promote_milestone, HoldoutReport,
    PerturbationOutcome,
};

#[test]
fn error_guided_debugger_and_hindsight_leap_detector() {
    let dbg = build_error_guided_debug_prompt("fix sort", "return x", "failed on [3,1,2]");
    assert!(dbg.contains("failed on [3,1,2]"));
    assert!(dbg.contains("<think>"));

    let rat = build_rationalization_fallback_prompt("count primes", "4");
    assert!(rat.contains("4"));

    assert!(!is_hindsight_leap(1.4, 1.0, 2.0));
    assert!(is_hindsight_leap(2.5, 1.0, 2.0));
    assert!(is_hindsight_leap(f32::NAN, 1.0, 2.0));
}

#[test]
fn pure_rust_context_slicer_selects_targets_dependencies_and_bounded_distractors() {
    let mut repo = BTreeMap::new();
    repo.insert(
        "src/main.rs".to_string(),
        "use crate::parser;\nfn main() { parser::run(); }\n".to_string(),
    );
    repo.insert("src/parser.rs".to_string(), "pub fn run() -> i32 { 42 }\n".to_string());
    repo.insert("src/unrelated.rs".to_string(), "pub fn noise() { /* distractor */ }\n".to_string());

    let stems = extract_import_stems(&repo["src/main.rs"]);
    assert!(stems.contains("parser"));

    let sliced = slice_repo_context(&repo, &["src/main.rs".to_string()], 500, 100);
    assert_eq!(sliced[0].path, "src/main.rs");
    assert_eq!(sliced[0].role, SliceRole::Target);
    assert_eq!(sliced[1].path, "src/parser.rs");
    assert_eq!(sliced[1].role, SliceRole::Dependency);
    assert_eq!(sliced[2].path, "src/unrelated.rs");
    assert_eq!(sliced[2].role, SliceRole::Distractor);
}

#[test]
fn tier2_holdout_coordinator_enforces_perturbation_anchor_and_ablation_gates() {
    let pert = vec![
        PerturbationOutcome { original_passed: true, perturbed_passed: true },
        PerturbationOutcome { original_passed: true, perturbed_passed: false },
    ];
    assert!((compute_perturbation_adaptation_rate(&pert) - 0.5).abs() < 1e-6);
    assert!((pass_rate(&[true, true, false, true]) - 0.75).abs() < 1e-6);

    let base = HoldoutReport {
        unseen_pass_at_1: 0.60,
        unseen_pass_at_4: 0.80,
        anchor_retention: 0.90,
        perturbation_adaptation_rate: 0.55,
        transfer_domain_pass_at_1: 0.45,
        shared_repo_probe_rate: 0.75,
        expert_routing_entropy: 0.90,
        ablation_non_interference_ok: true,
    };
    let mut improved = base.clone();
    improved.unseen_pass_at_1 = 0.65;
    assert!(should_promote_milestone(&base, &improved, 0.02).is_ok());

    let mut bad_ablation = improved.clone();
    bad_ablation.ablation_non_interference_ok = false;
    assert!(should_promote_milestone(&base, &bad_ablation, 0.02).is_err());

    let mut regressed_anchor = improved.clone();
    regressed_anchor.anchor_retention = 0.80;
    assert!(should_promote_milestone(&base, &regressed_anchor, 0.02).is_err());
}
