use std::collections::HashMap;

use thinking_core::engine::kv_cache::{PromptLookupDrafter, RadixKvCache};
use thinking_core::types::{Task, TaskKind};
use thinking_core::verify::curriculum::{is_in_zpd_frontier, structural_fingerprint, CurriculumFilter};
use thinking_core::verify::math_logic::{
    generate_perturbation_pair, generate_procedural_puzzle, procedural_reference_solution,
    verify_integer_answer, ProceduralPuzzle,
};
use thinking_core::verify::patcher::{apply_patch_in_memory, parse_multi_file_patch, patch_diff_ratio};

#[test]
fn radix_kv_reuses_unchanged_prefix_pages_across_turns() {
    let mut kv = RadixKvCache::new(4, 16);
    let turn1: Vec<u32> = (1..=12).collect();
    let m1 = kv.match_and_insert(&turn1);
    assert_eq!(m1.matched_tokens, 0);
    assert_eq!(kv.cached_page_count(), 3);

    // Edit only the tail page: first 8 tokens (2 pages) must hit cache with zero re-prefill.
    let mut turn2 = turn1.clone();
    turn2[9] = 999;
    let m2 = kv.match_and_insert(&turn2);
    assert_eq!(m2.matched_tokens, 8);
    assert_eq!(m2.delta_start, 8);
    assert_eq!(m2.page_ids.len(), 2);
}

#[test]
fn procedural_parity_reference_solution_is_verified_and_derived() {
    for seed in 0..300u64 {
        let puzzle = generate_procedural_puzzle(seed);
        let solution = procedural_reference_solution(&puzzle)
            .unwrap_or_else(|| panic!("seed {seed}: parity puzzle must have a worked solution"));
        assert!(
            verify_integer_answer(&solution, puzzle.exact_answer).passed,
            "seed {seed}: solution must verify against {}; got {solution}",
            puzzle.exact_answer
        );
        assert!(
            solution.ends_with(&format!("The answer is {}.", puzzle.exact_answer)),
            "seed {seed}: solution must end with the exact canonical answer"
        );
        assert!(
            solution.contains("parity") && solution.len() > 80,
            "seed {seed}: solution must explain the parity derivation, not just the number"
        );
    }

    let other = ProceduralPuzzle {
        task: Task {
            id: "non-parity".to_string(),
            kind: TaskKind::MathLogic,
            prompt: "What is 2+2? Reply with the integer.".to_string(),
            expected_signal: Some("4".to_string()),
        },
        exact_answer: 4,
    };
    assert!(
        procedural_reference_solution(&other).is_none(),
        "non-parity families must fall back to the bare canonical answer"
    );
}

#[test]
fn pld_drafter_returns_fixed_gamma_window_for_static_hip_graph() {
    let drafter = PromptLookupDrafter::new(4, 0);
    // Repeated code pattern: [10, 20, 30, 40, 50, 60] followed by [10, 20, 30]
    let history = vec![10, 20, 30, 40, 50, 60, 70, 10, 20, 30];
    let (draft, valid) = drafter.draft_fixed_window(&history);
    assert_eq!(draft.len(), 4);
    assert_eq!(valid, 4);
    assert_eq!(draft, vec![40, 50, 60, 70]);

    // When no n-gram matches, still pads to exact gamma=4 so Graph 2 never recompiles.
    let (no_match, valid0) = drafter.draft_fixed_window(&[1, 2, 3, 4]);
    assert_eq!(no_match.len(), 4);
    assert_eq!(valid0, 0);
    assert_eq!(no_match, vec![0, 0, 0, 0]);
}

#[test]
fn multi_file_surgical_patcher_applies_atomically_and_rejects_ambiguity() {
    let mut files = HashMap::new();
    files.insert("src/a.rs".to_string(), "fn add(x: i32) -> i32 {\n    x + 1\n}\n".to_string());
    files.insert("src/b.rs".to_string(), "fn call() -> i32 {\n    add(2)\n}\n".to_string());

    let raw = "\
FILE: src/a.rs
<<<<<<< SEARCH
    x + 1
=======
    x + 2
>>>>>>> REPLACE
FILE: src/b.rs
<<<<<<< SEARCH
    add(2)
=======
    add(3)
>>>>>>> REPLACE";

    let patch = parse_multi_file_patch(raw).unwrap();
    assert_eq!(patch.hunks.len(), 2);
    let updated = apply_patch_in_memory(&files, &patch).unwrap();
    assert!(updated["src/a.rs"].contains("x + 2"));
    assert!(updated["src/b.rs"].contains("add(3)"));
    assert!(patch_diff_ratio(&files, &updated) < 0.5);

    // Rejects missing SEARCH target cleanly.
    let bad = parse_multi_file_patch("FILE: src/a.rs\n<<<<<<< SEARCH\nmissing\n=======\nok\n>>>>>>> REPLACE").unwrap();
    assert!(apply_patch_in_memory(&files, &bad).is_err());
}

#[test]
fn procedural_math_perturbation_and_zpd_curriculum_guards() {
    let p = generate_procedural_puzzle(42);
    assert!(verify_integer_answer(&format!("Answer: {}", p.exact_answer), p.exact_answer).passed);
    assert!(!verify_integer_answer("Answer: -999", p.exact_answer).passed);

    let (p_strict, p_inclusive) = generate_perturbation_pair(100);
    assert!(p_strict.task.prompt.contains(" < "));
    assert!(p_inclusive.task.prompt.contains(" <= "));

    assert!(!is_in_zpd_frontier(0, 4));
    assert!(is_in_zpd_frontier(2, 4));
    assert!(!is_in_zpd_frontier(4, 4));

    // Renamed-variable clones share the exact same structural fingerprint.
    assert_eq!(
        structural_fingerprint("fn foo(a: i32) -> i32 { a + 1 }"),
        structural_fingerprint("fn bar(x: i32) -> i32 { x + 1 }")
    );

    let mut filter = CurriculumFilter::new();
    assert!(filter.accept_candidate("fn foo(x) { x + 1 }", true, 2, 4).is_err());
    assert!(filter.accept_candidate("fn foo(x) { x + 1 }", false, 2, 4).is_ok());
    assert!(filter.accept_candidate("fn bar(y) { y + 1 }", false, 2, 4).is_err());
}

#[test]
fn stateful_o1_pld_drafter_indexes_incrementally_and_drafts_fixed_window() {
    let mut drafter = PromptLookupDrafter::new(4, 0);
    drafter.push_slice(&[10, 20, 30, 40, 50, 60, 70, 10, 20, 30]);
    let (draft, valid) = drafter.draft_from_index();
    assert_eq!(draft, vec![40, 50, 60, 70]);
    assert_eq!(valid, 4);

    drafter.reset();
    drafter.push_slice(&[1, 2, 3, 4]);
    let (empty, valid0) = drafter.draft_from_index();
    assert_eq!(empty, vec![0, 0, 0, 0]);
    assert_eq!(valid0, 0);
}
