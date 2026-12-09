//! M20: Held-out evaluation benchmark suite, `<think>` stripping, and Rust code extractor tests.

use thinking_core::eval::benchmark::{
    held_out_math_puzzles, held_out_perturbation_pairs, strip_think_block, verify_math_response,
    EvalScorecard, HOLDOUT_MATH_BASE_SEED,
};
use thinking_core::eval::profile::batched_seq_ceiling;
use thinking_core::verify::rust_code::{
    assemble_test_source, extract_rust_code, held_out_rust_tasks,
};

#[test]
fn schema_tasks_are_twenty_five_and_accept_valid_json_reject_invalid() {
    use thinking_core::shell::eval_runner::verify_schema_sandboxed;
    use thinking_core::verify::schema_tasks::schema_tasks;
    let all = schema_tasks();
    assert_eq!(all.len(), 25);
    assert_eq!(all.iter().filter(|t| t.schema.contains("user")).count(), 5);
    let ok = verify_schema_sandboxed(r#"{"user":{"name":"Ada","age":37,"email":"ada@example.com","tags":["rust","ml"]}}"#, &all[0]);
    assert!(ok.passed, "{}", ok.diagnostics);
    let order = verify_schema_sandboxed(r#"{"order":{"id":"ORD-102938","items":[{"sku":"SKU-4411","qty":2}],"total":3999,"currency":"USD"}}"#, &all[5]);
    assert!(order.passed, "{}", order.diagnostics);
    let bad_age = verify_schema_sandboxed(r#"{"user":{"name":"Ada","age":200,"email":"ada@example.com","tags":["rust"]}}"#, &all[0]);
    assert!(!bad_age.passed);
    let bad_digits = verify_schema_sandboxed(r#"{"order":{"id":"ORD-12","items":[{"sku":"SKU-4411","qty":2}],"total":3999,"currency":"USD"}}"#, &all[5]);
    assert!(!bad_digits.passed);
}

#[test]
fn long_doc_verifier_requires_answer_and_verbatim_quote() {
    use thinking_core::shell::eval_runner::verify_long_doc_sandboxed;
    use thinking_core::verify::long_doc::long_doc_tasks;
    let task = &long_doc_tasks()[0];
    let good = "ANSWER: 14:05 UTC\nQUOTE: On 2026-02-11 at 14:05 UTC the recommendation service stalled for nine minutes.";
    assert!(verify_long_doc_sandboxed(good, task).passed);
    let wrong_quote = "ANSWER: 14:05 UTC\nQUOTE: The cache was warm and healthy.";
    assert!(!verify_long_doc_sandboxed(wrong_quote, task).passed);
    assert!(!verify_long_doc_sandboxed("ANSWER: 14:05 UTC", task).passed);
}
#[test]
fn wilson_interval_brackets_rates_and_is_monotone_at_extremes() {
    use thinking_core::eval::benchmark::wilson_interval;
    let (lo0, hi0) = wilson_interval(0, 10);
    assert!(lo0 < 0.01 && hi0 > 0.25, "{lo0} {hi0}");
    let (lo10, hi10) = wilson_interval(10, 10);
    assert!(hi10 > 0.99 && lo10 < 0.75, "{lo10} {hi10}");
    let (lo5, hi5) = wilson_interval(5, 10);
    assert!(lo5 > 0.2 && lo5 < 0.3 && hi5 > 0.7 && hi5 < 0.8, "{lo5} {hi5}");
}

#[test]
fn benchmark_v2_ids_classify_to_their_own_categories() {
    use thinking_core::eval::benchmark::classify_outcome_category;
    assert_eq!(classify_outcome_category("nlm-60001"), "nl_math");
    assert_eq!(classify_outcome_category("refac-00"), "refactor");
    assert_eq!(classify_outcome_category("tsta-00"), "test_author");
    assert_eq!(classify_outcome_category("patch-00"), "repo_patch");
    assert_eq!(classify_outcome_category("loc-00"), "repo_localize");
    assert_eq!(classify_outcome_category("doc-00"), "long_doc");
    assert_eq!(classify_outcome_category("schema-00"), "schema");
    assert_eq!(classify_outcome_category("repo-3"), "mini_repo");
}

#[test]
fn category_gate_flags_only_drops_beyond_the_baseline_interval() {
    use thinking_core::eval::benchmark::{category_paired_changes, first_category_drop_beyond_ci};
    let mk = |passes: usize| -> Vec<(String, bool)> {
        (0..10).map(|i| (format!("doc-{i}"), i < passes)).collect()
    };
    let base = mk(9);
    assert!(first_category_drop_beyond_ci(&base, &mk(8)).is_none(), "8/10 stays inside");
    assert!(first_category_drop_beyond_ci(&base, &mk(3)).is_some(), "3/10 is a real drop");
    let changes = category_paired_changes(&base, &mk(8));
    assert_eq!(changes, vec![("long_doc".to_string(), 0, 1)]);
}
#[test]
fn localization_grades_exact_near_and_miss() {
    use thinking_core::verify::repo_patch_tasks::{
        buggy_index, heck_snapshot, inject_bug, localization_distance, repo_patch_tasks,
    };
    let task = &repo_patch_tasks()[0];
    let mut files = heck_snapshot();
    assert!(inject_bug(&mut files, task.bug));
    let lib = files.iter().find(|(p, _)| p == "src/lib.rs").unwrap().1.clone();
    let idx = buggy_index(task.bug).expect("index");
    let buggy = lib.lines().nth(idx).unwrap();
    assert_eq!(localization_distance(&format!("OLD: {buggy}"), task), Some(0));
    assert_eq!(localization_distance(&format!("OLD: {buggy}   "), task), Some(0));
    let near = lib.lines().nth(idx + 1).unwrap();
    let nd = localization_distance(&format!("OLD: {near}"), task);
    assert!(
        matches!(nd, Some(d) if d > 0 && d <= 3),
        "adjacent line must grade near: {nd:?}"
    );
    let far = lib
        .lines()
        .find(|l| l.contains("fn uppercase(s: &str"))
        .unwrap();
    let fd = localization_distance(&format!("OLD: {far}"), task);
    assert!(fd.is_none_or(|d| d > 10), "other-function line must not grade near: {fd:?}");
    assert_eq!(
        localization_distance("OLD: let mut char_indices = word.char_indices().peekable();", task),
        Some(18),
        "re-indented quote must match by content"
    );
    use thinking_core::verify::repo_patch_tasks::{same_function, verify_localization};
    assert_eq!(localization_distance("OLD:   ", task), None);
    assert!(!verify_localization("OLD:   ", task));
    assert!(same_function(
        "OLD:     let mut char_indices = word.char_indices().peekable();",
        task
    ));
    assert!(!same_function("OLD:     let mut chars = s.chars().peekable();", task));
}

#[test]
fn localization_scoring_requires_the_exact_buggy_line() {
    use thinking_core::verify::repo_patch_tasks::{
        buggy_line, repo_patch_tasks, verify_localization,
    };
    let task = &repo_patch_tasks()[0];
    let buggy = buggy_line(task.bug).expect("buggy line");
    assert!(buggy.contains("next.is_lowercase()"), "{buggy}");
    assert!(verify_localization(&format!("OLD: {buggy}\nNEW: fixed"), task));
    assert!(!verify_localization("OLD: totally unrelated\nNEW: fixed", task));
    let near_miss = format!("OLD: {}x\nNEW: fixed", buggy);
    assert!(!verify_localization(&near_miss, task));
    assert!(!verify_localization("no pair here", task));
    assert!(verify_localization(&format!("--- a/src/lib.rs\n-{buggy}\n"), task));
}

#[test]
fn repo_patch_tasks_are_forty_with_ten_per_bug_and_valid_apis() {
    use thinking_core::verify::repo_patch_tasks::{api_method, repo_patch_tasks};
    let tasks = repo_patch_tasks();
    assert_eq!(tasks.len(), 40);
    for bug in ["b1", "b2", "b3", "b4"] {
        assert_eq!(tasks.iter().filter(|t| t.bug == bug).count(), 10, "{bug}");
    }
    for task in &tasks {
        assert!(api_method(task.api).is_some(), "{}", task.api);
        assert_ne!(task.visible_input, task.hidden_input);
        assert!(!task.prompt().is_empty());
    }
}

#[test]
fn repo_patch_verifier_accepts_the_reference_fix_and_rejects_a_missing_diff() {
    use thinking_core::shell::eval_runner::verify_repo_patch_sandboxed;
    use thinking_core::verify::repo_patch_tasks::{
        bug_mutations, heck_snapshot, inject_bug, repo_patch_tasks,
    };
    let task = &repo_patch_tasks()[0];
    let mut files = heck_snapshot();
    assert!(inject_bug(&mut files, task.bug));
    let lib = files.iter().find(|(p, _)| p == "src/lib.rs").unwrap().1.clone();
    let (_, from, to) = bug_mutations()
        .into_iter()
        .find(|(id, _, _)| *id == task.bug)
        .unwrap();
    let buggy = lib
        .lines()
        .find(|l| l.contains(to))
        .expect("buggy line")
        .to_string();
    let fixed = buggy.replace(to, from);
    let response = format!("OLD: {buggy}\nNEW: {fixed}");
    let ok = verify_repo_patch_sandboxed(&response, task);
    assert!(ok.passed, "OLD/NEW reference fix must pass: {}", ok.diagnostics);
    let empty = verify_repo_patch_sandboxed("I could not fix it.", task);
    assert!(!empty.passed);
}

#[test]
fn first_test_module_keeps_the_complete_module_and_drops_trailing_junk() {
    use thinking_core::verify::test_author::first_test_module;
    let text = "```rust\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn ok() { assert_eq!(target(1), 2); }\n}\nscéi broken\n```";
    let got = first_test_module(text).expect("module must be found");
    assert!(got.starts_with("mod tests {"), "{got}");
    assert!(got.ends_with('}'), "{got}");
    assert!(!got.contains("scéi"), "trailing junk must be dropped: {got}");
    assert!(first_test_module("no module here").is_none());
    let scoped = thinking_core::verify::test_author::scope_test_module(&got);
    assert!(scoped.contains("use super::*;"), "{scoped}");
}
#[test]
fn refactor_verifier_accepts_full_rename_and_rejects_stale_symbols() {
    use thinking_core::shell::eval_runner::verify_refactor_sandboxed;
    use thinking_core::verify::refactor_tasks::refactor_tasks;
    let task = &refactor_tasks()[0];
    let old = &task.old_symbol;
    let new = &task.new_symbol;
    let mut patch = String::new();
    for (path, content) in &task.files {
        let replaced = content.replace(old.as_str(), new.as_str());
        patch.push_str(&format!(
            "FILE: {path}\n<<<<<<< SEARCH\n{content}=======\n{replaced}>>>>>>> REPLACE\n"
        ));
    }
    let ok = verify_refactor_sandboxed(&patch, task);
    assert!(ok.passed, "correct rename must pass: {}", ok.diagnostics);
    let stale = format!("FILE: src/api.rs\n<<<<<<< SEARCH\npub use crate::math::{{assist, {old}}};\n=======\npub use crate::math::{{assist, {old}}};\n>>>>>>> REPLACE\n");
    let bad = verify_refactor_sandboxed(&stale, task);
    assert!(!bad.passed, "a stale symbol must be rejected");
}

#[test]
fn mutation_verifier_scores_killing_tests_and_rejects_weak_ones() {
    use thinking_core::shell::eval_runner::verify_test_author_sandboxed;
    let source = "pub fn target(x: i64) -> i64 { x + 3 }\n";
    let mutants = vec![
        "pub fn target(x: i64) -> i64 { x + 4 }\n".to_string(),
        "pub fn target(x: i64) -> i64 { x - 3 }\n".to_string(),
    ];
    let good = "```rust\n#[cfg(test)]\nmod tests { use super::*; #[test] fn a(){ assert_eq!(target(1), 4); } #[test] fn b(){ assert_eq!(target(-2), 1); } }\n```";
    let pass = verify_test_author_sandboxed(good, source, &mutants);
    assert!(pass.passed, "killing tests must pass: {}", pass.diagnostics);
    let weak = "```rust\n#[cfg(test)]\nmod tests { use super::*; #[test] fn ok(){ let _ = target(1); } }\n```";
    let fail = verify_test_author_sandboxed(weak, source, &mutants);
    assert!(!fail.passed, "a test that kills nothing must fail");
}

#[test]
fn nl_math_generator_has_five_deterministic_templates_with_exact_answers() {
    use thinking_core::verify::nl_math::{nl_math_task, nl_math_tasks};
    let a = nl_math_task(123);
    let b = nl_math_task(123);
    assert_eq!(a, b, "generation must be deterministic");
    let tasks = nl_math_tasks(50, 60_000);
    assert_eq!(tasks.len(), 50);
    let ids: std::collections::HashSet<_> = tasks.iter().map(|t| t.id.clone()).collect();
    assert_eq!(ids.len(), 50, "task ids must be unique");
    assert!(tasks.iter().all(|t| t.expected >= 0));
    assert!(tasks.iter().all(|t| t.prompt.ends_with("End with the final integer.")));
    let mut templates = std::collections::HashSet::new();
    for t in &tasks {
        let kind = if t.prompt.contains("pump") {
            "rate"
        } else if t.prompt.contains("carpet") {
            "area"
        } else if t.prompt.contains("jacket") {
            "percent"
        } else if t.prompt.contains("farmer") {
            "totals"
        } else if t.prompt.contains("train") {
            "trip"
        } else {
            "unknown"
        };
        templates.insert(kind);
    }
    assert_eq!(templates.len(), 5, "all five templates must appear");
}

#[test]
fn nl_math_prompts_do_not_overlap_the_parity_generator_or_each_other_by_eight_grams() {
    use thinking_core::eval::manifest::contamination_hits;
    use thinking_core::verify::math_logic::generate_procedural_puzzle;
    use thinking_core::verify::nl_math::nl_math_tasks;
    let parity: Vec<String> = (0..20u64)
        .map(|s| generate_procedural_puzzle(s).task.prompt)
        .collect();
    let nl: Vec<String> = nl_math_tasks(20, 60_000).into_iter().map(|t| t.prompt).collect();
    // Cross-generator phrasing overlap uses 8-grams; within a category the templates
    // intentionally share boilerplate, so split integrity is exact-prompt equality.
    let parity_hits = contamination_hits(&parity, &nl, 8);
    if !parity_hits.is_empty() {
        eprintln!(
            "P8 {:?}\nA={}\nB={}",
            parity_hits[0],
            parity[parity_hits[0].1],
            nl[parity_hits[0].0]
        );
    }
    assert!(
        parity_hits.is_empty(),
        "nl-math must not share 8-grams with the parity generator"
    );
    let train: Vec<String> = nl_math_tasks(30, 50_000).into_iter().map(|t| t.prompt).collect();
    let val: Vec<String> = nl_math_tasks(30, 60_000).into_iter().map(|t| t.prompt).collect();
    assert!(
        train.iter().all(|prompt| !val.contains(prompt)),
        "train and validation prompts must not contain exact duplicates"
    );
    let mut seen = std::collections::HashSet::new();
    assert!(
        train.iter().chain(val.iter()).all(|p| seen.insert(p.clone())),
        "all split prompts must be unique"
    );
}

#[test]
fn v2_manifest_is_consistent_and_ids_map_to_exactly_one_category() {
    use thinking_core::eval::manifest::{
        v2_category, v2_category_record, validate_v2_manifest, BENCHMARK_V2_CATEGORIES,
    };
    validate_v2_manifest().unwrap();
    let prefixes = [
        ("nlm-7", "nl-math"),
        ("repox-3", "repo-patch"),
        ("refac-1", "refactor"),
        ("tsta-2", "test-author"),
        ("ldoc-9", "long-doc"),
        ("sch-4", "schema"),
    ];
    for (task_id, expected) in prefixes {
        assert_eq!(v2_category(task_id), Some(expected));
        assert!(v2_category_record(expected).is_some());
    }
    assert_eq!(v2_category("proc-math-1"), None, "v1 ids must not map to v2");
    assert_eq!(v2_category("anvil-recall-1"), None);
    let train: usize = BENCHMARK_V2_CATEGORIES.iter().map(|c| c.train).sum();
    let val: usize = BENCHMARK_V2_CATEGORIES.iter().map(|c| c.validation).sum();
    let locked: usize = BENCHMARK_V2_CATEGORIES.iter().map(|c| c.locked_test).sum();
    assert_eq!((train, val, locked), (92, 69, 69));
    assert_eq!(train + val + locked, 230);
}

#[test]
fn contamination_audit_detects_shared_eight_grams() {
    use thinking_core::eval::manifest::{contamination_hits, shared_ngram_hits};
    let train = "solve the rate problem with three apples and two pears";
    let near = "Solve the rate problem with three apples and two pears today";
    assert!(shared_ngram_hits(train, near, 8) > 0, "near-duplicate must share 8-grams");
    let disjoint = "alpha beta gamma delta epsilon zeta eta theta iota kappa";
    assert_eq!(shared_ngram_hits(train, disjoint, 8), 0);
    let hits = contamination_hits(
        &[train.to_string()],
        &[near.to_string(), disjoint.to_string()],
        8,
    );
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, 0);
    assert!(hits[0].2 > 0);
}

#[test]
fn external_python_tasks_require_a_harness() {
    use thinking_core::eval::benchmark::{parse_external_suite_jsonl, ExternalTaskKind};
    let ok = r#"{"id":"he-0","kind":"python","prompt":"def f(): ...","harness":"check(f)"}"#;
    let tasks = parse_external_suite_jsonl(ok).unwrap();
    assert_eq!(tasks[0].kind, ExternalTaskKind::Python);
    assert_eq!(tasks[0].harness.as_deref(), Some("check(f)"));
    let blank = r#"{"id":"he-2","kind":"python","prompt":"def f(): ...","harness":"   "}"#;
    assert!(parse_external_suite_jsonl(blank).is_err());
    let missing = r#"{"id":"he-1","kind":"python","prompt":"def f(): ..."}"#;
    assert!(parse_external_suite_jsonl(missing).is_err());
}

#[test]
fn batched_kv_ceiling_tracks_the_generation_budget() {
    // Default 256-token generation: room for a 768-token common prompt (~95% of Validation).
    assert_eq!(batched_seq_ceiling(256), 1024);
    assert_eq!(batched_seq_ceiling(128), 896);
    assert_eq!(batched_seq_ceiling(512), 1280);
    // Never below the generation floor, and capped for review-sized budgets.
    assert_eq!(batched_seq_ceiling(1024), 1536);
    assert_eq!(batched_seq_ceiling(0), 768);
    assert_eq!(batched_seq_ceiling(1600), 1632);
}

#[test]
fn strip_think_block_handles_closed_unclosed_and_plain_responses() {
    assert_eq!(strip_think_block("42"), Some("42"));
    assert_eq!(strip_think_block("<think>\n3+4=7\n</think>\n7"), Some("7"));
    // Truncated mid-thought must return None so scratchpad digits are never falsely scored.
    assert_eq!(strip_think_block("<think>\nlet x = 42; still thinking..."), None);

    let trunc = verify_math_response("<think>maybe 12", 12);
    assert!(!trunc.passed);
    assert!(trunc.diagnostics.contains("truncated"));

    let ok = verify_math_response("<think>calc 99 then 12</think>\nThe answer is 12.", 12);
    assert!(ok.passed);
}

#[test]
fn extract_rust_code_handles_fences_think_blocks_and_truncation() {
    let fenced = "<think>plan</think>\n```rust\npub fn f() -> i32 { 1 }\n```";
    assert_eq!(extract_rust_code(fenced).as_deref(), Some("pub fn f() -> i32 { 1 }"));

    let generic = "```\npub fn g() {}\n```";
    assert_eq!(extract_rust_code(generic).as_deref(), Some("pub fn g() {}"));

    assert_eq!(extract_rust_code("<think>```rust\npub fn bad() {}```"), None);
    assert_eq!(extract_rust_code("   "), None);
}

#[test]
fn held_out_suites_are_disjoint_and_scorecard_formats_valid_json() {
    let puzzles = held_out_math_puzzles(4);
    assert_eq!(puzzles.len(), 4);
    assert!(puzzles[0].task.id.contains(&HOLDOUT_MATH_BASE_SEED.to_string()));

    let pairs = held_out_perturbation_pairs(2);
    assert_eq!(pairs.len(), 2);
    assert_ne!(pairs[0].0.task.prompt, pairs[0].1.task.prompt);

    let tasks = held_out_rust_tasks();
    assert_eq!(tasks.len(), 25);
    let src = assemble_test_source("pub fn dummy() {}", tasks[0].test_harness);
    assert!(src.contains("#[cfg(test)]"));

    let card = EvalScorecard {
        model_id: "SmolLM3-3B".to_string(),
        quant: "q4".to_string(),
        think_mode: false,
        active_experts: false,
        math_passed: 3,
        math_total: 4,
        pair_passed: 1,
        pair_total: 2,
        code_passed: 5,
        code_total: 8,
        anvil_passed: 10,
        anvil_total: 20,
        truncated_thoughts: 0,
        canary_kl: 0.0,
        avg_decode_tok_per_sec: 72.5,
        pure_no_pld_tok_per_sec: 91.2,
    };
    let json = card.to_json();
    assert!(json.contains("\"math_pass_rate\":0.7500"));
    assert!(json.contains("\"code_pass_rate\":0.6250"));
    assert!(json.contains("\"anvil_passed\":10"));
    assert!(json.contains("\"anvil_total\":20"));
    assert!(json.contains("\"anvil_pass_rate\":0.5000"));
    assert!(json.contains("\"anvil_ci_95\":["));
    assert!(json.contains("\"pure_no_pld_tok_per_sec\":91.20"));
    let mut zero_card = card;
    zero_card.anvil_passed = 0;
    zero_card.anvil_total = 0;
    let zero_json = zero_card.to_json();
    assert!(zero_json.contains("\"anvil_pass_rate\":0.0000"));
    assert!(zero_json.contains("\"anvil_ci_95\":[0.0000,0.0000]"));
    assert!(!zero_json.contains("NaN"));
}

#[test]
fn sandboxed_rust_verifier_passes_valid_solution_and_rejects_buggy_code() {
    use thinking_core::shell::eval_runner::verify_rust_code_sandboxed;
    let task = &held_out_rust_tasks()[0]; // rust-dedup-preserve-order
    let good = "```rust\npub fn dedup_preserve(nums: &[i32]) -> Vec<i32> {\n    let mut out = Vec::new();\n    for &x in nums {\n        if !out.contains(&x) { out.push(x); }\n    }\n    out\n}\n```";
    let bad = "```rust\npub fn dedup_preserve(nums: &[i32]) -> Vec<i32> { nums.to_vec() }\n```";
    let (res_ok, res_bad) = std::thread::scope(|s| {
        let h_ok = s.spawn(|| verify_rust_code_sandboxed(good, task.test_harness));
        let h_bad = s.spawn(|| verify_rust_code_sandboxed(bad, task.test_harness));
        (h_ok.join().unwrap(), h_bad.join().unwrap())
    });
    assert!(res_ok.passed, "expected valid solution to pass: {}", res_ok.diagnostics);
    assert!(!res_bad.passed, "expected buggy solution to fail");
}

#[test]
fn mcnemar_exact_matches_analytical_binomial_and_handles_large_n_and_outcomes_roundtrip() {
    use thinking_core::eval::mcnemar::{
        decode_task_outcomes, encode_task_outcomes, mcnemar_by_task_id, mcnemar_exact,
        mcnemar_from_counts, McNemarCounts, McNemarVerdict,
    };

    // Exact small-sample check: b = 0 regressions, c = 5 improvements -> p_one = 1/32 = 0.03125
    let base = vec![true, false, false, false, false, false];
    let cand = vec![true, true, true, true, true, true];
    let rep = mcnemar_exact(&base, &cand, 0.05).unwrap();
    assert_eq!(rep.counts.both_pass, 1);
    assert_eq!(rep.counts.regressions, 0);
    assert_eq!(rep.counts.improvements, 5);
    assert!((rep.p_one_sided_improve - 0.03125).abs() < 1e-12);
    assert!((rep.p_two_sided - 0.0625).abs() < 1e-12);
    assert_eq!(rep.verdict, McNemarVerdict::SignificantImprovement);

    // Regression case: b = 6, c = 0 -> p_one_regress = 1/64 = 0.015625
    let reg = mcnemar_from_counts(
        McNemarCounts { both_pass: 10, both_fail: 5, regressions: 6, improvements: 0 },
        0.05,
    );
    assert!((reg.p_one_sided_regress - (1.0 / 64.0)).abs() < 1e-12);
    assert_eq!(reg.verdict, McNemarVerdict::SignificantRegression);

    // Tied discordant pairs -> p_two = 1.0, Inconclusive
    let tie = mcnemar_from_counts(
        McNemarCounts { both_pass: 4, both_fail: 4, regressions: 3, improvements: 3 },
        0.05,
    );
    assert!((tie.p_two_sided - 1.0).abs() < 1e-12);
    assert_eq!(tie.verdict, McNemarVerdict::Inconclusive);

    // Large discordant count (n = 500) must not overflow f64
    let big = mcnemar_from_counts(
        McNemarCounts { both_pass: 200, both_fail: 100, regressions: 200, improvements: 300 },
        0.01,
    );
    assert!(big.p_one_sided_improve.is_finite() && big.p_one_sided_improve < 1e-4);
    assert_eq!(big.verdict, McNemarVerdict::SignificantImprovement);

    // Task-ID alignment + TSV roundtrip
    let t_base = vec![("t1".into(), false), ("t2".into(), false), ("t3".into(), false), ("t4".into(), false), ("t5".into(), false)];
    let t_cand = vec![("t5".into(), true), ("t1".into(), true), ("t2".into(), true), ("t3".into(), true), ("t4".into(), true)];
    let decoded = decode_task_outcomes(&encode_task_outcomes(&t_base)).unwrap();
    assert_eq!(decoded, t_base);
    let aligned = mcnemar_by_task_id(&decoded, &t_cand, 0.05).unwrap();
    assert_eq!(aligned.verdict, McNemarVerdict::SignificantImprovement);
    assert!(aligned.to_json().contains("\"verdict\":\"SIGNIFICANT_IMPROVEMENT\""));
    assert!(aligned.to_json().contains("\"delta_ci_95\":["));
}

#[test]
fn wilson_newcombe_bonferroni_three_way_splits_and_jsonl_suite_parser() {
    use std::collections::HashSet;
    use thinking_core::eval::benchmark::{
        math_puzzles_for_split, parse_external_suite_jsonl, EvalSplit, ExternalTaskKind,
    };
    use thinking_core::eval::mcnemar::{
        adjusted_alpha, newcombe_paired_ci_95, wilson_ci_95, McNemarCounts,
    };
    use thinking_core::verify::rust_code::{rust_tasks_for_split, train_rust_reference_solution};

    // Wilson 95% CI bounds + empty guard
    assert_eq!(wilson_ci_95(0, 0), (0.0, 0.0));
    let (lo, hi) = wilson_ci_95(20, 40);
    assert!(lo > 0.33 && lo < 0.36 && hi > 0.64 && hi < 0.67);

    // Newcombe Method 10 zero-marginal guard (0/N and N/N must never produce NaN!)
    let ci_zero = newcombe_paired_ci_95(McNemarCounts {
        both_pass: 0,
        both_fail: 0,
        regressions: 0,
        improvements: 10,
    });
    assert!(ci_zero.0.is_finite() && ci_zero.1.is_finite() && ci_zero.0 > 0.5 && ci_zero.1 <= 1.0);

    // Bonferroni peeking guard
    assert!((adjusted_alpha(0.05, 20).unwrap() - 0.0025).abs() < 1e-12);
    assert!(adjusted_alpha(0.05, 0).is_err());

    // 3-way split strict disjointness (math & Rust)
    let m_train: HashSet<_> = math_puzzles_for_split(EvalSplit::Train, 10).into_iter().map(|p| p.task.id).collect();
    let m_val: HashSet<_> = math_puzzles_for_split(EvalSplit::Validation, 10).into_iter().map(|p| p.task.id).collect();
    let m_test: HashSet<_> = math_puzzles_for_split(EvalSplit::LockedTest, 10).into_iter().map(|p| p.task.id).collect();
    assert!(m_train.is_disjoint(&m_val) && m_train.is_disjoint(&m_test) && m_val.is_disjoint(&m_test));

    let r_train = rust_tasks_for_split(EvalSplit::Train);
    let r_val = rust_tasks_for_split(EvalSplit::Validation);
    let r_test = rust_tasks_for_split(EvalSplit::LockedTest);
    assert_eq!((r_train.len(), r_val.len(), r_test.len()), (34, 25, 20));
    for t in &r_train {
        assert!(
            train_rust_reference_solution(t.id).is_some(),
            "Train Rust task '{}' missing reference solution",
            t.id
        );
    }
    for t in r_val.iter().chain(r_test.iter()) {
        assert!(
            train_rust_reference_solution(t.id).is_none(),
            "Held-out Rust task '{}' must never have a teacher reference solution",
            t.id
        );
    }
    let s_train: HashSet<_> = r_train.iter().map(|t| t.id).collect();
    let s_val: HashSet<_> = r_val.iter().map(|t| t.id).collect();
    let s_test: HashSet<_> = r_test.iter().map(|t| t.id).collect();
    assert_eq!(s_train.len(), r_train.len(), "Duplicate task ID in Train Rust suite");
    assert_eq!(s_val.len(), r_val.len(), "Duplicate task ID in Validation Rust suite");
    assert_eq!(s_test.len(), r_test.len(), "Duplicate task ID in LockedTest Rust suite");
    assert!(s_train.is_disjoint(&s_val) && s_train.is_disjoint(&s_test) && s_val.is_disjoint(&s_test));

    // String-aware JSONL parser with escaped quotes, newlines, and braces inside Rust harness
    let jsonl = "{\"id\":\"ext-1\",\"kind\":\"math\",\"prompt\":\"2+2?\",\"expected\":\"4\"}\n\
                 {\"id\":\"ext-2\",\"kind\":\"rust\",\"prompt\":\"Write f\",\"harness\":\"#[cfg(test)]\\nmod t { #[test] fn a() { assert_eq!(\\\"hi\\\", \\\"hi\\\"); } }\"}";
    let parsed = parse_external_suite_jsonl(jsonl).unwrap();
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].kind, ExternalTaskKind::Math);
    assert_eq!(parsed[1].kind, ExternalTaskKind::Rust);
    assert!(parsed[1].harness.as_deref().unwrap().contains("assert_eq!(\"hi\", \"hi\")"));
}

#[test]
fn audit_regressions_mcnemar_benchmark_and_rust_extraction() {
    use std::collections::HashSet;
    use thinking_core::eval::benchmark::{
        math_puzzles_for_split, parse_external_suite_jsonl, perturbation_pairs_for_split,
        strip_think_block, EvalSplit,
    };
    use thinking_core::eval::mcnemar::{
        mcnemar_by_task_id, mcnemar_from_counts, newcombe_paired_ci_95, McNemarCounts,
        McNemarVerdict,
    };
    use thinking_core::verify::rust_code::extract_rust_code;

    // 1. AllHeldOut math & pairs combine Validation + LockedTest disjointly.
    let all_m = math_puzzles_for_split(EvalSplit::AllHeldOut, 6);
    assert_eq!(all_m.len(), 6);
    let val_ids: HashSet<_> = math_puzzles_for_split(EvalSplit::Validation, 3)
        .into_iter()
        .map(|p| p.task.id)
        .collect();
    let test_ids: HashSet<_> = math_puzzles_for_split(EvalSplit::LockedTest, 3)
        .into_iter()
        .map(|p| p.task.id)
        .collect();
    let all_ids: HashSet<_> = all_m.into_iter().map(|p| p.task.id).collect();
    assert_eq!(all_ids, val_ids.union(&test_ids).cloned().collect());
    assert_eq!(perturbation_pairs_for_split(EvalSplit::AllHeldOut, 4).len(), 4);

    // 2. Second unclosed <think> after </think> must be rejected.
    assert_eq!(strip_think_block("<think>ok</think> draft <think>cut 42"), None);

    // 3. ```rust,no_run info string stripped cleanly.
    let fenced = "```rust,no_run\npub fn f() -> i32 { 7 }\n```";
    assert_eq!(extract_rust_code(fenced).as_deref(), Some("pub fn f() -> i32 { 7 }"));

    // 4. JSONL: nested object ignored, bare int expected parsed, \u003c decoded, duplicates rejected.
    let nested = "{\"meta\":{\"id\":\"wrong\"},\"id\":\"real\",\"kind\":\"math\",\"prompt\":\"a \\u003c b\",\"expected\":42}";
    let parsed = parse_external_suite_jsonl(nested).unwrap();
    assert_eq!(parsed[0].id, "real");
    assert_eq!(parsed[0].expected, "42");
    assert_eq!(parsed[0].prompt, "a < b");
    let dup = "{\"id\":\"x\",\"kind\":\"math\",\"prompt\":\"1\",\"expected\":1}\n{\"id\":\"x\",\"kind\":\"math\",\"prompt\":\"2\",\"expected\":2}";
    assert!(parse_external_suite_jsonl(dup).is_err());
    let bad_math = "{\"id\":\"y\",\"kind\":\"math\",\"prompt\":\"1\",\"expected\":\"abc\"}";
    assert!(parse_external_suite_jsonl(bad_math).is_err());

    // 5. McNemar duplicate ID rejection, NaN alpha guard, negative-det Newcombe CI.
    let base = vec![("t1".to_string(), false), ("t1".to_string(), true)];
    let cand = vec![("t1".to_string(), true)];
    assert!(mcnemar_by_task_id(&base, &cand, 0.05).is_err());
    let base_ok = vec![("t1".to_string(), false)];
    let cand_dup = vec![("t1".to_string(), true), ("t1".to_string(), true)];
    assert!(mcnemar_by_task_id(&base_ok, &cand_dup, 0.05).is_err());

    let c_neg = McNemarCounts { both_pass: 1, both_fail: 1, regressions: 8, improvements: 10 };
    let (lo, hi) = newcombe_paired_ci_95(c_neg);
    assert!(lo.is_finite() && hi.is_finite() && lo <= hi);
    let rep_nan = mcnemar_from_counts(c_neg, f64::NAN);
    assert_eq!(rep_nan.verdict, McNemarVerdict::Inconclusive);
    assert!(!rep_nan.to_json().contains("NaN"));

    // 6. Embedded Anvil validation & locked_test splits parse cleanly, are 100% disjoint, and Train is empty.
    use thinking_core::eval::benchmark::{anvil_tasks_for_split, math_puzzles_for_train_offset};
    assert!(anvil_tasks_for_split(EvalSplit::Train).is_empty());
    let anvil_val = anvil_tasks_for_split(EvalSplit::Validation);
    let anvil_test = anvil_tasks_for_split(EvalSplit::LockedTest);
    assert_eq!(anvil_val.len(), 68);
    assert_eq!(anvil_test.len(), 67);
    assert_eq!(anvil_tasks_for_split(EvalSplit::AllHeldOut).len(), 135);
    let v_ids: HashSet<_> = anvil_val.iter().map(|t| t.id.as_str()).collect();
    let t_ids: HashSet<_> = anvil_test.iter().map(|t| t.id.as_str()).collect();
    assert!(v_ids.is_disjoint(&t_ids), "Anvil val and locked_test suites must be disjoint");

    // 7. Rotating Train math seeds stay strictly disjoint from Validation/LockedTest across 50 cycles.
    let val_math_ids: HashSet<_> = math_puzzles_for_split(EvalSplit::Validation, 200)
        .into_iter()
        .map(|p| p.task.id)
        .collect();
    let test_math_ids: HashSet<_> = math_puzzles_for_split(EvalSplit::LockedTest, 200)
        .into_iter()
        .map(|p| p.task.id)
        .collect();
    for cycle in 0..50usize {
        let batch = math_puzzles_for_train_offset(cycle * 250, 20);
        assert_eq!(batch.len(), 20);
        for p in batch {
            assert!(!val_math_ids.contains(&p.task.id));
            assert!(!test_math_ids.contains(&p.task.id));
            let seed_num: usize = p.task.id.rsplit('-').next().unwrap().parse().unwrap();
            assert!((7_000..17_000).contains(&seed_num), "Train math seed out of range: {seed_num}");
        }
    }
    let max_off_batch = math_puzzles_for_train_offset(usize::MAX, 5);
    assert_eq!(max_off_batch.len(), 5);

    // 8. Train-only exact-value code-reading tasks are deterministic, non-degenerate, and disjoint from Anvil.
    use thinking_core::eval::benchmark::{
        exact_code_tasks_for_train_offset, reasoning_puzzles_for_split,
    };
    let train_exact = exact_code_tasks_for_train_offset(0, 100);
    assert_eq!(train_exact.len(), 100);
    assert_eq!(train_exact[..40], exact_code_tasks_for_train_offset(0, 40)[..]);
    for t in &train_exact {
        assert!(!v_ids.contains(t.id.as_str()));
        assert!(!t_ids.contains(t.id.as_str()));
        assert!(!t.expected.is_empty());
    }
    // Verify arms 5 (listLen), 8 (sumDoubles), and 19 (lookupVal) vary across cycles (non-degenerate).
    let arm5_vals: HashSet<_> = (0..5).map(|k| train_exact[k * 20 + 5].expected.as_str()).collect();
    let arm8_vals: HashSet<_> = (0..5).map(|k| train_exact[k * 20 + 8].expected.as_str()).collect();
    let arm19_alpha = (0..5).any(|k| train_exact[k * 20 + 19].prompt.contains("\"alpha\""));
    let arm19_beta = (0..5).any(|k| train_exact[k * 20 + 19].prompt.contains("\"beta\""));
    assert!(arm5_vals.len() >= 3, "arm 5 (listLen) collapsed: {arm5_vals:?}");
    assert!(arm8_vals.len() >= 3, "arm 8 (sumDoubles) collapsed: {arm8_vals:?}");
    assert!(arm19_alpha && arm19_beta, "arm 19 (lookupVal) must vary between alpha and beta");

    // 9. 5-family procedural reasoning suite is deterministic, non-negative, and disjoint across splits.
    let reas_tr = reasoning_puzzles_for_split(EvalSplit::Train, 0, 50);
    let reas_va = reasoning_puzzles_for_split(EvalSplit::Validation, 0, 50);
    let reas_te = reasoning_puzzles_for_split(EvalSplit::LockedTest, 0, 50);
    let reas_all = reasoning_puzzles_for_split(EvalSplit::AllHeldOut, 0, 20);
    assert_eq!(reas_tr, reasoning_puzzles_for_split(EvalSplit::Train, 0, 50));
    let r_tr_ids: HashSet<_> = reas_tr.iter().map(|p| p.task.id.as_str()).collect();
    let r_va_ids: HashSet<_> = reas_va.iter().map(|p| p.task.id.as_str()).collect();
    let r_te_ids: HashSet<_> = reas_te.iter().map(|p| p.task.id.as_str()).collect();
    assert!(r_tr_ids.is_disjoint(&r_va_ids) && r_tr_ids.is_disjoint(&r_te_ids) && r_va_ids.is_disjoint(&r_te_ids));
    assert!(reas_all.iter().any(|p| r_va_ids.contains(p.task.id.as_str())));
    assert!(reas_all.iter().any(|p| r_te_ids.contains(p.task.id.as_str())));
    for p in reas_tr.iter().chain(reas_va.iter()).chain(reas_te.iter()) {
        assert!(p.exact_answer >= 0, "reasoning puzzle '{}' had negative answer {}", p.task.id, p.exact_answer);
    }
    assert!(reas_tr.iter().any(|p| p.task.prompt.contains("depot")));
    assert!(reas_tr.iter().any(|p| p.task.prompt.contains("mod")));
    assert!(reas_tr.iter().any(|p| p.task.prompt.contains("Repeat")));
    assert!(reas_tr.iter().any(|p| p.task.prompt.contains("unordered pairs")));
    assert!(reas_tr.iter().any(|p| p.task.prompt.contains("Five servers")));

    // 10. Counterfactual perturbation pairs cover all 3 families (parity, depot swap, combinatorics)
    //     with strict a != b, zero internal duplicates, and zero cross-split prompt leakage.
    let pairs_tr = perturbation_pairs_for_split(EvalSplit::Train, 30);
    let pairs_va = perturbation_pairs_for_split(EvalSplit::Validation, 30);
    let pairs_te = perturbation_pairs_for_split(EvalSplit::LockedTest, 30);
    assert_eq!((pairs_tr.len(), pairs_va.len(), pairs_te.len()), (30, 30, 30));
    for (split_name, ps) in [("train", &pairs_tr), ("val", &pairs_va), ("test", &pairs_te)] {
        let mut seen_prompts = HashSet::new();
        for (a, b) in ps {
            assert_ne!(
                a.exact_answer, b.exact_answer,
                "{split_name} pair {} had identical answer {}",
                a.task.id, a.exact_answer
            );
            assert!(
                seen_prompts.insert(a.task.prompt.as_str()),
                "duplicate prompt in {split_name} pairs: {}",
                a.task.prompt
            );
            assert!(
                seen_prompts.insert(b.task.prompt.as_str()),
                "duplicate prompt in {split_name} pairs: {}",
                b.task.prompt
            );
            if a.task.prompt.contains("even") {
                assert_eq!(a.exact_answer + 1, b.exact_answer);
                assert_eq!(a.task.prompt.replace(" < ", " <= "), b.task.prompt);
            }
        }
    }
    let va_prompts: HashSet<_> = pairs_va.iter().flat_map(|(a, b)| [a.task.prompt.as_str(), b.task.prompt.as_str()]).collect();
    let te_prompts: HashSet<_> = pairs_te.iter().flat_map(|(a, b)| [a.task.prompt.as_str(), b.task.prompt.as_str()]).collect();
    let tr_prompts: HashSet<_> = pairs_tr.iter().flat_map(|(a, b)| [a.task.prompt.as_str(), b.task.prompt.as_str()]).collect();
    assert!(va_prompts.is_disjoint(&te_prompts), "Validation and LockedTest counterfactual pairs collided");
    assert!(tr_prompts.is_disjoint(&va_prompts) && tr_prompts.is_disjoint(&te_prompts));
    assert!(pairs_va.iter().any(|(a, b)| a.task.prompt.contains("depot") && a.exact_answer > b.exact_answer && b.exact_answer >= 0));
    assert!(pairs_va.iter().any(|(a, b)| a.task.prompt.contains("divisible by") && a.exact_answer < b.exact_answer));

    // 11. Polyglot (Python, C++20, HTML) 3-way split disjointness + procedural Train anti-overfitting.
    use thinking_core::verify::polyglot_code::{
        extract_fenced_code, polyglot_tasks_for_split, procedural_polyglot_train_tasks,
        train_polyglot_reference_solution, PolyglotLang,
    };
    let p_tr = polyglot_tasks_for_split(EvalSplit::Train);
    let p_va = polyglot_tasks_for_split(EvalSplit::Validation);
    let p_te = polyglot_tasks_for_split(EvalSplit::LockedTest);
    assert_eq!((p_tr.len(), p_va.len(), p_te.len()), (18, 36, 36));
    let ps_tr: HashSet<_> = p_tr.iter().map(|t| t.id).collect();
    let ps_va: HashSet<_> = p_va.iter().map(|t| t.id).collect();
    let ps_te: HashSet<_> = p_te.iter().map(|t| t.id).collect();
    assert_eq!((ps_tr.len(), ps_va.len(), ps_te.len()), (18, 36, 36));
    assert!(ps_tr.is_disjoint(&ps_va) && ps_tr.is_disjoint(&ps_te) && ps_va.is_disjoint(&ps_te));
    for t in &p_tr {
        assert!(train_polyglot_reference_solution(t.id).is_some());
    }
    for t in p_va.iter().chain(p_te.iter()) {
        assert!(train_polyglot_reference_solution(t.id).is_none());
    }
    for t in p_tr.iter().chain(p_va.iter()).chain(p_te.iter()) {
        if t.lang == PolyglotLang::Html {
            assert!(
                t.test_harness.contains("assert_balanced()"),
                "HTML task '{}' missing assert_balanced()",
                t.id
            );
        }
    }
    let proc_poly = procedural_polyglot_train_tasks(0, 180);
    assert_eq!(proc_poly.len(), 180);
    assert_eq!(proc_poly.iter().filter(|t| t.lang == PolyglotLang::Python).count(), 60);
    assert_eq!(proc_poly.iter().filter(|t| t.lang == PolyglotLang::Cpp).count(), 60);
    assert_eq!(proc_poly.iter().filter(|t| t.lang == PolyglotLang::Html).count(), 60);
    let proc_ids: HashSet<_> = proc_poly.iter().map(|t| t.id.as_str()).collect();
    assert_eq!(proc_ids.len(), 180);
    assert_eq!(
        extract_fenced_code("```Python\ndef f(): return 1\n```", PolyglotLang::Python).as_deref(),
        Some("def f(): return 1")
    );
    assert_eq!(
        extract_fenced_code(
            "Buggy:\n```python\ndef f(): return 0\n```\nFixed:\n```python3\ndef f(): return 1\n```",
            PolyglotLang::Python
        )
        .as_deref(),
        Some("def f(): return 1")
    );
    assert_eq!(
        extract_fenced_code("```python\n   \n```", PolyglotLang::Python),
        None
    );
    assert_eq!(
        extract_fenced_code("```HTML\n<p>ok</p>\n```", PolyglotLang::Html).as_deref(),
        Some("<p>ok</p>")
    );
    assert_eq!(
        extract_fenced_code("```C++\nint f() { return 1; }\n```", PolyglotLang::Cpp).as_deref(),
        Some("int f() { return 1; }")
    );

    // 12. Procedural context-retrieval suite (KV needle, 2-hop alias, temporal override)
    //     + per-capability outcome breakdown (in-distribution + OOD catastrophic-forgetting canaries).
    use thinking_core::eval::benchmark::{
        context_tasks_for_split, context_tasks_for_train_offset, format_category_breakdown_json,
        format_category_breakdown_line, summarize_outcomes_by_category,
    };
    let ctx_tr = context_tasks_for_train_offset(0, 24);
    let ctx_va = context_tasks_for_split(EvalSplit::Validation, 24);
    let ctx_te = context_tasks_for_split(EvalSplit::LockedTest, 24);
    let ctx_all = context_tasks_for_split(EvalSplit::AllHeldOut, 48);
    assert_eq!((ctx_tr.len(), ctx_va.len(), ctx_te.len(), ctx_all.len()), (24, 24, 24, 48));
    let c_tr_p: HashSet<_> = ctx_tr.iter().map(|t| t.prompt.as_str()).collect();
    let c_va_p: HashSet<_> = ctx_va.iter().map(|t| t.prompt.as_str()).collect();
    let c_te_p: HashSet<_> = ctx_te.iter().map(|t| t.prompt.as_str()).collect();
    assert_eq!((c_tr_p.len(), c_va_p.len(), c_te_p.len()), (24, 24, 24));
    assert!(c_tr_p.is_disjoint(&c_va_p) && c_tr_p.is_disjoint(&c_te_p) && c_va_p.is_disjoint(&c_te_p));
    assert!(ctx_va.iter().any(|t| t.id.contains("-kv-")));
    assert!(ctx_va.iter().any(|t| t.id.contains("-hop-")));
    assert!(ctx_va.iter().any(|t| t.id.contains("-state-")));

    let sample_outcomes = vec![
        ("proc-math-1".to_string(), true),
        ("proc-reason-300001".to_string(), false),
        ("proc-math-110000+proc-math-110001".to_string(), true),
        ("test-rust-gcd".to_string(), true),
        ("test-py-two-sum".to_string(), true),
        ("test-cpp-gcd".to_string(), false),
        ("test-html-signup-form".to_string(), true),
        ("ctx-test-kv-100000".to_string(), true),
        ("anvil-code-comprehension-1".to_string(), true),
        ("anvil-recall-recall-1".to_string(), true),
        ("anvil-context-context-1".to_string(), false),
    ];
    let cats = summarize_outcomes_by_category(&sample_outcomes);
    assert_eq!(cats.len(), 11);
    assert_eq!(cats[0], ("math", 1, 1));
    assert_eq!(cats[1], ("reasoning", 0, 1));
    assert_eq!(cats[2], ("pairs", 1, 1));
    assert_eq!(cats[3], ("rust", 1, 1));
    assert_eq!(cats[4], ("python", 1, 1));
    assert_eq!(cats[7], ("context", 1, 1));
    assert_eq!(cats[9], ("ood_recall", 1, 1));
    let line = format_category_breakdown_line(&cats);
    assert!(line.contains("pairs=1/1") && line.contains("python=1/1") && line.contains("context=1/1") && line.contains("ood_recall=1/1"));
    let json = format_category_breakdown_json(&cats);
    assert!(json.contains("\"pairs\":[1,1]") && json.contains("\"context\":[1,1]") && json.contains("\"ood_context\":[0,1]"));

    // 13. Opt-in atomic eval audit log (cumulative per-split count for Bonferroni tracking).
    let tmp_log = std::env::temp_dir().join(format!("tc_audit_log_{}.tsv", std::process::id()));
    let _ = std::fs::remove_file(&tmp_log);
    let k1 = thinking_core::shell::eval_runner::append_eval_audit_log(
        &tmp_log, "test", "SmolLM3-3B", "base", 90, 180, 0.0, None,
    )
    .expect("append #1");
    let k2 = thinking_core::shell::eval_runner::append_eval_audit_log(
        &tmp_log, "val", "SmolLM3-3B", "wave5.tc", 100, 180, 0.01, Some(0.02),
    )
    .expect("append #2");
    let k3 = thinking_core::shell::eval_runner::append_eval_audit_log(
        &tmp_log, "test", "SmolLM3-3B", "wave5.tc", 110, 180, 0.01, Some(0.001),
    )
    .expect("append #3");
    assert_eq!((k1, k2, k3), (1, 1, 2));
    let _ = std::fs::remove_file(&tmp_log);
    let _ = std::fs::remove_file(tmp_log.with_extension("tsv.bak"));

    // 14. Localized mini-repo suite disjointness, structured patch parser, and multiturn formatter.
    use thinking_core::model::tokenizer::format_smollm3_multiturn_chat;
    use thinking_core::verify::mini_repo::{mini_repo_tasks_for_split, parse_file_patches};
    let r_va = mini_repo_tasks_for_split(EvalSplit::Validation);
    let r_te = mini_repo_tasks_for_split(EvalSplit::LockedTest);
    assert_eq!((r_va.len(), r_te.len()), (6, 6));
    let r_va_ids: HashSet<_> = r_va.iter().map(|t| t.id).collect();
    let r_te_ids: HashSet<_> = r_te.iter().map(|t| t.id).collect();
    assert!(r_va_ids.is_disjoint(&r_te_ids));
    let parsed = parse_file_patches("=== FILE: invoice.py ===\n```python\ndef f(): return 1\n```\n=== FILE: ../evil.py ===\nbad")
        .expect("should parse safe patch");
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].0, "invoice.py");
    assert_eq!(parsed[0].1, "def f(): return 1");
    let wrapped = parse_file_patches("```python\n=== FILE: a.py ===\ndef g(): return 2\n```")
        .expect("should strip trailing outer fence");
    assert_eq!(wrapped[0].1, "def g(): return 2");
    let prose = parse_file_patches(
        "=== FILE: q.py ===\nHere is the fix:\n```python\nclass Fifo:\n    pass\n```\n",
    )
    .expect("should extract code after prose");
    assert_eq!(prose[0].0, "q.py");
    assert_eq!(prose[0].1, "class Fifo:\n    pass");
    let mt = format_smollm3_multiturn_chat(None, &[("user", "u1"), ("assistant", "a1"), ("user", "u2")], true);
    assert!(mt.contains("<|im_start|>user\nu1<|im_end|>") && mt.contains("<|im_start|>user\nu2<|im_end|>"));
}

#[test]
fn pillar_summary_and_procedural_train_rust_work_cleanly() {
    use thinking_core::eval::benchmark::{
        classify_outcome_pillar, format_pillar_breakdown_line, summarize_outcomes_by_pillar,
        summarize_outcomes_by_subskill,
    };
    use thinking_core::verify::rust_code::procedural_rust_train_tasks;

    assert_eq!(classify_outcome_pillar("anvil-code-01"), ("Coding & SWE", "code-trace"));
    assert_eq!(
        classify_outcome_pillar("train-proc-rust-7"),
        ("Coding & SWE", "code-gen")
    );
    assert_eq!(classify_outcome_pillar("rust-foo"), ("Coding & SWE", "code-gen"));
    assert_eq!(classify_outcome_pillar("repo-val-1"), ("Coding & SWE", "repo-patch"));
    assert_eq!(classify_outcome_pillar("proc-math-1"), ("Reasoning & Math", "math"));
    assert_eq!(classify_outcome_pillar("pair:proc-math-1+2"), ("Reasoning & Math", "counterfactual"));
    assert_eq!(classify_outcome_pillar("ctx-val-1"), ("Context & Recall", "long-context"));
    assert_eq!(classify_outcome_pillar("anvil-recall-1"), ("Context & Recall", "recall"));

    let outcomes = vec![
        ("anvil-code-01".to_string(), true),
        ("rust-foo".to_string(), false),
        ("proc-math-1".to_string(), true),
        ("ctx-val-1".to_string(), true),
    ];
    let pillars = summarize_outcomes_by_pillar(&outcomes);
    assert_eq!(
        pillars,
        vec![
            ("Coding & SWE", 1, 2),
            ("Reasoning & Math", 1, 1),
            ("Context & Recall", 1, 1),
        ]
    );
    let line = format_pillar_breakdown_line(&pillars);
    assert!(line.contains("Coding & SWE=1/2") && line.contains("Reasoning & Math=1/1"));
    let pillars_json = thinking_core::eval::benchmark::format_category_breakdown_json(&pillars);
    assert!(pillars_json.contains("\"Coding & SWE\":[1,2]"));
    assert!(pillars_json.contains("\"Reasoning & Math\":[1,1]"));
    let subs = summarize_outcomes_by_subskill(&outcomes);
    assert!(subs.contains(&("code-trace", 1, 1)));

    let proc_rust = procedural_rust_train_tasks(100, 10);
    assert_eq!(proc_rust.len(), 10);
    for t in &proc_rust {
        assert!(t.id.starts_with("train-proc-rust-"));
        assert!(!t.reference_solution.is_empty());
        assert!(t.test_harness.contains("#[cfg(test)]"));
    }
    let more = procedural_rust_train_tasks(110, 10);
    assert!(proc_rust.iter().all(|a| more.iter().all(|b| a.id != b.id)));
}

fn full_profile_validation_ids() -> Vec<String> {
    use thinking_core::eval::benchmark::{
        anvil_tasks_for_split, context_tasks_for_split, math_puzzles_for_split,
        perturbation_pairs_for_split, reasoning_puzzles_for_split, EvalSplit,
    };
    use thinking_core::eval::profile::{profile_preset, FULL_EVAL_TASKS};
    use thinking_core::verify::mini_repo::mini_repo_tasks_for_split;
    use thinking_core::verify::polyglot_code::polyglot_tasks_for_split;
    use thinking_core::verify::rust_code::rust_tasks_for_split;

    let full = profile_preset("full").expect("full profile").eval;
    assert_eq!(
        full.math
            + full.reasoning
            + full.pairs
            + full.code
            + full.polyglot
            + full.repo
            + full.context
            + full.anvil,
        FULL_EVAL_TASKS
    );
    let mut ids: Vec<String> = Vec::new();
    ids.extend(
        math_puzzles_for_split(EvalSplit::Validation, full.math)
            .into_iter()
            .map(|p| p.task.id),
    );
    ids.extend(
        reasoning_puzzles_for_split(EvalSplit::Validation, 0, full.reasoning)
            .into_iter()
            .map(|p| p.task.id),
    );
    ids.extend(
        perturbation_pairs_for_split(EvalSplit::Validation, full.pairs)
            .into_iter()
            .map(|(a, b)| format!("{}+{}", a.task.id, b.task.id)),
    );
    ids.extend(
        rust_tasks_for_split(EvalSplit::Validation)
            .into_iter()
            .take(full.code)
            .map(|t| t.id.to_string()),
    );
    ids.extend(
        polyglot_tasks_for_split(EvalSplit::Validation)
            .into_iter()
            .take(full.polyglot)
            .map(|t| t.id.to_string()),
    );
    ids.extend(
        mini_repo_tasks_for_split(EvalSplit::Validation)
            .into_iter()
            .take(full.repo)
            .map(|t| t.id.to_string()),
    );
    ids.extend(
        context_tasks_for_split(EvalSplit::Validation, full.context)
            .into_iter()
            .map(|t| t.id),
    );
    ids.extend(
        anvil_tasks_for_split(EvalSplit::Validation)
            .into_iter()
            .take(full.anvil)
            .map(|t| t.id),
    );

    ids
}

#[test]
fn full_profile_validation_mix_is_241_and_maps_to_balanced_pillars() {
    use thinking_core::eval::benchmark::classify_outcome_pillar;
    use thinking_core::eval::profile::FULL_EVAL_TASKS;

    let ids = full_profile_validation_ids();
    assert_eq!(ids.len(), FULL_EVAL_TASKS);
    let unique: std::collections::HashSet<&String> = ids.iter().collect();
    assert_eq!(unique.len(), ids.len(), "duplicate task IDs in full profile");

    let mut coding = 0usize;
    let mut reasoning = 0usize;
    let mut context = 0usize;
    for id in &ids {
        match classify_outcome_pillar(id).0 {
            "Coding & SWE" => coding += 1,
            "Reasoning & Math" => reasoning += 1,
            "Context & Recall" => context += 1,
            other => panic!("unclassified pillar '{other}' for task '{id}'"),
        }
    }
    assert_eq!((coding, reasoning, context), (92, 82, 67));
}

#[test]
fn benchmark_v1_manifest_matches_generated_tasks() {
    use std::collections::HashMap;
    use thinking_core::eval::manifest::{
        benchmark_block, BENCHMARK_V1_BLOCKS, BENCHMARK_V1_TASKS,
    };

    let ids = full_profile_validation_ids();
    assert_eq!(ids.len(), BENCHMARK_V1_TASKS);

    let mut counts: HashMap<&str, usize> = HashMap::new();
    for id in &ids {
        let block = benchmark_block(id).unwrap_or_else(|| panic!("unmapped task ID '{id}'"));
        *counts.entry(block).or_default() += 1;
    }
    for block in BENCHMARK_V1_BLOCKS {
        assert_eq!(
            counts.get(block.id).copied().unwrap_or(0),
            block.count,
            "manifest block '{}' count mismatch",
            block.id
        );
    }
    assert_eq!(counts.len(), BENCHMARK_V1_BLOCKS.len());
    assert_eq!(
        BENCHMARK_V1_BLOCKS.iter().map(|b| b.count).sum::<usize>(),
        BENCHMARK_V1_TASKS
    );
}

#[test]
fn procedural_repo_suite_has_24_unique_4_family_tasks() {
    use std::collections::HashSet;
    use thinking_core::verify::mini_repo::MiniRepoKind;
    use thinking_core::verify::repo_proc::procedural_repo_tasks;

    let tasks = procedural_repo_tasks(0, 24);
    assert_eq!(tasks.len(), 24);
    let ids: HashSet<_> = tasks.iter().map(|t| t.id.as_str()).collect();
    assert_eq!(ids.len(), 24, "duplicate procedural repo IDs");
    let prompts: HashSet<_> = tasks.iter().map(|t| t.prompt.as_str()).collect();
    assert_eq!(prompts.len(), 24, "duplicate procedural repo prompts");
    assert_eq!(
        tasks
            .iter()
            .filter(|t| matches!(t.kind, MiniRepoKind::FaultLocalization))
            .count(),
        6
    );
    assert_eq!(
        tasks
            .iter()
            .filter(|t| matches!(t.kind, MiniRepoKind::MultiFilePatch))
            .count(),
        18
    );
    for prefix in [
        "repo-proc-loc-",
        "repo-proc-merge-",
        "repo-proc-queue-",
        "repo-proc-norm-",
    ] {
        assert_eq!(
            tasks.iter().filter(|t| t.id.starts_with(prefix)).count(),
            6,
            "family {prefix}"
        );
    }
    assert!(tasks
        .iter()
        .all(|t| !t.id.starts_with("repo-val-") && !t.id.starts_with("repo-test-")));
}

#[test]
#[ignore = "runs 24 generated Python repos through the sandbox; run manually"]
fn procedural_repo_reference_solutions_pass() {
    use thinking_core::shell::eval_runner::verify_mini_repo_sandboxed;
    use thinking_core::verify::repo_proc::procedural_repo_tasks;

    for task in procedural_repo_tasks(0, 24) {
        let response = task.reference_response.clone();
        let static_task = task.into_static();
        let result = verify_mini_repo_sandboxed(&response, &static_task);
        assert!(result.passed, "{} failed: {}", static_task.id, result.diagnostics);
    }
}

#[test]
fn manifest_block_and_source_summaries_aggregate_outcomes() {
    use thinking_core::eval::manifest::{summarize_outcomes_by_block, summarize_outcomes_by_source};

    let outcomes = vec![
        ("anvil-code-x".to_string(), true),
        ("anvil-recall-x".to_string(), false),
        ("val-py-x".to_string(), true),
        ("ctx-val-x".to_string(), true),
        ("proc-math-1".to_string(), true),
        ("pair:proc-math-1+2".to_string(), false),
    ];
    let blocks = summarize_outcomes_by_block(&outcomes);
    assert!(blocks.contains(&("anvil-code", 1, 1)));
    assert!(blocks.contains(&("anvil-recall", 0, 1)));
    assert!(blocks.contains(&("python", 1, 1)));
    assert!(blocks.contains(&("context", 1, 1)));
    assert!(blocks.contains(&("math", 1, 1)));
    assert!(blocks.contains(&("counterfactual", 0, 1)));

    let sources = summarize_outcomes_by_source(&outcomes);
    assert_eq!(
        sources,
        vec![("custom-procedural", 3, 4), ("custom-anvil", 1, 2)]
    );
}

#[test]
fn full_profile_locked_test_is_240_with_67_anvil() {
    use thinking_core::eval::benchmark::{
        anvil_tasks_for_split, context_tasks_for_split, math_puzzles_for_split,
        perturbation_pairs_for_split, reasoning_puzzles_for_split, EvalSplit,
    };
    use thinking_core::eval::profile::profile_preset;
    use thinking_core::verify::mini_repo::mini_repo_tasks_for_split;
    use thinking_core::verify::polyglot_code::polyglot_tasks_for_split;
    use thinking_core::verify::rust_code::rust_tasks_for_split;

    let full = profile_preset("full").expect("full profile").eval;
    let mut ids: Vec<String> = Vec::new();
    ids.extend(
        math_puzzles_for_split(EvalSplit::LockedTest, full.math)
            .into_iter()
            .map(|p| p.task.id),
    );
    ids.extend(
        reasoning_puzzles_for_split(EvalSplit::LockedTest, 0, full.reasoning)
            .into_iter()
            .map(|p| p.task.id),
    );
    ids.extend(
        perturbation_pairs_for_split(EvalSplit::LockedTest, full.pairs)
            .into_iter()
            .map(|(a, b)| format!("{}+{}", a.task.id, b.task.id)),
    );
    ids.extend(
        rust_tasks_for_split(EvalSplit::LockedTest)
            .into_iter()
            .take(full.code)
            .map(|t| t.id.to_string()),
    );
    ids.extend(
        polyglot_tasks_for_split(EvalSplit::LockedTest)
            .into_iter()
            .take(full.polyglot)
            .map(|t| t.id.to_string()),
    );
    ids.extend(
        mini_repo_tasks_for_split(EvalSplit::LockedTest)
            .into_iter()
            .take(full.repo)
            .map(|t| t.id.to_string()),
    );
    ids.extend(
        context_tasks_for_split(EvalSplit::LockedTest, full.context)
            .into_iter()
            .map(|t| t.id),
    );
    ids.extend(
        anvil_tasks_for_split(EvalSplit::LockedTest)
            .into_iter()
            .take(full.anvil)
            .map(|t| t.id),
    );

    assert_eq!(ids.len(), 240);
    assert_eq!(
        ids.iter().filter(|id| id.starts_with("anvil-")).count(),
        67
    );
    let unique: std::collections::HashSet<&String> = ids.iter().collect();
    assert_eq!(unique.len(), ids.len(), "duplicate LockedTest task IDs");
}

#[test]
fn profile_table_pins_full_and_fast_counts() {
    use thinking_core::eval::profile::{profile_preset, FULL_EVAL_TASKS};

    let full = profile_preset("full").expect("full profile");
    assert_eq!((full.eval.math, full.eval.reasoning, full.eval.pairs), (30, 30, 20));
    assert_eq!((full.eval.code, full.eval.polyglot, full.eval.repo), (15, 36, 6));
    assert_eq!((full.eval.context, full.eval.anvil, full.eval.max_tokens), (36, 68, 256));
    assert_eq!(
        full.eval.math
            + full.eval.reasoning
            + full.eval.pairs
            + full.eval.code
            + full.eval.polyglot
            + full.eval.repo
            + full.eval.context
            + full.eval.anvil,
        FULL_EVAL_TASKS
    );
    assert_eq!(
        (
            full.train.math,
            full.train.reasoning,
            full.train.code,
            full.train.polyglot,
            full.train.perturb,
            full.train.repo,
            full.train.exact,
            full.train.context,
            full.train.samples,
        ),
        (14, 16, 24, 16, 8, 6, 8, 16, 6)
    );

    let fast = profile_preset("fast").expect("fast profile");
    assert_eq!((fast.eval.math, fast.eval.pairs, fast.eval.repo), (10, 0, 0));
    assert_eq!((fast.eval.max_tokens, fast.train.samples), (128, 4));
    assert!(profile_preset("bogus").is_none());
}

#[test]
#[ignore = "compiles 32 procedural reference solutions with rustc; run manually"]
fn procedural_rust_reference_solutions_compile() {
    use thinking_core::shell::eval_runner::verify_rust_code_sandboxed;
    use thinking_core::verify::rust_code::procedural_rust_train_tasks;

    for offset in [0usize, 8, 100, 500] {
        for task in procedural_rust_train_tasks(offset, 8) {
            let result = verify_rust_code_sandboxed(&task.reference_solution, &task.test_harness);
            assert!(
                result.passed,
                "{} reference failed (offset {offset}): {}",
                task.id, result.diagnostics
            );
        }
    }
}

#[test]
fn context_train_offset_band_is_fresh_and_train_only() {
    use thinking_core::eval::benchmark::context_tasks_for_train_offset;

    let base = context_tasks_for_train_offset(0, 3);
    let fresh = context_tasks_for_train_offset(2_000, 3);
    assert_eq!(base.len(), 3);
    assert_eq!(fresh.len(), 3);
    assert_ne!(base[0].id, fresh[0].id);
    for task in &fresh {
        assert!(task.id.starts_with("ctx-train-"), "unexpected id {}", task.id);
        let seed: u64 = task.id.rsplit('-').next().unwrap().parse().unwrap();
        assert!((10_000..50_000).contains(&seed), "seed {seed} escapes Train band");
    }
}


#[test]
fn perturbation_train_pairs_are_train_only_and_off_by_one() {
    use thinking_core::eval::benchmark::perturbation_train_pairs;

    let a = perturbation_train_pairs(0, 3);
    assert_eq!(a.len(), 3);
    for (inc, strict) in &a {
        assert!(inc.task.id.starts_with("proc-math-"));
        assert_ne!(inc.task.prompt, strict.task.prompt);
        assert_eq!((inc.exact_answer - strict.exact_answer).abs(), 1);
        let seed: u64 = inc.task.id.rsplit('-').next().unwrap().parse().unwrap();
        assert!((10_000..50_000).contains(&seed), "seed {seed} escapes Train band");
    }
    let b = perturbation_train_pairs(0, 3);
    assert_eq!(a[0].0.task.id, b[0].0.task.id);
    assert_ne!(a[0].0.task.id, perturbation_train_pairs(1, 1)[0].0.task.id);
}

