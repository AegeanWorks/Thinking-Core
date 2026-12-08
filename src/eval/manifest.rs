//! Benchmark v1 manifest: the checked-in block definition for the 241-task Validation suite.
//!
//! The manifest is deliberately data, not a hand-maintained task list. The generators remain the
//! source of truth; tests expand the task IDs and assert that every one maps to exactly one block
//! with the count below.

/// One benchmark block in the frozen v1 suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BenchmarkBlock {
    /// Stable block id used by the manifest test and reports.
    pub id: &'static str,
    /// Human-readable block name.
    pub display: &'static str,
    /// Capability measured by the block.
    pub skill: &'static str,
    /// Provenance of the block: `custom-procedural` or `custom-anvil`.
    pub source: &'static str,
    /// Language for code-generation blocks.
    pub language: Option<&'static str>,
    /// Number of Validation tasks in the block.
    pub count: usize,
}

/// Total number of tasks in the frozen v1 Validation suite.
pub const BENCHMARK_V1_TASKS: usize = 241;

/// Frozen v1 composition. Keep this in sync with the generators; the manifest test enforces it.
pub const BENCHMARK_V1_BLOCKS: &[BenchmarkBlock] = &[
    BenchmarkBlock { id: "math", display: "Math", skill: "math", source: "custom-procedural", language: None, count: 30 },
    BenchmarkBlock { id: "reasoning", display: "Reasoning", skill: "reasoning", source: "custom-procedural", language: None, count: 30 },
    BenchmarkBlock { id: "counterfactual", display: "Counterfactual pairs", skill: "counterfactual", source: "custom-procedural", language: None, count: 20 },
    BenchmarkBlock { id: "rust", display: "Rust code generation", skill: "code-gen", source: "custom-procedural", language: Some("rust"), count: 15 },
    BenchmarkBlock { id: "python", display: "Python code generation", skill: "code-gen", source: "custom-procedural", language: Some("python"), count: 12 },
    BenchmarkBlock { id: "cpp", display: "C++ code generation", skill: "code-gen", source: "custom-procedural", language: Some("cpp"), count: 12 },
    BenchmarkBlock { id: "html", display: "HTML generation", skill: "code-gen", source: "custom-procedural", language: Some("html"), count: 12 },
    BenchmarkBlock { id: "repo", display: "Repo patch", skill: "repo-patch", source: "custom-procedural", language: None, count: 6 },
    BenchmarkBlock { id: "context", display: "Long context (custom)", skill: "long-context", source: "custom-procedural", language: None, count: 36 },
    BenchmarkBlock { id: "anvil-code", display: "Code comprehension (Anvil)", skill: "code-comprehension", source: "custom-anvil", language: None, count: 35 },
    BenchmarkBlock { id: "anvil-recall", display: "Exact recall (Anvil)", skill: "exact-recall", source: "custom-anvil", language: None, count: 24 },
    BenchmarkBlock { id: "anvil-context", display: "Long context (Anvil)", skill: "long-context", source: "custom-anvil", language: None, count: 7 },
    BenchmarkBlock { id: "anvil-reasoning", display: "Short reasoning (Anvil)", skill: "short-reasoning", source: "custom-anvil", language: None, count: 2 },
];

/// Aggregates `(task_id, passed)` outcomes into the v1 block order.
pub fn summarize_outcomes_by_block(
    outcomes: &[(String, bool)],
) -> Vec<(&'static str, usize, usize)> {
    let mut counts: Vec<(&'static str, usize, usize)> = BENCHMARK_V1_BLOCKS
        .iter()
        .map(|block| (block.id, 0usize, 0usize))
        .collect();
    for (task_id, passed) in outcomes {
        let Some(block_id) = benchmark_block(task_id) else {
            continue;
        };
        if let Some(row) = counts.iter_mut().find(|row| row.0 == block_id) {
            row.2 += 1;
            if *passed {
                row.1 += 1;
            }
        }
    }
    counts.into_iter().filter(|row| row.2 > 0).collect()
}

/// Aggregates `(task_id, passed)` outcomes into the two v1 provenance sources.
pub fn summarize_outcomes_by_source(
    outcomes: &[(String, bool)],
) -> Vec<(&'static str, usize, usize)> {
    const ORDER: [&str; 2] = ["custom-procedural", "custom-anvil"];
    let mut counts = [(0usize, 0usize); 2];
    for (task_id, passed) in outcomes {
        let Some(block_id) = benchmark_block(task_id) else {
            continue;
        };
        let Some(block) = BENCHMARK_V1_BLOCKS.iter().find(|block| block.id == block_id) else {
            continue;
        };
        let Some(idx) = ORDER.iter().position(|source| *source == block.source) else {
            continue;
        };
        counts[idx].1 += 1;
        if *passed {
            counts[idx].0 += 1;
        }
    }
    ORDER
        .iter()
        .zip(counts)
        .filter(|(_, (_, total))| *total > 0)
        .map(|(&source, (passed, total))| (source, passed, total))
        .collect()
}

/// Maps a v1 Validation task ID to its manifest block. Returns `None` for an unknown ID.
pub fn benchmark_block(task_id: &str) -> Option<&'static str> {
    if task_id.contains('+') {
        return Some("counterfactual");
    }
    if task_id.starts_with("proc-math-") {
        return Some("math");
    }
    if task_id.starts_with("proc-reason-") || task_id.starts_with("proc-reas-") {
        return Some("reasoning");
    }
    if task_id.starts_with("rust-") {
        return Some("rust");
    }
    if task_id.starts_with("val-py-") {
        return Some("python");
    }
    if task_id.starts_with("val-cpp-") {
        return Some("cpp");
    }
    if task_id.starts_with("val-html-") {
        return Some("html");
    }
    if task_id.starts_with("repo-") {
        return Some("repo");
    }
    if task_id.starts_with("ctx-") {
        return Some("context");
    }
    if task_id.starts_with("anvil-code-") {
        return Some("anvil-code");
    }
    if task_id.starts_with("anvil-recall-") {
        return Some("anvil-recall");
    }
    if task_id.starts_with("anvil-context-") {
        return Some("anvil-context");
    }
    if task_id.starts_with("anvil-reasoning-") {
        return Some("anvil-reasoning");
    }
    None
}
