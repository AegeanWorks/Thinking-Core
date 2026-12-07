//! Objective held-out evaluation benchmark suite and scorecard DTO (Zero-I/O Functional Core).

use crate::eval::mcnemar::wilson_ci_95;
use crate::types::VerificationResult;
use crate::verify::math_logic::{
    generate_perturbation_pair, generate_procedural_puzzle, verify_integer_answer, ProceduralPuzzle,
};

/// Training procedural math seed range (`7_000..49_999`).
pub const TRAIN_MATH_BASE_SEED: u64 = 7_000;
/// Validation procedural math seed range (`50_000..99_999`, used for per-wave selection).
pub const HOLDOUT_MATH_BASE_SEED: u64 = 50_000;
/// Locked final test procedural math seed range (`100_000+`, touched ONLY at milestone promotion).
pub const LOCKED_TEST_MATH_BASE_SEED: u64 = 100_000;

/// Strict 3-way dataset split to prevent test-set leakage and multi-wave overfitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalSplit {
    Train,
    Validation,
    LockedTest,
    /// Combines Validation + LockedTest (never includes Train).
    AllHeldOut,
}

impl EvalSplit {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "val",
            Self::LockedTest => "test",
            Self::AllHeldOut => "all",
        }
    }

    pub fn math_base_seed(self) -> u64 {
        match self {
            Self::Train => TRAIN_MATH_BASE_SEED,
            Self::Validation | Self::AllHeldOut => HOLDOUT_MATH_BASE_SEED,
            Self::LockedTest => LOCKED_TEST_MATH_BASE_SEED,
        }
    }
}

/// Fixed general-capability canary prompts used to measure Wave-0 anchor KL divergence.
pub const CANARY_PROMPTS: &[&str] = &[
    "Explain in one sentence why the sky appears blue.",
    "Summarize the difference between stack and heap memory in one sentence.",
    "What is the capital of Japan? Reply in one short sentence.",
    "Explain what a hash table does in one concise sentence.",
];

/// Strips a leading `<think>...</think>` reasoning block before answer verification.
///
/// Returns `None` if `<think>` was opened without a closing `</think>` (truncated mid-thought),
/// preventing `verify_integer_answer` from falsely scoring intermediate scratchpad numbers.
pub fn strip_think_block(response: &str) -> Option<&str> {
    if let Some(close_idx) = response.rfind("</think>") {
        let tail = response[close_idx + "</think>".len()..].trim();
        if tail.contains("<think>") {
            return None;
        }
        return Some(tail);
    }
    if response.contains("<think>") {
        return None;
    }
    Some(response.trim())
}

/// Verifies a free-form math response (with or without `<think>...</think>`).
pub fn verify_math_response(response: &str, expected: i64) -> VerificationResult {
    let Some(answer_part) = strip_think_block(response) else {
        return VerificationResult {
            passed: false,
            score: 0.0,
            elapsed_ms: 0,
            diagnostics: "Response truncated inside unclosed <think> block.".to_string(),
        };
    };
    verify_integer_answer(answer_part, expected)
}

/// Generates `count` procedural math puzzles for the requested split.
/// `AllHeldOut` combines `Validation` and `LockedTest` disjointly.
pub fn math_puzzles_for_split(split: EvalSplit, count: usize) -> Vec<ProceduralPuzzle> {
    if split == EvalSplit::AllHeldOut {
        let locked_n = count / 2;
        let val_n = count - locked_n;
        let mut out = math_puzzles_for_split(EvalSplit::Validation, val_n);
        out.extend(math_puzzles_for_split(EvalSplit::LockedTest, locked_n));
        return out;
    }
    let base = split.math_base_seed();
    (0..count)
        .map(|i| generate_procedural_puzzle(base + i as u64))
        .collect()
}

/// Generates `pairs` counterfactual `<` vs `<=` boundary pairs for the requested split.
/// `AllHeldOut` combines `Validation` and `LockedTest` disjointly.
pub fn perturbation_pairs_for_split(
    split: EvalSplit,
    pairs: usize,
) -> Vec<(ProceduralPuzzle, ProceduralPuzzle)> {
    if split == EvalSplit::AllHeldOut {
        let locked_n = pairs / 2;
        let val_n = pairs - locked_n;
        let mut out = perturbation_pairs_for_split(EvalSplit::Validation, val_n);
        out.extend(perturbation_pairs_for_split(EvalSplit::LockedTest, locked_n));
        return out;
    }
    let base = split.math_base_seed() + 10_000;
    (0..pairs)
        .map(|i| generate_perturbation_pair(base + (i as u64) * 2))
        .collect()
}

/// Generates `count` procedural math puzzles strictly inside the `Train` seed band
/// `[TRAIN_MATH_BASE_SEED, TRAIN_MATH_BASE_SEED + 10_000)` starting at `offset` (wrapping cleanly),
/// guaranteeing zero overlap with `Train` pairs (`17_000+`), `Validation` (`50_000+`), or `LockedTest` (`100_000+`).
pub fn math_puzzles_for_train_offset(offset: usize, count: usize) -> Vec<ProceduralPuzzle> {
    const TRAIN_BAND: u64 = 10_000;
    let base = EvalSplit::Train.math_base_seed();
    (0..count)
        .map(|i| {
            let slot = ((offset as u64).wrapping_add(i as u64)) % TRAIN_BAND;
            generate_procedural_puzzle(base + slot)
        })
        .collect()
}

/// Generates `count` deterministic `Train`-only exact-value code-reading tasks (100% disjoint from
/// all `Validation` and `LockedTest` Anvil functions) to train strict instruction-following
/// (`"Reply with only the value."`) and concise trace execution.
pub fn exact_code_tasks_for_train_offset(offset: usize, count: usize) -> Vec<ExternalSuiteTask> {
    const WORDS_A: [&str; 6] = ["red", "sun", "oak", "sky", "fox", "ice"];
    const WORDS_B: [&str; 6] = ["box", "key", "map", "gem", "cup", "pen"];
    (0..count)
        .map(|i| {
            let seed = (offset as u64).wrapping_add(i as u64);
            let a = ((seed.wrapping_mul(17).wrapping_add(3)) % 9 + 2) as i64;
            let b = ((seed.wrapping_mul(31).wrapping_add(5)) % 8 + 2) as i64;
            let c = ((seed.wrapping_mul(13).wrapping_add(7)) % 11) as i64;
            let (prompt, expected) = match seed % 16 {
                0 => (
                    format!(
                        "Read this JavaScript function:\n\n```js\nfunction calcLinear(a, b, c) {{ return a * b + c; }}\n```\n\nWhat does calcLinear({a}, {b}, {c}) return? Reply with only the value."
                    ),
                    (a * b + c).to_string(),
                ),
                1 => (
                    format!(
                        "Read this JavaScript function:\n\n```js\nfunction subDiff(x, y) {{ return x - y; }}\n```\n\nWhat does subDiff({}, {}) return? Reply with only the value.",
                        a + c,
                        b
                    ),
                    (a + c - b).to_string(),
                ),
                2 => (
                    format!(
                        "Read this JavaScript function:\n\n```js\nfunction pickMin(p, q) {{ return p < q ? p : q; }}\n```\n\nWhat does pickMin({a}, {b}) return? Reply with only the value."
                    ),
                    a.min(b).to_string(),
                ),
                3 => {
                    let v = if (seed / 16).is_multiple_of(2) { a } else { -b };
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction isPositive(v) {{ return v > 0; }}\n```\n\nWhat does isPositive({v}) return? Reply with only the value."
                        ),
                        if v > 0 { "true" } else { "false" }.to_string(),
                    )
                }
                4 => {
                    let wa = WORDS_A[(seed as usize) % WORDS_A.len()];
                    let wb = WORDS_B[((seed / 16) as usize) % WORDS_B.len()];
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction concatPair(a, b) {{ return a + \"-\" + b; }}\n```\n\nWhat does concatPair(\"{wa}\", \"{wb}\") return? Reply with only the value."
                        ),
                        format!("{wa}-{wb}"),
                    )
                }
                5 => {
                    let len = (seed % 5 + 2) as usize;
                    let elems: Vec<String> = (0..len).map(|k| ((a as usize) + k).to_string()).collect();
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction listLen(arr) {{ return arr.length; }}\n```\n\nWhat does listLen([{}]) return? Reply with only the value.",
                            elems.join(", ")
                        ),
                        len.to_string(),
                    )
                }
                6 => (
                    format!(
                        "Read this JavaScript function:\n\n```js\nfunction remBy(n, d) {{ return n % d; }}\n```\n\nWhat does remBy({}, {b}) return? Reply with only the value.",
                        a * 3 + c
                    ),
                    ((a * 3 + c) % b).to_string(),
                ),
                7 => (
                    format!(
                        "Read this JavaScript function:\n\n```js\nfunction tripleVal(k) {{ return 3 * k; }}\n```\n\nWhat does tripleVal({a}) return? Reply with only the value."
                    ),
                    (3 * a).to_string(),
                ),
                8 => {
                    let n = (seed % 5 + 2) as i64;
                    let mut acc = 0i64;
                    for k in 1..=n {
                        acc += 2 * k;
                    }
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction sumDoubles(n) {{ let s = 0; for (let i = 1; i <= n; i += 1) s += 2 * i; return s; }}\n```\n\nWhat does sumDoubles({n}) return? Reply with only the value."
                        ),
                        acc.to_string(),
                    )
                }
                9 => {
                    let wa = WORDS_A[(seed as usize) % WORDS_A.len()];
                    let rev: String = wa.chars().rev().collect();
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction flipWord(w) {{ return w.split(\"\").reverse().join(\"\"); }}\n```\n\nWhat does flipWord(\"{wa}\") return? Reply with only the value."
                        ),
                        rev,
                    )
                }
                10 => {
                    let wa = WORDS_A[(seed as usize) % WORDS_A.len()];
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction shoutWord(w) {{ return w.toUpperCase(); }}\n```\n\nWhat does shoutWord(\"{wa}\") return? Reply with only the value."
                        ),
                        wa.to_ascii_uppercase(),
                    )
                }
                11 => {
                    let xs = [a, -b, c, a - 1];
                    let pos_cnt = xs.iter().filter(|&&v| v > 0).count();
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction countPos(arr) {{ return arr.filter(x => x > 0).length; }}\n```\n\nWhat does countPos([{}, {}, {}, {}]) return? Reply with only the value.",
                            xs[0], xs[1], xs[2], xs[3]
                        ),
                        pos_cnt.to_string(),
                    )
                }
                12 => {
                    let xs = [a, b, c];
                    let prod = a * b;
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction firstTwoProd(arr) {{ return arr[0] * arr[1]; }}\n```\n\nWhat does firstTwoProd([{}, {}, {}]) return? Reply with only the value.",
                            xs[0], xs[1], xs[2]
                        ),
                        prod.to_string(),
                    )
                }
                13 => {
                    let cond = (a + b) % 2 == 0;
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction bothSameParity(x, y) {{ return (x + y) % 2 === 0; }}\n```\n\nWhat does bothSameParity({a}, {b}) return? Reply with only the value."
                        ),
                        if cond { "true" } else { "false" }.to_string(),
                    )
                }
                14 => {
                    let wa = WORDS_A[(seed as usize) % WORDS_A.len()];
                    let first = wa.chars().next().unwrap_or('a');
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction firstChar(s) {{ return s[0]; }}\n```\n\nWhat does firstChar(\"{wa}\") return? Reply with only the value."
                        ),
                        first.to_string(),
                    )
                }
                _ => {
                    let xs = [a, b, c];
                    let total = a + b + c;
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction addThree(arr) {{ return arr[0] + arr[1] + arr[2]; }}\n```\n\nWhat does addThree([{}, {}, {}]) return? Reply with only the value.",
                            xs[0], xs[1], xs[2]
                        ),
                        total.to_string(),
                    )
                }
            };
            ExternalSuiteTask {
                id: format!("train-code-read-{seed}"),
                kind: ExternalTaskKind::Exact,
                prompt,
                expected,
                harness: None,
            }
        })
        .collect()
}

/// Embedded Anvil validation (`68` tasks) and locked-test (`67` tasks) JSONL suites (Zero-I/O Core).
const ANVIL_VAL_JSONL: &str = include_str!("../../benchmarks/anvil_val.jsonl");
const ANVIL_LOCKED_TEST_JSONL: &str = include_str!("../../benchmarks/anvil_locked_test.jsonl");

/// Returns built-in Anvil tasks (code-comprehension, recall, 16K context, reasoning) for `split`.
/// `Train` always returns empty (zero leakage into self-play).
pub fn anvil_tasks_for_split(split: EvalSplit) -> Vec<ExternalSuiteTask> {
    match split {
        EvalSplit::Train => Vec::new(),
        EvalSplit::Validation => parse_external_suite_jsonl(ANVIL_VAL_JSONL).unwrap_or_default(),
        EvalSplit::LockedTest => {
            parse_external_suite_jsonl(ANVIL_LOCKED_TEST_JSONL).unwrap_or_default()
        }
        EvalSplit::AllHeldOut => {
            let mut out = parse_external_suite_jsonl(ANVIL_VAL_JSONL).unwrap_or_default();
            out.extend(parse_external_suite_jsonl(ANVIL_LOCKED_TEST_JSONL).unwrap_or_default());
            out
        }
    }
}

/// Generates `count` held-out procedural math puzzles from `HOLDOUT_MATH_BASE_SEED`.
pub fn held_out_math_puzzles(count: usize) -> Vec<ProceduralPuzzle> {
    math_puzzles_for_split(EvalSplit::Validation, count)
}

/// Generates `pairs` counterfactual `<` vs `<=` boundary pairs from `HOLDOUT_MATH_BASE_SEED + 10_000`.
pub fn held_out_perturbation_pairs(pairs: usize) -> Vec<(ProceduralPuzzle, ProceduralPuzzle)> {
    perturbation_pairs_for_split(EvalSplit::Validation, pairs)
}

/// Immutable evaluation scorecard emitted by `thinking-core eval`.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalScorecard {
    pub model_id: String,
    pub quant: String,
    pub think_mode: bool,
    pub active_experts: bool,
    pub math_passed: usize,
    pub math_total: usize,
    pub pair_passed: usize,
    pub pair_total: usize,
    pub code_passed: usize,
    pub code_total: usize,
    pub anvil_passed: usize,
    pub anvil_total: usize,
    pub truncated_thoughts: usize,
    pub canary_kl: f32,
    pub avg_decode_tok_per_sec: f64,
    pub pure_no_pld_tok_per_sec: f64,
}

impl EvalScorecard {
    pub fn math_pass_rate(&self) -> f64 {
        if self.math_total == 0 {
            0.0
        } else {
            self.math_passed as f64 / self.math_total as f64
        }
    }

    pub fn code_pass_rate(&self) -> f64 {
        if self.code_total == 0 {
            0.0
        } else {
            self.code_passed as f64 / self.code_total as f64
        }
    }

    pub fn anvil_pass_rate(&self) -> f64 {
        if self.anvil_total == 0 {
            0.0
        } else {
            self.anvil_passed as f64 / self.anvil_total as f64
        }
    }

    pub fn to_json(&self) -> String {
        let math_ci = wilson_ci_95(self.math_passed, self.math_total);
        let code_ci = wilson_ci_95(self.code_passed, self.code_total);
        let anvil_ci = wilson_ci_95(self.anvil_passed, self.anvil_total);
        format!(
            "{{\"model\":\"{}\",\"quant\":\"{}\",\"think\":{},\"active_experts\":{},\"math_passed\":{},\"math_total\":{},\"math_pass_rate\":{:.4},\"math_ci_95\":[{:.4},{:.4}],\"pair_passed\":{},\"pair_total\":{},\"code_passed\":{},\"code_total\":{},\"code_pass_rate\":{:.4},\"code_ci_95\":[{:.4},{:.4}],\"anvil_passed\":{},\"anvil_total\":{},\"anvil_pass_rate\":{:.4},\"anvil_ci_95\":[{:.4},{:.4}],\"truncated_thoughts\":{},\"canary_kl\":{:.6},\"avg_decode_tok_per_sec\":{:.2},\"pure_no_pld_tok_per_sec\":{:.2}}}",
            escape_json_str(&self.model_id),
            escape_json_str(&self.quant),
            self.think_mode,
            self.active_experts,
            self.math_passed,
            self.math_total,
            self.math_pass_rate(),
            math_ci.0,
            math_ci.1,
            self.pair_passed,
            self.pair_total,
            self.code_passed,
            self.code_total,
            self.code_pass_rate(),
            code_ci.0,
            code_ci.1,
            self.anvil_passed,
            self.anvil_total,
            self.anvil_pass_rate(),
            anvil_ci.0,
            anvil_ci.1,
            self.truncated_thoughts,
            self.canary_kl,
            self.avg_decode_tok_per_sec,
            self.pure_no_pld_tok_per_sec,
        )
    }
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Verifier kind for an external JSONL benchmark task (`--suite <file.jsonl>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExternalTaskKind {
    Math,
    Exact,
    Rust,
}

/// One external benchmark task loaded from JSONL (supports GSM8K, HumanEval-Rust, custom domains).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalSuiteTask {
    pub id: String,
    pub kind: ExternalTaskKind,
    pub prompt: String,
    pub expected: String,
    pub harness: Option<String>,
}

/// String- and depth-aware JSON field extractor for one top-level JSONL object line.
/// Handles escaped quotes `\"`, `\n`, `\r`, `\t`, `\\`, `\uXXXX`, `{}` inside Rust test harnesses,
/// ignores nested objects/arrays (`depth > 1`), and accepts string or bare numeric values.
fn extract_json_string_field(line: &str, key: &str) -> Option<String> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    let parse_str = |pos: &mut usize| -> Option<String> {
        if *pos >= bytes.len() || bytes[*pos] != b'"' {
            return None;
        }
        *pos += 1;
        let mut out = String::new();
        while *pos < bytes.len() {
            let b = bytes[*pos];
            if b == b'"' {
                *pos += 1;
                return Some(out);
            }
            if b == b'\\' {
                *pos += 1;
                if *pos >= bytes.len() {
                    return None;
                }
                let ch = line[*pos..].chars().next()?;
                *pos += ch.len_utf8();
                match ch {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'u' if *pos + 4 <= bytes.len() => {
                        let hex = &line[*pos..*pos + 4];
                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                            if let Some(decoded) = char::from_u32(cp) {
                                out.push(decoded);
                                *pos += 4;
                                continue;
                            }
                        }
                        out.push('u');
                    }
                    other => out.push(other),
                }
            } else {
                let ch = line[*pos..].chars().next()?;
                out.push(ch);
                *pos += ch.len_utf8();
            }
        }
        None
    };

    while i < bytes.len() {
        match bytes[i] {
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'"' => {
                let field_name = parse_str(&mut i)?;
                if depth != 1 {
                    continue;
                }
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i < bytes.len() && bytes[i] == b':' {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                        i += 1;
                    }
                    if i < bytes.len() && bytes[i] == b'"' {
                        let val = parse_str(&mut i)?;
                        if field_name == key {
                            return Some(val);
                        }
                    } else if i < bytes.len()
                        && (bytes[i].is_ascii_digit() || bytes[i] == b'-')
                    {
                        let start = i;
                        while i < bytes.len()
                            && !matches!(bytes[i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')
                        {
                            i += 1;
                        }
                        if field_name == key {
                            return Some(line[start..i].to_string());
                        }
                    }
                }
            }
            _ => i += 1,
        }
    }
    None
}

/// Parses an external JSONL benchmark suite (`{"id","kind","prompt","expected","harness"}`).
pub fn parse_external_suite_jsonl(text: &str) -> Result<Vec<ExternalSuiteTask>, String> {
    use std::collections::HashSet;
    let mut tasks = Vec::new();
    let mut seen_ids = HashSet::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let id = extract_json_string_field(trimmed, "id")
            .ok_or_else(|| format!("JSONL suite line {} missing string field 'id'.", idx + 1))?;
        if id.trim().is_empty() || id.chars().any(|c| matches!(c, '\t' | '\n' | '\r')) {
            return Err(format!(
                "JSONL suite line {} has invalid task 'id' (empty or contains tab/newline).",
                idx + 1
            ));
        }
        if !seen_ids.insert(id.clone()) {
            return Err(format!(
                "JSONL suite line {} has duplicate task id '{id}'.",
                idx + 1
            ));
        }
        let kind_str = extract_json_string_field(trimmed, "kind")
            .unwrap_or_else(|| "exact".to_string());
        let kind = match kind_str.as_str() {
            "math" => ExternalTaskKind::Math,
            "exact" => ExternalTaskKind::Exact,
            "rust" => ExternalTaskKind::Rust,
            other => {
                return Err(format!(
                    "JSONL suite line {} has unknown kind '{other}' (expected math|exact|rust).",
                    idx + 1
                ));
            }
        };
        let prompt = extract_json_string_field(trimmed, "prompt")
            .ok_or_else(|| format!("JSONL suite line {} missing string field 'prompt'.", idx + 1))?;
        let expected = extract_json_string_field(trimmed, "expected").unwrap_or_default();
        let harness = extract_json_string_field(trimmed, "harness");
        match kind {
            ExternalTaskKind::Math => {
                if expected.trim().parse::<i64>().is_err() {
                    return Err(format!(
                        "JSONL suite line {} (math task '{id}') requires integer 'expected', got '{expected}'.",
                        idx + 1
                    ));
                }
            }
            ExternalTaskKind::Exact => {
                if expected.trim().is_empty() {
                    return Err(format!(
                        "JSONL suite line {} (exact task '{id}') requires a non-empty 'expected' field.",
                        idx + 1
                    ));
                }
            }
            ExternalTaskKind::Rust => {
                if harness.as_deref().unwrap_or("").trim().is_empty() {
                    return Err(format!(
                        "JSONL suite line {} (rust task '{id}') requires a non-empty 'harness' field.",
                        idx + 1
                    ));
                }
            }
        }
        tasks.push(ExternalSuiteTask {
            id,
            kind,
            prompt,
            expected,
            harness,
        });
    }
    Ok(tasks)
}
