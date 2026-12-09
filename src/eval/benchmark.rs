//! Objective held-out evaluation benchmark suite and scorecard DTO (Zero-I/O Functional Core).

use crate::eval::mcnemar::wilson_ci_95;
use crate::types::{Task, TaskKind, VerificationResult};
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

/// Generates `pairs` counterfactual perturbation pairs across 3 distinct families:
/// 1) `<` vs `<=` parity boundary flip,
/// 2) depot shipped/arrived rate swap, and
/// 3) `i < j` vs `i <= j` combinatorics boundary flip.
///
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
        .map(|i| {
            let s = base + (i as u64) * 2;
            match i % 3 {
                0 => generate_perturbation_pair(s),
                1 => {
                    // Counterfactual depot rate swap: flips `ship` <-> `arrive` with identical numbers.
                    let h = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let start = ((h % 35) + 50) as i64;
                    let r_lo = (((h >> 8) % 5) + 3) as i64;
                    let r_hi = r_lo + (((h >> 16) % 4) + 2) as i64;
                    let days = (((h >> 24) % 5) + 3) as i64;
                    let ans_a = start + (r_hi - r_lo) * days;
                    let ans_b = start + (r_lo - r_hi) * days;
                    let make = |id_s: u64, ship: i64, arrive: i64, ans: i64| ProceduralPuzzle {
                        task: Task {
                            id: format!("proc-math-{id_s}"),
                            kind: TaskKind::MathLogic,
                            prompt: format!(
                                "A depot starts with {start} crates. Every day for {days} days, {ship} crates are shipped out and {arrive} crates arrive. How many crates remain? Reply with the integer."
                            ),
                            expected_signal: Some(ans.to_string()),
                        },
                        exact_answer: ans,
                    };
                    (make(s, r_lo, r_hi, ans_a), make(s + 1, r_hi, r_lo, ans_b))
                }
                _ => {
                    // Counterfactual combinatorics boundary flip: `i < j` vs `i <= j`.
                    // Disjoint `n` bands per split (and disjoint from reasoning Family 3's 6..=12):
                    // Train: 13..=18, Validation: 19..=24, LockedTest: 25..=30; k in 3..=7 (30 unique pairs/split).
                    let n_base: i64 = match split {
                        EvalSplit::Train => 13,
                        EvalSplit::Validation => 19,
                        EvalSplit::LockedTest | EvalSplit::AllHeldOut => 25,
                    };
                    let idx = i / 3;
                    let n = n_base + (idx % 6) as i64;
                    let k = 3 + ((idx / 6) % 5) as i64;
                    let mut cnt_strict = 0i64;
                    let mut cnt_incl = 0i64;
                    for x in 1..=n {
                        for y in x..=n {
                            if (x + y) % k == 0 {
                                cnt_incl += 1;
                                if x < y {
                                    cnt_strict += 1;
                                }
                            }
                        }
                    }
                    let make = |id_s: u64, op: &str, ans: i64| ProceduralPuzzle {
                        task: Task {
                            id: format!("proc-math-{id_s}"),
                            kind: TaskKind::MathLogic,
                            prompt: format!(
                                "How many pairs of integers (i, j) with 1 <= i {op} j <= {n} satisfy (i + j) is divisible by {k}? Reply with the integer."
                            ),
                            expected_signal: Some(ans.to_string()),
                        },
                        exact_answer: ans,
                    };
                    (make(s, "<", cnt_strict), make(s + 1, "<=", cnt_incl))
                }
            }
        })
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

/// Generates Train-only counterfactual math pairs for CPO: each pair shares the same
/// numeric structure but differs at the boundary, so the two answers differ by one.
/// The offset rotates deterministically inside the Train seed band.
pub fn perturbation_train_pairs(
    offset: usize,
    count: usize,
) -> Vec<(ProceduralPuzzle, ProceduralPuzzle)> {
    let base = EvalSplit::Train.math_base_seed() + 10_000;
    (0..count)
        .map(|i| {
            let s = base + ((offset + i) as u64) * 2;
            generate_perturbation_pair(s)
        })
        .collect()
}

/// Generates `count` diverse procedural reasoning puzzles across 5 distinct families
/// (multi-step inventory/linear word problems, modular/CRT constraint search, conditional
/// state-machine recurrence, pair combinatorics, and deductive ordering logic).
/// Strictly isolated across `Train` (`200_000..`), `Validation` (`250_000..`), and
/// `LockedTest` (`300_000..`) with zero overlap with `math_puzzles_for_split`.
pub fn reasoning_puzzles_for_split(
    split: EvalSplit,
    offset: usize,
    count: usize,
) -> Vec<ProceduralPuzzle> {
    if split == EvalSplit::AllHeldOut {
        let locked_n = count / 2;
        let val_n = count - locked_n;
        let mut out = reasoning_puzzles_for_split(EvalSplit::Validation, offset, val_n);
        out.extend(reasoning_puzzles_for_split(EvalSplit::LockedTest, offset, locked_n));
        return out;
    }
    const BAND: u64 = 10_000;
    let base: u64 = match split {
        EvalSplit::Train => 200_000,
        EvalSplit::Validation | EvalSplit::AllHeldOut => 250_000,
        EvalSplit::LockedTest => 300_000,
    };
    (0..count)
        .map(|i| {
            let slot = ((offset as u64).wrapping_add(i as u64)) % BAND;
            let seed = base + slot;
            let h1 = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let h2 = h1.wrapping_mul(6364136223846793005).wrapping_add(1);
            let (prompt, exact_answer) = match seed % 5 {
                0 => {
                    // Family 0: Multi-step linear inventory / rate word problem (always non-negative).
                    let start = ((h1 % 40) + 45) as i64;
                    let ship = (((h1 >> 8) % 7) + 3) as i64;
                    let arrive = (((h1 >> 16) % 9) + 4) as i64;
                    let days = (((h2 >> 8) % 6) + 3) as i64;
                    let bonus = (((h2 >> 16) % 5) + 1) as i64;
                    let ans = start + (arrive - ship) * days + bonus;
                    (
                        format!(
                            "A depot starts with {start} crates. Every day for {days} days, {ship} crates are shipped out and {arrive} crates arrive. At the end, {bonus} extra crates are added. How many crates are in the depot? Reply with the integer."
                        ),
                        ans,
                    )
                }
                1 => {
                    // Family 1: Modular / Chinese Remainder constraint search.
                    let d1 = [3i64, 4, 5, 7][((h1 >> 4) as usize) % 4];
                    let d2 = [4i64, 5, 6, 7][((h1 >> 12) as usize) % 4];
                    let d2 = if d2 == d1 { d1 + 2 } else { d2 };
                    let r1 = ((h2 >> 4) as i64).rem_euclid(d1);
                    let r2 = ((h2 >> 12) as i64).rem_euclid(d2);
                    let low = (((h2 >> 20) % 15) + 5) as i64;
                    let mut ans = low;
                    while ans % d1 != r1 || ans % d2 != r2 {
                        ans += 1;
                        if ans > low + d1 * d2 + 2 {
                            // Guaranteed coprime fallback if d1, d2 share factor and r1 != r2 mod gcd
                            break;
                        }
                    }
                    if ans % d1 != r1 || ans % d2 != r2 {
                        // Adjust r2 to be consistent with ans = low + d1
                        let fixed = low + ((r1 - low).rem_euclid(d1));
                        let r2_ok = fixed % d2;
                        (
                            format!(
                                "Find the smallest integer x >= {low} such that x mod {d1} == {r1} and x mod {d2} == {r2_ok}. Reply with the integer."
                            ),
                            fixed,
                        )
                    } else {
                        (
                            format!(
                                "Find the smallest integer x >= {low} such that x mod {d1} == {r1} and x mod {d2} == {r2}. Reply with the integer."
                            ),
                            ans,
                        )
                    }
                }
                2 => {
                    // Family 2: Conditional state-machine recurrence.
                    let v0 = (((h1 >> 4) % 12) + 4) as i64;
                    let c_even = (((h1 >> 12) % 5) + 1) as i64;
                    let c_odd = (((h2 >> 4) % 5) + 2) as i64;
                    let steps = (((h2 >> 12) % 3) + 3) as usize;
                    let mut v = v0;
                    for _ in 0..steps {
                        if v % 2 == 0 {
                            v = v / 2 + c_even;
                        } else {
                            v += c_odd;
                        }
                    }
                    (
                        format!(
                            "Start with v = {v0}. Repeat {steps} times: if v is even, set v = v / 2 + {c_even}; if v is odd, set v = v + {c_odd}. What is the final value of v? Reply with the integer."
                        ),
                        v,
                    )
                }
                3 => {
                    // Family 3: Pair combinatorics with divisibility constraint.
                    let n = (((h1 >> 4) % 7) + 6) as i64; // 6..=12
                    let k = (((h2 >> 4) % 4) + 3) as i64; // 3..=6
                    let mut cnt = 0i64;
                    for x in 1..=n {
                        for y in (x + 1)..=n {
                            if (x + y) % k == 0 {
                                cnt += 1;
                            }
                        }
                    }
                    (
                        format!(
                            "How many unordered pairs of integers (i, j) with 1 <= i < j <= {n} satisfy (i + j) is divisible by {k}? Reply with the integer."
                        ),
                        cnt,
                    )
                }
                _ => {
                    // Family 4: Deductive ordering logic (5 nodes with unique total order).
                    let names = ["A", "B", "C", "D", "E"];
                    // Deterministic permutation via Fisher-Yates using h1/h2.
                    let mut order = [0usize, 1, 2, 3, 4];
                    let mut rng = h1 ^ h2;
                    for k in (1..5).rev() {
                        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let j = (rng as usize) % (k + 1);
                        order.swap(k, j);
                    }
                    let q_pos = ((h2 >> 24) as usize) % 5; // 0..4 => rank 1..5
                    let q_name = names[order[q_pos]];
                    let (n0, n1, n2, n3, n4) = (
                        names[order[0]],
                        names[order[1]],
                        names[order[2]],
                        names[order[3]],
                        names[order[4]],
                    );
                    (
                        format!(
                            "Five servers A, B, C, D, E have distinct latencies ranked 1 (fastest) to 5 (slowest). Clues: {n0} is faster than {n1}; {n2} is slower than {n1} and faster than {n3}; {n4} is slower than {n3}. What is the rank (1 to 5) of server {q_name}? Reply with the integer."
                        ),
                        (q_pos + 1) as i64,
                    )
                }
            };
            ProceduralPuzzle {
                task: Task {
                    id: format!("proc-reason-{seed}"),
                    kind: TaskKind::MathLogic,
                    prompt,
                    expected_signal: Some(exact_answer.to_string()),
                },
                exact_answer,
            }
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
            let q = seed / 20;
            let a = ((seed.wrapping_mul(17).wrapping_add(3)) % 9 + 2) as i64;
            let b = ((seed.wrapping_mul(31).wrapping_add(5)) % 8 + 2) as i64;
            let c = ((seed.wrapping_mul(13).wrapping_add(7)) % 11) as i64;
            let (prompt, expected) = match seed % 20 {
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
                    let v = if q.is_multiple_of(2) { a } else { -b };
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction isPositive(v) {{ return v > 0; }}\n```\n\nWhat does isPositive({v}) return? Reply with only the value."
                        ),
                        if v > 0 { "true" } else { "false" }.to_string(),
                    )
                }
                4 => {
                    let wa = WORDS_A[(q as usize) % WORDS_A.len()];
                    let wb = WORDS_B[((q / 6) as usize) % WORDS_B.len()];
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction concatPair(a, b) {{ return a + \"-\" + b; }}\n```\n\nWhat does concatPair(\"{wa}\", \"{wb}\") return? Reply with only the value."
                        ),
                        format!("{wa}-{wb}"),
                    )
                }
                5 => {
                    let len = (q % 5 + 2) as usize;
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
                    let n = (q % 5 + 2) as i64;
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
                    let wa = WORDS_A[(q as usize) % WORDS_A.len()];
                    let rev: String = wa.chars().rev().collect();
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction flipWord(w) {{ return w.split(\"\").reverse().join(\"\"); }}\n```\n\nWhat does flipWord(\"{wa}\") return? Reply with only the value."
                        ),
                        rev,
                    )
                }
                10 => {
                    let wa = WORDS_A[(q as usize) % WORDS_A.len()];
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
                    let wa = WORDS_A[(q as usize) % WORDS_A.len()];
                    let first = wa.chars().next().unwrap_or('a');
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction firstChar(s) {{ return s[0]; }}\n```\n\nWhat does firstChar(\"{wa}\") return? Reply with only the value."
                        ),
                        first.to_string(),
                    )
                }
                15 => {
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
                16 => {
                    let limit = a + b;
                    let mut sum = 0i64;
                    for k in 1..=10 {
                        if sum + k > limit {
                            break;
                        }
                        sum += k;
                    }
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction sumUntil(lim) {{ let s = 0; for (let k = 1; k <= 10; k += 1) {{ if (s + k > lim) break; s += k; }} return s; }}\n```\n\nWhat does sumUntil({limit}) return? Reply with only the value."
                        ),
                        sum.to_string(),
                    )
                }
                17 => {
                    let xs = [a, b, c, a + 1];
                    let mut ev = 0i64;
                    for &v in &xs {
                        if v % 2 == 0 {
                            ev += v;
                        }
                    }
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction evenTotal(arr) {{ let s = 0; for (const x of arr) {{ if (x % 2 === 0) s += x; }} return s; }}\n```\n\nWhat does evenTotal([{}, {}, {}, {}]) return? Reply with only the value.",
                            xs[0], xs[1], xs[2], xs[3]
                        ),
                        ev.to_string(),
                    )
                }
                18 => {
                    let res = (a + 1) * 2 + b;
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction stepA(x) {{ return (x + 1) * 2; }}\nfunction stepB(x, y) {{ return stepA(x) + y; }}\n```\n\nWhat does stepB({a}, {b}) return? Reply with only the value."
                        ),
                        res.to_string(),
                    )
                }
                _ => {
                    let key = if q.is_multiple_of(2) { "alpha" } else { "beta" };
                    let ans = if key == "alpha" { a } else { b };
                    (
                        format!(
                            "Read this JavaScript function:\n\n```js\nfunction lookupVal(k) {{ const m = {{ alpha: {a}, beta: {b} }}; return m[k] ?? 0; }}\n```\n\nWhat does lookupVal(\"{key}\") return? Reply with only the value."
                        ),
                        ans.to_string(),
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

/// Maps any benchmark `task_id` to a canonical capability category, preserving the
/// in-distribution vs. out-of-distribution (OOD / catastrophic-forgetting canary) distinction.
pub fn classify_outcome_category(task_id: &str) -> &'static str {
    if task_id.contains('+') {
        "pairs"
    } else if task_id.starts_with("nlm-") {
        "nl_math"
    } else if task_id.starts_with("refac-") {
        "refactor"
    } else if task_id.starts_with("tsta-") {
        "test_author"
    } else if task_id.starts_with("patch-") {
        "repo_patch"
    } else if task_id.starts_with("locnear-") {
        "repo_localize_near"
    } else if task_id.starts_with("locband-") {
        "repo_localize_band"
    } else if task_id.starts_with("locfunc-") {
        "repo_localize_func"
    } else if task_id.starts_with("loc-") {
        "repo_localize"
    } else if task_id.starts_with("doc-") {
        "long_doc"
    } else if task_id.starts_with("schema-") {
        "schema"
    } else if task_id.starts_with("proc-math-") {
        "math"
    } else if task_id.starts_with("proc-reason-") || task_id.starts_with("proc-reas-") {
        "reasoning"
    } else if task_id.starts_with("rust-")
        || task_id.starts_with("train-rust-")
        || task_id.starts_with("train-proc-rust-")
        || task_id.starts_with("val-rust-")
        || task_id.starts_with("test-rust-")
    {
        "rust"
    } else if task_id.starts_with("train-py-")
        || task_id.starts_with("val-py-")
        || task_id.starts_with("test-py-")
        || task_id.starts_with("train-proc-py-")
    {
        "python"
    } else if task_id.starts_with("train-cpp-")
        || task_id.starts_with("val-cpp-")
        || task_id.starts_with("test-cpp-")
        || task_id.starts_with("train-proc-cpp-")
    {
        "cpp"
    } else if task_id.starts_with("train-html-")
        || task_id.starts_with("val-html-")
        || task_id.starts_with("test-html-")
        || task_id.starts_with("train-proc-html-")
    {
        "html"
    } else if task_id.starts_with("repo-") {
        "mini_repo"
    } else if task_id.starts_with("ctx-") {
        "context"
    } else if task_id.starts_with("anvil-code-") {
        "ood_code_read"
    } else if task_id.starts_with("anvil-recall-") {
        "ood_recall"
    } else if task_id.starts_with("anvil-context-") {
        "ood_context"
    } else if task_id.starts_with("anvil-reasoning-") {
        "ood_reasoning"
    } else {
        "other"
    }
}

/// Aggregates `(task_id, passed)` outcomes into canonical capability buckets `(name, passed, total)`.
pub fn summarize_outcomes_by_category(outcomes: &[(String, bool)]) -> Vec<(&'static str, usize, usize)> {
    const ORDER: [&str; 24] = [
        "math",
        "nl_math",
        "reasoning",
        "pairs",
        "rust",
        "python",
        "cpp",
        "html",
        "mini_repo",
        "repo_patch",
        "repo_localize",
        "repo_localize_near",
        "repo_localize_band",
        "repo_localize_func",
        "refactor",
        "test_author",
        "long_doc",
        "schema",
        "context",
        "ood_code_read",
        "ood_recall",
        "ood_context",
        "ood_reasoning",
        "other",
    ];
    let mut counts = [(0usize, 0usize); 24];
    for (tid, passed) in outcomes {
        let cat = classify_outcome_category(tid);
        if let Some(idx) = ORDER.iter().position(|&k| k == cat) {
            counts[idx].1 += 1;
            if *passed {
                counts[idx].0 += 1;
            }
        }
    }
    ORDER
        .iter()
        .zip(counts)
        .filter(|(_, (_, total))| *total > 0)
        .map(|(&name, (p, t))| (name, p, t))
        .collect()
}

/// Formats a compact 1-line human-readable capability breakdown from `summarize_outcomes_by_category`.
pub fn format_category_breakdown_line(cats: &[(&'static str, usize, usize)]) -> String {
    cats.iter()
        .map(|(name, p, t)| format!("{name}={p}/{t} ({:.1}%)", (*p as f64 / *t as f64) * 100.0))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Formats a compact JSON object mapping each capability category to `[passed, total]`.
pub fn format_category_breakdown_json(cats: &[(&'static str, usize, usize)]) -> String {
    let inner = cats
        .iter()
        .map(|(name, p, t)| format!("\"{name}\":[{p},{t}]"))
        .collect::<Vec<_>>()
        .join(",");
    format!("{{{inner}}}")
}


/// Wilson 95% score interval for a pass rate (z = 1.96). Returns (low, high) in [0, 1].
pub fn wilson_interval(passed: usize, total: usize) -> (f64, f64) {
    if total == 0 {
        return (0.0, 1.0);
    }
    let n = total as f64;
    let p = passed as f64 / n;
    let z = 1.96;
    let denom = 1.0 + (z * z) / n;
    let center = (p + (z * z) / (2.0 * n)) / denom;
    let margin = z * ((p * (1.0 - p) / n + (z * z) / (4.0 * n * n)).sqrt()) / denom;
    ((center - margin).max(0.0), (center + margin).min(1.0))
}

/// Category line with per-category 95% Wilson intervals, e.g. `math=12/20 (60.0%, CI 38.7-78.1%)`.
pub fn format_category_breakdown_ci_line(cats: &[(&'static str, usize, usize)]) -> String {
    cats.iter()
        .filter(|(_, _, t)| *t > 0)
        .map(|(name, p, t)| {
            let (lo, hi) = wilson_interval(*p, *t);
            format!(
                "{name}={p}/{t} ({:.1}%, CI {:.1}-{:.1}%)",
                (*p as f64 / *t as f64) * 100.0,
                lo * 100.0,
                hi * 100.0
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Pairs two outcome sets by task id and returns per-category (name, improved, regressed).
pub fn category_paired_changes(
    baseline: &[(String, bool)],
    candidate: &[(String, bool)],
) -> Vec<(String, usize, usize)> {
    let mut cats: Vec<(String, usize, usize)> = Vec::new();
    for (id, base_ok) in baseline {
        let Some((_, cand_ok)) = candidate.iter().find(|(cid, _)| cid == id) else {
            continue;
        };
        if base_ok == cand_ok {
            continue;
        }
        let cat = classify_outcome_category(id).to_string();
        match cats.iter_mut().find(|(c, _, _)| c == &cat) {
            Some((_, imp, reg)) => {
                if *cand_ok {
                    *imp += 1;
                } else {
                    *reg += 1;
                }
            }
            None => {
                let entry = if *cand_ok { (cat, 1, 0) } else { (cat, 0, 1) };
                cats.push(entry);
            }
        }
    }
    cats
}

/// First category whose candidate accuracy falls below the baseline's lower 95% Wilson bound.
pub fn first_category_drop_beyond_ci(
    baseline: &[(String, bool)],
    candidate: &[(String, bool)],
) -> Option<(String, usize, usize)> {
    let mut seen: Vec<String> = Vec::new();
    for (id, _) in baseline {
        let cat = classify_outcome_category(id);
        if seen.iter().any(|c| c == cat) {
            continue;
        }
        seen.push(cat.to_string());
        let base: Vec<&(String, bool)> = baseline
            .iter()
            .filter(|(i, _)| classify_outcome_category(i) == cat)
            .collect();
        let cand: Vec<&(String, bool)> = candidate
            .iter()
            .filter(|(i, _)| classify_outcome_category(i) == cat)
            .collect();
        if cand.len() != base.len() || base.is_empty() {
            continue;
        }
        let base_passed = base.iter().filter(|entry| entry.1).count();
        let cand_passed = cand.iter().filter(|entry| entry.1).count();
        let (lower, _) = wilson_interval(base_passed, base.len());
        if (cand_passed as f64) < lower * base.len() as f64 {
            return Some((cat.to_string(), base_passed, cand_passed));
        }
    }
    None
}

/// Maps any benchmark `task_id` into one of the 3 top-level capability pillars and a readable
/// sub-skill label (`code-gen`, `repo-patch`, `code-trace`, `math`, `reasoning`, `counterfactual`,
/// `long-context`, `recall`).
pub fn classify_outcome_pillar(task_id: &str) -> (&'static str, &'static str) {
    match classify_outcome_category(task_id) {
        "rust" | "python" | "cpp" | "html" => ("Coding & SWE", "code-gen"),
        "mini_repo" => ("Coding & SWE", "repo-patch"),
        "repo_patch" => ("Coding & SWE", "repo-fix"),
        "repo_localize" => ("Coding & SWE", "localize"),
        "repo_localize_near" => ("Coding & SWE", "localize-near"),
        "repo_localize_band" => ("Coding & SWE", "localize-band"),
        "repo_localize_func" => ("Coding & SWE", "localize-func"),
        "refactor" => ("Coding & SWE", "refactor"),
        "test_author" => ("Coding & SWE", "test-author"),
        "ood_code_read" => ("Coding & SWE", "code-trace"),
        "math" => ("Reasoning & Math", "math"),
        "nl_math" => ("Reasoning & Math", "nl-math"),
        "reasoning" | "ood_reasoning" => ("Reasoning & Math", "reasoning"),
        "pairs" => ("Reasoning & Math", "counterfactual"),
        "context" | "ood_context" => ("Context & Recall", "long-context"),
        "long_doc" => ("Context & Recall", "long-doc"),
        "schema" => ("Context & Recall", "schema"),
        "ood_recall" => ("Context & Recall", "recall"),
        _ => ("Other", "other"),
    }
}

/// Aggregates `(task_id, passed)` outcomes into the 3 top-level capability pillars.
pub fn summarize_outcomes_by_pillar(
    outcomes: &[(String, bool)],
) -> Vec<(&'static str, usize, usize)> {
    const ORDER: [&str; 4] = [
        "Coding & SWE",
        "Reasoning & Math",
        "Context & Recall",
        "Other",
    ];
    let mut counts = [(0usize, 0usize); 4];
    for (tid, passed) in outcomes {
        let (pillar, _) = classify_outcome_pillar(tid);
        if let Some(idx) = ORDER.iter().position(|&k| k == pillar) {
            counts[idx].1 += 1;
            if *passed {
                counts[idx].0 += 1;
            }
        }
    }
    ORDER
        .iter()
        .zip(counts)
        .filter(|(_, (_, total))| *total > 0)
        .map(|(&name, (p, t))| (name, p, t))
        .collect()
}

/// Aggregates `(task_id, passed)` outcomes into readable sub-skill labels (`code-gen`,
/// `repo-patch`, `code-trace`, `math`, `reasoning`, `counterfactual`, `long-context`, `recall`).
pub fn summarize_outcomes_by_subskill(
    outcomes: &[(String, bool)],
) -> Vec<(&'static str, usize, usize)> {
    const ORDER: [&str; 9] = [
        "code-gen",
        "repo-patch",
        "code-trace",
        "math",
        "reasoning",
        "counterfactual",
        "long-context",
        "recall",
        "other",
    ];
    let mut counts = [(0usize, 0usize); 9];
    for (tid, passed) in outcomes {
        let (_, sub) = classify_outcome_pillar(tid);
        if let Some(idx) = ORDER.iter().position(|&k| k == sub) {
            counts[idx].1 += 1;
            if *passed {
                counts[idx].0 += 1;
            }
        }
    }
    ORDER
        .iter()
        .zip(counts)
        .filter(|(_, (_, total))| *total > 0)
        .map(|(&name, (p, t))| (name, p, t))
        .collect()
}

/// Formats a compact 1-line human-readable 3-pillar summary.
pub fn format_pillar_breakdown_line(pillars: &[(&'static str, usize, usize)]) -> String {
    pillars
        .iter()
        .map(|(name, p, t)| format!("{name}={p}/{t} ({:.1}%)", (*p as f64 / *t as f64) * 100.0))
        .collect::<Vec<_>>()
        .join(" | ")
}

/// Procedural context-retrieval & needle-in-a-haystack suite (3 families: distractor KV needle,
/// 2-hop config/alias resolution, and temporal state override) with strictly disjoint vocabularies
/// and seed bands across `Train`, `Validation`, and `LockedTest`.
pub fn context_tasks_for_split(split: EvalSplit, count: usize) -> Vec<ExternalSuiteTask> {
    if split == EvalSplit::AllHeldOut {
        let locked_n = count / 2;
        let val_n = count - locked_n;
        let mut out = context_tasks_for_split(EvalSplit::Validation, val_n);
        out.extend(context_tasks_for_split(EvalSplit::LockedTest, locked_n));
        return out;
    }
    let (prefix, base_seed, entities): (&str, u64, &[&str; 8]) = match split {
        EvalSplit::Train => (
            "ctx-train",
            10_000,
            &["amber", "birch", "cedar", "delta", "ember", "flint", "grove", "haven"],
        ),
        EvalSplit::Validation => (
            "ctx-val",
            50_000,
            &["ivory", "juniper", "kestrel", "lumen", "maple", "nimbus", "onyx", "prism"],
        ),
        EvalSplit::LockedTest | EvalSplit::AllHeldOut => (
            "ctx-test",
            100_000,
            &["quartz", "raven", "saffron", "timber", "umbra", "velvet", "willow", "zephyr"],
        ),
    };
    (0..count)
        .map(|i| build_context_task(prefix, base_seed + i as u64, entities))
        .collect()
}

/// Generates `count` procedural `Train`-only context-retrieval tasks starting at `offset`.
pub fn context_tasks_for_train_offset(offset: usize, count: usize) -> Vec<ExternalSuiteTask> {
    const TRAIN_ENTITIES: [&str; 8] = [
        "amber", "birch", "cedar", "delta", "ember", "flint", "grove", "haven",
    ];
    (0..count)
        .map(|i| {
            let seed = 10_000u64.wrapping_add((offset as u64).wrapping_add(i as u64));
            build_context_task("ctx-train", seed, &TRAIN_ENTITIES)
        })
        .collect()
}

fn build_context_task(prefix: &str, seed: u64, entities: &[&str; 8]) -> ExternalSuiteTask {
    let h = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let target_idx = ((h >> 8) as usize) % entities.len();
    let target = entities[target_idx];
    let code_base = 1000 + ((h >> 16) % 7000);
    match seed % 3 {
        0 => {
            // Family 0: Distractor key-value needle at variable depth.
            let mut lines = Vec::with_capacity(10);
            let mut answer = String::new();
            let depth = ((h >> 24) as usize) % entities.len();
            for pos in 0..entities.len() {
                let idx = (target_idx + entities.len() - depth + pos) % entities.len();
                let ent = entities[idx];
                let code = format!("K{}", code_base + (idx as u64) * 37 + 11);
                let owner = format!("team-{}", (idx * 3 + 1) % 7);
                lines.push(format!(
                    "[record {:02}] project={ent} owner={owner} token={code} status=active",
                    pos + 1
                ));
                if idx == target_idx {
                    answer = code;
                }
            }
            // Add decoy with similar prefix to test exact key matching.
            lines.push(format!(
                "[record 09] project={target}-legacy owner=team-9 token=K{} status=archived",
                code_base + 999
            ));
            ExternalSuiteTask {
                id: format!("{prefix}-kv-{seed}"),
                kind: ExternalTaskKind::Exact,
                prompt: format!(
                    "Read the project registry below:\n{}\n\nWhat is the exact `token` for project `{target}` (not `{target}-legacy`)? Reply with only the token.",
                    lines.join("\n")
                ),
                expected: answer,
                harness: None,
            }
        }
        1 => {
            // Family 1: 2-hop service -> cluster -> port resolution amid distractors.
            let mut lines = Vec::with_capacity(12);
            let mut answer = String::new();
            let cluster_shift = (((h >> 20) as usize) % 5) + 1;
            for (idx, ent) in entities.iter().enumerate() {
                let cid = (idx + cluster_shift) % entities.len();
                let cluster = format!("cluster-{}", entities[cid]);
                lines.push(format!("service `{ent}` routes_to `{cluster}`"));
            }
            for (cid, cname) in entities.iter().enumerate() {
                let port = 4000 + ((code_base + (cid as u64) * 53) % 4500);
                lines.push(format!("`cluster-{cname}` backup_port = {port}"));
                if cid == (target_idx + cluster_shift) % entities.len() {
                    answer = port.to_string();
                }
            }
            ExternalSuiteTask {
                id: format!("{prefix}-hop-{seed}"),
                kind: ExternalTaskKind::Exact,
                prompt: format!(
                    "Read the routing configuration below:\n{}\n\nWhat is the `backup_port` used by service `{target}`? Reply with only the port number.",
                    lines.join("\n")
                ),
                expected: answer,
                harness: None,
            }
        }
        _ => {
            // Family 2: Temporal state override (target key updated 3 times amid distractors).
            let v1 = 100 + ((h >> 12) % 200) as i64;
            let v2 = v1 + 25 + ((h >> 20) % 70) as i64;
            let v3 = v2 - 10 - ((h >> 28) % 40) as i64;
            let d1 = entities[(target_idx + 1) % entities.len()];
            let d2 = entities[(target_idx + 2) % entities.len()];
            let d3 = entities[(target_idx + 3) % entities.len()];
            let log = format!(
                "t=1: set {d1} = {}\nt=2: set {target} = {v1}\nt=3: set {d2} = {}\nt=4: update {target} = {v2}\nt=5: set {d3} = {}\nt=6: update {d1} = {}\nt=7: override {target} = {v3}\nt=8: update {d2} = {}",
                v1 + 7,
                v2 + 13,
                v3 + 19,
                v2 + 31,
                v3 + 41
            );
            ExternalSuiteTask {
                id: format!("{prefix}-state-{seed}"),
                kind: ExternalTaskKind::Exact,
                prompt: format!(
                    "Read the chronological state log below:\n{log}\n\nWhat is the final value of `{target}` after t=8? Reply with only the integer."
                ),
                expected: v3.to_string(),
                harness: None,
            }
        }
    }
}

/// Verifier kind for an external JSONL benchmark task (`--suite <file.jsonl>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExternalTaskKind {
    Math,
    Exact,
    Rust,
    /// HumanEval/MBPP-style Python: run the response plus a test harness in the Python sandbox.
    Python,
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
            "python" => ExternalTaskKind::Python,
            other => {
                return Err(format!(
                    "JSONL suite line {} has unknown kind '{other}' (expected math|exact|rust|python).",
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
            ExternalTaskKind::Python => {
                if harness.as_deref().unwrap_or("").trim().is_empty() {
                    return Err(format!(
                        "JSONL suite line {} (python task '{id}') requires a non-empty 'harness' field.",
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
