//! Native Rust exact integer/rational math verifier, parametric procedural puzzle
//! generator (anti-memorization), and counterfactual perturbation pair generator.

use crate::types::{Task, TaskKind, VerificationResult};

/// A freshly generated procedural reasoning puzzle with an exact ground-truth answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProceduralPuzzle {
    pub task: Task,
    pub exact_answer: i64,
}

/// Generates a freshly parameterized modular-arithmetic & constraint puzzle that
/// cannot be memorized from static training data.
pub fn generate_procedural_puzzle(seed: u64) -> ProceduralPuzzle {
    let a = ((seed.wrapping_mul(6364136223846793005).wrapping_add(1) >> 32) % 17 + 3) as i64;
    let b = ((seed.wrapping_mul(1442695040888963407).wrapping_add(7) >> 32) % 19 + 2) as i64;
    let limit = ((seed >> 8) % 25 + 15) as i64;
    let strict = seed.is_multiple_of(2);

    // Count integers x in [1, limit] (or [1, limit) if strict) such that (a * x + b) is even.
    let upper = if strict { limit - 1 } else { limit };
    let mut count = 0i64;
    for x in 1..=upper {
        if (a * x + b).rem_euclid(2) == 0 {
            count += 1;
        }
    }
    let op = if strict { "<" } else { "<=" };
    let prompt = format!(
        "Count positive integers x with 1 <= x {op} {limit} such that ({a}*x + {b}) is even. Reply with the integer."
    );
    ProceduralPuzzle {
        task: Task {
            id: format!("proc-math-{seed}"),
            kind: TaskKind::MathLogic,
            prompt,
            expected_signal: Some(count.to_string()),
        },
        exact_answer: count,
    }
}

/// Generates a true 1-token counterfactual perturbation pair (identical `a, b, limit`, flipping
/// only `<` <-> `<=` on the boundary) where `(a * limit + b)` is guaranteed even so
/// `inclusive.exact_answer == strict.exact_answer + 1`.
pub fn generate_perturbation_pair(seed: u64) -> (ProceduralPuzzle, ProceduralPuzzle) {
    let base_seed = seed & !1;
    let flipped_seed = base_seed | 1;
    let a = ((base_seed.wrapping_mul(6364136223846793005).wrapping_add(1) >> 32) % 17 + 3) as i64;
    let mut b =
        ((base_seed.wrapping_mul(1442695040888963407).wrapping_add(7) >> 32) % 19 + 2) as i64;
    let mut limit = ((base_seed >> 8) % 25 + 15) as i64;
    // Guarantee the boundary x = limit itself satisfies (a * limit + b) % 2 == 0 so flipping
    // `<` to `<=` always changes the exact answer by +1.
    if (a * limit + b).rem_euclid(2) != 0 {
        if a.rem_euclid(2) != 0 {
            limit += 1;
        } else {
            b += 1;
        }
    }
    let mut count_strict = 0i64;
    for x in 1..limit {
        if (a * x + b).rem_euclid(2) == 0 {
            count_strict += 1;
        }
    }
    let count_inclusive = count_strict + 1;
    let make = |id_s: u64, op: &str, count: i64| ProceduralPuzzle {
        task: Task {
            id: format!("proc-math-{id_s}"),
            kind: TaskKind::MathLogic,
            prompt: format!(
                "Count positive integers x with 1 <= x {op} {limit} such that ({a}*x + {b}) is even. Reply with the integer."
            ),
            expected_signal: Some(count.to_string()),
        },
        exact_answer: count,
    };
    (
        make(base_seed, "<", count_strict),
        make(flipped_seed, "<=", count_inclusive),
    )
}

/// Verifies an integer answer extracted from the final line of a model response.
pub fn verify_integer_answer(response: &str, expected: i64) -> VerificationResult {
    let trimmed = response.trim();
    let parsed = trimmed
        .split_whitespace()
        .rev()
        .find_map(|tok| tok.trim_matches(|c: char| !c.is_ascii_digit() && c != '-').parse::<i64>().ok());

    match parsed {
        Some(val) if val == expected => VerificationResult {
            passed: true,
            score: 1.0,
            diagnostics: format!("Exact match: {val}"),
            elapsed_ms: 0,
        },
        Some(val) => VerificationResult {
            passed: false,
            score: 0.0,
            diagnostics: format!("Expected {expected}, got {val}"),
            elapsed_ms: 0,
        },
        None => VerificationResult {
            passed: false,
            score: 0.0,
            diagnostics: "No integer found in answer.".to_string(),
            elapsed_ms: 0,
        },
    }
}
