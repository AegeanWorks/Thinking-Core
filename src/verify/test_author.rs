//! Test-authoring tasks for benchmark v2 (category test-author).
//!
//! The model receives a small Rust function and a spec and must write a test module. The
//! verifier compiles the function plus the tests (the tests must pass), then compiles the
//! same tests against deterministic mutants; the score is the fraction of mutants killed.
//! A test module that does not compile, fails on the original, or kills too few mutants fails.

/// One test-authoring task with its canonical source and deterministic mutants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestAuthorTask {
    pub id: String,
    pub spec: String,
    /// Canonical source the tests must pass against.
    pub source: String,
    /// Mutant sources the tests should reject.
    pub mutants: Vec<String>,
}

fn add_const(c: i64, delta: i64) -> String {
    format!("pub fn target(x: i64) -> i64 {{ x + {} }}\n", c + delta)
}

fn mul_const(k: i64, delta: i64) -> String {
    format!("pub fn target(x: i64) -> i64 {{ x * {} }}\n", k + delta)
}

fn affine(k: i64, c: i64, dk: i64, dc: i64) -> String {
    format!("pub fn target(x: i64) -> i64 {{ x * {} + {} }}\n", k + dk, c + dc)
}

fn abs_scaled(k: i64, dk: i64) -> String {
    format!(
        "pub fn target(a: i64, b: i64) -> i64 {{ (a - b).abs() * {} }}\n",
        k + dk
    )
}

fn clamp_shift(s: i64, ds: i64) -> String {
    format!(
        "pub fn target(v: i64, lo: i64, hi: i64) -> i64 {{ (v + {}).clamp(lo, hi) }}\n",
        s + ds
    )
}

impl TestAuthorTask {
    /// Prompt shown to the model: spec plus source; tests must be a single Rust block.
    pub fn prompt(&self) -> String {
        format!(
            "Write Rust unit tests for the function below. {}\nReply with only one \u{0060}\u{0060}\u{0060}rust block containing \u{0060}#[cfg(test)] mod tests\u{0060} with plain \u{0060}#[test]\u{0060} functions. Do not write benchmarks or \u{0060}#[bench]\u{0060} functions, and do not repeat the function itself.\n\nExample shape for a different function \u{0060}add_two\u{0060}:\n\u{0060}\u{0060}\u{0060}rust\n#[cfg(test)]\nmod tests {{\n    use super::add_two;\n    #[test]\n    fn adds_two() {{ assert_eq!(add_two(3), 5); }}\n}}\n\u{0060}\u{0060}\u{0060}\n\nSource:\n{}\n",
            self.spec, self.source
        )
    }
}

/// Returns the first balanced `mod tests { ... }` block in `code`, ignoring trailing prose or
/// further blocks the model emits after it. Returns `None` when no module opens.
pub fn first_test_module(code: &str) -> Option<String> {
    let start = code.find("mod tests")?;
    let open = start + code[start..].find('{')?;
    let bytes: Vec<char> = code.chars().collect();
    let start_idx = code[..start].chars().count();
    let open_idx = code[..=open].chars().count() - 1;
    let mut depth = 0i32;
    let mut i = open_idx;
    let mut in_line_comment = false;
    while i < bytes.len() {
        let c = bytes[i];
        if in_line_comment {
            if c == '\n' {
                in_line_comment = false;
            }
            i += 1;
            continue;
        }
        match c {
            '/' if bytes.get(i + 1) == Some(&'/') => {
                in_line_comment = true;
                i += 1;
            }
            '"' => {
                i += 1;
                while i < bytes.len() {
                    match bytes[i] {
                        '\\' => i += 1,
                        '"' => break,
                        _ => {}
                    }
                    i += 1;
                }
            }
            '\'' => {
                // Skip a single-quoted char literal, but not a lifetime like `'a`.
                let next = bytes.get(i + 1).copied();
                let after = bytes.get(i + 2).copied();
                let is_char_literal = match (next, after) {
                    (Some('\\'), _) => true,
                    (Some(ch), Some('\'')) => ch != '\n',
                    _ => false,
                };
                if is_char_literal {
                    i += 2;
                    while i < bytes.len() && bytes[i] != '\'' {
                        i += 1;
                    }
                }
            }
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    let end = i + 1;
                    return Some(bytes[start_idx..end].iter().collect());
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Injects `use super::*;` at the top of the module body so the function under test is in
/// scope. A model-supplied `use super::*` may also exist; overlapping glob imports compile.
pub fn scope_test_module(module: &str) -> String {
    match module.find('{') {
        Some(open) => {
            let mut out = String::with_capacity(module.len() + 24);
            out.push_str(&module[..=open]);
            out.push_str("\nuse super::*;\n");
            out.push_str(&module[open + 1..]);
            out
        }
        None => module.to_string(),
    }
}

/// Builds all 20 test-authoring tasks (5 families x 4 parameters).
pub fn test_author_tasks() -> Vec<TestAuthorTask> {
    let mut out = Vec::with_capacity(20);
    let mut push = |id: String, spec: String, source: String, mutants: Vec<String>| {
        out.push(TestAuthorTask { id, spec, source, mutants });
    };
    for (i, c) in [1i64, 7, -3, 42].into_iter().enumerate() {
        let src = add_const(c, 0);
        push(
            format!("tsta-0{i}"),
            format!("target(x) must return x plus {c}."),
            src,
            vec![add_const(c, 1), add_const(c, -1), add_const(-c, 0), format!("pub fn target(x: i64) -> i64 {{ {c} }}\n")],
        );
    }
    for (i, k) in [2i64, 5, -2, 10].into_iter().enumerate() {
        let src = mul_const(k, 0);
        push(
            format!("tsta-1{i}"),
            format!("target(x) must return x times {k}."),
            src,
            vec![mul_const(k, 1), mul_const(-k, 0), mul_const(1, 0), format!("pub fn target(x: i64) -> i64 {{ x + {k} }}\n")],
        );
    }
    for (i, (k, c)) in [(2i64, 3i64), (3, -1), (-2, 5), (7, 0)].into_iter().enumerate() {
        let src = affine(k, c, 0, 0);
        push(
            format!("tsta-2{i}"),
            format!("target(x) must return x times {k} plus {c}."),
            src,
            vec![affine(k, c, 1, 0), affine(k, c, 0, 1), affine(k, -c, 0, 0), format!("pub fn target(x: i64) -> i64 {{ x * {k} }}\n")],
        );
    }
    for (i, k) in [2i64, 3, 5, 10].into_iter().enumerate() {
        let src = abs_scaled(k, 0);
        push(
            format!("tsta-3{i}"),
            format!("target(a, b) must return the absolute difference of a and b times {k}."),
            src,
            vec![
                abs_scaled(k, 1),
                format!("pub fn target(a: i64, b: i64) -> i64 {{ (a - b) * {k} }}\n"),
                format!("pub fn target(a: i64, b: i64) -> i64 {{ (a + b).abs() * {k} }}\n"),
                "pub fn target(a: i64, b: i64) -> i64 { a.abs() - b.abs() }\n".to_string(),
            ],
        );
    }
    for (i, s) in [0i64, 1, -1, 5].into_iter().enumerate() {
        let src = clamp_shift(s, 0);
        push(
            format!("tsta-4{i}"),
            format!("target(v, lo, hi) must add {s} to v and clamp the result into [lo, hi]."),
            src,
            vec![
                clamp_shift(s, 1),
                "pub fn target(v: i64, lo: i64, hi: i64) -> i64 { (v - 1).clamp(lo, hi) }\n".to_string(),
                format!("pub fn target(v: i64, lo: i64, hi: i64) -> i64 {{ (v + {s}).max(lo) }}\n"),
                format!("pub fn target(v: i64, lo: i64, hi: i64) -> i64 {{ (v + {s}).min(hi) }}\n"),
            ],
        );
    }
    out
}
