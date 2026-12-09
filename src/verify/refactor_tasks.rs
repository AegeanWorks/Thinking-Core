//! Multi-file refactor tasks for benchmark v2 (category refactor).
//!
//! Each task is a tiny two-file Rust crate with a symbol used across module and re-export.
//! The model must return a mini-repo patch that renames the symbol everywhere; the verifier
//! applies the patch, checks no stale identifier remains, compiles the crate and runs two
//! canonical tests. The test file is verifier-owned, so a patch cannot edit its way to a pass.

/// One multi-file refactor task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefactorTask {
    pub id: String,
    pub old_symbol: String,
    pub new_symbol: String,
    /// Editable files: (relative path, contents).
    pub files: Vec<(String, String)>,
    /// Canonical test harness appended by the verifier (never part of the patch input).
    pub test_lib: String,
}

struct Skeleton {
    body: &'static str,
    offset: i64,
}

const SKELETONS: [Skeleton; 5] = [
    Skeleton { body: "x * 2", offset: 1 },
    Skeleton { body: "x * 3 + 2", offset: -1 },
    Skeleton { body: "x * x", offset: 3 },
    Skeleton { body: "-x", offset: 7 },
    Skeleton { body: "x + 100", offset: 5 },
];

const NAMES: [(&str, &str); 4] = [
    ("compute_double", "scale_value"),
    ("old_total", "new_total"),
    ("legacy_fn", "modern_fn"),
    ("deprecated_calc", "current_calc"),
];

/// Builds all 20 refactor tasks (5 skeletons x 4 symbol pairs).
pub fn refactor_tasks() -> Vec<RefactorTask> {
    let mut out = Vec::with_capacity(20);
    for (si, skeleton) in SKELETONS.iter().enumerate() {
        for (ni, (old_symbol, new_symbol)) in NAMES.iter().enumerate() {
            let id = format!("refac-{si}{ni}");
            let math = format!(
                "pub fn {old_symbol}(x: i64) -> i64 {{ {body} }}\npub fn assist(x: i64) -> i64 {{ {old_symbol}(x) + {offset} }}\n",
                body = skeleton.body,
                offset = skeleton.offset
            );
            let api = format!("pub use crate::math::{{assist, {old_symbol}}};\n");
            // Values for x = 4 under the canonical body: uses a small interpreter-free table.
            let v1 = match skeleton.body {
                "x * 2" => 8,
                "x * 3 + 2" => 14,
                "x * x" => 16,
                "-x" => -4,
                "x + 100" => 104,
                other => unreachable!("unknown skeleton body: {other}"),
            };
            let v2 = v1 + skeleton.offset;
            let test_lib = format!(
                "pub mod api;\npub mod math;\n#[cfg(test)]\nmod tests {{\n    use super::api;\n    #[test]\n    fn renamed_symbol_is_exported() {{ assert_eq!(api::{new_symbol}(4), {v1}); }}\n    #[test]\n    fn helper_uses_renamed_symbol() {{ assert_eq!(api::assist(4), {v2}); }}\n}}\n"
            );
            out.push(RefactorTask {
                id,
                old_symbol: old_symbol.to_string(),
                new_symbol: new_symbol.to_string(),
                files: vec![
                    ("src/math.rs".to_string(), math),
                    ("src/api.rs".to_string(), api),
                ],
                test_lib,
            });
        }
    }
    out
}

impl RefactorTask {
    /// Prompt shown to the model: rename in place and return each complete file.
    pub fn prompt(&self) -> String {
        let mut out = format!(
            "Rename the symbol `{}` to `{}` in every file below. Return every complete file, each preceded by a line `--- path ---` (no patch format, no commentary).

Files:
",
            self.old_symbol, self.new_symbol
        );
        for (path, content) in &self.files {
            out.push_str(&format!("
--- {path} ---
{content}"));
        }
        out
    }

    /// Parses complete-file sections from a response; returns one entry per editable file.
    pub fn extract_files(&self, response: &str) -> Option<Vec<(String, String)>> {
        let body = response.replace("```", "");
        let mut out: Vec<(String, String)> = Vec::new();
        let mut current: Option<String> = None;
        let mut buf = String::new();
        let flush = |out: &mut Vec<(String, String)>, current: &mut Option<String>, buf: &mut String| {
            if let Some(path) = current.take() {
                out.push((path, buf.trim().to_string()));
            }
            buf.clear();
        };
        for line in body.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("--- ").and_then(|r| r.strip_suffix(" ---")) {
                flush(&mut out, &mut current, &mut buf);
                if self.files.iter().any(|(p, _)| p == rest) {
                    current = Some(rest.to_string());
                }
            } else if current.is_some() {
                buf.push_str(line);
                buf.push('\n');
            }
        }
        flush(&mut out, &mut current, &mut buf);
        if self.files.iter().all(|(p, _)| out.iter().any(|(q, _)| q == p)) {
            Some(out)
        } else {
            None
        }
    }
}

/// True when the identifier appears as a whole word in the source text.
pub fn contains_word(text: &str, word: &str) -> bool {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|token| token == word)
}
