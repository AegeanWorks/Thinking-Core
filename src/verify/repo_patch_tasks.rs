//! Repo-patch tasks for benchmark v2 (category repo-patch).
//!
//! Ten tasks per injected bug draw on a vendored, pinned snapshot of the MIT/Apache-2.0
//! `heck` crate (src files, license, commit in `bench_v2/vendor/heck`). Each task ships a
//! visible failing regression test; the verifier applies the model's unified diff, then runs
//! the crate's own tests plus a hidden case. Bugs are single-token source regressions on
//! word-boundary segmentation.

/// One repo-patch task: a bug id plus a visible and a hidden API assertion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoPatchTask {
    pub id: String,
    pub bug: &'static str,
    pub api: &'static str,
    pub visible_input: &'static str,
    pub visible_expected: &'static str,
    pub hidden_input: &'static str,
    pub hidden_expected: &'static str,
}

/// Vendored snapshot files (relative path, contents), exactly as pinned upstream.
pub fn heck_snapshot() -> Vec<(String, String)> {
    vec![
        ("Cargo.toml".to_string(), include_str!("../../bench_v2/vendor/heck/Cargo.toml").to_string()),
        ("src/lib.rs".to_string(), include_str!("../../bench_v2/vendor/heck/src/lib.rs").to_string()),
        ("src/kebab.rs".to_string(), include_str!("../../bench_v2/vendor/heck/src/kebab.rs").to_string()),
        ("src/lower_camel.rs".to_string(), include_str!("../../bench_v2/vendor/heck/src/lower_camel.rs").to_string()),
        ("src/shouty_kebab.rs".to_string(), include_str!("../../bench_v2/vendor/heck/src/shouty_kebab.rs").to_string()),
        ("src/shouty_snake.rs".to_string(), include_str!("../../bench_v2/vendor/heck/src/shouty_snake.rs").to_string()),
        ("src/snake.rs".to_string(), include_str!("../../bench_v2/vendor/heck/src/snake.rs").to_string()),
        ("src/title.rs".to_string(), include_str!("../../bench_v2/vendor/heck/src/title.rs").to_string()),
        ("src/train.rs".to_string(), include_str!("../../bench_v2/vendor/heck/src/train.rs").to_string()),
        ("src/upper_camel.rs".to_string(), include_str!("../../bench_v2/vendor/heck/src/upper_camel.rs").to_string()),
    ]
}

/// The exact single-token regressions injected per bug id.
pub fn bug_mutations() -> [(&'static str, &'static str, &'static str); 4] {
    [
        (
            "b1",
            "if next_mode == WordMode::Lowercase && next.is_uppercase() {",
            "if next_mode == WordMode::Lowercase && next.is_lowercase() {",
        ),
        (
            "b2",
            "mode == WordMode::Uppercase && c.is_uppercase() && next.is_lowercase()",
            "mode == WordMode::Uppercase && c.is_uppercase() && next.is_uppercase()",
        ),
        (
            "b3",
            "with_word(&word[init..], f)?;",
            "with_word(&word[..], f)?;",
        ),
        (
            "b4",
            "let mut init = 0;",
            "let mut init = 1;",
        ),
    ]
}

/// Applies the named bug to the snapshot in place. Returns false when the bug id is unknown.
pub fn inject_bug(files: &mut [(String, String)], bug: &str) -> bool {
    let Some((_, from, to)) = bug_mutations().into_iter().find(|(id, _, _)| *id == bug) else {
        return false;
    };
    let Some((_, lib)) = files.iter_mut().find(|(p, _)| p == "src/lib.rs") else {
        return false;
    };
    if !lib.contains(from) {
        return false;
    }
    *lib = lib.replace(from, to);
    true
}

/// The exact line in the bug-injected snapshot that carries the regression.
pub fn buggy_line(bug: &str) -> Option<String> {
    let mut files = heck_snapshot();
    if !inject_bug(&mut files, bug) {
        return None;
    }
    let (_, _, to) = bug_mutations().into_iter().find(|(id, _, _)| *id == bug)?;
    let lib = files.iter().find(|(p, _)| p == "src/lib.rs")?.1.clone();
    lib.lines().find(|line| line.contains(to)).map(str::to_string)
}

/// A quoted line counts as "near" when it lies within this many physical lines of the bug.
pub const NEAR_LINES: usize = 3;
/// A wider "band" grade (likely same function) for a coarser localization signal.
pub const BAND_LINES: usize = 10;

/// Index of the mutated line inside the bug-injected `src/lib.rs`.
pub fn buggy_index(bug: &str) -> Option<usize> {
    let mut files = heck_snapshot();
    if !inject_bug(&mut files, bug) {
        return None;
    }
    let (_, _, to) = bug_mutations().into_iter().find(|(id, _, _)| *id == bug)?;
    let lib = files.iter().find(|(p, _)| p == "src/lib.rs")?.1.clone();
    lib.lines().position(|line| line.contains(to))
}

/// Distance between the quoted OLD line and the mutated line: `Some(0)` is exact, any
/// `Some(d)` with `d <= NEAR_LINES` is near, and `None` is a miss. Trailing whitespace is
/// ignored, including leading indentation; a repeated line resolves to its nearest occurrence.
pub fn localization_distance(response: &str, task: &RepoPatchTask) -> Option<usize> {
    let want = buggy_index(task.bug)?;
    let quoted = crate::verify::unified_diff::extract_old_line(response)?;
    let quoted = quoted.trim();
    if quoted.is_empty() {
        return None;
    }
    let files = heck_snapshot();
    let mut injected = files.clone();
    if !inject_bug(&mut injected, task.bug) {
        return None;
    }
    let lib = injected.iter().find(|(p, _)| p == "src/lib.rs")?.1.clone();
    lib.lines()
        .enumerate()
        .filter(|(_, line)| line.trim() == quoted)
        .map(|(i, _)| i.abs_diff(want))
        .min()
}

/// True when the quoted line lies inside the same top-level function as the bug, which is a
/// coarser "found the function" grade than line proximity.
pub fn same_function(response: &str, task: &RepoPatchTask) -> bool {
    let Some(want) = buggy_index(task.bug) else {
        return false;
    };
    let Some(quoted) = crate::verify::unified_diff::extract_old_line(response) else {
        return false;
    };
    let quoted = quoted.trim();
    if quoted.is_empty() {
        return false;
    }
    let mut injected = heck_snapshot();
    if !inject_bug(&mut injected, task.bug) {
        return false;
    }
    let Some(lib) = injected.iter().find(|(p, _)| p == "src/lib.rs").map(|(_, c)| c.clone()) else {
        return false;
    };
    let lines: Vec<&str> = lib.lines().collect();
    let is_fn = |line: &str| line.starts_with("fn ") || line.starts_with("pub fn ");
    let start = lines[..=want]
        .iter()
        .rposition(|l| is_fn(l))
        .unwrap_or(0);
    let end = lines[want + 1..]
        .iter()
        .position(|l| is_fn(l))
        .map(|i| want + 1 + i)
        .unwrap_or(lines.len());
    lines
        .iter()
        .enumerate()
        .any(|(i, l)| l.trim() == quoted && i >= start && i < end)
}

/// Exact localization: the quoted line is the mutated line.
pub fn verify_localization(response: &str, task: &RepoPatchTask) -> bool {
    localization_distance(response, task) == Some(0)
}

/// The correct source line for a bug id (used by the reference-patch test).
pub fn fixed_source_for(bug: &str) -> Option<(&'static str, &'static str)> {
    bug_mutations()
        .into_iter()
        .find(|(id, _, _)| *id == bug)
        .map(|(_, from, to)| (to, from))
}

/// Trait and method used by a task's assertion.
pub fn api_method(api: &str) -> Option<(&'static str, &'static str)> {
    Some(match api {
        "snake" => ("ToSnakeCase", "to_snake_case"),
        "kebab" => ("ToKebabCase", "to_kebab_case"),
        "shouty_snake" => ("ToShoutySnakeCase", "to_shouty_snake_case"),
        "shouty_kebab" => ("ToShoutyKebabCase", "to_shouty_kebab_case"),
        "lower_camel" => ("ToLowerCamelCase", "to_lower_camel_case"),
        "upper_camel" => ("ToUpperCamelCase", "to_upper_camel_case"),
        "title" => ("ToTitleCase", "to_title_case"),
        "train" => ("ToTrainCase", "to_train_case"),
        _ => return None,
    })
}

/// Visible regression test shipped inside the repo (also shown in the prompt).
pub fn visible_test_source(task: &RepoPatchTask) -> String {
    let (trait_name, method) = api_method(task.api).expect("known api");
    format!(
        "use heck::{trait_name};\n\n#[test]\nfn reported_regression() {{\n    assert_eq!({:?}.{method}(), {:?});\n}}\n",
        task.visible_input, task.visible_expected
    )
}

/// Hidden test appended by the verifier after the diff is applied.
pub fn hidden_test_source(task: &RepoPatchTask) -> String {
    let (trait_name, method) = api_method(task.api).expect("known api");
    format!(
        "#[cfg(test)]\nmod hidden_regression {{\n    use super::{trait_name};\n    #[test]\n    fn hidden_case() {{\n        assert_eq!({:?}.{method}(), {:?});\n    }}\n}}\n",
        task.hidden_input, task.hidden_expected
    )
}

/// Builds the 40 repo-patch tasks: 4 injected bugs x 10 API/input pairs each.
pub fn repo_patch_tasks() -> Vec<RepoPatchTask> {
    let table: [(&str, &str, &str, &str, &str, &str); 40] = [
        ("b1", "kebab", "ABCDef", "abc-def", "CamelCase", "camel-case"),
        ("b1", "kebab", "Hello World", "hello-world", "XMLHttpRequest", "xml-http-request"),
        ("b1", "kebab", "foo_bar-baz", "foo-bar-baz", "get2HTTPResponseCode", "get2-http-response-code"),
        ("b1", "kebab", "parse2DArray", "parse2-d-array", "snake__case", "snake-case"),
        ("b1", "lower_camel", "ABCDef", "abcDef", "CamelCase", "camelCase"),
        ("b1", "lower_camel", "Hello World", "helloWorld", "XMLHttpRequest", "xmlHttpRequest"),
        ("b1", "lower_camel", "foo_bar-baz", "fooBarBaz", "get2HTTPResponseCode", "get2HttpResponseCode"),
        ("b1", "lower_camel", "parse2DArray", "parse2DArray", "snake__case", "snakeCase"),
        ("b1", "shouty_kebab", "ABCDef", "ABC-DEF", "CamelCase", "CAMEL-CASE"),
        ("b1", "shouty_kebab", "Hello World", "HELLO-WORLD", "XMLHttpRequest", "XML-HTTP-REQUEST"),
        ("b2", "kebab", "ABCDef", "abc-def", "XMLHttpRequest", "xml-http-request"),
        ("b2", "kebab", "get2HTTPResponseCode", "get2-http-response-code", "parse2DArray", "parse2-d-array"),
        ("b2", "lower_camel", "ABCDef", "abcDef", "XMLHttpRequest", "xmlHttpRequest"),
        ("b2", "lower_camel", "get2HTTPResponseCode", "get2HttpResponseCode", "parse2DArray", "parse2DArray"),
        ("b2", "shouty_kebab", "ABCDef", "ABC-DEF", "XMLHttpRequest", "XML-HTTP-REQUEST"),
        ("b2", "shouty_kebab", "get2HTTPResponseCode", "GET2-HTTP-RESPONSE-CODE", "parse2DArray", "PARSE2-D-ARRAY"),
        ("b2", "shouty_snake", "ABCDef", "ABC_DEF", "XMLHttpRequest", "XML_HTTP_REQUEST"),
        ("b2", "shouty_snake", "get2HTTPResponseCode", "GET2_HTTP_RESPONSE_CODE", "parse2DArray", "PARSE2_D_ARRAY"),
        ("b2", "snake", "ABCDef", "abc_def", "XMLHttpRequest", "xml_http_request"),
        ("b2", "snake", "get2HTTPResponseCode", "get2_http_response_code", "parse2DArray", "parse2_d_array"),
        ("b3", "kebab", "ABCDef", "abc-def", "CamelCase", "camel-case"),
        ("b3", "kebab", "XMLHttpRequest", "xml-http-request", "get2HTTPResponseCode", "get2-http-response-code"),
        ("b3", "lower_camel", "ABCDef", "abcDef", "CamelCase", "camelCase"),
        ("b3", "lower_camel", "XMLHttpRequest", "xmlHttpRequest", "get2HTTPResponseCode", "get2HttpResponseCode"),
        ("b3", "shouty_kebab", "ABCDef", "ABC-DEF", "CamelCase", "CAMEL-CASE"),
        ("b3", "shouty_kebab", "XMLHttpRequest", "XML-HTTP-REQUEST", "get2HTTPResponseCode", "GET2-HTTP-RESPONSE-CODE"),
        ("b3", "shouty_snake", "ABCDef", "ABC_DEF", "CamelCase", "CAMEL_CASE"),
        ("b3", "shouty_snake", "XMLHttpRequest", "XML_HTTP_REQUEST", "get2HTTPResponseCode", "GET2_HTTP_RESPONSE_CODE"),
        ("b3", "snake", "ABCDef", "abc_def", "CamelCase", "camel_case"),
        ("b3", "snake", "XMLHttpRequest", "xml_http_request", "get2HTTPResponseCode", "get2_http_response_code"),
        ("b4", "kebab", "ABCDef", "abc-def", "CamelCase", "camel-case"),
        ("b4", "kebab", "Hello World", "hello-world", "XMLHttpRequest", "xml-http-request"),
        ("b4", "kebab", "foo_bar-baz", "foo-bar-baz", "get2HTTPResponseCode", "get2-http-response-code"),
        ("b4", "kebab", "parse2DArray", "parse2-d-array", "snake__case", "snake-case"),
        ("b4", "lower_camel", "ABCDef", "abcDef", "CamelCase", "camelCase"),
        ("b4", "lower_camel", "Hello World", "helloWorld", "XMLHttpRequest", "xmlHttpRequest"),
        ("b4", "lower_camel", "foo_bar-baz", "fooBarBaz", "get2HTTPResponseCode", "get2HttpResponseCode"),
        ("b4", "lower_camel", "parse2DArray", "parse2DArray", "snake__case", "snakeCase"),
        ("b4", "shouty_kebab", "ABCDef", "ABC-DEF", "CamelCase", "CAMEL-CASE"),
        ("b4", "shouty_kebab", "Hello World", "HELLO-WORLD", "XMLHttpRequest", "XML-HTTP-REQUEST"),
    ];
    table
        .into_iter()
        .enumerate()
        .map(|(i, (bug, api, vi, ve, hi, he))| RepoPatchTask {
            id: format!("patch-{i:02}"),
            bug,
            api,
            visible_input: vi,
            visible_expected: ve,
            hidden_input: hi,
            hidden_expected: he,
        })
        .collect()
}

impl RepoPatchTask {
    /// Prompt: repo context, the failing test, the file to patch, and the diff contract.
    pub fn prompt(&self) -> String {
        let files = heck_snapshot();
        let lib = files
            .iter()
            .find(|(p, _)| p == "src/lib.rs")
            .map(|(_, c)| c.as_str())
            .unwrap_or("");
        format!(
            "The Rust crate below fails its test suite after a regression. The failing report test is:\n\n--- tests/report.rs ---\n{test}\n\nFix the bug in src/lib.rs. Reply with exactly two lines and nothing else:\nOLD: <the exact buggy line copied verbatim from src/lib.rs, including indentation; never quote the report test>\nNEW: <the corrected replacement line>\n\n--- src/lib.rs ---\n{lib}",
            test = visible_test_source(self),
            lib = lib
        )
    }
}
