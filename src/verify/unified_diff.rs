//! Strict unified-diff parsing and application for repo-patch tasks.
//!
//! Only the subset emitted by Git-style diffs is supported: `--- a/path`, `+++ b/path`,
//! `@@ -old_start,old_len +new_start,new_len @@` hunks, and ' '/'-'/'+' lines. Applying is
//! exact: context and removed lines must match the current file, so a stale or hallucinated
//! diff is rejected instead of silently corrupting the snapshot.

/// One changed file's target path plus its hunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileDiff {
    pub path: String,
    pub hunks: Vec<Hunk>,
}

/// One `@@` hunk with its line coordinates and body lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hunk {
    pub old_start: usize,
    pub old_len: usize,
    pub new_start: usize,
    pub new_len: usize,
    /// Body lines including their leading ' ', '-' or '+'.
    pub lines: Vec<String>,
}

/// Extracts the diff portion of a model response, dropping prose and code fences.
pub fn extract_diff_text(response: &str) -> String {
    let body = response.replace("```diff", "").replace("```", "");
    let mut out = String::new();
    let mut started = false;
    for line in body.lines() {
        if !started {
            if line.starts_with("--- ") || line.starts_with("diff --git ") {
                started = true;
            } else {
                continue;
            }
        }
        if !(line.starts_with(' ')
            || line.starts_with('+')
            || line.starts_with('-')
            || line.starts_with('@')
            || line.starts_with("diff --git")
            || line.starts_with("index "))
        {
            break;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Parses a multi-file unified diff. Returns an empty vector when no hunks are present.
pub fn parse_unified_diff(text: &str) -> Result<Vec<FileDiff>, String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut files: Vec<FileDiff> = Vec::new();
    let mut i = 0;
    let mut pending_path: Option<String> = None;
    while i < lines.len() {
        let line = lines[i];
        if let Some(rest) = line.strip_prefix("+++ ") {
            let path = rest.split_whitespace().next().unwrap_or("");
            let path = path.strip_prefix("b/").unwrap_or(path);
            pending_path = Some(path.to_string());
            i += 1;
            continue;
        }
        if line.starts_with("--- ") || line.starts_with("diff --git ") || line.starts_with("index ")
        {
            i += 1;
            continue;
        }
        if let Some(header) = line.strip_prefix("@@ ") {
            let Some(path) = pending_path.clone() else {
                return Err("hunk before any +++ target".to_string());
            };
            let (old_start, old_len, new_start, new_len) = parse_hunk_header(header)?;
            i += 1;
            let mut body = Vec::new();
            while i < lines.len() {
                let body_line = lines[i];
                if body_line.starts_with("@@ ") || body_line.starts_with("--- ") {
                    break;
                }
                if body_line.starts_with("diff --git ") {
                    break;
                }
                if body_line.starts_with(' ') || body_line.starts_with('-') || body_line.starts_with('+') {
                    body.push(body_line.to_string());
                } else if body_line.starts_with('\\') {
                    // "\ No newline at end of file" markers are ignored.
                } else if body_line.is_empty() {
                    body.push(" ".to_string());
                } else {
                    break;
                }
                i += 1;
            }
            match files.iter_mut().find(|f| f.path == path) {
                Some(f) => f.hunks.push(Hunk { old_start, old_len, new_start, new_len, lines: body }),
                None => files.push(FileDiff {
                    path,
                    hunks: vec![Hunk { old_start, old_len, new_start, new_len, lines: body }],
                }),
            }
            continue;
        }
        i += 1;
    }
    Ok(files)
}

fn parse_hunk_header(header: &str) -> Result<(usize, usize, usize, usize), String> {
    let close = header.find(" @@").ok_or_else(|| format!("bad hunk header: @@ {header}"))?;
    let coords = &header[..close];
    let mut parts = coords.split(' ');
    let old = parts.next().ok_or("missing old range")?;
    let new = parts.next().ok_or("missing new range")?;
    let (old_start, old_len) = parse_range(old.trim_start_matches('-'))?;
    let (new_start, new_len) = parse_range(new.trim_start_matches('+'))?;
    Ok((old_start, old_len, new_start, new_len))
}

fn parse_range(text: &str) -> Result<(usize, usize), String> {
    let mut pieces = text.splitn(2, ',');
    let start: usize = pieces
        .next()
        .ok_or("empty range")?
        .parse()
        .map_err(|e| format!("bad range start '{text}': {e}"))?;
    let len: usize = match pieces.next() {
        Some(s) => s.parse().map_err(|e| format!("bad range length '{text}': {e}"))?,
        None => 1,
    };
    Ok((start, len))
}

/// Extracts the first quoted old line: an `OLD:` value or a bare `-line` (not a `---` header).
pub fn extract_old_line(text: &str) -> Option<String> {
    for line in text.lines() {
        let lead = line.trim_start();
        if let Some(rest) = lead.strip_prefix("OLD:") {
            return Some(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        }
    }
    for line in text.lines() {
        if !line.starts_with("--- ") {
            if let Some(rest) = line.strip_prefix('-') {
                return Some(rest.to_string());
            }
        }
    }
    None
}

/// Builds a one-line hunk from an exact `OLD:` / `NEW:` pair (or a bare `-line` / `+line`
/// pair) by locating the old line in `target`. The old line must match exactly once.
pub fn parse_line_pair(text: &str, target: &str, path: &str) -> Result<FileDiff, String> {
    let mut old = None;
    let mut new = None;
    let mut minus = None;
    let mut plus = None;
    for line in text.lines() {
        let lead = line.trim_start();
        if let Some(rest) = lead.strip_prefix("OLD:") {
            old = Some(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        } else if let Some(rest) = lead.strip_prefix("NEW:") {
            new = Some(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        } else if let Some(rest) = line.strip_prefix('-') {
            if !line.starts_with("--- ") {
                minus = Some(rest.to_string());
            }
        } else if let Some(rest) = line.strip_prefix('+') {
            if !line.starts_with("+++ ") {
                plus = Some(rest.to_string());
            }
        }
    }
    let old = old.or(minus).ok_or("no OLD line or -line found")?;
    let new = new.or(plus).ok_or("no NEW line or +line found")?;
    if old == new {
        return Err("OLD and NEW are identical".to_string());
    }
    let matches: Vec<usize> = target
        .lines()
        .enumerate()
        .filter(|(_, line)| *line == old)
        .map(|(i, _)| i)
        .collect();
    match matches.len() {
        0 => Err(format!("OLD line not found verbatim in {path}: {old:?}")),
        1 => {
            let idx = matches[0];
            Ok(FileDiff {
                path: path.to_string(),
                hunks: vec![Hunk {
                    old_start: idx + 1,
                    old_len: 1,
                    new_start: idx + 1,
                    new_len: 1,
                    lines: vec![format!("-{old}"), format!("+{new}")],
                }],
            })
        }
        n => Err(format!("OLD line is ambiguous ({n} matches) in {path}")),
    }
}

/// Applies parsed diffs to an in-memory file map. Every touched line must match exactly.
pub fn apply_unified_diff(
    files: &[(String, String)],
    diffs: &[FileDiff],
) -> Result<Vec<(String, String)>, String> {
    let mut out: Vec<(String, String)> = files.to_vec();
    for diff in diffs {
        let Some((_, content)) = out.iter_mut().find(|(p, _)| p == &diff.path) else {
            return Err(format!("diff targets unknown file '{}'", diff.path));
        };
        let src: Vec<&str> = content.lines().collect();
        let mut result: Vec<String> = Vec::new();
        let mut cursor = 0usize;
        for hunk in &diff.hunks {
            let begin = if hunk.old_len == 0 {
                hunk.old_start
            } else {
                hunk.old_start.saturating_sub(1)
            };
            if begin < cursor || begin > src.len() {
                return Err(format!(
                    "hunk @{} out of order or past end in '{}'",
                    hunk.old_start, diff.path
                ));
            }
            for line in &src[cursor..begin] {
                result.push(line.to_string());
            }
            cursor = begin;
            let mut consumed = 0usize;
            let mut produced = 0usize;
            for line in &hunk.lines {
                let (tag, text) = line.split_at(1);
                match tag {
                    " " => {
                        let Some(actual) = src.get(cursor) else {
                            return Err(format!("context past end of '{}'", diff.path));
                        };
                        if *actual != text {
                            return Err(format!(
                                "context mismatch in '{}': expected {:?}, found {:?}",
                                diff.path, text, actual
                            ));
                        }
                        result.push(text.to_string());
                        cursor += 1;
                        consumed += 1;
                        produced += 1;
                    }
                    "-" => {
                        let Some(actual) = src.get(cursor) else {
                            return Err(format!("removed line past end of '{}'", diff.path));
                        };
                        if *actual != text {
                            return Err(format!(
                                "removed line mismatch in '{}': expected {:?}, found {:?}",
                                diff.path, text, actual
                            ));
                        }
                        cursor += 1;
                        consumed += 1;
                    }
                    "+" => {
                        result.push(text.to_string());
                        produced += 1;
                    }
                    _ => return Err(format!("bad diff line tag in '{}'", diff.path)),
                }
            }
            if consumed != hunk.old_len || produced != hunk.new_len {
                return Err(format!(
                    "hunk line counts disagree in '{}': body {consumed}/{produced}, header {}/{}",
                    diff.path, hunk.old_len, hunk.new_len
                ));
            }
        }
        for line in &src[cursor..] {
            result.push(line.to_string());
        }
        let mut joined = result.join("\n");
        if content.ends_with('\n') {
            joined.push('\n');
        }
        *content = joined;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files() -> Vec<(String, String)> {
        vec![(
            "src/lib.rs".to_string(),
            "fn a() -> i32 { 1 }\nfn b() -> i32 { 2 }\nfn c() -> i32 { 3 }\n".to_string(),
        )]
    }

    #[test]
    fn applies_a_single_hunk() {
        let diff = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,3 +1,3 @@\n fn a() -> i32 { 1 }\n-fn b() -> i32 { 2 }\n+fn b() -> i32 { 4 }\n fn c() -> i32 { 3 }\n";
        let parsed = parse_unified_diff(diff).expect("parse");
        let out = apply_unified_diff(&files(), &parsed).expect("apply");
        assert!(out[0].1.contains("fn b() -> i32 { 4 }"));
        assert!(!out[0].1.contains("fn b() -> i32 { 2 }"));
    }

    #[test]
    fn rejects_stale_context_and_unknown_files() {
        let stale = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,2 +1,2 @@\n fn a() -> i32 { 9 }\n-fn b() -> i32 { 2 }\n+fn b() -> i32 { 4 }\n";
        assert!(apply_unified_diff(&files(), &parse_unified_diff(stale).unwrap()).is_err());
        let unknown = "--- a/src/nope.rs\n+++ b/src/nope.rs\n@@ -1 +1 @@\n-x\n+y\n";
        assert!(apply_unified_diff(&files(), &parse_unified_diff(unknown).unwrap()).is_err());
    }

    #[test]
    fn line_pair_builds_a_hunk_only_for_a_unique_exact_line() {
        let target = "fn a() {}\nfn b() {}\nfn c() {}\n";
        let diff = parse_line_pair("OLD: fn b() {}\nNEW: fn b() { 4 }", target, "src/lib.rs")
            .expect("unique line");
        assert_eq!(diff.hunks[0].old_start, 2);
        let out = apply_unified_diff(&files(), &[diff]).expect("apply");
        assert!(out[0].1.contains("fn b() { 4 }"));
        assert!(parse_line_pair("OLD: nope\nNEW: x", target, "src/lib.rs").is_err());
        let dup = "fn a() {}\nfn a() {}\n";
        assert!(parse_line_pair("OLD: fn a() {}\nNEW: x", dup, "src/lib.rs").is_err());
        let bare = parse_line_pair("-fn c() {}\n+fn c() { 9 }", target, "src/lib.rs");
        assert!(bare.is_ok());
    }

    #[test]
    fn extracts_the_diff_from_prose_and_fences() {
        let response = "Here is the fix:\n```diff\n--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-a\n+b\n```\nDone.";
        let text = extract_diff_text(response);
        assert!(text.starts_with("--- a/src/lib.rs"));
        assert!(!text.contains("Here is the fix"));
        assert!(!text.contains("```"));
    }
}
