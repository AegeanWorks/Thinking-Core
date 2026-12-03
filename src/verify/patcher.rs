//! Multi-file surgical `SEARCH/REPLACE` patch parser, verifier, and applier.

use std::collections::HashMap;

use crate::types::{MultiFilePatch, PatchHunk};

/// Parses coordinated multi-file patches of the form:
/// ```text
/// FILE: path/to/file.rs
/// <<<<<<< SEARCH
/// old code
/// =======
/// new code
/// >>>>>>> REPLACE
/// ```
pub fn parse_multi_file_patch(raw: &str) -> Result<MultiFilePatch, String> {
    let lines: Vec<&str> = raw.lines().collect();
    let mut hunks = Vec::new();
    let mut current_file: Option<String> = None;
    let mut i = 0usize;

    while i < lines.len() {
        let trimmed = lines[i].trim();
        if let Some(rest) = trimmed.strip_prefix("FILE:") {
            let path = rest.trim();
            if path.is_empty() {
                return Err("Empty FILE: path in multi-file patch.".to_string());
            }
            current_file = Some(path.to_string());
            i += 1;
            continue;
        }
        if trimmed == "<<<<<<< SEARCH" {
            let file_path = current_file
                .clone()
                .ok_or_else(|| "Encountered SEARCH block before any FILE: header.".to_string())?;
            i += 1;
            let mut search_lines = Vec::new();
            while i < lines.len() && lines[i].trim() != "=======" {
                search_lines.push(lines[i]);
                i += 1;
            }
            if i >= lines.len() {
                return Err(format!("Unterminated SEARCH block for '{file_path}'."));
            }
            i += 1; // skip =======
            let mut replace_lines = Vec::new();
            while i < lines.len() && lines[i].trim() != ">>>>>>> REPLACE" {
                replace_lines.push(lines[i]);
                i += 1;
            }
            if i >= lines.len() {
                return Err(format!("Unterminated REPLACE block for '{file_path}'."));
            }
            i += 1; // skip >>>>>>> REPLACE
            let search = search_lines.join("\n");
            if search.is_empty() {
                return Err(format!("Empty SEARCH block not allowed for '{file_path}'."));
            }
            hunks.push(PatchHunk {
                file_path,
                search,
                replace: replace_lines.join("\n"),
            });
            continue;
        }
        i += 1;
    }

    if hunks.is_empty() {
        return Err("No valid SEARCH/REPLACE hunks found in patch.".to_string());
    }
    Ok(MultiFilePatch { hunks })
}

/// Atomically applies a `MultiFilePatch` to an in-memory file map, failing if any
/// `SEARCH` block is missing or ambiguous (matches more than once).
pub fn apply_patch_in_memory(
    files: &HashMap<String, String>,
    patch: &MultiFilePatch,
) -> Result<HashMap<String, String>, String> {
    let mut updated = files.clone();
    for hunk in &patch.hunks {
        let content = updated
            .get(&hunk.file_path)
            .ok_or_else(|| format!("Target file '{}' not found in workspace.", hunk.file_path))?;
        let match_count = content.matches(&hunk.search).count();
        if match_count == 0 {
            return Err(format!(
                "SEARCH block did not match any text in '{}'.",
                hunk.file_path
            ));
        }
        if match_count > 1 {
            return Err(format!(
                "SEARCH block matched {} times in '{}' (must be unique).",
                match_count, hunk.file_path
            ));
        }
        let next = content.replacen(&hunk.search, &hunk.replace, 1);
        updated.insert(hunk.file_path.clone(), next);
    }
    Ok(updated)
}

/// Computes ratio of changed lines to total lines across touched files (lower = more surgical).
pub fn patch_diff_ratio(
    before: &HashMap<String, String>,
    after: &HashMap<String, String>,
) -> f32 {
    let mut total_lines = 0usize;
    let mut changed_lines = 0usize;
    for (path, old_src) in before {
        if let Some(new_src) = after.get(path) {
            if old_src == new_src {
                continue;
            }
            let old_l: Vec<&str> = old_src.lines().collect();
            let new_l: Vec<&str> = new_src.lines().collect();
            let max_len = old_l.len().max(new_l.len());
            total_lines += max_len;
            for idx in 0..max_len {
                if old_l.get(idx) != new_l.get(idx) {
                    changed_lines += 1;
                }
            }
        }
    }
    if total_lines == 0 {
        0.0
    } else {
        changed_lines as f32 / total_lines as f32
    }
}
