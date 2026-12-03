//! Zero-dependency pure-Rust import/symbol dependency + distractor context slicer.
//!
//! Compresses a 64K-128K multi-file repository into a bounded 4K-8K micro-wave
//! training slice (target files + imported/referenced neighbors + bounded real
//! distractor files) with zero C-grammar compilation overhead.

use std::collections::{BTreeMap, HashSet};

/// One file included in a sliced training context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlicedFile {
    pub path: String,
    pub role: SliceRole,
    pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceRole {
    Target,
    Dependency,
    Distractor,
}

/// Extracts candidate module/file stems referenced via Rust `use`/`mod`,
/// Python `import`/`from`, JS/TS `import`, or C/C++ `#include`.
pub fn extract_import_stems(source: &str) -> HashSet<String> {
    let mut stems = HashSet::new();
    for line in source.lines() {
        let t = line.trim();
        let candidate = if let Some(rest) = t.strip_prefix("use ") {
            rest.split([':', ';', ' ', '{']).find(|s| !s.is_empty() && *s != "crate" && *s != "super" && *s != "self")
        } else if let Some(rest) = t.strip_prefix("mod ") {
            rest.split([';', ' ', '{']).next()
        } else if let Some(rest) = t.strip_prefix("from ") {
            rest.split([' ', '.']).next()
        } else if let Some(rest) = t.strip_prefix("import ") {
            rest.split([' ', '.', ',', ';', '"', '\'']).find(|s| !s.is_empty())
        } else if let Some(rest) = t.strip_prefix("#include") {
            rest.trim()
                .trim_matches(|c| c == '"' || c == '<' || c == '>')
                .split(['/', '.'])
                .next()
        } else {
            None
        };
        if let Some(stem) = candidate {
            let clean = stem.trim().trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
            if !clean.is_empty() {
                stems.insert(clean.to_string());
            }
        }
    }
    stems
}

fn path_stem(path: &str) -> String {
    let file = path.rsplit(['/', '\\']).next().unwrap_or(path);
    file.split('.').next().unwrap_or(file).to_string()
}

/// Slices `repo_files` into target files, 1-hop imported dependencies, and bounded
/// real distractor files without exceeding `max_total_chars`.
pub fn slice_repo_context(
    repo_files: &BTreeMap<String, String>,
    target_paths: &[String],
    max_total_chars: usize,
    max_distractor_chars: usize,
) -> Vec<SlicedFile> {
    let target_set: HashSet<&str> = target_paths.iter().map(String::as_str).collect();
    let mut out = Vec::new();
    let mut used_chars = 0usize;
    let mut dep_stems = HashSet::new();

    // 1. Always include target files first.
    for path in target_paths {
        if let Some(src) = repo_files.get(path) {
            dep_stems.extend(extract_import_stems(src));
            let take = src.len().min(max_total_chars.saturating_sub(used_chars));
            if take == 0 {
                continue;
            }
            used_chars += take;
            out.push(SlicedFile {
                path: path.clone(),
                role: SliceRole::Target,
                content: src[..take].to_string(),
            });
        }
    }

    // 2. Include 1-hop dependency neighbors matching imported stems.
    let mut included: HashSet<&str> = target_set.clone();
    for (path, src) in repo_files {
        if included.contains(path.as_str()) {
            continue;
        }
        let stem = path_stem(path);
        if dep_stems.contains(&stem) && used_chars < max_total_chars {
            let take = src.len().min(max_total_chars - used_chars);
            used_chars += take;
            included.insert(path.as_str());
            out.push(SlicedFile {
                path: path.clone(),
                role: SliceRole::Dependency,
                content: src[..take].to_string(),
            });
        }
    }

    // 3. Include bounded real distractors so the core practices long-context needle-finding.
    let mut distractor_chars = 0usize;
    for (path, src) in repo_files {
        if included.contains(path.as_str()) {
            continue;
        }
        if distractor_chars >= max_distractor_chars || used_chars >= max_total_chars {
            break;
        }
        let room = (max_total_chars - used_chars).min(max_distractor_chars - distractor_chars);
        let take = src.len().min(room);
        if take == 0 {
            break;
        }
        used_chars += take;
        distractor_chars += take;
        out.push(SlicedFile {
            path: path.clone(),
            role: SliceRole::Distractor,
            content: src[..take].to_string(),
        });
    }

    out
}
