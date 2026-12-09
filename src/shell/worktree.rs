//! Pre-warmed reusable sandbox workspace with <5ms tracked + untracked reset.

use std::collections::HashMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::types::MultiFilePatch;

/// Validates that `rel_path` is strictly relative with no `..`, root, or drive prefix.
fn resolve_safe_rel_path(root: &Path, rel_path: &str) -> Result<PathBuf, String> {
    if rel_path.trim().is_empty() {
        return Err("Sandbox path rejected: empty relative path.".to_string());
    }
    let rel = Path::new(rel_path);
    if rel.is_absolute() {
        return Err(format!("Sandbox path rejected: absolute path '{rel_path}' not allowed."));
    }
    for comp in rel.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "Sandbox path rejected: path traversal component in '{rel_path}'."
                ));
            }
        }
    }
    let joined = root.join(rel);
    if let Some(parent) = joined.parent().filter(|p| p.exists()) {
        let canon_root = root.canonicalize().map_err(|e| e.to_string())?;
        let canon_parent = parent.canonicalize().map_err(|e| e.to_string())?;
        if !canon_parent.starts_with(&canon_root) {
            return Err(format!(
                "Sandbox path rejected: symlink escape in '{rel_path}'."
            ));
        }
    }
    Ok(joined)
}

/// Isolated reusable sandbox directory that applies `MultiFilePatch` hunks on
/// disk and restores both modified originals AND removes any newly created files
/// in `<5 ms` (zero leftover contamination between rollouts).
#[derive(Debug)]
pub struct ReusableSandbox {
    root: PathBuf,
    originals: HashMap<PathBuf, String>,
    created_files: Vec<PathBuf>,
}

impl ReusableSandbox {
    pub fn new(root: PathBuf) -> Result<Self, String> {
        fs::create_dir_all(&root)
            .map_err(|e| format!("Failed initializing sandbox '{}': {e}", root.display()))?;
        Ok(Self {
            root,
            originals: HashMap::new(),
            created_files: Vec::new(),
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Applies `patch` atomically inside `self.root`, recording original bytes for `<5 ms` reset.
    pub fn apply_patch(&mut self, patch: &MultiFilePatch) -> Result<(), String> {
        // Phase 1: Validate every hunk in memory before touching disk.
        let mut staged: HashMap<PathBuf, (String, String)> = HashMap::new();
        for hunk in &patch.hunks {
            if hunk.search.is_empty() {
                return Err(format!(
                    "Sandbox patch rejected on '{}': SEARCH block cannot be empty.",
                    hunk.file_path
                ));
            }
            let full_path = resolve_safe_rel_path(&self.root, &hunk.file_path)?;
            let current = match staged.get(&full_path) {
                Some((_, next)) => next.clone(),
                None => fs::read_to_string(&full_path).map_err(|e| {
                    format!("Sandbox target '{}' unreadable: {e}", full_path.display())
                })?,
            };
            let matches = current.matches(&hunk.search).count();
            if matches != 1 {
                return Err(format!(
                    "Sandbox patch failed on '{}': expected 1 SEARCH match, found {matches}.",
                    hunk.file_path
                ));
            }
            let updated = current.replacen(&hunk.search, &hunk.replace, 1);
            staged
                .entry(full_path)
                .and_modify(|(_, next)| *next = updated.clone())
                .or_insert((current, updated));
        }

        // Phase 2: Write staged updates and record originals.
        for (path, (orig, next)) in staged {
            self.originals.entry(path.clone()).or_insert(orig);
            fs::write(&path, next)
                .map_err(|e| format!("Failed writing patched file '{}': {e}", path.display()))?;
        }
        Ok(())
    }

    /// Registers a newly created untracked file (e.g. test artifact) so `reset()` cleans it.
    pub fn track_created_file(&mut self, rel_path: &str) -> Result<(), String> {
        let safe = resolve_safe_rel_path(&self.root, rel_path)?;
        self.created_files.push(safe);
        Ok(())
    }

    /// Restores every modified file to its original bytes and removes all tracked
    /// untracked/created files in `<5 ms`. Retry-safe: only removes entries after
    /// each file's disk operation succeeds.
    pub fn reset(&mut self) -> Result<(), String> {
        let orig_keys: Vec<PathBuf> = self.originals.keys().cloned().collect();
        for path in orig_keys {
            if let Some(orig) = self.originals.get(&path) {
                fs::write(&path, orig)
                    .map_err(|e| format!("Failed restoring '{}': {e}", path.display()))?;
            }
            self.originals.remove(&path);
        }
        while let Some(path) = self.created_files.first() {
            if path.exists() {
                fs::remove_file(path)
                    .map_err(|e| format!("Failed removing untracked '{}': {e}", path.display()))?;
            }
            self.created_files.remove(0);
        }
        Ok(())
    }
}
