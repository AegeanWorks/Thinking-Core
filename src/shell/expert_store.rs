//! Edge persistence for learned expert deltas (atomic write + `.bak` recovery).

use std::fs;
use std::path::Path;

use crate::model::expert_checkpoint::{
    decode_expert_checkpoint, encode_expert_checkpoint, ExpertCheckpoint,
};
use crate::shell::store::write_atomic_with_bak;

/// Atomically saves `checkpoint`, keeping the previous file as `.bak`.
pub fn save_expert_checkpoint(
    path: &Path,
    checkpoint: &ExpertCheckpoint,
) -> Result<(), String> {
    write_atomic_with_bak(path, &encode_expert_checkpoint(checkpoint))
}

/// Removes primary and `.bak` expert checkpoints (used when rolling back to Wave 0).
pub fn remove_expert_checkpoint(path: &Path) -> Result<(), String> {
    for p in [path.to_path_buf(), with_bak_suffix(path)] {
        if p.exists() {
            fs::remove_file(&p)
                .map_err(|e| format!("Failed removing expert checkpoint '{}': {e}", p.display()))?;
        }
    }
    Ok(())
}

/// Loads and validates a checkpoint in a single decode pass, falling back to `.bak`; `None` if absent.
///
/// Both the primary and backup failing validation is an error rather than a
/// silent empty start, so corrupt learned state is never overwritten unnoticed.
pub fn load_expert_checkpoint(path: &Path) -> Result<Option<ExpertCheckpoint>, String> {
    let bak = with_bak_suffix(path);
    if !path.exists() && !bak.exists() {
        return Ok(None);
    }
    let primary_err = match fs::read(path) {
        Ok(bytes) => match decode_expert_checkpoint(&bytes) {
            Ok(cp) => return Ok(Some(cp)),
            Err(e) => e,
        },
        Err(e) => e.to_string(),
    };
    let bak_bytes = fs::read(&bak).map_err(|e| {
        format!(
            "Primary '{}' invalid ({primary_err}) and backup '{}' unreadable: {e}",
            path.display(),
            bak.display()
        )
    })?;
    decode_expert_checkpoint(&bak_bytes)
        .map(Some)
        .map_err(|e| {
            format!(
                "Primary '{}' invalid ({primary_err}) and backup '{}' failed validation ({e}).",
                path.display(),
                bak.display()
            )
        })
}

fn with_bak_suffix(path: &Path) -> std::path::PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".bak");
    std::path::PathBuf::from(name)
}
