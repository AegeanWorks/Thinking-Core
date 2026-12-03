//! Crash-resilient atomic edge persistence (AIKit PRINCIPLE-013).
//!
//! Writes state via `temp file -> sync_all -> backup (.bak) -> rename` and
//! recovers transparently from `.bak` if the primary file is missing or corrupt.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

fn backup_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".bak");
    PathBuf::from(name)
}

fn temp_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(".tmp_{}", std::process::id()));
    PathBuf::from(name)
}

/// Atomically persists `bytes` to `path` with fsync + `.bak` preservation.
pub fn write_atomic_with_bak(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating parent dir '{}': {e}", parent.display()))?;
    }
    let tmp = temp_path(path);
    {
        let mut f = File::create(&tmp)
            .map_err(|e| format!("Failed creating temp file '{}': {e}", tmp.display()))?;
        f.write_all(bytes)
            .map_err(|e| format!("Failed writing temp file '{}': {e}", tmp.display()))?;
        f.sync_all()
            .map_err(|e| format!("Failed fsyncing temp file '{}': {e}", tmp.display()))?;
    }
    if path.exists() {
        let bak = backup_path(path);
        fs::copy(path, &bak)
            .map_err(|e| format!("Failed updating backup '{}': {e}", bak.display()))?;
    }
    // Windows rename fails if target exists; remove-then-rename after .bak is safely on disk.
    if path.exists() {
        fs::remove_file(path)
            .map_err(|e| format!("Failed replacing primary '{}': {e}", path.display()))?;
    }
    fs::rename(&tmp, path)
        .map_err(|e| format!("Failed committing '{}' from temp: {e}", path.display()))
}

/// Reads `path`, falling back to `path.bak` if primary is missing or fails validation.
pub fn read_with_bak_fallback<F>(path: &Path, is_valid: F) -> Result<Vec<u8>, String>
where
    F: Fn(&[u8]) -> bool,
{
    if let Ok(bytes) = fs::read(path) {
        if is_valid(&bytes) {
            return Ok(bytes);
        }
    }
    let bak = backup_path(path);
    let bak_bytes = fs::read(&bak).map_err(|e| {
        format!(
            "Primary '{}' invalid/missing and backup '{}' unreadable: {e}",
            path.display(),
            bak.display()
        )
    })?;
    if !is_valid(&bak_bytes) {
        return Err(format!("Backup '{}' also failed validation.", bak.display()));
    }
    Ok(bak_bytes)
}
