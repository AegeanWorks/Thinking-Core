//! Crash-resilient atomic edge persistence (AIKit PRINCIPLE-013).
//!
//! Writes state via `temp file -> sync_all -> backup (.bak) -> rename` and
//! recovers transparently from `.bak` if the primary file is missing or corrupt.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn backup_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".bak");
    PathBuf::from(name)
}

fn temp_path(path: &Path) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(".tmp_{}_{}", std::process::id(), seq));
    PathBuf::from(name)
}

/// Atomically persists `bytes` to `path` with fsync + `.bak` preservation.
/// Uses unique `(pid, seq)` temp files so writers of *distinct* paths never collide. Writers of the *same* path still require external serialization: the `.bak` copy plus remove-then-rename replace is not atomic across threads.
pub fn write_atomic_with_bak(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating parent dir '{}': {e}", parent.display()))?;
    }
    let tmp = temp_path(path);
    let write_res = (|| -> Result<(), String> {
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
            let bak_tmp = temp_path(&bak);
            let bak_res = (|| -> Result<(), String> {
                let prev = fs::read(path)
                    .map_err(|e| format!("Failed reading primary '{}' for backup: {e}", path.display()))?;
                {
                    let mut bf = File::create(&bak_tmp)
                        .map_err(|e| format!("Failed creating backup temp '{}': {e}", bak_tmp.display()))?;
                    bf.write_all(&prev)
                        .map_err(|e| format!("Failed writing backup temp '{}': {e}", bak_tmp.display()))?;
                    bf.sync_all()
                        .map_err(|e| format!("Failed fsyncing backup temp '{}': {e}", bak_tmp.display()))?;
                }
                if bak.exists() {
                    let _ = fs::remove_file(&bak);
                }
                fs::rename(&bak_tmp, &bak)
                    .map_err(|e| format!("Failed committing backup '{}': {e}", bak.display()))
            })();
            if bak_res.is_err() {
                let _ = fs::remove_file(&bak_tmp);
                bak_res?;
            }
        }
        // Windows rename fails if target exists; remove-then-rename after .bak is safely on disk.
        if path.exists() {
            fs::remove_file(path)
                .map_err(|e| format!("Failed replacing primary '{}': {e}", path.display()))?;
        }
        fs::rename(&tmp, path)
            .map_err(|e| format!("Failed committing '{}' from temp: {e}", path.display()))
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    write_res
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
