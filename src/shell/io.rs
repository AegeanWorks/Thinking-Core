//! Edge filesystem adapters feeding pure bytes into the Functional Core.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::model::loader::{parse_safetensors_header, SafetensorsHeader};

/// Reads only the `.safetensors` header prefix from disk and delegates parsing
/// to the pure functional core (`parse_safetensors_header`).
pub fn read_safetensors_header_from_file(path: &Path) -> Result<SafetensorsHeader, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("Failed to open safetensors file '{}': {e}", path.display()))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| format!("Failed reading header length from '{}': {e}", path.display()))?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len > 64 * 1024 * 1024 {
        return Err(format!("Refusing oversized safetensors header: {header_len} bytes."));
    }
    let mut buf = Vec::with_capacity(8 + header_len);
    buf.extend_from_slice(&len_buf);
    buf.resize(8 + header_len, 0);
    file.read_exact(&mut buf[8..])
        .map_err(|e| format!("Failed reading header JSON from '{}': {e}", path.display()))?;
    parse_safetensors_header(&buf)
}
