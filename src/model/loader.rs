//! Pure zero-dependency `.safetensors` header parser (Functional Core — zero I/O).

/// Parsed `.safetensors` header view (header JSON slice + byte offset to tensor payload).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsHeader {
    pub header_json: String,
    pub data_offset: usize,
}

/// Pure parser for a `.safetensors` binary prefix (`[u64 LE header_len][UTF-8 JSON][payload...]`).
pub fn parse_safetensors_header(bytes: &[u8]) -> Result<SafetensorsHeader, String> {
    if bytes.len() < 8 {
        return Err("Invalid safetensors buffer: shorter than 8-byte length prefix.".to_string());
    }
    let header_len = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]) as usize;
    if header_len > 64 * 1024 * 1024 {
        return Err(format!("Refusing oversized safetensors header: {header_len} bytes."));
    }
    let end = 8usize
        .checked_add(header_len)
        .ok_or_else(|| "Safetensors header length overflow.".to_string())?;
    if end > bytes.len() {
        return Err(format!(
            "Truncated safetensors header: declared {} bytes, buffer has {} bytes.",
            header_len,
            bytes.len().saturating_sub(8)
        ));
    }
    let header_json = String::from_utf8(bytes[8..end].to_vec())
        .map_err(|e| format!("Safetensors header is not valid UTF-8: {e}"))?;
    Ok(SafetensorsHeader {
        header_json,
        data_offset: end,
    })
}
