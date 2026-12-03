//! Pure zero-dependency `.safetensors`, `index.json`, and `config.json` parsers
//! plus BF16/F16/F32 tensor decoders (Functional Core — zero I/O).

use std::collections::BTreeMap;

use crate::backend::Tensor2D;
use crate::types::ModelConfig;

/// Parsed `.safetensors` header view (header JSON slice + byte offset to tensor payload).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsHeader {
    pub header_json: String,
    pub data_offset: usize,
}

/// Supported safetensors element data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetensorsDType {
    BF16,
    F16,
    F32,
    I32,
    U8,
}

impl SafetensorsDType {
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::BF16 | Self::F16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::U8 => 1,
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "BF16" => Ok(Self::BF16),
            "F16" => Ok(Self::F16),
            "F32" => Ok(Self::F32),
            "I32" => Ok(Self::I32),
            "U8" => Ok(Self::U8),
            other => Err(format!("Unsupported safetensors dtype '{other}'.")),
        }
    }
}

/// Metadata for one tensor inside a `.safetensors` shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsTensorInfo {
    pub name: String,
    pub dtype: SafetensorsDType,
    pub shape: Vec<usize>,
    /// Byte offsets `[start, end)` relative to `header.data_offset`.
    pub data_offsets: (usize, usize),
}

impl SafetensorsTensorInfo {
    pub fn num_elements(&self) -> usize {
        self.shape.iter().copied().product::<usize>()
    }

    pub fn byte_len(&self) -> usize {
        self.data_offsets.1.saturating_sub(self.data_offsets.0)
    }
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
        return Err(format!(
            "Refusing oversized safetensors header: {header_len} bytes."
        ));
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

/// Converts IEEE-754 brain float 16 (`bf16`) bits to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Converts `f32` to `bf16` (round-to-nearest-even).
#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Converts IEEE-754 half-precision (`f16`) bits to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16
        let mut e = 127 - 14;
        let mut m = frac;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        f32::from_bits(sign | (e << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (frac << 13))
    }
}

/// Decodes raw little-endian tensor bytes (`BF16`, `F16`, or `F32`) into `Vec<f32>`.
pub fn decode_tensor_f32(
    raw: &[u8],
    dtype: SafetensorsDType,
    expected_elems: usize,
) -> Result<Vec<f32>, String> {
    let elem_bytes = dtype.elem_bytes();
    let expected_bytes = expected_elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| "Tensor byte size overflow.".to_string())?;
    if raw.len() != expected_bytes {
        return Err(format!(
            "Tensor byte length mismatch: expected {expected_bytes} bytes for {expected_elems} {dtype:?} elems, got {}.",
            raw.len()
        ));
    }
    let mut out = Vec::with_capacity(expected_elems);
    match dtype {
        SafetensorsDType::BF16 => {
            for &chunk in raw.as_chunks::<2>().0 {
                out.push(bf16_to_f32(u16::from_le_bytes(chunk)));
            }
        }
        SafetensorsDType::F16 => {
            for &chunk in raw.as_chunks::<2>().0 {
                out.push(f16_to_f32(u16::from_le_bytes(chunk)));
            }
        }
        SafetensorsDType::F32 => {
            for &chunk in raw.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(chunk));
            }
        }
        other => {
            return Err(format!("Cannot decode {other:?} tensor as f32."));
        }
    }
    Ok(out)
}

/// Decodes a 2D safetensors payload into `Tensor2D`, optionally transposing `[out, in] -> [in, out]`.
pub fn decode_tensor_2d(
    raw: &[u8],
    info: &SafetensorsTensorInfo,
    transpose: bool,
) -> Result<Tensor2D, String> {
    if info.shape.len() != 2 {
        return Err(format!(
            "Expected 2D tensor for '{}', got shape {:?}.",
            info.name, info.shape
        ));
    }
    let (rows, cols) = (info.shape[0], info.shape[1]);
    let data = decode_tensor_f32(raw, info.dtype, rows * cols)?;
    let t = Tensor2D::new(rows, cols, data)?;
    Ok(if transpose { t.transpose() } else { t })
}

/// Decodes a BF16 tensor's raw `u16` bits (zero float conversion — ready for direct GPU upload).
pub fn decode_tensor_bf16_raw(
    raw: &[u8],
    info: &SafetensorsTensorInfo,
) -> Result<Vec<u16>, String> {
    if info.dtype != SafetensorsDType::BF16 {
        return Err(format!(
            "Expected BF16 tensor for '{}', got {:?}.",
            info.name, info.dtype
        ));
    }
    let expected_bytes = info.num_elements() * 2;
    if raw.len() != expected_bytes {
        return Err(format!(
            "BF16 tensor '{}' length mismatch: expected {expected_bytes}, got {}.",
            info.name,
            raw.len()
        ));
    }
    let mut out = Vec::with_capacity(info.num_elements());
    for &chunk in raw.as_chunks::<2>().0 {
        out.push(u16::from_le_bytes(chunk));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency JSON cursor for safetensors headers, index.json, config.json
// ---------------------------------------------------------------------------

pub(crate) struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    pub(crate) fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    pub(crate) fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    pub(crate) fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    pub(crate) fn skip_byte_unchecked(&mut self) {
        if self.pos < self.bytes.len() {
            self.pos += 1;
        }
    }

    pub(crate) fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        self.skip_ws();
        match self.bytes.get(self.pos).copied() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            other => Err(format!(
                "JSON parse error at byte {}: expected '{}', got {:?}.",
                self.pos, expected as char, other
            )),
        }
    }

    pub(crate) fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err("Unterminated escape in JSON string.".to_string());
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                // UTF-16 surrogate pair
                                if self.pos + 6 <= self.bytes.len()
                                    && self.bytes[self.pos] == b'\\'
                                    && self.bytes[self.pos + 1] == b'u'
                                {
                                    self.pos += 2;
                                    let low = self.parse_hex4()?;
                                    let combined = 0x10000
                                        + (((code as u32 - 0xD800) << 10)
                                            | (low as u32 - 0xDC00));
                                    if let Some(ch) = char::from_u32(combined) {
                                        out.push(ch);
                                    }
                                }
                            } else if let Some(ch) = char::from_u32(code as u32) {
                                out.push(ch);
                            }
                        }
                        other => return Err(format!("Invalid JSON escape '\\{}'.", other as char)),
                    }
                }
                _ => {
                    // Fast UTF-8 slice copy up to next quote or backslash
                    let start = self.pos - 1;
                    while self.pos < self.bytes.len()
                        && self.bytes[self.pos] != b'"'
                        && self.bytes[self.pos] != b'\\'
                    {
                        self.pos += 1;
                    }
                    let s = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|e| format!("Invalid UTF-8 in JSON string: {e}"))?;
                    out.push_str(s);
                }
            }
        }
        Err("Unterminated JSON string.".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("Truncated \\uXXXX escape in JSON string.".to_string());
        }
        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "Invalid UTF-8 in \\uXXXX escape.".to_string())?;
        self.pos += 4;
        u16::from_str_radix(hex, 16)
            .map_err(|_| format!("Invalid hex in \\u{hex} escape."))
    }

    pub(crate) fn parse_raw_token(&mut self) -> Result<&'a str, String> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n' => break,
                _ => self.pos += 1,
            }
        }
        if self.pos == start {
            return Err(format!("Expected JSON primitive at byte {}.", self.pos));
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "Invalid UTF-8 in JSON primitive.".to_string())
    }

    pub(crate) fn parse_usize(&mut self) -> Result<usize, String> {
        let tok = self.parse_raw_token()?;
        tok.parse::<usize>()
            .map_err(|_| format!("Expected usize in JSON, got '{tok}'."))
    }

    pub(crate) fn parse_f64(&mut self) -> Result<f64, String> {
        let tok = self.parse_raw_token()?;
        tok.parse::<f64>()
            .map_err(|_| format!("Expected number in JSON, got '{tok}'."))
    }

    pub(crate) fn parse_bool(&mut self) -> Result<bool, String> {
        match self.parse_raw_token()? {
            "true" => Ok(true),
            "false" => Ok(false),
            other => Err(format!("Expected bool in JSON, got '{other}'.")),
        }
    }

    pub(crate) fn parse_usize_array(&mut self) -> Result<Vec<usize>, String> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_usize()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                other => {
                    return Err(format!(
                        "Expected ',' or ']' in usize array, got {:?}.",
                        other
                    ))
                }
            }
        }
    }

    pub(crate) fn skip_value(&mut self) -> Result<(), String> {
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect_byte(b':')?;
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        other => {
                            return Err(format!("Unexpected byte {:?} skipping object.", other))
                        }
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        other => {
                            return Err(format!("Unexpected byte {:?} skipping array.", other))
                        }
                    }
                }
            }
            Some(_) => {
                let _ = self.parse_raw_token()?;
                Ok(())
            }
            None => Err("Unexpected EOF while skipping JSON value.".to_string()),
        }
    }
}

/// Parses every tensor descriptor from a `.safetensors` header JSON (skipping `__metadata__`).
pub fn parse_safetensors_tensors(header_json: &str) -> Result<Vec<SafetensorsTensorInfo>, String> {
    let mut cur = JsonCursor::new(header_json);
    cur.expect_byte(b'{')?;
    let mut tensors = Vec::new();
    if cur.peek() == Some(b'}') {
        return Ok(tensors);
    }
    loop {
        let name = cur.parse_string()?;
        cur.expect_byte(b':')?;
        if name == "__metadata__" {
            cur.skip_value()?;
        } else {
            cur.expect_byte(b'{')?;
            let mut dtype: Option<SafetensorsDType> = None;
            let mut shape: Option<Vec<usize>> = None;
            let mut offsets: Option<(usize, usize)> = None;
            if cur.peek() != Some(b'}') {
                loop {
                    let field = cur.parse_string()?;
                    cur.expect_byte(b':')?;
                    match field.as_str() {
                        "dtype" => {
                            let s = cur.parse_string()?;
                            dtype = Some(SafetensorsDType::parse(&s)?);
                        }
                        "shape" => {
                            shape = Some(cur.parse_usize_array()?);
                        }
                        "data_offsets" => {
                            let arr = cur.parse_usize_array()?;
                            if arr.len() != 2 || arr[1] < arr[0] {
                                return Err(format!(
                                    "Invalid data_offsets for tensor '{name}': {arr:?}"
                                ));
                            }
                            offsets = Some((arr[0], arr[1]));
                        }
                        _ => cur.skip_value()?,
                    }
                    match cur.peek() {
                        Some(b',') => cur.pos += 1,
                        Some(b'}') => {
                            cur.pos += 1;
                            break;
                        }
                        other => {
                            return Err(format!(
                                "Unexpected byte {:?} in tensor '{name}' descriptor.",
                                other
                            ))
                        }
                    }
                }
            } else {
                cur.pos += 1;
            }
            tensors.push(SafetensorsTensorInfo {
                name: name.clone(),
                dtype: dtype.ok_or_else(|| format!("Tensor '{name}' missing dtype."))?,
                shape: shape.ok_or_else(|| format!("Tensor '{name}' missing shape."))?,
                data_offsets: offsets
                    .ok_or_else(|| format!("Tensor '{name}' missing data_offsets."))?,
            });
        }
        match cur.peek() {
            Some(b',') => cur.pos += 1,
            Some(b'}') => break,
            other => {
                return Err(format!(
                    "Unexpected byte {:?} in safetensors header.",
                    other
                ))
            }
        }
    }
    Ok(tensors)
}

/// Parses `model.safetensors.index.json` into a sorted `tensor_name -> shard_filename` map.
pub fn parse_safetensors_index_json(json: &str) -> Result<BTreeMap<String, String>, String> {
    let mut cur = JsonCursor::new(json);
    cur.expect_byte(b'{')?;
    let mut weight_map = BTreeMap::new();
    if cur.peek() == Some(b'}') {
        return Ok(weight_map);
    }
    loop {
        let key = cur.parse_string()?;
        cur.expect_byte(b':')?;
        if key == "weight_map" {
            cur.expect_byte(b'{')?;
            if cur.peek() != Some(b'}') {
                loop {
                    let tensor = cur.parse_string()?;
                    cur.expect_byte(b':')?;
                    let shard = cur.parse_string()?;
                    weight_map.insert(tensor, shard);
                    match cur.peek() {
                        Some(b',') => cur.pos += 1,
                        Some(b'}') => {
                            cur.pos += 1;
                            break;
                        }
                        other => {
                            return Err(format!(
                                "Unexpected byte {:?} in weight_map.",
                                other
                            ))
                        }
                    }
                }
            } else {
                cur.pos += 1;
            }
        } else {
            cur.skip_value()?;
        }
        match cur.peek() {
            Some(b',') => cur.pos += 1,
            Some(b'}') => break,
            other => {
                return Err(format!(
                    "Unexpected byte {:?} in safetensors index JSON.",
                    other
                ))
            }
        }
    }
    if weight_map.is_empty() {
        return Err("safetensors index JSON contains empty or missing 'weight_map'.".to_string());
    }
    Ok(weight_map)
}

fn parse_optional_first_usize(cur: &mut JsonCursor<'_>) -> Result<Option<usize>, String> {
    match cur.peek() {
        Some(b'[') => {
            let arr = cur.parse_usize_array()?;
            Ok(arr.first().copied())
        }
        Some(b'n') => {
            let tok = cur.parse_raw_token()?;
            if tok == "null" {
                Ok(None)
            } else {
                Err(format!("Expected null, integer, or array, got '{tok}'."))
            }
        }
        _ => cur.parse_usize().map(Some),
    }
}

/// Parses a HuggingFace `config.json` (SmolLM3 / Llama / Qwen3 style) into `ModelConfig`.
pub fn parse_hf_config_json(json: &str, model_id: &str) -> Result<ModelConfig, String> {
    let mut cur = JsonCursor::new(json);
    cur.expect_byte(b'{')?;

    let mut cfg = ModelConfig::smollm3_3b();
    cfg.id = model_id.to_string();
    // Never silently inherit SmolLM3's NoPE schedule for models that omit this key (e.g., Qwen3/Llama-3).
    cfg.no_rope_layer_interval = 0;
    let mut saw_layers = false;
    let mut saw_hidden = false;
    let mut explicit_head_dim: Option<usize> = None;

    if cur.peek() != Some(b'}') {
        loop {
            let key = cur.parse_string()?;
            cur.expect_byte(b':')?;
            match key.as_str() {
                "num_hidden_layers" => {
                    cfg.num_hidden_layers = cur.parse_usize()?;
                    saw_layers = true;
                }
                "num_attention_heads" => {
                    cfg.num_attention_heads = cur.parse_usize()?;
                }
                "num_key_value_heads" => {
                    cfg.num_key_value_heads = cur.parse_usize()?;
                }
                "head_dim" => {
                    explicit_head_dim = parse_optional_first_usize(&mut cur)?;
                }
                "hidden_size" => {
                    cfg.hidden_size = cur.parse_usize()?;
                    saw_hidden = true;
                }
                "intermediate_size" => {
                    cfg.intermediate_size = cur.parse_usize()?;
                }
                "vocab_size" => {
                    cfg.vocab_size = cur.parse_usize()?;
                }
                "rope_theta" => {
                    cfg.rope_theta = cur.parse_f64()? as f32;
                }
                "no_rope_layer_interval" => {
                    if let Some(v) = parse_optional_first_usize(&mut cur)? {
                        cfg.no_rope_layer_interval = v;
                    }
                }
                "rms_norm_eps" => {
                    cfg.rms_norm_eps = cur.parse_f64()? as f32;
                }
                "tie_word_embeddings" => {
                    cfg.tie_word_embeddings = cur.parse_bool()?;
                }
                "bos_token_id" => {
                    if let Some(v) = parse_optional_first_usize(&mut cur)? {
                        cfg.bos_token_id = v as u32;
                    }
                }
                "eos_token_id" => {
                    if let Some(v) = parse_optional_first_usize(&mut cur)? {
                        cfg.eos_token_id = v as u32;
                    }
                }
                "max_position_embeddings" => {
                    cfg.max_context_tokens = cur.parse_usize()?;
                }
                _ => cur.skip_value()?,
            }
            match cur.peek() {
                Some(b',') => cur.pos += 1,
                Some(b'}') => break,
                other => return Err(format!("Unexpected byte {:?} in config.json.", other)),
            }
        }
    }

    if !saw_layers || !saw_hidden {
        return Err("config.json missing required num_hidden_layers or hidden_size.".to_string());
    }
    cfg.head_dim = explicit_head_dim
        .unwrap_or_else(|| cfg.hidden_size / cfg.num_attention_heads.max(1));
    Ok(cfg)
}
