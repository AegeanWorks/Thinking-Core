//! Pure-Rust Functional Core group-32 symmetric Q4_0 weight quantizer & CPU reference.
//!
//! Layout (`in_features % 32 == 0`, 4.5 bits/weight = 3.55x smaller than BF16):
//! - `qdata`: `[out_features, in_features / 2]` packed nibbles (low nibble = even col, high = odd col),
//!   biased by `+8` so signed `q in -8..=7` is stored as `u in 0..=15`.
//! - `scales_bf16`: `[out_features, in_features / 32]` per-group BF16 scales (`amax / 7.0`).
//!
//! Zero I/O, zero external crates, zero full-matrix f32 intermediates when quantizing BF16 shards.

use crate::model::loader::{bf16_to_f32, f32_to_bf16};

pub const Q4_GROUP_SIZE: usize = 32;

/// Packed group-32 symmetric Q4_0 weight matrix `[out_features, in_features]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Q4Matrix {
    pub out_features: usize,
    pub in_features: usize,
    pub qdata: Vec<u8>,
    pub scales_bf16: Vec<u16>,
}

#[inline]
fn quantize_group32(group: &[f32; Q4_GROUP_SIZE], out_nibbles: &mut [u8; 16]) -> Result<u16, String> {
    let mut amax = 0.0f32;
    for &v in group {
        if !v.is_finite() {
            return Err("Non-finite (NaN/Inf) weight encountered during Q4_0 quantization.".to_string());
        }
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        // Signed 0 -> biased nibble 8 -> packed byte 0x88.
        out_nibbles.fill(0x88);
        return Ok(0);
    }
    let scale_bf16 = f32_to_bf16(amax / 7.0);
    let scale = bf16_to_f32(scale_bf16);
    let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };

    for j in 0..16 {
        let q0 = (group[2 * j] * inv_scale).round().clamp(-8.0, 7.0) as i8;
        let q1 = (group[2 * j + 1] * inv_scale).round().clamp(-8.0, 7.0) as i8;
        let u0 = (q0 + 8) as u8;
        let u1 = (q1 + 8) as u8;
        out_nibbles[j] = (u0 & 0x0F) | ((u1 & 0x0F) << 4);
    }
    Ok(scale_bf16)
}

impl Q4Matrix {
    /// Quantizes a row-major `[out_features, in_features]` f32 weight matrix into Q4_0.
    pub fn quantize_f32(
        weights: &[f32],
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, String> {
        if out_features == 0 || in_features == 0 || !in_features.is_multiple_of(Q4_GROUP_SIZE) {
            return Err(format!(
                "Invalid Q4_0 shape [{out_features}x{in_features}]: in_features must be a non-zero multiple of {Q4_GROUP_SIZE}."
            ));
        }
        let expected = out_features
            .checked_mul(in_features)
            .ok_or_else(|| "Q4_0 dimension overflow.".to_string())?;
        if weights.len() != expected {
            return Err(format!(
                "Q4_0 weight length mismatch: expected {expected}, got {}.",
                weights.len()
            ));
        }
        let groups_per_row = in_features / Q4_GROUP_SIZE;
        let mut qdata = Vec::with_capacity(out_features * (in_features / 2));
        let mut scales_bf16 = Vec::with_capacity(out_features * groups_per_row);
        let mut nibbles = [0u8; 16];

        for group in weights.as_chunks::<Q4_GROUP_SIZE>().0 {
            let s = quantize_group32(group, &mut nibbles)?;
            scales_bf16.push(s);
            qdata.extend_from_slice(&nibbles);
        }

        Ok(Self {
            out_features,
            in_features,
            qdata,
            scales_bf16,
        })
    }

    /// Streams raw safetensors BF16 bytes `[out_features, in_features]` directly into Q4_0
    /// without allocating a full-matrix `Vec<f32>`.
    pub fn quantize_bf16_bytes(
        raw_bf16: &[u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, String> {
        if out_features == 0 || in_features == 0 || !in_features.is_multiple_of(Q4_GROUP_SIZE) {
            return Err(format!(
                "Invalid Q4_0 BF16 shape [{out_features}x{in_features}]: in_features must be a non-zero multiple of {Q4_GROUP_SIZE}."
            ));
        }
        let expected_bytes = out_features
            .checked_mul(in_features)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| "Q4_0 BF16 byte length overflow.".to_string())?;
        if raw_bf16.len() != expected_bytes {
            return Err(format!(
                "Q4_0 BF16 byte length mismatch: expected {expected_bytes}, got {}.",
                raw_bf16.len()
            ));
        }

        let groups_per_row = in_features / Q4_GROUP_SIZE;
        let mut qdata = Vec::with_capacity(out_features * (in_features / 2));
        let mut scales_bf16 = Vec::with_capacity(out_features * groups_per_row);
        let mut nibbles = [0u8; 16];
        let mut group = [0.0f32; Q4_GROUP_SIZE];

        for chunk in raw_bf16.as_chunks::<{ Q4_GROUP_SIZE * 2 }>().0 {
            for (k, pair) in chunk.as_chunks::<2>().0.iter().enumerate() {
                group[k] = bf16_to_f32(u16::from_le_bytes(*pair));
            }
            let s = quantize_group32(&group, &mut nibbles)?;
            scales_bf16.push(s);
            qdata.extend_from_slice(&nibbles);
        }

        Ok(Self {
            out_features,
            in_features,
            qdata,
            scales_bf16,
        })
    }

    /// Vertically concatenates multiple Q4_0 matrices sharing the same `in_features`
    /// (used for fused `[W_q; W_k; W_v]` and `[W_gate; W_up]`).
    pub fn concat_rows(parts: &[&Q4Matrix]) -> Result<Self, String> {
        let Some(first) = parts.first() else {
            return Err("Cannot concat empty Q4_0 slice.".to_string());
        };
        let in_features = first.in_features;
        let mut total_out = 0usize;
        let mut total_qbytes = 0usize;
        let mut total_scales = 0usize;
        for p in parts {
            if p.in_features != in_features {
                return Err(format!(
                    "Q4_0 concat in_features mismatch: expected {in_features}, got {}.",
                    p.in_features
                ));
            }
            total_out += p.out_features;
            total_qbytes += p.qdata.len();
            total_scales += p.scales_bf16.len();
        }
        let mut qdata = Vec::with_capacity(total_qbytes);
        let mut scales_bf16 = Vec::with_capacity(total_scales);
        for p in parts {
            qdata.extend_from_slice(&p.qdata);
            scales_bf16.extend_from_slice(&p.scales_bf16);
        }
        Ok(Self {
            out_features: total_out,
            in_features,
            qdata,
            scales_bf16,
        })
    }

    /// Total compressed byte size (`qdata` + `scales_bf16`).
    pub fn byte_size(&self) -> usize {
        self.qdata.len() + self.scales_bf16.len() * 2
    }

    /// Dequantizes back into row-major `[out_features, in_features]` f32.
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.out_features * self.in_features);
        for (g_idx, &s_bits) in self.scales_bf16.iter().enumerate() {
            let scale = bf16_to_f32(s_bits);
            let q_slice = &self.qdata[g_idx * 16..(g_idx + 1) * 16];
            for &b in q_slice {
                let q0 = ((b & 0x0F) as i32) - 8;
                let q1 = (((b >> 4) & 0x0F) as i32) - 8;
                out.push(q0 as f32 * scale);
                out.push(q1 as f32 * scale);
            }
        }
        out
    }

    /// Exact CPU reference for `y = W @ x` (`x: [in_features]` -> `y: [out_features]`).
    pub fn matvec_f32(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        if x.len() != self.in_features {
            return Err(format!(
                "Q4_0 matvec input mismatch: expected {}, got {}.",
                self.in_features,
                x.len()
            ));
        }
        let groups_per_row = self.in_features / Q4_GROUP_SIZE;
        let mut y = vec![0.0f32; self.out_features];
        for (row, out_val) in y.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            let row_group_base = row * groups_per_row;
            for g in 0..groups_per_row {
                let scale = bf16_to_f32(self.scales_bf16[row_group_base + g]);
                let q_base = (row_group_base + g) * 16;
                let x_base = g * Q4_GROUP_SIZE;
                let mut g_acc = 0.0f32;
                for j in 0..16 {
                    let b = self.qdata[q_base + j];
                    let q0 = ((b & 0x0F) as i32) - 8;
                    let q1 = (((b >> 4) & 0x0F) as i32) - 8;
                    g_acc += (q0 as f32) * x[x_base + 2 * j] + (q1 as f32) * x[x_base + 2 * j + 1];
                }
                sum += g_acc * scale;
            }
            *out_val = sum;
        }
        Ok(y)
    }

    /// Exact CPU reference for `Y = X @ W^T` (`X: [rows, in_features]` -> `Y: [rows, out_features]`).
    pub fn matmul_f32(&self, x: &[f32], rows: usize) -> Result<Vec<f32>, String> {
        if x.len() != rows * self.in_features {
            return Err(format!(
                "Q4_0 matmul input mismatch: expected {}x{}, got {}.",
                rows,
                self.in_features,
                x.len()
            ));
        }
        let mut out = Vec::with_capacity(rows * self.out_features);
        for r in 0..rows {
            let row_x = &x[r * self.in_features..(r + 1) * self.in_features];
            out.extend_from_slice(&self.matvec_f32(row_x)?);
        }
        Ok(out)
    }
}

/// Binary Q4_0 disk cache magic & format version (`PRINCIPLE-013` atomic, self-validating cache).
pub const Q4_CACHE_MAGIC: [u8; 4] = *b"TCQ4";
pub const Q4_CACHE_VERSION: u32 = 2;
pub const Q4_CACHE_FILENAME: &str = ".thinking-core-q4-v2.tc";
pub const Q4_CACHE_HEADER_BYTES: usize = 44;

/// Fixed 44-byte header validating model geometry AND source shard fingerprint before
/// streaming cached Q4 weights into VRAM (prevents stale cache after weight updates).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q4CacheHeader {
    pub layers: u32,
    pub hidden_size: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub intermediate_size: u32,
    pub vocab_size: u32,
    pub source_fingerprint: u64,
}

impl Q4CacheHeader {
    pub fn to_bytes(&self) -> [u8; Q4_CACHE_HEADER_BYTES] {
        let mut buf = [0u8; Q4_CACHE_HEADER_BYTES];
        buf[0..4].copy_from_slice(&Q4_CACHE_MAGIC);
        buf[4..8].copy_from_slice(&Q4_CACHE_VERSION.to_le_bytes());
        buf[8..12].copy_from_slice(&self.layers.to_le_bytes());
        buf[12..16].copy_from_slice(&self.hidden_size.to_le_bytes());
        buf[16..20].copy_from_slice(&self.num_q_heads.to_le_bytes());
        buf[20..24].copy_from_slice(&self.num_kv_heads.to_le_bytes());
        buf[24..28].copy_from_slice(&self.head_dim.to_le_bytes());
        buf[28..32].copy_from_slice(&self.intermediate_size.to_le_bytes());
        buf[32..36].copy_from_slice(&self.vocab_size.to_le_bytes());
        buf[36..44].copy_from_slice(&self.source_fingerprint.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8; Q4_CACHE_HEADER_BYTES]) -> Result<Self, String> {
        if buf[0..4] != Q4_CACHE_MAGIC {
            return Err("Invalid Q4 cache magic bytes.".to_string());
        }
        let ver = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        if ver != Q4_CACHE_VERSION {
            return Err(format!(
                "Unsupported Q4 cache version {ver} (expected {Q4_CACHE_VERSION})."
            ));
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };
        let source_fingerprint = u64::from_le_bytes([
            buf[36], buf[37], buf[38], buf[39], buf[40], buf[41], buf[42], buf[43],
        ]);
        Ok(Self {
            layers: read_u32(8),
            hidden_size: read_u32(12),
            num_q_heads: read_u32(16),
            num_kv_heads: read_u32(20),
            head_dim: read_u32(24),
            intermediate_size: read_u32(28),
            vocab_size: read_u32(32),
            source_fingerprint,
        })
    }
}

/// Fast 64-bit word-folded streaming checksum for Q4 cache integrity verification.
#[derive(Debug, Clone)]
pub struct Q4CacheDigest {
    state: u64,
    total_bytes: u64,
}

impl Default for Q4CacheDigest {
    fn default() -> Self {
        Self::new()
    }
}

impl Q4CacheDigest {
    pub fn new() -> Self {
        Self {
            state: 0xcbf29ce484222325,
            total_bytes: 0,
        }
    }

    #[inline]
    pub fn update(&mut self, bytes: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(bytes.len() as u64);
        let (chunks, rem) = bytes.as_chunks::<8>();
        let mut h = self.state;
        for chunk in chunks {
            let word = u64::from_le_bytes(*chunk);
            h = (h ^ word).wrapping_mul(0x9e3779b97f4a7c15);
            h = h.rotate_left(27);
        }
        for &b in rem {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
        self.state = h;
    }

    pub fn finish(&self) -> u64 {
        let mut h = self.state ^ self.total_bytes;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
        h ^ (h >> 33)
    }
}
