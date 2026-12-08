//! Pure binary checkpoint for top-half expert banks (learned micro-wave deltas).
//!
//! Layout (little-endian): magic `TCEXP01\0`, `waves u64`, `accepted u64`,
//! `records u32`, then per record `layer_idx u32`, `kind u8`, dims, router,
//! bias, and each slot's metadata plus `a`/`b` f32 matrices, ending with an
//! FNV-1a 64 checksum. Decoding validates magic, shapes, bounds, length, and
//! checksum before any bank is restored.

use crate::backend::Tensor2D;
use crate::model::gated_experts::GatedExpertBank;
use crate::types::ExpertSlot;

const MAGIC: &[u8; 8] = b"TCEXP01\0";
/// v2 adds a per-bank additive-growth mode byte after top_k; v1 files still decode as routed.
const MAGIC_V2: &[u8; 8] = b"TCEXP02\0";
const CHECKSUM_BYTES: usize = 8;
const MAX_RECORDS: usize = 1024;
const MAX_DIM: u32 = 65_536;
const MAX_RANK: u32 = 1024;
const MAX_SLOTS: u32 = 64;
const MAX_LABEL: usize = 64;

/// Which projection a top-half bank belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertBankKind {
    Q,
    O,
    Mlp,
}

impl ExpertBankKind {
    fn code(self) -> u8 {
        match self {
            ExpertBankKind::Q => 0,
            ExpertBankKind::O => 1,
            ExpertBankKind::Mlp => 2,
        }
    }

    fn from_code(code: u8) -> Result<Self, String> {
        match code {
            0 => Ok(ExpertBankKind::Q),
            1 => Ok(ExpertBankKind::O),
            2 => Ok(ExpertBankKind::Mlp),
            other => Err(format!("Expert checkpoint has unknown bank kind {other}.")),
        }
    }
}

/// One layer/bank record with its learned adapters.
#[derive(Debug, Clone, PartialEq)]
pub struct TopHalfExpertBank {
    pub layer_idx: usize,
    pub kind: ExpertBankKind,
    pub bank: GatedExpertBank,
}

/// Full persisted state of the self-improvement loop.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertCheckpoint {
    pub waves: u64,
    pub accepted: u64,
    /// Adaptive perturbation radius carried across restarts (0.0 = unset).
    pub scale: f32,
    pub banks: Vec<TopHalfExpertBank>,
}

struct Writer {
    bytes: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(4096),
        }
    }

    fn u8(&mut self, v: u8) {
        self.bytes.push(v);
    }

    fn u16(&mut self, v: u16) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    fn u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    fn f32(&mut self, v: f32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    fn f32s(&mut self, values: &[f32]) {
        for &v in values {
            self.bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("Expert checkpoint length overflow.")?;
        if end > self.bytes.len() {
            return Err("Expert checkpoint is truncated.".to_string());
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes(b.try_into().map_err(|_| "bad u64")?))
    }

    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(
            self.take(4)?.try_into().map_err(|_| "bad f32")?,
        ))
    }

    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let raw = self.take(n.checked_mul(4).ok_or("Expert checkpoint length overflow.")?)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

/// Serializes `checkpoint` to its binary wire format (checksum included).
pub fn encode_expert_checkpoint(checkpoint: &ExpertCheckpoint) -> Vec<u8> {
    let mut w = Writer::new();
    w.bytes.extend_from_slice(MAGIC_V2);
    w.u64(checkpoint.waves);
    w.u64(checkpoint.accepted);
    w.f32(checkpoint.scale);
    w.u32(checkpoint.banks.len() as u32);
    for record in &checkpoint.banks {
        let bank = &record.bank;
        w.u32(record.layer_idx as u32);
        w.u8(record.kind.code());
        w.u32(bank.in_dim as u32);
        w.u32(bank.out_dim as u32);
        w.u32(bank.rank as u32);
        w.u32(bank.top_k as u32);
        w.u8(u8::from(bank.additive));
        w.u32(bank.experts.len() as u32);
        w.f32s(&bank.router_weight.data);
        w.f32s(&bank.router_bias);
        for expert in &bank.experts {
            w.u8(u8::from(expert.meta.frozen));
            w.u64(expert.meta.routing_hits);
            let mut label_end = expert.meta.label.len().min(MAX_LABEL);
            while label_end > 0 && !expert.meta.label.is_char_boundary(label_end) {
                label_end -= 1;
            }
            let label = &expert.meta.label.as_bytes()[..label_end];
            w.u16(label.len() as u16);
            w.bytes.extend_from_slice(label);
            w.f32s(&expert.a.data);
            w.f32s(&expert.b.data);
        }
    }
    let checksum = fnv1a64(&w.bytes);
    w.u64(checksum);
    w.bytes
}

/// Parses and fully validates a checkpoint, returning `None`-free owned records.
pub fn decode_expert_checkpoint(bytes: &[u8]) -> Result<ExpertCheckpoint, String> {
    if bytes.len() < MAGIC.len() + CHECKSUM_BYTES {
        return Err("Expert checkpoint is too small.".to_string());
    }
    let payload_len = bytes.len() - CHECKSUM_BYTES;
    let stored = u64::from_le_bytes(
        bytes[payload_len..]
            .try_into()
            .map_err(|_| "Expert checkpoint checksum is truncated.".to_string())?,
    );
    if fnv1a64(&bytes[..payload_len]) != stored {
        return Err("Expert checkpoint checksum mismatch (corrupt file).".to_string());
    }
    let mut r = Reader::new(&bytes[..payload_len]);
    let magic = r.take(MAGIC.len())?;
    let is_v2 = magic == MAGIC_V2;
    if magic != MAGIC && !is_v2 {
        return Err("Expert checkpoint magic mismatch.".to_string());
    }
    let waves = r.u64()?;
    let accepted = r.u64()?;
    let scale = r.f32()?;
    if !scale.is_finite() || !(0.0..=1.0).contains(&scale) {
        return Err(format!(
            "Expert checkpoint has invalid perturbation scale {scale}."
        ));
    }
    let records = r.u32()? as usize;
    if records > MAX_RECORDS {
        return Err(format!("Expert checkpoint has too many records ({records})."));
    }
    let mut banks = Vec::with_capacity(records);
    for _ in 0..records {
        let layer_idx = r.u32()? as usize;
        let kind = ExpertBankKind::from_code(r.u8()?)?;
        let in_dim = r.u32()?;
        let out_dim = r.u32()?;
        let rank = r.u32()?;
        let top_k = r.u32()?;
        let additive = if is_v2 { r.u8()? != 0 } else { false };
        let slots = r.u32()?;
        if in_dim == 0 || out_dim == 0 || in_dim > MAX_DIM || out_dim > MAX_DIM {
            return Err(format!(
                "Expert checkpoint record {layer_idx} has invalid dims [{in_dim}x{out_dim}]."
            ));
        }
        if rank == 0 || rank > MAX_RANK || slots == 0 || slots > MAX_SLOTS {
            return Err(format!(
                "Expert checkpoint record {layer_idx} has invalid rank={rank} slots={slots}."
            ));
        }
        if top_k == 0 || top_k > MAX_SLOTS {
            return Err(format!(
                "Expert checkpoint record {layer_idx} has invalid top_k={top_k}."
            ));
        }
        let (in_dim, out_dim, rank, slots) = (
            in_dim as usize,
            out_dim as usize,
            rank as usize,
            slots as usize,
        );
        let rw_data = r.f32s(in_dim * slots)?;
        if rw_data.iter().any(|v| !v.is_finite()) {
            return Err(format!("Expert checkpoint record {layer_idx} has non-finite router_weight."));
        }
        let router_weight = Tensor2D::new(in_dim, slots, rw_data)
            .map_err(|e| format!("Expert checkpoint router shape invalid: {e}"))?;
        let router_bias = r.f32s(slots)?;
        if router_bias.iter().any(|v| !v.is_finite()) {
            return Err(format!("Expert checkpoint record {layer_idx} has non-finite router_bias."));
        }
        let mut experts = Vec::with_capacity(slots);
        for id in 0..slots {
            let frozen = r.u8()? != 0;
            let routing_hits = r.u64()?;
            let label_len = r.u16()? as usize;
            if label_len > MAX_LABEL {
                return Err(format!(
                    "Expert checkpoint slot label too long ({label_len} bytes)."
                ));
            }
            let label = String::from_utf8(r.take(label_len)?.to_vec())
                .map_err(|_| "Expert checkpoint slot label is not UTF-8.".to_string())?;
            let a_data = r.f32s(in_dim * rank)?;
            if a_data.iter().any(|v| !v.is_finite()) {
                return Err(format!("Expert checkpoint record {layer_idx} slot {id} has non-finite A weights."));
            }
            let b_data = r.f32s(rank * out_dim)?;
            if b_data.iter().any(|v| !v.is_finite()) {
                return Err(format!("Expert checkpoint record {layer_idx} slot {id} has non-finite B weights."));
            }
            let a = Tensor2D::new(in_dim, rank, a_data)
                .map_err(|e| format!("Expert checkpoint slot A invalid: {e}"))?;
            let b = Tensor2D::new(rank, out_dim, b_data)
                .map_err(|e| format!("Expert checkpoint slot B invalid: {e}"))?;
            experts.push(crate::model::gated_experts::LowRankExpert {
                meta: ExpertSlot {
                    id,
                    label,
                    rank,
                    frozen,
                    routing_hits,
                },
                a,
                b,
            });
        }
        let mut bank = GatedExpertBank::from_checkpoint_parts(
            in_dim,
            out_dim,
            rank,
            top_k as usize,
            router_weight,
            router_bias,
            experts,
            0,
        );
        bank.set_additive(additive);
        banks.push(TopHalfExpertBank {
            layer_idx,
            kind,
            bank,
        });
    }
    if r.remaining() != 0 {
        return Err(format!(
            "Expert checkpoint has {} trailing bytes.",
            r.remaining()
        ));
    }
    Ok(ExpertCheckpoint {
        waves,
        accepted,
        scale,
        banks,
    })
}
