//! Pure weight-space fusion of top-half expert checkpoints.
//!
//! Training from a shared base produces per-slot low-rank deltas `A@B`. Because
//! `A@B = [A1|A2] @ [B1;B2]`, any linear combination of deltas can be represented
//! exactly by concatenating their `A` blocks and `B` rows (the rank grows, the
//! output does not change). Fusion therefore needs no SVD and no approximation:
//! `fused_delta = (1-wa-wb)*base + wa*a + wb*b`.

use crate::backend::Tensor2D;
use crate::model::expert_checkpoint::{ExpertBankKind, ExpertCheckpoint, TopHalfExpertBank};
use crate::model::gated_experts::{GatedExpertBank, LowRankExpert};
use crate::types::ExpertSlot;

fn scale_a(exp: &LowRankExpert, factor: f32) -> Tensor2D {
    let mut out = Tensor2D::zeros(exp.a.rows, exp.a.cols);
    for i in 0..exp.a.rows {
        for j in 0..exp.a.cols {
            out.set(i, j, exp.a.get(i, j) * factor);
        }
    }
    out
}

/// Fuses `base`, `a` and `b` into one checkpoint whose active slot delta is
/// `(1 - wa - wb) * base + wa * a + wb * b`.
///
/// Every bank must hold exactly one slot and agree on layer, kind, in/out dims and
/// `top_k`; the fused bank's rank is the sum of the included source ranks (<= 64).
pub fn fuse_expert_checkpoints(
    base: &ExpertCheckpoint,
    a: &ExpertCheckpoint,
    b: &ExpertCheckpoint,
    weight_a: f32,
    weight_b: f32,
) -> Result<ExpertCheckpoint, String> {
    if !weight_a.is_finite() || !weight_b.is_finite() {
        return Err("Fusion weights must be finite.".to_string());
    }
    let weight_base = 1.0 - weight_a - weight_b;
    if base.banks.len() != a.banks.len() || base.banks.len() != b.banks.len() {
        return Err(format!(
            "Fusion bank count mismatch: base={}, a={}, b={}.",
            base.banks.len(),
            a.banks.len(),
            b.banks.len()
        ));
    }
    let mut banks = Vec::with_capacity(base.banks.len());
    for ((rb, ra), rn) in base.banks.iter().zip(a.banks.iter()).zip(b.banks.iter()) {
        for (name, rec) in [("a", ra), ("b", rn)] {
            if rec.layer_idx != rb.layer_idx || rec.kind != rb.kind {
                return Err(format!(
                    "Fusion record mismatch at layer {} {:?}: {name} has layer {} {:?}.",
                    rb.layer_idx, rb.kind, rec.layer_idx, rec.kind
                ));
            }
        }
        let dims_ok = |bank: &GatedExpertBank| {
            bank.in_dim == rb.bank.in_dim
                && bank.out_dim == rb.bank.out_dim
                && bank.top_k == rb.bank.top_k
        };
        if !dims_ok(&ra.bank) || !dims_ok(&rn.bank) {
            return Err(format!(
                "Fusion dims/top_k mismatch at layer {} {:?}.",
                rb.layer_idx, rb.kind
            ));
        }
        if rb.bank.experts.len() != 1 || ra.bank.experts.len() != 1 || rn.bank.experts.len() != 1 {
            return Err(format!(
                "Fusion requires exactly one active slot per bank at layer {} {:?}.",
                rb.layer_idx, rb.kind
            ));
        }
        let sources: [(&GatedExpertBank, f32); 3] =
            [(&rb.bank, weight_base), (&ra.bank, weight_a), (&rn.bank, weight_b)];
        let rank: usize = sources
            .iter()
            .filter(|(_, w)| *w != 0.0)
            .map(|(bank, _)| bank.rank)
            .sum();
        if rank == 0 || rank > 64 {
            return Err(format!(
                "Fused rank {rank} is outside 1..=64 at layer {} {:?}.",
                rb.layer_idx, rb.kind
            ));
        }
        let in_dim = rb.bank.in_dim;
        let out_dim = rb.bank.out_dim;
        let mut fa = Tensor2D::zeros(in_dim, rank);
        let mut fb = Tensor2D::zeros(rank, out_dim);
        let mut row = 0usize;
        for (bank, w) in sources {
            if w == 0.0 {
                continue;
            }
            let exp = &bank.experts[0];
            let scaled = scale_a(exp, w);
            for i in 0..in_dim {
                for c in 0..bank.rank {
                    fa.set(i, row + c, scaled.get(i, c));
                }
            }
            for r in 0..bank.rank {
                for j in 0..out_dim {
                    fb.set(row + r, j, exp.b.get(r, j));
                }
            }
            row += bank.rank;
        }
        let expert = LowRankExpert {
            meta: ExpertSlot {
                id: 0,
                label: "fused".to_string(),
                rank,
                frozen: false,
                routing_hits: 0,
            },
            a: fa,
            b: fb,
        };
        let bank = GatedExpertBank::from_checkpoint_parts(
            in_dim,
            out_dim,
            rank,
            rb.bank.top_k,
            rb.bank.router_weight.clone(),
            rb.bank.router_bias.clone(),
            vec![expert],
            0,
        );
        banks.push(TopHalfExpertBank {
            layer_idx: rb.layer_idx,
            kind: rb.kind,
            bank,
        });
    }
    Ok(ExpertCheckpoint {
        waves: base.waves,
        accepted: base.accepted,
        scale: base.scale,
        banks,
    })
}

/// Kind helper re-exported for callers that validate fusion inputs.
pub fn same_kind(a: ExpertBankKind, b: ExpertBankKind) -> bool {
    a == b
}
