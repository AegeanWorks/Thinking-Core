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
    if !weight_base.is_finite() {
        return Err("Fusion weights must be finite.".to_string());
    }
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

/// Appends zero-initialized growth slots to every bank, optionally switching to additive mode.
///
/// Each new slot starts with a seeded A and a zero B, so the bank output is unchanged at
/// birth (additive mode) while the new slot is trainable. The bank rank is unchanged.
pub fn grow_expert_checkpoint(
    input: &ExpertCheckpoint,
    extra_slots: usize,
    additive: bool,
) -> Result<ExpertCheckpoint, String> {
    let mut banks = Vec::with_capacity(input.banks.len());
    for record in &input.banks {
        let mut bank = record.bank.clone();
        for slot in 0..extra_slots {
            let seed = (record.layer_idx as u64 + 1) * 7919 + slot as u64;
            bank.spawn_zero_init(format!("growth-{slot}"), seed);
        }
        bank.set_additive(additive || record.bank.additive);
        banks.push(TopHalfExpertBank {
            layer_idx: record.layer_idx,
            kind: record.kind,
            bank,
        });
    }
    Ok(ExpertCheckpoint {
        waves: input.waves,
        accepted: input.accepted,
        scale: input.scale,
        banks,
    })
}

/// Builds a zero-delta checkpoint with the same banks/routers at the requested rank.
///
/// Used as the neutral base for summing independent deltas: fusing it with weight 1
/// alongside two checkpoints yields the exact additive combination of their deltas.
pub fn zero_expert_checkpoint(
    input: &ExpertCheckpoint,
    rank: usize,
) -> Result<ExpertCheckpoint, String> {
    if rank == 0 || rank > 64 {
        return Err(format!("Zero checkpoint rank {rank} is outside 1..=64."));
    }
    let mut banks = Vec::with_capacity(input.banks.len());
    for record in &input.banks {
        let bank = &record.bank;
        let expert = LowRankExpert {
            meta: ExpertSlot {
                id: 0,
                label: "zero".to_string(),
                rank,
                frozen: false,
                routing_hits: 0,
            },
            a: Tensor2D::zeros(bank.in_dim, rank),
            b: Tensor2D::zeros(rank, bank.out_dim),
        };
        banks.push(TopHalfExpertBank {
            layer_idx: record.layer_idx,
            kind: record.kind,
            bank: GatedExpertBank::from_checkpoint_parts(
                bank.in_dim,
                bank.out_dim,
                rank,
                bank.top_k,
                bank.router_weight.clone(),
                bank.router_bias.clone(),
                vec![expert],
                0,
            ),
        });
    }
    Ok(ExpertCheckpoint {
        waves: 0,
        accepted: 0,
        scale: 0.0,
        banks,
    })
}

/// Compacts every active slot to target_rank with a truncated SVD of its delta.
///
/// delta = A@B has rank at most A.cols. QR of A gives A = Q R, so the delta is
/// Q (R B); a one-sided Jacobi SVD of the small R B (rank <= 64 rows) yields its
/// top singular triplets, and A' = (Q U)[:, :k] sqrt(S), B' = sqrt(S) V[:, :k]^T
/// reproduces the best rank-k approximation of the delta. This lets a rank-32/64 fusion
/// return to rank 16 so another fusion can stack without exceeding the 64 ceiling.
pub fn compact_expert_checkpoint(
    checkpoint: &ExpertCheckpoint,
    target_rank: usize,
) -> Result<ExpertCheckpoint, String> {
    if target_rank == 0 || target_rank > 64 {
        return Err(format!("Compaction target rank {target_rank} is outside 1..=64."));
    }
    let mut banks = Vec::with_capacity(checkpoint.banks.len());
    for record in &checkpoint.banks {
        let bank = &record.bank;
        if bank.experts.len() != 1 {
            return Err(format!(
                "Compaction requires exactly one active slot per bank at layer {}.",
                record.layer_idx
            ));
        }
        if target_rank > bank.experts[0].a.cols {
            return Err(format!(
                "Compaction target rank {target_rank} exceeds the rank {} of the bank at layer {}.",
                bank.experts[0].a.cols,
                record.layer_idx
            ));
        }
        let (a, b) = compact_slot(&bank.experts[0].a, &bank.experts[0].b, target_rank)?;
        let expert = LowRankExpert {
            meta: ExpertSlot {
                id: 0,
                label: "compacted".to_string(),
                rank: target_rank,
                frozen: false,
                routing_hits: 0,
            },
            a,
            b,
        };
        let new_bank = GatedExpertBank::from_checkpoint_parts(
            bank.in_dim,
            bank.out_dim,
            target_rank,
            bank.top_k,
            bank.router_weight.clone(),
            bank.router_bias.clone(),
            vec![expert],
            0,
        );
        banks.push(TopHalfExpertBank {
            layer_idx: record.layer_idx,
            kind: record.kind,
            bank: new_bank,
        });
    }
    Ok(ExpertCheckpoint {
        waves: checkpoint.waves,
        accepted: checkpoint.accepted,
        scale: checkpoint.scale,
        banks,
    })
}

/// Truncated SVD compaction of one A [in, r] @ B [r, out] slot into rank k <= r.
#[allow(clippy::needless_range_loop)]
fn compact_slot(
    a: &Tensor2D,
    b: &Tensor2D,
    target_rank: usize,
) -> Result<(Tensor2D, Tensor2D), String> {
    let in_dim = a.rows;
    let rank = a.cols;
    let out_dim = b.cols;
    if b.rows != rank || rank == 0 || in_dim == 0 || out_dim == 0 {
        return Err("Compaction received mismatched A/B shapes.".to_string());
    }
    if target_rank >= rank {
        return Ok((a.clone(), b.clone()));
    }
    let k = target_rank;
    // 1. QR of A (modified Gram-Schmidt): A = Q R, Q [in, r], R [r, r].
    let mut q = vec![0.0f64; in_dim * rank];
    let mut r = vec![0.0f64; rank * rank];
    for j in 0..rank {
        let mut v = vec![0.0f64; in_dim];
        for i in 0..in_dim {
            v[i] = a.get(i, j) as f64;
        }
        for i in 0..j {
            let mut dot = 0.0f64;
            for t in 0..in_dim {
                dot += q[t * rank + i] * v[t];
            }
            r[i * rank + j] = dot;
            for t in 0..in_dim {
                v[t] -= dot * q[t * rank + i];
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !norm.is_finite() || norm < 1e-12 {
            return Err(format!("Compaction hit a rank-deficient A at column {j}."));
        }
        r[j * rank + j] = norm;
        for t in 0..in_dim {
            q[t * rank + j] = v[t] / norm;
        }
    }
    // 2. M = R B [r, out].
    let mut m = vec![0.0f64; rank * out_dim];
    for i in 0..rank {
        for j in 0..out_dim {
            let mut acc = 0.0f64;
            for t in 0..rank {
                acc += r[i * rank + t] * b.get(t, j) as f64;
            }
            m[i * out_dim + j] = acc;
        }
    }
    // 3. One-sided Jacobi SVD of M (rows = rank <= 64, columns = out).
    let (singular, u) = jacobi_svd(&m, rank, out_dim)?;
    // Only m = rank singular values can be non-zero; rank <= 64, so the top-k scan is cheap.
    let mut order: Vec<usize> = (0..out_dim).collect();
    order.sort_by(|&x, &y| singular[y].total_cmp(&singular[x]));
    // 4. A' = (Q U) order[..k] * sqrt(S); B' = sqrt(S) * V order[..k]^T.
    let mut out_a = vec![0.0f32; in_dim * k];
    let mut out_b = vec![0.0f32; k * out_dim];
    for (slot, &col) in order.iter().take(k).enumerate() {
        let sigma = singular[col];
        if !sigma.is_finite() || sigma <= 0.0 {
            continue;
        }
        let scale = sigma.sqrt();
        for row in 0..in_dim {
            let mut acc = 0.0f64;
            for t in 0..rank {
                acc += q[row * rank + t] * u[t * out_dim + col];
            }
            out_a[row * k + slot] = (acc * scale) as f32;
        }
        // B' = M^T U / sqrt(s): derive each right-singular column on demand instead of
        // materializing the n x n V matrix (n = 2048).
        for j in 0..out_dim {
            let mut acc = 0.0f64;
            for row in 0..rank {
                acc += m[row * out_dim + j] * u[row * out_dim + col];
            }
            out_b[slot * out_dim + j] = (acc / scale) as f32;
        }
    }
    Ok((
        Tensor2D::new(in_dim, k, out_a)?,
        Tensor2D::new(k, out_dim, out_b)?,
    ))
}

/// One-sided Jacobi SVD for a tall m x n matrix with m <= n.
/// Returns (singular values [n], U [m x n]); right vectors are derived on demand by callers.
#[allow(clippy::needless_range_loop)]
fn jacobi_svd(m: &[f64], rows: usize, cols: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    let mut w = m.to_vec();
    for _sweep in 0..40 {
        let mut changed = false;
        for i in 0..cols {
            for j in (i + 1)..cols {
                let mut alpha = 0.0f64;
                let mut beta = 0.0f64;
                let mut gamma = 0.0f64;
                for row in 0..rows {
                    let xi = w[row * cols + i];
                    let xj = w[row * cols + j];
                    alpha += xi * xi;
                    beta += xj * xj;
                    gamma += xi * xj;
                }
                if !gamma.is_finite() || gamma.abs() <= 1e-12 * (alpha * beta).sqrt() {
                    continue;
                }
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
                } else {
                    -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for row in 0..rows {
                    let xi = w[row * cols + i];
                    let xj = w[row * cols + j];
                    w[row * cols + i] = c * xi - s * xj;
                    w[row * cols + j] = s * xi + c * xj;
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut singular = vec![0.0f64; cols];
    for col in 0..cols {
        let mut s = 0.0f64;
        for row in 0..rows {
            let x = w[row * cols + col];
            s += x * x;
        }
        singular[col] = s.sqrt();
    }
    let mut u = vec![0.0f64; rows * cols];
    for col in 0..cols {
        let s = singular[col];
        for row in 0..rows {
            u[row * cols + col] = if s > 1e-12 {
                w[row * cols + col] / s
            } else {
                0.0
            };
        }
    }
    Ok((singular, u))
}

