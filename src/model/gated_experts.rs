//! Sparse Gated Expandable Expert Bank (Dynamic MoLoRA) — "Just a Gate".
//!
//! Attached exclusively to `MLP (gate/up/down_proj)` and `q_proj`/`o_proj` so
//! `k_proj`/`v_proj` stays on the stable trunk and 64K-128K Radix prefix KV
//! remains valid across rapid micro-waves.

use crate::backend::{Tensor2D, TensorBackend};
use crate::types::ExpertSlot;

/// One low-rank expert slot `(A: [in_dim, rank], B: [rank, out_dim])`.
#[derive(Debug, Clone, PartialEq)]
pub struct LowRankExpert {
    pub meta: ExpertSlot,
    pub a: Tensor2D,
    pub b: Tensor2D,
}

/// Contiguous Sparse Gated Expandable Expert Bank with Top-K static routing.
#[derive(Debug, Clone)]
pub struct GatedExpertBank {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub top_k: usize,
    /// Router projection `[in_dim, num_slots]`.
    pub router_weight: Tensor2D,
    /// Per-slot router bias `[num_slots]`.
    pub router_bias: Vec<f32>,
    pub experts: Vec<LowRankExpert>,
    /// Optional masked slot for Tier 2 ablation non-interference checks.
    pub masked_slot: Option<usize>,
    /// Additive growth mode: sum every unmasked slot with weight 1 instead of routing.
    /// A newly spawned zero-B slot is then exactly output-neutral at birth and receives the
    /// full gradient, so capacity can grow without the router hiding the new slot. For a
    /// single-slot bank this is bit-identical to top-k gating (the only gate weight is 1).
    pub additive: bool,
    /// Mutated whenever weights change; GPU mirrors rebuild when this moves.
    pub revision: u64,
    /// Cached result of scanning unmasked `b.data` for nonzero weights (O(1) hot-path check).
    b_nonzero: bool,
}

impl PartialEq for GatedExpertBank {
    /// Revision is a cache-coherence counter, not model content.
    fn eq(&self, other: &Self) -> bool {
        self.in_dim == other.in_dim
            && self.out_dim == other.out_dim
            && self.rank == other.rank
            && self.top_k == other.top_k
            && self.router_weight == other.router_weight
            && self.router_bias == other.router_bias
            && self.additive == other.additive
            && self.experts == other.experts
            && self.masked_slot == other.masked_slot
    }
}

impl GatedExpertBank {
    /// Initializes a bank with `initial_slots` zero-initialized experts.
    pub fn new(in_dim: usize, out_dim: usize, rank: usize, top_k: usize, initial_slots: usize) -> Self {
        let mut bank = Self {
            in_dim,
            out_dim,
            rank,
            top_k: top_k.max(1),
            router_weight: Tensor2D::zeros(in_dim, 0),
            router_bias: Vec::new(),
            experts: Vec::new(),
            masked_slot: None,
            additive: false,
            revision: 0,
            b_nonzero: false,
        };
        for i in 0..initial_slots {
            bank.spawn_zero_init(format!("core-slot-{i}"), 1000 + i as u64);
        }
        bank
    }

    /// Spawns a new zero-initialized expert slot (`B_new = 0`, gate bias = 0).
    ///
    /// Invariant: at birth, adding this slot alters model outputs by **0.0000%**.
    pub fn spawn_zero_init(&mut self, label: String, seed: u64) -> usize {
        let id = self.experts.len();
        let a = Tensor2D::seeded(self.in_dim, self.rank, seed, 0.02);
        let b = Tensor2D::zeros(self.rank, self.out_dim);
        self.experts.push(LowRankExpert {
            meta: ExpertSlot {
                id,
                label,
                rank: self.rank,
                frozen: false,
                routing_hits: 0,
            },
            a,
            b,
        });

        // Expand router_weight from [in_dim, old_n] to [in_dim, old_n + 1] with zero column.
        let old_n = self.router_weight.cols;
        let new_n = old_n + 1;
        let mut new_w = Tensor2D::zeros(self.in_dim, new_n);
        for r in 0..self.in_dim {
            for c in 0..old_n {
                new_w.set(r, c, self.router_weight.get(r, c));
            }
            new_w.set(r, old_n, 0.0);
        }
        self.router_weight = new_w;
        self.router_bias.push(0.0);
        self.revision = self.revision.wrapping_add(1);
        id
    }

    /// Shrinks the expert bank back to `target_len` slots (idempotent if `target_len >= len`),
    /// trimming router columns/biases, clearing any out-of-range `masked_slot`, and unfreezing
    /// remaining slots after a rollback past a `GROW` warmup.
    pub fn truncate_slots(&mut self, target_len: usize) {
        if target_len >= self.experts.len() {
            return;
        }
        self.experts.truncate(target_len);
        self.router_bias.truncate(target_len);
        let mut new_w = Tensor2D::zeros(self.in_dim, target_len);
        for r in 0..self.in_dim {
            for c in 0..target_len {
                new_w.set(r, c, self.router_weight.get(r, c));
            }
        }
        self.router_weight = new_w;
        if let Some(m) = self.masked_slot {
            if m >= target_len {
                self.masked_slot = None;
            }
        }
        for exp in &mut self.experts {
            exp.meta.frozen = false;
        }
        self.bump_revision();
    }

    /// Recomputes cached nonzero state and bumps the cache-coherence revision.
    pub fn bump_revision(&mut self) {
        self.b_nonzero = self.recompute_nonzero_output();
        self.revision = self.revision.wrapping_add(1);
    }

    /// Sets or clears the ablated/masked slot and refreshes cached nonzero state.
    pub fn set_masked_slot(&mut self, slot: Option<usize>) {
        self.masked_slot = slot;
        self.bump_revision();
    }

    fn recompute_nonzero_output(&self) -> bool {
        self.experts.iter().enumerate().any(|(idx, exp)| {
            self.masked_slot != Some(idx) && exp.b.data.iter().any(|&v| v != 0.0)
        })
    }

    /// Reconstructs a bank from decoded checkpoint fields with a fresh nonzero cache.
    #[allow(clippy::too_many_arguments)]
    pub fn from_checkpoint_parts(
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        top_k: usize,
        router_weight: Tensor2D,
        router_bias: Vec<f32>,
        experts: Vec<LowRankExpert>,
        revision: u64,
    ) -> Self {
        let mut bank = Self {
            in_dim,
            out_dim,
            rank,
            top_k: top_k.max(1),
            router_weight,
            router_bias,
            experts,
            masked_slot: None,
            additive: false,
            revision,
            b_nonzero: false,
        };
        bank.b_nonzero = bank.recompute_nonzero_output();
        bank
    }

    /// Switches the bank between top-k routing and additive growth (see `additive`).
    pub fn set_additive(&mut self, additive: bool) {
        if self.additive != additive {
            self.additive = additive;
            self.bump_revision();
        }
    }

    /// Returns `true` iff at least one unmasked expert has a non-zero output projection `b` (O(1) cached).
    /// Wave 0 zero-initialized banks return `false`, enabling zero-overhead skipping on GPU.
    pub fn has_nonzero_output(&self) -> bool {
        self.b_nonzero
    }

    /// Grows every expert slot to `new_rank`, preserving its output delta exactly at birth.
    ///
    /// The first `rank` columns of `A` and rows of `B` are copied, new `A` columns are
    /// seeded at the 0.02 slot scale, and new `B` rows stay zero, so `A@B` is unchanged
    /// while the extra directions become trainable. Capacity growth therefore needs no
    /// router change: routing and the model output are untouched until the new rows learn.
    pub fn expand_rank(&mut self, new_rank: usize, seed: u64) -> Result<(), String> {
        if new_rank < self.rank {
            return Err(format!(
                "Cannot shrink expert rank from {} to {new_rank}.",
                self.rank
            ));
        }
        if new_rank > 64 {
            return Err(format!("Expert rank {new_rank} exceeds the 64 ceiling."));
        }
        if new_rank == self.rank {
            return Ok(());
        }
        let extra = new_rank - self.rank;
        for (i, exp) in self.experts.iter_mut().enumerate() {
            let mut a = Tensor2D::zeros(self.in_dim, new_rank);
            for r in 0..self.in_dim {
                for c in 0..self.rank {
                    a.set(r, c, exp.a.get(r, c));
                }
            }
            let seeded = Tensor2D::seeded(
                self.in_dim,
                extra,
                seed.wrapping_add(i as u64),
                0.02,
            );
            for r in 0..self.in_dim {
                for c in 0..extra {
                    a.set(r, self.rank + c, seeded.get(r, c));
                }
            }
            let mut b = Tensor2D::zeros(new_rank, self.out_dim);
            for r in 0..self.rank {
                for c in 0..self.out_dim {
                    b.set(r, c, exp.b.get(r, c));
                }
            }
            exp.a = a;
            exp.b = b;
            exp.meta.rank = new_rank;
        }
        self.rank = new_rank;
        self.bump_revision();
        Ok(())
    }

    /// Freezes all existing experts during a newly spawned expert's warmup phase.
    pub fn freeze_existing_for_warmup(&mut self, active_slot: usize) -> Result<(), String> {
        if active_slot >= self.experts.len() {
            return Err(format!(
                "Cannot freeze for warmup: active_slot {} out of bounds (len={})",
                active_slot,
                self.experts.len()
            ));
        }
        for exp in &mut self.experts {
            exp.meta.frozen = exp.meta.id != active_slot;
        }
        Ok(())
    }

    /// Unfreezes all experts after warmup.
    pub fn unfreeze_all(&mut self) {
        for exp in &mut self.experts {
            exp.meta.frozen = false;
        }
    }

    /// Computes router probabilities `[seq_len, num_slots]` and Top-K gated expert delta `[seq_len, out_dim]`.
    #[allow(clippy::needless_range_loop)]
    pub fn forward<B: TensorBackend>(
        &mut self,
        backend: &B,
        h: &Tensor2D,
    ) -> Result<(Tensor2D, Tensor2D), String> {
        let num_slots = self.experts.len();
        if num_slots == 0 {
            return Ok((Tensor2D::zeros(h.rows, self.out_dim), Tensor2D::zeros(h.rows, 0)));
        }

        if self.additive {
            // Additive growth: every unmasked slot contributes with weight 1. A zero-B slot is
            // exactly neutral at birth and trains with the full gradient, while a single-slot
            // bank is bit-identical to top-k gating (the only gate weight there is 1).
            let out_dim = self.out_dim;
            let masked = self.masked_slot;
            let mut delta = Tensor2D::zeros(h.rows, out_dim);
            for slot in 0..num_slots {
                if masked == Some(slot) {
                    continue;
                }
                let exp = &mut self.experts[slot];
                exp.meta.routing_hits = exp.meta.routing_hits.saturating_add(h.rows as u64);
                for tok in 0..h.rows {
                    let token_row = Tensor2D::new(
                        1,
                        h.cols,
                        h.data[tok * h.cols..(tok + 1) * h.cols].to_vec(),
                    )?;
                    let hidden = backend.matmul(&token_row, &exp.a)?;
                    let contrib = backend.matmul(&hidden, &exp.b)?;
                    for c in 0..out_dim {
                        delta.set(tok, c, delta.get(tok, c) + contrib.get(0, c));
                    }
                }
            }
            return Ok((delta, Tensor2D::zeros(h.rows, num_slots)));
        }

        let mut logits = backend.matmul(h, &self.router_weight)?;
        for r in 0..logits.rows {
            for (c, bias) in self.router_bias.iter().enumerate() {
                logits.set(r, c, logits.get(r, c) + *bias);
            }
        }
        let probs = backend.softmax_rows(&logits);
        let k = self.top_k.min(num_slots);

        let mut delta = Tensor2D::zeros(h.rows, self.out_dim);
        for tok in 0..h.rows {
            // Select top-k slots by router probability (deterministic tie-break by slot id).
            let mut scored: Vec<(usize, f32)> = (0..num_slots)
                .map(|s| (s, probs.get(tok, s)))
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let top_sum: f32 = scored.iter().take(k).map(|(_, p)| *p).sum::<f32>().max(1e-8);
            let token_row = Tensor2D::new(
                1,
                h.cols,
                h.data[tok * h.cols..(tok + 1) * h.cols].to_vec(),
            )?;

            for &(slot_id, raw_p) in scored.iter().take(k) {
                if self.masked_slot == Some(slot_id) {
                    continue;
                }
                let gate_w = raw_p / top_sum;
                let exp = &mut self.experts[slot_id];
                exp.meta.routing_hits = exp.meta.routing_hits.saturating_add(1);

                let hidden = backend.matmul(&token_row, &exp.a)?;
                let contrib = backend.matmul(&hidden, &exp.b)?;
                for c in 0..self.out_dim {
                    let cur = delta.get(tok, c);
                    delta.set(tok, c, cur + gate_w * contrib.get(0, c));
                }
            }
        }
        Ok((delta, probs))
    }

    /// Auxiliary Switch/MoE load-balance loss discouraging Slot-0 router collapse.
    pub fn load_balance_loss(probs: &Tensor2D) -> f32 {
        if probs.rows == 0 || probs.cols == 0 {
            return 0.0;
        }
        let n = probs.cols as f32;
        let t = probs.rows as f32;
        let mut mean_p = vec![0.0f32; probs.cols];
        let mut frac_top1 = vec![0.0f32; probs.cols];

        for r in 0..probs.rows {
            let mut best_c = 0;
            let mut best_v = f32::NEG_INFINITY;
            for (c, mean_slot) in mean_p.iter_mut().enumerate().take(probs.cols) {
                let p = probs.get(r, c);
                *mean_slot += p;
                if p > best_v {
                    best_v = p;
                    best_c = c;
                }
            }
            frac_top1[best_c] += 1.0;
        }
        let mut sum = 0.0f32;
        for c in 0..probs.cols {
            sum += (mean_p[c] / t) * (frac_top1[c] / t);
        }
        n * sum
    }

    /// Shannon routing entropy across expert hits (0.0 = collapsed to 1 slot).
    pub fn routing_entropy(&self) -> f32 {
        let total: u64 = self.experts.iter().map(|e| e.meta.routing_hits).sum();
        if total == 0 {
            return 0.0;
        }
        let total_f = total as f32;
        let mut h = 0.0f32;
        for exp in &self.experts {
            if exp.meta.routing_hits > 0 {
                let p = exp.meta.routing_hits as f32 / total_f;
                h -= p * p.ln();
            }
        }
        h
    }

    /// Prunes unused dead slots (`hits < min_hits`, keeping at least 1 slot) and
    /// returns the number of pruned slots.
    pub fn prune_dead_slots(&mut self, min_hits: u64) -> usize {
        if self.experts.len() <= 1 {
            return 0;
        }
        let keep_indices: Vec<usize> = self
            .experts
            .iter()
            .enumerate()
            .filter(|(_, e)| e.meta.routing_hits >= min_hits)
            .map(|(idx, _)| idx)
            .collect();
        if keep_indices.is_empty() || keep_indices.len() == self.experts.len() {
            return 0;
        }
        let pruned = self.experts.len() - keep_indices.len();
        let mut new_experts = Vec::with_capacity(keep_indices.len());
        let mut new_bias = Vec::with_capacity(keep_indices.len());
        let mut new_w = Tensor2D::zeros(self.in_dim, keep_indices.len());

        for (new_col, &old_col) in keep_indices.iter().enumerate() {
            let mut exp = self.experts[old_col].clone();
            exp.meta.id = new_col;
            new_experts.push(exp);
            new_bias.push(self.router_bias[old_col]);
            for r in 0..self.in_dim {
                new_w.set(r, new_col, self.router_weight.get(r, old_col));
            }
        }
        // Remap masked_slot to its new compacted index (or clear if the masked slot was pruned).
        self.masked_slot = self
            .masked_slot
            .and_then(|old_mask| keep_indices.iter().position(|&idx| idx == old_mask));
        self.experts = new_experts;
        self.router_bias = new_bias;
        self.router_weight = new_w;
        self.bump_revision();
        pruned
    }
}
