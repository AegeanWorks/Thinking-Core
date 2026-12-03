//! Composable transformer building blocks for SmolLM3-3B / Qwen3-1.7B.
//!
//! - True Grouped-Query Attention (GQA): `w_k`, `w_v` have exact shape
//!   `[hidden_size, num_key_value_heads * head_dim]` (e.g., `2048 x 512` for SmolLM3-3B).
//! - Per-layer `LayerKvCache` wired through zero-copy `split_kv_lse`.
//! - Split execution (`forward_bottom_half` + `forward_top_half`) so fast micro-waves
//!   run layers `0..split_layer` under `no_grad()` and Tier 1 anchors reuse mid-layer states.

use crate::backend::{Tensor2D, TensorBackend};
use crate::model::gated_experts::GatedExpertBank;
use crate::types::ModelConfig;

/// Per-layer cached key/value projections `[cached_len, num_kv_heads * head_dim]`.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerKvCache {
    pub k: Tensor2D,
    pub v: Tensor2D,
}

impl LayerKvCache {
    pub fn empty(kv_dim: usize) -> Self {
        Self {
            k: Tensor2D::zeros(0, kv_dim),
            v: Tensor2D::zeros(0, kv_dim),
        }
    }

    pub fn seq_len(&self) -> usize {
        self.k.rows
    }

    /// Appends new suffix `k_new`, `v_new` to the layer cache.
    pub fn append(&mut self, k_new: &Tensor2D, v_new: &Tensor2D) -> Result<(), String> {
        if self.k.cols != k_new.cols || self.v.cols != v_new.cols || k_new.rows != v_new.rows {
            return Err("LayerKvCache append shape mismatch.".to_string());
        }
        self.k.rows += k_new.rows;
        self.k.data.extend_from_slice(&k_new.data);
        self.v.rows += v_new.rows;
        self.v.data.extend_from_slice(&v_new.data);
        Ok(())
    }
}

/// Applies rotary position embeddings (RoPE) per head of `head_dim` to `[seq_len, num_heads * head_dim]`.
pub fn apply_rope_heads(x: &Tensor2D, head_dim: usize, start_pos: usize, theta: f32) -> Tensor2D {
    let mut out = x.clone();
    let num_heads = x.cols / head_dim;
    let half = head_dim / 2;
    for t in 0..x.rows {
        let pos = (start_pos + t) as f32;
        for h in 0..num_heads {
            let base = h * head_dim;
            for i in 0..half {
                let freq = 1.0 / theta.powf((2 * i) as f32 / (head_dim as f32));
                let angle = pos * freq;
                let (sin_a, cos_a) = angle.sin_cos();
                let x0 = x.get(t, base + i);
                let x1 = x.get(t, base + i + half);
                out.set(t, base + i, x0 * cos_a - x1 * sin_a);
                out.set(t, base + i + half, x0 * sin_a + x1 * cos_a);
            }
        }
    }
    out
}

fn slice_head(x: &Tensor2D, head_idx: usize, head_dim: usize) -> Tensor2D {
    let start_col = head_idx * head_dim;
    let mut data = Vec::with_capacity(x.rows * head_dim);
    for r in 0..x.rows {
        let row_start = r * x.cols + start_col;
        data.extend_from_slice(&x.data[row_start..row_start + head_dim]);
    }
    Tensor2D {
        rows: x.rows,
        cols: head_dim,
        data,
    }
}

/// One composable transformer block with true GQA shapes (`num_q_heads` / `num_kv_heads`)
/// and KV-preserving Gated Expert placement (`q_proj`, `o_proj`, `MLP` only).
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    pub layer_idx: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub use_rope: bool,
    pub norm1: Vec<f32>,
    pub norm2: Vec<f32>,
    pub w_q: Tensor2D,
    /// Shape `[hidden_size, num_kv_heads * head_dim]` (matches SmolLM3-3B `2048 x 512`).
    pub w_k: Tensor2D,
    /// Shape `[hidden_size, num_kv_heads * head_dim]` (matches SmolLM3-3B `2048 x 512`).
    pub w_v: Tensor2D,
    pub w_o: Tensor2D,
    pub w_gate: Tensor2D,
    pub w_up: Tensor2D,
    pub w_down: Tensor2D,
    pub q_experts: GatedExpertBank,
    pub o_experts: GatedExpertBank,
    pub mlp_experts: GatedExpertBank,
}

impl TransformerBlock {
    pub fn new_seeded(
        cfg: &ModelConfig,
        layer_idx: usize,
        expert_rank: usize,
        initial_slots: usize,
    ) -> Self {
        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let base_seed = (layer_idx as u64 + 1) * 100;
        Self {
            layer_idx,
            num_q_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rope_theta: cfg.rope_theta,
            rms_norm_eps: cfg.rms_norm_eps,
            use_rope: cfg.uses_rope(layer_idx),
            norm1: vec![1.0; d],
            norm2: vec![1.0; d],
            w_q: Tensor2D::seeded(d, q_dim, base_seed + 1, 0.05),
            w_k: Tensor2D::seeded(d, kv_dim, base_seed + 2, 0.05),
            w_v: Tensor2D::seeded(d, kv_dim, base_seed + 3, 0.05),
            w_o: Tensor2D::seeded(q_dim, d, base_seed + 4, 0.05),
            w_gate: Tensor2D::seeded(d, inter, base_seed + 5, 0.05),
            w_up: Tensor2D::seeded(d, inter, base_seed + 6, 0.05),
            w_down: Tensor2D::seeded(inter, d, base_seed + 7, 0.05),
            q_experts: GatedExpertBank::new(d, q_dim, expert_rank, 2, initial_slots),
            o_experts: GatedExpertBank::new(q_dim, d, expert_rank, 2, initial_slots),
            mlp_experts: GatedExpertBank::new(d, d, expert_rank, 2, initial_slots),
        }
    }

    pub fn forward<B: TensorBackend>(
        &mut self,
        backend: &B,
        x: &Tensor2D,
        start_pos: usize,
    ) -> Result<Tensor2D, String> {
        self.forward_with_kv(backend, x, start_pos, None)
    }

    /// Runs GQA attention with optional zero-copy `LayerKvCache` via `split_kv_lse`.
    pub fn forward_with_kv<B: TensorBackend>(
        &mut self,
        backend: &B,
        x: &Tensor2D,
        start_pos: usize,
        kv_cache: Option<&mut LayerKvCache>,
    ) -> Result<Tensor2D, String> {
        let h = backend.rms_norm(x, &self.norm1, self.rms_norm_eps)?;

        let q_base = backend.matmul(&h, &self.w_q)?;
        let (q_delta, _) = self.q_experts.forward(backend, &h)?;
        let q_raw = backend.add(&q_base, &q_delta)?;
        let k_raw = backend.matmul(&h, &self.w_k)?;
        let v_new = backend.matmul(&h, &self.w_v)?;

        let (q, k_new) = if self.use_rope {
            (
                apply_rope_heads(&q_raw, self.head_dim, start_pos, self.rope_theta),
                apply_rope_heads(&k_raw, self.head_dim, start_pos, self.rope_theta),
            )
        } else {
            (q_raw, k_raw)
        };

        let group_size = (self.num_q_heads / self.num_kv_heads.max(1)).max(1);
        let q_dim = self.num_q_heads * self.head_dim;
        let mut attn = Tensor2D::zeros(x.rows, q_dim);

        for qh in 0..self.num_q_heads {
            let kvh = qh / group_size;
            let q_h = slice_head(&q, qh, self.head_dim);
            let k_suf = slice_head(&k_new, kvh, self.head_dim);
            let v_suf = slice_head(&v_new, kvh, self.head_dim);

            let head_out = match kv_cache.as_deref() {
                Some(cache) if cache.seq_len() > 0 => {
                    let k_pre = slice_head(&cache.k, kvh, self.head_dim);
                    let v_pre = slice_head(&cache.v, kvh, self.head_dim);
                    backend.split_kv_lse(&q_h, &k_pre, &v_pre, &k_suf, &v_suf, true)?
                }
                _ => backend.sdpa(&q_h, &k_suf, &v_suf, Some(0))?,
            };

            let col_off = qh * self.head_dim;
            for r in 0..x.rows {
                for c in 0..self.head_dim {
                    attn.set(r, col_off + c, head_out.get(r, c));
                }
            }
        }

        if let Some(cache) = kv_cache {
            cache.append(&k_new, &v_new)?;
        }

        let o_base = backend.matmul(&attn, &self.w_o)?;
        let (o_delta, _) = self.o_experts.forward(backend, &attn)?;
        let o = backend.add(&o_base, &o_delta)?;
        let x1 = backend.add(x, &o)?;

        let h2 = backend.rms_norm(&x1, &self.norm2, self.rms_norm_eps)?;
        let gate_proj = backend.silu(&backend.matmul(&h2, &self.w_gate)?);
        let up_proj = backend.matmul(&h2, &self.w_up)?;
        let mut swiglu = Tensor2D::zeros(gate_proj.rows, gate_proj.cols);
        for i in 0..swiglu.data.len() {
            swiglu.data[i] = gate_proj.data[i] * up_proj.data[i];
        }
        let mlp_base = backend.matmul(&swiglu, &self.w_down)?;
        let (mlp_delta, _) = self.mlp_experts.forward(backend, &h2)?;
        let mlp_out = backend.add(&mlp_base, &mlp_delta)?;
        backend.add(&x1, &mlp_out)
    }
}

/// Full composable Thinking Core model with split-layer execution support.
#[derive(Debug, Clone)]
pub struct ThinkingCoreModel {
    pub config: ModelConfig,
    pub split_layer: usize,
    pub blocks: Vec<TransformerBlock>,
    pub final_norm: Vec<f32>,
    /// Optional token embedding table `[vocab_size, hidden_size]` (used for real token IDs
    /// and tied-weight LM head projection when `lm_head` is empty).
    pub embed_tokens: Option<Tensor2D>,
    pub lm_head: Tensor2D,
}

impl ThinkingCoreModel {
    pub fn new_seeded(config: ModelConfig, expert_rank: usize, initial_slots: usize) -> Self {
        let split_layer = config.num_hidden_layers / 2;
        let blocks = (0..config.num_hidden_layers)
            .map(|i| TransformerBlock::new_seeded(&config, i, expert_rank, initial_slots))
            .collect();
        let final_norm = vec![1.0; config.hidden_size];
        let lm_head = Tensor2D::seeded(config.hidden_size, config.vocab_size, 777, 0.04);
        Self {
            config,
            split_layer,
            blocks,
            final_norm,
            embed_tokens: None,
            lm_head,
        }
    }

    /// Allocates empty per-layer KV caches sized to `num_key_value_heads * head_dim`.
    pub fn new_kv_caches(&self) -> Vec<LayerKvCache> {
        let kv_dim = self.config.num_key_value_heads * self.config.head_dim;
        (0..self.blocks.len())
            .map(|_| LayerKvCache::empty(kv_dim))
            .collect()
    }

    /// Looks up rows from `embed_tokens` (`[vocab_size, hidden_size]`) for the given token IDs.
    pub fn embed_token_ids(&self, token_ids: &[u32]) -> Result<Tensor2D, String> {
        let table = self.embed_tokens.as_ref().ok_or_else(|| {
            "embed_tokens table not loaded on ThinkingCoreModel.".to_string()
        })?;
        let d = table.cols;
        let mut out = Vec::with_capacity(token_ids.len() * d);
        for &id in token_ids {
            let idx = id as usize;
            if idx >= table.rows {
                return Err(format!(
                    "Token id {id} out of range for vocab size {}.",
                    table.rows
                ));
            }
            let start = idx * d;
            out.extend_from_slice(&table.data[start..start + d]);
        }
        Tensor2D::new(token_ids.len(), d, out)
    }

    /// Projects final RMS-normed hidden states `[seq_len, hidden_size]` to logits `[seq_len, vocab_size]`.
    /// Uses tied `embed_tokens` directly when `lm_head` is empty (avoiding a 1 GB weight copy).
    pub fn project_logits<B: TensorBackend>(
        &self,
        backend: &B,
        normed_hidden: &Tensor2D,
    ) -> Result<Tensor2D, String> {
        if self.lm_head.rows > 0 && self.lm_head.cols > 0 {
            return backend.matmul(normed_hidden, &self.lm_head);
        }
        let table = self.embed_tokens.as_ref().ok_or_else(|| {
            "Neither lm_head nor embed_tokens is populated for logits projection.".to_string()
        })?;
        let d = normed_hidden.cols;
        if table.cols != d {
            return Err(format!(
                "Tied embed_tokens dim mismatch: hidden={d}, embed_cols={}",
                table.cols
            ));
        }
        // Compute normed_hidden [S, D] * embed_tokens^T [D, V] row-by-row without transposing V x D.
        let v = table.rows;
        let mut logits = vec![0.0f32; normed_hidden.rows * v];
        for r in 0..normed_hidden.rows {
            let h_row = &normed_hidden.data[r * d..(r + 1) * d];
            let out_row = &mut logits[r * v..(r + 1) * v];
            for (tok, slot) in out_row.iter_mut().enumerate() {
                let e_row = &table.data[tok * d..(tok + 1) * d];
                let mut acc = 0.0f32;
                for c in 0..d {
                    acc += h_row[c] * e_row[c];
                }
                *slot = acc;
            }
        }
        Tensor2D::new(normed_hidden.rows, v, logits)
    }

    /// Runs a full forward pass using per-layer `LayerKvCache` for `O(1)` incremental decoding.
    pub fn forward_with_kv_caches<B: TensorBackend>(
        &mut self,
        backend: &B,
        hidden: &Tensor2D,
        start_pos: usize,
        caches: &mut [LayerKvCache],
    ) -> Result<Tensor2D, String> {
        if caches.len() != self.blocks.len() {
            return Err(format!(
                "KV cache count mismatch: got {}, expected {} layers.",
                caches.len(),
                self.blocks.len()
            ));
        }
        let mut cur = hidden.clone();
        for (block, cache) in self.blocks.iter_mut().zip(caches.iter_mut()) {
            cur = block.forward_with_kv(backend, &cur, start_pos, Some(cache))?;
        }
        let normed = backend.rms_norm(&cur, &self.final_norm, self.config.rms_norm_eps)?;
        self.project_logits(backend, &normed)
    }

    /// Runs bottom layers `0..split_layer` (frozen `no_grad()` in fast micro-waves).
    pub fn forward_bottom_half<B: TensorBackend>(
        &mut self,
        backend: &B,
        hidden: &Tensor2D,
        start_pos: usize,
    ) -> Result<Tensor2D, String> {
        let mut cur = hidden.clone();
        for block in self.blocks.iter_mut().take(self.split_layer) {
            cur = block.forward(backend, &cur, start_pos)?;
        }
        Ok(cur)
    }

    /// Runs top layers `split_layer..N` and returns final RMS-normed hidden states
    /// `[seq_len, hidden_size]` before any modality-specific output head.
    pub fn forward_top_half_hidden<B: TensorBackend>(
        &mut self,
        backend: &B,
        mid_hidden: &Tensor2D,
        start_pos: usize,
    ) -> Result<Tensor2D, String> {
        let mut cur = mid_hidden.clone();
        for block in self.blocks.iter_mut().skip(self.split_layer) {
            cur = block.forward(backend, &cur, start_pos)?;
        }
        backend.rms_norm(&cur, &self.final_norm, self.config.rms_norm_eps)
    }

    /// Full modality-agnostic trunk pass returning final normed `[seq_len, hidden_size]`.
    pub fn forward_hidden<B: TensorBackend>(
        &mut self,
        backend: &B,
        hidden: &Tensor2D,
        start_pos: usize,
    ) -> Result<Tensor2D, String> {
        let mid = self.forward_bottom_half(backend, hidden, start_pos)?;
        self.forward_top_half_hidden(backend, &mid, start_pos)
    }

    /// Runs top layers `split_layer..N` + text LM head (used for fast micro-waves and
    /// ~40-70ms cached-layer-17 Tier 1 KL anchor checks).
    pub fn forward_top_half<B: TensorBackend>(
        &mut self,
        backend: &B,
        mid_hidden: &Tensor2D,
        start_pos: usize,
    ) -> Result<Tensor2D, String> {
        let normed = self.forward_top_half_hidden(backend, mid_hidden, start_pos)?;
        self.project_logits(backend, &normed)
    }

    /// Full text forward pass equivalent to `forward_hidden` + `lm_head`.
    pub fn forward<B: TensorBackend>(
        &mut self,
        backend: &B,
        hidden: &Tensor2D,
        start_pos: usize,
    ) -> Result<Tensor2D, String> {
        let normed = self.forward_hidden(backend, hidden, start_pos)?;
        self.project_logits(backend, &normed)
    }

    /// Spawns a zero-initialized expert slot across all top-half blocks (or all blocks).
    pub fn spawn_expert_slot(&mut self, label: &str, top_half_only: bool) -> usize {
        let start = if top_half_only { self.split_layer } else { 0 };
        let mut new_id = 0;
        for (idx, block) in self.blocks.iter_mut().enumerate().skip(start) {
            let seed = 9000 + (idx as u64) * 31;
            new_id = block.q_experts.spawn_zero_init(label.to_string(), seed);
            block.o_experts.spawn_zero_init(label.to_string(), seed + 1);
            block.mlp_experts.spawn_zero_init(label.to_string(), seed + 2);
        }
        new_id
    }
}
