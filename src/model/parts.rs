//! Composable transformer building blocks for SmolLM3-3B / Qwen3-1.7B.
//!
//! Supports split execution (`forward_bottom_half` + `forward_top_half`) so fast
//! micro-waves run layers 0..split under `no_grad()` and Tier 1 KL anchors reuse
//! cached split-layer hidden states.

use crate::backend::{Tensor2D, TensorBackend};
use crate::model::gated_experts::GatedExpertBank;
use crate::types::ModelConfig;

/// Applies rotary position embeddings (RoPE) to `[seq_len, dim]` in place when enabled.
pub fn apply_rope(x: &Tensor2D, start_pos: usize, theta: f32) -> Tensor2D {
    let mut out = x.clone();
    let half = x.cols / 2;
    for t in 0..x.rows {
        let pos = (start_pos + t) as f32;
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f32 / (x.cols as f32));
            let angle = pos * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let x0 = x.get(t, i);
            let x1 = x.get(t, i + half);
            out.set(t, i, x0 * cos_a - x1 * sin_a);
            out.set(t, i + half, x0 * sin_a + x1 * cos_a);
        }
    }
    out
}

/// One composable transformer block with KV-preserving Gated Expert placement
/// (attached to `q_proj`, `o_proj`, and `MLP`, leaving `k_proj`/`v_proj` on the trunk).
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    pub layer_idx: usize,
    pub use_rope: bool,
    pub norm1: Vec<f32>,
    pub norm2: Vec<f32>,
    pub w_q: Tensor2D,
    pub w_k: Tensor2D,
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
    pub fn new_seeded(cfg: &ModelConfig, layer_idx: usize, expert_rank: usize, initial_slots: usize) -> Self {
        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let base_seed = (layer_idx as u64 + 1) * 100;
        Self {
            layer_idx,
            use_rope: cfg.uses_rope(layer_idx),
            norm1: vec![1.0; d],
            norm2: vec![1.0; d],
            w_q: Tensor2D::seeded(d, d, base_seed + 1, 0.05),
            w_k: Tensor2D::seeded(d, d, base_seed + 2, 0.05),
            w_v: Tensor2D::seeded(d, d, base_seed + 3, 0.05),
            w_o: Tensor2D::seeded(d, d, base_seed + 4, 0.05),
            w_gate: Tensor2D::seeded(d, inter, base_seed + 5, 0.05),
            w_up: Tensor2D::seeded(d, inter, base_seed + 6, 0.05),
            w_down: Tensor2D::seeded(inter, d, base_seed + 7, 0.05),
            q_experts: GatedExpertBank::new(d, d, expert_rank, 2, initial_slots),
            o_experts: GatedExpertBank::new(d, d, expert_rank, 2, initial_slots),
            mlp_experts: GatedExpertBank::new(d, d, expert_rank, 2, initial_slots),
        }
    }

    pub fn forward<B: TensorBackend>(
        &mut self,
        backend: &B,
        x: &Tensor2D,
        start_pos: usize,
    ) -> Result<Tensor2D, String> {
        let h = backend.rms_norm(x, &self.norm1, 1e-6)?;

        let q_base = backend.matmul(&h, &self.w_q)?;
        let (q_delta, _) = self.q_experts.forward(backend, &h)?;
        let q_raw = backend.add(&q_base, &q_delta)?;
        let k_raw = backend.matmul(&h, &self.w_k)?;
        let v = backend.matmul(&h, &self.w_v)?;

        let (q, k) = if self.use_rope {
            (
                apply_rope(&q_raw, start_pos, 10_000.0),
                apply_rope(&k_raw, start_pos, 10_000.0),
            )
        } else {
            (q_raw, k_raw)
        };

        let attn = backend.sdpa(&q, &k, &v, Some(0))?;
        let o_base = backend.matmul(&attn, &self.w_o)?;
        let (o_delta, _) = self.o_experts.forward(backend, &attn)?;
        let o = backend.add(&o_base, &o_delta)?;
        let x1 = backend.add(x, &o)?;

        let h2 = backend.rms_norm(&x1, &self.norm2, 1e-6)?;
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
            lm_head,
        }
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

    /// Runs top layers `split_layer..N` + LM head (used for fast micro-waves and
    /// ~40-70ms cached-layer-17 Tier 1 KL anchor checks).
    pub fn forward_top_half<B: TensorBackend>(
        &mut self,
        backend: &B,
        mid_hidden: &Tensor2D,
        start_pos: usize,
    ) -> Result<Tensor2D, String> {
        let mut cur = mid_hidden.clone();
        for block in self.blocks.iter_mut().skip(self.split_layer) {
            cur = block.forward(backend, &cur, start_pos)?;
        }
        let normed = backend.rms_norm(&cur, &self.final_norm, 1e-6)?;
        backend.matmul(&normed, &self.lm_head)
    }

    /// Full forward pass equivalent to `forward_top_half(forward_bottom_half(x))`.
    pub fn forward<B: TensorBackend>(
        &mut self,
        backend: &B,
        hidden: &Tensor2D,
        start_pos: usize,
    ) -> Result<Tensor2D, String> {
        let mid = self.forward_bottom_half(backend, hidden, start_pos)?;
        self.forward_top_half(backend, &mid, start_pos)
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
