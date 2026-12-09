//! Multi-layer top-K GPU LoRA `(A, B)` trainer with frozen-prefix caching, analytical
//! CPO-SimPO + SFT preference gradients, and statistically gated self-improvement cycle
//! (Imperative Shell, `--features rocm`).
//!
//! - Frozen layers `0..(L - K)` run ONCE per trace before the AdamW loop (`forward_frozen_prefix_gpu`),
//!   making each step `L / K`x faster with 100% identical activations.
//! - Layer `L - 1` gradients are 100% exact through `lm_head` + `final_norm`; layers `(L - K)..(L - 1)`
//!   use the direct residual-stream gradient (`∂x_L / ∂LoRA_l = I`).
//! - Promotion requires BOTH `canary_kl <= kl_budget` (checked fast-fail BEFORE Validation eval)
//!   AND Bonferroni-adjusted exact McNemar improvement on `EvalSplit::Validation`.

use std::path::Path;

use crate::backend_rocm::{
    DeviceBuf, GpuLayerKvCache, GpuResidentModel, GpuTopKGradAccum, GpuTopKSeqPool, GpuWorkspace,
    RocmBackend,
};
use crate::engine::cpo_simpo::cpo_simpo_grad_scales;
use crate::engine::lora_grad::{
    adamw_step_clipped, confirmation_baseline_warning, next_cycle_lr, should_confirm_locked_test,
    should_promote_net_gain,
};
use crate::engine::micro_trainer::{run_micro_wave, MicroWaveEvaluator};
use crate::engine::self_improve::{
    first_failed_external_gate, kl_divergence_logits, next_search_scale, MicroWavePolicy,
    WaveScore,
};
use crate::engine::trace_buffer::{TraceBuffer, VerifiedTrace};
use crate::eval::benchmark::EvalSplit;
use crate::eval::mcnemar::{mcnemar_by_task_id_adjusted, McNemarReport, McNemarVerdict};
use crate::model::tokenizer::{format_smollm3_chat, BpeTokenizer};
use crate::shell::eval_runner::rocm_eval::{run_gpu_eval_on_loaded, EvalOptions};
use crate::shell::eval_runner::{load_eval_outcomes, save_eval_outcomes};
use crate::shell::expert_store::save_expert_checkpoint;
use crate::shell::model_loader::GpuQuantMode;
use crate::shell::self_play::rocm_self_play::{collect_train_traces, SelfPlayOptions};
use crate::shell::self_play::{load_traces, save_traces};

const ANCHOR_PROMPT: &str = "Explain in one sentence why the sky appears blue.";

#[derive(Debug, Clone)]
pub struct LoraTrainOptions {
    pub steps: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    pub max_seq_len: usize,
    pub train_layers: usize,
    pub rank: usize,
    pub cpo_beta: f32,
    pub cpo_gamma: f32,
    pub sft_weight: f32,
}

impl Default for LoraTrainOptions {
    fn default() -> Self {
        Self {
            steps: 12,
            lr: 1.2e-4,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
            max_seq_len: 512,
            train_layers: 1,
            rank: 8,
            cpo_beta: 1.0,
            cpo_gamma: 0.5,
            sft_weight: 0.10,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoraTrainReport {
    pub steps_run: usize,
    pub train_layers: usize,
    pub trace_count: usize,
    pub paired_count: usize,
    pub total_answer_tokens: usize,
    pub initial_nll: f32,
    pub final_nll: f32,
    pub initial_margin: f32,
    pub final_margin: f32,
    pub final_grad_norm_a: f32,
    pub final_grad_norm_b: f32,
}

/// One tokenized training example: `(prompt_ids, winning_answer_ids, optional_losing_answer_ids)`.
pub type TokenizedPair = (Vec<u32>, Vec<u32>, Option<Vec<u32>>);

struct CachedSeq {
    full: Vec<u32>,
    prompt_len: usize,
    x_prefix: Vec<f32>,
    d_x_prefix: Option<DeviceBuf>,
}

type PackedPairSpan = (usize, usize, Option<(usize, usize)>);

struct CachedPair {
    win: CachedSeq,
    lose: Option<CachedSeq>,
}

fn clamp_train_layers(model: &GpuResidentModel, requested: usize) -> Result<(usize, usize), String> {
    let total = model.blocks.len();
    if total == 0 {
        return Err("Model has no transformer blocks.".to_string());
    }
    let top_half = (total - total / 2).max(1);
    let k = requested.clamp(1, top_half);
    Ok((k, total - k))
}

fn truncate_seq(prompt: &[u32], answer: &[u32], max_seq_len: usize) -> Option<(Vec<u32>, usize)> {
    if prompt.is_empty() || answer.is_empty() || prompt.len() + 1 > max_seq_len {
        return None;
    }
    let mut full = Vec::with_capacity((prompt.len() + answer.len()).min(max_seq_len));
    full.extend_from_slice(prompt);
    let avail = max_seq_len.saturating_sub(prompt.len());
    full.extend_from_slice(&answer[..answer.len().min(avail)]);
    if full.len() > prompt.len() {
        Some((full, prompt.len()))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_pairs_metrics(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    pairs: &[CachedPair],
    start_layer: usize,
    cached_lm_head: Option<&DeviceBuf>,
    cached_layers: &[crate::backend_rocm::GpuTopKLayerCache],
    caches: &mut [GpuLayerKvCache],
    ws: &mut GpuWorkspace,
    pool: &mut GpuTopKSeqPool,
) -> Result<(f32, f32), String> {
    let mut total_nll = 0.0f64;
    let mut total_toks = 0usize;
    let mut margin_sum = 0.0f64;
    let mut paired = 0usize;

    let mut targets_buf: Vec<u32> = Vec::with_capacity(pool.max_sel_rows);
    let mut meta: Vec<PackedPairSpan> = Vec::new();
    pool.sel_rows = 0;

    let mut flush = |model: &GpuResidentModel,
                     pool: &mut GpuTopKSeqPool,
                     targets_buf: &mut Vec<u32>,
                     meta: &mut Vec<PackedPairSpan>,
                     ws: &mut GpuWorkspace|
     -> Result<(), String> {
        if meta.is_empty() {
            return Ok(());
        }
        let nlls = model.run_packed_lm_head_ce_backward_gpu(
            gpu,
            targets_buf,
            cached_lm_head,
            true,
            false,
            ws,
            pool,
        )?;
        for &(w_off, w_len, l_opt) in meta.iter() {
            let w_nll: f64 = nlls[w_off..w_off + w_len].iter().map(|&v| v as f64).sum();
            total_nll += w_nll;
            total_toks += w_len;
            if let Some((l_off, l_len)) = l_opt {
                let l_nll: f64 = nlls[l_off..l_off + l_len].iter().map(|&v| v as f64).sum();
                let avg_logp_w = -w_nll / (w_len.max(1) as f64);
                let avg_logp_l = -l_nll / (l_len.max(1) as f64);
                margin_sum += avg_logp_w - avg_logp_l;
                paired += 1;
            }
        }
        pool.sel_rows = 0;
        targets_buf.clear();
        meta.clear();
        Ok(())
    };

    for pair in pairs {
        let w_targets = &pair.win.full[pair.win.prompt_len..];
        let l_len = pair
            .lose
            .as_ref()
            .map_or(0, |l| l.full.len().saturating_sub(l.prompt_len));
        let need = w_targets.len() + l_len;
        if pool.sel_rows + need > pool.max_sel_rows && !meta.is_empty() {
            flush(model, pool, &mut targets_buf, &mut meta, ws)?;
        }
        let w_off = model.forward_top_k_append_pool_gpu(
            gpu,
            &pair.win.x_prefix,
            pair.win.d_x_prefix.as_ref(),
            pair.win.full.len() - 1,
            pair.win.prompt_len - 1,
            start_layer,
            cached_layers,
            false,
            caches,
            ws,
            pool,
        )?;
        let vocab = model.config.vocab_size;
        if w_targets.iter().any(|&t| t as usize >= vocab) {
            return Err(format!("Target token out of bounds for vocab={vocab}."));
        }
        targets_buf.extend_from_slice(w_targets);
        let l_opt = if let Some(lose) = &pair.lose {
            let l_targets = &lose.full[lose.prompt_len..];
            let l_off = model.forward_top_k_append_pool_gpu(
                gpu,
                &lose.x_prefix,
                lose.d_x_prefix.as_ref(),
                lose.full.len() - 1,
                lose.prompt_len - 1,
                start_layer,
                cached_layers,
                false,
                caches,
                ws,
                pool,
            )?;
            targets_buf.extend_from_slice(l_targets);
            Some((l_off, l_targets.len()))
        } else {
            None
        };
        meta.push((w_off, w_targets.len(), l_opt));
    }
    flush(model, pool, &mut targets_buf, &mut meta, ws)?;

    let mean_nll = (total_nll / total_toks.max(1) as f64) as f32;
    let mean_margin = if paired > 0 {
        (margin_sum / paired as f64) as f32
    } else {
        0.0
    };
    Ok((mean_nll, mean_margin))
}

type AbPairList = Vec<(Vec<f32>, Vec<f32>)>;
type TopKAbSnapshot = (AbPairList, AbPairList);

/// Runs multi-layer top-K GPU LoRA `(A, B)` AdamW with frozen-prefix caching and analytical
/// CPO-SimPO + SFT preference gradients over tokenized `(prompt, win, optional_lose)` examples.
pub fn train_top_k_lora_pairs(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    raw_pairs: &[TokenizedPair],
    opts: &LoraTrainOptions,
) -> Result<LoraTrainReport, String> {
    if opts.steps == 0 {
        return Err("LoraTrainOptions.steps must be >= 1.".to_string());
    }
    let (num_layers, start_layer) = clamp_train_layers(model, opts.train_layers)?;

    // Validate & truncate sequences BEFORE mutating model slots.
    type TruncSeq = (Vec<u32>, usize);
    let mut valid_raw: Vec<(TruncSeq, Option<TruncSeq>)> = Vec::new();
    let mut max_len = 64usize;
    for (prompt, win, lose_opt) in raw_pairs {
        let Some((w_full, w_plen)) = truncate_seq(prompt, win, opts.max_seq_len) else {
            continue;
        };
        max_len = max_len.max(w_full.len() + 4);
        let lose_trunc = lose_opt
            .as_deref()
            .and_then(|l| truncate_seq(prompt, l, opts.max_seq_len));
        if let Some((ref lf, _)) = lose_trunc {
            max_len = max_len.max(lf.len() + 4);
        }
        valid_raw.push(((w_full, w_plen), lose_trunc));
    }
    if valid_raw.is_empty() {
        return Err("No valid (prompt, answer) sequences within max_seq_len.".to_string());
    }

    // Train the active (last) slot; older slots stay frozen and contribute additively.
    if model.top_half_expert_slots() == 0 {
        model.spawn_zero_init_expert_slot_top_half("self_improve_lora", opts.rank.clamp(1, 64))?;
    }
    let d = model.config.hidden_size;
    let q_dim = model.config.num_attention_heads * model.config.head_dim;
    let rank = model.blocks[start_layer].mlp_experts.rank;
    let o_rank = model.blocks[start_layer].o_experts.rank;
    for block in &model.blocks[start_layer..] {
        if block.mlp_experts.experts.is_empty()
            || block.mlp_experts.masked_slot.is_some()
            || block.o_experts.experts.is_empty()
            || block.o_experts.masked_slot.is_some()
        {
            return Err(format!(
                "Top-K LoRA training needs an unmasked active mlp & o slot at layer {} (mlp={}, o={}).",
                block.layer_idx,
                block.mlp_experts.experts.len(),
                block.o_experts.experts.len()
            ));
        }
        if (block.mlp_experts.experts.len() > 1 || block.o_experts.experts.len() > 1)
            && !(block.mlp_experts.additive && block.o_experts.additive)
        {
            return Err(format!(
                "Multi-slot training at layer {} requires additive banks so the active slot is not routed out.",
                block.layer_idx
            ));
        }
        let m_exp = block.mlp_experts.experts.last().expect("non-empty checked");
        let o_exp = block.o_experts.experts.last().expect("non-empty checked");
        if block.mlp_experts.rank != rank
            || block.mlp_experts.in_dim != d
            || block.mlp_experts.out_dim != d
            || m_exp.a.data.len() != d * rank
            || m_exp.b.data.len() != rank * d
            || block.o_experts.rank != o_rank
            || block.o_experts.in_dim != q_dim
            || block.o_experts.out_dim != d
            || o_exp.a.data.len() != q_dim * o_rank
            || o_exp.b.data.len() != o_rank * d
        {
            return Err(format!(
                "Top-K LoRA shape/rank mismatch at layer {} (expected mlp=[{d}x{rank}x{d}], o=[{q_dim}x{o_rank}x{d}]).",
                block.layer_idx
            ));
        }
    }
    let mut caches = model.new_gpu_kv_caches(max_len)?;
    let mut ws = GpuWorkspace::allocate(&model.config, max_len)?;

    // Precompute frozen-prefix activations `0..start_layer` ONCE per sequence (6x faster for K=6!).
    let t_prefix = std::time::Instant::now();
    let mut pairs: Vec<CachedPair> = Vec::with_capacity(valid_raw.len());
    let mut paired_count = 0usize;
    let mut total_answer_tokens = 0usize;
    for ((w_full, w_plen), lose_opt) in valid_raw {
        total_answer_tokens += w_full.len() - w_plen;
        let (w_prefix, lose) = if let Some((l_full, l_plen)) = lose_opt {
            let shared = w_plen.min(l_plen);
            let (wp, lp) = model.forward_frozen_prefix_pair_gpu(
                gpu,
                &w_full[..w_full.len() - 1],
                &l_full[..l_full.len() - 1],
                shared,
                start_layer,
                &mut caches,
                &mut ws,
            )?;
            paired_count += 1;
            (
                wp,
                Some(CachedSeq {
                    full: l_full,
                    prompt_len: l_plen,
                    x_prefix: lp,
                    d_x_prefix: None,
                }),
            )
        } else {
            let wp = model.forward_frozen_prefix_gpu(
                gpu,
                &w_full[..w_full.len() - 1],
                start_layer,
                &mut caches,
                &mut ws,
            )?;
            (wp, None)
        };
        pairs.push(CachedPair {
            win: CachedSeq {
                full: w_full,
                prompt_len: w_plen,
                x_prefix: w_prefix,
                d_x_prefix: None,
            },
            lose,
        });
    }

    let prefix_secs = t_prefix.elapsed().as_secs_f64();
    let t_cache = std::time::Instant::now();
    // Pre-allocate reusable GPU-resident activation pools & gradient accumulators ONCE
    // (zero per-sequence hipMalloc/hipFree, zero activation D2H/H2D copies!).
    // Size packed token pool to batch many sequences into a SINGLE lm_head + top-K backward pass
    // (cuts backward weight reads & rocBLAS launches by up to 33x while preserving exact SFT/CPO math).
    let max_pair_sel_rows = pairs
        .iter()
        .map(|p| {
            let w_sel = p.win.full.len().saturating_sub(p.win.prompt_len);
            let l_sel = p
                .lose
                .as_ref()
                .map_or(0, |l| l.full.len().saturating_sub(l.prompt_len));
            w_sel.saturating_add(l_sel)
        })
        .max()
        .unwrap_or(1)
        .max(1);
    let total_all_sel_rows: usize = pairs
        .iter()
        .map(|p| {
            let w_sel = p.win.full.len().saturating_sub(p.win.prompt_len);
            let l_sel = p
                .lose
                .as_ref()
                .map_or(0, |l| l.full.len().saturating_sub(l.prompt_len));
            w_sel.saturating_add(l_sel)
        })
        .fold(0usize, |acc, v| acc.saturating_add(v));
    let inter = model.config.intermediate_size;
    let bytes_per_packed_row = num_layers
        .saturating_mul((2 * d + q_dim + 2 * inter) * 4)
        .saturating_add((4 * d + 2 * rank.max(o_rank).max(1) + 1) * 4)
        .max(1);
    gpu.release_scratch();
    let free_before_pool = crate::backend_rocm::rocm_device_info()
        .map_or(0, |info| info.free_vram_bytes);
    let vram_pack_cap = free_before_pool
        .saturating_sub(768 * 1024 * 1024)
        / bytes_per_packed_row;
    let pack_cap = total_all_sel_rows
        .min(2048)
        .min(vram_pack_cap.max(max_pair_sel_rows))
        .max(max_pair_sel_rows)
        .max(1);
    let mut pool_w = GpuTopKSeqPool::allocate(&model.config, num_layers, pack_cap)?;
    let mut grad_accum =
        GpuTopKGradAccum::allocate(&model.config, num_layers, pack_cap, rank, o_rank)?;

    // Pre-dequantize Q4 lm_head ONCE when VRAM headroom allows (eliminates ~500MB dequant/trace).
    let lm_head_bytes = model
        .config
        .vocab_size
        .saturating_mul(d)
        .saturating_mul(2);
    let free_vram = crate::backend_rocm::rocm_device_info()
        .map_or(0, |info| info.free_vram_bytes);
    let cached_lm_head = if free_vram >= lm_head_bytes.saturating_add(512 * 1024 * 1024) {
        model.cache_lm_head_bf16_gpu().ok().flatten()
    } else {
        None
    };
    let layer_cache_bytes = num_layers
        .saturating_mul(
            model
                .config
                .intermediate_size
                .saturating_mul(d)
                .saturating_mul(6)
                .saturating_add(d.saturating_mul(d).saturating_mul(6)),
        );
    let free_after_lm = crate::backend_rocm::rocm_device_info()
        .map_or(0, |info| info.free_vram_bytes);
    let cached_layers = if free_after_lm >= layer_cache_bytes.saturating_add(512 * 1024 * 1024) {
        match model.cache_top_k_layer_bf16_gpu(start_layer) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[lora-train] warning: top-K BF16 VRAM cache skipped ({e}); falling back to on-the-fly Q4 dequant.");
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };

    // Pin frozen-prefix activations in VRAM once when headroom allows
    // (eliminates per-sequence synchronous H2D copies on every step!).
    let seq_cache_bytes: usize = pairs
        .iter()
        .map(|p| {
            let w_b = p.win.x_prefix.len().saturating_mul(4);
            let l_b = p.lose.as_ref().map_or(0, |l| l.x_prefix.len().saturating_mul(4));
            w_b.saturating_add(l_b)
        })
        .fold(0usize, |acc, b| acc.saturating_add(b));
    let free_after_layers = crate::backend_rocm::rocm_device_info()
        .map_or(0, |info| info.free_vram_bytes);
    if free_after_layers >= seq_cache_bytes.saturating_add(512 * 1024 * 1024) {
        for pair in &mut pairs {
            match DeviceBuf::from_f32_slice(&pair.win.x_prefix) {
                Ok(b) => pair.win.d_x_prefix = Some(b),
                Err(_) => break,
            }
            if let Some(lose) = pair.lose.as_mut() {
                match DeviceBuf::from_f32_slice(&lose.x_prefix) {
                    Ok(b) => lose.d_x_prefix = Some(b),
                    Err(_) => break,
                }
            }
        }
    }

    let mut ma_all = vec![vec![0.0f32; d * rank]; num_layers];
    let mut va_all = vec![vec![0.0f32; d * rank]; num_layers];
    let mut mb_all = vec![vec![0.0f32; rank * d]; num_layers];
    let mut vb_all = vec![vec![0.0f32; rank * d]; num_layers];
    let mut ma_o_all = vec![vec![0.0f32; q_dim * o_rank]; num_layers];
    let mut va_o_all = vec![vec![0.0f32; q_dim * o_rank]; num_layers];
    let mut mb_o_all = vec![vec![0.0f32; o_rank * d]; num_layers];
    let mut vb_o_all = vec![vec![0.0f32; o_rank * d]; num_layers];

    let mut grad_a_all = vec![vec![0.0f32; d * rank]; num_layers];
    let mut grad_b_all = vec![vec![0.0f32; rank * d]; num_layers];
    let mut grad_a_o_all = vec![vec![0.0f32; q_dim * o_rank]; num_layers];
    let mut grad_b_o_all = vec![vec![0.0f32; o_rank * d]; num_layers];

    let cache_secs = t_cache.elapsed().as_secs_f64();
    let t_train = std::time::Instant::now();
    let mut initial_nll = 0.0f32;
    let mut initial_margin = 0.0f32;
    let mut final_grad_norm_a = 0.0f32;
    let mut final_grad_norm_b = 0.0f32;

    let mut fwd_secs = 0.0f64;
    let mut lm_ce_secs = 0.0f64;
    let mut bwd_secs = 0.0f64;
    let mut flushes = 0usize;

    for step in 1..=opts.steps {
        let ab_cur = model
            .snapshot_top_k_mlp_slots_ab(num_layers)
            .ok_or_else(|| "Failed snapshotting top-K MLP LoRA weights.".to_string())?;
        let ab_o_cur = model
            .snapshot_top_k_o_slots_ab(num_layers)
            .ok_or_else(|| "Failed snapshotting top-K O-proj LoRA weights.".to_string())?;
        grad_accum.begin_step(&ab_cur, &ab_o_cur)?;

        let mut step1_nll_sum = 0.0f64;
        let mut step1_toks = 0usize;
        let mut step1_margin_sum = 0.0f64;
        let mut step1_paired = 0usize;

        let mut packed_targets: Vec<u32> = Vec::with_capacity(pack_cap);
        let mut packed_scales: Vec<f32> = Vec::with_capacity(pack_cap);
        let mut pack_meta: Vec<PackedPairSpan> = Vec::new();
        let mut pack_has_paired = false;
        pool_w.sel_rows = 0;

        let mut flush_pack = |model: &GpuResidentModel,
                              pool_w: &mut GpuTopKSeqPool,
                              packed_targets: &mut Vec<u32>,
                              packed_scales: &mut Vec<f32>,
                              pack_meta: &mut Vec<PackedPairSpan>,
                              pack_has_paired: &mut bool,
                              ws: &mut GpuWorkspace,
                              grad_accum: &mut GpuTopKGradAccum|
         -> Result<(), String> {
            if pack_meta.is_empty() {
                return Ok(());
            }
            let t_lm = std::time::Instant::now();
            let need_nll = step == 1 || *pack_has_paired;
            let nlls = model.run_packed_lm_head_ce_backward_gpu(
                gpu,
                packed_targets,
                cached_lm_head.as_ref(),
                need_nll,
                true,
                ws,
                pool_w,
            )?;
            lm_ce_secs += t_lm.elapsed().as_secs_f64();
            packed_scales.clear();
            packed_scales.resize(pool_w.sel_rows, 0.0);
            for &(w_off, w_len, l_opt) in pack_meta.iter() {
                if let Some((l_off, l_len)) = l_opt {
                    let w_nll_sum: f64 = nlls[w_off..w_off + w_len].iter().map(|&v| v as f64).sum();
                    let l_nll_sum: f64 = nlls[l_off..l_off + l_len].iter().map(|&v| v as f64).sum();
                    if step == 1 {
                        step1_nll_sum += w_nll_sum;
                        step1_toks += w_len;
                        let avg_logp_w = -w_nll_sum / (w_len.max(1) as f64);
                        let avg_logp_l = -l_nll_sum / (l_len.max(1) as f64);
                        step1_margin_sum += avg_logp_w - avg_logp_l;
                        step1_paired += 1;
                    }
                    let (_cpo_loss, scale_w, scale_l) = cpo_simpo_grad_scales(
                        -(w_nll_sum as f32),
                        w_len,
                        -(l_nll_sum as f32),
                        l_len,
                        opts.cpo_beta,
                        opts.cpo_gamma,
                        opts.sft_weight,
                    );
                    packed_scales[w_off..w_off + w_len].fill(scale_w);
                    packed_scales[l_off..l_off + l_len].fill(scale_l);
                } else {
                    if step == 1 {
                        let w_nll_sum: f64 =
                            nlls[w_off..w_off + w_len].iter().map(|&v| v as f64).sum();
                        step1_nll_sum += w_nll_sum;
                        step1_toks += w_len;
                    }
                    let scale_w = opts.sft_weight / (w_len.max(1) as f32);
                    packed_scales[w_off..w_off + w_len].fill(scale_w);
                }
            }
            let t_bwd = std::time::Instant::now();
            model.backprop_top_k_pooled_rows_gpu(
                gpu,
                start_layer,
                pool_w,
                &cached_layers,
                Some(packed_scales),
                0.0,
                grad_accum,
            )?;
            bwd_secs += t_bwd.elapsed().as_secs_f64();
            flushes += 1;
            pool_w.sel_rows = 0;
            packed_targets.clear();
            pack_meta.clear();
            *pack_has_paired = false;
            Ok(())
        };

        for pair in &pairs {
            let w_targets = &pair.win.full[pair.win.prompt_len..];
            let l_len = pair
                .lose
                .as_ref()
                .map_or(0, |l| l.full.len().saturating_sub(l.prompt_len));
            if pool_w.sel_rows + w_targets.len() + l_len > pool_w.max_sel_rows
                && !pack_meta.is_empty()
            {
                flush_pack(
                    model,
                    &mut pool_w,
                    &mut packed_targets,
                    &mut packed_scales,
                    &mut pack_meta,
                    &mut pack_has_paired,
                    &mut ws,
                    &mut grad_accum,
                )?;
            }
            let t_f = std::time::Instant::now();
            let w_off = model.forward_top_k_append_pool_gpu(
                gpu,
                &pair.win.x_prefix,
                pair.win.d_x_prefix.as_ref(),
                pair.win.full.len() - 1,
                pair.win.prompt_len - 1,
                start_layer,
                &cached_layers,
                true,
                &mut caches,
                &mut ws,
                &mut pool_w,
            )?;
            packed_targets.extend_from_slice(w_targets);
            let l_opt = if let Some(lose) = &pair.lose {
                let l_targets = &lose.full[lose.prompt_len..];
                let l_off = model.forward_top_k_append_pool_gpu(
                    gpu,
                    &lose.x_prefix,
                    lose.d_x_prefix.as_ref(),
                    lose.full.len() - 1,
                    lose.prompt_len - 1,
                    start_layer,
                    &cached_layers,
                    true,
                    &mut caches,
                    &mut ws,
                    &mut pool_w,
                )?;
                packed_targets.extend_from_slice(l_targets);
                pack_has_paired = true;
                Some((l_off, l_targets.len()))
            } else {
                None
            };
            fwd_secs += t_f.elapsed().as_secs_f64();
            pack_meta.push((w_off, w_targets.len(), l_opt));
        }
        flush_pack(
            model,
            &mut pool_w,
            &mut packed_targets,
            &mut packed_scales,
            &mut pack_meta,
            &mut pack_has_paired,
            &mut ws,
            &mut grad_accum,
        )?;
        if step == 1 {
            initial_nll = (step1_nll_sum / step1_toks.max(1) as f64) as f32;
            initial_margin = if step1_paired > 0 {
                (step1_margin_sum / step1_paired as f64) as f32
            } else {
                0.0
            };
        }
        grad_accum.download_grads(
            &mut grad_a_all,
            &mut grad_b_all,
            &mut grad_a_o_all,
            &mut grad_b_o_all,
        )?;

        // Average across traces (scale_w/scale_l already normalize by per-trace answer token count).
        let inv_n = 1.0 / (pairs.len().max(1) as f32);
        let mut norm_a_sq = 0.0f64;
        let mut norm_b_sq = 0.0f64;
        for li in 0..num_layers {
            for g in &mut grad_a_all[li] {
                *g *= inv_n;
            }
            for g in &mut grad_b_all[li] {
                *g *= inv_n;
            }
            for g in &mut grad_a_o_all[li] {
                *g *= inv_n;
            }
            for g in &mut grad_b_o_all[li] {
                *g *= inv_n;
            }
            let block = &mut model.blocks[start_layer + li];
            let exp = block
                .mlp_experts
                .experts
                .last_mut()
                .ok_or_else(|| format!("Layer {} missing active mlp_experts slot.", block.layer_idx))?;
            let na = adamw_step_clipped(
                &mut exp.a.data,
                &grad_a_all[li],
                &mut ma_all[li],
                &mut va_all[li],
                step as u32,
                opts.lr,
                opts.weight_decay,
                opts.max_grad_norm,
            );
            let nb = adamw_step_clipped(
                &mut exp.b.data,
                &grad_b_all[li],
                &mut mb_all[li],
                &mut vb_all[li],
                step as u32,
                opts.lr,
                opts.weight_decay,
                opts.max_grad_norm,
            );
            norm_a_sq += (na as f64) * (na as f64);
            norm_b_sq += (nb as f64) * (nb as f64);
            block.mlp_experts.bump_revision();
            block.gpu_experts.mlp = None;

            let o_exp = block
                .o_experts
                .experts
                .last_mut()
                .ok_or_else(|| format!("Layer {} missing active o_experts slot.", block.layer_idx))?;
            let na_o = adamw_step_clipped(
                &mut o_exp.a.data,
                &grad_a_o_all[li],
                &mut ma_o_all[li],
                &mut va_o_all[li],
                step as u32,
                opts.lr,
                opts.weight_decay,
                opts.max_grad_norm,
            );
            let nb_o = adamw_step_clipped(
                &mut o_exp.b.data,
                &grad_b_o_all[li],
                &mut mb_o_all[li],
                &mut vb_o_all[li],
                step as u32,
                opts.lr,
                opts.weight_decay,
                opts.max_grad_norm,
            );
            norm_a_sq += (na_o as f64) * (na_o as f64);
            norm_b_sq += (nb_o as f64) * (nb_o as f64);
            block.o_experts.bump_revision();
            block.gpu_experts.o = None;
        }
        final_grad_norm_a = norm_a_sq.sqrt() as f32;
        final_grad_norm_b = norm_b_sq.sqrt() as f32;
    }

    let train_secs = t_train.elapsed().as_secs_f64();
    let t_eval = std::time::Instant::now();
    drop(grad_accum);
    let (final_nll, final_margin) = evaluate_pairs_metrics(
        model,
        gpu,
        &pairs,
        start_layer,
        cached_lm_head.as_ref(),
        &cached_layers,
        &mut caches,
        &mut ws,
        &mut pool_w,
    )?;
    drop(pool_w);
    drop(cached_layers);
    drop(cached_lm_head);
    gpu.release_scratch();
    let eval_secs = t_eval.elapsed().as_secs_f64();
    eprintln!(
        "[lora-train] pairs={} toks={} pack={} flushes={} steps={} layers={} | prefix={:.2}s cache={:.2}s train={:.2}s ({:.2}s/step; fwd={:.2}s lm_ce={:.2}s bwd={:.2}s) final_eval={:.2}s",
        pairs.len(),
        total_all_sel_rows,
        pack_cap,
        flushes,
        opts.steps,
        num_layers,
        prefix_secs,
        cache_secs,
        train_secs,
        train_secs / (opts.steps.max(1) as f64),
        fwd_secs,
        lm_ce_secs,
        bwd_secs,
        eval_secs
    );
    Ok(LoraTrainReport {
        steps_run: opts.steps,
        train_layers: num_layers,
        trace_count: pairs.len(),
        paired_count,
        total_answer_tokens,
        initial_nll,
        final_nll,
        initial_margin,
        final_margin,
        final_grad_norm_a,
        final_grad_norm_b,
    })
}

/// Backward-compatible single-layer SFT wrapper over `(prompt_ids, answer_ids)` pairs.
pub fn train_final_layer_lora_token_sequences(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    sequences: &[(Vec<u32>, Vec<u32>)],
    opts: &LoraTrainOptions,
) -> Result<LoraTrainReport, String> {
    let pairs: Vec<TokenizedPair> = sequences
        .iter()
        .map(|(p, a)| (p.clone(), a.clone(), None))
        .collect();
    let mut single_opts = opts.clone();
    single_opts.train_layers = 1;
    train_top_k_lora_pairs(model, gpu, &pairs, &single_opts)
}

/// Tokenizes verified self-play traces (preserving optional `losing_reply` for CPO-SimPO)
/// and trains top-K GPU LoRA `(A, B)`.
pub fn train_final_layer_lora_traces(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    tok: &BpeTokenizer,
    traces: &[VerifiedTrace],
    opts: &LoraTrainOptions,
) -> Result<LoraTrainReport, String> {
    let eos_id = tok
        .token_to_id("<|im_end|>")
        .unwrap_or(model.config.eos_token_id);
    let pairs: Vec<TokenizedPair> = traces
        .iter()
        .map(|t| {
            let mut win_ids = tok.encode(&t.winning_reply);
            if !win_ids.is_empty() && win_ids.last().copied() != Some(eos_id) {
                win_ids.push(eos_id);
            }
            (
                tok.encode(&t.prompt),
                win_ids,
                t.losing_reply.as_deref().map(|l| tok.encode(l)),
            )
        })
        .collect();
    train_top_k_lora_pairs(model, gpu, &pairs, opts)
}

#[derive(Debug, Clone)]
pub struct SelfImproveCycleOptions {
    pub quant: GpuQuantMode,
    pub self_play: SelfPlayOptions,
    pub lora: LoraTrainOptions,
    pub eval_math: usize,
    pub eval_reasoning: usize,
    pub eval_pairs: usize,
    pub eval_code: usize,
    pub eval_polyglot: usize,
    pub eval_repo: usize,
    pub eval_context: usize,
    pub eval_anvil: usize,
    pub suite_path: Option<std::path::PathBuf>,
    pub eval_max_tokens: usize,
    pub alpha: f64,
    pub num_comparisons: usize,
    pub kl_budget: f32,
    pub max_replay_traces: usize,
    /// Optional absolute floor for the candidate's pure no-PLD single-stream tok/s.
    /// `None` keeps the historical accuracy/KL-only gate and skips the speed probe.
    pub min_tps: Option<f64>,
    /// Optional inner-loop hill-climbing promotion threshold (`improve - regress >= N` within
    /// `kl_budget`), intended for multi-cycle accumulation followed by outer McNemar + LockedTest
    /// verification. `None` (default) enforces exact Bonferroni-adjusted McNemar per cycle.
    pub promote_min_net_gain: Option<usize>,
    /// When `Some`, a dev-gate pass is confirmed on LockedTest against this baseline TSV
    /// before the checkpoint is persisted; a failed confirmation rolls back.
    pub confirm_baseline: Option<std::path::PathBuf>,
    /// Initial Rademacher radius for `--search-waves` accuracy search.
    pub search_scale: f32,
    /// Mandatory external regression gates: `(suite.jsonl, baseline outcomes.tsv)` pairs.
    /// A candidate is promoted only when every suite has `improvements >= regressions`
    /// against its fixed baseline, so internal gains cannot be bought with external loss.
    pub external_gates: Vec<(std::path::PathBuf, std::path::PathBuf)>,
}

impl Default for SelfImproveCycleOptions {
    fn default() -> Self {
        Self {
            quant: GpuQuantMode::Q4,
            self_play: SelfPlayOptions::default(),
            lora: LoraTrainOptions::default(),
            eval_math: 40,
            eval_reasoning: 30,
            eval_pairs: 30,
            eval_code: 25,
            eval_polyglot: 36,
            eval_repo: 6,
            eval_context: 24,
            eval_anvil: 68,
            suite_path: None,
            eval_max_tokens: 256,
            alpha: 0.05,
            num_comparisons: 1,
            kl_budget: 0.05,
            max_replay_traces: 128,
            min_tps: None,
            promote_min_net_gain: None,
            confirm_baseline: None,
            search_scale: 0.01,
            external_gates: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SelfImproveCycleReport {
    pub traces_collected: usize,
    pub train_report: Option<LoraTrainReport>,
    pub canary_kl: f32,
    pub mcnemar: Option<McNemarReport>,
    pub confirmation: Option<McNemarReport>,
    pub promoted: bool,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct ContinuousImproveReport {
    pub cycles_run: usize,
    pub promotions: usize,
    pub final_lr: f32,
    pub replay_traces: usize,
    pub last_cycle: SelfImproveCycleReport,
}

fn anchor_logits_gpu(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    tok: &BpeTokenizer,
) -> Result<Vec<f32>, String> {
    let ids = tok.encode(&format_smollm3_chat(None, ANCHOR_PROMPT, false));
    let mut caches = model.new_gpu_kv_caches(ids.len() + 8)?;
    let mut ws = GpuWorkspace::allocate(&model.config, ids.len() + 8)?;
    model.forward_last_logits_gpu(gpu, &ids, 0, &mut caches, &mut ws)
}

/// Captures the true immutable Wave-0 anchor logits even if `model` already has loaded experts.
fn wave0_anchor_logits_gpu(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    tok: &BpeTokenizer,
) -> Result<Vec<f32>, String> {
    if !model.has_any_nonzero_experts() {
        return anchor_logits_gpu(model, gpu, tok);
    }
    let saved = model.export_top_half_expert_banks(0, 0);
    model.reset_top_half_experts_to_zero();
    let res = anchor_logits_gpu(model, gpu, tok);
    let restore = model.restore_top_half_expert_banks(&saved);
    restore?;
    res
}

/// Returns true when the candidate meets the optional pure no-PLD single-stream throughput floor.
///
/// `None` disables the gate; a non-finite or below-floor candidate fails it.
pub fn should_promote_speed(candidate_tps: f64, min_tps: Option<f64>) -> bool {
    match min_tps {
        None => true,
        Some(floor) => candidate_tps.is_finite() && candidate_tps >= floor,
    }
}

/// Builds eval options for a split, sharing the configured task counts.
fn eval_options_for_split(opts: &SelfImproveCycleOptions, split: EvalSplit) -> EvalOptions {
    EvalOptions {
        quant: opts.quant,
        experts_path: None,
        suite_path: opts.suite_path.clone(),
        split,
        think: opts.self_play.think,
        math_count: opts.eval_math,
        nl_math_count: 0,
        refactor_count: 0,
        test_author_count: 0,
        repo_patch_count: 0,
        long_doc_count: 0,
        schema_count: 0,
        reasoning_count: opts.eval_reasoning,
        pair_count: opts.eval_pairs,
        code_count: opts.eval_code,
        polyglot_count: opts.eval_polyglot,
        repo_count: opts.eval_repo,
        repo_proc_count: 0,
        context_count: opts.eval_context,
        anvil_count: opts.eval_anvil,
        repair_turns: 0,
        max_anvil_prompt_chars: None,
        max_tokens: opts.eval_max_tokens,
        skip_probes: !matches!(split, EvalSplit::Validation) || opts.min_tps.is_none(),
    }
}

/// Evaluates the current model on every external gate suite and compares it with the fixed
/// baseline outcomes, returning `(suite, improvements, regressions)` per gate.
fn external_gate_counts(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    tok: &BpeTokenizer,
    opts: &SelfImproveCycleOptions,
) -> Result<Vec<(String, usize, usize)>, String> {
    let mut out = Vec::with_capacity(opts.external_gates.len());
    for (suite, baseline) in &opts.external_gates {
        let mut eval_opts = eval_options_for_split(opts, EvalSplit::Validation);
        eval_opts.suite_path = Some(suite.clone());
        eval_opts.math_count = 0;
        eval_opts.reasoning_count = 0;
        eval_opts.pair_count = 0;
        eval_opts.code_count = 0;
        eval_opts.polyglot_count = 0;
        eval_opts.repo_count = 0;
        eval_opts.repo_proc_count = 0;
        eval_opts.context_count = 0;
        eval_opts.anvil_count = 0;
        let cand = run_gpu_eval_on_loaded(model, gpu, tok, &eval_opts)?;
        let base = load_eval_outcomes(baseline)?;
        let mc = mcnemar_by_task_id_adjusted(&base, &cand.outcomes, opts.alpha, 1)?;
        if mc.counts.improvements + mc.counts.regressions == 0 {
            return Err(format!(
                "external gate '{}' compared no tasks against {}",
                suite.display(),
                baseline.display()
            ));
        }
        out.push((
            suite.display().to_string(),
            mc.counts.improvements,
            mc.counts.regressions,
        ));
    }
    Ok(out)
}

/// Evaluates the candidate on LockedTest and compares it with the fixed confirmation baseline.
fn confirm_on_locked_test(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    tok: &BpeTokenizer,
    opts: &SelfImproveCycleOptions,
    baseline: &[(String, bool)],
    comparisons: usize,
) -> Result<McNemarReport, String> {
    if baseline.is_empty() {
        return Err("LockedTest confirmation baseline is empty; refusing to confirm.".to_string());
    }
    if let Some(w) = confirmation_baseline_warning(baseline.len()) {
        eprintln!("[self-improve] warning: {w}");
    }
    let eval = run_gpu_eval_on_loaded(
        model,
        gpu,
        tok,
        &eval_options_for_split(opts, EvalSplit::LockedTest),
    )?;
    if eval.outcomes.len() != baseline.len() {
        eprintln!(
            "[self-improve] warning: LockedTest confirmation ran {} tasks against a {}-task baseline; only shared ids are compared.",
            eval.outcomes.len(),
            baseline.len()
        );
    }
    mcnemar_by_task_id_adjusted(baseline, &eval.outcomes, opts.alpha, comparisons)
}

/// Runs a complete, statistically gated self-improvement cycle:
/// 1. Baseline `Validation` outcomes (loaded from `baseline_tsv` or evaluated live).
/// 2. Verified `Train` traces (loaded from `load_traces_path` or collected live via self-play).
/// 3. Multi-layer top-K GPU LoRA `(A, B)` AdamW with frozen-prefix caching + CPO-SimPO.
/// 4. Fast-fail Wave-0 anchor KL check (`< 0.3s`) BEFORE `Validation` eval.
/// 5. `Validation` evaluation + Bonferroni-adjusted exact McNemar gate.
/// 6. Atomic persistence to `experts_path` on accept, or exact multi-layer `(A, B)` rollback on reject/error.
#[allow(clippy::too_many_arguments)]
pub fn run_self_improve_cycle(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    tok: &BpeTokenizer,
    opts: &SelfImproveCycleOptions,
    baseline_tsv: Option<&Path>,
    load_traces_path: Option<&Path>,
    save_traces_path: Option<&Path>,
    save_candidate_tsv: Option<&Path>,
    experts_path: Option<&Path>,
    save_candidate_experts: Option<&Path>,
) -> Result<SelfImproveCycleReport, String> {
    let val_eval_opts = EvalOptions {
        quant: opts.quant,
        experts_path: None,
        suite_path: opts.suite_path.clone(),
        split: EvalSplit::Validation,
        think: opts.self_play.think,
        math_count: opts.eval_math,
        nl_math_count: 0,
        refactor_count: 0,
        test_author_count: 0,
        repo_patch_count: 0,
        long_doc_count: 0,
        schema_count: 0,
        reasoning_count: opts.eval_reasoning,
        pair_count: opts.eval_pairs,
        code_count: opts.eval_code,
        polyglot_count: opts.eval_polyglot,
        repo_count: opts.eval_repo,
        repo_proc_count: 0,
        context_count: opts.eval_context,
        anvil_count: opts.eval_anvil,
        repair_turns: 0,
        max_anvil_prompt_chars: None,
        max_tokens: opts.eval_max_tokens,
        skip_probes: opts.min_tps.is_none(),
    };

    let baseline_outcomes = if let Some(path) = baseline_tsv {
        load_eval_outcomes(path)?
    } else {
        run_gpu_eval_on_loaded(model, gpu, tok, &val_eval_opts)?.outcomes
    };
    let confirm_baseline = match opts.confirm_baseline.as_deref() {
        Some(path) => Some(load_eval_outcomes(path)?),
        None => None,
    };

    let wave0_anchor = wave0_anchor_logits_gpu(model, gpu, tok)?;

    let traces: TraceBuffer = if let Some(lp) = load_traces_path {
        load_traces(lp)?
    } else {
        let collected = collect_train_traces(model, gpu, tok, &opts.self_play)?;
        if let Some(p) = save_traces_path {
            save_traces(p, &collected)?;
        }
        collected
    };
    if traces.is_empty() {
        return Ok(SelfImproveCycleReport {
            traces_collected: 0,
            train_report: None,
            canary_kl: 0.0,
            mcnemar: None,
            promoted: false,
            confirmation: None,
            reason: "No verified Train traces available; weights unchanged.".to_string(),
        });
    }

    let (num_layers, _) = clamp_train_layers(model, opts.lora.train_layers)?;
    let prev_slots = model.top_half_expert_slots();
    if prev_slots == 0 {
        model.spawn_zero_init_expert_slot_top_half("self_improve_lora", opts.lora.rank.clamp(1, 64))?;
    }
    let snapshot_ab = match (
        model.snapshot_top_k_mlp_slots_ab(num_layers),
        model.snapshot_top_k_o_slots_ab(num_layers),
    ) {
        (Some(m), Some(o)) => (m, o),
        _ => {
            if prev_slots == 0 {
                model.trim_top_half_expert_slots(0);
            }
            return Err(
                "Failed to snapshot top-K LoRA weights.\nWhy: expected an initialized expert slot in the top-K layers.\nFix: retry with a valid model or '--train-layers 1..=N'."
                    .to_string(),
            );
        }
    };

    let rollback = |m: &mut GpuResidentModel, snap: &TopKAbSnapshot| -> Result<(), String> {
        if prev_slots == 0 {
            m.trim_top_half_expert_slots(0);
            Ok(())
        } else {
            m.restore_top_k_mlp_and_o_slots_ab(num_layers, &snap.0, &snap.1)
        }
    };

    let cycle_res = (|| -> Result<SelfImproveCycleReport, String> {
        let train_report =
            train_final_layer_lora_traces(model, gpu, tok, traces.traces(), &opts.lora)?;
        if let Some(p) = save_candidate_experts {
            // Persist the trained (possibly rejected) delta for weight-space fusion experiments.
            let ckpt = model.export_top_half_expert_banks(0, 0);
            save_expert_checkpoint(p, &ckpt)?;
        }

        // Fast-fail KL gate BEFORE running expensive Validation evaluation.
        let post_anchor = anchor_logits_gpu(model, gpu, tok)?;
        let canary_kl = kl_divergence_logits(&wave0_anchor, &post_anchor)?;
        if canary_kl > opts.kl_budget {
            rollback(model, &snapshot_ab)?;
            return Ok(SelfImproveCycleReport {
                traces_collected: traces.len(),
                train_report: Some(train_report),
                canary_kl,
                mcnemar: None,
                promoted: false,
                confirmation: None,
                reason: format!(
                    "Fast-fail rolled back before Validation: canary KL {:.6} exceeded budget {:.6}.",
                    canary_kl, opts.kl_budget
                ),
            });
        }

        let cand_eval = run_gpu_eval_on_loaded(model, gpu, tok, &val_eval_opts)?;
        if baseline_outcomes.len() != cand_eval.outcomes.len() {
            eprintln!(
                "[self-improve] note: baseline has {} tasks, candidate eval has {} tasks (McNemar aligns on common task IDs).",
                baseline_outcomes.len(),
                cand_eval.outcomes.len()
            );
        }
        if let Some(p) = save_candidate_tsv {
            save_eval_outcomes(p, &cand_eval.outcomes)?;
        }

        let mc = mcnemar_by_task_id_adjusted(
            &baseline_outcomes,
            &cand_eval.outcomes,
            opts.alpha,
            opts.num_comparisons.max(1),
        )?;

        if !should_promote_speed(cand_eval.scorecard.pure_no_pld_tok_per_sec, opts.min_tps) {
            rollback(model, &snapshot_ab)?;
            let floor = opts.min_tps.unwrap_or(0.0);
            return Ok(SelfImproveCycleReport {
                traces_collected: traces.len(),
                train_report: Some(train_report),
                canary_kl,
                mcnemar: Some(mc),
                promoted: false,
                confirmation: None,
                reason: format!(
                    "Rolled back: pure no-PLD {:.2} tok/s below floor {:.2} tok/s.",
                    cand_eval.scorecard.pure_no_pld_tok_per_sec, floor
                ),
            });
        }

        let net_gain_ok = should_promote_net_gain(
            mc.counts.improvements,
            mc.counts.regressions,
            mc.verdict == McNemarVerdict::SignificantRegression,
            opts.promote_min_net_gain,
        );
        if mc.verdict == McNemarVerdict::SignificantImprovement || net_gain_ok {
            let confirmation = if let Some(base) = confirm_baseline.as_deref() {
                let cmc = confirm_on_locked_test(
                    model,
                    gpu,
                    tok,
                    opts,
                    base,
                    opts.num_comparisons.max(1),
                )?;
                if !should_confirm_locked_test(
                    cmc.counts.improvements,
                    cmc.counts.regressions,
                    cmc.verdict == McNemarVerdict::SignificantRegression,
                    cmc.verdict == McNemarVerdict::SignificantImprovement,
                ) {
                    rollback(model, &snapshot_ab)?;
                    return Ok(SelfImproveCycleReport {
                        traces_collected: traces.len(),
                        train_report: Some(train_report),
                        canary_kl,
                        mcnemar: Some(mc),
                        confirmation: Some(cmc),
                        promoted: false,
                        reason: format!(
                            "Rolled back: dev gate passed but LockedTest confirmation {} (improve={}, regress={}, p_one={:.4}).",
                            cmc.verdict.as_str(),
                            cmc.counts.improvements,
                            cmc.counts.regressions,
                            cmc.p_one_sided_improve
                        ),
                    });
                }
                Some(cmc)
            } else {
                None
            };
            // Mandatory external-regression gate: never trade public capability for internal tasks.
            let gates = external_gate_counts(model, gpu, tok, opts)?;
            if let Some((suite, imp, reg)) = first_failed_external_gate(&gates) {
                if let Some(p) = experts_path {
                    let ckpt = model.export_top_half_expert_banks(1, 1);
                    save_expert_checkpoint(p, &ckpt)?;
                }
                rollback(model, &snapshot_ab)?;
                return Ok(SelfImproveCycleReport {
                    traces_collected: traces.len(),
                    train_report: Some(train_report),
                    canary_kl,
                    mcnemar: Some(mc),
                    confirmation,
                    promoted: false,
                    reason: format!(
                        "Rolled back: external gate '{suite}' lost ground ({reg} regressions vs {imp} improvements); internal gains cannot buy external capability."
                    ),
                });
            }
            if let Some(p) = experts_path {
                let ckpt = model.export_top_half_expert_banks(1, 1);
                save_expert_checkpoint(p, &ckpt)?;
            }
            let reason = if mc.verdict == McNemarVerdict::SignificantImprovement {
                "Promoted: Validation McNemar significant improvement within Wave-0 KL budget."
                    .to_string()
            } else {
                format!(
                    "Promoted (net-gain gate): improve={}, regress={}, net=+{}, p_one={:.4} within Wave-0 KL budget.",
                    mc.counts.improvements,
                    mc.counts.regressions,
                    mc.counts.improvements.saturating_sub(mc.counts.regressions),
                    mc.p_one_sided_improve
                )
            };
            Ok(SelfImproveCycleReport {
                traces_collected: traces.len(),
                train_report: Some(train_report),
                canary_kl,
                mcnemar: Some(mc),
                confirmation,
                promoted: true,
                reason,
            })
        } else {
            rollback(model, &snapshot_ab)?;
            let gate_note = match opts.promote_min_net_gain {
                Some(n) => format!("; net-gain gate requires net>=+{n} & regress<=3"),
                None => String::new(),
            };
            Ok(SelfImproveCycleReport {
                traces_collected: traces.len(),
                train_report: Some(train_report),
                canary_kl,
                mcnemar: Some(mc),
                promoted: false,
                confirmation: None,
                reason: format!(
                    "Rolled back: Validation McNemar {} (improve={}, regress={}, p_one={:.4}, alpha_adj={:.4}{gate_note}).",
                    mc.verdict.as_str(),
                    mc.counts.improvements,
                    mc.counts.regressions,
                    mc.p_one_sided_improve,
                    opts.alpha / (opts.num_comparisons.max(1) as f64)
                ),
            })
        }
    })();

    if cycle_res.is_err() {
        let _ = rollback(model, &snapshot_ab);
    }
    cycle_res
}

/// Outcome of one accuracy-aligned search run.
#[derive(Debug, Clone)]
pub struct AccuracySearchReport {
    pub waves: usize,
    pub accepted: usize,
    pub baseline_matched: u32,
    pub final_matched: u32,
    pub total: u32,
    pub scale: f32,
    pub kl: f32,
    pub confirmation: Option<McNemarReport>,
    pub persisted: bool,
    pub reason: String,
}

struct ValidationSearchEvaluator<'a> {
    model: &'a mut GpuResidentModel,
    gpu: &'a RocmBackend,
    tok: &'a BpeTokenizer,
    eval_opts: EvalOptions,
    scale: f32,
    pending: Option<Vec<Vec<f32>>>,
    committed: Vec<Vec<f32>>,
    previous: Option<(Vec<Vec<f32>>, Vec<f32>)>,
    committed_anchor: Vec<f32>,
    original_anchor: Vec<f32>,
    last_anchor: Vec<f32>,
    last_score: WaveScore,
    last_kl: f32,
}

impl<'a> ValidationSearchEvaluator<'a> {
    fn new(
        model: &'a mut GpuResidentModel,
        gpu: &'a RocmBackend,
        tok: &'a BpeTokenizer,
        eval_opts: EvalOptions,
        scale: f32,
        committed_anchor: Vec<f32>,
    ) -> Self {
        let committed = model.snapshot_active_slot_top_half_b();
        Self {
            model,
            gpu,
            tok,
            eval_opts,
            scale,
            pending: None,
            committed,
            previous: None,
            original_anchor: committed_anchor.clone(),
            committed_anchor,
            last_anchor: Vec::new(),
            last_score: WaveScore::new(0.0, 0, 0),
            last_kl: 0.0,
        }
    }

    /// Restores the state that was committed before the latest accepted wave.
    fn rollback_last_commit(&mut self) {
        if let Some((snap, anchor)) = self.previous.take() {
            self.model.restore_active_slot_top_half_b(&snap);
            self.committed = snap;
            self.committed_anchor = anchor;
        }
        self.pending = None;
        self.last_anchor.clear();
    }
}

impl MicroWaveEvaluator for ValidationSearchEvaluator<'_> {
    fn evaluate(&mut self) -> Result<WaveScore, String> {
        // Full Validation suite in the same process: the baseline and every trial share the
        // exact same batch geometry, so a matched-count delta is a real weight effect.
        let out = run_gpu_eval_on_loaded(self.model, self.gpu, self.tok, &self.eval_opts)?;
        let total = out.outcomes.len() as u32;
        let matched = out.outcomes.iter().filter(|(_, passed)| *passed).count() as u32;
        // No token NLL is needed: equal accuracy must never pass, so 0.0 ties are rejected.
        self.last_score = WaveScore::new(0.0, matched, total);
        Ok(self.last_score)
    }

    fn kl_drift(&mut self) -> Result<f32, String> {
        let anchor = anchor_logits_gpu(self.model, self.gpu, self.tok)?;
        let step_kl = kl_divergence_logits(&self.committed_anchor, &anchor)?;
        // Bound cumulative drift from the pre-search state, not only the last accepted step.
        let cumulative_kl = kl_divergence_logits(&self.original_anchor, &anchor)?;
        let kl = step_kl.max(cumulative_kl);
        self.last_anchor = anchor;
        self.last_kl = kl;
        Ok(kl)
    }

    fn perturb(&mut self, seed: u64) -> Result<(), String> {
        use crate::engine::self_improve::{direction_seed, direction_sign};
        if self.pending.is_some() {
            return Err("Cannot perturb while a trial is pending.".to_string());
        }
        let snap = self.model.snapshot_active_slot_top_half_b();
        let stream_seed = direction_seed(seed);
        let signed_scale = self.scale * direction_sign(seed);
        let touched = self
            .model
            .perturb_active_slot_top_half(stream_seed, signed_scale);
        if touched == 0 {
            return Err("No active expert slot weights to perturb.".to_string());
        }
        self.pending = Some(snap);
        Ok(())
    }

    fn restore(&mut self) {
        if let Some(snap) = self.pending.take() {
            self.model.restore_active_slot_top_half_b(&snap);
        }
        self.last_anchor.clear();
    }

    fn commit(&mut self) {
        self.pending = None;
        self.previous = Some((
            std::mem::take(&mut self.committed),
            std::mem::take(&mut self.committed_anchor),
        ));
        self.committed = self.model.snapshot_active_slot_top_half_b();
        self.committed_anchor = std::mem::take(&mut self.last_anchor);
    }
}

/// Runs accuracy-aligned antithetic expert search on the live Validation suite.
///
/// Unlike the LoRA cycles, acceptance is the same matched-accuracy signal the promotion
/// gate uses: the committed state is evaluated live, each antithetic perturbation is
/// scored inside the Wave-0 KL budget, and only a strict accuracy gain is committed.
/// Rejected trials restore bit-exactly. With `confirm_baseline`, an accepted wave must
/// also pass the LockedTest net-gain rule or it is rolled back.
#[allow(clippy::too_many_arguments)]
pub fn run_accuracy_search(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    tok: &BpeTokenizer,
    opts: &SelfImproveCycleOptions,
    waves: usize,
    confirm_baseline: Option<&Path>,
    experts_path: Option<&Path>,
    seed: u64,
) -> Result<AccuracySearchReport, String> {
    let eval_opts = eval_options_for_split(opts, EvalSplit::Validation);
    let base_eval = run_gpu_eval_on_loaded(model, gpu, tok, &eval_opts)?;
    let total = base_eval.outcomes.len() as u32;
    let baseline_matched = base_eval
        .outcomes
        .iter()
        .filter(|(_, passed)| *passed)
        .count() as u32;
    let mut baseline = WaveScore::new(0.0, baseline_matched, total);
    let anchor = anchor_logits_gpu(model, gpu, tok)?;
    let confirm_outcomes = match confirm_baseline {
        Some(p) => Some(load_eval_outcomes(p)?),
        None => None,
    };
    let mut ev = ValidationSearchEvaluator::new(
        model,
        gpu,
        tok,
        eval_opts,
        opts.search_scale,
        anchor,
    );
    let policy = MicroWavePolicy {
        min_improvement: 1e-4,
        kl_budget: opts.kl_budget,
    };
    let mut accepted = 0usize;
    let mut confirmation = None;
    let mut reason = String::new();
    let mut persisted = false;
    let mut last_kl = 0.0f32;
    for wave in 0..waves {
        let report = run_micro_wave(&mut ev, baseline, policy, seed.wrapping_add(wave as u64))?;
        last_kl = report.kl;
        if !report.accepted {
            ev.scale = next_search_scale(
                ev.scale,
                false,
                report.kl,
                opts.kl_budget,
                1e-4,
                0.08,
            );
            reason = format!(
                "wave {}/{} rejected: acc {}/{} -> {}/{} ({}), kl={:.5}, scale={:.5}",
                wave + 1,
                waves,
                report.baseline_matched,
                total,
                report.candidate_matched,
                total,
                match report.reason {
                    crate::engine::self_improve::WaveReason::KlBreach => "KL breach",
                    _ => "no strict accuracy gain",
                },
                report.kl,
                ev.scale
            );
            continue;
        }
        if let Some(base) = confirm_outcomes.as_deref() {
            let cmc = confirm_on_locked_test(
                ev.model,
                gpu,
                tok,
                opts,
                base,
                opts.num_comparisons.max(1),
            )?;
            if !should_confirm_locked_test(
                cmc.counts.improvements,
                cmc.counts.regressions,
                cmc.verdict == McNemarVerdict::SignificantRegression,
                cmc.verdict == McNemarVerdict::SignificantImprovement,
            ) {
                ev.rollback_last_commit();
                confirmation = Some(cmc);
                reason = format!(
                    "wave {}/{} reached {}/{} but LockedTest confirmation {} (impr={}, regr={}); rolled back",
                    wave + 1,
                    waves,
                    report.candidate_matched,
                    total,
                    confirmation.as_ref().map_or("failed", |m| m.verdict.as_str()),
                    confirmation.as_ref().map_or(0, |m| m.counts.improvements),
                    confirmation.as_ref().map_or(0, |m| m.counts.regressions),
                );
                break;
            }
            confirmation = Some(cmc);
        }
        accepted += 1;
        baseline = WaveScore::new(0.0, report.candidate_matched, total);
        ev.scale = next_search_scale(ev.scale, true, report.kl, opts.kl_budget, 1e-4, 0.08);
        reason = format!(
            "wave {}/{} accepted: acc {}/{} -> {}/{} kl={:.5} scale={:.5}",
            wave + 1,
            waves,
            report.baseline_matched,
            total,
            report.candidate_matched,
            total,
            report.kl,
            ev.scale
        );
    }
    let final_scale = ev.scale;
    if accepted > 0 {
        if let Some(p) = experts_path {
            let mut ckpt = ev
                .model
                .export_top_half_expert_banks(waves as u64, accepted as u64);
            // Persist the search radius so a daemon resume continues from the same step size.
            ckpt.scale = final_scale;
            save_expert_checkpoint(p, &ckpt)?;
            persisted = true;
        }
        if reason.is_empty() {
            reason = format!("accepted {accepted}/{waves} accuracy search wave(s).");
        }
    } else if reason.is_empty() {
        reason = format!(
            "no accuracy gain in {waves} search wave(s); baseline {baseline_matched}/{total}."
        );
    }
    Ok(AccuracySearchReport {
        waves,
        accepted,
        baseline_matched,
        final_matched: baseline.matched,
        total,
        scale: final_scale,
        kl: last_kl,
        confirmation,
        persisted,
        reason,
    })
}

/// Runs an unattended multi-cycle continuous self-improvement loop (`cycles >= 1`):
/// - Keeps Wave-0 anchor logits immutable across all cycles (bounds cumulative KL drift).
/// - Rotates `Train` math seeds inside `[7_000, 16_999]` and merges new traces into a bounded replay buffer.
/// - Ratchets `Validation` baseline forward on Bonferroni-adjusted exact McNemar promotion
///   (or opt-in `--promote-net-gain` inner-loop staging within the Wave-0 KL budget).
/// - Automatically backs off `lr` (`× 0.7`, floor `1e-5`) on KL overflow or net Val regression.
#[allow(clippy::too_many_arguments)]
pub fn run_continuous_self_improve(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    tok: &BpeTokenizer,
    opts: &SelfImproveCycleOptions,
    cycles: usize,
    baseline_tsv: Option<&Path>,
    load_traces_path: Option<&Path>,
    save_traces_path: Option<&Path>,
    save_candidate_tsv: Option<&Path>,
    experts_path: Option<&Path>,
    save_candidate_experts: Option<&Path>,
) -> Result<ContinuousImproveReport, String> {
    if cycles == 0 {
        return Ok(ContinuousImproveReport {
            cycles_run: 0,
            promotions: 0,
            final_lr: opts.lora.lr,
            replay_traces: 0,
            last_cycle: SelfImproveCycleReport {
                traces_collected: 0,
                train_report: None,
                canary_kl: 0.0,
                mcnemar: None,
                promoted: false,
                confirmation: None,
                reason: "No cycles requested (cycles=0).".to_string(),
            },
        });
    }
    let total_cycles = cycles;
    if total_cycles == 1 {
        let rep = run_self_improve_cycle(
            model,
            gpu,
            tok,
            opts,
            baseline_tsv,
            load_traces_path,
            save_traces_path,
            save_candidate_tsv,
            experts_path,
            save_candidate_experts,
        )?;
        let promotions = usize::from(rep.promoted);
        let kl_exceeded = rep.canary_kl > opts.kl_budget;
        let regressed = rep.mcnemar.as_ref().is_some_and(|m| {
            m.verdict == McNemarVerdict::SignificantRegression
                || m.counts.regressions > m.counts.improvements
        });
        return Ok(ContinuousImproveReport {
            cycles_run: 1,
            promotions,
            final_lr: next_cycle_lr(opts.lora.lr, kl_exceeded, regressed),
            replay_traces: rep.traces_collected,
            last_cycle: rep,
        });
    }

    let val_eval_opts = EvalOptions {
        quant: opts.quant,
        experts_path: None,
        suite_path: opts.suite_path.clone(),
        split: EvalSplit::Validation,
        think: opts.self_play.think,
        math_count: opts.eval_math,
        nl_math_count: 0,
        refactor_count: 0,
        test_author_count: 0,
        repo_patch_count: 0,
        long_doc_count: 0,
        schema_count: 0,
        reasoning_count: opts.eval_reasoning,
        pair_count: opts.eval_pairs,
        code_count: opts.eval_code,
        polyglot_count: opts.eval_polyglot,
        repo_count: opts.eval_repo,
        repo_proc_count: 0,
        context_count: opts.eval_context,
        anvil_count: opts.eval_anvil,
        repair_turns: 0,
        max_anvil_prompt_chars: None,
        max_tokens: opts.eval_max_tokens,
        skip_probes: opts.min_tps.is_none(),
    };

    let mut baseline_outcomes = if let Some(path) = baseline_tsv {
        load_eval_outcomes(path)?
    } else {
        run_gpu_eval_on_loaded(model, gpu, tok, &val_eval_opts)?.outcomes
    };
    let confirm_baseline = match opts.confirm_baseline.as_deref() {
        Some(path) => Some(load_eval_outcomes(path)?),
        None => None,
    };

    let wave0_anchor = wave0_anchor_logits_gpu(model, gpu, tok)?;

    let mut replay_buffer = if let Some(lp) = load_traces_path {
        load_traces(lp)?
    } else {
        TraceBuffer::new()
    };

    let (num_layers, _) = clamp_train_layers(model, opts.lora.train_layers)?;
    let eff_comparisons = opts.num_comparisons.max(total_cycles);
    let mut cur_lr = opts.lora.lr;
    let mut promotions = 0usize;
    let mut last_cycle = SelfImproveCycleReport {
        traces_collected: replay_buffer.len(),
        train_report: None,
        canary_kl: 0.0,
        mcnemar: None,
        promoted: false,
        confirmation: None,
        reason: "No cycles executed.".to_string(),
    };

    for cycle in 1..=total_cycles {
        if opts.self_play.math_tasks > 0
            || opts.self_play.reasoning_tasks > 0
            || opts.self_play.rust_tasks > 0
            || opts.self_play.polyglot_tasks > 0
            || opts.self_play.exact_code_tasks > 0
            || opts.self_play.context_tasks > 0
        {
            let mut sp_opts = opts.self_play.clone();
            let mut stride = opts
                .self_play
                .math_tasks
                .max(opts.self_play.reasoning_tasks)
                .max(opts.self_play.rust_tasks)
                .max(opts.self_play.polyglot_tasks)
                .max(opts.self_play.exact_code_tasks)
                .max(opts.self_play.rust_tasks)
                .max(opts.self_play.context_tasks)
                .max(1);
            // Avoid mod-9 resonance when polyglot_tasks < 9 so Python/C++20/HTML all rotate.
            if opts.self_play.polyglot_tasks > 0
                && opts.self_play.polyglot_tasks < 9
                && stride.is_multiple_of(9)
            {
                stride += 1;
            }
            sp_opts.train_math_offset = opts
                .self_play
                .train_math_offset
                .wrapping_add((cycle - 1) * stride);
            sp_opts.seed = opts.self_play.seed.wrapping_add((cycle as u64) * 7919);
            let fresh = collect_train_traces(model, gpu, tok, &sp_opts)?;
            let _ = replay_buffer.merge(fresh);
            replay_buffer.trim_keep_recent(opts.max_replay_traces.max(1));
            if let Some(p) = save_traces_path {
                save_traces(p, &replay_buffer)?;
            }
        }
        if replay_buffer.is_empty() {
            last_cycle = SelfImproveCycleReport {
                traces_collected: 0,
                train_report: None,
                canary_kl: 0.0,
                mcnemar: None,
                promoted: false,
                confirmation: None,
                reason: format!("Cycle {cycle}/{total_cycles}: replay buffer empty; skipped."),
            };
            eprintln!("[cycle {cycle}/{total_cycles}] skipped (0 traces)");
            continue;
        }

        let prev_slots = model.top_half_expert_slots();
        if prev_slots == 0 {
            model.spawn_zero_init_expert_slot_top_half("self_improve_lora", opts.lora.rank.clamp(1, 64))?;
        }
        let snapshot_ab = match (
            model.snapshot_top_k_mlp_slots_ab(num_layers),
            model.snapshot_top_k_o_slots_ab(num_layers),
        ) {
            (Some(m), Some(o)) => (m, o),
            _ => {
                if prev_slots == 0 {
                    model.trim_top_half_expert_slots(0);
                }
                return Err(
                "Failed to snapshot top-K LoRA weights.\nWhy: expected an initialized expert slot in the top-K layers.\nFix: retry with a valid model or '--train-layers 1..=N'."
                    .to_string(),
            );
            }
        };
        let rollback = |m: &mut GpuResidentModel, snap: &TopKAbSnapshot| -> Result<(), String> {
            if prev_slots == 0 {
                m.trim_top_half_expert_slots(0);
                Ok(())
            } else {
                m.restore_top_k_mlp_and_o_slots_ab(num_layers, &snap.0, &snap.1)
            }
        };

        let mut lora_opts = opts.lora.clone();
        lora_opts.lr = cur_lr;

        type CycleStepOutcome = (SelfImproveCycleReport, bool, bool, Option<Vec<(String, bool)>>);
        let step_res = (|| -> Result<CycleStepOutcome, String> {
            let train_report =
                train_final_layer_lora_traces(model, gpu, tok, replay_buffer.traces(), &lora_opts)?;
            if let Some(p) = save_candidate_experts {
                let ckpt = model.export_top_half_expert_banks(0, 0);
                save_expert_checkpoint(p, &ckpt)?;
            }
            let post_anchor = anchor_logits_gpu(model, gpu, tok)?;
            let canary_kl = kl_divergence_logits(&wave0_anchor, &post_anchor)?;
            if canary_kl > opts.kl_budget {
                rollback(model, &snapshot_ab)?;
                let rep = SelfImproveCycleReport {
                    traces_collected: replay_buffer.len(),
                    train_report: Some(train_report),
                    canary_kl,
                    mcnemar: None,
                    promoted: false,
                    confirmation: None,
                    reason: format!(
                        "Fast-fail rolled back: canary KL {:.6} > {:.6}.",
                        canary_kl, opts.kl_budget
                    ),
                };
                return Ok((rep, true, false, None));
            }

            let cand_eval = run_gpu_eval_on_loaded(model, gpu, tok, &val_eval_opts)?;
            let mc = mcnemar_by_task_id_adjusted(
                &baseline_outcomes,
                &cand_eval.outcomes,
                opts.alpha,
                eff_comparisons,
            )?;
            let net_gain_ok = should_promote_net_gain(
                mc.counts.improvements,
                mc.counts.regressions,
                mc.verdict == McNemarVerdict::SignificantRegression,
                opts.promote_min_net_gain,
            );
            if mc.verdict == McNemarVerdict::SignificantImprovement || net_gain_ok {
                let next_promos = promotions + 1;
                if let Some(p) = save_candidate_tsv {
                    save_eval_outcomes(p, &cand_eval.outcomes)?;
                }
                if !should_promote_speed(cand_eval.scorecard.pure_no_pld_tok_per_sec, opts.min_tps) {
                    rollback(model, &snapshot_ab)?;
                    let floor = opts.min_tps.unwrap_or(0.0);
                    let rep = SelfImproveCycleReport {
                        traces_collected: replay_buffer.len(),
                        train_report: Some(train_report),
                        canary_kl,
                        mcnemar: Some(mc),
                        confirmation: None,
                        promoted: false,
                        reason: format!(
                            "Rolled back: pure no-PLD {:.2} tok/s below floor {:.2} tok/s.",
                            cand_eval.scorecard.pure_no_pld_tok_per_sec, floor
                        ),
                    };
                    return Ok((rep, false, true, Some(cand_eval.outcomes)));
                }
                let confirmation = if let Some(base) = confirm_baseline.as_deref() {
                    let cmc = confirm_on_locked_test(
                        model,
                        gpu,
                        tok,
                        opts,
                        base,
                        eff_comparisons,
                    )?;
                    if !should_confirm_locked_test(
                        cmc.counts.improvements,
                        cmc.counts.regressions,
                        cmc.verdict == McNemarVerdict::SignificantRegression,
                        cmc.verdict == McNemarVerdict::SignificantImprovement,
                    ) {
                        rollback(model, &snapshot_ab)?;
                        let rep = SelfImproveCycleReport {
                            traces_collected: replay_buffer.len(),
                            train_report: Some(train_report),
                            canary_kl,
                            mcnemar: Some(mc),
                            confirmation: Some(cmc),
                            promoted: false,
                            reason: format!(
                                "Rolled back: dev gate passed but LockedTest confirmation {} (improve={}, regress={}, p_one={:.4}).",
                                cmc.verdict.as_str(),
                                cmc.counts.improvements,
                                cmc.counts.regressions,
                                cmc.p_one_sided_improve
                            ),
                        };
                        return Ok((rep, false, true, Some(cand_eval.outcomes)));
                    }
                    Some(cmc)
                } else {
                    None
                };
                // Mandatory external-regression gate (same rule as the single-cycle path).
                let gates = external_gate_counts(model, gpu, tok, opts)?;
                if let Some((suite, imp, reg)) = first_failed_external_gate(&gates) {
                    rollback(model, &snapshot_ab)?;
                    let rep = SelfImproveCycleReport {
                        traces_collected: replay_buffer.len(),
                        train_report: Some(train_report),
                        canary_kl,
                        mcnemar: Some(mc),
                        confirmation,
                        promoted: false,
                        reason: format!(
                            "Rolled back: external gate '{suite}' lost ground ({reg} regressions vs {imp} improvements); internal gains cannot buy external capability."
                        ),
                    };
                    return Ok((rep, false, true, None));
                }
                if let Some(p) = experts_path {
                    let ckpt = model.export_top_half_expert_banks(cycle as u64, next_promos as u64);
                    save_expert_checkpoint(p, &ckpt)?;
                }
                let gate_tag = if mc.verdict == McNemarVerdict::SignificantImprovement {
                    "mcnemar"
                } else {
                    "net-gain"
                };
                let rep = SelfImproveCycleReport {
                    traces_collected: replay_buffer.len(),
                    train_report: Some(train_report),
                    canary_kl,
                    mcnemar: Some(mc),
                    confirmation,
                    promoted: true,
                    reason: format!(
                        "Promoted wave {next_promos} ({gate_tag}): improve={}, regress={}, p_one={:.4}.",
                        mc.counts.improvements, mc.counts.regressions, mc.p_one_sided_improve
                    ),
                };
                Ok((rep, false, false, Some(cand_eval.outcomes)))
            } else {
                rollback(model, &snapshot_ab)?;
                if promotions == 0 {
                    if let Some(p) = save_candidate_tsv {
                        save_eval_outcomes(p, &cand_eval.outcomes)?;
                    }
                }
                let regressed = mc.verdict == McNemarVerdict::SignificantRegression
                    || mc.counts.regressions > mc.counts.improvements;
                let gate_note = match opts.promote_min_net_gain {
                    Some(n) => format!("; net-gain gate requires net>=+{n} & regress<=3"),
                    None => String::new(),
                };
                let rep = SelfImproveCycleReport {
                    traces_collected: replay_buffer.len(),
                    train_report: Some(train_report),
                    canary_kl,
                    mcnemar: Some(mc),
                    promoted: false,
                    confirmation: None,
                    reason: format!(
                        "Rolled back: Validation McNemar {} (improve={}, regress={}, p_one={:.4}, alpha_adj={:.4}{gate_note}).",
                        mc.verdict.as_str(),
                        mc.counts.improvements,
                        mc.counts.regressions,
                        mc.p_one_sided_improve,
                        opts.alpha / (eff_comparisons as f64)
                    ),
                };
                Ok((rep, false, regressed, None))
            }
        })();

        match step_res {
            Ok((rep, kl_exceeded, regressed, promoted_outcomes)) => {
                if let Some(new_base) = promoted_outcomes {
                    baseline_outcomes = new_base;
                    promotions += 1;
                }
                let (i_nll, f_nll) = rep
                    .train_report
                    .as_ref()
                    .map_or((0.0, 0.0), |t| (t.initial_nll, t.final_nll));
                eprintln!(
                    "[cycle {cycle}/{total_cycles}] promoted={} replay={} lr={:.5} nll={:.4}->{:.4} kl={:.6} {}",
                    rep.promoted,
                    replay_buffer.len(),
                    cur_lr,
                    i_nll,
                    f_nll,
                    rep.canary_kl,
                    rep.reason
                );
                cur_lr = next_cycle_lr(cur_lr, kl_exceeded, regressed);
                last_cycle = rep;
            }
            Err(e) => {
                let _ = rollback(model, &snapshot_ab);
                return Err(e);
            }
        }
    }

    Ok(ContinuousImproveReport {
        cycles_run: total_cycles,
        promotions,
        final_lr: cur_lr,
        replay_traces: replay_buffer.len(),
        last_cycle,
    })
}


