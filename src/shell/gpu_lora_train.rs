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
    GpuLayerKvCache, GpuResidentModel, GpuWorkspace, RocmBackend, TopKLayerActivations,
};
use crate::engine::cpo_simpo::cpo_simpo_grad_scales;
use crate::engine::lora_grad::{
    accumulate_lora_ab_grads, adamw_step_clipped, cross_entropy_grad_row, rms_norm_backward,
};
use crate::engine::self_improve::kl_divergence_logits;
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
    pub cpo_beta: f32,
    pub cpo_gamma: f32,
    pub sft_weight: f32,
}

impl Default for LoraTrainOptions {
    fn default() -> Self {
        Self {
            steps: 8,
            lr: 5e-4,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
            max_seq_len: 512,
            train_layers: 6,
            cpo_beta: 2.0,
            cpo_gamma: 0.5,
            sft_weight: 1.0,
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
}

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

fn eval_seq_nll(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    seq: &CachedSeq,
    start_layer: usize,
    caches: &mut [GpuLayerKvCache],
    ws: &mut GpuWorkspace,
) -> Result<(f32, usize), String> {
    let rows = seq.full.len() - 1;
    let row_start = seq.prompt_len - 1;
    let acts = model.forward_top_k_from_prefix_gpu(
        gpu,
        &seq.x_prefix,
        rows,
        row_start,
        start_layer,
        caches,
        ws,
    )?;
    let mut sum_nll = 0.0f64;
    for k in 0..acts.rows {
        let target = seq.full[seq.prompt_len + k] as usize;
        let logits = &acts.logits[k * acts.vocab_size..(k + 1) * acts.vocab_size];
        let (nll, _) = cross_entropy_grad_row(logits, target, 1.0)?;
        sum_nll += nll as f64;
    }
    Ok((sum_nll as f32, acts.rows))
}

fn evaluate_pairs_metrics(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    pairs: &[CachedPair],
    start_layer: usize,
    caches: &mut [GpuLayerKvCache],
    ws: &mut GpuWorkspace,
) -> Result<(f32, f32), String> {
    let mut total_nll = 0.0f64;
    let mut total_toks = 0usize;
    let mut margin_sum = 0.0f64;
    let mut paired = 0usize;
    for pair in pairs {
        let (w_nll, w_len) = eval_seq_nll(model, gpu, &pair.win, start_layer, caches, ws)?;
        total_nll += w_nll as f64;
        total_toks += w_len;
        if let Some(lose) = &pair.lose {
            let (l_nll, l_len) = eval_seq_nll(model, gpu, lose, start_layer, caches, ws)?;
            let avg_logp_w = -(w_nll as f64) / (w_len.max(1) as f64);
            let avg_logp_l = -(l_nll as f64) / (l_len.max(1) as f64);
            margin_sum += avg_logp_w - avg_logp_l;
            paired += 1;
        }
    }
    let mean_nll = (total_nll / total_toks.max(1) as f64) as f32;
    let mean_margin = if paired > 0 {
        (margin_sum / paired as f64) as f32
    } else {
        0.0
    };
    Ok((mean_nll, mean_margin))
}

#[allow(clippy::too_many_arguments)]
fn backprop_acts_into_top_k(
    model: &GpuResidentModel,
    gpu: &RocmBackend,
    acts: &TopKLayerActivations,
    d_logits_unscaled: &[f32],
    token_scale: f32,
    ab_cur: &[(Vec<f32>, Vec<f32>)],
    rank: usize,
    grad_a_all: &mut [Vec<f32>],
    grad_b_all: &mut [Vec<f32>],
) -> Result<(), String> {
    if token_scale == 0.0 || !token_scale.is_finite() {
        return Ok(());
    }
    let d = acts.hidden_size;
    // Pass unscaled `(softmax - one_hot)` into BF16 GEMM for full dynamic range, then scale in F32.
    let mut d_normed_all = model.lm_head_backward_rows_gpu(gpu, d_logits_unscaled, acts.rows)?;
    for v in &mut d_normed_all {
        *v *= token_scale;
    }
    for row in 0..acts.rows {
        let d_normed = &d_normed_all[row * d..(row + 1) * d];
        let x_row = &acts.x_out[row * d..(row + 1) * d];
        let d_x_out =
            rms_norm_backward(d_normed, x_row, &acts.final_norm_w, model.config.rms_norm_eps)?;
        for (li, h_layer) in acts.h_mlp_per_layer.iter().enumerate() {
            let h_row = &h_layer[row * d..(row + 1) * d];
            accumulate_lora_ab_grads(
                h_row,
                &d_x_out,
                &ab_cur[li].0,
                &ab_cur[li].1,
                d,
                rank,
                &mut grad_a_all[li],
                &mut grad_b_all[li],
            )?;
        }
    }
    Ok(())
}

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

    // Enforce single unmasked expert slot across all trainable top-K layers.
    if model.top_half_expert_slots() == 0 {
        model.spawn_zero_init_expert_slot_top_half("self_improve_lora", 8)?;
    }
    for block in &model.blocks[start_layer..] {
        if block.mlp_experts.experts.len() != 1 || block.mlp_experts.masked_slot.is_some() {
            return Err(format!(
                "Analytical top-K LoRA training requires 1 unmasked expert slot at layer {} (got slots={}, masked={:?}).",
                block.layer_idx,
                block.mlp_experts.experts.len(),
                block.mlp_experts.masked_slot
            ));
        }
    }

    let d = model.config.hidden_size;
    let rank = model.blocks[start_layer].mlp_experts.rank;
    let mut caches = model.new_gpu_kv_caches(max_len)?;
    let mut ws = GpuWorkspace::allocate(&model.config, max_len)?;

    // Precompute frozen-prefix activations `0..start_layer` ONCE per sequence (6x faster for K=6!).
    let mut pairs: Vec<CachedPair> = Vec::with_capacity(valid_raw.len());
    let mut paired_count = 0usize;
    let mut total_answer_tokens = 0usize;
    for ((w_full, w_plen), lose_opt) in valid_raw {
        let w_prefix =
            model.forward_frozen_prefix_gpu(gpu, &w_full[..w_full.len() - 1], start_layer, &mut caches, &mut ws)?;
        total_answer_tokens += w_full.len() - w_plen;
        let lose = if let Some((l_full, l_plen)) = lose_opt {
            let l_prefix = model.forward_frozen_prefix_gpu(
                gpu,
                &l_full[..l_full.len() - 1],
                start_layer,
                &mut caches,
                &mut ws,
            )?;
            paired_count += 1;
            Some(CachedSeq {
                full: l_full,
                prompt_len: l_plen,
                x_prefix: l_prefix,
            })
        } else {
            None
        };
        pairs.push(CachedPair {
            win: CachedSeq {
                full: w_full,
                prompt_len: w_plen,
                x_prefix: w_prefix,
            },
            lose,
        });
    }

    let (initial_nll, initial_margin) =
        evaluate_pairs_metrics(model, gpu, &pairs, start_layer, &mut caches, &mut ws)?;

    let mut ma_all = vec![vec![0.0f32; d * rank]; num_layers];
    let mut va_all = vec![vec![0.0f32; d * rank]; num_layers];
    let mut mb_all = vec![vec![0.0f32; rank * d]; num_layers];
    let mut vb_all = vec![vec![0.0f32; rank * d]; num_layers];

    let mut final_grad_norm_a = 0.0f32;
    let mut final_grad_norm_b = 0.0f32;

    for step in 1..=opts.steps {
        let mut grad_a_all = vec![vec![0.0f32; d * rank]; num_layers];
        let mut grad_b_all = vec![vec![0.0f32; rank * d]; num_layers];

        let ab_cur = model
            .snapshot_top_k_mlp_slots_ab(num_layers)
            .ok_or_else(|| "Failed snapshotting top-K LoRA weights.".to_string())?;

        for pair in &pairs {
            let w_rows = pair.win.full.len() - 1;
            let w_acts = model.forward_top_k_from_prefix_gpu(
                gpu,
                &pair.win.x_prefix,
                w_rows,
                pair.win.prompt_len - 1,
                start_layer,
                &mut caches,
                &mut ws,
            )?;
            let mut d_logits_w = Vec::with_capacity(w_acts.rows * w_acts.vocab_size);
            let mut win_nll_sum = 0.0f64;
            for k in 0..w_acts.rows {
                let target = pair.win.full[pair.win.prompt_len + k] as usize;
                let logits = &w_acts.logits[k * w_acts.vocab_size..(k + 1) * w_acts.vocab_size];
                let (nll, d_row) = cross_entropy_grad_row(logits, target, 1.0)?;
                d_logits_w.extend_from_slice(&d_row);
                win_nll_sum += nll as f64;
            }

            if let Some(lose) = &pair.lose {
                let l_rows = lose.full.len() - 1;
                let l_acts = model.forward_top_k_from_prefix_gpu(
                    gpu,
                    &lose.x_prefix,
                    l_rows,
                    lose.prompt_len - 1,
                    start_layer,
                    &mut caches,
                    &mut ws,
                )?;
                let mut d_logits_l = Vec::with_capacity(l_acts.rows * l_acts.vocab_size);
                let mut lose_nll_sum = 0.0f64;
                for k in 0..l_acts.rows {
                    let target = lose.full[lose.prompt_len + k] as usize;
                    let logits = &l_acts.logits[k * l_acts.vocab_size..(k + 1) * l_acts.vocab_size];
                    let (nll, d_row) = cross_entropy_grad_row(logits, target, 1.0)?;
                    d_logits_l.extend_from_slice(&d_row);
                    lose_nll_sum += nll as f64;
                }
                let (_cpo_loss, scale_w, scale_l) = cpo_simpo_grad_scales(
                    -(win_nll_sum as f32),
                    w_acts.rows,
                    -(lose_nll_sum as f32),
                    l_acts.rows,
                    opts.cpo_beta,
                    opts.cpo_gamma,
                    opts.sft_weight,
                );
                backprop_acts_into_top_k(
                    model,
                    gpu,
                    &w_acts,
                    &d_logits_w,
                    scale_w,
                    &ab_cur,
                    rank,
                    &mut grad_a_all,
                    &mut grad_b_all,
                )?;
                backprop_acts_into_top_k(
                    model,
                    gpu,
                    &l_acts,
                    &d_logits_l,
                    scale_l,
                    &ab_cur,
                    rank,
                    &mut grad_a_all,
                    &mut grad_b_all,
                )?;
            } else {
                let scale_w = opts.sft_weight / (w_acts.rows.max(1) as f32);
                backprop_acts_into_top_k(
                    model,
                    gpu,
                    &w_acts,
                    &d_logits_w,
                    scale_w,
                    &ab_cur,
                    rank,
                    &mut grad_a_all,
                    &mut grad_b_all,
                )?;
            }
        }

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
        }
        final_grad_norm_a = norm_a_sq.sqrt() as f32;
        final_grad_norm_b = norm_b_sq.sqrt() as f32;
    }

    let (final_nll, final_margin) =
        evaluate_pairs_metrics(model, gpu, &pairs, start_layer, &mut caches, &mut ws)?;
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
    let pairs: Vec<TokenizedPair> = traces
        .iter()
        .map(|t| {
            (
                tok.encode(&t.prompt),
                tok.encode(&t.winning_reply),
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
    pub eval_pairs: usize,
    pub eval_code: usize,
    pub eval_max_tokens: usize,
    pub alpha: f64,
    pub num_comparisons: usize,
    pub kl_budget: f32,
}

impl Default for SelfImproveCycleOptions {
    fn default() -> Self {
        Self {
            quant: GpuQuantMode::Q4,
            self_play: SelfPlayOptions::default(),
            lora: LoraTrainOptions::default(),
            eval_math: 30,
            eval_pairs: 10,
            eval_code: 15,
            eval_max_tokens: 256,
            alpha: 0.05,
            num_comparisons: 1,
            kl_budget: 0.05,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SelfImproveCycleReport {
    pub traces_collected: usize,
    pub train_report: Option<LoraTrainReport>,
    pub canary_kl: f32,
    pub mcnemar: Option<McNemarReport>,
    pub promoted: bool,
    pub reason: String,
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
) -> Result<SelfImproveCycleReport, String> {
    let val_eval_opts = EvalOptions {
        quant: opts.quant,
        experts_path: None,
        suite_path: None,
        split: EvalSplit::Validation,
        think: opts.self_play.think,
        math_count: opts.eval_math,
        pair_count: opts.eval_pairs,
        code_count: opts.eval_code,
        max_tokens: opts.eval_max_tokens,
    };

    let baseline_outcomes = if let Some(path) = baseline_tsv {
        load_eval_outcomes(path)?
    } else {
        run_gpu_eval_on_loaded(model, gpu, tok, &val_eval_opts)?.outcomes
    };

    let wave0_anchor = anchor_logits_gpu(model, gpu, tok)?;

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
            reason: "No verified Train traces available; weights unchanged.".to_string(),
        });
    }

    let (num_layers, _) = clamp_train_layers(model, opts.lora.train_layers)?;
    let prev_slots = model.top_half_expert_slots();
    if prev_slots == 0 {
        model.spawn_zero_init_expert_slot_top_half("self_improve_lora", 8)?;
    }
    let snapshot_ab = match model.snapshot_top_k_mlp_slots_ab(num_layers) {
        Some(s) => s,
        None => {
            if prev_slots == 0 {
                model.trim_top_half_expert_slots(0);
            }
            return Err("Failed to snapshot top-K LoRA weights.".to_string());
        }
    };

    let rollback = |m: &mut GpuResidentModel, snap: &[(Vec<f32>, Vec<f32>)]| -> Result<(), String> {
        if prev_slots == 0 {
            m.trim_top_half_expert_slots(0);
            Ok(())
        } else {
            m.restore_top_k_mlp_slots_ab(num_layers, snap)
        }
    };

    let cycle_res = (|| -> Result<SelfImproveCycleReport, String> {
        let train_report =
            train_final_layer_lora_traces(model, gpu, tok, traces.traces(), &opts.lora)?;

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
                reason: format!(
                    "Fast-fail rolled back before Validation: canary KL {:.6} exceeded budget {:.6}.",
                    canary_kl, opts.kl_budget
                ),
            });
        }

        let cand_eval = run_gpu_eval_on_loaded(model, gpu, tok, &val_eval_opts)?;
        if let Some(p) = save_candidate_tsv {
            save_eval_outcomes(p, &cand_eval.outcomes)?;
        }

        let mc = mcnemar_by_task_id_adjusted(
            &baseline_outcomes,
            &cand_eval.outcomes,
            opts.alpha,
            opts.num_comparisons.max(1),
        )?;

        if mc.verdict == McNemarVerdict::SignificantImprovement {
            if let Some(p) = experts_path {
                let ckpt = model.export_top_half_expert_banks(1, 1);
                save_expert_checkpoint(p, &ckpt)?;
            }
            Ok(SelfImproveCycleReport {
                traces_collected: traces.len(),
                train_report: Some(train_report),
                canary_kl,
                mcnemar: Some(mc),
                promoted: true,
                reason:
                    "Promoted: Validation McNemar significant improvement within Wave-0 KL budget."
                        .to_string(),
            })
        } else {
            rollback(model, &snapshot_ab)?;
            Ok(SelfImproveCycleReport {
                traces_collected: traces.len(),
                train_report: Some(train_report),
                canary_kl,
                mcnemar: Some(mc),
                promoted: false,
                reason: format!(
                    "Rolled back: Validation McNemar {} (improve={}, regress={}, p_one={:.4}, alpha_adj={:.4}).",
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
