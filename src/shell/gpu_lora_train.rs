//! Exact analytical final-layer GPU LoRA `(A, B)` trainer + statistically gated self-improvement
//! cycle (Imperative Shell, `--features rocm`).
//!
//! Forward pass + batched LM-head backward projection run on AMD ROCm GPU; RMSNorm backward,
//! LoRA `(dA, dB)` accumulation, and clipped AdamW update run in exact `f32` via
//! `crate::engine::lora_grad`. Promotion requires BOTH `canary_kl <= kl_budget` AND a
//! Bonferroni-adjusted exact McNemar test improvement on `EvalSplit::Validation`.

use std::path::Path;

use crate::backend_rocm::{GpuLayerKvCache, GpuResidentModel, GpuWorkspace, RocmBackend};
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
use crate::shell::self_play::save_traces;

const ANCHOR_PROMPT: &str = "Explain in one sentence why the sky appears blue.";

#[derive(Debug, Clone)]
pub struct LoraTrainOptions {
    pub steps: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    pub max_seq_len: usize,
}

impl Default for LoraTrainOptions {
    fn default() -> Self {
        Self {
            steps: 4,
            lr: 5e-4,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
            max_seq_len: 512,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoraTrainReport {
    pub steps_run: usize,
    pub trace_count: usize,
    pub total_answer_tokens: usize,
    pub initial_nll: f32,
    pub final_nll: f32,
    pub final_grad_norm_a: f32,
    pub final_grad_norm_b: f32,
}

fn evaluate_sequences_nll(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    seqs: &[(Vec<u32>, usize)],
    caches: &mut [GpuLayerKvCache],
    ws: &mut GpuWorkspace,
) -> Result<(f32, usize), String> {
    let mut total_nll = 0.0f64;
    let mut total_tokens = 0usize;
    for (seq, prompt_len) in seqs {
        for c in caches.iter_mut() {
            c.reset();
        }
        let input_ids = &seq[..seq.len() - 1];
        let row_start = prompt_len - 1;
        let acts = model.forward_final_layer_activations_gpu(gpu, input_ids, row_start, caches, ws)?;
        for k in 0..acts.rows {
            let target = seq[prompt_len + k] as usize;
            let logits = &acts.logits[k * acts.vocab_size..(k + 1) * acts.vocab_size];
            let (nll, _) = cross_entropy_grad_row(logits, target, 1.0)?;
            total_nll += nll as f64;
            total_tokens += 1;
        }
    }
    if total_tokens == 0 {
        return Err("No answer tokens available to evaluate NLL.".to_string());
    }
    Ok(((total_nll / total_tokens as f64) as f32, total_tokens))
}

/// Runs exact analytical final-layer LoRA `(A, B)` AdamW steps over pre-tokenized
/// `(prompt_ids, answer_ids)` pairs.
pub fn train_final_layer_lora_token_sequences(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    sequences: &[(Vec<u32>, Vec<u32>)],
    opts: &LoraTrainOptions,
) -> Result<LoraTrainReport, String> {
    if opts.steps == 0 {
        return Err("LoraTrainOptions.steps must be >= 1.".to_string());
    }

    // Build truncated `(full_seq, prompt_len)` pairs BEFORE mutating model slots.
    let mut seqs: Vec<(Vec<u32>, usize)> = Vec::new();
    let mut max_len = 64usize;
    for (prompt, answer) in sequences {
        if prompt.is_empty() || answer.is_empty() || prompt.len() + 1 > opts.max_seq_len {
            continue;
        }
        let mut full = Vec::with_capacity((prompt.len() + answer.len()).min(opts.max_seq_len));
        full.extend_from_slice(prompt);
        let avail = opts.max_seq_len.saturating_sub(prompt.len());
        full.extend_from_slice(&answer[..answer.len().min(avail)]);
        if full.len() > prompt.len() {
            max_len = max_len.max(full.len() + 4);
            seqs.push((full, prompt.len()));
        }
    }
    if seqs.is_empty() {
        return Err("No valid (prompt, answer) sequences within max_seq_len.".to_string());
    }

    // Exact ungated `(h @ A) @ B` backprop requires a single unmasked expert slot on the final block.
    if model.top_half_expert_slots() == 0 {
        model.spawn_zero_init_expert_slot_top_half("self_improve_lora", 8)?;
    }
    let last_bank = &model
        .blocks
        .last()
        .ok_or_else(|| "Model has no transformer blocks.".to_string())?
        .mlp_experts;
    if last_bank.experts.len() != 1 || last_bank.masked_slot.is_some() {
        return Err(format!(
            "Analytical final-layer LoRA training requires exactly 1 unmasked expert slot (got slots={}, masked={:?}).",
            last_bank.experts.len(),
            last_bank.masked_slot
        ));
    }

    let d = model.config.hidden_size;
    let rank = last_bank.rank;

    let mut caches = model.new_gpu_kv_caches(max_len)?;
    let mut ws = GpuWorkspace::allocate(&model.config, max_len)?;

    let mut ma = vec![0.0f32; d * rank];
    let mut va = vec![0.0f32; d * rank];
    let mut mb = vec![0.0f32; rank * d];
    let mut vb = vec![0.0f32; rank * d];

    let mut initial_nll = 0.0f32;
    let mut total_answer_tokens = 0usize;
    let mut final_grad_norm_a = 0.0f32;
    let mut final_grad_norm_b = 0.0f32;

    for step in 1..=opts.steps {
        let mut grad_a = vec![0.0f32; d * rank];
        let mut grad_b = vec![0.0f32; rank * d];
        let mut step_nll = 0.0f64;
        let mut step_tokens = 0usize;

        let (a_cur, b_cur) = model
            .snapshot_final_mlp_slot_ab()
            .ok_or_else(|| "Final layer has no active mlp_experts slot.".to_string())?;

        for (seq, prompt_len) in &seqs {
            for c in caches.iter_mut() {
                c.reset();
            }
            let input_ids = &seq[..seq.len() - 1];
            let row_start = prompt_len - 1;
            let acts =
                model.forward_final_layer_activations_gpu(gpu, input_ids, row_start, &mut caches, &mut ws)?;
            let mut d_logits_all = Vec::with_capacity(acts.rows * acts.vocab_size);
            for k in 0..acts.rows {
                let target = seq[prompt_len + k] as usize;
                let logits = &acts.logits[k * acts.vocab_size..(k + 1) * acts.vocab_size];
                let (nll, d_row) = cross_entropy_grad_row(logits, target, 1.0)?;
                d_logits_all.extend_from_slice(&d_row);
                step_nll += nll as f64;
                step_tokens += 1;
            }
            let d_normed_all = model.lm_head_backward_rows_gpu(gpu, &d_logits_all, acts.rows)?;
            for k in 0..acts.rows {
                let d_normed = &d_normed_all[k * d..(k + 1) * d];
                let x_row = &acts.x_out[k * d..(k + 1) * d];
                let h_row = &acts.h_mlp[k * d..(k + 1) * d];
                let d_x_out =
                    rms_norm_backward(d_normed, x_row, &acts.final_norm_w, model.config.rms_norm_eps)?;
                accumulate_lora_ab_grads(
                    h_row,
                    &d_x_out,
                    &a_cur,
                    &b_cur,
                    d,
                    rank,
                    &mut grad_a,
                    &mut grad_b,
                )?;
            }
        }
        if step == 1 {
            initial_nll = (step_nll / step_tokens.max(1) as f64) as f32;
            total_answer_tokens = step_tokens;
        }
        let inv_tok = 1.0 / (step_tokens.max(1) as f32);
        for g in &mut grad_a {
            *g *= inv_tok;
        }
        for g in &mut grad_b {
            *g *= inv_tok;
        }

        let last = model
            .blocks
            .last_mut()
            .ok_or_else(|| "Model has no transformer blocks.".to_string())?;
        let exp = last
            .mlp_experts
            .experts
            .last_mut()
            .ok_or_else(|| "Final layer has no active mlp_experts slot.".to_string())?;
        final_grad_norm_a = adamw_step_clipped(
            &mut exp.a.data,
            &grad_a,
            &mut ma,
            &mut va,
            step as u32,
            opts.lr,
            opts.weight_decay,
            opts.max_grad_norm,
        );
        final_grad_norm_b = adamw_step_clipped(
            &mut exp.b.data,
            &grad_b,
            &mut mb,
            &mut vb,
            step as u32,
            opts.lr,
            opts.weight_decay,
            opts.max_grad_norm,
        );
        last.mlp_experts.bump_revision();
        last.gpu_experts.mlp = None;
    }

    let (final_nll, _) = evaluate_sequences_nll(model, gpu, &seqs, &mut caches, &mut ws)?;
    Ok(LoraTrainReport {
        steps_run: opts.steps,
        trace_count: seqs.len(),
        total_answer_tokens,
        initial_nll,
        final_nll,
        final_grad_norm_a,
        final_grad_norm_b,
    })
}

/// Tokenizes verified self-play traces and trains final-layer LoRA `(A, B)` on GPU.
pub fn train_final_layer_lora_traces(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    tok: &BpeTokenizer,
    traces: &[VerifiedTrace],
    opts: &LoraTrainOptions,
) -> Result<LoraTrainReport, String> {
    let seqs: Vec<(Vec<u32>, Vec<u32>)> = traces
        .iter()
        .map(|t| (tok.encode(&t.prompt), tok.encode(&t.winning_reply)))
        .collect();
    train_final_layer_lora_token_sequences(model, gpu, &seqs, opts)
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
/// 2. Self-play trace collection strictly on `EvalSplit::Train`.
/// 3. Analytical final-layer GPU LoRA `(A, B)` AdamW training.
/// 4. Wave-0 anchor KL check + `Validation` evaluation + Bonferroni-adjusted exact McNemar gate.
/// 5. Atomic persistence to `experts_path` on accept, or exact `(A, B)` rollback on reject.
#[allow(clippy::too_many_arguments)]
pub fn run_self_improve_cycle(
    model: &mut GpuResidentModel,
    gpu: &RocmBackend,
    tok: &BpeTokenizer,
    opts: &SelfImproveCycleOptions,
    baseline_tsv: Option<&Path>,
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

    // Collect verified winning traces strictly from `Train`.
    let traces: TraceBuffer = collect_train_traces(model, gpu, tok, &opts.self_play)?;
    if let Some(p) = save_traces_path {
        save_traces(p, &traces)?;
    }
    if traces.is_empty() {
        return Ok(SelfImproveCycleReport {
            traces_collected: 0,
            train_report: None,
            canary_kl: 0.0,
            mcnemar: None,
            promoted: false,
            reason: "No verified Train traces collected; weights unchanged.".to_string(),
        });
    }

    let prev_slots = model.top_half_expert_slots();
    if prev_slots == 0 {
        model.spawn_zero_init_expert_slot_top_half("self_improve_lora", 8)?;
    }
    let snapshot_ab = match model.snapshot_final_mlp_slot_ab() {
        Some(s) => s,
        None => {
            if prev_slots == 0 {
                model.trim_top_half_expert_slots(0);
            }
            return Err("Failed to snapshot final-layer LoRA weights.".to_string());
        }
    };

    let rollback = |m: &mut GpuResidentModel, snap: &(Vec<f32>, Vec<f32>)| -> Result<(), String> {
        if prev_slots == 0 {
            m.trim_top_half_expert_slots(0);
            Ok(())
        } else {
            m.restore_final_mlp_slot_ab(&snap.0, &snap.1)
        }
    };

    let cycle_res = (|| -> Result<SelfImproveCycleReport, String> {
        let train_report =
            train_final_layer_lora_traces(model, gpu, tok, traces.traces(), &opts.lora)?;

        let post_anchor = anchor_logits_gpu(model, gpu, tok)?;
        let canary_kl = kl_divergence_logits(&wave0_anchor, &post_anchor)?;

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

        let kl_ok = canary_kl <= opts.kl_budget;
        let mcnemar_ok = mc.verdict == McNemarVerdict::SignificantImprovement;

        if kl_ok && mcnemar_ok {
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
            let reason = if !kl_ok {
                format!(
                    "Rolled back: canary KL {:.6} exceeded budget {:.6}.",
                    canary_kl, opts.kl_budget
                )
            } else {
                format!(
                    "Rolled back: Validation McNemar {} (improve={}, regress={}, p_one={:.4}, alpha_adj={:.4}).",
                    mc.verdict.as_str(),
                    mc.counts.improvements,
                    mc.counts.regressions,
                    mc.p_one_sided_improve,
                    opts.alpha / (opts.num_comparisons.max(1) as f64)
                )
            };
            Ok(SelfImproveCycleReport {
                traces_collected: traces.len(),
                train_report: Some(train_report),
                canary_kl,
                mcnemar: Some(mc),
                promoted: false,
                reason,
            })
        }
    })();

    if cycle_res.is_err() {
        let _ = rollback(model, &snapshot_ab);
    }
    cycle_res
}
