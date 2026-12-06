//! Length-normalized CPO-SimPO loss, chunked Cut-Cross-Entropy, length-bucket
//! assignment (preserving AOTriton Flash SDPA), and closest-prefix hard-negative mining.

use crate::backend::{Tensor2D, TensorBackend};
use crate::types::Rollout;

/// Computes length-normalized CPO-SimPO loss (reference-model-free):
/// `L = -ln(sigmoid(beta * (avg_logp_w - avg_logp_l) - gamma)) - sft_weight * avg_logp_w`.
pub fn cpo_simpo_loss(
    chosen_logp_sum: f32,
    chosen_len: usize,
    rejected_logp_sum: f32,
    rejected_len: usize,
    beta: f32,
    gamma: f32,
    sft_weight: f32,
) -> f32 {
    let avg_w = chosen_logp_sum / (chosen_len.max(1) as f32);
    let avg_l = rejected_logp_sum / (rejected_len.max(1) as f32);
    let margin = beta * (avg_w - avg_l) - gamma;
    // Numerically stable -ln(sigmoid(margin)) = ln(1 + exp(-margin)).
    let pref_loss = if margin >= 0.0 {
        (1.0 + (-margin).exp()).ln()
    } else {
        -margin + (1.0 + margin.exp()).ln()
    };
    let sft_loss = -sft_weight * avg_w;
    pref_loss + sft_loss
}

/// Computes `(loss, win_token_scale, lose_token_scale)` for exact analytical CPO-SimPO backprop:
/// - For each winning token `k`: `dL / d(logits_k) = win_token_scale * (softmax(logits_k) - one_hot(target_k))`
/// - For each losing token `k`:  `dL / d(logits_k) = lose_token_scale * (softmax(logits_k) - one_hot(target_k))`
///
/// Since `dL/d(logp_w) = -(beta * sigmoid(-margin) + sft_weight) / W` and `d(-logp_w)/d(logits) = softmax - one_hot`,
/// `win_token_scale = (beta * sigmoid(-margin) + sft_weight) / W >= 0` (CE descent on winning tokens) and
/// `lose_token_scale = -(beta * sigmoid(-margin)) / L <= 0` (bounded CE ascent on losing tokens).
pub fn cpo_simpo_grad_scales(
    chosen_logp_sum: f32,
    chosen_len: usize,
    rejected_logp_sum: f32,
    rejected_len: usize,
    beta: f32,
    gamma: f32,
    sft_weight: f32,
) -> (f32, f32, f32) {
    let w = chosen_len.max(1) as f64;
    let l = rejected_len.max(1) as f64;
    let avg_w = (chosen_logp_sum as f64) / w;
    let avg_l = (rejected_logp_sum as f64) / l;
    let beta64 = beta as f64;
    let margin = beta64 * (avg_w - avg_l) - (gamma as f64);
    let (pref_loss, sig_neg) = if margin >= 0.0 {
        let e = (-margin).exp();
        ((1.0 + e).ln(), e / (1.0 + e))
    } else {
        let e = margin.exp();
        (-margin + (1.0 + e).ln(), 1.0 / (1.0 + e))
    };
    let loss = (pref_loss - (sft_weight as f64) * avg_w) as f32;
    let win_scale = ((beta64 * sig_neg + (sft_weight as f64)) / w) as f32;
    let lose_scale = (-(beta64 * sig_neg) / l) as f32;
    (loss, win_scale, lose_scale)
}

/// Computes exact mean negative log-likelihood in chunks of `chunk_tokens` without
/// ever materializing the full `[seq_len, vocab_size]` logits tensor.
pub fn chunked_cross_entropy_nll<B: TensorBackend>(
    backend: &B,
    hidden: &Tensor2D,
    lm_head: &Tensor2D,
    target_ids: &[usize],
    chunk_tokens: usize,
) -> Result<f32, String> {
    if hidden.rows != target_ids.len() {
        return Err(format!(
            "chunked_cross_entropy_nll length mismatch: {} hidden rows vs {} targets",
            hidden.rows,
            target_ids.len()
        ));
    }
    if target_ids.is_empty() {
        return Ok(0.0);
    }
    let step = chunk_tokens.max(1);
    let mut total_nll = 0.0f32;
    let mut start = 0usize;

    while start < hidden.rows {
        let end = (start + step).min(hidden.rows);
        let rows = end - start;
        let slice = hidden.data[start * hidden.cols..end * hidden.cols].to_vec();
        let h_chunk = Tensor2D::new(rows, hidden.cols, slice)?;
        let logits_chunk = backend.matmul(&h_chunk, lm_head)?;
        let log_probs = backend.log_softmax_rows(&logits_chunk);

        for (local_r, &tid) in target_ids[start..end].iter().enumerate() {
            if tid >= log_probs.cols {
                return Err(format!("target token id {tid} out of vocab bounds {}", log_probs.cols));
            }
            total_nll -= log_probs.get(local_r, tid);
        }
        start = end;
    }
    Ok(total_nll / (target_ids.len() as f32))
}

/// Assigns a sequence length to the smallest fixed causal bucket (`512`, `1024`,
/// `2048`, `4096`) so `is_causal=true` Flash SDPA stays enabled with zero dense masks.
pub fn assign_length_bucket(seq_len: usize) -> usize {
    for bucket in [512usize, 1024, 2048, 4096] {
        if seq_len <= bucket {
            return bucket;
        }
    }
    seq_len.next_power_of_two()
}

/// Selects the failing rollout that shares the longest common word/token prefix
/// with the winning `<think>` trace (focuses gradients right at the reasoning error).
pub fn mine_closest_prefix_negative<'a>(
    winner: &Rollout,
    losers: &'a [Rollout],
) -> Option<&'a Rollout> {
    let win_words: Vec<&str> = winner.think_trace.split_whitespace().collect();
    losers.iter().max_by_key(|cand| {
        let common = win_words
            .iter()
            .zip(cand.think_trace.split_whitespace())
            .take_while(|(a, b)| **a == *b)
            .count();
        common
    })
}
