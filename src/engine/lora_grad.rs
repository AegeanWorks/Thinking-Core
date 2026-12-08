//! Exact analytical LoRA `(A, B)` backpropagation math, RMSNorm backward, cross-entropy
//! gradient, and clipped AdamW optimizer step (Zero-I/O Functional Core).

/// Computes exact cross-entropy NLL and gradient `scale * (softmax(logits) - one_hot(target))`.
pub fn cross_entropy_grad_row(
    logits: &[f32],
    target_id: usize,
    scale: f32,
) -> Result<(f32, Vec<f32>), String> {
    if logits.is_empty() || target_id >= logits.len() {
        return Err(format!(
            "cross_entropy_grad_row target {target_id} out of bounds (vocab={}).",
            logits.len()
        ));
    }
    if logits.iter().any(|v| !v.is_finite()) {
        return Err("cross_entropy_grad_row received non-finite logits.".to_string());
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    let mut exps = Vec::with_capacity(logits.len());
    for &v in logits {
        let e = ((v - max) as f64).exp();
        exps.push(e);
        sum += e;
    }
    let inv_sum = 1.0 / sum;
    let p_target = (exps[target_id] * inv_sum).max(1e-30);
    let nll = (-p_target.ln()) as f32;
    let mut grad = Vec::with_capacity(logits.len());
    for (i, e) in exps.into_iter().enumerate() {
        let mut p = (e * inv_sum) as f32;
        if i == target_id {
            p -= 1.0;
        }
        grad.push(p * scale);
    }
    Ok((nll, grad))
}

/// Exact analytical backward pass through RMSNorm:
/// `y_i = weight_i * x_i / rms`, `rms = sqrt(mean(x^2) + eps)`.
pub fn rms_norm_backward(d_y: &[f32], x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>, String> {
    let mut d_x = vec![0.0f32; x.len()];
    rms_norm_backward_add_into(d_y, x, weight, eps, &mut d_x)?;
    Ok(d_x)
}

/// Zero-allocation in-place variant of `rms_norm_backward`: adds `d_x` into `dst`.
pub fn rms_norm_backward_add_into(
    d_y: &[f32],
    x: &[f32],
    weight: &[f32],
    eps: f32,
    dst: &mut [f32],
) -> Result<(), String> {
    let d = x.len();
    if d == 0 || d_y.len() != d || weight.len() != d || dst.len() != d {
        return Err(format!(
            "rms_norm_backward_add_into length mismatch: d_y={}, x={}, w={}, dst={}.",
            d_y.len(),
            x.len(),
            weight.len(),
            dst.len()
        ));
    }
    let mean_sq = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (d as f64);
    let inv_rms = 1.0 / (mean_sq + eps as f64).sqrt();
    let dot_dy_w_x: f64 = d_y
        .iter()
        .zip(weight.iter())
        .zip(x.iter())
        .map(|((&dy, &w), &xv)| (dy as f64) * (w as f64) * (xv as f64))
        .sum();
    let coeff = (dot_dy_w_x * inv_rms * inv_rms) / (d as f64);
    for i in 0..d {
        let g = inv_rms * ((d_y[i] as f64) * (weight[i] as f64) - (x[i] as f64) * coeff);
        dst[i] += g as f32;
    }
    Ok(())
}

/// Accumulates exact analytical LoRA `(dA, dB)` gradients for one token row with square dims:
/// `delta = (h_in[d] @ A[d, r]) @ B[r, d]`.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_lora_ab_grads(
    h_in: &[f32],
    d_out: &[f32],
    a: &[f32],
    b: &[f32],
    d: usize,
    rank: usize,
    grad_a: &mut [f32],
    grad_b: &mut [f32],
) -> Result<(), String> {
    accumulate_lora_ab_grads_rect(h_in, d_out, a, b, d, d, rank, grad_a, grad_b)
}

/// Accumulates exact analytical LoRA `(dA, dB)` gradients for one token row with rectangular dims:
/// `delta = (h_in[in_dim] @ A[in_dim, r]) @ B[r, out_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_lora_ab_grads_rect(
    h_in: &[f32],
    d_out: &[f32],
    a: &[f32],
    b: &[f32],
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    grad_a: &mut [f32],
    grad_b: &mut [f32],
) -> Result<(), String> {
    if h_in.len() != in_dim
        || d_out.len() != out_dim
        || a.len() != in_dim * rank
        || b.len() != rank * out_dim
        || grad_a.len() != in_dim * rank
        || grad_b.len() != rank * out_dim
    {
        return Err("accumulate_lora_ab_grads shape mismatch.".to_string());
    }
    // 1. hidden[r] = sum_i h_in[i] * A[i, r] (stack-allocated for rank <= 64, zero heap churn)
    let mut hidden_stack = [0.0f32; 64];
    let mut hidden_heap;
    let hidden: &mut [f32] = if rank <= 64 {
        &mut hidden_stack[..rank]
    } else {
        hidden_heap = vec![0.0f32; rank];
        &mut hidden_heap
    };
    for i in 0..in_dim {
        let hi = h_in[i];
        let a_row = &a[i * rank..(i + 1) * rank];
        for r in 0..rank {
            hidden[r] += hi * a_row[r];
        }
    }
    // 2. grad_b[r, j] += hidden[r] * d_out[j], and d_hidden[r] = sum_j d_out[j] * B[r, j]
    let mut d_hidden_stack = [0.0f32; 64];
    let mut d_hidden_heap;
    let d_hidden: &mut [f32] = if rank <= 64 {
        &mut d_hidden_stack[..rank]
    } else {
        d_hidden_heap = vec![0.0f32; rank];
        &mut d_hidden_heap
    };
    for r in 0..rank {
        let hr = hidden[r];
        let b_row = &b[r * out_dim..(r + 1) * out_dim];
        let gb_row = &mut grad_b[r * out_dim..(r + 1) * out_dim];
        let mut dh = 0.0f32;
        for j in 0..out_dim {
            let dj = d_out[j];
            gb_row[j] += hr * dj;
            dh += dj * b_row[j];
        }
        d_hidden[r] = dh;
    }
    // 3. grad_a[i, r] += h_in[i] * d_hidden[r]
    for i in 0..in_dim {
        let hi = h_in[i];
        let ga_row = &mut grad_a[i * rank..(i + 1) * rank];
        for r in 0..rank {
            ga_row[r] += hi * d_hidden[r];
        }
    }
    Ok(())
}

/// Global-L2-norm gradient clipping + decoupled AdamW update on one parameter slice.
#[allow(clippy::too_many_arguments)]
pub fn adamw_step_clipped(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    step: u32,
    lr: f32,
    weight_decay: f32,
    max_grad_norm: f32,
) -> f32 {
    let n = param.len().min(grad.len()).min(m.len()).min(v.len());
    if n == 0 || !lr.is_finite() || !weight_decay.is_finite() {
        return 0.0;
    }
    let norm_sq: f64 = grad[..n]
        .iter()
        .filter(|g| g.is_finite())
        .map(|&g| (g as f64) * (g as f64))
        .sum();
    let norm = norm_sq.sqrt() as f32;
    let clip_scale = if max_grad_norm > 0.0 && norm.is_finite() && norm > max_grad_norm {
        max_grad_norm / norm
    } else {
        1.0
    };
    const BETA1: f32 = 0.9;
    const BETA2: f32 = 0.999;
    const EPS: f32 = 1e-8;
    let t = step.max(1) as i32;
    let bc1 = 1.0 - BETA1.powi(t);
    let bc2 = 1.0 - BETA2.powi(t);

    for i in 0..n {
        let g = grad[i] * clip_scale;
        if !g.is_finite() {
            continue;
        }
        m[i] = BETA1 * m[i] + (1.0 - BETA1) * g;
        v[i] = BETA2 * v[i] + (1.0 - BETA2) * g * g;
        let m_hat = m[i] / bc1;
        let v_hat = v[i] / bc2;
        param[i] -= lr * (m_hat / (v_hat.sqrt() + EPS) + weight_decay * param[i]);
    }
    norm
}

/// Adaptive learning-rate backoff policy for continuous multi-cycle self-improvement:
/// multiplies `current_lr` by `0.7` (with floor `1e-5`) after a KL budget overflow or
/// statistically significant Validation regression; preserves `current_lr` otherwise.
pub fn next_cycle_lr(current_lr: f32, kl_exceeded: bool, regressed: bool) -> f32 {
    const LR_FLOOR: f32 = 1e-5;
    if !current_lr.is_finite() || current_lr <= 0.0 {
        return LR_FLOOR;
    }
    if kl_exceeded || regressed {
        (current_lr * 0.7).max(LR_FLOOR.min(current_lr))
    } else {
        current_lr
    }
}

/// Inner-loop net-gain promotion policy for multi-cycle continuous self-improvement.
///
/// Requires `min_net >= 1`, no statistically significant regression, `regressions <= 3`
/// (anti-churn cap), and `improvements >= regressions + min_net`.
pub fn should_promote_net_gain(
    improvements: usize,
    regressions: usize,
    is_sig_regression: bool,
    min_net: Option<usize>,
) -> bool {
    min_net.is_some_and(|n| {
        n >= 1
            && !is_sig_regression
            && regressions <= 3
            && improvements >= regressions.saturating_add(n)
    })
}

/// LockedTest confirmation for a dev-gate promotion: accept a significant improvement or the
/// same net-gain rule, and always reject a significant regression.
pub fn should_confirm_locked_test(
    improvements: usize,
    regressions: usize,
    is_sig_regression: bool,
    is_sig_improvement: bool,
) -> bool {
    is_sig_improvement
        || should_promote_net_gain(improvements, regressions, is_sig_regression, Some(2))
}

/// Returns a warning when the confirmation baseline size is inconsistent with the
/// 240-task LockedTest suite. Empty baselines are handled by the caller.
pub fn confirmation_baseline_warning(len: usize) -> Option<String> {
    if len != 0 && !(200..=260).contains(&len) {
        Some(format!(
            "LockedTest confirmation baseline has {len} tasks; expected about 240."
        ))
    } else {
        None
    }
}
