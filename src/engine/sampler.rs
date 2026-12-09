//! Deterministic greedy & top-p nucleus token sampler (Functional Core — zero I/O).

/// Sampling configuration for autoregressive decoding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// `<= 0.0` selects deterministic greedy argmax.
    pub temperature: f32,
    /// Nucleus cumulative probability mass in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Deterministic xorshift64 seed for reproducible sampling.
    pub seed: u64,
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            seed: 42,
        }
    }
}

fn next_unit_f32(seed: u64, step: usize) -> f32 {
    let mut s = seed.wrapping_add((step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    if s == 0 {
        s = 0xD1B5_4A32_D192_ED03;
    }
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    ((s >> 40) as f32) / ((1u32 << 24) as f32)
}

/// Samples the next token ID from a single-row logits slice `[vocab_size]`.
pub fn sample_next_token(
    logits: &[f32],
    params: &SamplingParams,
    step: usize,
) -> Result<u32, String> {
    if logits.is_empty() {
        return Err("Cannot sample from empty logits slice.".to_string());
    }
    if !params.temperature.is_finite() || !params.top_p.is_finite() {
        return Err("Sampling parameters must be finite (non-NaN).".to_string());
    }

    // Greedy argmax (also fallback if top_p <= 0).
    if params.temperature <= 0.0 || params.top_p <= 0.0 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_nan() {
                return Err(format!("NaN logit detected at token index {i}."));
            }
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return Ok(best_idx as u32);
    }

    let inv_t = 1.0 / params.temperature;
    let mut max_l = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            return Err(format!("NaN logit detected at token index {i}."));
        }
        let scaled = v * inv_t;
        if scaled > max_l {
            max_l = scaled;
        }
    }

    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, (v * inv_t - max_l).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    if sum <= 0.0 || !sum.is_finite() {
        return Err("Softmax normalization collapsed to non-finite/zero sum.".to_string());
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }

    probs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let top_p = params.top_p.clamp(1e-6, 1.0);
    let mut cum = 0.0f32;
    let mut cutoff = probs.len();
    for (idx, (_, p)) in probs.iter().enumerate() {
        cum += *p;
        if cum >= top_p {
            cutoff = idx + 1;
            break;
        }
    }
    let slice = &probs[..cutoff.max(1)];
    let norm: f32 = slice.iter().map(|(_, p)| *p).sum();
    let r = next_unit_f32(params.seed, step) * norm;
    let mut acc = 0.0f32;
    for &(tok, p) in slice {
        acc += p;
        if acc >= r {
            return Ok(tok as u32);
        }
    }
    Ok(slice[0].0 as u32)
}
