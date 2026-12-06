//! M21: Verified-trace self-play buffer & exact analytical LoRA gradient math tests.

use thinking_core::engine::trace_buffer::{
    decode_traces, encode_traces, TraceBuffer, VerifiedTrace,
};

#[test]
fn trace_buffer_deduplicates_upgrades_pairs_and_roundtrips_escaped_tsv() {
    let mut buf = TraceBuffer::new();
    assert!(buf.push(VerifiedTrace {
        task_id: "train-rust-1".into(),
        prompt: "Write a\tfn\nnow".into(),
        winning_reply: "```rust\npub fn f() -> i32 { 1 }\n```".into(),
        losing_reply: None,
    }));
    // Duplicate win without losing_reply is ignored; duplicate with losing_reply upgrades it.
    assert!(!buf.push(VerifiedTrace {
        task_id: "train-rust-1".into(),
        prompt: "Write a\tfn\nnow".into(),
        winning_reply: "```rust\npub fn f() -> i32 { 1 }\n```".into(),
        losing_reply: Some("bad\\code\tattempt".into()),
    }));
    assert_eq!(buf.len(), 1);
    assert_eq!(buf.preference_pair_count(), 1);

    let encoded = encode_traces(&buf);
    let decoded = decode_traces(&encoded).unwrap();
    assert_eq!(decoded, buf);
}

#[test]
fn analytical_lora_ab_and_rmsnorm_gradients_match_finite_differences() {
    use thinking_core::engine::lora_grad::{
        accumulate_lora_ab_grads, adamw_step_clipped, cross_entropy_grad_row, rms_norm_backward,
    };

    let d = 6usize;
    let rank = 3usize;
    let vocab = 5usize;
    let eps = 1e-5f32;
    let target = 2usize;

    let x_base = vec![0.3f32, -0.5, 0.2, 0.7, -0.1, 0.4];
    let h_in = vec![0.4f32, -0.2, 0.6, -0.3, 0.5, 0.1];
    let norm_w = vec![1.1f32, 0.9, 1.05, 0.95, 1.2, 0.85];
    let mut a: Vec<f32> = (0..d * rank).map(|i| ((i as f32 * 0.37).sin()) * 0.2).collect();
    let mut b: Vec<f32> = (0..rank * d).map(|i| ((i as f32 * 0.53).cos()) * 0.15).collect();
    let lm_w: Vec<f32> = (0..vocab * d).map(|i| ((i as f32 * 0.29).sin()) * 0.4).collect();

    let forward_loss_f64 = |a_mat: &[f64], b_mat: &[f64]| -> f64 {
        let mut hidden = vec![0.0f64; rank];
        for i in 0..d {
            for r in 0..rank {
                hidden[r] += (h_in[i] as f64) * a_mat[i * rank + r];
            }
        }
        let mut x_out: Vec<f64> = x_base.iter().map(|&v| v as f64).collect();
        for r in 0..rank {
            for j in 0..d {
                x_out[j] += hidden[r] * b_mat[r * d + j];
            }
        }
        let mean_sq: f64 = x_out.iter().map(|v| v * v).sum::<f64>() / d as f64;
        let rms = (mean_sq + eps as f64).sqrt();
        let normed: Vec<f64> = (0..d).map(|i| x_out[i] / rms * (norm_w[i] as f64)).collect();
        let mut logits = vec![0.0f64; vocab];
        for v in 0..vocab {
            for j in 0..d {
                logits[v] += normed[j] * (lm_w[v * d + j] as f64);
            }
        }
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lse = max + logits.iter().map(|&v| (v - max).exp()).sum::<f64>().ln();
        lse - logits[target]
    };

    // Analytical forward + backward
    let mut hidden = vec![0.0f32; rank];
    for i in 0..d {
        for r in 0..rank {
            hidden[r] += h_in[i] * a[i * rank + r];
        }
    }
    let mut x_out = x_base.clone();
    for r in 0..rank {
        for j in 0..d {
            x_out[j] += hidden[r] * b[r * d + j];
        }
    }
    let mean_sq: f32 = x_out.iter().map(|v| v * v).sum::<f32>() / d as f32;
    let rms = (mean_sq + eps).sqrt();
    let normed: Vec<f32> = (0..d).map(|i| x_out[i] / rms * norm_w[i]).collect();
    let mut logits = vec![0.0f32; vocab];
    for v in 0..vocab {
        for j in 0..d {
            logits[v] += normed[j] * lm_w[v * d + j];
        }
    }
    let (loss0, d_logits) = cross_entropy_grad_row(&logits, target, 1.0).unwrap();
    let mut d_normed = vec![0.0f32; d];
    for v in 0..vocab {
        for j in 0..d {
            d_normed[j] += d_logits[v] * lm_w[v * d + j];
        }
    }
    let d_x_out = rms_norm_backward(&d_normed, &x_out, &norm_w, eps).unwrap();
    let mut grad_a = vec![0.0f32; d * rank];
    let mut grad_b = vec![0.0f32; rank * d];
    accumulate_lora_ab_grads(&h_in, &d_x_out, &a, &b, d, rank, &mut grad_a, &mut grad_b).unwrap();

    // Central finite differences in f64 on every element of A and B (max_rel_err < 1e-4).
    let a_f64: Vec<f64> = a.iter().map(|&v| v as f64).collect();
    let b_f64: Vec<f64> = b.iter().map(|&v| v as f64).collect();
    let h = 1e-6f64;
    for idx in 0..a.len() {
        let mut ap = a_f64.clone();
        let mut am = a_f64.clone();
        ap[idx] += h;
        am[idx] -= h;
        let fd = (forward_loss_f64(&ap, &b_f64) - forward_loss_f64(&am, &b_f64)) / (2.0 * h);
        let err = ((grad_a[idx] as f64) - fd).abs() / fd.abs().max(1e-3);
        assert!(err < 1e-4, "grad_a[{idx}] mismatch: analytical={} fd={} rel_err={err}", grad_a[idx], fd);
    }
    for idx in 0..b.len() {
        let mut bp = b_f64.clone();
        let mut bm = b_f64.clone();
        bp[idx] += h;
        bm[idx] -= h;
        let fd = (forward_loss_f64(&a_f64, &bp) - forward_loss_f64(&a_f64, &bm)) / (2.0 * h);
        let err = ((grad_b[idx] as f64) - fd).abs() / fd.abs().max(1e-3);
        assert!(err < 1e-4, "grad_b[{idx}] mismatch: analytical={} fd={} rel_err={err}", grad_b[idx], fd);
    }

    // AdamW step must strictly decrease loss!
    let mut ma = vec![0.0f32; a.len()];
    let mut va = vec![0.0f32; a.len()];
    let mut mb = vec![0.0f32; b.len()];
    let mut vb = vec![0.0f32; b.len()];
    adamw_step_clipped(&mut a, &grad_a, &mut ma, &mut va, 1, 1e-2, 0.0, 1.0);
    adamw_step_clipped(&mut b, &grad_b, &mut mb, &mut vb, 1, 1e-2, 0.0, 1.0);
    let a_new_f64: Vec<f64> = a.iter().map(|&v| v as f64).collect();
    let b_new_f64: Vec<f64> = b.iter().map(|&v| v as f64).collect();
    let loss1 = forward_loss_f64(&a_new_f64, &b_new_f64) as f32;
    assert!(loss1 < loss0, "AdamW step must decrease loss: {loss0} -> {loss1}");
}
