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

#[test]
fn cpo_simpo_grad_scales_match_f64_central_finite_differences() {
    use thinking_core::engine::cpo_simpo::{cpo_simpo_grad_scales, cpo_simpo_loss};

    let cases = [
        (-12.4f32, 10usize, -18.7f32, 14usize, 2.0f32, 0.5f32, 1.0f32), // positive margin
        (-24.0f32, 12usize, -15.0f32, 15usize, 2.0f32, 0.5f32, 0.5f32), // negative margin
        (-1.0f32, 4usize, -200.0f32, 4usize, 2.5f32, 0.5f32, 1.0f32),   // large positive margin
        (-200.0f32, 4usize, -1.0f32, 4usize, 2.5f32, 0.5f32, 1.0f32),   // large negative margin
    ];
    let h = 1e-5f64;
    let loss_f64 = |cw: f64, w: usize, cl: f64, l: usize, beta: f64, gamma: f64, sft: f64| -> f64 {
        let aw = cw / w as f64;
        let al = cl / l as f64;
        let m = beta * (aw - al) - gamma;
        let pref = if m >= 0.0 {
            (1.0 + (-m).exp()).ln()
        } else {
            -m + (1.0 + m.exp()).ln()
        };
        pref - sft * aw
    };

    for (cw, w, cl, l, beta, gamma, sft) in cases {
        let (loss, win_scale, lose_scale) = cpo_simpo_grad_scales(cw, w, cl, l, beta, gamma, sft);
        let ref_loss = cpo_simpo_loss(cw, w, cl, l, beta, gamma, sft);
        assert!(loss.is_finite() && win_scale.is_finite() && lose_scale.is_finite());
        assert!((loss - ref_loss).abs() < 1e-4, "loss mismatch: {loss} vs {ref_loss}");
        assert!(win_scale >= 0.0 && lose_scale <= 0.0);

        // dL / d(chosen_logp_sum) = -win_scale; dL / d(rejected_logp_sum) = -lose_scale
        let fd_w = (loss_f64(cw as f64 + h, w, cl as f64, l, beta as f64, gamma as f64, sft as f64)
            - loss_f64(cw as f64 - h, w, cl as f64, l, beta as f64, gamma as f64, sft as f64))
            / (2.0 * h);
        let fd_l = (loss_f64(cw as f64, w, cl as f64 + h, l, beta as f64, gamma as f64, sft as f64)
            - loss_f64(cw as f64, w, cl as f64 - h, l, beta as f64, gamma as f64, sft as f64))
            / (2.0 * h);
        let err_w = ((-win_scale as f64) - fd_w).abs() / fd_w.abs().max(1e-3);
        let err_l = ((-lose_scale as f64) - fd_l).abs() / fd_l.abs().max(1e-3);
        assert!(err_w < 1e-5, "win_scale fd mismatch: got {} vs {}", -win_scale, fd_w);
        assert!(err_l < 1e-5, "lose_scale fd mismatch: got {} vs {}", -lose_scale, fd_l);
    }

    // Continuous-loop replay merge/trim + adaptive LR backoff policy.
    use thinking_core::engine::lora_grad::next_cycle_lr;
    let mut b1 = TraceBuffer::new();
    b1.push(VerifiedTrace {
        task_id: "t1".into(),
        prompt: "p1".into(),
        winning_reply: "w1".into(),
        losing_reply: None,
    });
    b1.push(VerifiedTrace {
        task_id: "t2".into(),
        prompt: "p2".into(),
        winning_reply: "w2".into(),
        losing_reply: Some("l2".into()),
    });
    let mut b2 = TraceBuffer::new();
    b2.push(VerifiedTrace {
        task_id: "t1".into(),
        prompt: "p1".into(),
        winning_reply: "w1".into(),
        losing_reply: Some("l1".into()), // upgrades t1
    });
    b2.push(VerifiedTrace {
        task_id: "t3".into(),
        prompt: "p3".into(),
        winning_reply: "w3".into(),
        losing_reply: None,
    });
    assert_eq!(b1.merge(b2), 1);
    assert_eq!(b1.len(), 3);
    assert_eq!(b1.preference_pair_count(), 2);
    b1.trim_keep_recent(10);
    assert_eq!(b1.len(), 3, "trim with max_len >= len is a no-op");
    b1.trim_keep_recent(2);
    assert_eq!(b1.len(), 2);
    assert_eq!(b1.preference_pair_count(), 2, "trim must prioritize paired CPO traces");
    b1.trim_keep_recent(1);
    assert_eq!(b1.len(), 1);
    assert_eq!(b1.traces()[0].task_id, "t2", "trim must keep the most recent paired trace");
    b1.trim_keep_recent(0);
    assert!(b1.is_empty(), "trim(0) must clear the buffer");

    assert!((next_cycle_lr(1e-4, false, false) - 1e-4).abs() < 1e-9);
    assert!((next_cycle_lr(1e-4, true, false) - 7e-5).abs() < 1e-9);
    assert!((next_cycle_lr(1e-4, false, true) - 7e-5).abs() < 1e-9);
    assert!((next_cycle_lr(1.2e-5, true, true) - 1e-5).abs() < 1e-9);
    assert!((next_cycle_lr(5e-6, false, false) - 5e-6).abs() < 1e-10, "preserve valid sub-floor LR");
    assert!((next_cycle_lr(5e-6, true, false) - 5e-6).abs() < 1e-10, "backoff must not raise sub-floor LR");
    assert!((next_cycle_lr(f32::NAN, false, false) - 1e-5).abs() < 1e-9);
    assert!((next_cycle_lr(f32::INFINITY, false, false) - 1e-5).abs() < 1e-9);
    assert!((next_cycle_lr(0.0, false, false) - 1e-5).abs() < 1e-9);
    assert!((next_cycle_lr(-1e-4, false, false) - 1e-5).abs() < 1e-9);
}

#[test]
fn rectangular_lora_ab_gradients_match_finite_differences() {
    use thinking_core::engine::lora_grad::accumulate_lora_ab_grads_rect;

    let (in_dim, out_dim, rank) = (6usize, 4usize, 3usize);
    let h_in = [0.3f32, -0.5, 0.8, -0.2, 0.4, 0.1];
    let d_out = [0.2f32, -0.7, 0.5, 0.9];
    let mut a = vec![0.0f32; in_dim * rank];
    for (i, v) in a.iter_mut().enumerate() {
        *v = ((i as f32) * 0.17 - 0.5) * 0.3;
    }
    let mut b = vec![0.0f32; rank * out_dim];
    for (i, v) in b.iter_mut().enumerate() {
        *v = ((i as f32) * 0.23 - 0.4) * 0.25;
    }
    let loss = |a_m: &[f32], b_m: &[f32]| -> f64 {
        let mut hid = vec![0.0f64; rank];
        for i in 0..in_dim {
            for r in 0..rank {
                hid[r] += (h_in[i] as f64) * (a_m[i * rank + r] as f64);
            }
        }
        let mut s = 0.0f64;
        for j in 0..out_dim {
            let mut y = 0.0f64;
            for r in 0..rank {
                y += hid[r] * (b_m[r * out_dim + j] as f64);
            }
            s += y * (d_out[j] as f64);
        }
        s
    };

    let mut ga = vec![0.0f32; in_dim * rank];
    let mut gb = vec![0.0f32; rank * out_dim];
    accumulate_lora_ab_grads_rect(
        &h_in, &d_out, &a, &b, in_dim, out_dim, rank, &mut ga, &mut gb,
    )
    .unwrap();

    let eps = 1e-4f32;
    for idx in 0..a.len() {
        let orig = a[idx];
        a[idx] = orig + eps;
        let lp = loss(&a, &b);
        a[idx] = orig - eps;
        let lm = loss(&a, &b);
        a[idx] = orig;
        let num = ((lp - lm) / (2.0 * eps as f64)) as f32;
        assert!(
            (ga[idx] - num).abs() < 1e-3,
            "rect grad_a[{idx}] mismatch: analytical={} numeric={}",
            ga[idx],
            num
        );
    }
    for idx in 0..b.len() {
        let orig = b[idx];
        b[idx] = orig + eps;
        let lp = loss(&a, &b);
        b[idx] = orig - eps;
        let lm = loss(&a, &b);
        b[idx] = orig;
        let num = ((lp - lm) / (2.0 * eps as f64)) as f32;
        assert!(
            (gb[idx] - num).abs() < 1e-3,
            "rect grad_b[{idx}] mismatch: analytical={} numeric={}",
            gb[idx],
            num
        );
    }
}

#[test]
fn rms_norm_add_into_rank65_heap_fallback_and_net_gain_gate_contracts() {
    use thinking_core::engine::lora_grad::{
        accumulate_lora_ab_grads_rect, rms_norm_backward, rms_norm_backward_add_into,
        should_promote_net_gain,
    };

    // 1. rms_norm_backward_add_into must accumulate cleanly into a non-zero dst buffer.
    let d_y = [0.4f32, -0.2, 0.7, -0.5];
    let x = [1.2f32, -0.8, 0.3, 0.9];
    let w = [0.9f32, 1.1, 0.8, 1.0];
    let expected = rms_norm_backward(&d_y, &x, &w, 1e-5).unwrap();
    let mut dst = [10.0f32, -5.0, 2.5, 0.25];
    let init = dst;
    rms_norm_backward_add_into(&d_y, &x, &w, 1e-5, &mut dst).unwrap();
    for i in 0..4 {
        assert!((dst[i] - (init[i] + expected[i])).abs() < 1e-6);
    }

    // 2. accumulate_lora_ab_grads_rect with rank=65 (> 64 stack limit) exercises heap fallback.
    let (in_dim, out_dim, rank) = (4usize, 3usize, 65usize);
    let h_in = [0.2f32, -0.3, 0.5, 0.1];
    let d_out = [0.4f32, -0.1, 0.6];
    let a: Vec<f32> = (0..in_dim * rank).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
    let b: Vec<f32> = (0..rank * out_dim).map(|i| ((i % 5) as f32 - 2.0) * 0.04).collect();
    let mut ga = vec![0.0f32; in_dim * rank];
    let mut gb = vec![0.0f32; rank * out_dim];
    accumulate_lora_ab_grads_rect(&h_in, &d_out, &a, &b, in_dim, out_dim, rank, &mut ga, &mut gb)
        .unwrap();
    assert!(ga.iter().all(|v| v.is_finite()) && ga.iter().any(|&v| v.abs() > 1e-6));
    assert!(gb.iter().all(|v| v.is_finite()) && gb.iter().any(|&v| v.abs() > 1e-6));

    // 3. should_promote_net_gain enforces min_net >= 1, regress <= 3, and !sig_regression.
    assert!(should_promote_net_gain(4, 1, false, Some(2)));
    assert!(should_promote_net_gain(5, 3, false, Some(2)));
    assert!(!should_promote_net_gain(6, 4, false, Some(2)), "regress > 3 must block churn");
    assert!(!should_promote_net_gain(3, 2, false, Some(2)), "net +1 < min_net 2 must reject");
    assert!(!should_promote_net_gain(0, 0, false, Some(0)), "Some(0) tie must never promote");
    assert!(!should_promote_net_gain(5, 0, true, Some(2)), "sig regression must never promote");
    assert!(!should_promote_net_gain(10, 0, false, None), "None disables net-gain gate");
}

#[cfg(feature = "rocm")]
#[test]
fn speed_floor_gate_rejects_throughput_regressions() {
    use thinking_core::shell::gpu_lora_train::should_promote_speed;

    assert!(should_promote_speed(90.0, None));
    assert!(should_promote_speed(90.0, Some(90.0)));
    assert!(should_promote_speed(95.0, Some(90.0)));
    assert!(!should_promote_speed(89.99, Some(90.0)));
    assert!(!should_promote_speed(0.0, Some(90.0)));
    assert!(!should_promote_speed(f64::NAN, Some(90.0)));
    assert!(!should_promote_speed(f64::INFINITY, Some(90.0)));
}

#[test]
fn self_play_stats_line_reports_attempts_phases_and_traces() {
    use thinking_core::shell::self_play::{format_self_play_stats, SelfPlayStats};

    let stats = SelfPlayStats {
        attempts: 84,
        solved: 31,
        math_secs: 1.5,
        rust_secs: 2.25,
        poly_secs: 0.5,
        repo_secs: 0.5,
        exact_secs: 0.25,
        context_secs: 0.75,
    };
    let line = format_self_play_stats(6, 32, 40, 9.5, &stats);
    for needle in [
        "samples=6",
        "batch_cap=32",
        "attempts=84",
        "solved=31",
        "traces=40",
        "elapsed=9.50s",
        "math=1.50s",
        "rust=2.25s",
        "poly=0.50s",
        "repo=0.50s",
        "exact=0.25s",
        "context=0.75s",
    ] {
        assert!(line.contains(needle), "missing '{needle}' in: {line}");
    }
}

#[test]
fn locked_test_confirmation_requires_improvement_or_net_gain() {
    use thinking_core::engine::lora_grad::should_confirm_locked_test;

    assert!(should_confirm_locked_test(5, 2, false, false));
    assert!(should_confirm_locked_test(6, 6, false, true));
    assert!(!should_confirm_locked_test(6, 6, false, false));
    assert!(!should_confirm_locked_test(5, 4, false, false));
    assert!(!should_confirm_locked_test(10, 2, true, false));
}


#[test]
fn confirmation_baseline_warning_flags_non_240_sizes() {
    use thinking_core::engine::lora_grad::confirmation_baseline_warning;

    assert!(confirmation_baseline_warning(240).is_none());
    assert!(confirmation_baseline_warning(0).is_none());
    assert!(confirmation_baseline_warning(199).is_some());
    assert!(confirmation_baseline_warning(261).is_some());
}

