use thinking_core::backend::{CpuBackend, Tensor2D, TensorBackend};
use thinking_core::types::ModelConfig;

#[test]
fn smollm3_kv_budget_and_nope_schedule_match_v10_math() {
    let cfg = ModelConfig::smollm3_3b();
    // 36 layers * 2 (K+V) * 4 KV heads * 128 dim * 1 byte = 36,864 bytes/tok (36 KB/tok)
    assert_eq!(cfg.kv_bytes_per_token(1), 36_864);
    assert_eq!(cfg.kv_bytes_per_token(2), 73_728);

    // Every 4th layer (index 3, 7, 11, ...) omits RoPE (NoPE).
    assert!(cfg.uses_rope(0));
    assert!(cfg.uses_rope(1));
    assert!(cfg.uses_rope(2));
    assert!(!cfg.uses_rope(3));
    assert!(cfg.uses_rope(4));
    assert!(!cfg.uses_rope(7));
}

#[test]
fn split_kv_lse_matches_full_concatenated_sdpa_exactly() {
    let b = CpuBackend;
    let t_pre = 6;
    let t_suf = 4;
    let d = 8;

    let q = Tensor2D::seeded(t_suf, d, 11, 0.5);
    let k_pre = Tensor2D::seeded(t_pre, d, 22, 0.5);
    let v_pre = Tensor2D::seeded(t_pre, d, 33, 0.5);
    let k_suf = Tensor2D::seeded(t_suf, d, 44, 0.5);
    let v_suf = Tensor2D::seeded(t_suf, d, 55, 0.5);

    // Reference: concatenate [prefix; suffix] and run causal SDPA starting at offset t_pre.
    let mut k_all_data = k_pre.data.clone();
    k_all_data.extend_from_slice(&k_suf.data);
    let k_all = Tensor2D::new(t_pre + t_suf, d, k_all_data).unwrap();

    let mut v_all_data = v_pre.data.clone();
    v_all_data.extend_from_slice(&v_suf.data);
    let v_all = Tensor2D::new(t_pre + t_suf, d, v_all_data).unwrap();

    let ref_out = b.sdpa(&q, &k_all, &v_all, Some(t_pre)).unwrap();
    let split_out = b
        .split_kv_lse(&q, &k_pre, &v_pre, &k_suf, &v_suf, true)
        .unwrap();

    let diff = ref_out.max_abs_diff(&split_out).unwrap();
    assert!(
        diff < 1e-5,
        "Split-KV LSE diverged from full concatenated SDPA: max_abs_diff={diff}"
    );
}

#[test]
fn cpu_backend_rms_norm_and_softmax_invariants() {
    let b = CpuBackend;
    let x = Tensor2D::seeded(3, 8, 99, 1.0);
    let w = vec![1.0; 8];
    let normed = b.rms_norm(&x, &w, 1e-6).unwrap();
    for r in 0..normed.rows {
        let mean_sq: f32 = (0..normed.cols).map(|c| normed.get(r, c).powi(2)).sum::<f32>() / 8.0;
        assert!((mean_sq - 1.0).abs() < 1e-3, "RMS norm row {r} mean_sq={mean_sq}");
    }

    let probs = b.softmax_rows(&x);
    let log_probs = b.log_softmax_rows(&x);
    for r in 0..probs.rows {
        let sum: f32 = (0..probs.cols).map(|c| probs.get(r, c)).sum();
        assert!((sum - 1.0).abs() < 1e-5);
        for c in 0..probs.cols {
            let diff = (probs.get(r, c).ln() - log_probs.get(r, c)).abs();
            assert!(diff < 1e-5);
        }
    }
}
