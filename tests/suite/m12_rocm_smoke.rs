//! Live AMD ROCm GPU smoke tests (`--features rocm`).
//!
//! Runs on real AMD Radeon RX 9060 XT 16 GB (`gfx1200`) inside WSL2 Ubuntu 24.04
//! (`librocdxg` + `libamdhip64` + `librocblas`). Verifies:
//! 1. Hardware detection & ~16 GB VRAM query via HIP.
//! 2. Exact `rocblas_sgemm` numerical parity with `CpuBackend::matmul` (<1e-4).
//! 3. Live `ThinkingCoreModel` forward + `LiveCoreSession` Wave 0 -> Wave 1
//!    commit and `WaveChain` rollback executing on `RocmBackend`.

use thinking_core::backend::{CpuBackend, Tensor2D, TensorBackend};
use thinking_core::backend_rocm::{rocm_device_info, GpuBf16Matrix, RocmBackend};
use thinking_core::engine::live_session::{LiveCoreSession, LiveInvariantGuard, LiveUpdateOutcome};
use thinking_core::engine::wave_chain::VerificationTier;
use thinking_core::eval::gates::Tier1KlGate;
use thinking_core::model::loader::{bf16_to_f32, f32_to_bf16};
use thinking_core::model::parts::ThinkingCoreModel;
use thinking_core::types::{ModelConfig, PreferencePair};

#[test]
fn rocm_detects_gpu_and_vram() {
    let info = rocm_device_info().expect("ROCm GPU device 0 must be reachable");
    assert_eq!(info.device_id, 0);
    assert!(!info.name.is_empty(), "GPU name should be non-empty");
    // RX 9060 XT has 16 GB VRAM (> 8 GiB threshold guards against bogus 0/small values).
    assert!(
        info.total_vram_bytes >= 8 * 1024 * 1024 * 1024,
        "expected >= 8 GiB VRAM, got {} bytes on {}",
        info.total_vram_bytes,
        info.name
    );
    assert!(
        info.free_vram_bytes > 0 && info.free_vram_bytes <= info.total_vram_bytes,
        "free VRAM {} out of bounds for total {}",
        info.free_vram_bytes,
        info.total_vram_bytes
    );
}

#[test]
fn rocm_sgemm_matches_cpu_matmul_within_tolerance() {
    let gpu = RocmBackend::new().expect("RocmBackend::new failed");
    assert_eq!(gpu.name(), "rocm-rocblas-gpu");

    // Non-square sizes catch row-major/column-major stride bugs immediately.
    let a = Tensor2D::seeded(17, 64, 101, 0.4);
    let b = Tensor2D::seeded(64, 29, 202, 0.4);

    let cpu_out = CpuBackend.matmul(&a, &b).unwrap();
    let gpu_out = gpu.matmul(&a, &b).unwrap();

    let diff = cpu_out.max_abs_diff(&gpu_out).unwrap();
    assert!(
        diff < 1e-4,
        "rocBLAS SGEMM diverged from CPU reference: max_abs_diff={diff}"
    );
}

#[test]
fn rocm_runs_live_micro_wave_commit_and_rollback() {
    let gpu = RocmBackend::new().expect("RocmBackend::new failed");
    let cfg = ModelConfig::micro_test();
    let mut model = ThinkingCoreModel::new_seeded(cfg.clone(), 4, 2);

    let anchors = vec![(
        "rocm-anchor-1".to_string(),
        Tensor2D::seeded(4, cfg.hidden_size, 77, 0.5),
    )];
    let gate = Tier1KlGate::build(&gpu, &mut model, &anchors, 0.05, 3).unwrap();
    let mut session = LiveCoreSession::new(model, gate, LiveInvariantGuard::default_v10(), 32);

    session.enqueue_verified_work(PreferencePair {
        task_id: "rocm-wave-1".into(),
        prompt: "optimize kernel".into(),
        chosen_response: "<think>verify strides</think>ok".into(),
        rejected_response: "<think>guess</think>bad".into(),
        surprise: 1.0,
    });

    let kv_epoch_before = session.kv_epoch;
    let outcome = session
        .run_live_micro_wave(&gpu, 0.02, |m, opt| {
            let top = m.blocks.len() - 1;
            m.blocks[top].mlp_experts.experts[0].b.data[0] += 0.001;
            opt.step += 1;
        })
        .unwrap();

    assert!(matches!(
        outcome,
        LiveUpdateOutcome::Committed { weight_version: 1, .. }
    ));
    assert_eq!(session.kv_epoch, kv_epoch_before);
    assert_eq!(session.weight_version, 1);

    // Verify anchor-pinned rollback back to Wave 0 succeeds cleanly.
    let rb = session
        .rollback_quality_to_verified(VerificationTier::Tier2Milestone)
        .unwrap();
    assert_eq!(rb.restored_version, 0);
    assert_eq!(session.weight_version, 0);
}

#[test]
fn rocm_bf16_gemm_ex_matches_cpu_reference() {
    let gpu = RocmBackend::new().expect("RocmBackend::new failed");
    // X [7, 64] * W^T where W is [32, 64] in HuggingFace BF16 row-major layout.
    let x = Tensor2D::seeded(7, 64, 303, 0.5);
    let w_f32 = Tensor2D::seeded(32, 64, 404, 0.5);

    let mut w_raw = Vec::with_capacity(w_f32.data.len() * 2);
    let mut w_q = Vec::with_capacity(w_f32.data.len());
    for &v in &w_f32.data {
        let bits = f32_to_bf16(v);
        w_raw.extend_from_slice(&bits.to_le_bytes());
        w_q.push(bf16_to_f32(bits));
    }
    let x_q = Tensor2D::new(
        x.rows,
        x.cols,
        x.data.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect(),
    )
    .unwrap();
    let w_q_t = Tensor2D::new(32, 64, w_q).unwrap().transpose();

    let cpu_ref = CpuBackend.matmul(&x_q, &w_q_t).unwrap();
    let gpu_w = GpuBf16Matrix::from_bf16_bytes(&w_raw, 32, 64).unwrap();
    let gpu_out = gpu.linear_bf16(&x, &gpu_w).unwrap();

    let diff = cpu_ref.max_abs_diff(&gpu_out).unwrap();
    assert!(
        diff < 1e-3,
        "rocblas_gemm_ex(BF16->F32) diverged from CPU reference: max_abs_diff={diff}"
    );
}

#[test]
fn rocm_fused_hip_kernels_match_cpu_reference() {
    let gpu = RocmBackend::new().expect("RocmBackend::new failed");

    // 1. RMSNorm -> BF16
    let x = Tensor2D::seeded(5, 128, 501, 1.0);
    let w: Vec<f32> = (0..128).map(|i| 0.5 + (i as f32) * 0.01).collect();
    let cpu_rn = CpuBackend.rms_norm(&x, &w, 1e-6).unwrap();
    let gpu_rn = gpu.kernel_rms_norm_bf16_parity(&x, &w, 1e-6).unwrap();
    let rn_diff = cpu_rn.max_abs_diff(&gpu_rn).unwrap();
    assert!(rn_diff < 2e-2, "HIP RMSNorm BF16 diverged: {rn_diff}");

    // 2. SwiGLU -> BF16
    let g = Tensor2D::seeded(4, 256, 601, 1.5);
    let u = Tensor2D::seeded(4, 256, 602, 1.5);
    let cpu_silu = CpuBackend.silu(&g);
    let cpu_swiglu = Tensor2D::new(
        4,
        256,
        cpu_silu
            .data
            .iter()
            .zip(u.data.iter())
            .map(|(a, b)| a * b)
            .collect(),
    )
    .unwrap();
    let gpu_swiglu = gpu.kernel_swiglu_bf16_parity(&g, &u).unwrap();
    let sw_diff = cpu_swiglu.max_abs_diff(&gpu_swiglu).unwrap();
    assert!(sw_diff < 2e-2, "HIP SwiGLU BF16 diverged: {sw_diff}");

    // 3. Argmax over 128,256 logits (SmolLM3-3B vocab size!) + single-NaN rejection (Finding #8)
    let mut logits = vec![-1.0f32; 128_256];
    logits[99_991] = 12.75;
    let idx = gpu.kernel_argmax_parity(&logits).unwrap();
    assert_eq!(idx, 99_991);

    logits[42_000] = f32::NAN;
    assert!(
        gpu.kernel_argmax_parity(&logits).is_err(),
        "GPU argmax must reject any NaN logit"
    );
}

#[test]
fn rocm_gpu_expert_delta_and_kv_reset_work_end_to_end() {
    use thinking_core::backend_rocm::{DeviceBuf, GpuLayerKvCache, GpuTransformerBlock, GpuWorkspace};
    use thinking_core::model::gated_experts::GatedExpertBank;

    let gpu = RocmBackend::new().expect("RocmBackend::new failed");
    let cfg = ModelConfig::micro_test(); // d=32, 4 Q / 2 KV, head_dim=8, inter=64
    let d = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;

    let make_bf16_mat = |rows: usize, cols: usize, seed: u64| {
        let t = Tensor2D::seeded(rows, cols, seed, 0.05);
        let mut raw = Vec::with_capacity(t.data.len() * 2);
        for &v in &t.data {
            raw.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        GpuBf16Matrix::from_bf16_bytes(&raw, rows, cols).unwrap()
    };

    let mut block = GpuTransformerBlock {
        layer_idx: 0,
        num_q_heads: cfg.num_attention_heads,
        num_kv_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        rope_theta: cfg.rope_theta,
        rms_norm_eps: cfg.rms_norm_eps,
        use_rope: true,
        norm1_gpu: DeviceBuf::from_f32_slice(&vec![1.0; d]).unwrap(),
        norm2_gpu: DeviceBuf::from_f32_slice(&vec![1.0; d]).unwrap(),
        w_q: make_bf16_mat(q_dim, d, 11),
        w_k: make_bf16_mat(kv_dim, d, 12),
        w_v: make_bf16_mat(kv_dim, d, 13),
        w_o: make_bf16_mat(d, q_dim, 14),
        w_gate: make_bf16_mat(inter, d, 15),
        w_up: make_bf16_mat(inter, d, 16),
        w_down: make_bf16_mat(d, inter, 17),
        q_experts: GatedExpertBank::new(d, q_dim, 4, 2, 1),
        o_experts: GatedExpertBank::new(q_dim, d, 4, 2, 1),
        mlp_experts: GatedExpertBank::new(d, d, 4, 2, 1),
    };

    let mut cache = GpuLayerKvCache::allocate(32, kv_dim).unwrap();
    let ws = GpuWorkspace::allocate(&cfg, 4).unwrap();
    let x = Tensor2D::seeded(3, d, 99, 0.5);

    // Run 3 tokens -> seq_len == 3, then reuse cache from start_pos=0 with 1 token -> seq_len resets to 1!
    assert!(!block.mlp_experts.has_nonzero_output());
    block.forward_in_place_gpu(&gpu, 3, 0, &mut cache, &ws).unwrap();
    assert_eq!(cache.seq_len, 3);
    block.forward_in_place_gpu(&gpu, 1, 0, &mut cache, &ws).unwrap();
    assert_eq!(cache.seq_len, 1, "start_pos=0 must reset stale KV seq_len");

    // Now activate a non-zero expert weight and confirm has_nonzero_output + routing_hits update!
    block.mlp_experts.experts[0].b.data[0] = 0.25;
    assert!(block.mlp_experts.has_nonzero_output());
    let hits_before = block.mlp_experts.experts[0].meta.routing_hits;
    block.forward_in_place_gpu(&gpu, x.rows, 0, &mut cache, &ws).unwrap();
    assert!(block.mlp_experts.experts[0].meta.routing_hits > hits_before);
}
