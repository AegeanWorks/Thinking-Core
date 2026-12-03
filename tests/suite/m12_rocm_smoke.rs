//! Live AMD ROCm GPU smoke tests (`--features rocm`).
//!
//! Runs on real AMD Radeon RX 9060 XT 16 GB (`gfx1200`) inside WSL2 Ubuntu 24.04
//! (`librocdxg` + `libamdhip64` + `librocblas`). Verifies:
//! 1. Hardware detection & ~16 GB VRAM query via HIP.
//! 2. Exact `rocblas_sgemm` numerical parity with `CpuBackend::matmul` (<1e-4).
//! 3. Live `ThinkingCoreModel` forward + `LiveCoreSession` Wave 0 -> Wave 1
//!    commit and `WaveChain` rollback executing on `RocmBackend`.

use std::sync::Mutex;

use thinking_core::backend::{CpuBackend, Tensor2D, TensorBackend};
use thinking_core::backend_rocm::{rocm_device_info, GpuBf16Matrix, RocmBackend};
use thinking_core::engine::live_session::{LiveCoreSession, LiveInvariantGuard, LiveUpdateOutcome};
use thinking_core::engine::wave_chain::VerificationTier;
use thinking_core::eval::gates::Tier1KlGate;
use thinking_core::model::loader::{bf16_to_f32, f32_to_bf16};
use thinking_core::model::parts::ThinkingCoreModel;
use thinking_core::types::{ModelConfig, PreferencePair};

/// Serializes live GPU tests so parallel `cargo test` threads never race on HIP stream capture
/// or concurrent `rocblas_destroy_handle` teardown.
static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn rocm_detects_gpu_and_vram() {
    let _g = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
    let _g = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
    let _g = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
    let _g = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
    let _g = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
fn rocm_gpu_expert_delta_kv_reset_and_hip_graph_parity() {
    let _g = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use thinking_core::backend_rocm::{
        DeviceBuf, GpuLayerKvCache, GpuResidentModel, GpuTransformerBlock, GpuWorkspace,
    };
    use thinking_core::model::gated_experts::GatedExpertBank;

    let gpu = RocmBackend::new().expect("RocmBackend::new failed");
    let cfg = ModelConfig::micro_test(); // d=32, 4 Q / 2 KV, head_dim=8, inter=64, vocab=64
    let d = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;

    let make_bf16_raw = |rows: usize, cols: usize, seed: u64| {
        let t = Tensor2D::seeded(rows, cols, seed, 0.05);
        let mut raw = Vec::with_capacity(t.data.len() * 2);
        for &v in &t.data {
            raw.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        raw
    };

    let make_block = |layer_idx: usize| {
        let rq = make_bf16_raw(q_dim, d, 11 + layer_idx as u64);
        let rk = make_bf16_raw(kv_dim, d, 12 + layer_idx as u64);
        let rv = make_bf16_raw(kv_dim, d, 13 + layer_idx as u64);
        let w_qkv = GpuBf16Matrix::from_concat_bf16_bytes(&[(&rq, q_dim), (&rk, kv_dim), (&rv, kv_dim)], d).unwrap();
        let rg = make_bf16_raw(inter, d, 15 + layer_idx as u64);
        let ru = make_bf16_raw(inter, d, 16 + layer_idx as u64);
        let w_gate_up = GpuBf16Matrix::from_concat_bf16_bytes(&[(&rg, inter), (&ru, inter)], d).unwrap();
        GpuTransformerBlock {
            layer_idx,
            num_q_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rope_theta: cfg.rope_theta,
            rms_norm_eps: cfg.rms_norm_eps,
            use_rope: cfg.uses_rope(layer_idx),
            norm1_gpu: DeviceBuf::from_f32_slice(&vec![1.0; d]).unwrap(),
            norm2_gpu: DeviceBuf::from_f32_slice(&vec![1.0; d]).unwrap(),
            w_qkv,
            w_o: GpuBf16Matrix::from_bf16_bytes(&make_bf16_raw(d, q_dim, 14 + layer_idx as u64), d, q_dim).unwrap(),
            w_gate_up,
            w_down: GpuBf16Matrix::from_bf16_bytes(&make_bf16_raw(d, inter, 17 + layer_idx as u64), d, inter).unwrap(),
            q_experts: GatedExpertBank::new(d, q_dim, 4, 2, 1),
            o_experts: GatedExpertBank::new(q_dim, d, 4, 2, 1),
            mlp_experts: GatedExpertBank::new(d, d, 4, 2, 1),
        }
    };

    let emb_raw = make_bf16_raw(cfg.vocab_size, d, 77);
    let embed_tokens_bf16_host: Vec<u16> = emb_raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    let lm_head_gpu = GpuBf16Matrix::from_bf16_bytes(&emb_raw, cfg.vocab_size, d).unwrap();
    let mut model = GpuResidentModel {
        config: cfg.clone(),
        blocks: (0..cfg.num_hidden_layers).map(make_block).collect(),
        final_norm_gpu: DeviceBuf::from_f32_slice(&vec![1.0; d]).unwrap(),
        embed_tokens_bf16_host,
        lm_head_gpu,
    };

    // 1. Eager vs Static HIP Graph decode parity!
    let mut caches_eager = model.new_gpu_kv_caches(32).unwrap();
    let mut caches_graph = model.new_gpu_kv_caches(32).unwrap();
    let mut ws_eager = GpuWorkspace::allocate(&cfg, 4).unwrap();
    let mut ws_graph = GpuWorkspace::allocate(&cfg, 4).unwrap();

    let t0_e = model.forward_step_gpu_argmax(&gpu, &[1, 5, 9], 0, &mut caches_eager, &mut ws_eager).unwrap();
    let t0_g = model.forward_step_gpu_argmax(&gpu, &[1, 5, 9], 0, &mut caches_graph, &mut ws_graph).unwrap();
    assert_eq!(t0_e, t0_g);

    let graph = model.capture_decode_graph(&gpu, &mut caches_graph, &ws_graph).expect("HIP Graph capture failed");
    let t1_e = model.forward_step_gpu_argmax(&gpu, &[t0_e], 3, &mut caches_eager, &mut ws_eager).unwrap();
    let t1_g = model.forward_decode_graphed(t0_g, 3, &mut caches_graph, &ws_graph, &graph).unwrap();
    assert_eq!(t1_e, t1_g, "HIP Graph decode token diverged from eager decode!");

    let t2_e = model.forward_step_gpu_argmax(&gpu, &[t1_e], 4, &mut caches_eager, &mut ws_eager).unwrap();
    let t2_g = model.forward_decode_graphed(t1_g, 4, &mut caches_graph, &ws_graph, &graph).unwrap();
    assert_eq!(t2_e, t2_g, "HIP Graph multi-step decode token diverged!");

    // Issue 9B: start_pos == 0 in graphed decode must reset stale cache.seq_len to 1.
    let _ = model.forward_decode_graphed(t2_g, 0, &mut caches_graph, &ws_graph, &graph).unwrap();
    assert_eq!(caches_graph[0].seq_len, 1);

    // Issue 8A: Growing ws_graph reallocates VRAM buffers -> stale graph MUST be rejected (zero UAF)!
    ws_graph.ensure_rows(&cfg, 16).unwrap();
    assert!(!graph.matches_buffers(&ws_graph, &caches_graph));
    assert!(
        model.forward_decode_graphed(t2_g, 1, &mut caches_graph, &ws_graph, &graph).is_err(),
        "Stale HIP Graph after GpuWorkspace reallocation must be rejected!"
    );

    // Re-capture on grown ws_graph, then replace caches_graph -> stale graph MUST be rejected!
    let graph2 = model.capture_decode_graph(&gpu, &mut caches_graph, &ws_graph).unwrap();
    assert!(graph2.matches_buffers(&ws_graph, &caches_graph));
    let mut caches_replaced = model.new_gpu_kv_caches(32).unwrap();
    assert!(!graph2.matches_buffers(&ws_graph, &caches_replaced));
    assert!(
        model.forward_decode_graphed(t2_g, 0, &mut caches_replaced, &ws_graph, &graph2).is_err(),
        "Stale HIP Graph after KV cache replacement must be rejected!"
    );

    // 2. KV reset on start_pos == 0 + active GPU expert routing_hits!
    let mut c_single = GpuLayerKvCache::allocate(32, kv_dim).unwrap();
    model.blocks[0].forward_in_place_gpu(&gpu, 3, 0, &mut c_single, &ws_eager).unwrap();
    assert_eq!(c_single.seq_len, 3);
    model.blocks[0].forward_in_place_gpu(&gpu, 1, 0, &mut c_single, &ws_eager).unwrap();
    assert_eq!(c_single.seq_len, 1);

    model.blocks[0].mlp_experts.experts[0].b.data[0] = 0.25;
    assert!(model.has_any_nonzero_experts());
    let hits_before = model.blocks[0].mlp_experts.experts[0].meta.routing_hits;
    model.blocks[0].forward_in_place_gpu(&gpu, 2, 0, &mut c_single, &ws_eager).unwrap();
    assert!(model.blocks[0].mlp_experts.experts[0].meta.routing_hits > hits_before);
}
