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

/// Process-wide `RocmBackend` initialized once and serialized via `GPU_TEST_LOCK`.
/// Avoids repeating `rocblas_create_handle` + Tensile library loads 15x across smoke tests
/// while preserving identical GPU serialization and every assertion.
struct SharedGpu(RocmBackend);
// SAFETY: Access to `SharedGpu` is strictly serialized behind `SHARED_GPU` mutex.
unsafe impl Send for SharedGpu {}

struct SharedMicroModel(thinking_core::backend_rocm::GpuResidentModel);
// SAFETY: Access to `SharedMicroModel` is strictly serialized behind `SHARED_MICRO_MODEL` mutex
// and only accessed while holding `SharedGpuGuard`.
unsafe impl Send for SharedMicroModel {}

static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());
static SHARED_GPU: Mutex<Option<SharedGpu>> = Mutex::new(None);
static SHARED_MICRO_MODEL: Mutex<Option<SharedMicroModel>> = Mutex::new(None);

struct SharedMicroModelGuard(std::sync::MutexGuard<'static, Option<SharedMicroModel>>);

impl std::ops::Deref for SharedMicroModelGuard {
    type Target = thinking_core::backend_rocm::GpuResidentModel;
    fn deref(&self) -> &Self::Target {
        &self.0.as_ref().unwrap().0
    }
}

impl std::ops::DerefMut for SharedMicroModelGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0.as_mut().unwrap().0
    }
}

fn reset_micro_model(model: &mut thinking_core::backend_rocm::GpuResidentModel) {
    use thinking_core::model::gated_experts::GatedExpertBank;
    let d = model.config.hidden_size;
    let q_dim = model.config.num_attention_heads * model.config.head_dim;
    for block in &mut model.blocks {
        block.q_experts = GatedExpertBank::new(d, q_dim, 4, 2, 1);
        block.o_experts = GatedExpertBank::new(q_dim, d, 4, 2, 1);
        block.mlp_experts = GatedExpertBank::new(d, d, 4, 2, 1);
        block.gpu_experts = Default::default();
    }
}

fn lock_shared_micro_model(_gpu: &SharedGpuGuard) -> SharedMicroModelGuard {
    let mut inner = SHARED_MICRO_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    if inner.is_none() {
        *inner = Some(SharedMicroModel(build_gpu_micro_model()));
    } else {
        reset_micro_model(&mut inner.as_mut().unwrap().0);
    }
    SharedMicroModelGuard(inner)
}

struct SharedGpuGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    inner: std::sync::MutexGuard<'static, Option<SharedGpu>>,
}

impl std::ops::Deref for SharedGpuGuard {
    type Target = RocmBackend;
    fn deref(&self) -> &Self::Target {
        &self.inner.as_ref().unwrap().0
    }
}

fn lock_shared_gpu() -> SharedGpuGuard {
    let lock = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut inner = SHARED_GPU.lock().unwrap_or_else(|e| e.into_inner());
    if inner.is_none() {
        *inner = Some(SharedGpu(RocmBackend::new().expect("RocmBackend::new failed")));
    }
    SharedGpuGuard { _lock: lock, inner }
}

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
    let gpu = lock_shared_gpu();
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
    let gpu = lock_shared_gpu();
    let cfg = ModelConfig::micro_test();
    let mut model = ThinkingCoreModel::new_seeded(cfg.clone(), 4, 2);

    let anchors = vec![(
        "rocm-anchor-1".to_string(),
        Tensor2D::seeded(4, cfg.hidden_size, 77, 0.5),
    )];
    let gate = Tier1KlGate::build(&*gpu, &mut model, &anchors, 0.05, 3).unwrap();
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
        .run_live_micro_wave(&*gpu, 0.02, |m, opt| {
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
    let gpu = lock_shared_gpu();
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
    let gpu = lock_shared_gpu();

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
    let gpu = lock_shared_gpu();
    use thinking_core::backend_rocm::{
        DeviceBuf, GpuLayerKvCache, GpuResidentModel, GpuTransformerBlock, GpuWorkspace,
    };
    use thinking_core::model::gated_experts::GatedExpertBank;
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
            w_qkv: w_qkv.into(),
            w_o: GpuBf16Matrix::from_bf16_bytes(&make_bf16_raw(d, q_dim, 14 + layer_idx as u64), d, q_dim).unwrap().into(),
            w_gate_up: w_gate_up.into(),
            w_down: GpuBf16Matrix::from_bf16_bytes(&make_bf16_raw(d, inter, 17 + layer_idx as u64), d, inter).unwrap().into(),
            q_experts: GatedExpertBank::new(d, q_dim, 4, 2, 1),
            o_experts: GatedExpertBank::new(q_dim, d, 4, 2, 1),
            mlp_experts: GatedExpertBank::new(d, d, 4, 2, 1),
            gpu_experts: Default::default(),
        }
    };

    let emb_raw = make_bf16_raw(cfg.vocab_size, d, 77);
    let embed_tokens_bf16_host: Vec<u16> = emb_raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    let lm_head_gpu = GpuBf16Matrix::from_bf16_bytes(&emb_raw, cfg.vocab_size, d).unwrap().into();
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
    model.blocks[0].mlp_experts.bump_revision();
    assert!(model.has_any_nonzero_experts());
    assert!(model.can_graph_decode());
    let hits_before = model.blocks[0].mlp_experts.experts[0].meta.routing_hits;
    model.blocks[0].forward_in_place_gpu(&gpu, 2, 0, &mut c_single, &ws_eager).unwrap();
    assert!(model.blocks[0].mlp_experts.experts[0].meta.routing_hits > hits_before);

    // 3. Static HIP Graph WITH active GPU-resident single-slot q_experts (pre-RoPE strided) + mlp_experts!
    model.blocks[0].q_experts.experts[0].b.data[0] = 0.25;
    model.blocks[0].q_experts.bump_revision();
    let mut caches_exp_e = model.new_gpu_kv_caches(32).unwrap();
    let mut caches_exp_g = model.new_gpu_kv_caches(32).unwrap();
    let mut ws_exp_e = GpuWorkspace::allocate(&cfg, 4).unwrap();
    let mut ws_exp_g = GpuWorkspace::allocate(&cfg, 4).unwrap();
    let e0 = model.forward_step_gpu_argmax(&gpu, &[1, 5, 9], 0, &mut caches_exp_e, &mut ws_exp_e).unwrap();
    let g0 = model.forward_step_gpu_argmax(&gpu, &[1, 5, 9], 0, &mut caches_exp_g, &mut ws_exp_g).unwrap();
    assert_eq!(e0, g0);
    let exp_graph = model.capture_decode_graph(&gpu, &mut caches_exp_g, &ws_exp_g).unwrap();
    assert!(exp_graph.matches_model(&ws_exp_g, &caches_exp_g, &model));
    let e1 = model.forward_step_gpu_argmax(&gpu, &[e0], 3, &mut caches_exp_e, &mut ws_exp_e).unwrap();
    let g1 = model.forward_decode_graphed(g0, 3, &mut caches_exp_g, &ws_exp_g, &exp_graph).unwrap();
    assert_eq!(e1, g1, "HIP Graph with active pre-RoPE q_experts + mlp_experts diverged from eager decode!");

    // Replacing a non-zero layer KV cache (caches[1]) must also invalidate the captured graph!
    if caches_exp_g.len() > 1 {
        let mut caches_swap = model.new_gpu_kv_caches(32).unwrap();
        caches_swap.swap(0, 0); // same len, different cache_gen on all layers
        assert!(!exp_graph.matches_buffers(&ws_exp_g, &caches_swap));
        caches_exp_g[1] = GpuLayerKvCache::allocate(32, kv_dim).unwrap();
        assert!(
            !exp_graph.matches_buffers(&ws_exp_g, &caches_exp_g),
            "Replacing caches[1] must invalidate GpuDecodeGraph!"
        );
    }

    // Mutating expert revision must immediately invalidate the captured graph (zero stale weights).
    model.blocks[0].mlp_experts.bump_revision();
    assert!(!exp_graph.matches_model(&ws_exp_g, &caches_exp_g, &model));
    assert!(
        model.forward_decode_graphed(g1, 4, &mut caches_exp_g, &ws_exp_g, &exp_graph).is_err(),
        "Stale HIP Graph after expert revision bump must be rejected!"
    );
}

#[test]
fn rocm_q4_gemm_and_hip_graph_parity() {
    let gpu = lock_shared_gpu();
    use thinking_core::backend_rocm::{
        DeviceBuf, GpuQ4Matrix, GpuResidentModel, GpuTransformerBlock, GpuWorkspace,
    };
    use thinking_core::model::gated_experts::GatedExpertBank;
    use thinking_core::model::loader::{bf16_to_f32, f32_to_bf16};
    use thinking_core::model::quant::Q4Matrix;

    // 1. Standalone Q4_0 GEMV (M=1) and GEMM (M=5) parity with non-multiple-of-4 out_features=19.
    let (out_f, in_f) = (19, 128);
    let w: Vec<f32> = (0..(out_f * in_f))
        .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) / 50.0)
        .collect();
    let q_cpu = Q4Matrix::quantize_f32(&w, out_f, in_f).unwrap();
    let q_gpu = GpuQ4Matrix::from_q4_matrix(&q_cpu).unwrap();

    let deq_bf16_ref: Vec<f32> = q_cpu
        .dequantize_f32()
        .into_iter()
        .map(|v| bf16_to_f32(f32_to_bf16(v)))
        .collect();

    for rows in [1usize, 4usize, 5usize, 8usize] {
        let x_f32: Vec<f32> = (0..(rows * in_f))
            .map(|i| bf16_to_f32(f32_to_bf16(((i as f32) * 0.17).cos())))
            .collect();
        let x_t = Tensor2D::new(rows, in_f, x_f32.clone()).unwrap();
        let y_gpu = gpu.linear_q4(&x_t, &q_gpu).unwrap();
        let y_cpu = if rows >= 9 {
            // M >= 9 uses Tensor-Core dequant-to-BF16 + rocblas_gemm_ex.
            let mut ref_out = vec![0.0f32; rows * out_f];
            for r in 0..rows {
                for c in 0..out_f {
                    let mut sum = 0.0f32;
                    for k in 0..in_f {
                        sum += x_f32[r * in_f + k] * deq_bf16_ref[c * in_f + k];
                    }
                    ref_out[r * out_f + c] = sum;
                }
            }
            ref_out
        } else {
            q_cpu.matmul_f32(&x_f32, rows).unwrap()
        };
        assert_eq!(y_gpu.data.len(), y_cpu.len());
        let mut max_err = 0.0f32;
        for (a, b) in y_gpu.data.iter().zip(y_cpu.iter()) {
            max_err = max_err.max((a - b).abs());
        }
        assert!(
            max_err < 1e-3,
            "ROCm Q4 GEMM (rows={rows}) diverged from CPU Q4 reference: max_err={max_err}"
        );
    }

    // 2. End-to-end 2-layer Q4_0 GpuResidentModel eager vs Static HIP Graph decode parity!
    let mut cfg = ModelConfig::micro_test();
    cfg.num_hidden_layers = 2;
    cfg.hidden_size = 64;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 16;
    cfg.intermediate_size = 128;
    cfg.vocab_size = 64;

    let d = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;

    let make_q4 = |rows: usize, cols: usize, seed: u64| {
        let data: Vec<f32> = (0..(rows * cols))
            .map(|i| ((((i as u64).wrapping_mul(2654435761) ^ seed) % 200) as f32 - 100.0) / 400.0)
            .collect();
        Q4Matrix::quantize_f32(&data, rows, cols).unwrap()
    };
    let make_block = |layer_idx: usize| {
        let qq = make_q4(q_dim, d, 101 + layer_idx as u64);
        let qk = make_q4(kv_dim, d, 102 + layer_idx as u64);
        let qv = make_q4(kv_dim, d, 103 + layer_idx as u64);
        let w_qkv = GpuQ4Matrix::from_q4_matrix(&Q4Matrix::concat_rows(&[&qq, &qk, &qv]).unwrap()).unwrap();
        let qg = make_q4(inter, d, 105 + layer_idx as u64);
        let qu = make_q4(inter, d, 106 + layer_idx as u64);
        let w_gate_up = GpuQ4Matrix::from_q4_matrix(&Q4Matrix::concat_rows(&[&qg, &qu]).unwrap()).unwrap();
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
            w_qkv: w_qkv.into(),
            w_o: GpuQ4Matrix::from_q4_matrix(&make_q4(d, q_dim, 104 + layer_idx as u64)).unwrap().into(),
            w_gate_up: w_gate_up.into(),
            w_down: GpuQ4Matrix::from_q4_matrix(&make_q4(d, inter, 107 + layer_idx as u64)).unwrap().into(),
            q_experts: GatedExpertBank::new(d, q_dim, 4, 2, 1),
            o_experts: GatedExpertBank::new(q_dim, d, 4, 2, 1),
            mlp_experts: GatedExpertBank::new(d, d, 4, 2, 1),
            gpu_experts: Default::default(),
        }
    };

    let emb_q4 = make_q4(cfg.vocab_size, d, 177);
    let embed_tokens_bf16_host: Vec<u16> = emb_q4.dequantize_f32().iter().map(|&v| f32_to_bf16(v)).collect();
    let lm_head_gpu = GpuQ4Matrix::from_q4_matrix(&emb_q4).unwrap().into();
    let mut model = GpuResidentModel {
        config: cfg.clone(),
        blocks: (0..cfg.num_hidden_layers).map(make_block).collect(),
        final_norm_gpu: DeviceBuf::from_f32_slice(&vec![1.0; d]).unwrap(),
        embed_tokens_bf16_host,
        lm_head_gpu,
    };

    let mut caches_e = model.new_gpu_kv_caches(32).unwrap();
    let mut caches_g = model.new_gpu_kv_caches(32).unwrap();
    let mut ws_e = GpuWorkspace::allocate(&cfg, 4).unwrap();
    let mut ws_g = GpuWorkspace::allocate(&cfg, 4).unwrap();

    let t0_e = model.forward_step_gpu_argmax(&gpu, &[2, 7, 11], 0, &mut caches_e, &mut ws_e).unwrap();
    let t0_g = model.forward_step_gpu_argmax(&gpu, &[2, 7, 11], 0, &mut caches_g, &mut ws_g).unwrap();
    assert_eq!(t0_e, t0_g);

    let graph = model.capture_decode_graph(&gpu, &mut caches_g, &ws_g).expect("Q4 HIP Graph capture failed");
    let t1_e = model.forward_step_gpu_argmax(&gpu, &[t0_e], 3, &mut caches_e, &mut ws_e).unwrap();
    let t1_g = model.forward_decode_graphed(t0_g, 3, &mut caches_g, &ws_g, &graph).unwrap();
    assert_eq!(t1_e, t1_g, "Q4 HIP Graph decode diverged from eager Q4 decode!");

    // 3. Top-half zero-init GPU expert slot spawn preserves exact zero output delta!
    let slots = model.spawn_zero_init_expert_slot_top_half("test-slot", 4).unwrap();
    assert_eq!(slots, 2);
    assert!(!model.has_any_nonzero_experts());
    let t2_after_grow = model.forward_decode_graphed(t1_g, 4, &mut caches_g, &ws_g, &graph).unwrap();
    let t2_eager = model.forward_step_gpu_argmax(&gpu, &[t1_e], 4, &mut caches_e, &mut ws_e).unwrap();
    assert_eq!(t2_after_grow, t2_eager, "Zero-init GPU slot spawn altered model output!");

    // 4. O(1) GPU KV prefix reuse (`truncate` + suffix prefill) matches full fresh prefill exactly!
    let full_prompt = [2u32, 7, 11, 13];
    let t_full = model
        .forward_step_gpu_argmax(&gpu, &full_prompt, 0, &mut caches_e, &mut ws_e)
        .unwrap();
    // Seed caches_g with [2, 7, 19], then reuse prefix [2, 7] and prefill suffix [11, 13].
    let _ = model
        .forward_step_gpu_argmax(&gpu, &[2, 7, 19], 0, &mut caches_g, &mut ws_g)
        .unwrap();
    for c in caches_g.iter_mut() {
        c.truncate(2);
    }
    let t_reused = model
        .forward_step_gpu_argmax(&gpu, &full_prompt[2..], 2, &mut caches_g, &mut ws_g)
        .unwrap();
    assert_eq!(
        t_full, t_reused,
        "GPU prefix KV reuse diverged from full fresh prefill!"
    );

    // 5. PLD speculative verification: one 5-row Q4 batch must equal 5 sequential Q4 steps.
    use thinking_core::backend_rocm::GpuGreedySpecBackend;
    use thinking_core::engine::spec_decode::run_greedy_speculative;

    let spec_prompt = [2u32, 7, 11, 4, 5, 6, 2, 7, 11];
    let draft_batch = [4u32, 5, 6, 2, 7];
    let mut caches_multi = model.new_gpu_kv_caches(32).unwrap();
    let mut caches_seq = model.new_gpu_kv_caches(32).unwrap();
    let mut ws_spec = GpuWorkspace::allocate(&cfg, 8).unwrap();
    let _ = model
        .forward_step_gpu_argmax(&gpu, &spec_prompt, 0, &mut caches_multi, &mut ws_spec)
        .unwrap();
    let _ = model
        .forward_step_gpu_argmax(&gpu, &spec_prompt, 0, &mut caches_seq, &mut ws_spec)
        .unwrap();

    let multi = model
        .forward_multi_argmax_gpu(&gpu, &draft_batch, spec_prompt.len(), &mut caches_multi, &mut ws_spec)
        .unwrap();
    let mut sequential = Vec::with_capacity(draft_batch.len());
    for (i, &tok) in draft_batch.iter().enumerate() {
        sequential.push(
            model
                .forward_step_gpu_argmax(
                    &gpu,
                    &[tok],
                    spec_prompt.len() + i,
                    &mut caches_seq,
                    &mut ws_spec,
                )
                .unwrap(),
        );
    }
    assert_eq!(
        multi, sequential,
        "Q4 5-row batched argmax diverged from sequential Q4 decode!"
    );

    // 6. Full PLD loop must reproduce plain greedy tokens and KV length on the same Q4 model.
    let mut caches_plain = model.new_gpu_kv_caches(32).unwrap();
    let _ = model
        .forward_step_gpu_argmax(&gpu, &spec_prompt, 0, &mut caches_plain, &mut ws_spec)
        .unwrap();
    let mut plain_tokens = Vec::new();
    let mut next = 4u32;
    let mut p = spec_prompt.len();
    while plain_tokens.len() < 10 && next != 63 {
        plain_tokens.push(next);
        if plain_tokens.len() >= 10 {
            break;
        }
        next = model
            .forward_step_gpu_argmax(&gpu, &[next], p, &mut caches_plain, &mut ws_spec)
            .unwrap();
        p += 1;
    }

    let mut caches_spec = model.new_gpu_kv_caches(32).unwrap();
    let _ = model
        .forward_step_gpu_argmax(&gpu, &spec_prompt, 0, &mut caches_spec, &mut ws_spec)
        .unwrap();
    let spec = {
        let mut backend = GpuGreedySpecBackend {
            model: &mut model,
            gpu: &gpu,
            caches: &mut caches_spec,
            ws: &mut ws_spec,
            decode_graph: None,
        };
        run_greedy_speculative(
            &mut backend,
            &spec_prompt,
            4,
            spec_prompt.len(),
            10,
            4,
            63,
        )
        .unwrap()
    };
    assert_eq!(
        spec.tokens, plain_tokens,
        "Q4 PLD tokens diverged from plain greedy decode!"
    );
    assert!(
        spec.stats.drafted > 0,
        "repeated prompt must produce PLD drafts"
    );
    assert_eq!(spec.tokens.len(), plain_tokens.len());
}

#[test]
fn rocm_q4_v2_disk_cache_hit_corruption_and_invalidation() {
    let gpu = lock_shared_gpu();
    use std::fs;
    use thinking_core::backend_rocm::GpuWorkspace;
    use thinking_core::model::loader::f32_to_bf16;
    use thinking_core::model::quant::Q4_CACHE_FILENAME;
    use thinking_core::shell::model_loader::{load_gpu_resident, GpuQuantMode};

    let dir = std::env::temp_dir().join(format!(
        "tc_q4_v2_cache_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let cfg_json = r#"{
        "model_type": "smollm3",
        "num_hidden_layers": 1,
        "hidden_size": 32,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "intermediate_size": 64,
        "vocab_size": 32,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "no_rope_layer_interval": 4,
        "tie_word_embeddings": true
    }"#;
    fs::write(dir.join("config.json"), cfg_json).unwrap();

    let write_safetensors = |path: &std::path::Path, scale: f32| {
        let mut header_entries = Vec::new();
        let mut payload = Vec::new();
        let add_bf16 = |entries: &mut Vec<String>, buf: &mut Vec<u8>, name: &str, shape: &[usize], seed: u64| {
            let n: usize = shape.iter().product();
            let start = buf.len();
            for i in 0..n {
                let v = ((((i as u64).wrapping_mul(1103515245) ^ seed) % 100) as f32 - 50.0)
                    / 200.0
                    * scale;
                buf.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            let end = buf.len();
            let shape_str = shape
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(",");
            entries.push(format!(
                "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
            ));
        };
        let add_f32_1d = |entries: &mut Vec<String>, buf: &mut Vec<u8>, name: &str, len: usize| {
            let start = buf.len();
            for _ in 0..len {
                buf.extend_from_slice(&1.0f32.to_le_bytes());
            }
            let end = buf.len();
            entries.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{len}],\"data_offsets\":[{start},{end}]}}"
            ));
        };

        add_bf16(&mut header_entries, &mut payload, "model.embed_tokens.weight", &[32, 32], 1);
        add_f32_1d(&mut header_entries, &mut payload, "model.norm.weight", 32);
        add_f32_1d(&mut header_entries, &mut payload, "model.layers.0.input_layernorm.weight", 32);
        add_f32_1d(&mut header_entries, &mut payload, "model.layers.0.post_attention_layernorm.weight", 32);
        add_bf16(&mut header_entries, &mut payload, "model.layers.0.self_attn.q_proj.weight", &[32, 32], 2);
        add_bf16(&mut header_entries, &mut payload, "model.layers.0.self_attn.k_proj.weight", &[16, 32], 3);
        add_bf16(&mut header_entries, &mut payload, "model.layers.0.self_attn.v_proj.weight", &[16, 32], 4);
        add_bf16(&mut header_entries, &mut payload, "model.layers.0.self_attn.o_proj.weight", &[32, 32], 5);
        add_bf16(&mut header_entries, &mut payload, "model.layers.0.mlp.gate_proj.weight", &[64, 32], 6);
        add_bf16(&mut header_entries, &mut payload, "model.layers.0.mlp.up_proj.weight", &[64, 32], 7);
        add_bf16(&mut header_entries, &mut payload, "model.layers.0.mlp.down_proj.weight", &[32, 64], 8);

        let hdr = format!("{{{}}}", header_entries.join(","));
        let mut file_bytes = Vec::with_capacity(8 + hdr.len() + payload.len());
        file_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(hdr.as_bytes());
        file_bytes.extend_from_slice(&payload);
        fs::write(path, &file_bytes).unwrap();
    };

    let shard_path = dir.join("model.safetensors");
    write_safetensors(&shard_path, 1.0);
    let cache_path = dir.join(Q4_CACHE_FILENAME);

    // 1. Cold Q4 load creates .thinking-core-q4-v2.tc atomically (zero .tmp.* left behind).
    let mut m1 = load_gpu_resident(&dir, 4, 1, None, GpuQuantMode::Q4).unwrap();
    assert!(cache_path.exists(), "Q4 v2 cache file was not created");
    for entry in fs::read_dir(&dir).unwrap().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        assert!(!name.contains(".tmp."), "leaked temp file: {name}");
    }
    let mut c1 = m1.new_gpu_kv_caches(16).unwrap();
    let mut w1 = GpuWorkspace::allocate(&m1.config, 8).unwrap();
    let tok1 = m1.forward_step_gpu_argmax(&gpu, &[1, 2, 3, 4], 0, &mut c1, &mut w1).unwrap();

    // 2. Warm Q4 cache hit produces bit-for-bit identical output.
    let mut m2 = load_gpu_resident(&dir, 4, 1, None, GpuQuantMode::Q4).unwrap();
    let mut c2 = m2.new_gpu_kv_caches(16).unwrap();
    let mut w2 = GpuWorkspace::allocate(&m2.config, 8).unwrap();
    let tok2 = m2.forward_step_gpu_argmax(&gpu, &[1, 2, 3, 4], 0, &mut c2, &mut w2).unwrap();
    assert_eq!(tok1, tok2, "Warm Q4 v2 cache diverged from cold load");

    // 3. Flip 1 byte in cache -> checksum fails -> falls back to BF16 re-quantize & self-heals!
    let mut corrupt = fs::read(&cache_path).unwrap();
    corrupt[100] ^= 0xFF;
    fs::write(&cache_path, &corrupt).unwrap();
    let mut m3 = load_gpu_resident(&dir, 4, 1, None, GpuQuantMode::Q4).unwrap();
    let mut c3 = m3.new_gpu_kv_caches(16).unwrap();
    let mut w3 = GpuWorkspace::allocate(&m3.config, 8).unwrap();
    let tok3 = m3.forward_step_gpu_argmax(&gpu, &[1, 2, 3, 4], 0, &mut c3, &mut w3).unwrap();
    assert_eq!(tok1, tok3, "Corrupt Q4 v2 cache did not cleanly self-heal");

    // 4. Updating model.safetensors weights must invalidate Q4 v2 cache via source_fingerprint!
    let prev_cache_bytes = fs::read(&cache_path).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    write_safetensors(&shard_path, 3.5);
    let mut m4 = load_gpu_resident(&dir, 4, 1, None, GpuQuantMode::Q4).unwrap();
    let new_cache_bytes = fs::read(&cache_path).unwrap();
    assert_ne!(
        prev_cache_bytes, new_cache_bytes,
        "Updated safetensors weights must invalidate and rebuild Q4 v2 cache!"
    );
    let mut c4 = m4.new_gpu_kv_caches(16).unwrap();
    let mut w4 = GpuWorkspace::allocate(&m4.config, 8).unwrap();
    let _ = m4.forward_step_gpu_argmax(&gpu, &[1, 2, 3, 4], 0, &mut c4, &mut w4).unwrap();

    let _ = fs::remove_dir_all(&dir);
}

/// Manual live 3B benchmark (`--ignored`): compares one 5-row Q4 verification
/// batch against five sequential Q4 decode steps on real SmolLM3-3B weights.
#[test]
#[ignore = "live 3B benchmark; run manually in WSL2 with --ignored"]
fn rocm_live_q4_pld_verification_benchmark() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use std::path::PathBuf;
    use std::time::Instant;
    use thinking_core::backend_rocm::GpuWorkspace;
    use thinking_core::model::tokenizer::format_smollm3_chat;
    use thinking_core::shell::model_loader::{
        load_gpu_resident, load_tokenizer_from_dir, GpuQuantMode,
    };

    let home = std::env::var("HOME").unwrap_or_default();
    let dir = PathBuf::from(home).join(".thinking-core/models/SmolLM3-3B");
    if !dir.join("config.json").exists() {
        eprintln!("[bench] skip: set HOME with ~/.thinking-core/models/SmolLM3-3B present");
        return;
    }

    let tok = load_tokenizer_from_dir(&dir).unwrap();
    let gpu = RocmBackend::new().expect("RocmBackend::new failed");
    let quant = std::env::var("TC_BENCH_QUANT").unwrap_or_else(|_| "q4".to_string());
    let mode = if quant.eq_ignore_ascii_case("bf16") {
        GpuQuantMode::Bf16
    } else {
        GpuQuantMode::Q4
    };
    let mut model = load_gpu_resident(&dir, 16, 1, None, mode).unwrap();
    let user = "Write a Rust function that adds two numbers. Continue with a long repetitive implementation and comments.";
    let prompt_ids = tok.encode(&format_smollm3_chat(None, user, false));
    let start = prompt_ids.len();

    let mut caches_multi = model.new_gpu_kv_caches(512).unwrap();
    let mut caches_seq = model.new_gpu_kv_caches(512).unwrap();
    let mut ws = GpuWorkspace::allocate(&model.config, 8).unwrap();
    let t_pre = Instant::now();
    let _ = model
        .forward_step_gpu_argmax(&gpu, &prompt_ids, 0, &mut caches_multi, &mut ws)
        .unwrap();
    let _ = model
        .forward_step_gpu_argmax(&gpu, &prompt_ids, 0, &mut caches_seq, &mut ws)
        .unwrap();
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let batch = [13u32, 17, 19, 23, 29];
    let truncate = |caches: &mut [thinking_core::backend_rocm::GpuLayerKvCache]| {
        for c in caches.iter_mut() {
            c.truncate(start);
        }
    };
    // Warm up both paths once so scratch allocation/JIT never pollutes timings.
    let _ = model
        .forward_multi_argmax_gpu(&gpu, &batch, start, &mut caches_multi, &mut ws)
        .unwrap();
    truncate(&mut caches_multi);
    for (i, &t) in batch.iter().enumerate() {
        let _ = model
            .forward_step_gpu_argmax(&gpu, &[t], start + i, &mut caches_seq, &mut ws)
            .unwrap();
    }
    truncate(&mut caches_seq);

    let mut multi_ms = Vec::new();
    let mut seq_ms = Vec::new();
    let mut parity = true;
    for _ in 0..3 {
        truncate(&mut caches_multi);
        let t = Instant::now();
        let multi = model
            .forward_multi_argmax_gpu(&gpu, &batch, start, &mut caches_multi, &mut ws)
            .unwrap();
        multi_ms.push(t.elapsed().as_secs_f64() * 1000.0);

        truncate(&mut caches_seq);
        let t = Instant::now();
        let mut seq = Vec::with_capacity(batch.len());
        for (i, &tok_id) in batch.iter().enumerate() {
            seq.push(
                model
                    .forward_step_gpu_argmax(&gpu, &[tok_id], start + i, &mut caches_seq, &mut ws)
                    .unwrap(),
            );
        }
        seq_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        parity &= multi == seq;
    }
    let avg = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    eprintln!(
        "[bench] quant={} prompt={} tokens prefill={:.1}ms | 5-row batch={:.2}ms seq5={:.2}ms ratio={:.2}x parity={}",
        quant,
        prompt_ids.len(),
        prefill_ms,
        avg(&multi_ms),
        avg(&seq_ms),
        avg(&seq_ms) / avg(&multi_ms),
        parity
    );
}

fn build_gpu_micro_model() -> thinking_core::backend_rocm::GpuResidentModel {
    use thinking_core::backend_rocm::{DeviceBuf, GpuTransformerBlock};
    use thinking_core::model::gated_experts::GatedExpertBank;

    let cfg = ModelConfig::micro_test();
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
        let w_qkv =
            GpuBf16Matrix::from_concat_bf16_bytes(&[(&rq, q_dim), (&rk, kv_dim), (&rv, kv_dim)], d)
                .unwrap();
        let rg = make_bf16_raw(inter, d, 15 + layer_idx as u64);
        let ru = make_bf16_raw(inter, d, 16 + layer_idx as u64);
        let w_gate_up =
            GpuBf16Matrix::from_concat_bf16_bytes(&[(&rg, inter), (&ru, inter)], d).unwrap();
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
            w_qkv: w_qkv.into(),
            w_o: GpuBf16Matrix::from_bf16_bytes(
                &make_bf16_raw(d, q_dim, 14 + layer_idx as u64),
                d,
                q_dim,
            )
            .unwrap()
            .into(),
            w_gate_up: w_gate_up.into(),
            w_down: GpuBf16Matrix::from_bf16_bytes(
                &make_bf16_raw(d, inter, 17 + layer_idx as u64),
                d,
                inter,
            )
            .unwrap()
            .into(),
            q_experts: GatedExpertBank::new(d, q_dim, 4, 2, 1),
            o_experts: GatedExpertBank::new(q_dim, d, 4, 2, 1),
            mlp_experts: GatedExpertBank::new(d, d, 4, 2, 1),
            gpu_experts: Default::default(),
        }
    };
    let emb_raw = make_bf16_raw(cfg.vocab_size, d, 77);
    let embed_tokens_bf16_host: Vec<u16> = emb_raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    let lm_head_gpu = GpuBf16Matrix::from_bf16_bytes(&emb_raw, cfg.vocab_size, d)
        .unwrap()
        .into();
    thinking_core::backend_rocm::GpuResidentModel {
        config: cfg.clone(),
        blocks: (0..cfg.num_hidden_layers).map(make_block).collect(),
        final_norm_gpu: DeviceBuf::from_f32_slice(&vec![1.0; d]).unwrap(),
        embed_tokens_bf16_host,
        lm_head_gpu,
    }
}

#[test]
fn rocm_forward_all_logits_matches_sequential_decode_rows() {
    let gpu = lock_shared_gpu();
    use thinking_core::backend_rocm::GpuWorkspace;

    let mut model = lock_shared_micro_model(&gpu);
    let seq = [1u32, 5, 9, 3, 7];
    let mut caches_batch = model.new_gpu_kv_caches(16).unwrap();
    let mut caches_seq = model.new_gpu_kv_caches(16).unwrap();
    let mut ws = GpuWorkspace::allocate(&model.config, 8).unwrap();

    let (rows, cols, logits) = model
        .forward_all_logits_gpu(&gpu, &seq, 0, &mut caches_batch, &mut ws)
        .unwrap();
    assert_eq!((rows, cols), (seq.len(), model.config.vocab_size));

    for (i, &tok) in seq.iter().enumerate() {
        let expected = model
            .forward_last_logits_gpu(&gpu, &[tok], i, &mut caches_seq, &mut ws)
            .unwrap();
        let row = &logits[i * cols..(i + 1) * cols];
        let diff = row
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff < 2e-2,
            "teacher-forced row {i} diverged from sequential decode: max_abs_diff={diff}"
        );
    }
}

#[test]
fn rocm_expert_bank_checkpoint_perturb_and_restore_roundtrip() {
    let gpu = lock_shared_gpu();
    use thinking_core::model::expert_checkpoint::{
        decode_expert_checkpoint, encode_expert_checkpoint,
    };

    let mut model = lock_shared_micro_model(&gpu);
    let baseline = model.export_top_half_expert_banks(2, 1);
    let bytes = encode_expert_checkpoint(&baseline);
    let decoded = decode_expert_checkpoint(&bytes).unwrap();
    assert_eq!(decoded, baseline);

    let seq = [1u32, 5, 9];
    let probe = |m: &mut thinking_core::backend_rocm::GpuResidentModel| {
        let mut caches = m.new_gpu_kv_caches(16).unwrap();
        let mut ws = thinking_core::backend_rocm::GpuWorkspace::allocate(&m.config, 4).unwrap();
        m.forward_step_gpu_argmax(&gpu, &seq, 0, &mut caches, &mut ws)
            .unwrap()
    };
    let token_before = probe(&mut model);

    let touched = model.perturb_active_slot_top_half(5, 0.01);
    assert!(touched > 0);
    assert_ne!(
        model.export_top_half_expert_banks(2, 1),
        baseline,
        "perturbation must change exported weights"
    );
    model.restore_active_slot_top_half(5, 0.01);
    assert_eq!(
        model.export_top_half_expert_banks(2, 1),
        baseline,
        "undo must restore every weight exactly"
    );
    assert_eq!(probe(&mut model), token_before, "restored model must decode identically");

    // Verify GPU single-slot mirror refreshes on successive perturbations (bank.revision bump).
    let probe_logits = |m: &mut thinking_core::backend_rocm::GpuResidentModel| {
        let mut caches = m.new_gpu_kv_caches(16).unwrap();
        let mut ws = thinking_core::backend_rocm::GpuWorkspace::allocate(&m.config, 4).unwrap();
        m.forward_last_logits_gpu(&gpu, &seq, 0, &mut caches, &mut ws)
            .unwrap()
    };
    let logits_base = probe_logits(&mut model);
    model.perturb_active_slot_top_half(5, 0.05);
    let logits_pos = probe_logits(&mut model);
    assert_ne!(
        logits_pos, logits_base,
        "positive perturbation must update GPU single-slot expert mirror"
    );
    model.restore_active_slot_top_half(5, 0.05);
    model.perturb_active_slot_top_half(5, -0.05);
    let logits_neg = probe_logits(&mut model);
    assert_ne!(
        logits_neg, logits_pos,
        "opposite-sign perturbation must refresh GPU single-slot expert mirror"
    );
    model.restore_active_slot_top_half(5, -0.05);

    // Restore from a persisted checkpoint reproduces the same decoded state.
    model.restore_top_half_expert_banks(&decoded).unwrap();
    assert_eq!(model.export_top_half_expert_banks(2, 1), baseline);

    let mut wrong = decoded.clone();
    wrong.banks[0].layer_idx += 1;
    assert!(
        model.restore_top_half_expert_banks(&wrong).is_err(),
        "out-of-order checkpoint records must be rejected"
    );
}

#[test]
fn rocm_final_layer_analytical_lora_decreases_nll() {
    let gpu = lock_shared_gpu();
    use thinking_core::shell::gpu_lora_train::{
        train_final_layer_lora_token_sequences, LoraTrainOptions,
    };

    let mut model = lock_shared_micro_model(&gpu);
    let seqs = vec![
        (vec![1u32, 2, 3], vec![4u32, 5, 6]),
        (vec![7u32, 8, 9], vec![10u32, 11]),
    ];
    let opts = LoraTrainOptions {
        steps: 6,
        lr: 2e-2,
        weight_decay: 0.0,
        max_grad_norm: 1.0,
        max_seq_len: 64,
        ..LoraTrainOptions::default()
    };
    let rep = train_final_layer_lora_token_sequences(&mut model, &gpu, &seqs, &opts)
        .expect("analytical GPU LoRA training failed");
    assert_eq!(rep.steps_run, 6);
    assert_eq!(rep.trace_count, 2);
    assert_eq!(rep.total_answer_tokens, 5);
    assert!(
        rep.final_nll < rep.initial_nll,
        "Analytical GPU LoRA AdamW must strictly decrease NLL: {} -> {}",
        rep.initial_nll,
        rep.final_nll
    );
    assert!(rep.final_grad_norm_a > 0.0 && rep.final_grad_norm_b > 0.0);
    assert!(model.has_any_nonzero_experts());

    // Multi-slot guard: analytical ungated backprop must reject >1 expert slot.
    model.spawn_zero_init_expert_slot_top_half("slot2", 8).unwrap();
    assert!(
        train_final_layer_lora_token_sequences(&mut model, &gpu, &seqs, &opts).is_err(),
        "multi-slot bank must be rejected by ungated analytical LoRA trainer"
    );
}

#[test]
fn rocm_multilayer_cpo_simpo_lora_and_frozen_prefix_parity() {
    let gpu = lock_shared_gpu();
    use thinking_core::backend_rocm::GpuWorkspace;
    use thinking_core::shell::gpu_lora_train::{train_top_k_lora_pairs, LoraTrainOptions};

    let mut model = lock_shared_micro_model(&gpu);
    let seq = [1u32, 2, 3, 4, 5];
    let mut c1 = model.new_gpu_kv_caches(16).unwrap();
    let mut c2 = model.new_gpu_kv_caches(16).unwrap();
    let mut ws = GpuWorkspace::allocate(&model.config, 8).unwrap();

    // 1. Frozen-prefix + top-K forward must match full-model forward identically (< 1e-4).
    let full = model
        .forward_final_layer_activations_gpu(&gpu, &seq, 2, &mut c1, &mut ws)
        .unwrap();
    let start_layer = model.blocks.len() - 1;
    let prefix = model
        .forward_frozen_prefix_gpu(&gpu, &seq, start_layer, &mut c2, &mut ws)
        .unwrap();
    let topk = model
        .forward_top_k_from_prefix_gpu(&gpu, &prefix, seq.len(), 2, start_layer, &mut c2, &mut ws)
        .unwrap();
    let max_logit_diff = full
        .logits
        .iter()
        .zip(topk.logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_logit_diff < 1e-4,
        "frozen-prefix + top-K logits diverged from full forward: max_diff={max_logit_diff}"
    );

    // 2. Multi-layer CPO-SimPO + SFT must improve preference margin & decrease winning NLL.
    let pairs = vec![
        (vec![1u32, 2, 3], vec![4u32, 5, 6], Some(vec![7u32, 8, 9])),
        (vec![10u32, 11], vec![12u32, 13], Some(vec![14u32, 15])),
    ];
    let base_logits = model.forward_last_logits_gpu(&gpu, &seq, 0, &mut c1, &mut ws).unwrap();
    let opts = LoraTrainOptions {
        steps: 6,
        lr: 2e-2,
        train_layers: 2,
        cpo_beta: 2.0,
        cpo_gamma: 0.5,
        sft_weight: 1.0,
        ..LoraTrainOptions::default()
    };
    let rep = train_top_k_lora_pairs(&mut model, &gpu, &pairs, &opts)
        .expect("multi-layer CPO-SimPO GPU LoRA training failed");
    assert_eq!(rep.paired_count, 2);
    assert!(
        rep.final_nll < rep.initial_nll,
        "multi-layer CPO-SimPO must reduce winning NLL: {} -> {}",
        rep.initial_nll,
        rep.final_nll
    );
    assert!(
        rep.final_margin > rep.initial_margin,
        "multi-layer CPO-SimPO must increase preference margin: {} -> {}",
        rep.initial_margin,
        rep.final_margin
    );

    // 3. Both mlp_experts & o_experts received updates, and snapshot + restore restores exact logits.
    let snap_mlp = model.snapshot_top_k_mlp_slots_ab(rep.train_layers).unwrap();
    let snap_o = model.snapshot_top_k_o_slots_ab(rep.train_layers).unwrap();
    assert!(
        snap_o.iter().any(|(_, b)| b.iter().any(|&v| v != 0.0)),
        "multi-layer LoRA training must update o_experts B matrices"
    );
    let trained_logits = model.forward_last_logits_gpu(&gpu, &seq, 0, &mut c1, &mut ws).unwrap();
    assert_ne!(trained_logits, base_logits);
    model.reset_top_half_experts_to_zero();
    model.restore_top_k_mlp_slots_ab(rep.train_layers, &snap_mlp).unwrap();
    model.restore_top_k_o_slots_ab(rep.train_layers, &snap_o).unwrap();
    let restored_logits = model.forward_last_logits_gpu(&gpu, &seq, 0, &mut c1, &mut ws).unwrap();
    assert_eq!(restored_logits, trained_logits);
}

#[test]
fn rocm_batched_decode_matches_sequential_decode_bit_for_bit() {
    let gpu = lock_shared_gpu();
    use thinking_core::backend_rocm::{DeviceBuf, GpuWorkspace};

    let mut model = lock_shared_micro_model(&gpu);
    let prompts: [&[u32]; 4] = [&[1, 2, 3], &[4, 5], &[6, 7, 8, 9], &[10]];
    let steps = 5usize;

    // 1. Sequential reference decode for each prompt.
    let mut seq_caches = model.new_gpu_kv_caches(32).unwrap();
    let mut ws = GpuWorkspace::allocate(&model.config, 8).unwrap();
    let mut expected: Vec<Vec<u32>> = Vec::new();
    for p in prompts {
        let mut next = model
            .forward_step_gpu_argmax(&gpu, p, 0, &mut seq_caches, &mut ws)
            .unwrap();
        let mut out = vec![next];
        for s in 0..steps {
            next = model
                .forward_step_gpu_argmax(&gpu, &[next], p.len() + s, &mut seq_caches, &mut ws)
                .unwrap();
            out.push(next);
        }
        expected.push(out);
    }

    // 2. Batched B=4 decode with different prompt lengths in parallel.
    let batched_caches = model.new_gpu_batched_kv_caches(4, 32).unwrap();
    let d_batch_pos = DeviceBuf::alloc_bytes(4 * std::mem::size_of::<i32>()).unwrap();
    let mut cur_toks = [0u32; 4];
    let mut positions = [0i32; 4];
    let mut actual: Vec<Vec<u32>> = vec![Vec::new(); 4];
    for (slot, p) in prompts.iter().enumerate() {
        let first = model
            .forward_step_gpu_argmax(&gpu, p, 0, &mut seq_caches, &mut ws)
            .unwrap();
        for (bc, sc) in batched_caches.iter().zip(seq_caches.iter()) {
            bc.copy_slot_from(slot, sc, p.len()).unwrap();
        }
        cur_toks[slot] = first;
        positions[slot] = p.len() as i32;
        actual[slot].push(first);
    }
    for _ in 0..steps {
        let nexts = model
            .forward_batched_decode_argmax_gpu(
                &gpu,
                &cur_toks,
                &positions,
                &batched_caches,
                &d_batch_pos,
                &mut ws,
            )
            .unwrap();
        for slot in 0..4 {
            cur_toks[slot] = nexts[slot];
            positions[slot] += 1;
            actual[slot].push(nexts[slot]);
        }
    }
    assert_eq!(actual, expected, "Batched B=4 decode diverged from sequential decode!");

    // 3. Verify inactive slots (pos == -1) do not corrupt remaining active slots.
    let mut mixed_pos = positions;
    mixed_pos[0] = -1;
    mixed_pos[2] = -1;
    let next_mixed = model
        .forward_batched_decode_argmax_gpu(
            &gpu,
            &cur_toks,
            &mixed_pos,
            &batched_caches,
            &d_batch_pos,
            &mut ws,
        )
        .unwrap();
    for &slot in &[1usize, 3usize] {
        let mut ref_caches = model.new_gpu_kv_caches(32).unwrap();
        let mut tok = model
            .forward_step_gpu_argmax(&gpu, prompts[slot], 0, &mut ref_caches, &mut ws)
            .unwrap();
        for s in 0..=steps {
            tok = model
                .forward_step_gpu_argmax(&gpu, &[tok], prompts[slot].len() + s, &mut ref_caches, &mut ws)
                .unwrap();
        }
        assert_eq!(next_mixed[slot], tok, "Active slot {slot} diverged with inactive peers!");
    }

    // 4. Verify bounds checks reject oversized batch, KV overflow, and src.max_seq overflow.
    let err_batch = model.forward_batched_decode_argmax_gpu(
        &gpu,
        &[1, 2, 3, 4, 5],
        &[1, 1, 1, 1, 1],
        &batched_caches,
        &DeviceBuf::alloc_bytes(5 * std::mem::size_of::<i32>()).unwrap(),
        &mut ws,
    );
    assert!(err_batch.is_err(), "batch > bcache.batch_size must fail");
    let err_overflow = model.forward_batched_decode_argmax_gpu(
        &gpu,
        &cur_toks,
        &[32, 1, 1, 1],
        &batched_caches,
        &d_batch_pos,
        &mut ws,
    );
    assert!(err_overflow.is_err(), "pos >= bcache.max_seq must fail");
    let small_seq = model.new_gpu_kv_caches(4).unwrap();
    assert!(
        batched_caches[0].copy_slot_from(0, &small_seq[0], 8).is_err(),
        "copy_slot_from with seq_len > src.max_seq must fail"
    );

    // 5. Verify fused GPU CE + LM-head backward matches CPU cross-entropy + lm_head_backward_rows_gpu.
    use thinking_core::engine::lora_grad::cross_entropy_grad_row;
    let seq = [1u32, 2, 3, 4, 5, 6];
    let x_prefix = model
        .forward_frozen_prefix_gpu(&gpu, &seq[..5], 1, &mut seq_caches, &mut ws)
        .unwrap();
    let ref_acts = model
        .forward_top_k_from_prefix_gpu(&gpu, &x_prefix, 5, 2, 1, &mut seq_caches, &mut ws)
        .unwrap();
    let targets = &seq[3..6];
    let mut ref_d_logits = Vec::new();
    let mut ref_nll = 0.0f64;
    for (k, &t) in targets.iter().enumerate() {
        let l = &ref_acts.logits[k * ref_acts.vocab_size..(k + 1) * ref_acts.vocab_size];
        let (nll, d_row) = cross_entropy_grad_row(l, t as usize, 1.0).unwrap();
        ref_nll += nll as f64;
        ref_d_logits.extend_from_slice(&d_row);
    }
    let ref_d_norm_h = model
        .lm_head_backward_rows_gpu_cached(&gpu, &ref_d_logits, targets.len(), None)
        .unwrap();
    let fused = model
        .forward_top_k_ce_backward_gpu(
            &gpu,
            &x_prefix,
            5,
            2,
            targets,
            1,
            None,
            true,
            &mut seq_caches,
            &mut ws,
        )
        .unwrap();
    assert!(
        (fused.nll_sum - ref_nll).abs() < 1e-4,
        "fused GPU CE NLL mismatch: got {} vs ref {}",
        fused.nll_sum,
        ref_nll
    );
    let max_diff = fused
        .d_norm_h
        .iter()
        .zip(ref_d_norm_h.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-2,
        "fused GPU CE d_norm_h mismatch: max_diff={max_diff}"
    );

    // 6. Verify fused GPU CE `compute_backward == false` matches NLL without grad allocation,
    // and verify exact multi-layer `mlp_backward_gpu` with both rank == 0 and non-zero LoRA (A, B).
    let nll_only = model
        .forward_top_k_ce_backward_gpu(&gpu, &x_prefix, 5, 2, targets, 1, None, false, &mut seq_caches, &mut ws)
        .unwrap();
    assert!((nll_only.nll_sum - ref_nll).abs() < 1e-4);
    assert!(nll_only.d_norm_h.is_empty());

    reset_micro_model(&mut model);
    let m2 = &mut *model;
    m2.spawn_zero_init_expert_slot_top_half("test_2layer", 4).unwrap();
    let x_pre0 = m2
        .forward_frozen_prefix_gpu(&gpu, &seq[..5], 0, &mut seq_caches, &mut ws)
        .unwrap();
    let acts2 = m2
        .forward_top_k_ce_backward_gpu(&gpu, &x_pre0, 5, 2, targets, 0, None, true, &mut seq_caches, &mut ws)
        .unwrap();
    assert_eq!(acts2.layer_indices, vec![0, 1]);
    assert_eq!(acts2.x_mid_per_layer[0].len(), targets.len() * m2.config.hidden_size);
    assert_eq!(acts2.h_o_per_layer[0].len(), targets.len() * acts2.q_dim);
    assert!(acts2.d_gate_up_per_layer[0].is_some());
    assert_eq!(acts2.x_mid_per_layer[1].len(), targets.len() * m2.config.hidden_size);
    let gu_dev = acts2.d_gate_up_per_layer[1].as_ref().expect("gpu gate_up");
    let d_x_mid = m2
        .mlp_backward_gpu_dev(
            &gpu,
            1,
            &acts2.d_norm_h,
            &acts2.x_mid_per_layer[1],
            gu_dev,
            &acts2.norm2_w_per_layer[1],
            None,
            None,
            &[],
            &[],
            0,
            targets.len(),
        )
        .unwrap();
    assert_eq!(d_x_mid.len(), targets.len() * m2.config.hidden_size);
    assert!(d_x_mid.iter().all(|v| v.is_finite()));
    let diff_from_id: f32 = d_x_mid
        .iter()
        .zip(acts2.d_norm_h.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(diff_from_id > 1e-4, "mlp_backward_gpu must propagate non-trivial MLP Jacobian");

    let d_h = m2.config.hidden_size;
    let a_nz = vec![0.1f32; d_h * 4];
    let b_nz = vec![0.05f32; 4 * d_h];
    let d_x_mid_lora = m2
        .mlp_backward_gpu_dev(
            &gpu,
            1,
            &acts2.d_norm_h,
            &acts2.x_mid_per_layer[1],
            gu_dev,
            &acts2.norm2_w_per_layer[1],
            None,
            None,
            &a_nz,
            &b_nz,
            4,
            targets.len(),
        )
        .unwrap();
    assert!(d_x_mid_lora.iter().all(|v| v.is_finite()));
    let lora_delta: f32 = d_x_mid_lora
        .iter()
        .zip(d_x_mid.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(lora_delta > 1e-4, "non-zero LoRA (A, B) must contribute to mlp_backward_gpu");
    assert!(
        m2.mlp_backward_gpu_dev(
            &gpu,
            1,
            &acts2.d_norm_h,
            &acts2.x_mid_per_layer[1],
            gu_dev,
            &acts2.norm2_w_per_layer[1],
            None,
            None,
            &[0.0],
            &b_nz,
            4,
            targets.len(),
        )
        .is_err(),
        "mismatched LoRA (a_l, b_l) lengths with rank > 0 must fail"
    );
}

#[test]
fn rocm_batched_decode_rejects_oob_slot_ids_and_invalid_caches() {
    let gpu = lock_shared_gpu();
    use thinking_core::backend_rocm::{DeviceBuf, GpuWorkspace};

    let mut model = lock_shared_micro_model(&gpu);
    let batched_caches = model.new_gpu_batched_kv_caches(2, 16).unwrap();
    let d_batch_pos = DeviceBuf::alloc_bytes(2 * std::mem::size_of::<i32>()).unwrap();
    let d_slot_ids = DeviceBuf::alloc_bytes(2 * std::mem::size_of::<i32>()).unwrap();
    let mut ws = GpuWorkspace::allocate(&model.config, 4).unwrap();

    // Negative slot_id must fail in both argmax and logits paths.
    assert!(model
        .forward_batched_decode_argmax_slots_gpu(
            &gpu,
            &[1, 2],
            &[0, 0],
            Some(&[-1, 0]),
            &batched_caches,
            &d_batch_pos,
            Some(&d_slot_ids),
            &mut ws,
        )
        .is_err());
    assert!(model
        .forward_batched_decode_logits_slots_gpu(
            &gpu,
            &[1, 2],
            &[0, 0],
            Some(&[-1, 0]),
            &batched_caches,
            &d_batch_pos,
            Some(&d_slot_ids),
            &mut ws,
        )
        .is_err());

    // Out-of-bounds slot_id (>= bcache.batch_size) must fail in both paths.
    assert!(model
        .forward_batched_decode_argmax_slots_gpu(
            &gpu,
            &[1, 2],
            &[0, 0],
            Some(&[0, 2]),
            &batched_caches,
            &d_batch_pos,
            Some(&d_slot_ids),
            &mut ws,
        )
        .is_err());
    assert!(model
        .forward_batched_decode_logits_slots_gpu(
            &gpu,
            &[1, 2],
            &[0, 0],
            Some(&[0, 2]),
            &batched_caches,
            &d_batch_pos,
            Some(&d_slot_ids),
            &mut ws,
        )
        .is_err());

    // Some(slot_ids) with d_slot_ids=None, truncated caches, and pos >= max_seq must fail in logits path.
    assert!(model
        .forward_batched_decode_logits_slots_gpu(
            &gpu,
            &[1, 2],
            &[0, 0],
            Some(&[0, 1]),
            &batched_caches,
            &d_batch_pos,
            None,
            &mut ws,
        )
        .is_err());
    assert!(model
        .forward_batched_decode_logits_slots_gpu(
            &gpu,
            &[1, 2],
            &[0, 0],
            None,
            &batched_caches[..1],
            &d_batch_pos,
            None,
            &mut ws,
        )
        .is_err());
    assert!(model
        .forward_batched_decode_logits_slots_gpu(
            &gpu,
            &[1, 2],
            &[16, 0],
            None,
            &batched_caches,
            &d_batch_pos,
            None,
            &mut ws,
        )
        .is_err());
}

#[test]
fn rocm_mlp_backward_dev_handles_bottleneck_inter_lt_d_and_rejects_undersized_bufs() {
    let gpu = lock_shared_gpu();
    use thinking_core::backend_rocm::{DeviceBuf, GpuTransformerBlock};
    use thinking_core::model::gated_experts::GatedExpertBank;

    // Bottleneck MLP where inter < d and num_rows * d * 4 > next_pow2(num_rows * inter * 4):
    // d=64, inter=32, num_rows=32 -> inter buffer = 4096 B, d buffer = 8192 B.
    let mut cfg = ModelConfig::micro_test();
    cfg.hidden_size = 64;
    cfg.intermediate_size = 32;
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
    let rq = make_bf16_raw(q_dim, d, 21);
    let rk = make_bf16_raw(kv_dim, d, 22);
    let rv = make_bf16_raw(kv_dim, d, 23);
    let w_qkv =
        GpuBf16Matrix::from_concat_bf16_bytes(&[(&rq, q_dim), (&rk, kv_dim), (&rv, kv_dim)], d)
            .unwrap();
    let rg = make_bf16_raw(inter, d, 25);
    let ru = make_bf16_raw(inter, d, 26);
    let w_gate_up =
        GpuBf16Matrix::from_concat_bf16_bytes(&[(&rg, inter), (&ru, inter)], d).unwrap();
    let block = GpuTransformerBlock {
        layer_idx: 0,
        num_q_heads: cfg.num_attention_heads,
        num_kv_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        rope_theta: cfg.rope_theta,
        rms_norm_eps: cfg.rms_norm_eps,
        use_rope: true,
        norm1_gpu: DeviceBuf::from_f32_slice(&vec![1.0; d]).unwrap(),
        norm2_gpu: DeviceBuf::from_f32_slice(&vec![1.0; d]).unwrap(),
        w_qkv: w_qkv.into(),
        w_o: GpuBf16Matrix::from_bf16_bytes(&make_bf16_raw(d, q_dim, 24), d, q_dim)
            .unwrap()
            .into(),
        w_gate_up: w_gate_up.into(),
        w_down: GpuBf16Matrix::from_bf16_bytes(&make_bf16_raw(d, inter, 27), d, inter)
            .unwrap()
            .into(),
        q_experts: GatedExpertBank::new(d, q_dim, 4, 2, 1),
        o_experts: GatedExpertBank::new(q_dim, d, 4, 2, 1),
        mlp_experts: GatedExpertBank::new(d, d, 4, 2, 1),
        gpu_experts: Default::default(),
    };
    let emb_raw = make_bf16_raw(cfg.vocab_size, d, 79);
    let embed_tokens_bf16_host: Vec<u16> = emb_raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    let lm_head_gpu = GpuBf16Matrix::from_bf16_bytes(&emb_raw, cfg.vocab_size, d)
        .unwrap()
        .into();
    let model = thinking_core::backend_rocm::GpuResidentModel {
        config: cfg,
        blocks: vec![block],
        final_norm_gpu: DeviceBuf::from_f32_slice(&vec![1.0; d]).unwrap(),
        embed_tokens_bf16_host,
        lm_head_gpu,
    };

    let num_rows = 32;
    let d_x_out = vec![0.1f32; num_rows * d];
    let x_mid = vec![0.2f32; num_rows * d];
    let norm2_w = vec![1.0f32; d];
    let gu_dev = DeviceBuf::from_f32_slice(&vec![0.05f32; num_rows * 2 * inter]).unwrap();

    let grad = model
        .mlp_backward_gpu_dev(
            &gpu, 0, &d_x_out, &x_mid, &gu_dev, &norm2_w, None, None, &[], &[], 0, num_rows,
        )
        .expect("bottleneck inter < d MLP backward must succeed without VRAM overflow");
    assert_eq!(grad.len(), num_rows * d);
    assert!(grad.iter().all(|v| v.is_finite()));

    // Undersized gate_up_dev, cached_w_down, and cached_w_gate_up must all be rejected cleanly.
    let tiny = DeviceBuf::alloc_bytes(4).unwrap();
    assert!(model
        .mlp_backward_gpu_dev(
            &gpu, 0, &d_x_out, &x_mid, &tiny, &norm2_w, None, None, &[], &[], 0, num_rows,
        )
        .is_err());
    assert!(model
        .mlp_backward_gpu_dev(
            &gpu, 0, &d_x_out, &x_mid, &gu_dev, &norm2_w, Some(&tiny), None, &[], &[], 0, num_rows,
        )
        .is_err());
    assert!(model
        .mlp_backward_gpu_dev(
            &gpu, 0, &d_x_out, &x_mid, &gu_dev, &norm2_w, None, Some(&tiny), &[], &[], 0, num_rows,
        )
        .is_err());
}

#[test]
fn rocm_frozen_prefix_pair_matches_independent_forward() {
    let gpu = lock_shared_gpu();
    use thinking_core::backend_rocm::GpuWorkspace;

    let mut model = lock_shared_micro_model(&gpu);
    let mut caches = model.new_gpu_kv_caches(32).unwrap();
    let mut ws = GpuWorkspace::allocate(&model.config, 16).unwrap();
    let stop_layer = 1usize;

    let cases: &[(&[u32], &[u32], usize, &str)] = &[
        (&[1, 2, 3, 4, 5, 6], &[1, 2, 3, 7, 8], 3, "normal shared prefix"),
        (&[1, 2, 3, 4], &[5, 6, 7], 0, "shared=0"),
        (&[1, 2, 3, 4], &[9, 2, 3, 8], 3, "mismatched prefix fallback"),
        (&[1, 2, 3, 4, 5], &[1, 2, 3], 3, "empty lose suffix"),
    ];
    for &(win, lose, shared, label) in cases {
        let (pw, pl) = model
            .forward_frozen_prefix_pair_gpu(&gpu, win, lose, shared, stop_layer, &mut caches, &mut ws)
            .unwrap();
        let rw = model
            .forward_frozen_prefix_gpu(&gpu, win, stop_layer, &mut caches, &mut ws)
            .unwrap();
        let rl = model
            .forward_frozen_prefix_gpu(&gpu, lose, stop_layer, &mut caches, &mut ws)
            .unwrap();
        assert_eq!(pw.len(), rw.len(), "{label} win len mismatch");
        assert_eq!(pl.len(), rl.len(), "{label} lose len mismatch");
        let max_w = pw
            .iter()
            .zip(rw.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_l = pl
            .iter()
            .zip(rl.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_w < 1e-4, "{label} win diverged: max_diff={max_w}");
        assert!(max_l < 1e-4, "{label} lose diverged: max_diff={max_l}");
    }
}

/// Manual live 3B verified-task wave (`--ignored`): proves the full GPU loop and persistence.
#[test]
#[ignore = "live 3B training wave; run manually in WSL2 with --ignored"]
fn rocm_live_gpu_micro_wave_training() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use std::path::PathBuf;
    use std::time::Instant;
    use thinking_core::shell::gpu_train::{run_training_waves, TrainingOptions};
    use thinking_core::shell::model_loader::{load_gpu_resident, load_tokenizer_from_dir, GpuQuantMode};

    let home = std::env::var("HOME").unwrap_or_default();
    let dir = PathBuf::from(home).join(".thinking-core/models/SmolLM3-3B");
    if !dir.join("config.json").exists() {
        eprintln!("[bench] skip: set HOME with ~/.thinking-core/models/SmolLM3-3B present");
        return;
    }
    let tok = load_tokenizer_from_dir(&dir).unwrap();
    let gpu = RocmBackend::new().expect("RocmBackend::new failed");
    let quant = std::env::var("TC_BENCH_QUANT").unwrap_or_else(|_| "q4".to_string());
    let mode = if quant.eq_ignore_ascii_case("bf16") {
        GpuQuantMode::Bf16
    } else {
        GpuQuantMode::Q4
    };
    let mut model = load_gpu_resident(&dir, 16, 1, None, mode).unwrap();
    let experts_path = std::env::temp_dir().join(format!(
        "thinking_core_live_experts_{}.tc",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&experts_path);

    let options = TrainingOptions {
        experts_path: experts_path.clone(),
        kl_budget: 0.05,
        min_improvement: 1e-6,
        scale: 0.002,
        task_count: 2,
    };
    let t = Instant::now();
    let summary = run_training_waves(&mut model, &gpu, &tok, &options, None, 2)
        .expect("live verified-task training waves failed");
    eprintln!(
        "[bench] gpu_wave quant={} waves={} accepted={} now={} baseline={:.4} candidate={:.4} acc={}/{}->{}/{} kl={:.4} slots={} scale={:.5} persisted={} elapsed={:.1}s",
        quant,
        summary.waves_committed,
        summary.accepted_total,
        summary.accepted_now,
        summary.baseline,
        summary.candidate,
        summary.baseline_matched,
        summary.answer_tokens,
        summary.candidate_matched,
        summary.answer_tokens,
        summary.kl,
        summary.slots,
        summary.scale,
        summary.persisted,
        t.elapsed().as_secs_f64()
    );
    assert!(summary.baseline.is_finite() && summary.candidate.is_finite());
    assert!(summary.answer_tokens > 0, "verified tasks must score answer tokens");
    assert!(summary.kl.is_finite() && summary.kl >= 0.0);
    assert!(summary.waves_committed >= 2);
    if summary.persisted {
        assert!(experts_path.exists(), "accepted wave must persist expert deltas");
    }
    let _ = std::fs::remove_file(&experts_path);
}
