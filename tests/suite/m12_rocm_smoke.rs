//! Live AMD ROCm GPU smoke tests (`--features rocm`).
//!
//! Runs on real AMD Radeon RX 9060 XT 16 GB (`gfx1200`) inside WSL2 Ubuntu 24.04
//! (`librocdxg` + `libamdhip64` + `librocblas`). Verifies:
//! 1. Hardware detection & ~16 GB VRAM query via HIP.
//! 2. Exact `rocblas_sgemm` numerical parity with `CpuBackend::matmul` (<1e-4).
//! 3. Live `ThinkingCoreModel` forward + `LiveCoreSession` Wave 0 -> Wave 1
//!    commit and `WaveChain` rollback executing on `RocmBackend`.

use thinking_core::backend::{CpuBackend, Tensor2D, TensorBackend};
use thinking_core::backend_rocm::{rocm_device_info, RocmBackend};
use thinking_core::engine::live_session::{LiveCoreSession, LiveInvariantGuard, LiveUpdateOutcome};
use thinking_core::engine::wave_chain::VerificationTier;
use thinking_core::eval::gates::Tier1KlGate;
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
