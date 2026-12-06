//! Wave 2 State-Machine Audit Regression Tests (Issues 4-7 in `docs/state_machines.md`).
//!
//! Covers:
//! - Issue 4A: `LiveCoreSession::run_live_micro_wave` unwinds weights, `wave_state`, and
//!   `arbiter` atomically on any backend `?` error (zero wedging).
//! - Issue 4B: `run_live_micro_wave` defers without popping/dropping queued `UserTurn`s.
//! - Issue 4C: `rollback_quality_to_verified` rejects busy arbiter & resets `consecutive_conflicts`.
//! - Issue 5A: `write_atomic_with_bak` uses unique `(pid, seq)` temp files under concurrency.
//! - Issue 6A: `ReusableSandbox` rejects empty `SEARCH` blocks and keeps `reset()` retry-safe.
//! - Issue 7A: `should_promote_milestone` rejects `NaN`/`Inf` holdout metrics.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use thinking_core::backend::{CpuBackend, Tensor2D, TensorBackend};
use thinking_core::engine::arbiter::{ArbiterState, GpuJob, JobPriority};
use thinking_core::engine::live_session::{LiveCoreSession, LiveInvariantGuard, LiveUpdateOutcome};
use thinking_core::engine::wave_chain::VerificationTier;
use thinking_core::engine::wave_fsm::WaveState;
use thinking_core::eval::gates::Tier1KlGate;
use thinking_core::eval::holdout::{should_promote_milestone, HoldoutReport};
use thinking_core::model::parts::ThinkingCoreModel;
use thinking_core::shell::store::{read_with_bak_fallback, write_atomic_with_bak};
use thinking_core::shell::worktree::ReusableSandbox;
use thinking_core::types::{ModelConfig, MultiFilePatch, PatchHunk, PreferencePair};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let n = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "thinking_core_{prefix}_{}_{}",
        std::process::id(),
        n
    ))
}

/// Fault-injecting backend that fails inside `matmul` to simulate a GPU runtime error mid-wave.
struct FailingBackend;

impl TensorBackend for FailingBackend {
    fn name(&self) -> &'static str {
        "failing-test-backend"
    }
    fn matmul(&self, _: &Tensor2D, _: &Tensor2D) -> Result<Tensor2D, String> {
        Err("simulated GPU runtime error".to_string())
    }
    fn add(&self, a: &Tensor2D, b: &Tensor2D) -> Result<Tensor2D, String> {
        CpuBackend.add(a, b)
    }
    fn scale(&self, a: &Tensor2D, f: f32) -> Tensor2D {
        CpuBackend.scale(a, f)
    }
    fn rms_norm(&self, x: &Tensor2D, w: &[f32], eps: f32) -> Result<Tensor2D, String> {
        CpuBackend.rms_norm(x, w, eps)
    }
    fn silu(&self, x: &Tensor2D) -> Tensor2D {
        CpuBackend.silu(x)
    }
    fn softmax_rows(&self, x: &Tensor2D) -> Tensor2D {
        CpuBackend.softmax_rows(x)
    }
    fn log_softmax_rows(&self, x: &Tensor2D) -> Tensor2D {
        CpuBackend.log_softmax_rows(x)
    }
    fn sdpa(
        &self,
        q: &Tensor2D,
        k: &Tensor2D,
        v: &Tensor2D,
        c: Option<usize>,
    ) -> Result<Tensor2D, String> {
        CpuBackend.sdpa(q, k, v, c)
    }
    fn split_kv_lse(
        &self,
        q: &Tensor2D,
        kp: &Tensor2D,
        vp: &Tensor2D,
        ks: &Tensor2D,
        vs: &Tensor2D,
        cs: bool,
    ) -> Result<Tensor2D, String> {
        CpuBackend.split_kv_lse(q, kp, vp, ks, vs, cs)
    }
}

fn make_session() -> LiveCoreSession {
    let b = CpuBackend;
    let cfg = ModelConfig::micro_test();
    let mut model = ThinkingCoreModel::new_seeded(cfg.clone(), 4, 2);
    let anchors = vec![("a1".to_string(), Tensor2D::seeded(4, cfg.hidden_size, 77, 0.5))];
    let gate = Tier1KlGate::build(&b, &mut model, &anchors, 0.05, 3).unwrap();
    LiveCoreSession::new(model, gate, LiveInvariantGuard::default_v10(), 32)
}

fn pair(id: &str) -> PreferencePair {
    PreferencePair {
        task_id: id.into(),
        prompt: "p".into(),
        chosen_response: "c".into(),
        rejected_response: "r".into(),
        surprise: 1.0,
    }
}

#[test]
fn issue4a_micro_wave_unwinds_weights_fsm_and_arbiter_on_backend_error() {
    let mut session = make_session();
    let top = session.model.blocks.len() - 1;
    let orig_w = session.model.blocks[top].mlp_experts.experts[0].b.data[0];

    session.enqueue_verified_work(pair("err-wave"));
    let res = session.run_live_micro_wave(&FailingBackend, 0.01, |m, opt| {
        m.blocks[top].mlp_experts.experts[0].b.data[0] = 999.0;
        opt.step = 42;
    });
    assert!(res.is_err(), "expected simulated backend failure");

    // Invariants: weights restored, arbiter Idle, wave_state Idle!
    assert_eq!(session.model.blocks[top].mlp_experts.experts[0].b.data[0], orig_w);
    assert_eq!(session.optimizer.step, 0);
    assert_eq!(session.arbiter.state(), &ArbiterState::Idle);
    assert!(matches!(session.wave_state, WaveState::Idle { .. }));

    // Next micro-wave succeeds cleanly (session is NOT wedged!).
    session.enqueue_verified_work(pair("ok-after-err"));
    let ok = session
        .run_live_micro_wave(&CpuBackend, 0.01, |m, opt| {
            m.blocks[top].mlp_experts.experts[0].b.data[0] += 0.0005;
            opt.step = 1;
        })
        .unwrap();
    assert!(matches!(ok, LiveUpdateOutcome::Committed { weight_version: 1, .. }));
}

#[test]
fn issue4b_micro_wave_deferral_never_drops_queued_user_turn() {
    let mut session = make_session();
    session.enqueue_verified_work(pair("bg-1"));
    session.submit_user_turn("user-turn-42");

    let out = session
        .run_live_micro_wave(&CpuBackend, 0.01, |_, _| {})
        .unwrap();
    assert_eq!(out, LiveUpdateOutcome::DeferredForUser);

    // Crucial: user-turn-42 MUST still be queued and dispatchable!
    assert!(session.arbiter.has_pending_user_turn());
    let dispatched = session.arbiter.start_next().expect("user turn was dropped!");
    assert_eq!(dispatched.id, "user-turn-42");
    assert_eq!(dispatched.priority, JobPriority::UserTurn);
}

#[test]
fn issue4c_rollback_rejects_busy_arbiter_and_resets_conflict_counter() {
    let mut session = make_session();
    let top = session.model.blocks.len() - 1;
    session.enqueue_verified_work(pair("t1"));
    let _ = session
        .run_live_micro_wave(&CpuBackend, 0.01, |m, _| {
            m.blocks[top].mlp_experts.experts[0].b.data[0] += 0.001;
        })
        .unwrap();
    session.kl_gate.consecutive_conflicts = 2;

    // While GPU is busy with a user turn, rollback must be rejected.
    session.arbiter.submit(GpuJob {
        id: "u1".into(),
        priority: JobPriority::UserTurn,
    });
    let _ = session.arbiter.start_next();
    assert!(session
        .rollback_quality_to_verified(VerificationTier::Tier2Milestone)
        .is_err());

    // Once Idle, rollback succeeds AND clears stale conflict counter.
    session.arbiter.finish_active().unwrap();
    let rb = session
        .rollback_quality_to_verified(VerificationTier::Tier2Milestone)
        .unwrap();
    assert_eq!(rb.restored_version, 0);
    assert_eq!(session.kl_gate.consecutive_conflicts, 0);
}

#[test]
fn issue5a_atomic_store_uses_unique_temp_files_across_concurrent_writes() {
    let dir = unique_temp_dir("store_conc");
    fs::create_dir_all(&dir).unwrap();
    let handles: Vec<_> = (0..4)
        .map(|tid| {
            let p = dir.join(format!("state_{tid}.bin"));
            std::thread::spawn(move || {
                for i in 0..3u8 {
                    let payload = vec![b'A' + tid as u8, i];
                    write_atomic_with_bak(&p, &payload).unwrap();
                    let read = read_with_bak_fallback(&p, |b| b.len() == 2).unwrap();
                    assert_eq!(read, payload);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn issue6a_sandbox_rejects_empty_search_and_reset_is_idempotent() {
    let dir = unique_temp_dir("sandbox_fsm");
    let mut sb = ReusableSandbox::new(dir.clone()).unwrap();
    let empty_file = dir.join("empty.txt");
    fs::write(&empty_file, "").unwrap();

    let bad_patch = MultiFilePatch {
        hunks: vec![PatchHunk {
            file_path: "empty.txt".into(),
            search: String::new(),
            replace: "injected".into(),
        }],
    };
    assert!(sb.apply_patch(&bad_patch).is_err());
    assert_eq!(fs::read_to_string(&empty_file).unwrap(), "");

    // Retry-safe idempotent reset: calling reset() twice cleanly leaves original content intact.
    let target = dir.join("a.rs");
    fs::write(&target, "fn x() -> i32 { 1 }\n").unwrap();
    sb.apply_patch(&MultiFilePatch {
        hunks: vec![PatchHunk {
            file_path: "a.rs".into(),
            search: "1".into(),
            replace: "2".into(),
        }],
    })
    .unwrap();
    sb.reset().unwrap();
    sb.reset().unwrap();
    assert_eq!(fs::read_to_string(&target).unwrap(), "fn x() -> i32 { 1 }\n");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn issue7a_holdout_promotion_rejects_nan_metrics_and_invalid_drop() {
    let base = HoldoutReport {
        unseen_pass_at_1: 0.70,
        unseen_pass_at_4: 0.85,
        anchor_retention: 0.98,
        perturbation_adaptation_rate: 0.80,
        transfer_domain_pass_at_1: 0.65,
        shared_repo_probe_rate: 0.90,
        expert_routing_entropy: 0.95,
        ablation_non_interference_ok: true,
    };
    let mut nan_cand = base.clone();
    nan_cand.unseen_pass_at_1 = f32::NAN;
    nan_cand.anchor_retention = f32::NAN;
    assert!(
        should_promote_milestone(&base, &nan_cand, 0.02).is_err(),
        "NaN candidate report must never pass Tier 2 promotion"
    );
    assert!(should_promote_milestone(&base, &base, f32::NAN).is_err());
    assert!(should_promote_milestone(&base, &base, -0.01).is_err());
    assert!(should_promote_milestone(&base, &base, 0.02).is_ok());
}

#[test]
fn issue9a_daemon_generate_enforces_gpu_arbiter_mutual_exclusion() {
    use thinking_core::shell::daemon::{send_command, LocalDaemon};

    let daemon = LocalDaemon::bind_localhost(0).unwrap();
    let addr = daemon.local_addr();
    let handle = std::thread::spawn(move || {
        let mut session = make_session();
        // Occupy GPU arbiter with an active background micro-wave.
        session.arbiter.submit(GpuJob {
            id: "bg-active".into(),
            priority: JobPriority::BackgroundMicroWave,
        });
        let _ = session.arbiter.start_next();

        daemon
            .serve_with_generate_hook(&mut session, |_, _, _| Ok("should-not-run".to_string()))
            .unwrap();
        // Arbiter must remain intact until explicitly finished.
        assert_ne!(session.arbiter.state(), &ArbiterState::Idle);
    });

    let resp = send_command(addr, "GENERATE 16 0 hello").unwrap();
    assert!(
        resp.contains("ERR gpu_arbiter_busy"),
        "expected ERR gpu_arbiter_busy, got: {resp}"
    );
    let _ = send_command(addr, "SHUTDOWN").unwrap();
    handle.join().unwrap();
}

#[test]
fn wave5_daemon_event_hook_forwards_grow_with_slot_ceiling() {
    use thinking_core::shell::daemon::{send_command, DaemonGpuEvent, LocalDaemon};

    let daemon = LocalDaemon::bind_localhost(0).unwrap();
    let addr = daemon.local_addr();
    let handle = std::thread::spawn(move || {
        let mut session = make_session();
        let mut gpu_slots = 1usize;
        daemon
            .serve_with_event_hook(&mut session, |ev| match ev {
                DaemonGpuEvent::Grow {
                    label,
                    max_hot_slots,
                } => {
                    assert_eq!(label, "rust-systems");
                    assert!(gpu_slots < max_hot_slots);
                    gpu_slots += 1;
                    Ok(format!("gpu_slots={gpu_slots}"))
                }
                DaemonGpuEvent::Generate { .. }
                | DaemonGpuEvent::GenerateStream { .. }
                | DaemonGpuEvent::Reset
                | DaemonGpuEvent::Train { .. }
                | DaemonGpuEvent::Status
                | DaemonGpuEvent::Rollback { .. } => Ok("ok".to_string()),
            })
            .unwrap();
        assert_eq!(gpu_slots, 2);
    });

    let resp = send_command(addr, "GROW rust-systems").unwrap();
    assert!(
        resp.contains("OK spawned_slot=") && resp.contains("gpu_slots=2"),
        "expected GPU slot sync in GROW reply, got: {resp}"
    );
    let _ = send_command(addr, "SHUTDOWN").unwrap();
    handle.join().unwrap();
}

#[test]
fn issue11a_daemon_grow_keeps_session_untouched_when_gpu_hook_fails() {
    use thinking_core::shell::daemon::{send_command, DaemonGpuEvent, LocalDaemon};

    let daemon = LocalDaemon::bind_localhost(0).unwrap();
    let addr = daemon.local_addr();
    let handle = std::thread::spawn(move || {
        let mut session = make_session();
        let initial_ver = session.weight_version;
        let initial_chain = session.chain.len();
        daemon
            .serve_with_event_hook(&mut session, |ev| match ev {
                DaemonGpuEvent::Grow { .. } => Err("simulated_gpu_oom".to_string()),
                DaemonGpuEvent::Generate { .. }
                | DaemonGpuEvent::GenerateStream { .. }
                | DaemonGpuEvent::Reset
                | DaemonGpuEvent::Train { .. }
                | DaemonGpuEvent::Status
                | DaemonGpuEvent::Rollback { .. } => Ok("ok".to_string()),
            })
            .unwrap();
        // Session MUST NOT be mutated if GPU grow hook failed!
        assert_eq!(session.weight_version, initial_ver);
        assert_eq!(session.chain.len(), initial_chain);
    });

    let resp = send_command(addr, "GROW math").unwrap();
    assert!(
        resp.contains("ERR simulated_gpu_oom"),
        "expected ERR simulated_gpu_oom, got: {resp}"
    );
    let _ = send_command(addr, "SHUTDOWN").unwrap();
    handle.join().unwrap();
}

#[test]
fn wave8_daemon_rollback_syncs_target_slots_to_gpu_hook() {
    use thinking_core::shell::daemon::{send_command, DaemonGpuEvent, LocalDaemon};

    let daemon = LocalDaemon::bind_localhost(0).unwrap();
    let addr = daemon.local_addr();
    let handle = std::thread::spawn(move || {
        let mut session = make_session();
        let initial_slots = session
            .model
            .blocks
            .last()
            .unwrap()
            .mlp_experts
            .experts
            .len();
        let mut gpu_slots = initial_slots;
        daemon
            .serve_with_event_hook(&mut session, |ev| match ev {
                DaemonGpuEvent::Grow { .. } => {
                    gpu_slots += 1;
                    Ok(format!("gpu_slots={gpu_slots}"))
                }
                DaemonGpuEvent::Rollback { target_slots } => {
                    gpu_slots = target_slots;
                    Ok(format!("gpu_slots={gpu_slots}"))
                }
                DaemonGpuEvent::Generate { .. }
                | DaemonGpuEvent::GenerateStream { .. }
                | DaemonGpuEvent::Reset
                | DaemonGpuEvent::Train { .. }
                | DaemonGpuEvent::Status => Ok("ok".to_string()),
            })
            .unwrap();
        assert_eq!(
            gpu_slots, initial_slots,
            "ROLLBACK must trim GPU expert slots back to restored target"
        );
    });

    let grow = send_command(addr, "GROW math").unwrap();
    assert!(grow.contains("gpu_slots=3"), "grow reply: {grow}");
    let rb = send_command(addr, "ROLLBACK").unwrap();
    assert!(
        rb.contains("OK restored=0") && rb.contains("gpu_slots=2"),
        "expected ROLLBACK to sync gpu_slots=2, got: {rb}"
    );
    let _ = send_command(addr, "SHUTDOWN").unwrap();
    handle.join().unwrap();
}
