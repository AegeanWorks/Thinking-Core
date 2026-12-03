use thinking_core::backend::Tensor2D;
use thinking_core::engine::kv_cache::RadixKvCache;
use thinking_core::engine::snapshot::{OptimizerState, TransactionalSnapshot};
use thinking_core::engine::wave_fsm::{transition, WaveEvent, WaveState};
use thinking_core::eval::gates::Tier1KlGate;
use thinking_core::model::gated_experts::GatedExpertBank;
use thinking_core::types::GateVerdict;

#[test]
fn bug1a_radix_kv_eviction_must_not_orphan_child_pages() {
    // Capacity = 3 pages. Insert a 3-page chain [P0 -> P1 -> P2], then a 4th page [P3].
    // Evicting a leaf (P2) keeps P0 and P1 reachable; evicting P0 would orphan P1 and P2!
    let mut kv = RadixKvCache::new(2, 3);
    let chain: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
    kv.match_and_insert(&chain);
    assert_eq!(kv.cached_page_count(), 3);

    // Insert a sibling root page [99, 100] forcing 1 eviction.
    kv.match_and_insert(&[99, 100]);
    assert_eq!(kv.cached_page_count(), 3);

    // The root [1, 2] MUST still be reachable (at least 2 matched tokens on prefix [1, 2, 3, 4]).
    let m = kv.match_and_insert(&[1, 2, 3, 4]);
    assert!(
        m.matched_tokens >= 2,
        "Root page was evicted leaving orphaned children: matched_tokens={}",
        m.matched_tokens
    );
}

#[test]
fn bug1b_prune_dead_slots_must_remap_masked_slot_index() {
    let mut bank = GatedExpertBank::new(4, 4, 2, 1, 3);
    bank.experts[0].meta.routing_hits = 5;
    bank.experts[1].meta.routing_hits = 0; // dead -> will be pruned
    bank.experts[2].meta.routing_hits = 3;
    bank.masked_slot = Some(2); // masking old slot 2

    let pruned = bank.prune_dead_slots(1);
    assert_eq!(pruned, 1);
    assert_eq!(bank.experts.len(), 2);
    // Old slot 2 shifted to index 1, so masked_slot MUST remap to Some(1)!
    assert_eq!(bank.masked_slot, Some(1));
}

#[test]
fn bug3a_wave_fsm_rejects_impossible_counts_nan_alpha_and_non_monotonic_dampen() {
    let rolling = WaveState::RollingOut { wave: 0, micro_wave: 0 };
    assert!(
        transition(rolling, WaveEvent::RolloutsVerified { passed: 5, total: 4 }).is_err(),
        "passed > total must be rejected"
    );

    let verified = WaveState::Verified {
        wave: 0,
        micro_wave: 0,
        passed: 1,
        total: 2,
    };
    assert!(
        transition(verified, WaveEvent::UpdateApplied { alpha: f32::NAN }).is_err(),
        "NaN alpha must be rejected"
    );
    assert!(
        transition(verified, WaveEvent::UpdateApplied { alpha: 0.0 }).is_err(),
        "zero alpha must be rejected"
    );

    let cand = WaveState::CandidateReady {
        wave: 0,
        micro_wave: 0,
        alpha: 0.5,
    };
    assert!(
        transition(
            cand,
            WaveEvent::Tier1Verdict(GateVerdict::Dampen {
                kl_drift: 0.1,
                next_alpha: 0.5,
            })
        )
        .is_err(),
        "non-monotonic dampen (next_alpha >= current_alpha) must be rejected"
    );
}

#[test]
fn bug3b_tier1_kl_gate_must_rollback_immediately_on_nan_without_autogrow() {
    let mut gate = Tier1KlGate {
        anchors: Vec::new(),
        kl_budget: 0.05,
        conflict_threshold: 2,
        consecutive_conflicts: 0,
    };
    // Repeated NaN overflow must ALWAYS Rollback and NEVER trigger AutoGrow.
    for _ in 0..4 {
        let v = gate.decide(f32::NAN, 0.25);
        assert!(
            matches!(v, GateVerdict::Rollback { .. }),
            "NaN KL drift must rollback immediately, got {v:?}"
        );
    }
    assert_eq!(gate.consecutive_conflicts, 0);
}

#[test]
fn bug3c_snapshot_dampening_rejects_nan_and_out_of_range_alpha() {
    let mut bank = GatedExpertBank::new(4, 4, 2, 1, 1);
    bank.experts[0].b = Tensor2D::new(2, 4, vec![1.0; 8]).unwrap();
    let opt = OptimizerState::zeros(8);
    let snap = TransactionalSnapshot::capture(&bank, &opt);

    assert!(snap.apply_alpha_dampening(&mut bank, f32::NAN).is_err());
    assert!(snap.apply_alpha_dampening(&mut bank, -0.5).is_err());
    assert!(snap.apply_alpha_dampening(&mut bank, 1.5).is_err());
    // Original weights must remain completely intact (not NaN).
    assert!((bank.experts[0].b.data[0] - 1.0).abs() < 1e-6);
}

#[test]
fn bug1a_and_1b_extended_orphan_invariant_and_freeze_bounds() {
    let mut kv = RadixKvCache::new(2, 4);
    for seed in 0u32..12 {
        let chain: Vec<u32> = (0..8).map(|i| seed * 100 + i).collect();
        kv.match_and_insert(&chain);
        assert!(!kv.has_orphan_pages(), "Orphaned KV page detected on seed {seed}");
    }

    let mut bank = GatedExpertBank::new(4, 4, 2, 1, 2);
    assert!(bank.freeze_existing_for_warmup(5).is_err());
    assert!(bank.freeze_existing_for_warmup(1).is_ok());
    assert!(bank.experts[0].meta.frozen);
    assert!(!bank.experts[1].meta.frozen);

    // Pruning the masked slot itself clears masked_slot to None.
    bank.experts[0].meta.routing_hits = 5;
    bank.experts[1].meta.routing_hits = 0;
    bank.masked_slot = Some(1);
    assert_eq!(bank.prune_dead_slots(1), 1);
    assert_eq!(bank.masked_slot, None);
}

#[test]
fn bug2a_gpu_arbiter_enforces_mutual_exclusion_and_zero_loss_preemption() {
    use thinking_core::engine::arbiter::{ArbiterState, GpuArbiter, GpuJob, JobPriority};

    let mut arbiter = GpuArbiter::new();
    arbiter.submit(GpuJob {
        id: "bg-wave-1".into(),
        priority: JobPriority::BackgroundMicroWave,
    });
    let started = arbiter.start_next().unwrap();
    assert_eq!(started.id, "bg-wave-1");
    assert!(matches!(arbiter.state(), ArbiterState::RunningBackground(_)));

    // A UserTurn arrives while background work holds the GPU.
    arbiter.submit(GpuJob {
        id: "user-edit-1".into(),
        priority: JobPriority::UserTurn,
    });
    assert!(matches!(arbiter.state(), ArbiterState::PreemptingBackground(_)));
    assert!(arbiter.should_yield_background());

    // Strict mutual exclusion: start_next MUST return None until background yields!
    assert!(arbiter.start_next().is_none());

    // Background yields cleanly -> re-queued at front, GPU becomes Idle.
    let yielded = arbiter.yield_background().unwrap();
    assert_eq!(yielded.id, "bg-wave-1");
    assert_eq!(arbiter.state(), &ArbiterState::Idle);

    // Now UserTurn runs exclusively.
    let user_job = arbiter.start_next().unwrap();
    assert_eq!(user_job.id, "user-edit-1");
    assert!(matches!(arbiter.state(), ArbiterState::RunningUser(_)));
    arbiter.finish_active().unwrap();

    // Yielded background job resumes without being lost.
    let resumed_bg = arbiter.start_next().unwrap();
    assert_eq!(resumed_bg.id, "bg-wave-1");
}

#[test]
fn bug3a_wave_fsm_recovers_cleanly_from_expert_spawn_failure() {
    use thinking_core::engine::wave_fsm::ShellEffect;

    let pending = WaveState::AutoGrowPending {
        wave: 2,
        micro_wave: 7,
        conflict_count: 3,
    };
    let (next, eff) = transition(pending, WaveEvent::ExpertSpawnFailed).unwrap();
    assert_eq!(next, WaveState::Idle { wave: 2, micro_wave: 7 });
    assert_eq!(eff, ShellEffect::RestoreSnapshot);
}
