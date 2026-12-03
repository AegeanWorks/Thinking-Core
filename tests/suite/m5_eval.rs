use thinking_core::backend::{CpuBackend, Tensor2D};
use thinking_core::engine::wave_fsm::{transition, ShellEffect, WaveEvent, WaveState};
use thinking_core::eval::gates::{sprt_evaluate, RotatingCanaryPool, SprtDecision, Tier1KlGate};
use thinking_core::model::parts::ThinkingCoreModel;
use thinking_core::types::{GateVerdict, ModelConfig};

#[test]
fn tier1_cached_mid_layer_kl_gate_commits_dampens_and_triggers_auto_grow() {
    let b = CpuBackend;
    let cfg = ModelConfig::micro_test();
    let mut model = ThinkingCoreModel::new_seeded(cfg.clone(), 4, 2);

    let anchors = vec![
        ("a1".to_string(), Tensor2D::seeded(4, cfg.hidden_size, 10, 0.5)),
        ("a2".to_string(), Tensor2D::seeded(4, cfg.hidden_size, 20, 0.5)),
    ];
    let mut gate = Tier1KlGate::build(&b, &mut model, &anchors, 0.05, 2).unwrap();

    // Unchanged model has ~0.0 KL drift -> Commit.
    let kl0 = gate.measure_kl_drift(&b, &mut model).unwrap();
    assert!(kl0 < 1e-5);
    assert!(matches!(gate.decide(kl0, 1.0), GateVerdict::Commit { .. }));

    // Marginal drift at alpha=1.0 -> Dampen to 0.5.
    assert!(matches!(
        gate.decide(0.12, 1.0),
        GateVerdict::Dampen { next_alpha, .. } if (next_alpha - 0.5).abs() < 1e-6
    ));

    // Repeated conflict at minimal alpha=0.25 -> Rollback first, then AutoGrow on threshold=2.
    assert!(matches!(gate.decide(0.20, 0.25), GateVerdict::Rollback { .. }));
    assert!(matches!(
        gate.decide(0.20, 0.25),
        GateVerdict::AutoGrow { conflict_count: 2, .. }
    ));

    // Spawning a zero-init slot on the top half keeps KL drift at ~0.0!
    model.spawn_expert_slot("auto-grown-slot", true);
    let kl_after_spawn = gate.measure_kl_drift(&b, &mut model).unwrap();
    assert!(kl_after_spawn < 1e-5);
}

#[test]
fn rotating_canary_pool_rotates_without_goodhart_repetition() {
    let ids: Vec<String> = (0..20).map(|i| format!("c-{i}")).collect();
    let mut pool = RotatingCanaryPool::new(ids);

    let s1 = pool.next_slice(6);
    let s2 = pool.next_slice(6);
    assert_eq!(s1.len(), 6);
    assert_eq!(s2.len(), 6);
    assert_ne!(s1, s2);
    assert!(s1.iter().all(|id| !s2.contains(id)));
}

#[test]
fn sprt_early_stopping_accepts_clear_win_and_rejects_regression() {
    // Clear improvement: 25/30 passes vs baseline 0.50 -> target 0.75.
    assert_eq!(sprt_evaluate(25, 30, 0.50, 0.75), SprtDecision::AcceptImproved);
    // Clear regression: 10/30 passes vs baseline 0.50 -> target 0.75.
    assert_eq!(sprt_evaluate(10, 30, 0.50, 0.75), SprtDecision::RejectRegression);
    // Early ambiguous sample: 2/3 -> Continue.
    assert_eq!(sprt_evaluate(2, 3, 0.50, 0.75), SprtDecision::Continue);
}

#[test]
fn wave_fsm_models_golden_debug_dampen_autogrow_and_rejects_illegal_transitions() {
    let s0 = WaveState::Idle { wave: 0, micro_wave: 0 };

    // Illegal jump straight to UpdateApplied from Idle is rejected.
    assert!(transition(s0, WaveEvent::UpdateApplied { alpha: 1.0 }).is_err());

    // 0%-pass failure routes explicitly through Error-Guided Debug -> Verified -> Update -> Dampen -> AutoGrow -> Spawn -> Commit.
    let (s1, eff1) = transition(s0, WaveEvent::StartTask).unwrap();
    assert_eq!(eff1, ShellEffect::RunRollouts);

    let (s2, eff2) = transition(s1, WaveEvent::RolloutsVerified { passed: 0, total: 4 }).unwrap();
    assert_eq!(eff2, ShellEffect::RunErrorGuidedDebug);

    let (s3, eff3) = transition(s2, WaveEvent::DebugRecovered).unwrap();
    assert_eq!(eff3, ShellEffect::SnapshotAndUpdate { alpha: 1.0 });

    let (s4, _) = transition(s3, WaveEvent::UpdateApplied { alpha: 1.0 }).unwrap();
    let (s5, eff5) = transition(
        s4,
        WaveEvent::Tier1Verdict(GateVerdict::Dampen { kl_drift: 0.09, next_alpha: 0.5 }),
    )
    .unwrap();
    assert_eq!(eff5, ShellEffect::ApplyDampening { next_alpha: 0.5 });

    let (s6, eff6) = transition(
        s5,
        WaveEvent::Tier1Verdict(GateVerdict::AutoGrow { kl_drift: 0.15, conflict_count: 3 }),
    )
    .unwrap();
    assert_eq!(eff6, ShellEffect::SpawnZeroInitExpert);

    let (s7, _) = transition(s6, WaveEvent::ExpertSpawned).unwrap();
    let (s8, _) = transition(s7, WaveEvent::UpdateApplied { alpha: 1.0 }).unwrap();
    let (s9, eff9) = transition(
        s8,
        WaveEvent::Tier1Verdict(GateVerdict::Commit { kl_drift: 0.01, alpha: 1.0 }),
    )
    .unwrap();
    assert_eq!(eff9, ShellEffect::CommitWeights { new_micro_wave: 1 });
    assert_eq!(s9, WaveState::Idle { wave: 0, micro_wave: 1 });
}
