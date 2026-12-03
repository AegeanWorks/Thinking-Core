use thinking_core::backend::{CpuBackend, Tensor2D};
use thinking_core::engine::live_session::{LiveCoreSession, LiveInvariantGuard, LiveUpdateOutcome};
use thinking_core::eval::gates::Tier1KlGate;
use thinking_core::model::parts::ThinkingCoreModel;
use thinking_core::types::{ModelConfig, PreferencePair};

fn make_session(conflict_threshold: usize, max_hot_slots: usize) -> LiveCoreSession {
    let b = CpuBackend;
    let cfg = ModelConfig::micro_test();
    let mut model = ThinkingCoreModel::new_seeded(cfg.clone(), 4, 2);
    let anchors = vec![(
        "anchor-1".to_string(),
        Tensor2D::seeded(4, cfg.hidden_size, 77, 0.5),
    )];
    let gate = Tier1KlGate::build(&b, &mut model, &anchors, 0.05, conflict_threshold).unwrap();
    let mut guard = LiveInvariantGuard::default_v10();
    guard.max_hot_slots = max_hot_slots;
    LiveCoreSession::new(model, gate, guard, 32)
}

fn dummy_pair(id: &str) -> PreferencePair {
    PreferencePair {
        task_id: id.into(),
        prompt: "fix bug".into(),
        chosen_response: "<think>check invariant</think>ok".into(),
        rejected_response: "<think>guess</think>bad".into(),
        surprise: 1.0,
    }
}

#[test]
fn live_micro_wave_upgrades_weights_with_zero_kv_epoch_invalidation() {
    let b = CpuBackend;
    let mut session = make_session(3, 48);
    session.enqueue_verified_work(dummy_pair("t1"));

    let kv_epoch_before = session.kv_epoch;
    let outcome = session
        .run_live_micro_wave(&b, 0.02, |model, opt| {
            // Tiny bounded update on top-half MLP expert B (within KL budget).
            let top = model.blocks.len() - 1;
            model.blocks[top].mlp_experts.experts[0].b.data[0] += 0.001;
            opt.step += 1;
        })
        .unwrap();

    assert!(matches!(
        outcome,
        LiveUpdateOutcome::Committed { weight_version: 1, .. }
    ));
    // Zero speed loss: Radix prefix KV epoch did NOT change!
    assert_eq!(session.kv_epoch, kv_epoch_before);
    assert_eq!(session.weight_version, 1);
}

#[test]
fn live_micro_wave_rolls_back_nan_or_speed_violations_with_zero_function_loss() {
    let b = CpuBackend;
    let mut session = make_session(2, 48);
    let top = session.model.blocks.len() - 1;
    let orig_b0 = session.model.blocks[top].mlp_experts.experts[0].b.data[0];

    // 1. Speed violation (high repetition ratio) -> immediate rollback, weights untouched.
    session.enqueue_verified_work(dummy_pair("t-rep"));
    let out1 = session
        .run_live_micro_wave(&b, 0.80, |model, opt| {
            model.blocks[top].mlp_experts.experts[0].b.data[0] = 5.0;
            opt.step = 99;
        })
        .unwrap();
    assert!(matches!(out1, LiveUpdateOutcome::RolledBack { .. }));
    assert!((session.model.blocks[top].mlp_experts.experts[0].b.data[0] - orig_b0).abs() < 1e-6);
    assert_eq!(session.optimizer.step, 0);
    assert_eq!(session.weight_version, 0);

    // 2. Integrity violation (NaN weight) -> immediate rollback, weights untouched.
    session.enqueue_verified_work(dummy_pair("t-nan"));
    let out2 = session
        .run_live_micro_wave(&b, 0.01, |model, _| {
            model.blocks[top].mlp_experts.experts[0].b.data[0] = f32::NAN;
        })
        .unwrap();
    assert!(matches!(out2, LiveUpdateOutcome::RolledBack { .. }));
    assert!((session.model.blocks[top].mlp_experts.experts[0].b.data[0] - orig_b0).abs() < 1e-6);
}

#[test]
fn live_micro_wave_defers_immediately_when_user_turn_is_waiting() {
    let b = CpuBackend;
    let mut session = make_session(2, 48);
    session.enqueue_verified_work(dummy_pair("t-bg"));
    session.submit_user_turn("user-turn-1");

    let out = session.run_live_micro_wave(&b, 0.01, |_, _| {}).unwrap();
    assert_eq!(out, LiveUpdateOutcome::DeferredForUser);
    assert_eq!(session.weight_version, 0);
}

#[test]
fn live_micro_wave_auto_grows_zero_init_slot_without_exceeding_max_hot_slots() {
    let b = CpuBackend;
    // max_hot_slots = 3 (starts with 2 slots, so 1 auto-grow is allowed, 2nd is blocked).
    let mut session = make_session(1, 3);
    session.kl_gate.kl_budget = 0.0001;
    let top = session.model.blocks.len() - 1;
    session.enqueue_verified_work(dummy_pair("t-conflict"));

    // Large conflicting update that blows past KL budget even at alpha=0.25 -> triggers AutoGrow!
    let out = session
        .run_live_micro_wave(&b, 0.01, |model, _| {
            for (idx, v) in model.blocks[top].mlp_experts.experts[0].b.data.iter_mut().enumerate() {
                *v = if idx % 2 == 0 { 50.0 } else { -50.0 };
            }
        })
        .unwrap();

    assert!(matches!(
        out,
        LiveUpdateOutcome::AutoGrownAndCommitted { new_slot: 2, weight_version: 1 }
    ));
    assert_eq!(session.model.blocks[top].mlp_experts.experts.len(), 3);
    // Zero function loss: newly grown zero-init slot keeps KL drift at ~0.0!
    let kl_after = session.kl_gate.measure_kl_drift(&b, &mut session.model).unwrap();
    assert!(kl_after < 1e-5);
}

#[test]
fn live_micro_wave_rollback_restores_all_top_half_q_o_mlp_banks_atomically() {
    let b = CpuBackend;
    let mut session = make_session(3, 48);
    let top = session.model.blocks.len() - 1;
    let orig_q = session.model.blocks[top].q_experts.experts[0].b.data[0];
    let orig_o = session.model.blocks[top].o_experts.experts[0].b.data[0];
    let orig_mlp = session.model.blocks[top].mlp_experts.experts[0].b.data[0];

    session.enqueue_verified_work(dummy_pair("t-multi-bank-rollback"));
    let out = session
        .run_live_micro_wave(&b, 0.01, |model, opt| {
            // Mutate q_experts, o_experts, and inject NaN into mlp_experts on active slot 0.
            model.blocks[top].q_experts.experts[0].b.data[0] = 7.5;
            model.blocks[top].o_experts.experts[0].b.data[0] = -4.2;
            model.blocks[top].mlp_experts.experts[0].b.data[0] = f32::NAN;
            opt.step = 42;
        })
        .unwrap();

    assert!(matches!(out, LiveUpdateOutcome::RolledBack { .. }));
    // ALL three banks (q, o, mlp) and optimizer must be restored atomically!
    assert!((session.model.blocks[top].q_experts.experts[0].b.data[0] - orig_q).abs() < 1e-6);
    assert!((session.model.blocks[top].o_experts.experts[0].b.data[0] - orig_o).abs() < 1e-6);
    assert!((session.model.blocks[top].mlp_experts.experts[0].b.data[0] - orig_mlp).abs() < 1e-6);
    assert_eq!(session.optimizer.step, 0);
}
