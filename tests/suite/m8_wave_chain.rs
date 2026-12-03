use thinking_core::backend::{CpuBackend, Tensor2D};
use thinking_core::engine::live_session::{LiveCoreSession, LiveInvariantGuard, LiveUpdateOutcome};
use thinking_core::engine::snapshot::{OptimizerState, TopHalfSnapshot};
use thinking_core::engine::wave_chain::{NodeStatus, VerificationTier, WaveChain};
use thinking_core::eval::gates::Tier1KlGate;
use thinking_core::model::parts::ThinkingCoreModel;
use thinking_core::types::{ModelConfig, PreferencePair};

fn make_pair(id: &str) -> PreferencePair {
    PreferencePair {
        task_id: id.into(),
        prompt: "p".into(),
        chosen_response: "c".into(),
        rejected_response: "r".into(),
        surprise: 2.0,
    }
}

#[test]
fn wave_chain_rolls_back_across_autogrow_restoring_router_shapes_and_quarantining_poison() {
    let b = CpuBackend;
    let cfg = ModelConfig::micro_test();
    let mut model = ThinkingCoreModel::new_seeded(cfg.clone(), 4, 2);
    let anchors = vec![("a1".into(), Tensor2D::seeded(4, cfg.hidden_size, 33, 0.5))];
    let gate = Tier1KlGate::build(&b, &mut model, &anchors, 0.05, 1).unwrap();
    let mut session = LiveCoreSession::new(model, gate, LiveInvariantGuard::default_v10(), 32);
    let top = session.model.blocks.len() - 1;

    // v1: good update, promoted to Tier15Canary anchor.
    session.enqueue_verified_work(make_pair("good-1"));
    let o1 = session
        .run_live_micro_wave(&b, 0.01, |m, opt| {
            m.blocks[top].mlp_experts.experts[0].b.data[0] += 0.001;
            opt.step = 1;
        })
        .unwrap();
    assert!(matches!(o1, LiveUpdateOutcome::Committed { weight_version: 1, .. }));
    session.mark_current_wave_verified(VerificationTier::Tier15Canary).unwrap();
    let v1_b0 = session.model.blocks[top].mlp_experts.experts[0].b.data[0];

    // v2: bad update triggers AutoGrow (2 slots -> 3 slots, active_slot becomes 2).
    session.kl_gate.kl_budget = 0.0001;
    session.enqueue_verified_work(make_pair("poison-2"));
    let o2 = session
        .run_live_micro_wave(&b, 0.01, |m, _| {
            for (i, v) in m.blocks[top].mlp_experts.experts[0].b.data.iter_mut().enumerate() {
                *v = if i % 2 == 0 { 50.0 } else { -50.0 };
            }
        })
        .unwrap();
    assert!(matches!(o2, LiveUpdateOutcome::AutoGrownAndCommitted { new_slot: 2, weight_version: 2 }));
    assert_eq!(session.model.blocks[top].mlp_experts.experts.len(), 3);
    assert_eq!(session.model.blocks[top].mlp_experts.router_weight.cols, 3);

    // Tier 1.5 detects quality drop -> roll back to last Tier15Canary verified node (v1)!
    let report = session
        .rollback_quality_to_verified(VerificationTier::Tier15Canary)
        .unwrap();
    assert_eq!(report.restored_version, 1);
    assert_eq!(report.quarantined_versions, vec![2]);
    assert_eq!(report.poisoned_task_ids, vec!["poison-2".to_string()]);

    // Exact router shape (2 cols), slot count (2), active_slot (0), and weights restored!
    assert_eq!(session.model.blocks[top].mlp_experts.experts.len(), 2);
    assert_eq!(session.model.blocks[top].mlp_experts.router_weight.cols, 2);
    assert_eq!(session.active_slot, 0);
    assert!((session.model.blocks[top].mlp_experts.experts[0].b.data[0] - v1_b0).abs() < 1e-6);

    // Poisoned task was automatically removed from PrioritizedReplayBuffer!
    let sampled = session.replay.sample_prioritized(10);
    assert!(sampled.iter().all(|p| p.task_id != "poison-2"));
    assert_eq!(session.chain.get(2).unwrap().status, NodeStatus::Quarantined);

    // Non-destructive branching: next commit (v3) branches cleanly from parent v1!
    session.kl_gate.kl_budget = 0.05;
    session.enqueue_verified_work(make_pair("good-3"));
    let o3 = session
        .run_live_micro_wave(&b, 0.01, |m, opt| {
            m.blocks[top].mlp_experts.experts[0].b.data[0] += 0.0005;
            opt.step = 2;
        })
        .unwrap();
    assert!(matches!(o3, LiveUpdateOutcome::Committed { weight_version: 3, .. }));
    assert_eq!(session.chain.get(3).unwrap().parent_version, Some(1));
    assert!(session.chain.verify_chain_integrity().is_ok());
}

#[test]
fn wave_chain_anchor_pinned_eviction_never_drops_latest_verified_anchors() {
    let cfg = ModelConfig::micro_test();
    let model = ThinkingCoreModel::new_seeded(cfg, 4, 2);
    let opt = OptimizerState::zeros(4);
    let snap = TopHalfSnapshot::capture(&model, &opt);

    // Tiny max_nodes = 4. Commit v1 (Tier15 anchor), then 10 unverified Tier1Kl nodes.
    let mut chain = WaveChain::new(snap.clone(), 0, 0, 4);
    let v1 = chain.commit_node(snap.clone(), 0, 0, VerificationTier::Tier15Canary, vec!["t1".into()]);
    assert_eq!(v1, 1);

    for i in 2..=12 {
        chain.commit_node(snap.clone(), 0, 0, VerificationTier::Tier1Kl, vec![format!("t{i}")]);
    }
    assert_eq!(chain.len(), 4);
    // Genesis Tier2 anchor (v0), Tier15 anchor (v1), and current head (v12) MUST all be pinned!
    assert!(chain.get(0).is_some(), "Latest Tier2 anchor must stay pinned");
    assert!(chain.get(1).is_some(), "Latest Tier15 anchor must stay pinned");
    assert!(chain.get(12).is_some(), "Current head must stay pinned");
    assert!(chain.verify_chain_integrity().is_ok());
}

#[test]
fn wave_chain_reconstructs_multi_slot_active_deltas_exactly() {
    use thinking_core::engine::wave_chain::NodePayload;

    let cfg = ModelConfig::micro_test();
    let mut model = ThinkingCoreModel::new_seeded(cfg, 4, 2);
    let top = model.blocks.len() - 1;
    let mut opt = OptimizerState::zeros(4);

    let genesis = TopHalfSnapshot::capture(&model, &opt);
    let mut chain = WaveChain::new(genesis, 0, 0, 16);

    // v1 mutates slot 0 -> stored as compact ActiveSlotDelta.
    model.blocks[top].mlp_experts.experts[0].b.data[0] = 1.25;
    opt.step = 1;
    let v1 = chain.commit_node(
        TopHalfSnapshot::capture(&model, &opt),
        0,
        0,
        VerificationTier::Tier1Kl,
        vec!["t1".into()],
    );
    assert!(matches!(chain.get(v1).unwrap().payload, NodePayload::ActiveSlotDelta(_)));

    // v2 mutates slot 1 -> stored as compact ActiveSlotDelta.
    model.blocks[top].mlp_experts.experts[1].b.data[0] = -2.5;
    opt.step = 2;
    let v2 = chain.commit_node(
        TopHalfSnapshot::capture(&model, &opt),
        0,
        1,
        VerificationTier::Tier1Kl,
        vec!["t2".into()],
    );
    assert!(matches!(chain.get(v2).unwrap().payload, NodePayload::ActiveSlotDelta(_)));

    // Reconstructing v2 must contain BOTH v1's slot-0 change AND v2's slot-1 change!
    let rec = chain.reconstruct_snapshot(v2).unwrap();
    let mlp = &rec.mlp_snaps.last().unwrap().bank;
    assert!((mlp.experts[0].b.data[0] - 1.25).abs() < 1e-6);
    assert!((mlp.experts[1].b.data[0] - (-2.5)).abs() < 1e-6);
    assert_eq!(rec.optimizer.step, 2);
}
