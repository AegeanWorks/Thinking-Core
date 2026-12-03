use thinking_core::backend::{CpuBackend, Tensor2D, TensorBackend};
use thinking_core::data::replay_buffer::PrioritizedReplayBuffer;
use thinking_core::engine::arbiter::{GpuArbiter, GpuJob, JobPriority};
use thinking_core::engine::cpo_simpo::{
    assign_length_bucket, chunked_cross_entropy_nll, cpo_simpo_loss, mine_closest_prefix_negative,
};
use thinking_core::engine::snapshot::{OptimizerState, TransactionalSnapshot};
use thinking_core::model::gated_experts::GatedExpertBank;
use thinking_core::types::{PreferencePair, Rollout};

#[test]
fn chunked_cross_entropy_matches_full_materialized_nll_exactly() {
    let b = CpuBackend;
    let hidden = Tensor2D::seeded(10, 8, 50, 0.6);
    let lm_head = Tensor2D::seeded(8, 16, 60, 0.4);
    let targets = vec![0, 3, 7, 15, 2, 9, 4, 11, 1, 8];

    // Full reference NLL:
    let full_logits = b.matmul(&hidden, &lm_head).unwrap();
    let full_lp = b.log_softmax_rows(&full_logits);
    let ref_nll: f32 = targets
        .iter()
        .enumerate()
        .map(|(r, &t)| -full_lp.get(r, t))
        .sum::<f32>()
        / targets.len() as f32;

    // Chunked NLL (chunk size 3):
    let chunked = chunked_cross_entropy_nll(&b, &hidden, &lm_head, &targets, 3).unwrap();
    assert!((ref_nll - chunked).abs() < 1e-5, "ref={ref_nll} vs chunked={chunked}");

    assert_eq!(assign_length_bucket(300), 512);
    assert_eq!(assign_length_bucket(1500), 2048);
    assert_eq!(assign_length_bucket(4096), 4096);
}

#[test]
fn cpo_simpo_prefers_higher_chosen_margin_and_closest_prefix_negative() {
    let loss_good = cpo_simpo_loss(-10.0, 10, -30.0, 10, 2.0, 0.5, 1.0);
    let loss_bad = cpo_simpo_loss(-30.0, 10, -10.0, 10, 2.0, 0.5, 1.0);
    assert!(loss_good < loss_bad);

    let winner = Rollout {
        task_id: "t1".into(),
        think_trace: "parse input check edge case apply patch verify".into(),
        answer: "ok".into(),
        token_count: 12,
        repetition_ratio: 0.0,
    };
    let far_loser = Rollout {
        task_id: "t1".into(),
        think_trace: "unrelated wrong start".into(),
        answer: "no".into(),
        token_count: 8,
        repetition_ratio: 0.0,
    };
    let close_loser = Rollout {
        task_id: "t1".into(),
        think_trace: "parse input check edge case wrong branch".into(),
        answer: "no".into(),
        token_count: 10,
        repetition_ratio: 0.0,
    };
    let losers = vec![far_loser, close_loser];
    let mined = mine_closest_prefix_negative(&winner, &losers).unwrap();
    assert!(mined.think_trace.contains("wrong branch"));
}

#[test]
fn transactional_snapshot_restores_weights_and_optimizer_and_dampens_alpha() {
    let mut bank = GatedExpertBank::new(4, 4, 2, 1, 1);
    bank.experts[0].b = Tensor2D::new(2, 4, vec![1.0; 8]).unwrap();
    let mut opt = OptimizerState::zeros(8);
    opt.step = 5;
    opt.exp_avg[0] = 0.25;

    let snap = TransactionalSnapshot::capture(&bank, &opt);

    // Simulate a candidate micro-wave step mutating weights and AdamW momentum.
    bank.experts[0].b = Tensor2D::new(2, 4, vec![3.0; 8]).unwrap();
    opt.step = 6;
    opt.exp_avg[0] = 9.99;

    // Dampen at alpha = 0.5 -> 1.0 + 0.5 * (3.0 - 1.0) = 2.0.
    snap.apply_alpha_dampening(&mut bank, 0.5).unwrap();
    assert!((bank.experts[0].b.data[0] - 2.0).abs() < 1e-6);

    // Atomic rollback restores both weights AND AdamW momentum (no momentum poisoning).
    snap.restore_into(&mut bank, &mut opt);
    assert!((bank.experts[0].b.data[0] - 1.0).abs() < 1e-6);
    assert_eq!(opt.step, 5);
    assert!((opt.exp_avg[0] - 0.25).abs() < 1e-6);
}

#[test]
fn prioritized_replay_and_preemptive_gpu_arbiter_enforce_invariants() {
    let mut buf = PrioritizedReplayBuffer::new(3);
    for (id, s) in [("low", 0.1), ("mid", 0.5), ("high", 2.0)] {
        buf.push(PreferencePair {
            task_id: id.into(),
            prompt: "p".into(),
            chosen_response: "c".into(),
            rejected_response: "r".into(),
            surprise: s,
        });
    }
    buf.update_surprise("low", 3.5);
    let batch = buf.sample_prioritized(2);
    assert_eq!(batch[0].task_id, "low");
    assert_eq!(batch[1].task_id, "high");

    let mut arbiter = GpuArbiter::new();
    arbiter.submit(GpuJob {
        id: "bg-1".into(),
        priority: JobPriority::BackgroundMicroWave,
    });
    assert!(!arbiter.should_yield_background());
    arbiter.submit(GpuJob {
        id: "user-1".into(),
        priority: JobPriority::UserTurn,
    });
    assert!(arbiter.should_yield_background());
    assert_eq!(arbiter.next_job().unwrap().id, "user-1");
    assert_eq!(arbiter.next_job().unwrap().id, "bg-1");
}
