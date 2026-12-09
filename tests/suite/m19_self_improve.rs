//! Unit tests for verified-task self-improvement primitives, micro-wave
//! orchestration, expert checkpoint persistence, and daemon TRAIN/STATUS IPC.

use std::fs;
use std::path::PathBuf;
use std::thread;

use thinking_core::backend::CpuBackend;
use thinking_core::engine::live_session::{LiveCoreSession, LiveInvariantGuard};
use thinking_core::engine::micro_trainer::{run_micro_wave, MicroWaveEvaluator};
use thinking_core::engine::self_improve::{
    build_task_suite, decide_wave, kl_divergence_logits, log_softmax_inplace, RademacherStream,
    TrainingTask, WaveReason,
};
use thinking_core::eval::gates::Tier1KlGate;
use thinking_core::model::expert_checkpoint::{
    decode_expert_checkpoint, encode_expert_checkpoint, ExpertBankKind, ExpertCheckpoint,
    TopHalfExpertBank,
};
use thinking_core::model::gated_experts::GatedExpertBank;
use thinking_core::model::parts::ThinkingCoreModel;
use thinking_core::shell::daemon::{
    send_command, DaemonGpuEvent, LocalDaemon,
};
use thinking_core::shell::expert_store::{load_expert_checkpoint, save_expert_checkpoint};
use thinking_core::types::ModelConfig;

fn byte_encoder(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "thinking_core_{}_{}",
            tag,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn verified_tasks_are_deterministic_and_self_checking() {
    let mut enc = byte_encoder;
    let a = TrainingTask::from_seed(42, &mut enc);
    let mut enc2 = byte_encoder;
    let b = TrainingTask::from_seed(42, &mut enc2);
    assert_eq!(a, b);
    assert!(a.is_verified(), "canonical answer must verify against exact answer");
    assert_eq!(a.answer_text, format!("{}<|im_end|>", a.expected));
    let prompt_text = String::from_utf8(a.prompt_ids.iter().map(|&b| b as u8).collect()).unwrap();
    assert!(prompt_text.contains("<|im_start|>assistant"));
    assert!(
        prompt_text.ends_with(TrainingTask::ANSWER_PREFILL),
        "assistant turn must be primed with the answer prefill"
    );
    assert_eq!(
        a.sequence().len(),
        a.prompt_ids.len() + a.answer_ids.len(),
        "teacher-forced sequence is prompt + answer"
    );
    assert!(a.answer_text.contains(&a.expected.to_string()));
}

#[test]
fn task_suite_builds_requested_verified_tasks() {
    let suite = build_task_suite(4, 100, byte_encoder);
    assert_eq!(suite.len(), 4);
    let ids: std::collections::HashSet<_> = suite.iter().map(|t| t.id.clone()).collect();
    assert_eq!(ids.len(), 4, "task ids must be unique");
    assert!(suite.iter().all(|t| t.is_verified() && !t.answer_ids.is_empty()));
}

#[test]
fn rademacher_stream_is_deterministic_and_undo_is_exact() {
    let mut a = vec![0.5f32; 64];
    let mut b = vec![0.5f32; 64];
    RademacherStream::new(9).apply(&mut a, 0.01);
    RademacherStream::new(9).apply(&mut b, 0.01);
    assert_eq!(a, b);
    assert!(a.iter().any(|&v| v > 0.5) && a.iter().any(|&v| v < 0.5));

    let mut c = a.clone();
    RademacherStream::new(9).undo(&mut c, 0.01);
    assert_eq!(c, vec![0.5f32; 64], "undo must exactly reverse apply");
}

#[test]
fn wave_decision_enforces_improvement_and_kl_budget() {
    let policy = thinking_core::engine::self_improve::MicroWavePolicy {
        min_improvement: 1e-3,
        kl_budget: 0.05,
    };
    assert_eq!(decide_wave(1.0, 0.99, 0.01, policy), WaveReason::Accepted);
    assert_eq!(decide_wave(1.0, 0.9999, 0.01, policy), WaveReason::NoImprovement);
    assert_eq!(decide_wave(0.9, 0.9, 0.06, policy), WaveReason::KlBreach);
    assert_eq!(decide_wave(1.0, f32::NAN, 0.0, policy), WaveReason::NoImprovement);
    assert_eq!(decide_wave(1.0, 0.5, f32::NAN, policy), WaveReason::NoImprovement);
}

#[test]
fn kl_divergence_is_zero_for_identical_logits_and_rejects_bad_inputs() {
    let logits = [0.5f32, -1.0, 2.0, 0.25];
    assert!(kl_divergence_logits(&logits, &logits).unwrap() < 1e-6);
    let shifted = [5.5f32, 4.0, 7.0, 5.25];
    assert!(kl_divergence_logits(&logits, &shifted).unwrap() < 1e-6);
    assert!(kl_divergence_logits(&logits, &[0.0, 1.0]).is_err());
    assert!(kl_divergence_logits(&[f32::NAN], &[0.0]).is_err());
    assert!(kl_divergence_logits(&[], &[]).is_err());
}

#[test]
fn log_softmax_inplace_matches_closed_form() {
    let mut row = [0.0f32, 0.0];
    log_softmax_inplace(&mut row).unwrap();
    assert!((row[0] - (-std::f32::consts::LN_2)).abs() < 1e-6);
    assert!((row[0] - row[1]).abs() < 1e-6);
    assert!(log_softmax_inplace(&mut [f32::INFINITY]).is_err());
}

struct MockEvaluator {
    scores: Vec<f32>,
    kl: f32,
    perturbed: bool,
    committed: bool,
    restored: bool,
    fail_eval: bool,
    perturbs: usize,
    restores: usize,
}

impl MockEvaluator {
    fn new(scores: Vec<f32>, kl: f32) -> Self {
        Self {
            scores,
            kl,
            perturbed: false,
            committed: false,
            restored: false,
            fail_eval: false,
            perturbs: 0,
            restores: 0,
        }
    }
}

impl MicroWaveEvaluator for MockEvaluator {
    fn evaluate(&mut self) -> Result<thinking_core::engine::self_improve::WaveScore, String> {
        if self.fail_eval {
            return Err("simulated eval failure".to_string());
        }
        Ok(thinking_core::engine::self_improve::WaveScore::new(
            self.scores.remove(0),
            0,
            4,
        ))
    }

    fn kl_drift(&mut self) -> Result<f32, String> {
        Ok(self.kl)
    }

    fn perturb(&mut self, _seed: u64) -> Result<(), String> {
        self.perturbed = true;
        self.perturbs += 1;
        Ok(())
    }

    fn restore(&mut self) {
        self.restored = true;
        self.restores += 1;
    }

    fn commit(&mut self) {
        self.committed = true;
    }
}

#[test]
fn antithetic_pair_commits_the_better_passing_side() {
    let policy = thinking_core::engine::self_improve::MicroWavePolicy::default();
    let mut accept = MockEvaluator::new(vec![1.2, 0.5, 0.5], 0.0);
    let report = run_micro_wave(&mut accept, score(1.0, 0), policy, 7).unwrap();
    assert!(report.accepted && accept.committed);
    assert_eq!(accept.perturbs, 3, "two trials plus one re-apply");
    assert_eq!(accept.restores, 2, "each trial is restored; accepted side re-applied after");
    assert_eq!(report.candidate, 0.5);

    let mut reject = MockEvaluator::new(vec![1.2, 1.3], 0.0);
    let report = run_micro_wave(&mut reject, score(1.0, 0), policy, 7).unwrap();
    assert!(!report.accepted && !reject.committed);
    assert_eq!(reject.restores, 2);
    assert_eq!(report.reason, WaveReason::NoImprovement);

    let mut breach = MockEvaluator::new(vec![0.5, 0.5], 1.0);
    let report = run_micro_wave(&mut breach, score(1.0, 0), policy, 7).unwrap();
    assert_eq!(report.reason, WaveReason::KlBreach);
    assert_eq!(breach.restores, 2, "KL breach must never keep a perturbation");
}

#[test]
fn antithetic_trial_seeds_share_direction_and_flip_sign() {
    use thinking_core::engine::self_improve::{direction_seed, direction_sign, trial_seed};

    let plus = trial_seed(7, false);
    let minus = trial_seed(7, true);
    assert_ne!(plus, minus);
    assert_eq!(direction_seed(plus), direction_seed(minus));
    assert_eq!(direction_sign(plus), 1.0);
    assert_eq!(direction_sign(minus), -1.0);
}

#[test]
fn evaluation_error_restores_and_propagates() {
    let mut ev = MockEvaluator::new(vec![], 0.0);
    ev.fail_eval = true;
    let err = run_micro_wave(
        &mut ev,
        score(1.0, 0),
        thinking_core::engine::self_improve::MicroWavePolicy::default(),
        7,
    )
    .unwrap_err();
    assert!(err.contains("simulated eval failure"));
    assert!(ev.restored && ev.restores == 1, "an errored wave must undo its perturbation");
}

fn score(nll: f32, matched: u32) -> thinking_core::engine::self_improve::WaveScore {
    thinking_core::engine::self_improve::WaveScore::new(nll, matched, 4)
}

fn sample_bank(slots: usize) -> GatedExpertBank {
    let mut bank = GatedExpertBank::new(8, 6, 2, 1, slots);
    for (i, expert) in bank.experts.iter_mut().enumerate() {
        expert.b.data.fill((i + 1) as f32 * 0.5);
        expert.meta.routing_hits = i as u64;
    }
    bank.router_bias = (0..slots).map(|i| i as f32 * 0.25).collect();
    bank
}

fn sample_checkpoint() -> ExpertCheckpoint {
    ExpertCheckpoint {
        waves: 3,
        accepted: 2,
        scale: 0.002,
        banks: vec![
            TopHalfExpertBank {
                layer_idx: 18,
                kind: ExpertBankKind::Q,
                bank: sample_bank(2),
            },
            TopHalfExpertBank {
                layer_idx: 18,
                kind: ExpertBankKind::O,
                bank: sample_bank(1),
            },
        ],
    }
}

#[test]
fn expert_checkpoint_roundtrip_preserves_every_field() {
    let original = sample_checkpoint();
    let bytes = encode_expert_checkpoint(&original);
    let decoded = decode_expert_checkpoint(&bytes).unwrap();
    assert_eq!(decoded, original);
}

#[test]
fn expert_checkpoint_rejects_corruption_truncation_and_trailing_bytes() {
    let bytes = encode_expert_checkpoint(&sample_checkpoint());
    let mut corrupt = bytes.clone();
    corrupt[20] ^= 0xFF;
    assert!(decode_expert_checkpoint(&corrupt)
        .unwrap_err()
        .contains("checksum"));

    assert!(decode_expert_checkpoint(&bytes[..bytes.len() - 4]).is_err());

    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(decode_expert_checkpoint(&trailing).is_err());

    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    // Magic mutation also invalidates the checksum, which is the first defense.
    assert!(decode_expert_checkpoint(&bad_magic).is_err());
}

#[test]
fn expert_store_persists_and_falls_back_to_bak() {
    let tmp = TempDirGuard::new("expert_store");
    let path = tmp.0.join("experts.tc");
    assert!(load_expert_checkpoint(&path).unwrap().is_none());

    let first = sample_checkpoint();
    save_expert_checkpoint(&path, &first).unwrap();
    let mut second = first.clone();
    second.waves = 9;
    save_expert_checkpoint(&path, &second).unwrap();
    assert_eq!(load_expert_checkpoint(&path).unwrap().unwrap(), second);

    fs::write(&path, b"CORRUPT").unwrap();
    let recovered = load_expert_checkpoint(&path).unwrap().unwrap();
    assert_eq!(recovered, first, "corrupt primary must fall back to .bak");
}

#[test]
fn daemon_train_and_status_events_round_trip() {
    let daemon = LocalDaemon::bind_localhost(0).unwrap();
    let addr = daemon.local_addr();
    let handle = thread::spawn(move || {
        let b = CpuBackend;
        let cfg = ModelConfig::micro_test();
        let mut model = ThinkingCoreModel::new_seeded(cfg, 4, 2);
        let gate = Tier1KlGate::build(&b, &mut model, &[], 0.05, 3).unwrap();
        let mut session = LiveCoreSession::new(model, gate, LiveInvariantGuard::default_v10(), 8);
        daemon
            .serve_with_writer_hook(&mut session, |ev, _| match ev {
                DaemonGpuEvent::Train { waves } => Ok(format!("waves={waves} accepted=1 slots=2")),
                DaemonGpuEvent::Status => Ok("train_waves=4 train_slots=2".to_string()),
                _ => Ok(String::new()),
            })
            .unwrap();
    });

    let status = send_command(addr, "STATUS").unwrap();
    assert!(
        status.contains("version=0") && status.contains("train_waves=4 train_slots=2"),
        "STATUS must append hook counters: {status}"
    );
    let train = send_command(addr, "TRAIN 3").unwrap();
    assert_eq!(train, "OK waves=3 accepted=1 slots=2");
    let defaulted = send_command(addr, "TRAIN").unwrap();
    assert_eq!(defaulted, "OK waves=1 accepted=1 slots=2");

    let _ = send_command(addr, "SHUTDOWN").unwrap();
    handle.join().unwrap();
}

#[test]
fn adaptive_scale_shrinks_on_reject_and_grows_on_accept() {
    use thinking_core::engine::self_improve::AdaptivePerturbScale;

    let mut s = AdaptivePerturbScale::new(0.01, 0.001, 0.04);
    assert_eq!(s.current(), 0.01);
    assert_eq!(s.on_rejected(), 0.005);
    assert_eq!(s.on_rejected(), 0.0025);
    assert_eq!(s.on_rejected(), 0.00125);
    assert_eq!(s.on_rejected(), 0.001, "must clamp at the minimum");
    assert_eq!(s.on_accepted(), 0.0015);
    assert_eq!(s.on_accepted(), 0.00225);

    let mut clamped = AdaptivePerturbScale::new(10.0, 0.001, 0.04);
    assert_eq!(clamped.current(), 0.04, "initial value clamps to max");
    for _ in 0..20 {
        clamped.on_accepted();
    }
    assert_eq!(clamped.current(), 0.04, "growth must clamp at the maximum");

    let reversed = AdaptivePerturbScale::new(0.01, 0.04, 0.001);
    assert_eq!(reversed.current(), 0.01, "swapped bounds are normalized");
}

fn tiny_ckpt(salt: f32, layer_idx: usize) -> ExpertCheckpoint {
    let mut bank = GatedExpertBank::new(4, 3, 2, 1, 1);
    for (i, exp) in bank.experts.iter_mut().enumerate() {
        for (j, v) in exp.a.data.iter_mut().enumerate() {
            *v = (j as f32 + salt + i as f32) * 0.05 - 0.3;
        }
        for (j, v) in exp.b.data.iter_mut().enumerate() {
            *v = (j as f32 - salt + i as f32) * 0.03 + 0.2;
        }
    }
    ExpertCheckpoint {
        waves: 1,
        accepted: 0,
        scale: salt,
        banks: vec![TopHalfExpertBank {
            layer_idx,
            kind: ExpertBankKind::Mlp,
            bank,
        }],
    }
}

#[allow(clippy::needless_range_loop)]
fn ckpt_delta(ck: &ExpertCheckpoint) -> Vec<Vec<f32>> {
    let bank = &ck.banks[0].bank;
    let exp = &bank.experts[0];
    let mut out = vec![0.0f32; bank.out_dim];
    for r in 0..bank.rank {
        for j in 0..bank.out_dim {
            for i in 0..bank.in_dim {
                out[j] += exp.a.get(i, r) * exp.b.get(r, j);
            }
        }
    }
    vec![out]
}

#[test]
fn grown_additive_bank_is_neutral_at_birth_and_roundtrips_the_mode() {
    use thinking_core::model::expert_merge::grow_expert_checkpoint;
    let ck = tiny_ckpt(0.4, 18);
    let grown = grow_expert_checkpoint(&ck, 1, true).unwrap();
    assert!(grown.banks[0].bank.additive);
    assert_eq!(grown.banks[0].bank.experts.len(), 2);
    assert_eq!(ckpt_delta(&grown)[0], ckpt_delta(&ck)[0], "zero slot must not change the delta");
    let back = decode_expert_checkpoint(&encode_expert_checkpoint(&grown)).unwrap();
    assert!(back.banks[0].bank.additive, "v2 must persist the additive mode");
    assert_eq!(ckpt_delta(&back)[0], ckpt_delta(&ck)[0]);
    let many = grow_expert_checkpoint(&ck, 2, true).unwrap();
    assert_eq!(many.banks[0].bank.experts.len(), 3, "both extra slots must be appended");
    assert_eq!(ckpt_delta(&many)[0], ckpt_delta(&ck)[0], "several zero-B slots must still be neutral");
}

#[test]
fn zero_checkpoint_has_exact_zero_delta_at_requested_rank() {
    use thinking_core::model::expert_merge::zero_expert_checkpoint;
    let ck = tiny_ckpt(0.3, 18);
    let zero = zero_expert_checkpoint(&ck, 1).unwrap();
    assert_eq!(zero.banks[0].bank.rank, 1);
    assert_eq!(zero.banks.len(), ck.banks.len());
    assert!(ckpt_delta(&zero).iter().flatten().all(|v| *v == 0.0));
    assert!(zero_expert_checkpoint(&ck, 0).is_err());
    assert!(zero_expert_checkpoint(&ck, 65).is_err());
}

#[test]
fn compaction_truncates_rank_and_preserves_low_rank_deltas() {
    use thinking_core::model::expert_merge::compact_expert_checkpoint;
    let mut bank = GatedExpertBank::new(6, 5, 4, 1, 1);
    let exp = &mut bank.experts[0];
    for (j, v) in exp.a.data.iter_mut().enumerate() {
        *v = ((j * 7) % 11) as f32 * 0.09 - 0.4;
    }
    for (j, v) in exp.b.data.iter_mut().enumerate() {
        *v = ((j * 5) % 13) as f32 * 0.07 - 0.35;
    }
    // Zero the last two B rows: the delta is exactly rank 2 inside a rank-4 slot.
    for j in 0..5 {
        exp.b.set(2, j, 0.0);
        exp.b.set(3, j, 0.0);
    }
    let ck = ExpertCheckpoint {
        waves: 0,
        accepted: 0,
        scale: 0.0,
        banks: vec![TopHalfExpertBank {
            layer_idx: 18,
            kind: ExpertBankKind::Mlp,
            bank,
        }],
    };
    let before = ckpt_delta(&ck)[0].clone();
    let compact = compact_expert_checkpoint(&ck, 2).unwrap();
    assert_eq!(compact.banks[0].bank.rank, 2);
    let after = ckpt_delta(&compact)[0].clone();
    for (a, b) in before.iter().zip(after.iter()) {
        assert!((a - b).abs() < 1e-3, "rank-2 delta must survive compaction: {a} vs {b}");
    }
    let same = compact_expert_checkpoint(&ck, 4).unwrap();
    assert_eq!(ckpt_delta(&same)[0], before, "same-rank compaction is a clone");
    assert!(compact_expert_checkpoint(&ck, 0).is_err());
    assert!(compact_expert_checkpoint(&ck, 65).is_err(), "target rank above 64 must be rejected");
}

#[test]
fn compaction_at_one_below_full_rank_is_a_close_approximation() {
    use thinking_core::model::expert_merge::compact_expert_checkpoint;
    let mut bank = GatedExpertBank::new(8, 6, 4, 1, 1);
    let exp = &mut bank.experts[0];
    for (j, v) in exp.a.data.iter_mut().enumerate() {
        *v = (((j * 13) % 17) as f32) * 0.11 - 0.7;
    }
    for (j, v) in exp.b.data.iter_mut().enumerate() {
        *v = (((j * 7) % 19) as f32) * 0.09 - 0.6;
    }
    let ck = ExpertCheckpoint {
        waves: 0,
        accepted: 0,
        scale: 0.0,
        banks: vec![TopHalfExpertBank {
            layer_idx: 18,
            kind: ExpertBankKind::Mlp,
            bank,
        }],
    };
    let before = ckpt_delta(&ck)[0].clone();
    let compact = compact_expert_checkpoint(&ck, 3).unwrap();
    let after = ckpt_delta(&compact)[0].clone();
    let num: f32 = before.iter().zip(after.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
    let den: f32 = before.iter().map(|a| a * a).sum();
    assert!(den > 0.0, "pre-compaction delta must be non-zero to measure an approximation");
    let rel = (num / den.max(1e-12)).sqrt();
    assert!(rel < 0.5, "rank-3 approximation of a rank-4 delta should be close, got rel={rel}");
}

#[test]
fn fused_checkpoints_represent_the_weighted_delta_sum_exactly() {
    use thinking_core::model::expert_merge::fuse_expert_checkpoints;
    let base = tiny_ckpt(0.0, 18);
    let a = tiny_ckpt(0.5, 18);
    let b = tiny_ckpt(1.5, 18);
    let fused = fuse_expert_checkpoints(&base, &a, &b, 0.5, 0.5).unwrap();
    assert_eq!(fused.banks.len(), 1);
    assert_eq!(fused.banks[0].bank.rank, 4, "0.5/0.5 drops the base block");
    let got = ckpt_delta(&fused)[0].clone();
    let da = ckpt_delta(&a)[0].clone();
    let db = ckpt_delta(&b)[0].clone();
    let expected: Vec<f32> = (0..got.len()).map(|j| 0.5 * da[j] + 0.5 * db[j]).collect();
    for (g, e) in got.iter().zip(expected.iter()) {
        assert!((g - e).abs() < 1e-6, "fused delta mismatch: {g} vs {e}");
    }

    // Non-normalised weights include the base block and grow rank to 6.
    let fused = fuse_expert_checkpoints(&base, &a, &b, 0.8, 0.3).unwrap();
    assert_eq!(fused.banks[0].bank.rank, 6);
    let got = ckpt_delta(&fused)[0].clone();
    let dbase = ckpt_delta(&base)[0].clone();
    let expected: Vec<f32> = (0..got.len())
        .map(|j| 0.8 * da[j] + 0.3 * db[j] - 0.1 * dbase[j])
        .collect();
    for (g, e) in got.iter().zip(expected.iter()) {
        assert!((g - e).abs() < 1e-6, "weighted fused delta mismatch: {g} vs {e}");
    }

    // Layer/kind mismatch is refused.
    assert!(fuse_expert_checkpoints(&base, &a, &tiny_ckpt(1.0, 19), 0.5, 0.5).is_err());
}

#[test]
fn external_gate_rejects_any_net_external_loss() {
    use thinking_core::engine::self_improve::first_failed_external_gate;
    let ok = [("gsm8k".to_string(), 3usize, 2usize), ("humaneval".to_string(), 1, 1)];
    assert!(first_failed_external_gate(&ok).is_none(), "net zero or better must pass");
    let bad = [("a".to_string(), 3, 0), ("b".to_string(), 2, 4)];
    let failed = first_failed_external_gate(&bad).expect("a net loss must fail");
    assert_eq!(failed.0, "b");
    assert!(first_failed_external_gate(&[]).is_none());
}

#[test]
fn accuracy_search_radius_follows_kl_headroom() {
    use thinking_core::engine::self_improve::next_search_scale;
    // Far below budget: the trial was too small, grow.
    assert_eq!(next_search_scale(0.01, false, 0.0016, 0.05, 1e-4, 0.08), 0.02);
    // Near budget: too disruptive, shrink.
    assert_eq!(next_search_scale(0.04, false, 0.03, 0.05, 1e-4, 0.08), 0.02);
    // Accepted: grow, but respect the cap.
    assert_eq!(next_search_scale(0.06, true, 0.01, 0.05, 1e-4, 0.08), 0.08);
    // Degenerate inputs fall back to the floor.
    assert_eq!(next_search_scale(f32::NAN, false, 0.0, 0.05, 1e-4, 0.08), 1e-4);
    assert_eq!(next_search_scale(0.01, false, 0.0, 0.0, 1e-4, 0.08), 1e-4);
}

#[test]
fn accuracy_search_requires_a_strict_matched_gain_and_kl_budget() {
    use thinking_core::engine::self_improve::{
        decide_wave_quality, MicroWavePolicy, WaveReason, WaveScore,
    };
    let policy = MicroWavePolicy {
        min_improvement: 1e-4,
        kl_budget: 0.05,
    };
    // The accuracy search scores with nll=0.0, so an equal matched count must never pass.
    let base = WaveScore::new(0.0, 120, 241);
    assert_eq!(
        decide_wave_quality(base, WaveScore::new(0.0, 120, 241), 0.01, policy),
        WaveReason::NoImprovement
    );
    assert_eq!(
        decide_wave_quality(base, WaveScore::new(0.0, 121, 241), 0.01, policy),
        WaveReason::Accepted
    );
    assert_eq!(
        decide_wave_quality(base, WaveScore::new(0.0, 121, 241), 0.06, policy),
        WaveReason::KlBreach
    );
}

#[test]
fn quality_gate_prefers_verified_answer_accuracy() {
    use thinking_core::engine::self_improve::{
        decide_wave_quality, MicroWavePolicy, WaveReason, WaveScore,
    };

    let policy = MicroWavePolicy {
        min_improvement: 1e-3,
        kl_budget: 0.05,
    };
    let base = WaveScore::new(5.0, 2, 8);
    // More correct answer tokens wins even when NLL is worse.
    assert_eq!(
        decide_wave_quality(base, WaveScore::new(5.5, 4, 8), 0.01, policy),
        WaveReason::Accepted
    );
    // Equal accuracy: NLL must clear the threshold.
    assert_eq!(
        decide_wave_quality(base, WaveScore::new(4.9995, 2, 8), 0.01, policy),
        WaveReason::NoImprovement
    );
    assert_eq!(
        decide_wave_quality(base, WaveScore::new(4.0, 2, 8), 0.01, policy),
        WaveReason::Accepted
    );
    // Accuracy loss is never accepted, even with a much better NLL.
    assert_eq!(
        decide_wave_quality(base, WaveScore::new(1.0, 1, 8), 0.01, policy),
        WaveReason::NoImprovement
    );
    // KL breach and NaN dominate any accuracy gain.
    assert_eq!(
        decide_wave_quality(base, WaveScore::new(5.0, 8, 8), 0.2, policy),
        WaveReason::KlBreach
    );
    assert_eq!(
        decide_wave_quality(base, WaveScore::new(f32::NAN, 8, 8), 0.0, policy),
        WaveReason::NoImprovement
    );
    assert_eq!(WaveScore::new(1.0, 99, 8).matched, 8, "matched clamps to total");
    assert_eq!(WaveScore::new(1.0, 0, 0).accuracy(), 0.0);
}

struct AccuracyOnly {
    scores: Vec<(f32, u32)>,
    perturbed: bool,
    committed: bool,
}

impl MicroWaveEvaluator for AccuracyOnly {
    fn evaluate(&mut self) -> Result<thinking_core::engine::self_improve::WaveScore, String> {
        let (nll, matched) = self.scores.remove(0);
        Ok(thinking_core::engine::self_improve::WaveScore::new(nll, matched, 4))
    }

    fn kl_drift(&mut self) -> Result<f32, String> {
        Ok(0.0)
    }

    fn perturb(&mut self, _seed: u64) -> Result<(), String> {
        self.perturbed = true;
        Ok(())
    }

    fn restore(&mut self) {}

    fn commit(&mut self) {
        self.committed = true;
    }
}

#[test]
fn wave_commits_antithetic_side_with_higher_verified_accuracy() {
    let mut ev = AccuracyOnly {
        scores: vec![(5.0, 1), (5.5, 3), (5.5, 3)],
        perturbed: false,
        committed: false,
    };
    let baseline =
        thinking_core::engine::self_improve::WaveScore::new(5.0, 1, 4);
    let report = run_micro_wave(
        &mut ev,
        baseline,
        thinking_core::engine::self_improve::MicroWavePolicy::default(),
        11,
    )
    .unwrap();
    assert!(report.accepted && ev.committed && ev.perturbed);
    assert_eq!(report.baseline_matched, 1);
    assert_eq!(report.candidate_matched, 3);
    assert_eq!(report.answer_tokens, 4);
    assert_eq!(report.accuracy_gain(), 2);
}

#[test]
fn expert_checkpoint_roundtrip_preserves_adaptive_scale() {
    use thinking_core::model::expert_checkpoint::{
        decode_expert_checkpoint, encode_expert_checkpoint,
    };
    let mut cp = sample_checkpoint();
    cp.scale = 0.0123;
    let back = decode_expert_checkpoint(&encode_expert_checkpoint(&cp)).unwrap();
    assert_eq!(back.scale, 0.0123);

    cp.scale = f32::NAN;
    assert!(decode_expert_checkpoint(&encode_expert_checkpoint(&cp)).is_err());
    cp.scale = -0.5;
    assert!(decode_expert_checkpoint(&encode_expert_checkpoint(&cp)).is_err());
}

#[test]
fn wave15_m2_nan_log_softmax_kl_neg_inf_and_checkpoint_finiteness_guards() {
    let mut row = vec![1.0f32, f32::NAN, 0.5];
    assert!(
        log_softmax_inplace(&mut row).is_err(),
        "log_softmax_inplace must reject NaN even when finite values are present"
    );

    let kl = kl_divergence_logits(&[f32::NEG_INFINITY, 2.0, 1.0], &[0.0, 2.0, 1.0]).unwrap();
    assert!(kl.is_finite() && kl >= 0.0, "p=-inf must contribute 0*log(0/q)=0");
    assert!(kl_divergence_logits(&[1.0, f32::NAN], &[1.0, 1.0]).is_err());

    let mut cp = sample_checkpoint();
    cp.banks[0].bank.experts[0].b.data[0] = f32::NAN;
    assert!(
        decode_expert_checkpoint(&encode_expert_checkpoint(&cp)).is_err(),
        "decode_expert_checkpoint must reject non-finite expert B weights"
    );

    let mut cp_long = sample_checkpoint();
    cp_long.banks[0].bank.experts[0].meta.label = "x".repeat(100);
    let back = decode_expert_checkpoint(&encode_expert_checkpoint(&cp_long)).unwrap();
    assert_eq!(back.banks[0].bank.experts[0].meta.label.len(), 64);
}
