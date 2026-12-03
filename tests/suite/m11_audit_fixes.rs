use std::fs;
use std::net::TcpStream;
use std::path::PathBuf;
use std::thread;

use thinking_core::backend::{CpuBackend, Tensor2D};
use thinking_core::engine::live_session::{LiveCoreSession, LiveInvariantGuard, LiveUpdateOutcome};
use thinking_core::engine::snapshot::{OptimizerState, TopHalfSnapshot};
use thinking_core::engine::wave_chain::{VerificationTier, WaveChain};
use thinking_core::eval::gates::Tier1KlGate;
use thinking_core::model::parts::{ThinkingCoreModel, TransformerBlock};
use thinking_core::shell::daemon::{send_command, LocalDaemon};
use thinking_core::shell::worktree::ReusableSandbox;
use thinking_core::types::{ModelConfig, MultiFilePatch, PatchHunk, PreferencePair};
use thinking_core::verify::patcher::parse_multi_file_patch;

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("tc_audit_{}_{}", tag, std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn fix1_sandbox_rejects_path_traversal_and_absolute_paths() {
    let tmp = TempDir::new("traversal");
    let mut sb = ReusableSandbox::new(tmp.0.clone()).unwrap();

    let escape = MultiFilePatch {
        hunks: vec![PatchHunk {
            file_path: "../outside.txt".into(),
            search: "a".into(),
            replace: "b".into(),
        }],
    };
    assert!(sb.apply_patch(&escape).is_err());

    let abs_path = if cfg!(windows) {
        "C:\\Windows\\system.ini"
    } else {
        "/etc/passwd"
    };
    let abs_patch = MultiFilePatch {
        hunks: vec![PatchHunk {
            file_path: abs_path.into(),
            search: "a".into(),
            replace: "b".into(),
        }],
    };
    assert!(sb.apply_patch(&abs_patch).is_err());
    assert!(sb.track_created_file("../evil.tmp").is_err());
    assert!(sb.track_created_file("").is_err());
}

#[test]
fn fix2_wave_chain_rolls_back_cleanly_after_keyframe_compaction_and_keeps_evicted_task_ids() {
    let cfg = ModelConfig::micro_test();
    let model = ThinkingCoreModel::new_seeded(cfg, 4, 2);
    let opt = OptimizerState::zeros(4);
    let snap = TopHalfSnapshot::capture(&model, &opt);

    // Tiny max_nodes = 4. v0 (Tier2), v1 (Tier15), then v2..v8 (Tier1Kl) force compaction!
    let mut chain = WaveChain::new(snap.clone(), 0, 0, 4);
    let v1 = chain.commit_node(snap.clone(), 0, 0, VerificationTier::Tier15Canary, vec!["t1".into()]);
    assert_eq!(v1, 1);
    for i in 2..=8 {
        chain.commit_node(snap.clone(), 0, 0, VerificationTier::Tier1Kl, vec![format!("t{i}")]);
    }
    assert_eq!(chain.len(), 4);
    assert!(chain.verify_chain_integrity().is_ok());

    // Rolling back from v8 to Tier15Canary MUST reach v1 cleanly (no broken link!)
    // AND preserve evicted intermediate poisoned task IDs (t2..t8)!
    let (_restored, _slot, report) = chain
        .rollback_to_last_verified(VerificationTier::Tier15Canary)
        .unwrap();
    assert_eq!(report.restored_version, 1);
    assert!(report.poisoned_task_ids.contains(&"t8".to_string()));
    assert!(report.poisoned_task_ids.contains(&"t2".to_string()));
    assert!(chain.verify_chain_integrity().is_ok());
}

#[test]
fn fix3_and_5_daemon_grow_enforces_max_slots_commits_chain_and_survives_eof() {
    let daemon = LocalDaemon::bind_localhost(0).unwrap();
    let addr = daemon.local_addr();

    let handle = thread::spawn(move || {
        let b = CpuBackend;
        let cfg = ModelConfig::micro_test();
        let mut model = ThinkingCoreModel::new_seeded(cfg, 4, 2);
        let gate = Tier1KlGate::build(&b, &mut model, &[], 0.05, 3).unwrap();
        let mut guard = LiveInvariantGuard::default_v10();
        guard.max_hot_slots = 3; // Starts with 2 -> only 1 GROW allowed.
        let mut session = LiveCoreSession::new(model, gate, guard, 16);
        daemon.serve_until_shutdown(&mut session).unwrap();
    });

    // Abrupt 0-byte client disconnect must NOT kill the daemon!
    {
        let _drop_immediately = TcpStream::connect(addr).unwrap();
    }
    assert_eq!(send_command(addr, "PING").unwrap(), "PONG");

    // 1st GROW succeeds and commits to WaveChain (version=1).
    assert_eq!(send_command(addr, "GROW domain-a").unwrap(), "OK spawned_slot=2");
    assert!(send_command(addr, "STATUS").unwrap().contains("version=1"));

    // 2nd GROW hits max_hot_slots=3 and is cleanly rejected!
    let err = send_command(addr, "GROW domain-b").unwrap();
    assert!(err.starts_with("ERR"));

    // ROLLBACK rewinds cleanly back to genesis version 0 (2 slots).
    let rb = send_command(addr, "ROLLBACK").unwrap();
    assert!(rb.starts_with("OK restored=0"));

    assert_eq!(send_command(addr, "SHUTDOWN").unwrap(), "OK shutting_down");
    handle.join().unwrap();
}

#[test]
fn fix4_rope_theta_is_configured_per_model_family() {
    let smol = ModelConfig::smollm3_3b();
    let qwen = ModelConfig::qwen3_1_7b();
    assert!((smol.rope_theta - 5_000_000.0).abs() < 1.0);
    assert!((qwen.rope_theta - 1_000_000.0).abs() < 1.0);

    let micro = ModelConfig::micro_test();
    let block = TransformerBlock::new_seeded(&micro, 0, 4, 2);
    assert!((block.rope_theta - micro.rope_theta).abs() < 1e-3);
}

#[test]
fn fix6_patcher_rejects_empty_search_block() {
    let raw = "FILE: src/a.rs\n<<<<<<< SEARCH\n=======\nnew\n>>>>>>> REPLACE";
    assert!(parse_multi_file_patch(raw).is_err());
}

#[test]
fn fix7_autogrow_freezes_existing_experts_for_warmup_and_unfreezes_cleanly() {
    let b = CpuBackend;
    let cfg = ModelConfig::micro_test();
    let mut model = ThinkingCoreModel::new_seeded(cfg.clone(), 4, 2);
    let anchors = vec![("a1".into(), Tensor2D::seeded(4, cfg.hidden_size, 17, 0.5))];
    let gate = Tier1KlGate::build(&b, &mut model, &anchors, 0.0001, 1).unwrap();
    let mut session = LiveCoreSession::new(model, gate, LiveInvariantGuard::default_v10(), 16);
    let top = session.model.blocks.len() - 1;

    session.enqueue_verified_work(PreferencePair {
        task_id: "conflict-1".into(),
        prompt: "p".into(),
        chosen_response: "c".into(),
        rejected_response: "r".into(),
        surprise: 1.0,
    });
    let out = session
        .run_live_micro_wave(&b, 0.01, |m, _| {
            for (i, v) in m.blocks[top].mlp_experts.experts[0].b.data.iter_mut().enumerate() {
                *v = if i % 2 == 0 { 50.0 } else { -50.0 };
            }
        })
        .unwrap();
    assert!(matches!(out, LiveUpdateOutcome::AutoGrownAndCommitted { new_slot: 2, .. }));

    // Existing slots 0 & 1 must be frozen while newly spawned slot 2 is trainable!
    assert!(session.model.blocks[top].mlp_experts.experts[0].meta.frozen);
    assert!(session.model.blocks[top].mlp_experts.experts[1].meta.frozen);
    assert!(!session.model.blocks[top].mlp_experts.experts[2].meta.frozen);

    session.end_expert_warmup();
    assert!(!session.model.blocks[top].mlp_experts.experts[0].meta.frozen);
}

#[test]
fn modality_spine_dyn_object_safety_compose_and_forward_hidden_parity() {
    use thinking_core::backend::TensorBackend;
    use thinking_core::model::modality::{
        compose_inputs, InputSegment, ModalityEncoder, OutputHead, TextLmHead, TokenEmbedder,
    };

    struct DummyVisionEncoder;
    impl<B: TensorBackend> ModalityEncoder<B> for DummyVisionEncoder {
        fn modality_name(&self) -> &'static str {
            "vision-dummy"
        }
        fn encode_to_hidden(&self, _backend: &B, raw: &Tensor2D) -> Result<Tensor2D, String> {
            Ok(raw.clone())
        }
    }

    let b = CpuBackend;
    let cfg = ModelConfig::micro_test();
    let embedder = TokenEmbedder::seeded(cfg.vocab_size, cfg.hidden_size, 11);

    // Verify dyn-compatibility for runtime plugin registries.
    let enc: Box<dyn ModalityEncoder<CpuBackend>> = Box::new(DummyVisionEncoder);
    assert_eq!(enc.modality_name(), "vision-dummy");
    let raw_img = Tensor2D::seeded(2, cfg.hidden_size, 22, 0.3);
    let img_latents = enc.encode_to_hidden(&b, &raw_img).unwrap();

    // Mixed [TextTokens, LatentEmbeddings(image/audio/video/3D), TextTokens] composition.
    let composed = compose_inputs(
        &embedder,
        &[
            InputSegment::TextTokens(&[1, 2]),
            InputSegment::LatentEmbeddings(&img_latents),
            InputSegment::TextTokens(&[3]),
        ],
    )
    .unwrap();
    assert_eq!(composed.rows, 5);
    assert_eq!(composed.cols, cfg.hidden_size);

    // Rejects empty inputs, mismatched hidden_size, and OOB token IDs.
    assert!(compose_inputs(&embedder, &[]).is_err());
    let wrong_dim = Tensor2D::zeros(1, cfg.hidden_size + 4);
    assert!(compose_inputs(&embedder, &[InputSegment::LatentEmbeddings(&wrong_dim)]).is_err());
    assert!(compose_inputs(&embedder, &[InputSegment::TextTokens(&[9999])]).is_err());

    // forward_hidden + OutputHead (dyn) matches ThinkingCoreModel::forward to <1e-6.
    let mut m1 = ThinkingCoreModel::new_seeded(cfg.clone(), 4, 2);
    let mut m2 = m1.clone();
    let head: Box<dyn OutputHead<CpuBackend>> = Box::new(TextLmHead::new(m2.lm_head.clone()));
    assert_eq!(head.head_name(), "text-lm-head");

    let logits_direct = m1.forward(&b, &composed, 0).unwrap();
    let hidden = m2.forward_hidden(&b, &composed, 0).unwrap();
    let logits_via_head = head.project(&b, &hidden).unwrap();
    assert!(logits_direct.max_abs_diff(&logits_via_head).unwrap() < 1e-6);
}

#[test]
fn action_policy_enforces_allowlist_shell_block_ipv6_ssrf_and_custom_domains() {
    use thinking_core::shell::actions::{execute_with_policy, DisabledExecutor};
    use thinking_core::verify::actions::{parse_action_tag, ActionPolicy, ActionRequest, BrowserOp};

    let mut policy = ActionPolicy::deny_all();
    policy.allowed_programs = vec!["git".into()];
    policy.allow_web_search = true;
    policy.allow_browser = true;
    policy.allowed_custom_domains = vec!["audio".into()];

    // Valid actions pass policy.
    let git_req = parse_action_tag("<action>os: git status</action>").unwrap();
    assert!(policy.validate(&git_req).is_ok());

    let web_req = parse_action_tag("<action>search: smollm3 rope theta</action>").unwrap();
    assert!(policy.validate(&web_req).is_ok());

    let nav_ok = parse_action_tag("<action>browser: navigate https://example.com/docs</action>").unwrap();
    assert!(policy.validate(&nav_ok).is_ok());

    let custom_ok = parse_action_tag("<action>custom: audio synth C4</action>").unwrap();
    assert!(policy.validate(&custom_ok).is_ok());

    // Path-prefixed shell wrappers and non-allowlisted OS programs are blocked.
    for bad_prog in ["/bin/sh", "C:\\Windows\\System32\\cmd.exe", "pwsh", "rm"] {
        let req = ActionRequest::OsCommand {
            program: bad_prog.into(),
            args: vec!["-c".into(), "echo hi".into()],
        };
        assert!(policy.validate(&req).is_err(), "Should block program {bad_prog}");
    }

    // SSRF & non-HTTPS URLs (including bracketed IPv6, IPv4-mapped IPv6, user@localhost) are blocked.
    for bad_url in [
        "http://example.com",
        "file:///etc/passwd",
        "https://localhost/admin",
        "https://user@localhost/secret",
        "https://127.0.0.1:8080/",
        "https://169.254.169.254/latest/meta-data",
        "https://192.168.1.1/",
        "https://[::1]:8443/",
        "https://[::ffff:127.0.0.1]/",
    ] {
        let req = ActionRequest::Browser {
            op: BrowserOp::Navigate,
            target: bad_url.into(),
            value: None,
        };
        assert!(policy.validate(&req).is_err(), "Should block SSRF URL {bad_url}");
    }

    // Non-allowlisted custom domain is denied.
    let custom_denied = parse_action_tag("<action>custom: blender render</action>").unwrap();
    assert!(policy.validate(&custom_denied).is_err());

    // DisabledExecutor safely refuses execution even when policy passes.
    assert!(execute_with_policy(&policy, &DisabledExecutor, &git_req).is_err());
}
