use std::fs;
use std::path::PathBuf;
use std::thread;

use thinking_core::backend::CpuBackend;
use thinking_core::engine::live_session::{LiveCoreSession, LiveInvariantGuard};
use thinking_core::eval::gates::Tier1KlGate;
use thinking_core::model::parts::ThinkingCoreModel;
use thinking_core::shell::daemon::{send_command, LocalDaemon};
use thinking_core::shell::store::{read_with_bak_fallback, write_atomic_with_bak};
use thinking_core::shell::worktree::ReusableSandbox;
use thinking_core::types::ModelConfig;
use thinking_core::verify::patcher::parse_multi_file_patch;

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
fn atomic_store_recovers_cleanly_from_bak_when_primary_corrupts() {
    let tmp = TempDirGuard::new("store");
    let target = tmp.0.join("wave_manifest.json");

    write_atomic_with_bak(&target, br#"{"wave":1}"#).unwrap();
    write_atomic_with_bak(&target, br#"{"wave":2}"#).unwrap();

    // Corrupt primary file; reader must seamlessly recover valid `.bak` (wave 1).
    fs::write(&target, b"CORRUPT").unwrap();
    let recovered = read_with_bak_fallback(&target, |b| b.starts_with(b"{")).unwrap();
    assert_eq!(recovered, br#"{"wave":1}"#);
}

#[test]
fn reusable_sandbox_applies_patch_and_resets_tracked_and_untracked_files() {
    let tmp = TempDirGuard::new("sandbox");
    let file_a = tmp.0.join("lib.rs");
    fs::write(&file_a, "pub fn val() -> i32 {\n    1\n}\n").unwrap();

    let mut sb = ReusableSandbox::new(tmp.0.clone()).unwrap();
    let patch = parse_multi_file_patch(
        "FILE: lib.rs\n<<<<<<< SEARCH\n    1\n=======\n    2\n>>>>>>> REPLACE",
    )
    .unwrap();
    sb.apply_patch(&patch).unwrap();
    assert!(fs::read_to_string(&file_a).unwrap().contains("2"));

    // Simulate a test run leaving an untracked artifact file behind.
    let artifact = tmp.0.join("tmp_out.log");
    fs::write(&artifact, "noise").unwrap();
    sb.track_created_file("tmp_out.log").unwrap();

    // Reset must restore lib.rs AND remove tmp_out.log cleanly.
    sb.reset().unwrap();
    assert!(fs::read_to_string(&file_a).unwrap().contains("1"));
    assert!(!artifact.exists());
}

#[test]
fn localhost_ipc_daemon_handles_ping_status_grow_and_clean_shutdown() {
    let daemon = LocalDaemon::bind_localhost(0).unwrap();
    let addr = daemon.local_addr();
    assert!(addr.ip().is_loopback());

    let handle = thread::spawn(move || {
        let b = CpuBackend;
        let cfg = ModelConfig::micro_test();
        let mut model = ThinkingCoreModel::new_seeded(cfg, 4, 2);
        let gate = Tier1KlGate::build(&b, &mut model, &[], 0.05, 3).unwrap();
        let mut session = LiveCoreSession::new(model, gate, LiveInvariantGuard::default_v10(), 16);
        daemon.serve_until_shutdown(&mut session).unwrap();
    });

    assert_eq!(send_command(addr, "PING").unwrap(), "PONG");
    let s1 = send_command(addr, "STATUS").unwrap();
    assert!(s1.contains("version=0") && s1.contains("kv_epoch=0"));

    let grown = send_command(addr, "GROW rust-systems").unwrap();
    assert_eq!(grown, "OK spawned_slot=2");

    let s2 = send_command(addr, "STATUS").unwrap();
    assert!(s2.contains("active_slot=2"));

    let bye = send_command(addr, "SHUTDOWN").unwrap();
    assert_eq!(bye, "OK shutting_down");
    handle.join().unwrap();
}
