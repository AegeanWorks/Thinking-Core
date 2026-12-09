//! Automated "Footgun Shield" guardrail tests so any agent (even a smaller/cold-start
//! agent) immediately gets crystal-clear `Why: ... Fix: ...` feedback if it violates
//! Functional Core purity, documentation compactness, or machine-readable `--json` CLI contracts.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_rs_files(&path, out);
            } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }
}

#[test]
fn functional_core_has_zero_edge_io_imports() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let pure_dirs = ["src/model", "src/engine", "src/verify", "src/data", "src/eval"];
    let pure_files = ["src/types.rs", "src/backend.rs"];
    let forbidden = [
        "std::fs",
        "std::process",
        "std::env",
        "std::net::Tcp",
        "std::net::Udp",
        "std::net::ToSocketAddrs",
    ];

    let mut files: Vec<PathBuf> = pure_files.iter().map(|p| manifest_dir.join(p)).collect();
    for rel in pure_dirs {
        collect_rs_files(&manifest_dir.join(rel), &mut files);
    }

    let violations: Vec<String> = std::thread::scope(|s| {
        let chunk_size = (files.len() / 6).max(1);
        let handles: Vec<_> = files
            .chunks(chunk_size)
            .map(|chunk| {
                s.spawn(move || {
                    let mut local = Vec::new();
                    for path in chunk {
                        let src = fs::read_to_string(path).expect("readable Rust source");
                        for (idx, line) in src.lines().enumerate() {
                            let trimmed = line.trim();
                            if trimmed.starts_with("//") {
                                continue;
                            }
                            for bad in forbidden {
                                if trimmed.contains(bad) {
                                    local.push(format!(
                                        "{}:{}: forbidden '{}' in Functional Core",
                                        path.display(),
                                        idx + 1,
                                        bad
                                    ));
                                }
                            }
                        }
                    }
                    local
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });

    assert!(
        violations.is_empty(),
        "G-005 Functional Core purity violation!\n{}\nWhy: All filesystem, network, process, and env I/O must live strictly in src/shell/ or src/main.rs.\nFix: Move the I/O call into src/shell/ and pass pure data into the core.",
        violations.join("\n")
    );
}

#[test]
fn agent_docs_exist_and_stay_token_frugal() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in ["docs/AGENT_GUIDE.md", "docs/state_machines.md"] {
        let path = root.join(rel);
        let content = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("Missing required agent doc '{rel}': {e}"));
        assert!(
            content.len() <= 20_000,
            "{rel} is {} chars (>20,000 cap). Fix: Keep agent docs concise for cold-start context budgets.",
            content.len()
        );
    }
}

#[test]
fn cli_doctor_config_status_json_and_error_contracts() {
    let bin = env!("CARGO_BIN_EXE_thinking-core");
    let ok_cases: &[(&[&str], &[&str])] = &[
        (&["doctor", "--json"], &["\"version\":", "\"backend\":", "\"rocm_enabled\":", "\"next_step\":"]),
        (&["config", "--json"], &["\"trunk\":\"HuggingFaceTB/SmolLM3-3B\"", "\"layers\":36", "\"kv_heads\":4"]),
        (&["status", "--json"], &["\"backend\":", "\"trunk\":", "\"wave\":0"]),
    ];
    let bad_cases: &[&[&str]] = &[
        &["nonexistent-cmd"],
        &["generate", "some_dir", "hi", "--bogus-flag"],
        &["generate", "some_dir", "hi", "--quant", "int3"],
    ];

    // Run independent CLI checks concurrently so Windows TCP connect-refused waits
    // and WSL2 dynamic-linker startups overlap without weakening any assertion.
    std::thread::scope(|s| {
        let ok_handles: Vec<_> = ok_cases
            .iter()
            .map(|&(args, expected_keys)| {
                s.spawn(move || {
                    let out = Command::new(bin)
                        .args(args)
                        .output()
                        .expect("failed executing thinking-core binary");
                    assert!(
                        out.status.success(),
                        "thinking-core {:?} failed: {}",
                        args,
                        String::from_utf8_lossy(&out.stderr)
                    );
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    let trimmed = stdout
            .lines()
            .find(|l| l.trim_start().starts_with('{'))
            .unwrap_or("")
            .trim();
                    assert!(
                        trimmed.starts_with('{') && trimmed.ends_with('}'),
                        "Expected single-line JSON object for {:?}, got: {trimmed}",
                        args
                    );
                    for key in expected_keys {
                        assert!(
                            trimmed.contains(key),
                            "JSON output for {:?} missing expected key {key}: {trimmed}",
                            args
                        );
                    }
                })
            })
            .collect();

        // Unknown command and unknown generate flags must exit 2 with Why:/Fix: diagnostics (PRINCIPLE-011).
        let bad_handles: Vec<_> = bad_cases
            .iter()
            .map(|&bad_args| {
                s.spawn(move || {
                    let bad = Command::new(bin)
                        .args(bad_args)
                        .output()
                        .expect("failed executing thinking-core binary");
                    assert_eq!(bad.status.code(), Some(2), "expected exit 2 for {bad_args:?}");
                    let stderr = String::from_utf8_lossy(&bad.stderr);
                    assert!(
                        stderr.contains("Why:") && stderr.contains("Fix:"),
                        "Missing Why/Fix for {bad_args:?}: {stderr}"
                    );
                })
            })
            .collect();

        for h in ok_handles {
            h.join().unwrap();
        }
        for h in bad_handles {
            h.join().unwrap();
        }
    });
}

#[test]
fn cli_ask_error_contract_and_up_flag_validation() {
    use thinking_core::backend::CpuBackend;
    use thinking_core::engine::live_session::{LiveCoreSession, LiveInvariantGuard};
    use thinking_core::eval::gates::Tier1KlGate;
    use thinking_core::model::parts::ThinkingCoreModel;
    use thinking_core::shell::daemon::{send_command, LocalDaemon};
    use thinking_core::types::ModelConfig;

    let bin = env!("CARGO_BIN_EXE_thinking-core");

    // Run independent flag-validation and no-daemon error checks concurrently.
    std::thread::scope(|s| {
        let h_seq = s.spawn(move || {
            let bad_seq = Command::new(bin)
                .args(["up", "--max-seq", "0"])
                .output()
                .expect("failed executing thinking-core up --max-seq 0");
            assert_eq!(bad_seq.status.code(), Some(2), "expected exit 2 for --max-seq 0");
            let bad_seq_err = String::from_utf8_lossy(&bad_seq.stderr);
            assert!(
                bad_seq_err.contains("Why:") && bad_seq_err.contains("Fix:"),
                "missing Why/Fix for --max-seq 0: {bad_seq_err}"
            );
        });

        #[cfg(not(feature = "rocm"))]
        let h_no_rocm_model = s.spawn(move || {
            let no_rocm = Command::new(bin)
                .args(["up", "--model", "nonexistent_dir", "0"])
                .output()
                .expect("failed executing thinking-core up --model");
            assert_eq!(
                no_rocm.status.code(),
                Some(2),
                "expected exit 2 for up --model on non-ROCm build"
            );
            let err = String::from_utf8_lossy(&no_rocm.stderr);
            assert!(
                err.contains("Why:") && err.contains("Fix:"),
                "missing Why/Fix for non-ROCm up --model: {err}"
            );
        });

        #[cfg(not(feature = "rocm"))]
        let h_no_rocm_train = s.spawn(move || {
            let train_no_rocm = Command::new(bin)
                .args(["up", "--train"])
                .output()
                .expect("failed executing thinking-core up --train");
            assert_eq!(
                train_no_rocm.status.code(),
                Some(2),
                "expected exit 2 for up --train on non-ROCm build"
            );
            let train_err = String::from_utf8_lossy(&train_no_rocm.stderr);
            assert!(
                train_err.contains("Why:") && train_err.contains("Fix:"),
                "missing Why/Fix for non-ROCm up --train: {train_err}"
            );
        });

        let h_no_daemon = s.spawn(move || {
            let no_daemon = Command::new(bin)
                .args(["train", "7879"])
                .output()
                .expect("failed executing thinking-core train");
            assert_eq!(no_daemon.status.code(), Some(1));
            let no_daemon_err = String::from_utf8_lossy(&no_daemon.stderr);
            assert!(no_daemon_err.contains("Why:") && no_daemon_err.contains("Fix:"));
        });

        // 4. `ask` against a stub daemon returning `ERR ...` must exit 1 and emit valid JSON in --json mode.
        let daemon = LocalDaemon::bind_localhost(0).expect("bind ephemeral localhost daemon");
        let addr = daemon.local_addr();
        let handle = std::thread::spawn(move || {
            let b = CpuBackend;
            let cfg = ModelConfig::micro_test();
            let mut model = ThinkingCoreModel::new_seeded(cfg, 4, 2);
            let gate = Tier1KlGate::build(&b, &mut model, &[], 0.05, 3).unwrap();
            let mut session = LiveCoreSession::new(model, gate, LiveInvariantGuard::default_v10(), 8);
            daemon.serve_until_shutdown(&mut session).unwrap();
        });

        let port_str = addr.port().to_string();
        let ask_json = Command::new(bin)
            .args(["ask", "hello", "--port", &port_str, "--json"])
            .output()
            .expect("failed executing thinking-core ask --json");
        assert_eq!(
            ask_json.status.code(),
            Some(1),
            "ask --json must exit 1 on daemon ERR, got {:?} stdout={}",
            ask_json.status.code(),
            String::from_utf8_lossy(&ask_json.stdout)
        );
        let json_out = String::from_utf8_lossy(&ask_json.stdout);
        let trimmed = json_out.trim();
        assert!(
            trimmed.starts_with("{\"error\":\"") && trimmed.ends_with("\"}"),
            "ask --json on daemon ERR must emit valid JSON error object, got: {trimmed}"
        );

        let ask_plain = Command::new(bin)
            .args(["ask", "hello", "--port", &port_str])
            .output()
            .expect("failed executing thinking-core ask plain");
        assert_eq!(
            ask_plain.status.code(),
            Some(1),
            "plain ask must exit 1 on daemon ERR"
        );
        let plain_err = String::from_utf8_lossy(&ask_plain.stderr);
        assert!(
            plain_err.contains("Error:"),
            "plain ask must report Error: on stderr, got: {plain_err}"
        );

        let _ = send_command(addr, "SHUTDOWN");
        handle.join().unwrap();

        h_seq.join().unwrap();
        #[cfg(not(feature = "rocm"))]
        {
            h_no_rocm_model.join().unwrap();
            h_no_rocm_train.join().unwrap();
        }
        h_no_daemon.join().unwrap();
    });
}
