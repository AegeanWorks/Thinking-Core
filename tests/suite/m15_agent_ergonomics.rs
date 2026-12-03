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

    let mut violations = Vec::new();
    for path in files {
        let src = fs::read_to_string(&path).expect("readable Rust source");
        for (idx, line) in src.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            for bad in forbidden {
                if trimmed.contains(bad) {
                    violations.push(format!("{}:{}: forbidden '{}' in Functional Core", path.display(), idx + 1, bad));
                }
            }
        }
    }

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

    for (args, expected_keys) in [
        (&["doctor", "--json"][..], &["\"version\":", "\"backend\":", "\"rocm_enabled\":", "\"next_step\":"][..]),
        (&["config", "--json"][..], &["\"trunk\":\"HuggingFaceTB/SmolLM3-3B\"", "\"layers\":36", "\"kv_heads\":4"][..]),
        (&["status", "--json"][..], &["\"backend\":", "\"trunk\":", "\"wave\":0"][..]),
    ] {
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
        let trimmed = stdout.trim();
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
    }

    // Unknown command and unknown generate flags must exit 2 with Why:/Fix: diagnostics (PRINCIPLE-011).
    for bad_args in [
        &["nonexistent-cmd"][..],
        &["generate", "some_dir", "hi", "--bogus-flag"][..],
    ] {
        let bad = Command::new(bin)
            .args(bad_args)
            .output()
            .expect("failed executing thinking-core binary");
        assert_eq!(bad.status.code(), Some(2), "expected exit 2 for {bad_args:?}");
        let stderr = String::from_utf8_lossy(&bad.stderr);
        assert!(stderr.contains("Why:") && stderr.contains("Fix:"), "Missing Why/Fix for {bad_args:?}: {stderr}");
    }
}
