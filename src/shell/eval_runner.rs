//! Sandboxed Rust code verifier and GPU held-out evaluation runner (Imperative Shell).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::eval::mcnemar::{decode_task_outcomes, encode_task_outcomes};
use crate::shell::store::write_atomic_with_bak;
use crate::types::VerificationResult;
use crate::verify::mini_repo::{parse_file_patches, MiniRepoKind, MiniRepoTask};
use crate::verify::polyglot_code::{extract_fenced_code, PolyglotLang};
use crate::verify::rust_code::{assemble_test_source, extract_rust_code};

static EVAL_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII temporary directory removed automatically on drop.
struct TempEvalDir(PathBuf);

impl TempEvalDir {
    fn create() -> Result<Self, String> {
        let seq = EVAL_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "thinking_core_eval_{}_{}",
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&dir)
            .map_err(|e| format!("Failed creating eval temp dir '{}': {e}", dir.display()))?;
        Ok(Self(dir))
    }
}

impl Drop for TempEvalDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn kill_process_tree(pid: u32) {
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(unix)]
    {
        let _ = Command::new("kill")
            .args(["-9", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// Runs a subprocess with a hard wall-clock deadline (`PRINCIPLE-010`) using an event-driven
/// waiter thread and `mpsc::recv_timeout` (zero polling sleep latency). Terminates and reaps
/// the process tree immediately on timeout so no zombie processes or locked temp dirs leak.
pub fn run_command_with_timeout(cmd: &mut Command, timeout: Duration) -> Result<Output, String> {
    use std::sync::mpsc;

    let child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed spawning subprocess: {e}"))?;

    let pid = child.id();
    let (done_tx, done_rx) = mpsc::channel();
    let waiter = thread::spawn(move || {
        let res = child
            .wait_with_output()
            .map_err(|e| format!("Failed collecting subprocess output: {e}"));
        let _ = done_tx.send(res);
    });

    match done_rx.recv_timeout(timeout) {
        Ok(res) => {
            let _ = waiter.join();
            res
        }
        Err(_) => {
            kill_process_tree(pid);
            let _ = waiter.join();
            Err(format!(
                "Subprocess timed out after {:.1}s.",
                timeout.as_secs_f64()
            ))
        }
    }
}

/// Compiles and executes a model-generated Rust solution against its hidden `#[test]` harness
/// inside an isolated RAII temp directory with strict compile/run timeouts.
pub fn verify_rust_code_sandboxed(response: &str, harness: &str) -> VerificationResult {
    let t0 = Instant::now();
    let fail = |msg: String| VerificationResult {
        passed: false,
        score: 0.0,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        diagnostics: msg,
    };
    let Some(code) = extract_rust_code(response) else {
        return fail("No valid Rust code extracted (empty or truncated <think> block).".to_string());
    };
    let tmp = match TempEvalDir::create() {
        Ok(d) => d,
        Err(e) => return fail(e),
    };
    let src_path = tmp.0.join("solution.rs");
    let bin_name = if cfg!(windows) {
        "solution_test.exe"
    } else {
        "solution_test"
    };
    let bin_path = tmp.0.join(bin_name);
    let source = assemble_test_source(&code, harness);
    if let Err(e) = fs::write(&src_path, source) {
        return fail(format!("Failed writing temp solution.rs: {e}"));
    }

    let mut compile = Command::new("rustc");
    compile
        .current_dir(&tmp.0)
        .arg("--edition=2021")
        .arg("--test")
        .arg("-C")
        .arg("debuginfo=0")
        .arg("-C")
        .arg("opt-level=0")
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path);
    let compile_out = match run_command_with_timeout(&mut compile, Duration::from_secs(30)) {
        Ok(out) => out,
        Err(e) => return fail(format!("rustc failed: {e}")),
    };
    if !compile_out.status.success() {
        let stderr = String::from_utf8_lossy(&compile_out.stderr);
        let first_err = stderr
            .lines()
            .find(|l| l.starts_with("error"))
            .unwrap_or("compile error");
        return fail(format!("rustc compile error: {first_err}"));
    }

    let mut test_cmd = Command::new(&bin_path);
    test_cmd.current_dir(&tmp.0).arg("--quiet");
    match run_command_with_timeout(&mut test_cmd, Duration::from_secs(3)) {
        Ok(out) if out.status.success() => VerificationResult {
            passed: true,
            score: 1.0,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            diagnostics: "all tests passed".to_string(),
        },
        Ok(out) => {
            let msg = String::from_utf8_lossy(&out.stdout);
            let brief = msg.lines().take(3).collect::<Vec<_>>().join(" | ");
            fail(format!("test failed: {brief}"))
        }
        Err(e) => fail(format!("test execution failed: {e}")),
    }
}


/// Verifies a multi-file refactor patch: apply it, require the old identifier to vanish and
/// the new one to appear, then compile and run the canonical tests.
pub fn verify_refactor_sandboxed(
    response: &str,
    task: &crate::verify::refactor_tasks::RefactorTask,
) -> VerificationResult {
    use crate::verify::patcher::{apply_patch_in_memory, parse_multi_file_patch};
    use std::collections::HashMap;
    let t0 = Instant::now();
    let fail = |msg: String| VerificationResult {
        passed: false,
        score: 0.0,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        diagnostics: msg,
    };
    let files: HashMap<String, String> = task.files.iter().cloned().collect();
    let patched = if let Some(sections) = task.extract_files(response) {
        sections.into_iter().collect::<HashMap<_, _>>()
    } else {
        let patch = match parse_multi_file_patch(response) {
            Ok(p) => p,
            Err(e) => return fail(format!("refactor files/patch parse failed: {e}")),
        };
        match apply_patch_in_memory(&files, &patch) {
            Ok(p) => p,
            Err(e) => return fail(format!("refactor patch apply failed: {e}")),
        }
    };
    for (path, content) in &patched {
        if crate::verify::refactor_tasks::contains_word(content, &task.old_symbol) {
            return fail(format!("stale symbol '{}' remains in {path}", task.old_symbol));
        }
        if !crate::verify::refactor_tasks::contains_word(content, &task.new_symbol) {
            return fail(format!("new symbol '{}' missing in {path}", task.new_symbol));
        }
    }
    let tmp = match TempEvalDir::create() {
        Ok(d) => d,
        Err(e) => return fail(e),
    };
    let tmp_dir = &tmp.0;
    if let Err(e) = fs::create_dir_all(tmp_dir.join("src")) {
        return fail(format!("refactor temp dir failed: {e}"));
    }
    for (path, content) in &patched {
        if let Err(e) = fs::write(tmp_dir.join(path), content) {
            return fail(format!("refactor write {path} failed: {e}"));
        }
    }
    if let Err(e) = fs::write(tmp_dir.join("src/lib.rs"), &task.test_lib) {
        return fail(format!("refactor write lib.rs failed: {e}"));
    }
    let bin = tmp_dir.join(if cfg!(windows) { "refac.exe" } else { "refac" });
    let mut compile = Command::new("rustc");
    compile
        .arg("--edition");
    compile.arg("2021").arg("--test").arg("src/lib.rs").arg("-o").arg(&bin);
    compile.current_dir(tmp_dir);
    match run_command_with_timeout(&mut compile, Duration::from_secs(20)) {
        Ok(out) if out.status.success() => {}
        Ok(out) => {
            let err = String::from_utf8_lossy(&out.stderr);
            let brief = err.lines().take(3).collect::<Vec<_>>().join(" | ");
            return fail(format!("refactor compile failed: {brief}"));
        }
        Err(e) => return fail(format!("refactor compile error: {e}")),
    }
    let mut test_cmd = Command::new(&bin);
    test_cmd.current_dir(tmp_dir);
    match run_command_with_timeout(&mut test_cmd, Duration::from_secs(3)) {
        Ok(out) if out.status.success() => VerificationResult {
            passed: true,
            score: 1.0,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            diagnostics: "refactor tests passed".to_string(),
        },
        Ok(out) => {
            let msg = String::from_utf8_lossy(&out.stdout);
            let brief = msg.lines().take(3).collect::<Vec<_>>().join(" | ");
            fail(format!("refactor tests failed: {brief}"))
        }
        Err(e) => fail(format!("refactor test execution failed: {e}")),
    }
}

/// Verifies model-authored tests by mutation kill: the tests must pass on the canonical
/// source and fail on at least half of the mutants.
pub fn verify_test_author_sandboxed(
    response: &str,
    source: &str,
    mutants: &[String],
) -> VerificationResult {
    let t0 = Instant::now();
    let fail = |msg: String| VerificationResult {
        passed: false,
        score: 0.0,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        diagnostics: msg,
    };
    let Some(tests) = crate::verify::rust_code::extract_rust_code(response) else {
        return fail("no Rust test code extracted".to_string());
    };
    // Some models emit a stray `mod tests;` declaration before the inline module, which
    // cannot compile. Drop only that whole-line declaration (and its now-dangling attribute)
    // so the benchmark measures the tests, not a one-line syntax artifact.
    let mut cleaned: Vec<&str> = Vec::new();
    for line in tests.lines() {
        if line.trim() == "mod tests;" {
            if cleaned.last().is_some_and(|l| l.trim() == "#[cfg(test)]") {
                cleaned.pop();
            }
            continue;
        }
        cleaned.push(line);
    }
    let joined = cleaned.join("\n");
    // Keep only the first complete test module: models often append prose or a second,
    // broken block after valid tests, and the benchmark scores the tests, not the prose.
    let tests = crate::verify::test_author::first_test_module(&joined).unwrap_or(joined);
    let tests = crate::verify::test_author::scope_test_module(&tests);
    let tmp = match TempEvalDir::create() {
        Ok(d) => d,
        Err(e) => return fail(e),
    };
    let tmp_dir = &tmp.0;
    let run_case = |body: &str| -> Result<bool, String> {
        let path = tmp_dir.join("case.rs");
        let bin = tmp_dir.join(if cfg!(windows) { "case.exe" } else { "case" });
        fs::write(&path, format!("{body}\n{tests}\n"))
            .map_err(|e| format!("write test case failed: {e}"))?;
        let mut compile = Command::new("rustc");
        compile
            .arg("--edition")
            .arg("2021")
            .arg("--test")
            .arg(&path)
            .arg("-o")
            .arg(&bin)
            .current_dir(tmp_dir);
        match run_command_with_timeout(&mut compile, Duration::from_secs(20)) {
            Ok(out) if out.status.success() => {}
            Ok(out) => {
                let err = String::from_utf8_lossy(&out.stderr);
                let brief = err.lines().take(2).collect::<Vec<_>>().join(" | ");
                return Err(format!("test compile failed: {brief}"));
            }
            Err(e) => return Err(format!("test compile error: {e}")),
        }
        let mut run = Command::new(&bin);
        run.current_dir(tmp_dir);
        match run_command_with_timeout(&mut run, Duration::from_secs(3)) {
            Ok(out) => Ok(out.status.success()),
            Err(e) => Err(format!("test execution error: {e}")),
        }
    };
    match run_case(source) {
        Ok(true) => {}
        Ok(false) => return fail("tests fail on the canonical source".to_string()),
        Err(e) => return fail(e),
    }
    let mut killed = 0usize;
    for mutant in mutants {
        match run_case(mutant) {
            Ok(true) => {}
            Ok(false) => killed += 1,
            Err(e) => return fail(e),
        }
    }
    let needed = mutants.len().div_ceil(2);
    if killed < needed {
        return fail(format!("tests killed {killed}/{} mutants; need {needed}", mutants.len()));
    }
    VerificationResult {
        passed: true,
        score: killed as f32 / mutants.len().max(1) as f32,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        diagnostics: format!("killed {killed}/{} mutants", mutants.len()),
    }
}


/// Verifies a repo-patch task: apply the model's unified diff to a vendored snapshot, append
/// the hidden case, then compile and run the crate's tests plus that case.
pub fn verify_repo_patch_sandboxed(
    response: &str,
    task: &crate::verify::repo_patch_tasks::RepoPatchTask,
) -> VerificationResult {
    use crate::verify::repo_patch_tasks::{
        heck_snapshot, hidden_test_source, inject_bug, visible_test_source,
    };
    use crate::verify::unified_diff::{
        apply_unified_diff, extract_diff_text, parse_line_pair, parse_unified_diff,
    };
    let t0 = Instant::now();
    let fail = |msg: String| VerificationResult {
        passed: false,
        score: 0.0,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        diagnostics: msg,
    };
    let mut files = heck_snapshot();
    if !inject_bug(&mut files, task.bug) {
        return fail(format!("unknown bug id {}", task.bug));
    }
    let diff_text = extract_diff_text(response);
    let mut diffs = match parse_unified_diff(&diff_text) {
        Ok(d) => d,
        Err(e) if !response.contains("OLD:") && !response.contains("NEW:") => {
            return fail(format!("diff parse failed: {e}"))
        }
        Err(_) => Vec::new(),
    };
    if diffs.is_empty() {
        // Scaffold: accept an exact OLD/NEW line pair and construct the hunk here, so the
        // task measures finding the fix rather than reproducing diff context.
        let lib = files
            .iter()
            .find(|(p, _)| p == "src/lib.rs")
            .map(|(_, c)| c.as_str())
            .unwrap_or("");
        match parse_line_pair(response, lib, "src/lib.rs") {
            Ok(d) => diffs = vec![d],
            Err(e) => return fail(format!("no unified diff or OLD/NEW pair: {e}")),
        }
    }
    if diffs.len() != 1 || diffs[0].path != "src/lib.rs" {
        return fail(format!(
            "diff must touch only src/lib.rs, got {:?}",
            diffs.iter().map(|d| d.path.as_str()).collect::<Vec<_>>()
        ));
    }
    for hunk in &diffs[0].hunks {
        for line in &hunk.lines {
            let touched = line.starts_with('+') || line.starts_with('-');
            if touched && (line.contains("#[test]") || line.contains("assert") || line.contains("mod tests")) {
                return fail("diff may not modify test code".to_string());
            }
        }
    }
    let patched = match apply_unified_diff(&files, &diffs) {
        Ok(f) => f,
        Err(e) => return fail(format!("diff apply failed: {e}")),
    };
    let tmp = match TempEvalDir::create() {
        Ok(d) => d,
        Err(e) => return fail(e),
    };
    let tmp_dir = &tmp.0;
    for (path, content) in &patched {
        if let Some(dir) = std::path::Path::new(path).parent() {
            if let Err(e) = fs::create_dir_all(tmp_dir.join(dir)) {
                return fail(format!("repo temp dir failed: {e}"));
            }
        }
        if let Err(e) = fs::write(tmp_dir.join(path), content) {
            return fail(format!("repo write {path} failed: {e}"));
        }
    }
    if let Err(e) = fs::create_dir_all(tmp_dir.join("tests")) {
        return fail(format!("repo tests dir failed: {e}"));
    }
    if let Err(e) = fs::write(tmp_dir.join("tests/report.rs"), visible_test_source(task)) {
        return fail(format!("repo visible test write failed: {e}"));
    }
    let Some((_, lib)) = patched.iter().find(|(p, _)| p == "src/lib.rs") else {
        return fail("snapshot missing src/lib.rs".to_string());
    };
    if let Err(e) = fs::write(tmp_dir.join("src/lib.rs"), format!("{lib}\n{}", hidden_test_source(task))) {
        return fail(format!("repo hidden test write failed: {e}"));
    }
    let bin = tmp_dir.join(if cfg!(windows) { "repotest.exe" } else { "repotest" });
    let mut compile = Command::new("rustc");
    compile
        .arg("--edition")
        .arg("2021")
        .arg("--test")
        .arg("src/lib.rs")
        .arg("-o")
        .arg(&bin)
        .current_dir(tmp_dir);
    match run_command_with_timeout(&mut compile, Duration::from_secs(30)) {
        Ok(out) if out.status.success() => {}
        Ok(out) => {
            let err = String::from_utf8_lossy(&out.stderr);
            let brief = err.lines().take(2).collect::<Vec<_>>().join(" | ");
            return fail(format!("repo compile failed: {brief}"));
        }
        Err(e) => return fail(format!("repo compile error: {e}")),
    }
    let mut test = Command::new(&bin);
    test.current_dir(tmp_dir);
    match run_command_with_timeout(&mut test, Duration::from_secs(10)) {
        Ok(out) if out.status.success() => VerificationResult {
            passed: true,
            score: 1.0,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            diagnostics: "repo tests and hidden case passed".to_string(),
        },
        Ok(out) => {
            let msg = String::from_utf8_lossy(&out.stdout);
            let brief = msg.lines().filter(|l| l.contains("FAILED") || l.contains("panicked")).take(2).collect::<Vec<_>>().join(" | ");
            fail(format!("repo tests failed: {brief}"))
        }
        Err(e) => fail(format!("repo test execution failed: {e}")),
    }
}


/// Verifies a long-document answer: the two-line contract, the answer, and a verbatim quote.
pub fn verify_long_doc_sandboxed(
    response: &str,
    task: &crate::verify::long_doc::LongDocTask,
) -> VerificationResult {
    let t0 = Instant::now();
    match crate::verify::long_doc::check_long_doc(response, task) {
        Ok(()) => VerificationResult {
            passed: true,
            score: 1.0,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            diagnostics: "answer and citation verified".to_string(),
        },
        Err(e) => VerificationResult {
            passed: false,
            score: 0.0,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            diagnostics: format!("long-doc check failed: {e}"),
        },
    }
}

/// Verifies a schema task: parse the model JSON and apply every type/range/value rule.
pub fn verify_schema_sandboxed(
    response: &str,
    task: &crate::verify::schema_tasks::SchemaTask,
) -> VerificationResult {
    use crate::verify::json_value::parse;
    let t0 = Instant::now();
    let fail = |msg: String| VerificationResult {
        passed: false,
        score: 0.0,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        diagnostics: msg,
    };
    let text = response.replace("```json", "").replace("```", "");
    let (Some(open), Some(close)) = (text.find('{'), text.rfind('}')) else {
        return fail("no JSON object found".to_string());
    };
    if close <= open {
        return fail("malformed JSON object span".to_string());
    }
    let value = match parse(&text[open..=close]) {
        Ok(v) => v,
        Err(e) => return fail(format!("JSON parse failed: {e}")),
    };
    for (path, rule) in &task.checks {
        if let Err(e) = crate::verify::schema_tasks::check_rule(*rule, value.get_path(path)) {
            return fail(format!("{path}: {e}"));
        }
    }
    VerificationResult {
        passed: true,
        score: 1.0,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        diagnostics: format!("{} rules passed", task.checks.len()),
    }
}

/// Verifies model-generated Python, C++20, or structural HTML in an isolated temp directory
/// with hard subprocess timeouts (3s execution, 20s C++ compilation).
pub fn verify_polyglot_code_sandboxed(
    response: &str,
    lang: PolyglotLang,
    harness: &str,
) -> VerificationResult {
    let t0 = Instant::now();
    let fail = |msg: String| VerificationResult {
        passed: false,
        score: 0.0,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        diagnostics: msg,
    };
    let Some(code) = extract_fenced_code(response, lang) else {
        return fail("No valid code block extracted (or truncated inside <think>).".to_string());
    };
    let tmp = match TempEvalDir::create() {
        Ok(d) => d,
        Err(e) => return fail(e),
    };
    let tmp_dir = &tmp.0;

    let run_python = |script_path: &Path| -> Result<std::process::Output, String> {
        let (primary, fallback) = if cfg!(windows) {
            ("python", "python3")
        } else {
            ("python3", "python")
        };
        let mut cmd = Command::new(primary);
        cmd.arg("-I").arg(script_path).current_dir(tmp_dir);
        match run_command_with_timeout(&mut cmd, Duration::from_secs(3)) {
            Ok(out) if out.status.code() != Some(9009) => Ok(out),
            Ok(_) => {
                let mut fb = Command::new(fallback);
                fb.arg("-I").arg(script_path).current_dir(tmp_dir);
                run_command_with_timeout(&mut fb, Duration::from_secs(3))
            }
            Err(e) if !e.contains("timed out") => {
                let mut fb = Command::new(fallback);
                fb.arg("-I").arg(script_path).current_dir(tmp_dir);
                run_command_with_timeout(&mut fb, Duration::from_secs(3))
            }
            Err(e) => Err(e),
        }
    };

    match lang {
        PolyglotLang::Python => {
            let py_path = tmp_dir.join("solution.py");
            let full = format!("{code}\n\n{harness}\n");
            if let Err(e) = fs::write(&py_path, full) {
                return fail(format!("Failed writing Python source: {e}"));
            }
            match run_python(&py_path) {
                Ok(out) if out.status.success() => VerificationResult {
                    passed: true,
                    score: 1.0,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    diagnostics: "python tests passed".to_string(),
                },
                Ok(out) => {
                    let err = String::from_utf8_lossy(&out.stderr);
                    let brief = err.lines().rev().take(3).collect::<Vec<_>>().join(" | ");
                    fail(format!("python failed: {brief}"))
                }
                Err(e) => fail(format!("python execution failed: {e}")),
            }
        }
        PolyglotLang::Cpp => {
            let cpp_path = tmp_dir.join("solution.cpp");
            let bin_path = tmp_dir.join(if cfg!(windows) { "sol.exe" } else { "sol" });
            let full = format!("{code}\n\n{harness}\n");
            if let Err(e) = fs::write(&cpp_path, full) {
                return fail(format!("Failed writing C++ source: {e}"));
            }
            let compile = |compiler: &str| {
                let mut cmd = Command::new(compiler);
                cmd.arg("-std=c++20")
                    .arg("-O2")
                    .arg(&cpp_path)
                    .arg("-o")
                    .arg(&bin_path)
                    .current_dir(tmp_dir);
                run_command_with_timeout(&mut cmd, Duration::from_secs(20))
            };
            let comp_res = match compile("g++") {
                Err(e) if e.contains("No such file") || e.contains("not found") || e.contains("os error 2") => {
                    compile("clang++")
                }
                other => other,
            };
            match comp_res {
                Ok(out) if out.status.success() => {}
                Ok(out) => {
                    let err = String::from_utf8_lossy(&out.stderr);
                    let brief = err.lines().take(3).collect::<Vec<_>>().join(" | ");
                    return fail(format!("c++ compile error: {brief}"));
                }
                Err(e) => return fail(format!("c++ compiler failed: {e}")),
            }
            let mut run_cmd = Command::new(&bin_path);
            run_cmd.current_dir(tmp_dir);
            match run_command_with_timeout(&mut run_cmd, Duration::from_secs(3)) {
                Ok(out) if out.status.success() => VerificationResult {
                    passed: true,
                    score: 1.0,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    diagnostics: "c++ tests passed".to_string(),
                },
                Ok(out) => {
                    let err = String::from_utf8_lossy(&out.stderr);
                    let brief = err.lines().take(3).collect::<Vec<_>>().join(" | ");
                    fail(format!("c++ test failed: {brief}"))
                }
                Err(e) => fail(format!("c++ execution failed: {e}")),
            }
        }
        PolyglotLang::Html => {
            let html_path = tmp_dir.join("snippet.html");
            let check_path = tmp_dir.join("check_html.py");
            if let Err(e) = fs::write(&html_path, &code) {
                return fail(format!("Failed writing HTML snippet: {e}"));
            }
            let checker = format!(
                r#"from html.parser import HTMLParser
VOID = {{"area","base","br","col","embed","hr","img","input","link","meta","param","source","track","wbr"}}
CI_ATTRS = {{"type","role","method","dir"}}
class P(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
        self.stack = []
        self.balanced = True
    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        d = {{k.lower(): ("" if v is None else v) for k, v in attrs}}
        self.tags.append((t, d))
        if t not in VOID:
            self.stack.append(t)
    def handle_startendtag(self, tag, attrs):
        t = tag.lower()
        d = {{k.lower(): ("" if v is None else v) for k, v in attrs}}
        self.tags.append((t, d))
        if t not in VOID:
            self.balanced = False
    def handle_endtag(self, tag):
        t = tag.lower()
        if t in VOID:
            return
        if not self.stack or self.stack[-1] != t:
            self.balanced = False
        else:
            self.stack.pop()
p = P()
with open("snippet.html", encoding="utf-8") as f:
    p.feed(f.read())
p.close()
if p.stack:
    p.balanced = False
def assert_tag(t):
    assert any(x == t for x, _ in p.tags), f"missing <{{t}}>"
def assert_min_count(t, n):
    c = sum(1 for x, _ in p.tags if x == t)
    assert c >= n, f"expected >= {{n}} <{{t}}>, got {{c}}"
def assert_has_attr(t, a):
    assert any(x == t and a in d for x, d in p.tags), f"missing <{{t}} {{a}}>"
def assert_attr(t, a, v):
    if a in CI_ATTRS:
        assert any(x == t and d.get(a, "").lower() == v.lower() for x, d in p.tags), f"missing <{{t}} {{a}}='{{v}}'>"
    else:
        assert any(x == t and d.get(a) == v for x, d in p.tags), f"missing <{{t}} {{a}}='{{v}}'>"
def assert_balanced():
    assert p.balanced, "unbalanced HTML tags"
{harness}
"#
            );
            if let Err(e) = fs::write(&check_path, checker) {
                return fail(format!("Failed writing HTML verifier: {e}"));
            }
            match run_python(&check_path) {
                Ok(out) if out.status.success() => VerificationResult {
                    passed: true,
                    score: 1.0,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    diagnostics: "html checks passed".to_string(),
                },
                Ok(out) => {
                    let err = String::from_utf8_lossy(&out.stderr);
                    let brief = err.lines().rev().take(2).collect::<Vec<_>>().join(" | ");
                    fail(format!("html check failed: {brief}"))
                }
                Err(e) => fail(format!("html verifier failed: {e}")),
            }
        }
    }
}

/// Verifies a localized mini-repo fault-localization or multi-file Python patch in an isolated
/// RAII temp directory with a hard 3s execution timeout.
pub fn verify_mini_repo_sandboxed(response: &str, task: &MiniRepoTask) -> VerificationResult {
    let t0 = Instant::now();
    let fail = |msg: String| VerificationResult {
        passed: false,
        score: 0.0,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        diagnostics: msg,
    };
    match task.kind {
        MiniRepoKind::FaultLocalization => {
            let Some(body) = crate::eval::benchmark::strip_think_block(response) else {
                return fail("Truncated <think> block.".to_string());
            };
            let cleaned = body.trim().trim_matches('`').trim();
            let expected = task.expected_or_test.trim();
            let exact_ok = cleaned.eq_ignore_ascii_case(expected);
            // Also accept `file:Class.method` when expected is `file:method`.
            let method_ok = match (cleaned.split_once(':'), expected.split_once(':')) {
                (Some((cf, cm)), Some((ef, em))) => {
                    cf.eq_ignore_ascii_case(ef)
                        && cm
                            .rsplit_once('.')
                            .is_some_and(|(_, tail)| tail.eq_ignore_ascii_case(em))
                }
                _ => false,
            };
            if exact_ok || method_ok {
                VerificationResult {
                    passed: true,
                    score: 1.0,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    diagnostics: "fault localization exact match".to_string(),
                }
            } else {
                fail(format!(
                    "Expected '{}', got '{}'",
                    task.expected_or_test.trim(),
                    cleaned.lines().next().unwrap_or("")
                ))
            }
        }
        MiniRepoKind::MultiFilePatch => {
            let Some(patches) = parse_file_patches(response) else {
                return fail(
                    "No valid '=== FILE: <name> ===' patch block extracted.".to_string(),
                );
            };
            let tmp = match TempEvalDir::create() {
                Ok(d) => d,
                Err(e) => return fail(e),
            };
            let tmp_dir = &tmp.0;
            for (fname, content) in task.files {
                let p = tmp_dir.join(fname);
                if let Err(e) = fs::write(&p, content) {
                    return fail(format!("Failed writing repo file '{fname}': {e}"));
                }
            }
            for (fname, content) in patches {
                let p = tmp_dir.join(&fname);
                if let Some(parent) = p.parent() {
                    if let Err(e) = fs::create_dir_all(parent) {
                        return fail(format!("Failed creating dir for '{fname}': {e}"));
                    }
                }
                if let Err(e) = fs::write(&p, content) {
                    return fail(format!("Failed applying patch to '{fname}': {e}"));
                }
            }
            let test_path = tmp_dir.join("_tc_repo_test.py");
            let test_src = format!("import sys\nsys.path.insert(0, '.')\n{}", task.expected_or_test);
            if let Err(e) = fs::write(&test_path, test_src) {
                return fail(format!("Failed writing repo test: {e}"));
            }
            let (primary, fallback) = if cfg!(windows) {
                ("python", "python3")
            } else {
                ("python3", "python")
            };
            let mut cmd = Command::new(primary);
            cmd.arg("-I").arg(&test_path).current_dir(tmp_dir);
            let res = match run_command_with_timeout(&mut cmd, Duration::from_secs(3)) {
                Ok(out) if out.status.code() != Some(9009) => Ok(out),
                Ok(_) => {
                    let mut fb = Command::new(fallback);
                    fb.arg("-I").arg(&test_path).current_dir(tmp_dir);
                    run_command_with_timeout(&mut fb, Duration::from_secs(3))
                }
                Err(e) if !e.contains("timed out") => {
                    let mut fb = Command::new(fallback);
                    fb.arg("-I").arg(&test_path).current_dir(tmp_dir);
                    run_command_with_timeout(&mut fb, Duration::from_secs(3))
                }
                Err(e) => Err(e),
            };
            match res {
                Ok(out) if out.status.success() => VerificationResult {
                    passed: true,
                    score: 1.0,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    diagnostics: "mini-repo tests passed".to_string(),
                },
                Ok(out) => {
                    let err = String::from_utf8_lossy(&out.stderr);
                    let brief = err.lines().rev().take(3).collect::<Vec<_>>().join(" | ");
                    fail(format!("mini-repo test failed: {brief}"))
                }
                Err(e) => fail(format!("mini-repo execution failed: {e}")),
            }
        }
    }
}

/// Failure record for diagnostic failure-taxonomy reporting.
#[derive(Debug, Clone)]
pub struct EvalFailure {
    pub task_id: String,
    pub category: &'static str,
    pub diagnostics: String,
}

/// Atomically persists per-task `(task_id, passed)` outcomes for paired McNemar comparison.
pub fn save_eval_outcomes(path: &Path, outcomes: &[(String, bool)]) -> Result<(), String> {
    write_atomic_with_bak(path, encode_task_outcomes(outcomes).as_bytes())
}

/// Loads per-task `(task_id, passed)` outcomes from disk for paired McNemar comparison.
pub fn load_eval_outcomes(path: &Path) -> Result<Vec<(String, bool)>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("Failed reading eval outcomes '{}': {e}", path.display()))?;
    decode_task_outcomes(&text)
}

/// Atomically appends one evaluation run to an opt-in TSV audit log (`--audit-log <path>`)
/// and returns the cumulative count `K` of logged runs for `split` (for Bonferroni tracking).
#[allow(clippy::too_many_arguments)]
pub fn append_eval_audit_log(
    path: &Path,
    split: &str,
    model: &str,
    experts: &str,
    passed: usize,
    total: usize,
    canary_kl: f32,
    p_two: Option<f64>,
) -> Result<usize, String> {
    let header = "epoch_s\tsplit\tmodel\texperts\tpassed\ttotal\tcanary_kl\tp_two\n";
    let mut content = if path.exists() {
        fs::read_to_string(path)
            .map_err(|e| format!("Failed reading audit log '{}': {e}", path.display()))?
    } else {
        header.to_string()
    };
    if !content.ends_with('\n') && !content.is_empty() {
        content.push('\n');
    }
    if content.is_empty() {
        content.push_str(header);
    }
    let epoch_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let p_str = p_two.map_or_else(|| "na".to_string(), |v| format!("{v:.6}"));
    let clean = |s: &str| s.replace(['\t', '\n', '\r'], " ");
    let clean_split = clean(split);
    content.push_str(&format!(
        "{epoch_s}\t{clean_split}\t{}\t{}\t{passed}\t{total}\t{canary_kl:.6}\t{p_str}\n",
        clean(model),
        clean(experts)
    ));
    write_atomic_with_bak(path, content.as_bytes())?;
    let split_count = content
        .lines()
        .skip(1)
        .filter(|line| line.split('\t').nth(1) == Some(clean_split.as_str()))
        .count();
    Ok(split_count)
}

#[cfg(feature = "rocm")]
pub mod rocm_eval {
    use std::path::Path;
    use std::time::Instant;

    use crate::backend_rocm::{
        DeviceBuf, GpuBatchedLayerKvCache, GpuDecodeGraph, GpuLayerKvCache, GpuResidentModel,
        GpuWorkspace, RocmBackend,
    };
    use crate::engine::self_improve::kl_divergence_logits;
    use crate::eval::benchmark::{
        anvil_tasks_for_split, context_tasks_for_split, math_puzzles_for_split,
        parse_external_suite_jsonl, perturbation_pairs_for_split, reasoning_puzzles_for_split,
        strip_think_block, verify_math_response, EvalScorecard, EvalSplit, ExternalTaskKind,
        CANARY_PROMPTS,
    };
    use crate::model::tokenizer::{format_smollm3_chat, format_smollm3_multiturn_chat, BpeTokenizer};
    use crate::shell::gpu_train::restore_experts;
    use crate::shell::model_loader::{load_gpu_resident, load_tokenizer_from_dir, GpuQuantMode};
    use crate::verify::mini_repo::mini_repo_tasks_for_split;
    use crate::verify::polyglot_code::{polyglot_tasks_for_split, PolyglotLang};
    use crate::verify::rust_code::rust_tasks_for_split;

    use super::{
        verify_long_doc_sandboxed, verify_mini_repo_sandboxed, verify_polyglot_code_sandboxed,
        verify_refactor_sandboxed, verify_schema_sandboxed,
        verify_repo_patch_sandboxed, verify_rust_code_sandboxed, verify_test_author_sandboxed,
        EvalFailure,
    };

    #[derive(Debug, Clone)]
    pub struct EvalOptions {
        pub quant: GpuQuantMode,
        pub experts_path: Option<std::path::PathBuf>,
        pub suite_path: Option<std::path::PathBuf>,
        pub split: EvalSplit,
        pub think: bool,
        pub math_count: usize,
        /// Benchmark-v2 natural-language math tasks (separate ids nlm-*, exact integers).
        pub nl_math_count: usize,
        /// Benchmark-v2 multi-file refactor tasks (refac-* ids, patch + tests).
        pub refactor_count: usize,
        /// Benchmark-v2 test-authoring tasks (tsta-* ids, mutation kill score).
        pub test_author_count: usize,
        /// Benchmark-v2 repo-patch tasks (repo-* ids, vendored crate + unified diff).
        pub repo_patch_count: usize,
        /// Benchmark-v2 long-document tasks (doc-* ids, answer + citation span).
        pub long_doc_count: usize,
        /// Benchmark-v2 schema tasks (schema-* ids, parsed JSON + rule checks).
        pub schema_count: usize,
        pub reasoning_count: usize,
        pub pair_count: usize,
        pub code_count: usize,
        pub polyglot_count: usize,
        pub repo_count: usize,
        pub repo_proc_count: usize,
        pub context_count: usize,
        pub anvil_count: usize,
        pub repair_turns: usize,
        pub max_anvil_prompt_chars: Option<usize>,
        pub max_tokens: usize,
        /// When `true` (used inside `self-improve`), skips the standalone 144-tok HIP Graph
        /// throughput probe and redundant 6-prompt Wave-0 canary KL recomputation.
        pub skip_probes: bool,
    }

    struct EvalGpuCtx<'a> {
        model: &'a mut GpuResidentModel,
        gpu: &'a RocmBackend,
        tok: &'a BpeTokenizer,
        caches: &'a mut [GpuLayerKvCache],
        ws: &'a mut GpuWorkspace,
        graph: &'a mut Option<GpuDecodeGraph>,
        eos: u32,
    }

    impl EvalGpuCtx<'_> {
        /// Pure M=1 Static HIP Graph decode (no PLD) used for the canonical throughput probe.
        fn generate_no_pld(
            &mut self,
            prompt_text: &str,
            max_tokens: usize,
        ) -> Result<(String, usize, f64), String> {
            let prompt_ids = self.tok.encode(prompt_text);
            if prompt_ids.is_empty() {
                return Err("Empty eval prompt.".to_string());
            }
            // Chunk long prompts (e.g. 16K-token needle-in-a-haystack) in 512-token blocks
            // so GpuWorkspace stays compact while exercising the full KV cache.
            let mut prefill_pos = 0usize;
            let mut next_id = 0u32;
            for chunk in prompt_ids.chunks(512) {
                next_id = self.model.forward_step_gpu_argmax(
                    self.gpu,
                    chunk,
                    prefill_pos,
                    self.caches,
                    self.ws,
                )?;
                prefill_pos += chunk.len();
            }
            let need_recapture = self.model.can_graph_decode()
                && self
                    .graph
                    .as_ref()
                    .is_none_or(|g| !g.matches_model(self.ws, self.caches, self.model));
            if need_recapture {
                *self.graph = self
                    .model
                    .capture_decode_graph(self.gpu, self.caches, self.ws)
                    .ok();
            }
            let mut generated = Vec::with_capacity(max_tokens);
            let mut next = next_id;
            let mut pos = prompt_ids.len();
            let t0 = Instant::now();
            for step in 0..max_tokens {
                if next == self.eos {
                    break;
                }
                generated.push(next);
                if step + 1 < max_tokens {
                    next = match self.graph.as_ref() {
                        Some(g) if g.matches_model(self.ws, self.caches, self.model) => self
                            .model
                            .forward_decode_graphed(next, pos, self.caches, self.ws, g)?,
                        _ => self.model.forward_step_gpu_argmax(
                            self.gpu,
                            &[next],
                            pos,
                            self.caches,
                            self.ws,
                        )?,
                    };
                    pos += 1;
                }
            }
            let secs = t0.elapsed().as_secs_f64().max(1e-6);
            let text = self.tok.decode(&generated, true);
            Ok((text, generated.len(), secs))
        }

        /// Bit-exact greedy decode accelerated with Static HIP Graph + PLD (`gamma=4`).
        fn generate(
            &mut self,
            prompt_text: &str,
            max_tokens: usize,
        ) -> Result<(String, usize, f64), String> {
            use crate::backend_rocm::GpuGreedySpecBackend;
            use crate::engine::spec_decode::run_greedy_speculative_streaming;

            let prompt_ids = self.tok.encode(prompt_text);
            if prompt_ids.is_empty() {
                return Err("Empty eval prompt.".to_string());
            }
            // Chunk long prompts (e.g. 16K-token needle-in-a-haystack) in 512-token blocks
            // so GpuWorkspace stays compact while exercising the full KV cache.
            let mut prefill_pos = 0usize;
            let mut next_id = 0u32;
            for chunk in prompt_ids.chunks(512) {
                next_id = self.model.forward_step_gpu_argmax(
                    self.gpu,
                    chunk,
                    prefill_pos,
                    self.caches,
                    self.ws,
                )?;
                prefill_pos += chunk.len();
            }
            let need_recapture = self.model.can_graph_decode()
                && self
                    .graph
                    .as_ref()
                    .is_none_or(|g| !g.matches_model(self.ws, self.caches, self.model));
            if need_recapture {
                *self.graph = self
                    .model
                    .capture_decode_graph(self.gpu, self.caches, self.ws)
                    .ok();
            }
            let t0 = Instant::now();
            let mut spec_backend = GpuGreedySpecBackend {
                model: self.model,
                gpu: self.gpu,
                caches: self.caches,
                ws: self.ws,
                decode_graph: self.graph.as_ref(),
            };
            let spec = run_greedy_speculative_streaming(
                &mut spec_backend,
                &prompt_ids,
                next_id,
                prompt_ids.len(),
                max_tokens,
                4,
                self.eos,
                |_| {},
            )?;
            let secs = t0.elapsed().as_secs_f64().max(1e-6);
            let text = self.tok.decode(&spec.tokens, true);
            Ok((text, spec.tokens.len(), secs))
        }

        /// Batched greedy decode for up to `B = 8` independent prompts sharing ONE Q4 weight pass
        /// per decode step (~4x-6x faster aggregate throughput on memory-bandwidth-bound Q4 models).
        /// Falls back automatically to `self.generate` for any prompt exceeding `batched_caches[0].max_seq`.
        fn generate_batch(
            &mut self,
            prompts: &[String],
            max_tokens: usize,
            batched_caches: &[GpuBatchedLayerKvCache],
            d_batch_pos: &DeviceBuf,
        ) -> Result<Vec<(String, usize, f64)>, String> {
            let mut results = vec![(String::new(), 0usize, 0.0f64); prompts.len()];
            if prompts.is_empty() || max_tokens == 0 {
                return Ok(results);
            }
            let b_cap = batched_caches.first().map_or(0, |c| c.batch_size);
            let b_max_seq = batched_caches.first().map_or(0, |c| c.max_seq);

            // Split into short prompts (batched B=8) and ultra-long prompts (fallback sequential).
            let mut short_indices: Vec<(usize, Vec<u32>)> = Vec::new();
            for (idx, p) in prompts.iter().enumerate() {
                let ids = self.tok.encode(p);
                if b_cap >= 2 && !ids.is_empty() && ids.len() + max_tokens + 2 <= b_max_seq {
                    short_indices.push((idx, ids));
                } else {
                    results[idx] = self.generate(p, max_tokens)?;
                }
            }

            for chunk in short_indices.chunks(b_cap.max(1)) {
                if chunk.len() == 1 {
                    let (idx, _) = &chunk[0];
                    results[*idx] = self.generate(&prompts[*idx], max_tokens)?;
                    continue;
                }
                let b = chunk.len();
                let mut cur_toks = vec![0u32; b];
                let mut positions = vec![0i32; b];
                let mut active = vec![true; b];
                let mut generated: Vec<Vec<u32>> =
                    (0..b).map(|_| Vec::with_capacity(max_tokens)).collect();

                // 1. Prefill each prompt in the batch and copy its KV cache into batch slot `s`.
                let t_pre = Instant::now();
                for (s, (_, prompt_ids)) in chunk.iter().enumerate() {
                    let mut prefill_pos = 0usize;
                    let mut first_id = 0u32;
                    for pchunk in prompt_ids.chunks(512) {
                        first_id = self.model.forward_step_gpu_argmax(
                            self.gpu,
                            pchunk,
                            prefill_pos,
                            self.caches,
                            self.ws,
                        )?;
                        prefill_pos += pchunk.len();
                    }
                    for (bc, sc) in batched_caches.iter().zip(self.caches.iter()) {
                        bc.copy_slot_from(s, sc, prompt_ids.len())?;
                    }
                    cur_toks[s] = first_id;
                    positions[s] = prompt_ids.len() as i32;
                }

                let pre_secs = t_pre.elapsed().as_secs_f64();
                // 2. Active-compacted batched decode loop: drops finished slots immediately so
                //    1 rambling prompt never forces 31 finished slots through Q4 GEMM!
                let d_slot_ids = DeviceBuf::alloc_bytes(b * std::mem::size_of::<i32>())?;
                let mut comp_toks = Vec::with_capacity(b);
                let mut comp_pos = Vec::with_capacity(b);
                let mut comp_slots = Vec::with_capacity(b);
                let t0 = Instant::now();
                let mut decode_steps = 0usize;
                for step in 0..max_tokens {
                    comp_toks.clear();
                    comp_pos.clear();
                    comp_slots.clear();
                    for s in 0..b {
                        if !active[s] {
                            continue;
                        }
                        if cur_toks[s] == self.eos {
                            active[s] = false;
                            positions[s] = -1;
                        } else {
                            generated[s].push(cur_toks[s]);
                            comp_toks.push(cur_toks[s]);
                            comp_pos.push(positions[s]);
                            comp_slots.push(s as i32);
                        }
                    }
                    if comp_toks.is_empty() || step + 1 >= max_tokens {
                        break;
                    }
                    let next_ids = self.model.forward_batched_decode_argmax_slots_gpu(
                        self.gpu,
                        &comp_toks,
                        &comp_pos,
                        Some(&comp_slots),
                        batched_caches,
                        d_batch_pos,
                        Some(&d_slot_ids),
                        self.ws,
                    )?;
                    decode_steps += 1;
                    for (ci, &slot_i32) in comp_slots.iter().enumerate() {
                        let s = slot_i32 as usize;
                        cur_toks[s] = next_ids[ci];
                        positions[s] += 1;
                    }
                }
                let dec_secs = t0.elapsed().as_secs_f64();
                eprintln!(
                    "[eval-batch] b={b} prefill={pre_secs:.2}s decode={dec_secs:.2}s steps={decode_steps}"
                );
                let per_item_secs = if decode_steps > 0 {
                    dec_secs.max(1e-6) / (b as f64)
                } else {
                    0.0
                };
                for (s, (orig_idx, _)) in chunk.iter().enumerate() {
                    let text = self.tok.decode(&generated[s], true);
                    let counted_toks = if decode_steps > 0 { generated[s].len() } else { 0 };
                    results[*orig_idx] = (text, counted_toks, per_item_secs);
                }
            }
            Ok(results)
        }
    }

    /// Complete output of one live GPU evaluation run.
    #[derive(Debug, Clone)]
    pub struct EvalRunOutput {
        pub scorecard: EvalScorecard,
        pub outcomes: Vec<(String, bool)>,
        pub failures: Vec<EvalFailure>,
        pub repair_passed: usize,
        pub repair_total: usize,
    }

    /// Runs the full held-out evaluation suite on live ROCm hardware and returns scorecard, per-task outcomes, and failures.
    pub fn run_gpu_eval(
        model_dir: &Path,
        opts: &EvalOptions,
    ) -> Result<EvalRunOutput, String> {
        let tok = load_tokenizer_from_dir(model_dir)?;
        let gpu = RocmBackend::new()?;
        let mut model = load_gpu_resident(model_dir, 16, 1, None, opts.quant)?;
        if let Some(exp_path) = opts.experts_path.as_deref() {
            let _ = restore_experts(&mut model, exp_path)?;
        }
        run_gpu_eval_on_loaded(&mut model, &gpu, &tok, opts)
    }

    /// Runs the held-out evaluation suite against an already-loaded VRAM model without reloading weights.
    pub fn run_gpu_eval_on_loaded(
        model: &mut GpuResidentModel,
        gpu: &RocmBackend,
        tok: &BpeTokenizer,
        opts: &EvalOptions,
    ) -> Result<EvalRunOutput, String> {
        let active_experts = model.has_any_nonzero_experts();
        let anvil_tasks: Vec<_> = anvil_tasks_for_split(opts.split)
            .into_iter()
            .filter(|t| {
                opts.max_anvil_prompt_chars
                    .is_none_or(|cap| t.prompt.chars().count() <= cap)
            })
            .take(opts.anvil_count)
            .collect();
        let anvil_ids: std::collections::HashSet<&str> =
            anvil_tasks.iter().map(|t| t.id.as_str()).collect();
        let external_tasks = if let Some(sp) = opts.suite_path.as_deref() {
            let text = std::fs::read_to_string(sp)
                .map_err(|e| format!("Failed reading external suite '{}': {e}", sp.display()))?;
            parse_external_suite_jsonl(&text)?
                .into_iter()
                .filter(|t| !anvil_ids.contains(t.id.as_str()))
                .collect()
        } else {
            Vec::new()
        };
        let max_ext_prompt = anvil_tasks
            .iter()
            .chain(external_tasks.iter())
            .map(|t| tok.encode(&format_smollm3_chat(None, &t.prompt, opts.think)).len())
            .max()
            .unwrap_or(0);
        let repair_floor = if opts.repair_turns > 0 {
            opts.max_tokens.saturating_mul(2).saturating_add(640)
        } else {
            1024
        };
        // Long std prompts (vendored repo patches can be ~1.7k tokens) must fit the exact
        // sequential cache, otherwise the batch fallback truncates the prompt.
        let max_std_prompt = crate::verify::refactor_tasks::refactor_tasks()
            .into_iter()
            .take(opts.refactor_count)
            .map(|t| t.prompt())
            .chain(
                crate::verify::test_author::test_author_tasks()
                    .into_iter()
                    .take(opts.test_author_count)
                    .map(|t| t.prompt()),
            )
            .chain(
                crate::verify::repo_patch_tasks::repo_patch_tasks()
                    .into_iter()
                    .take(opts.repo_patch_count)
                    .map(|t| t.prompt()),
            )
            .map(|p| tok.encode(&format_smollm3_chat(None, &p, opts.think)).len())
            .max()
            .unwrap_or(0);
        let max_seq = (max_ext_prompt + opts.max_tokens + 64)
            .max(max_std_prompt + opts.max_tokens + 64)
            .max(opts.max_tokens + 512)
            .max(repair_floor);
        gpu.release_scratch();
        let mut caches = model.new_gpu_kv_caches(max_seq)?;
        let mut ws = GpuWorkspace::allocate(&model.config, 512)?;
        let nlmath = crate::verify::nl_math::nl_math_tasks(
            opts.nl_math_count,
            match opts.split {
                EvalSplit::Train => 50_000,
                EvalSplit::Validation => 60_000,
                EvalSplit::LockedTest => 70_000,
                EvalSplit::AllHeldOut => 60_000,
            },
        );
        let refactor_tasks: Vec<_> = crate::verify::refactor_tasks::refactor_tasks()
            .into_iter()
            .take(opts.refactor_count)
            .collect();
        let test_author_tasks: Vec<_> = crate::verify::test_author::test_author_tasks()
            .into_iter()
            .take(opts.test_author_count)
            .collect();
        let refactor_prompts: Vec<String> =
            refactor_tasks.iter().map(|t| t.prompt()).collect();
        let test_author_prompts: Vec<String> =
            test_author_tasks.iter().map(|t| t.prompt()).collect();
        let repo_patch_tasks: Vec<_> = crate::verify::repo_patch_tasks::repo_patch_tasks()
            .into_iter()
            .take(opts.repo_patch_count)
            .collect();
        let repo_patch_prompts: Vec<String> =
            repo_patch_tasks.iter().map(|t| t.prompt()).collect();
        let long_doc_tasks: Vec<_> = crate::verify::long_doc::long_doc_tasks()
            .into_iter()
            .take(opts.long_doc_count)
            .collect();
        let long_doc_prompts: Vec<String> = long_doc_tasks
            .iter()
            .map(crate::verify::long_doc::long_doc_prompt)
            .collect();
        let schema_tasks: Vec<_> = crate::verify::schema_tasks::schema_tasks()
            .into_iter()
            .take(opts.schema_count)
            .collect();
        let schema_prompts: Vec<String> = schema_tasks.iter().map(|t| t.prompt()).collect();
        let std_pool_len = opts
            .math_count
            .saturating_add(opts.reasoning_count)
            .saturating_add(opts.pair_count.saturating_mul(2))
            .saturating_add(opts.code_count)
            .saturating_add(opts.polyglot_count)
            .saturating_add(opts.repo_count)
            .saturating_add(opts.repo_proc_count)
            .saturating_add(nlmath.len())
            .saturating_add(refactor_tasks.len())
            .saturating_add(test_author_tasks.len())
            .saturating_add(repo_patch_tasks.len())
            .saturating_add(long_doc_tasks.len())
            .saturating_add(schema_tasks.len());
        let short_pool_len = opts.context_count.saturating_add(anvil_tasks.len());
        let mut puzzles = math_puzzles_for_split(opts.split, opts.math_count);
        if opts.reasoning_count > 0 {
            puzzles.extend(reasoning_puzzles_for_split(opts.split, 0, opts.reasoning_count));
        }
        let pairs = perturbation_pairs_for_split(opts.split, opts.pair_count);
        let rust_tasks: Vec<_> = rust_tasks_for_split(opts.split)
            .into_iter()
            .take(opts.code_count)
            .collect();
        let polyglot_tasks: Vec<_> = polyglot_tasks_for_split(opts.split)
            .into_iter()
            .take(opts.polyglot_count)
            .collect();
        let mut repo_tasks: Vec<_> = mini_repo_tasks_for_split(opts.split)
            .into_iter()
            .take(opts.repo_count)
            .collect();
        if opts.repo_proc_count > 0 {
            repo_tasks.extend(
                crate::verify::repo_proc::procedural_repo_tasks(0, opts.repo_proc_count)
                    .into_iter()
                    .map(|task| task.into_static()),
            );
        }
        let context_tasks = context_tasks_for_split(opts.split, opts.context_count);

        // External suites are their own pool: without counting them, an external-only run would
        // fall back to sequential decode (max_batch = 0) and take minutes per model.
        let max_batch = std_pool_len
            .max(short_pool_len)
            .max(external_tasks.len())
            .min(32);
        let max_batchable_prompt = puzzles
            .iter()
            .map(|p| p.task.prompt.as_str())
            .chain(
                pairs
                    .iter()
                    .flat_map(|(a, b)| [a.task.prompt.as_str(), b.task.prompt.as_str()]),
            )
            .chain(rust_tasks.iter().map(|t| t.prompt))
            .chain(polyglot_tasks.iter().map(|t| t.prompt))
            .chain(repo_tasks.iter().map(|t| t.prompt))
            .chain(context_tasks.iter().map(|t| t.prompt.as_str()))
            .chain(anvil_tasks.iter().map(|t| t.prompt.as_str()))
            .chain(nlmath.iter().map(|t| t.prompt.as_str()))
            .chain(refactor_prompts.iter().map(|p| p.as_str()))
            .chain(test_author_prompts.iter().map(|p| p.as_str()))
            .chain(repo_patch_prompts.iter().map(|p| p.as_str()))
            .chain(long_doc_prompts.iter().map(|p| p.as_str()))
            .chain(schema_prompts.iter().map(|p| p.as_str()))
            .map(|p| tok.encode(&format_smollm3_chat(None, p, opts.think)).len())
            .filter(|&len| len + opts.max_tokens + 16 <= 1536)
            .max()
            .unwrap_or(256);
        // Size the batched KV cache for the *common short pool*, not the longest prompt in the
        // suite. Measured Validation prompt+generation lengths are p50=374, p90=706 and ~95% of
        // tasks stay within `max_tokens + 768`; sizing every slot for a 1514-token outlier halves
        // the batch (per-slot KV scales linearly with sequence length). Longer prompts already fall
        // back to exact sequential decode in `generate_batch`, so outcomes are unchanged while the
        // batch grows (b=23 -> 32 at 5.4 GiB free on a 16 GiB RX 9060 XT).
        let batched_ceiling = crate::eval::profile::batched_seq_ceiling(opts.max_tokens);
        let batched_floor = opts.max_tokens.saturating_add(32);
        let batched_max_seq = (max_batchable_prompt + opts.max_tokens + 16)
            .clamp(batched_floor, batched_ceiling);
        let per_slot_bytes = model
            .config
            .num_hidden_layers
            .checked_mul(2)
            .and_then(|v| v.checked_mul(batched_max_seq))
            .and_then(|v| v.checked_mul(model.config.num_key_value_heads))
            .and_then(|v| v.checked_mul(model.config.head_dim))
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .unwrap_or(usize::MAX);
        let headroom_bytes: usize = 384 * 1024 * 1024;
        let free_vram = crate::backend_rocm::rocm_device_info()
            .map_or(0, |info| info.free_vram_bytes);
        let fit_batch = free_vram
            .saturating_sub(headroom_bytes)
            .checked_div(per_slot_bytes)
            .unwrap_or(0)
            .min(max_batch);
        // Retry at smaller widths instead of dropping straight to sequential decode: a failed
        // allocation at the theoretical fit (fragmentation, desktop pressure) would otherwise
        // make an external-only benchmark run ~5-10x slower with no batching at all.
        let mut batched_caches = Vec::new();
        if opts.max_tokens + 2 < batched_max_seq {
            let mut width = fit_batch;
            while width >= 2 {
                match model.new_gpu_batched_kv_caches(width, batched_max_seq) {
                    Ok(caches) => {
                        batched_caches = caches;
                        break;
                    }
                    Err(_) => {
                        eprintln!("batched kv cache alloc failed at width {}; halving", width);
                        width /= 2;
                    }
                }
            }
        }
        let d_batch_pos =
            DeviceBuf::alloc_bytes(batched_caches.first().map_or(1, |c| c.batch_size) * std::mem::size_of::<i32>())?;
        let mut graph: Option<GpuDecodeGraph> = None;
        let eos = tok
            .token_to_id("<|im_end|>")
            .unwrap_or(model.config.eos_token_id);

        let mut total_toks = 0usize;
        let mut total_secs = 0.0f64;
        let mut truncated_thoughts = 0usize;
        let mut failures = Vec::new();
        let mut outcomes: Vec<(String, bool)> = Vec::new();
        let mut repair_passed = 0usize;
        let mut repair_total = 0usize;
        let mut math_passed = 0usize;
        let mut math_total = puzzles.len();
        let mut pair_passed = 0usize;
        let mut code_passed = 0usize;
        let mut code_total = rust_tasks.len() + polyglot_tasks.len();
        let mut anvil_passed = 0usize;
        let anvil_total = anvil_tasks.len();

        let pure_no_pld_tok_per_sec = {
            let mut ctx = EvalGpuCtx {
                model,
                gpu,
                tok,
                caches: &mut caches,
                ws: &mut ws,
                graph: &mut graph,
                eos,
            };

            // 1. Warmup + pure 128-token --no-pld Static HIP Graph throughput probe.
            let pure_tps = if opts.skip_probes {
                0.0
            } else {
                let probe_prompt = format_smollm3_chat(
                    None,
                    "Explain Rust ownership, borrowing, and lifetimes in three concise sentences.",
                    false,
                );
                let _ = ctx.generate_no_pld(&probe_prompt, 16)?;
                // Median of three 128-token probes so a single clock/thermal spike cannot
                // trip or hide the promotion speed floor.
                let mut samples = Vec::with_capacity(3);
                for _ in 0..3 {
                    let (_, probe_toks, probe_secs) = ctx.generate_no_pld(&probe_prompt, 128)?;
                    if probe_secs > 0.0 {
                        samples.push(probe_toks as f64 / probe_secs);
                    }
                }
                samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                samples.get(samples.len() / 2).copied().unwrap_or(0.0)
            };

            // 2-4a1c. Mega-batch ALL standard-budget prompts (math + pairs + rust + polyglot + mini-repo)
            //         into one active-compacted B<=32 decode pass so no small category underfills the GPU!
            let n_math = puzzles.len();
            let n_pair_prompts = pairs.len() * 2;
            let n_rust = rust_tasks.len();
            let n_poly = polyglot_tasks.len();
            let n_repo = repo_tasks.len();
            let mut std_prompts =
                Vec::with_capacity(
                    n_math
                        + n_pair_prompts
                        + n_rust
                        + n_poly
                        + n_repo
                        + nlmath.len()
                        + refactor_tasks.len()
                        + test_author_tasks.len()
                        + repo_patch_tasks.len()
                        + long_doc_tasks.len()
                        + schema_tasks.len(),
                );
            for p in &puzzles {
                std_prompts.push(format_smollm3_chat(None, &p.task.prompt, opts.think));
            }
            for task in &nlmath {
                std_prompts.push(format_smollm3_chat(None, &task.prompt, opts.think));
            }
            for prompt in &refactor_prompts {
                std_prompts.push(format_smollm3_chat(None, prompt, opts.think));
            }
            for prompt in &test_author_prompts {
                std_prompts.push(format_smollm3_chat(None, prompt, opts.think));
            }
            for prompt in &repo_patch_prompts {
                std_prompts.push(format_smollm3_chat(None, prompt, opts.think));
            }
            for prompt in &long_doc_prompts {
                std_prompts.push(format_smollm3_chat(None, prompt, opts.think));
            }
            for prompt in &schema_prompts {
                std_prompts.push(format_smollm3_chat(None, prompt, opts.think));
            }
            for (a, b) in &pairs {
                std_prompts.push(format_smollm3_chat(None, &a.task.prompt, opts.think));
                std_prompts.push(format_smollm3_chat(None, &b.task.prompt, opts.think));
            }
            for t in &rust_tasks {
                std_prompts.push(format_smollm3_chat(None, t.prompt, opts.think));
            }
            for t in &polyglot_tasks {
                std_prompts.push(format_smollm3_chat(None, t.prompt, opts.think));
            }
            for t in &repo_tasks {
                std_prompts.push(format_smollm3_chat(None, t.prompt, opts.think));
            }
            let mut std_res = ctx
                .generate_batch(&std_prompts, opts.max_tokens, &batched_caches, &d_batch_pos)?
                .into_iter();

            // 2. Verify held-out procedural math & reasoning puzzles.
            let math_res: Vec<_> = std_res.by_ref().take(n_math).collect();
            for (p, (resp, n, s)) in puzzles.iter().zip(math_res) {
                total_toks += n;
                total_secs += s;
                if strip_think_block(&resp).is_none() {
                    truncated_thoughts += 1;
                }
                let ver = verify_math_response(&resp, p.exact_answer);
                outcomes.push((p.task.id.clone(), ver.passed));
                if ver.passed {
                    math_passed += 1;
                } else {
                    failures.push(EvalFailure {
                        task_id: p.task.id.clone(),
                        category: "math",
                        diagnostics: ver.diagnostics,
                    });
                }
            }

            // 2b. Verify benchmark-v2 natural-language math (exact final integer).
            let nl_res: Vec<_> = std_res.by_ref().take(nlmath.len()).collect();
            for (task, (resp, n, s)) in nlmath.iter().zip(nl_res) {
                total_toks += n;
                total_secs += s;
                if strip_think_block(&resp).is_none() {
                    truncated_thoughts += 1;
                }
                let ver = verify_math_response(&resp, task.expected);
                outcomes.push((task.id.clone(), ver.passed));
                if !ver.passed {
                    failures.push(EvalFailure {
                        task_id: task.id.clone(),
                        category: "nl_math",
                        diagnostics: ver.diagnostics,
                    });
                }
            }

            // 2c. Benchmark-v2 refactor tasks (patch + compile + tests).
            let refactor_res: Vec<_> = std_res.by_ref().take(refactor_tasks.len()).collect();
            for (task, (resp, n, s)) in refactor_tasks.iter().zip(refactor_res) {
                total_toks += n;
                total_secs += s;
                let ver = verify_refactor_sandboxed(&resp, task);
                outcomes.push((task.id.clone(), ver.passed));
                if !ver.passed {
                    failures.push(EvalFailure {
                        task_id: task.id.clone(),
                        category: "refactor",
                        diagnostics: ver.diagnostics,
                    });
                }
            }

            // 2d. Benchmark-v2 test-authoring tasks (mutation kill score).
            let tsta_res: Vec<_> = std_res.by_ref().take(test_author_tasks.len()).collect();
            for (task, (resp, n, s)) in test_author_tasks.iter().zip(tsta_res) {
                total_toks += n;
                total_secs += s;
                let ver = verify_test_author_sandboxed(&resp, &task.source, &task.mutants);
                outcomes.push((task.id.clone(), ver.passed));
                if !ver.passed {
                    failures.push(EvalFailure {
                        task_id: task.id.clone(),
                        category: "test_author",
                        diagnostics: ver.diagnostics,
                    });
                }
            }

            // 2e. Benchmark-v2 repo-patch tasks (vendored crate, unified diff, hidden test).
            let repo_res: Vec<_> = std_res.by_ref().take(repo_patch_tasks.len()).collect();
            for (task, (resp, n, s)) in repo_patch_tasks.iter().zip(repo_res) {
                total_toks += n;
                total_secs += s;
                let dist = crate::verify::repo_patch_tasks::localization_distance(&resp, task);
                let suffix = task.id.trim_start_matches("patch-").to_string();
                outcomes.push((format!("loc-{suffix}"), dist == Some(0)));
                outcomes.push((
                    format!("locnear-{suffix}"),
                    matches!(dist, Some(d) if d > 0 && d <= crate::verify::repo_patch_tasks::NEAR_LINES),
                ));
                outcomes.push((
                    format!("locband-{suffix}"),
                    matches!(dist, Some(d) if d > crate::verify::repo_patch_tasks::NEAR_LINES && d <= crate::verify::repo_patch_tasks::BAND_LINES),
                ));
                outcomes.push((
                    format!("locfunc-{suffix}"),
                    crate::verify::repo_patch_tasks::same_function(&resp, task),
                ));
                let ver = verify_repo_patch_sandboxed(&resp, task);
                outcomes.push((task.id.clone(), ver.passed));
                if !ver.passed {
                    failures.push(EvalFailure {
                        task_id: task.id.clone(),
                        category: "repo_patch",
                        diagnostics: ver.diagnostics,
                    });
                }
            }

            // 2f. Benchmark-v2 long-document answers (answer + verbatim citation).
            let doc_res: Vec<_> = std_res.by_ref().take(long_doc_tasks.len()).collect();
            for (task, (resp, n, s)) in long_doc_tasks.iter().zip(doc_res) {
                total_toks += n;
                total_secs += s;
                let ver = verify_long_doc_sandboxed(&resp, task);
                outcomes.push((task.id.to_string(), ver.passed));
                if !ver.passed {
                    failures.push(EvalFailure {
                        task_id: task.id.to_string(),
                        category: "long_doc",
                        diagnostics: ver.diagnostics,
                    });
                }
            }

            // 2g. Benchmark-v2 schema tasks (parsed JSON + rule checks).
            let schema_res: Vec<_> = std_res.by_ref().take(schema_tasks.len()).collect();
            for (task, (resp, n, s)) in schema_tasks.iter().zip(schema_res) {
                total_toks += n;
                total_secs += s;
                let ver = verify_schema_sandboxed(&resp, task);
                outcomes.push((task.id.clone(), ver.passed));
                if !ver.passed {
                    failures.push(EvalFailure {
                        task_id: task.id.clone(),
                        category: "schema",
                        diagnostics: ver.diagnostics,
                    });
                }
            }

            // 3. Verify held-out counterfactual boundary pairs.
            let pair_res: Vec<_> = std_res.by_ref().take(n_pair_prompts).collect();
            for ((a, b), pair_chunk) in pairs.iter().zip(pair_res.as_chunks::<2>().0) {
                let (ref ra, na, sa) = pair_chunk[0];
                let (ref rb, nb, sb) = pair_chunk[1];
                total_toks += na + nb;
                total_secs += sa + sb;
                if strip_think_block(ra).is_none() {
                    truncated_thoughts += 1;
                }
                if strip_think_block(rb).is_none() {
                    truncated_thoughts += 1;
                }
                let va = verify_math_response(ra, a.exact_answer);
                let vb = verify_math_response(rb, b.exact_answer);
                let pair_id = format!("pair:{}+{}", a.task.id, b.task.id);
                let both_ok = va.passed && vb.passed;
                outcomes.push((pair_id, both_ok));
                if both_ok {
                    pair_passed += 1;
                } else {
                    failures.push(EvalFailure {
                        task_id: format!("{}+{}", a.task.id, b.task.id),
                        category: "pair",
                        diagnostics: format!("a: {} | b: {}", va.diagnostics, vb.diagnostics),
                    });
                }
            }

            // 4. Overlap ALL CPU code verifiers (Rust + Polyglot + Mini-Repo) in a background thread
            //    WHILE the GPU immediately decodes `short_prompts` (context + Anvil) — zero GPU idle gap!
            let rust_res: Vec<_> = std_res.by_ref().take(n_rust).collect();
            let poly_res: Vec<_> = std_res.by_ref().take(n_poly).collect();
            let repo_res: Vec<_> = std_res.by_ref().take(n_repo).collect();

            let mut rust_pending = Vec::with_capacity(rust_tasks.len());
            for (task, (resp, n, s)) in rust_tasks.iter().zip(rust_res) {
                total_toks += n;
                total_secs += s;
                if strip_think_block(&resp).is_none() {
                    truncated_thoughts += 1;
                }
                rust_pending.push((task.id.to_string(), task.test_harness, resp));
            }
            let mut poly_pending = Vec::with_capacity(polyglot_tasks.len());
            for (idx, (task, (resp, n, s))) in polyglot_tasks.iter().zip(poly_res).enumerate() {
                total_toks += n;
                total_secs += s;
                if strip_think_block(&resp).is_none() {
                    truncated_thoughts += 1;
                }
                poly_pending.push((idx, task.id.to_string(), task.lang, task.test_harness, resp));
            }
            let mut repo_pending = Vec::with_capacity(repo_tasks.len());
            for (task, (resp, n, s)) in repo_tasks.iter().zip(repo_res) {
                total_toks += n;
                total_secs += s;
                if strip_think_block(&resp).is_none() {
                    truncated_thoughts += 1;
                }
                repo_pending.push((task.clone(), resp));
            }

            struct BgVerifyOut {
                outcomes: Vec<(String, bool)>,
                failures: Vec<EvalFailure>,
                code_passed: usize,
                poly_failed: Vec<(usize, String, String)>,
            }
            let repair_enabled = opts.repair_turns > 0;
            let verify_bg = std::thread::spawn(move || -> Result<BgVerifyOut, String> {
                use crate::types::VerificationResult;
                use crate::verify::mini_repo::MiniRepoTask;
                use crate::verify::polyglot_code::PolyglotLang;
                enum BgVerifyJob {
                    Rust {
                        task_id: String,
                        harness: &'static str,
                        resp: String,
                    },
                    Poly {
                        idx: usize,
                        task_id: String,
                        lang: PolyglotLang,
                        harness: &'static str,
                        resp: String,
                    },
                    Repo {
                        task: MiniRepoTask,
                        resp: String,
                    },
                }
                enum BgVerifyItem {
                    Rust(String, VerificationResult),
                    Poly(usize, String, PolyglotLang, String, VerificationResult),
                    Repo(String, VerificationResult),
                }

                let mut jobs: Vec<BgVerifyJob> =
                    Vec::with_capacity(rust_pending.len() + poly_pending.len() + repo_pending.len());
                for (task_id, harness, resp) in rust_pending {
                    jobs.push(BgVerifyJob::Rust { task_id, harness, resp });
                }
                for (idx, task_id, lang, harness, resp) in poly_pending {
                    jobs.push(BgVerifyJob::Poly { idx, task_id, lang, harness, resp });
                }
                for (task, resp) in repo_pending {
                    jobs.push(BgVerifyJob::Repo { task, resp });
                }

                let total_jobs = jobs.len();
                let mut results: Vec<Option<BgVerifyItem>> = (0..total_jobs).map(|_| None).collect();
                if total_jobs > 0 {
                    let workers = std::thread::available_parallelism()
                        .map_or(4, |n| n.get().clamp(4, 8))
                        .min(total_jobs);
                    let queue = std::sync::Arc::new(std::sync::Mutex::new(
                        jobs.into_iter().enumerate().collect::<std::collections::VecDeque<_>>(),
                    ));
                    let mut handles = Vec::with_capacity(workers);
                    for _ in 0..workers {
                        let q = std::sync::Arc::clone(&queue);
                        handles.push(std::thread::spawn(move || {
                            let mut local = Vec::new();
                            loop {
                                let next = {
                                    let mut guard = q.lock().unwrap_or_else(|e| e.into_inner());
                                    guard.pop_front()
                                };
                                let Some((slot, job)) = next else {
                                    break;
                                };
                                let item = match job {
                                    BgVerifyJob::Rust { task_id, harness, resp } => {
                                        let ver = verify_rust_code_sandboxed(&resp, harness);
                                        BgVerifyItem::Rust(task_id, ver)
                                    }
                                    BgVerifyJob::Poly { idx, task_id, lang, harness, resp } => {
                                        let ver = verify_polyglot_code_sandboxed(&resp, lang, harness);
                                        BgVerifyItem::Poly(idx, task_id, lang, resp, ver)
                                    }
                                    BgVerifyJob::Repo { task, resp } => {
                                        let ver = verify_mini_repo_sandboxed(&resp, &task);
                                        BgVerifyItem::Repo(task.id.to_string(), ver)
                                    }
                                };
                                local.push((slot, item));
                            }
                            local
                        }));
                    }
                    let mut first_err: Option<String> = None;
                    for handle in handles {
                        match handle.join() {
                            Ok(items) => {
                                for (slot, item) in items {
                                    results[slot] = Some(item);
                                }
                            }
                            Err(_) if first_err.is_none() => {
                                first_err =
                                    Some("Background verifier worker thread panicked.".to_string());
                            }
                            Err(_) => {}
                        }
                    }
                    if let Some(err) = first_err {
                        return Err(err);
                    }
                }

                let mut bg_outcomes = Vec::with_capacity(total_jobs);
                let mut bg_failures = Vec::new();
                let mut bg_code_passed = 0usize;
                let mut bg_poly_failed = Vec::new();
                for item in results.into_iter().flatten() {
                    match item {
                        BgVerifyItem::Rust(task_id, ver) => {
                            bg_outcomes.push((task_id.clone(), ver.passed));
                            if ver.passed {
                                bg_code_passed += 1;
                            } else {
                                bg_failures.push(EvalFailure {
                                    task_id,
                                    category: "rust_code",
                                    diagnostics: ver.diagnostics,
                                });
                            }
                        }
                        BgVerifyItem::Poly(idx, task_id, lang, resp, ver) => {
                            bg_outcomes.push((task_id.clone(), ver.passed));
                            if ver.passed {
                                bg_code_passed += 1;
                            } else {
                                if repair_enabled {
                                    let prev = strip_think_block(&resp)
                                        .map(|b| b.trim().to_string())
                                        .filter(|b| !b.is_empty())
                                        .unwrap_or(resp);
                                    bg_poly_failed.push((idx, prev, ver.diagnostics.clone()));
                                }
                                bg_failures.push(EvalFailure {
                                    task_id,
                                    category: lang.as_str(),
                                    diagnostics: ver.diagnostics,
                                });
                            }
                        }
                        BgVerifyItem::Repo(tid, ver) => {
                            bg_outcomes.push((tid.clone(), ver.passed));
                            if !ver.passed {
                                bg_failures.push(EvalFailure {
                                    task_id: tid,
                                    category: "mini_repo",
                                    diagnostics: ver.diagnostics,
                                });
                            }
                        }
                    }
                }
                Ok(BgVerifyOut {
                    outcomes: bg_outcomes,
                    failures: bg_failures,
                    code_passed: bg_code_passed,
                    poly_failed: bg_poly_failed,
                })
            });

            // 4a2-4b. GPU immediately runs short-answer mega-batch (context + Anvil) while CPU verifies!
            let short_max_tok = if opts.think {
                opts.max_tokens
            } else {
                opts.max_tokens.min(64)
            };
            let n_ctx = context_tasks.len();
            let mut short_prompts = Vec::with_capacity(n_ctx + anvil_tasks.len());
            for t in &context_tasks {
                short_prompts.push(format_smollm3_chat(None, &t.prompt, opts.think));
            }
            for t in &anvil_tasks {
                short_prompts.push(format_smollm3_chat(None, &t.prompt, opts.think));
            }
            let short_res_raw =
                ctx.generate_batch(&short_prompts, short_max_tok, &batched_caches, &d_batch_pos);

            // Always join background CPU code verifiers before propagating any GPU error.
            let bg_join = verify_bg
                .join()
                .map_err(|_| "Background verifier coordinator panicked.".to_string());
            let mut short_res = short_res_raw?.into_iter();
            let bg = bg_join??;
            outcomes.extend(bg.outcomes);
            failures.extend(bg.failures);
            code_passed += bg.code_passed;
            let poly_failed_attempts = bg.poly_failed;

            // 4a1b. Optional 2-turn compiler/test-feedback repair on failed polyglot tasks
            //       (reported separately as repair@2; `outcomes` stays strictly pass@1 for McNemar parity).
            if opts.repair_turns > 0 && !poly_failed_attempts.is_empty() {
                let repair_prompts: Vec<String> = poly_failed_attempts
                    .iter()
                    .map(|(idx, prev_resp, diag)| {
                        let task = &polyglot_tasks[*idx];
                        let feedback = format!(
                            "Your previous solution failed verification with:\n{diag}\nFix the issue and reply with only the corrected {} code.",
                            task.lang.as_str()
                        );
                        format_smollm3_multiturn_chat(
                            None,
                            &[("user", task.prompt), ("assistant", prev_resp.as_str()), ("user", &feedback)],
                            opts.think,
                        )
                    })
                    .collect();
                let rep_res = ctx.generate_batch(
                    &repair_prompts,
                    opts.max_tokens,
                    &batched_caches,
                    &d_batch_pos,
                )?;
                repair_total += poly_failed_attempts.len();
                let mut rep_pending: Vec<(usize, String)> = Vec::with_capacity(poly_failed_attempts.len());
                for ((idx, _, _), (resp, n, s)) in poly_failed_attempts.into_iter().zip(rep_res) {
                    total_toks += n;
                    total_secs += s;
                    rep_pending.push((idx, resp));
                }
                while !rep_pending.is_empty() {
                    let take = rep_pending.len().min(4);
                    let mut handles = Vec::with_capacity(take);
                    for (idx, resp) in rep_pending.drain(..take) {
                        let lang = polyglot_tasks[idx].lang;
                        let harness = polyglot_tasks[idx].test_harness;
                        handles.push(std::thread::spawn(move || {
                            verify_polyglot_code_sandboxed(&resp, lang, harness).passed
                        }));
                    }
                    let mut first_err: Option<String> = None;
                    for h in handles {
                        match h.join() {
                            Ok(true) => repair_passed += 1,
                            Ok(false) => {}
                            Err(_) if first_err.is_none() => {
                                first_err =
                                    Some("Repair@2 verifier worker thread panicked.".to_string());
                            }
                            Err(_) => {}
                        }
                    }
                    if let Some(err) = first_err {
                        return Err(err);
                    }
                }
            }

            let ctx_res: Vec<_> = short_res.by_ref().take(n_ctx).collect();
            if !context_tasks.is_empty() {
                for (task, (resp, n, s)) in context_tasks.iter().zip(ctx_res) {
                    total_toks += n;
                    total_secs += s;
                    if strip_think_block(&resp).is_none() {
                        truncated_thoughts += 1;
                    }
                    let passed = strip_think_block(&resp).is_some_and(|body| {
                        body.trim()
                            .trim_matches('`')
                            .trim()
                            .eq_ignore_ascii_case(task.expected.trim())
                    });
                    outcomes.push((task.id.clone(), passed));
                    if !passed {
                        failures.push(EvalFailure {
                            task_id: task.id.clone(),
                            category: "context",
                            diagnostics: format!("Expected '{}'", task.expected.trim()),
                        });
                    }
                }
            }

            // 4b. Verify built-in Anvil tasks.
            let anvil_res: Vec<_> = short_res.collect();
            for (task, (resp, n, s)) in anvil_tasks.iter().zip(anvil_res) {
                total_toks += n;
                total_secs += s;
                if strip_think_block(&resp).is_none() {
                    truncated_thoughts += 1;
                }
                let (ok, diag) = match task.kind {
                    ExternalTaskKind::Math => {
                        let exp = task.expected.trim().parse::<i64>().map_err(|e| {
                            format!("Anvil math task '{}' bad expected '{}': {e}", task.id, task.expected)
                        })?;
                        let ver = verify_math_response(&resp, exp);
                        (ver.passed, ver.diagnostics)
                    }
                    ExternalTaskKind::Exact => {
                        let passed = strip_think_block(&resp)
                            .is_some_and(|body| body.trim().eq_ignore_ascii_case(task.expected.trim()));
                        (passed, format!("Expected '{}'", task.expected.trim()))
                    }
                    ExternalTaskKind::Rust => {
                        let ver = verify_rust_code_sandboxed(&resp, task.harness.as_deref().unwrap_or(""));
                        (ver.passed, ver.diagnostics)
                    }
                    ExternalTaskKind::Python => {
                        let ver = verify_polyglot_code_sandboxed(
                            &resp,
                            PolyglotLang::Python,
                            task.harness.as_deref().unwrap_or(""),
                        );
                        (ver.passed, ver.diagnostics)
                    }
                };
                outcomes.push((task.id.clone(), ok));
                if ok {
                    anvil_passed += 1;
                } else {
                    failures.push(EvalFailure {
                        task_id: task.id.clone(),
                        category: "anvil",
                        diagnostics: diag,
                    });
                }
            }

            // 4c. Optional custom external JSONL benchmark suite tasks (--suite <path.jsonl>).
            // Decode the whole suite through the batched path; per-task generate here made
            // external benchmarks 5-10x slower than the standard pools.
            let external_prompts: Vec<String> = external_tasks
                .iter()
                .map(|task| format_smollm3_chat(None, &task.prompt, opts.think))
                .collect();
            let external_replies = if external_prompts.is_empty() {
                Vec::new()
            } else {
                ctx.generate_batch(
                    &external_prompts,
                    opts.max_tokens,
                    &batched_caches,
                    &d_batch_pos,
                )?
            };
            assert_eq!(
                external_replies.len(),
                external_tasks.len(),
                "batched external decode must return one reply per prompt"
            );
            for (task, (resp, n, s)) in external_tasks.iter().zip(external_replies) {
                total_toks += n;
                total_secs += s;
                if strip_think_block(&resp).is_none() {
                    truncated_thoughts += 1;
                }
                match task.kind {
                    ExternalTaskKind::Math => {
                        math_total += 1;
                        let exp = task.expected.trim().parse::<i64>().map_err(|e| {
                            format!(
                                "External math task '{}' has non-integer expected '{}': {e}",
                                task.id, task.expected
                            )
                        })?;
                        let ver = verify_math_response(&resp, exp);
                        outcomes.push((task.id.clone(), ver.passed));
                        if ver.passed {
                            math_passed += 1;
                        } else {
                            failures.push(EvalFailure {
                                task_id: task.id.clone(),
                                category: "ext_math",
                                diagnostics: ver.diagnostics,
                            });
                        }
                    }
                    ExternalTaskKind::Exact => {
                        math_total += 1;
                        let ok = strip_think_block(&resp)
                            .is_some_and(|body| body.trim().eq_ignore_ascii_case(task.expected.trim()));
                        outcomes.push((task.id.clone(), ok));
                        if ok {
                            math_passed += 1;
                        } else {
                            failures.push(EvalFailure {
                                task_id: task.id.clone(),
                                category: "ext_exact",
                                diagnostics: format!("Expected '{}'", task.expected.trim()),
                            });
                        }
                    }
                    ExternalTaskKind::Rust => {
                        code_total += 1;
                        let harness = task.harness.as_deref().unwrap_or("");
                        let ver = verify_rust_code_sandboxed(&resp, harness);
                        outcomes.push((task.id.clone(), ver.passed));
                        if ver.passed {
                            code_passed += 1;
                        } else {
                            failures.push(EvalFailure {
                                task_id: task.id.clone(),
                                category: "ext_rust",
                                diagnostics: ver.diagnostics,
                            });
                        }
                    }
                    ExternalTaskKind::Python => {
                        code_total += 1;
                        let harness = task.harness.as_deref().unwrap_or("");
                        let ver =
                            verify_polyglot_code_sandboxed(&resp, PolyglotLang::Python, harness);
                        outcomes.push((task.id.clone(), ver.passed));
                        if ver.passed {
                            code_passed += 1;
                        } else {
                            failures.push(EvalFailure {
                                task_id: task.id.clone(),
                                category: "ext_python",
                                diagnostics: ver.diagnostics,
                            });
                        }
                    }
                }
            }
            pure_tps
        };

        // 5. Self-contained Wave-0 vs Active canary KL divergence.
        let canary_kl = if !active_experts || opts.skip_probes {
            0.0f32
        } else {
            let saved = model.export_top_half_expert_banks(0, 0);
            let mut active_logits = Vec::with_capacity(CANARY_PROMPTS.len());
            for &cp in CANARY_PROMPTS {
                let ids = tok.encode(&format_smollm3_chat(None, cp, false));
                active_logits.push(model.forward_last_logits_gpu(gpu, &ids, 0, &mut caches, &mut ws)?);
            }
            model.reset_top_half_experts_to_zero();
            let kl_res = (|| -> Result<f32, String> {
                let mut sum_kl = 0.0f32;
                for (i, &cp) in CANARY_PROMPTS.iter().enumerate() {
                    let ids = tok.encode(&format_smollm3_chat(None, cp, false));
                    let base = model.forward_last_logits_gpu(gpu, &ids, 0, &mut caches, &mut ws)?;
                    sum_kl += kl_divergence_logits(&base, &active_logits[i])?;
                }
                Ok(sum_kl / CANARY_PROMPTS.len() as f32)
            })();
            let restore_res = model.restore_top_half_expert_banks(&saved);
            restore_res?;
            kl_res?
        };

        let avg_decode_tok_per_sec = if total_secs > 0.0 {
            total_toks as f64 / total_secs
        } else {
            pure_no_pld_tok_per_sec
        };

        Ok(EvalRunOutput {
            scorecard: EvalScorecard {
                model_id: model.config.id.clone(),
                quant: match opts.quant {
                    GpuQuantMode::Q4 => "q4".to_string(),
                    GpuQuantMode::Bf16 => "bf16".to_string(),
                },
                think_mode: opts.think,
                active_experts,
                math_passed,
                math_total,
                pair_passed,
                pair_total: pairs.len(),
                code_passed,
                code_total,
                anvil_passed,
                anvil_total,
                truncated_thoughts,
                canary_kl,
                avg_decode_tok_per_sec,
                pure_no_pld_tok_per_sec,
            },
            outcomes,
            failures,
            repair_passed,
            repair_total,
        })
    }
}
