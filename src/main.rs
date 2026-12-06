use std::env;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use thinking_core::backend::{CpuBackend, TensorBackend};
use thinking_core::engine::live_session::{LiveCoreSession, LiveInvariantGuard};
use thinking_core::eval::gates::Tier1KlGate;
use thinking_core::model::parts::ThinkingCoreModel;
use thinking_core::model::tokenizer::format_smollm3_chat;
use thinking_core::shell::daemon::{send_command, send_command_with_timeout, send_stream_command, LocalDaemon};
#[cfg(feature = "rocm")]
use thinking_core::shell::daemon::DaemonGpuEvent;
use thinking_core::shell::model_loader::{inspect_model_dir, load_tokenizer_from_dir};
use thinking_core::types::ModelConfig;

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn has_json_flag(args: &[String]) -> bool {
    args.iter().any(|a| a == "--json")
}

fn default_model_dir() -> PathBuf {
    let home = env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".thinking-core").join("models").join("SmolLM3-3B")
}

#[cfg(feature = "rocm")]
#[allow(clippy::too_many_arguments)]
fn hot_generate(
    gpu_model: &mut thinking_core::backend_rocm::GpuResidentModel,
    gpu: &thinking_core::backend_rocm::RocmBackend,
    tok: &thinking_core::model::tokenizer::BpeTokenizer,
    caches: &mut [thinking_core::backend_rocm::GpuLayerKvCache],
    ws: &mut thinking_core::backend_rocm::GpuWorkspace,
    decode_graph: &mut Option<thinking_core::backend_rocm::GpuDecodeGraph>,
    transcript: &mut thinking_core::engine::conversation::ChatTranscript,
    cached_prompt_tokens: &mut Vec<u32>,
    max_seq: usize,
    max_tokens: usize,
    think: bool,
    prompt: &str,
    stream: Option<&mut std::net::TcpStream>,
) -> Result<String, String> {
    use std::io::Write;
    use thinking_core::backend_rocm::GpuGreedySpecBackend;
    use thinking_core::engine::kv_cache::reusable_prefix_len;
    use thinking_core::engine::spec_decode::run_greedy_speculative_streaming;
    use thinking_core::shell::daemon::hex_encode;

    let is_stream = stream.is_some();
    let snapshot = transcript.clone();
    let result = (|| -> Result<String, String> {
        let mut history_reset = transcript.ensure_thinking(think, |t| tok.encode(t));
        if history_reset {
            cached_prompt_tokens.clear();
        }
        transcript.begin_user_turn(prompt, |t| tok.encode(t));
        // Reserve the decode budget plus one gamma verification batch so the
        // transient `1 + gamma` rows never exceed the KV cache (PLD overshoot guard).
        if transcript.would_overflow(max_tokens + 4, max_seq) {
            transcript.reset(|t| tok.encode(t));
            cached_prompt_tokens.clear();
            history_reset = true;
            transcript.begin_user_turn(prompt, |t| tok.encode(t));
        }
        let prompt_ids = transcript.ids().to_vec();
        let mut reuse = reusable_prefix_len(cached_prompt_tokens, &prompt_ids);
        if caches.is_empty() || !caches.iter().all(|c| c.seq_len >= reuse) {
            reuse = 0;
        }
        // Invalidate cached prefix BEFORE mutating GPU caches so any error
        // mid-prefill never leaves a stale prefix record (FSM safety invariant).
        cached_prompt_tokens.clear();
        if reuse > 0 {
            for cache in caches.iter_mut() {
                cache.truncate(reuse);
            }
        }
        let t_pre = Instant::now();
        let next_id =
            gpu_model.forward_step_gpu_argmax(gpu, &prompt_ids[reuse..], reuse, caches, ws)?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let needs_recapture = match decode_graph.as_ref() {
            Some(g) => !g.matches_model(ws, caches, gpu_model),
            None => gpu_model.can_graph_decode(),
        };
        if needs_recapture {
            *decode_graph = if gpu_model.can_graph_decode() {
                gpu_model.capture_decode_graph(gpu, caches, ws).ok()
            } else {
                None
            };
        }
        let eos = gpu_model.config.eos_token_id;
        let t_dec = Instant::now();
        let mut committer = thinking_core::engine::conversation::Utf8StreamCommitter::default();
        let mut stream_ids: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut stream = stream;
        let spec = {
            let mut spec_backend = GpuGreedySpecBackend {
                model: gpu_model,
                gpu,
                caches,
                ws,
                decode_graph: decode_graph.as_ref(),
            };
            run_greedy_speculative_streaming(
                &mut spec_backend,
                &prompt_ids,
                next_id,
                prompt_ids.len(),
                max_tokens,
                4,
                eos,
                |id| {
                    stream_ids.push(id);
                    if let Some(writer) = stream.as_mut() {
                        let raw = tok.decode_bytes(&stream_ids, true);
                        let piece = committer.advance(&raw);
                        if !piece.is_empty() {
                            let _ = writeln!(writer, "TOKEN {}", hex_encode(piece.as_bytes()))
                                .and_then(|_| writer.flush());
                        }
                    }
                },
            )?
        };
        if let Some(writer) = stream.as_mut() {
            let raw = tok.decode_bytes(&stream_ids, true);
            if committer.sent_bytes() < raw.len() {
                let tail = String::from_utf8_lossy(&raw[committer.sent_bytes()..]);
                let _ = writeln!(writer, "TOKEN {}", hex_encode(tail.as_bytes()))
                    .and_then(|_| writer.flush());
            }
        }
        let kv_tokens = spec.kv_tokens;
        let generated = spec.tokens;
        let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
        let tok_s = generated.len() as f64 / dec_s;
        let text = tok.decode(&generated, true);
        transcript.finish_assistant_turn(&generated, kv_tokens, |t| tok.encode(t));
        cached_prompt_tokens.clear();
        cached_prompt_tokens.extend_from_slice(&transcript.ids()[..transcript.verified_len()]);
        let payload = format!(
            "{{\"text\":\"{}\",\"tokens\":{},\"prompt_tokens\":{},\"prefill_ms\":{:.1},\"reused_prefix\":{},\"tok_per_sec\":{:.2},\"pld_drafted\":{},\"pld_accepted\":{},\"history_turns\":{},\"history_reset\":{}}}",
            json_escape(&text),
            generated.len(),
            prompt_ids.len(),
            prefill_ms,
            reuse,
            tok_s,
            spec.stats.drafted,
            spec.stats.accepted,
            transcript.turns(),
            history_reset
        );
        Ok(if is_stream { format!("END {payload}") } else { payload })
    })();
    if result.is_err() {
        *transcript = snapshot;
        cached_prompt_tokens.clear();
    }
    result
}
#[cfg(feature = "rocm")]
#[allow(clippy::too_many_arguments)]
fn maybe_train_before_turn(
    gpu_model: &mut thinking_core::backend_rocm::GpuResidentModel,
    gpu: &thinking_core::backend_rocm::RocmBackend,
    tok: &thinking_core::model::tokenizer::BpeTokenizer,
    options: &thinking_core::shell::gpu_train::TrainingOptions,
    enabled: bool,
    every: usize,
    turns: &mut usize,
    summary: &mut thinking_core::shell::gpu_train::TrainingSummary,
    cached_prompt_tokens: &mut Vec<u32>,
) {
    if !enabled || *turns < every.max(1) {
        return;
    }
    *turns = 0;
    match thinking_core::shell::gpu_train::run_training_waves(
        gpu_model,
        gpu,
        tok,
        options,
        Some(summary),
        1,
    ) {
        Ok(s) => {
            if s.accepted_now > 0 {
                cached_prompt_tokens.clear();
            }
            eprintln!("[train] wave committed: {}", s.to_wire());
            *summary = s;
        }
        Err(e) => eprintln!("[train] wave skipped: {e}"),
    }
}


fn print_help() {
    println!("thinking-core v{}", env!("CARGO_PKG_VERSION"));
    println!("Pure weight-level, infinitely expandable, 128K-context recursive thinking core.");
    println!();
    println!("USAGE:");
    println!("  thinking-core <command> [args] [--json]");
    println!();
    println!("COMMANDS:");
    println!("  doctor [--json]                 Verify backend, GPU VRAM, default model, and daemon");
    println!("  up [--model <dir>] [--quant bf16|q4] [--max-seq N] [--train] [port]  Start hot-resident 127.0.0.1 IPC daemon");
    println!("  ask <prompt> [opts]             Query running hot daemon (--port 7878 --max-tokens N --think --stream --json)");
    println!("  status [port] [--json]          Show local or live daemon status");
    println!("  grow <label> [port]             Spawn a zero-initialized expert slot on a running daemon");
    println!("  rollback [port]                 Roll back daemon to last Tier 1.5/2 verified WaveChain node");
    println!("  reset [port]                    Clear the daemon multi-turn conversation history");
    println!("  train [waves] [port]            Run verified-task expert micro-waves on a running daemon");
    println!("  inspect-model <dir> [--json]    Inspect downloaded HF safetensors model directory");
    println!("  generate <dir> <prompt> [opts]  Run live KV-cached generation (--max-tokens N --think --temp F --top-p F --seed U --json)");
    println!("  config [--json]                 Print active Wave 0 trunk config and VRAM KV budget");
    println!("  bench-base                      Print Wave 0 KV/VRAM comparison (SmolLM3-3B vs Qwen3-1.7B)");
    println!("  version                         Print binary version");
    println!("  --help                          Show this help message");
    println!();
    println!("AGENT EXAMPLES:");
    println!("  thinking-core doctor --json");
    println!("  thinking-core inspect-model ~/.thinking-core/models/SmolLM3-3B --json");
    println!("  thinking-core generate ~/.thinking-core/models/SmolLM3-3B \"2+2=\" --max-tokens 24 --json");
}

fn parse_port(arg: Option<&String>, default_port: u16) -> Result<u16, String> {
    match arg {
        Some(s) => s
            .parse::<u16>()
            .map_err(|_| format!("Invalid port '{s}' (expected 0..65535).")),
        None => Ok(default_port),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("--help");

    let json_mode = has_json_flag(&args);

    match cmd {
        "--help" | "-h" | "help" => {
            print_help();
            ExitCode::SUCCESS
        }
        "version" | "--version" | "-V" => {
            println!("thinking-core {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        "doctor" => {
            let model_dir = default_model_dir();
            let model_ready = model_dir.join("config.json").exists()
                && model_dir.join("tokenizer.json").exists();
            let daemon_addr: SocketAddr = "127.0.0.1:7878".parse().unwrap();
            let daemon_reachable = send_command(daemon_addr, "PING")
                .map(|r| r.trim() == "PONG")
                .unwrap_or(false);

            #[cfg(feature = "rocm")]
            let (rocm_enabled, backend_name, gpu_name, vram_total_gb, vram_free_gb) =
                match thinking_core::backend_rocm::rocm_device_info() {
                    Ok(info) => (
                        true,
                        "rocm-rocblas-gpu",
                        info.name,
                        info.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                        info.free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    ),
                    Err(e) => (true, "rocm-unavailable", e, 0.0, 0.0),
                };

            #[cfg(not(feature = "rocm"))]
            let (rocm_enabled, backend_name, gpu_name, vram_total_gb, vram_free_gb) =
                (false, CpuBackend.name(), String::new(), 0.0f64, 0.0f64);

            let next_step = if !rocm_enabled {
                "Rebuild in WSL2 with '--features rocm' for RX 9060 XT GPU execution."
            } else if !model_ready {
                "Download HuggingFaceTB/SmolLM3-3B into ~/.thinking-core/models/SmolLM3-3B."
            } else {
                "Ready: run 'thinking-core generate ~/.thinking-core/models/SmolLM3-3B \"2+2=\" --max-tokens 24 --json'."
            };

            if json_mode {
                println!(
                    "{{\"version\":\"{}\",\"backend\":\"{}\",\"rocm_enabled\":{},\"gpu_name\":\"{}\",\"vram_total_gib\":{:.2},\"vram_free_gib\":{:.2},\"default_model_dir\":\"{}\",\"default_model_ready\":{},\"daemon_7878_reachable\":{},\"next_step\":\"{}\"}}",
                    env!("CARGO_PKG_VERSION"),
                    json_escape(backend_name),
                    rocm_enabled,
                    json_escape(&gpu_name),
                    vram_total_gb,
                    vram_free_gb,
                    json_escape(&model_dir.display().to_string()),
                    model_ready,
                    daemon_reachable,
                    json_escape(next_step),
                );
            } else {
                println!("version: {}", env!("CARGO_PKG_VERSION"));
                println!("backend: {backend_name} (rocm_enabled={rocm_enabled})");
                if !gpu_name.is_empty() {
                    println!("gpu: {gpu_name} ({vram_free_gb:.2} / {vram_total_gb:.2} GiB VRAM free)");
                }
                println!("default_model_dir: {} (ready={model_ready})", model_dir.display());
                println!("daemon_7878_reachable: {daemon_reachable}");
                println!("next_step: {next_step}");
            }
            ExitCode::SUCCESS
        }
        "config" => {
            let cfg = ModelConfig::smollm3_3b();
            let bf16_64k_gb = (cfg.kv_bytes_per_token(2) * 65536) as f64 / (1024.0 * 1024.0 * 1024.0);
            let fp8_128k_gb = (cfg.kv_bytes_per_token(1) * 131072) as f64 / (1024.0 * 1024.0 * 1024.0);
            if json_mode {
                println!(
                    "{{\"trunk\":\"{}\",\"layers\":{},\"q_heads\":{},\"kv_heads\":{},\"head_dim\":{},\"hidden_size\":{},\"nope_interval\":{},\"rope_theta\":{:.1},\"kv_64k_bf16_gib\":{:.2},\"kv_128k_fp8_gib\":{:.2}}}",
                    json_escape(&cfg.id),
                    cfg.num_hidden_layers,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.hidden_size,
                    cfg.no_rope_layer_interval,
                    cfg.rope_theta,
                    bf16_64k_gb,
                    fp8_128k_gb,
                );
            } else {
                println!("trunk: {}", cfg.id);
                println!(
                    "layers: {} | Q heads: {} | KV heads: {} | NoPE interval: {}",
                    cfg.num_hidden_layers,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.no_rope_layer_interval
                );
                println!("kv_64k_bf16_gb: {:.2} | kv_128k_fp8_gb: {:.2}", bf16_64k_gb, fp8_128k_gb);
            }
            ExitCode::SUCCESS
        }
        "bench-base" => {
            for cfg in [ModelConfig::smollm3_3b(), ModelConfig::qwen3_1_7b()] {
                let fp8_64k = (cfg.kv_bytes_per_token(1) * 65536) as f64 / (1024.0 * 1024.0 * 1024.0);
                let fp8_128k = (cfg.kv_bytes_per_token(1) * 131072) as f64 / (1024.0 * 1024.0 * 1024.0);
                println!(
                    "{} | layers={} | kv_heads={} | fp8_64k={:.2}GB | fp8_128k={:.2}GB",
                    cfg.id, cfg.num_hidden_layers, cfg.num_key_value_heads, fp8_64k, fp8_128k
                );
            }
            ExitCode::SUCCESS
        }
        "up" => {
            let mut port: u16 = 7878;
            let mut model_dir: Option<String> = None;
            let mut max_seq: usize = 2048;
            let mut quant_str = "bf16";
            let mut train_enabled = false;
            let mut experts_path: Option<String> = None;
            let mut train_every: usize = 4;
            let mut train_tasks: usize = 2;
            let mut kl_budget: f32 = 0.05;
            let mut train_scale: f32 = 0.002;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--model" => {
                        let Some(dir) = args.get(i + 1) else {
                            eprintln!("Error: '--model' requires a directory path.\nWhy: missing path.\nFix: pass '--model ~/.thinking-core/models/SmolLM3-3B'.");
                            return ExitCode::from(2);
                        };
                        model_dir = Some(dir.clone());
                        i += 1;
                    }
                    "--quant" => {
                        let Some(q) = args.get(i + 1).map(|s| s.as_str()) else {
                            eprintln!("Error: '--quant' requires 'bf16' or 'q4'.\nWhy: missing quantization mode.\nFix: pass '--quant q4' or '--quant bf16'.");
                            return ExitCode::from(2);
                        };
                        if q != "bf16" && q != "q4" {
                            eprintln!("Error: invalid '--quant' value '{q}'.\nWhy: only 'bf16' and 'q4' are supported.\nFix: pass '--quant q4' or '--quant bf16'.");
                            return ExitCode::from(2);
                        }
                        quant_str = q;
                        i += 1;
                    }
                    "--max-seq" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--max-seq' requires an integer.\nWhy: invalid sequence length.\nFix: pass e.g. '--max-seq 2048' (64..=131072).");
                            return ExitCode::from(2);
                        };
                        if !(64..=131_072).contains(&n) {
                            eprintln!("Error: '--max-seq' must be in 64..=131072 (got {n}).\nWhy: sequence length out of supported KV cache bounds.\nFix: pass e.g. '--max-seq 2048'.");
                            return ExitCode::from(2);
                        }
                        max_seq = n;
                        i += 1;
                    }
                    "--train" => train_enabled = true,
                    "--experts" => {
                        let Some(path) = args.get(i + 1) else {
                            eprintln!("Error: '--experts' requires a checkpoint path.\nWhy: missing path.\nFix: pass '--experts ~/.thinking-core/models/SmolLM3-3B/experts.tc'.");
                            return ExitCode::from(2);
                        };
                        experts_path = Some(path.clone());
                        i += 1;
                    }
                    "--train-every" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--train-every' requires an integer.\nWhy: invalid turn interval.\nFix: pass e.g. '--train-every 4'.");
                            return ExitCode::from(2);
                        };
                        train_every = n.clamp(1, 1024);
                        i += 1;
                    }
                    "--train-tasks" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--train-tasks' requires an integer.\nWhy: invalid task count.\nFix: pass e.g. '--train-tasks 2'.");
                            return ExitCode::from(2);
                        };
                        train_tasks = n.clamp(1, 16);
                        i += 1;
                    }
                    "--kl-budget" => {
                        let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f32>().ok()).filter(|v| v.is_finite()) else {
                            eprintln!("Error: '--kl-budget' requires a finite number.\nWhy: invalid KL budget.\nFix: pass e.g. '--kl-budget 0.05'.");
                            return ExitCode::from(2);
                        };
                        kl_budget = v.clamp(0.0, 100.0);
                        i += 1;
                    }
                    "--train-scale" => {
                        let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f32>().ok()).filter(|v| v.is_finite()) else {
                            eprintln!("Error: '--train-scale' requires a finite number.\nWhy: invalid perturbation scale.\nFix: pass e.g. '--train-scale 0.002'.");
                            return ExitCode::from(2);
                        };
                        train_scale = v.clamp(1e-6, 1.0);
                        i += 1;
                    }
                    other => match parse_port(Some(&other.to_string()), 7878) {
                        Ok(p) => port = p,
                        Err(e) => {
                            eprintln!("Error: {e}\nWhy: daemon port must be a valid u16.\nFix: run 'thinking-core up [--model <dir>] [--max-seq N] 7878'.");
                            return ExitCode::from(2);
                        }
                    },
                }
                i += 1;
            }
            #[cfg(not(feature = "rocm"))]
            {
                let _ = (max_seq, quant_str, experts_path, train_every, train_tasks, kl_budget, train_scale);
                if train_enabled {
                    eprintln!("Error: '--train' requires a ROCm-enabled build.\nWhy: this binary was built without '--features rocm'.\nFix: build and run in WSL2 Ubuntu 24.04 with 'cargo build --release --features rocm'.");
                    return ExitCode::from(2);
                }
                if model_dir.is_some() {
                    eprintln!("Error: '--model' requires a ROCm-enabled build.\nWhy: this binary was built without '--features rocm'.\nFix: build and run in WSL2 Ubuntu 24.04 with 'cargo build --release --features rocm'.");
                    return ExitCode::from(2);
                }
            }
            let daemon = match LocalDaemon::bind_localhost(port) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("Error: {e}\nWhy: could not bind localhost IPC port.\nFix: choose a free port.");
                    return ExitCode::from(1);
                }
            };
            let b = CpuBackend;
            let cfg = ModelConfig::micro_test();
            let mut model = ThinkingCoreModel::new_seeded(cfg, 4, 1);
            let gate = match Tier1KlGate::build(&b, &mut model, &[], 0.05, 3) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("Error: {e}");
                    return ExitCode::from(1);
                }
            };
            let mut session = LiveCoreSession::new(model, gate, LiveInvariantGuard::default_v10(), 64);

            #[cfg(feature = "rocm")]
            if let Some(dir_str) = model_dir {
                use thinking_core::backend_rocm::{GpuWorkspace, RocmBackend};
                use thinking_core::shell::model_loader::{load_gpu_resident, GpuQuantMode};

                let t_load = Instant::now();
                let quant_mode = if quant_str == "q4" { GpuQuantMode::Q4 } else { GpuQuantMode::Bf16 };
                let dir = Path::new(&dir_str);
                let tok = match load_tokenizer_from_dir(dir) {
                    Ok(t) => t,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let gpu = match RocmBackend::new() {
                    Ok(g) => g,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let mut gpu_model = match load_gpu_resident(dir, 16, 1, None, quant_mode) {
                    Ok(m) => m,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let mut caches = match gpu_model.new_gpu_kv_caches(max_seq) {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let mut ws = match GpuWorkspace::allocate(&gpu_model.config, max_seq.min(512)) {
                    Ok(w) => w,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };
                use thinking_core::shell::gpu_train::{
                    restore_experts, run_training_waves, TrainingOptions, TrainingSummary,
                };
                let experts_path_buf = experts_path
                    .as_ref()
                    .map(PathBuf::from)
                    .unwrap_or_else(|| dir.join("experts.tc"));
                let train_options = TrainingOptions {
                    experts_path: experts_path_buf,
                    kl_budget,
                    min_improvement: 1e-6,
                    scale: train_scale,
                    task_count: train_tasks,
                };
                let mut train_summary = TrainingSummary {
                    slots: gpu_model.top_half_expert_slots(),
                    ..TrainingSummary::default()
                };
                match restore_experts(&mut gpu_model, &train_options.experts_path) {
                    Ok(Some(s)) => {
                        eprintln!(
                            "[train] loaded experts: slots={} waves={} accepted={}",
                            s.slots, s.waves_committed, s.accepted_total
                        );
                        train_summary = s;
                    }
                    Ok(None) => {}
                    Err(e) => eprintln!("[train] warning: ignored persisted experts: {e}"),
                }
                let mut decode_graph = gpu_model.capture_decode_graph(&gpu, &mut caches, &ws).ok();
                let vram_gb = gpu_model.total_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
                let load_s = t_load.elapsed().as_secs_f64();
                println!(
                    "listening on {} (hot-gpu={} quant={} vram={:.2}GiB load={:.2}s graph={} experts={} train={})",
                    daemon.local_addr(),
                    gpu_model.config.id,
                    quant_str,
                    vram_gb,
                    load_s,
                    decode_graph.is_some(),
                    train_summary.slots,
                    train_enabled
                );
                let mut transcript = thinking_core::engine::conversation::ChatTranscript::new(
                    None,
                    false,
                    |t| tok.encode(t),
                );
                let mut cached_prompt_tokens: Vec<u32> = Vec::new();
                let mut turns_since_train = 0usize;
                let train_every_n = train_every.max(1);
                let res = daemon.serve_with_writer_hook(&mut session, |ev, writer| match ev {
                    DaemonGpuEvent::Grow {
                        label,
                        max_hot_slots,
                    } => {
                        let n = gpu_model
                            .spawn_zero_init_expert_slot_top_half(label, max_hot_slots)?;
                        Ok(format!("gpu_slots={n}"))
                    }
                    DaemonGpuEvent::Rollback { target_slots } => {
                        let n = gpu_model.trim_top_half_expert_slots(target_slots);
                        if target_slots <= 1 {
                            gpu_model.reset_top_half_experts_to_zero();
                            thinking_core::shell::expert_store::remove_expert_checkpoint(
                                &train_options.experts_path,
                            )?;
                            train_summary = TrainingSummary {
                                slots: n,
                                scale: train_options.scale,
                                ..TrainingSummary::default()
                            };
                        } else {
                            train_summary.slots = n;
                        }
                        cached_prompt_tokens.clear();
                        Ok(format!("gpu_slots={n}"))
                    }
                    DaemonGpuEvent::Reset => {
                        transcript.reset(|t| tok.encode(t));
                        cached_prompt_tokens.clear();
                        Ok("turns=0".to_string())
                    }
                    DaemonGpuEvent::Train { waves } => {
                        let summary = run_training_waves(
                            &mut gpu_model,
                            &gpu,
                            &tok,
                            &train_options,
                            Some(&train_summary),
                            waves,
                        )?;
                        if summary.accepted_now > 0 {
                            cached_prompt_tokens.clear();
                        }
                        eprintln!("[train] waves: {}", summary.to_wire());
                        train_summary = summary;
                        turns_since_train = 0;
                        Ok(train_summary.to_wire())
                    }
                    DaemonGpuEvent::Status => Ok(format!(
                        "train_enabled={} train_waves={} train_accepted={} train_slots={} turns_since_train={}",
                        usize::from(train_enabled),
                        train_summary.waves_committed,
                        train_summary.accepted_total,
                        gpu_model.top_half_expert_slots(),
                        turns_since_train
                    )),
                    DaemonGpuEvent::Generate {
                        max_tokens,
                        think,
                        prompt,
                    } => {
                        maybe_train_before_turn(
                            &mut gpu_model,
                            &gpu,
                            &tok,
                            &train_options,
                            train_enabled,
                            train_every_n,
                            &mut turns_since_train,
                            &mut train_summary,
                            &mut cached_prompt_tokens,
                        );
                        let out = hot_generate(
                            &mut gpu_model,
                            &gpu,
                            &tok,
                            &mut caches,
                            &mut ws,
                            &mut decode_graph,
                            &mut transcript,
                            &mut cached_prompt_tokens,
                            max_seq,
                            max_tokens,
                            think,
                            prompt,
                            None,
                        );
                        if out.is_ok() {
                            turns_since_train += 1;
                        }
                        out
                    }
                    DaemonGpuEvent::GenerateStream {
                        max_tokens,
                        think,
                        prompt,
                    } => {
                        maybe_train_before_turn(
                            &mut gpu_model,
                            &gpu,
                            &tok,
                            &train_options,
                            train_enabled,
                            train_every_n,
                            &mut turns_since_train,
                            &mut train_summary,
                            &mut cached_prompt_tokens,
                        );
                        let out = hot_generate(
                            &mut gpu_model,
                            &gpu,
                            &tok,
                            &mut caches,
                            &mut ws,
                            &mut decode_graph,
                            &mut transcript,
                            &mut cached_prompt_tokens,
                            max_seq,
                            max_tokens,
                            think,
                            prompt,
                            writer,
                        );
                        if out.is_ok() {
                            turns_since_train += 1;
                        }
                        out
                    }
                });
                if let Err(e) = res {
                    eprintln!("Error: {e}");
                    return ExitCode::from(1);
                }
                return ExitCode::SUCCESS;
            }
            #[cfg(feature = "rocm")]
            if train_enabled {
                eprintln!("Error: --train requires --model <dir>.\nWhy: verified-task micro-waves update a hot GPU model.\nFix: run 'thinking-core up --model ~/.thinking-core/models/SmolLM3-3B --train'.");
                return ExitCode::from(2);
            }
            let _ = model_dir;

            println!("listening on {}", daemon.local_addr());
            if let Err(e) = daemon.serve_until_shutdown(&mut session) {
                eprintln!("Error: {e}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        "ask" => {
            let mut prompt_parts: Vec<&str> = Vec::new();
            let mut port: u16 = 7878;
            let mut max_tokens: usize = 64;
            let mut think = false;
            let mut stream_mode = false;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--json" => {}
                    "--think" => think = true,
                    "--stream" => stream_mode = true,
                    "--port" => {
                        let Some(p) = args.get(i + 1).and_then(|s| s.parse::<u16>().ok()) else {
                            eprintln!("Error: '--port' requires a valid u16.\nWhy: invalid port.\nFix: pass e.g. '--port 7878'.");
                            return ExitCode::from(2);
                        };
                        port = p;
                        i += 1;
                    }
                    "--max-tokens" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--max-tokens' requires an integer.\nWhy: invalid token count.\nFix: pass e.g. '--max-tokens 64'.");
                            return ExitCode::from(2);
                        };
                        max_tokens = n.clamp(1, 512);
                        i += 1;
                    }
                    other if other.starts_with("--") => {
                        eprintln!("Error: unknown flag '{other}' for 'ask'.\nWhy: unrecognized option.\nFix: valid flags are --port, --max-tokens, --think, --stream, --json.");
                        return ExitCode::from(2);
                    }
                    other => prompt_parts.push(other),
                }
                i += 1;
            }
            let prompt = prompt_parts.join(" ");
            if prompt.trim().is_empty() {
                eprintln!("Error: missing prompt.\nWhy: 'ask' requires a prompt.\nFix: run 'thinking-core ask \"What is 2+2?\" --json'.");
                return ExitCode::from(2);
            }
            let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
            let verb = if stream_mode { "GENERATE_STREAM" } else { "GENERATE" };
            let wire = format!("{verb} {} {} {}", max_tokens, usize::from(think), prompt.replace('\n', " "));
            if stream_mode {
                use std::io::Write;
                let stdout = std::io::stdout();
                let mut lock = stdout.lock();
                let mut wrote_any = false;
                let result = send_stream_command(addr, &wire, Duration::from_secs(60), |bytes| {
                    if !bytes.is_empty() {
                        wrote_any = true;
                    }
                    let _ = lock.write_all(bytes);
                    let _ = lock.flush();
                });
                return match result {
                    Ok(line) => {
                        if wrote_any {
                            let _ = writeln!(lock);
                        }
                        if let Some(err) = line.strip_prefix("ERR ") {
                            if json_mode {
                                println!("{{\"error\":\"{}\"}}", json_escape(err.trim()));
                            } else {
                                eprintln!("Error: {}", err.trim());
                            }
                            ExitCode::from(1)
                        } else if json_mode {
                            println!("{}", line.strip_prefix("END ").unwrap_or(&line));
                            ExitCode::SUCCESS
                        } else {
                            ExitCode::SUCCESS
                        }
                    }
                    Err(e) => {
                        eprintln!("Error: {e}\nWhy: hot daemon streaming failed on 127.0.0.1:{port}.\nFix: start it with 'thinking-core up --model ~/.thinking-core/models/SmolLM3-3B {port}'.");
                        ExitCode::from(1)
                    }
                };
            }
            match send_command_with_timeout(addr, &wire, Duration::from_secs(60)) {
                Ok(resp) => {
                    if let Some(err) = resp.strip_prefix("ERR ") {
                        let msg = err.trim();
                        if json_mode {
                            println!("{{\"error\":\"{}\"}}", json_escape(msg));
                        } else {
                            eprintln!("Error: {msg}");
                        }
                        return ExitCode::from(1);
                    }
                    println!("{resp}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Error: {e}\nWhy: hot daemon is not reachable on 127.0.0.1:{port}.\nFix: start it with 'thinking-core up --model ~/.thinking-core/models/SmolLM3-3B {port}'.");
                    ExitCode::from(1)
                }
            }
        }
        "status" => {
            let port_arg = args.iter().skip(1).find(|a| *a != "--json");
            if let Some(port_arg) = port_arg {
                let port = match parse_port(Some(port_arg), 7878) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(2);
                    }
                };
                let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
                match send_command(addr, "STATUS") {
                    Ok(resp) => {
                        if json_mode {
                            println!("{{\"daemon\":\"127.0.0.1:{port}\",\"response\":\"{}\"}}", json_escape(resp.trim()));
                        } else {
                            println!("{resp}");
                        }
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("Error: {e}\nWhy: daemon is not reachable.\nFix: start it with 'thinking-core up {port}'.");
                        ExitCode::from(1)
                    }
                }
            } else {
                let backend = CpuBackend;
                let cfg = ModelConfig::smollm3_3b();
                if json_mode {
                    println!(
                        "{{\"backend\":\"{}\",\"trunk\":\"{}\",\"wave\":0}}",
                        json_escape(backend.name()),
                        json_escape(&cfg.id)
                    );
                } else {
                    println!("backend: {}", backend.name());
                    println!("trunk: {} (wave 0)", cfg.id);
                }
                ExitCode::SUCCESS
            }
        }
        "grow" => {
            let Some(label) = args.get(1) else {
                eprintln!("Error: missing slot label.\nWhy: 'grow' requires a domain label.\nFix: run 'thinking-core grow <label> [port]'.");
                return ExitCode::from(2);
            };
            let port = match parse_port(args.get(2), 7878) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("Error: {e}\nWhy: invalid daemon port.\nFix: run 'thinking-core grow <label> [port]'.");
                    return ExitCode::from(2);
                }
            };
            let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
            match send_command(addr, &format!("GROW {label}")) {
                Ok(resp) if resp.starts_with("ERR ") => {
                    eprintln!("Error: {}", resp.trim_start_matches("ERR ").trim());
                    ExitCode::from(1)
                }
                Ok(resp) => {
                    println!("{resp}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        "rollback" => {
            let port = match parse_port(args.get(1), 7878) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("Error: {e}\nWhy: invalid daemon port.\nFix: run 'thinking-core rollback [port]'.");
                    return ExitCode::from(2);
                }
            };
            let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
            match send_command(addr, "ROLLBACK") {
                Ok(resp) if resp.starts_with("ERR ") => {
                    eprintln!("Error: {}", resp.trim_start_matches("ERR ").trim());
                    ExitCode::from(1)
                }
                Ok(resp) => {
                    println!("{resp}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        "train" => {
            let mut waves = 1usize;
            let mut port = 7878u16;
            for arg in args.iter().skip(1) {
                if let Ok(n) = arg.parse::<usize>() {
                    if n < 1000 {
                        waves = n.clamp(1, 8);
                        continue;
                    }
                }
                match arg.parse::<u16>() {
                    Ok(p) => port = p,
                    Err(_) => {
                        eprintln!("Error: invalid argument '{arg}' for 'train'.\nWhy: expected wave count (1..=8) or daemon port.\nFix: run 'thinking-core train [waves] [port]'.");
                        return ExitCode::from(2);
                    }
                }
            }
            let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
            match send_command_with_timeout(addr, &format!("TRAIN {waves}"), Duration::from_secs(600)) {
                Ok(resp) if resp.starts_with("ERR ") => {
                    eprintln!("Error: {}", resp.trim_start_matches("ERR ").trim());
                    ExitCode::from(1)
                }
                Ok(resp) => {
                    println!("{resp}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Error: {e}\nWhy: no hot daemon with training enabled on 127.0.0.1:{port}.\nFix: start it with 'thinking-core up --model ~/.thinking-core/models/SmolLM3-3B --train {port}'.");
                    ExitCode::from(1)
                }
            }
        }
        "reset" => {
            let port = match parse_port(args.get(1), 7878) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("Error: {e}\nWhy: invalid daemon port.\nFix: run 'thinking-core reset [port]'.");
                    return ExitCode::from(2);
                }
            };
            let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
            match send_command(addr, "RESET") {
                Ok(resp) if resp.starts_with("ERR ") => {
                    eprintln!("Error: {}", resp.trim_start_matches("ERR ").trim());
                    ExitCode::from(1)
                }
                Ok(resp) => {
                    println!("{resp}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        "inspect-model" => {
            let Some(dir_arg) = args.iter().skip(1).find(|a| *a != "--json") else {
                eprintln!("Error: missing model directory.\nWhy: 'inspect-model' requires a path.\nFix: run 'thinking-core inspect-model ~/.thinking-core/models/SmolLM3-3B'.");
                return ExitCode::from(2);
            };
            match inspect_model_dir(Path::new(dir_arg)) {
                Ok(s) => {
                    let gb = s.total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                    if json_mode {
                        println!(
                            "{{\"model\":\"{}\",\"layers\":{},\"q_heads\":{},\"kv_heads\":{},\"head_dim\":{},\"hidden_size\":{},\"rope_theta\":{:.1},\"nope_interval\":{},\"rms_eps\":{:e},\"tied_emb\":{},\"shards\":{},\"tensors\":{},\"weights_gib\":{:.2},\"tokenizer\":{}}}",
                            json_escape(&s.config.id),
                            s.config.num_hidden_layers,
                            s.config.num_attention_heads,
                            s.config.num_key_value_heads,
                            s.config.head_dim,
                            s.config.hidden_size,
                            s.config.rope_theta,
                            s.config.no_rope_layer_interval,
                            s.config.rms_norm_eps,
                            s.config.tie_word_embeddings,
                            s.total_shards,
                            s.total_tensors,
                            gb,
                            s.has_tokenizer,
                        );
                    } else {
                        println!("model: {}", s.config.id);
                        println!(
                            "layers: {} | Q heads: {} | KV heads: {} | head_dim: {} | hidden: {}",
                            s.config.num_hidden_layers,
                            s.config.num_attention_heads,
                            s.config.num_key_value_heads,
                            s.config.head_dim,
                            s.config.hidden_size
                        );
                        println!(
                            "rope_theta: {:.1} | nope_interval: {} | rms_eps: {:e} | tied_emb: {}",
                            s.config.rope_theta,
                            s.config.no_rope_layer_interval,
                            s.config.rms_norm_eps,
                            s.config.tie_word_embeddings
                        );
                        println!(
                            "shards: {} | tensors: {} | weights: {:.2} GiB | tokenizer: {}",
                            s.total_shards, s.total_tensors, gb, s.has_tokenizer
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        "generate" => {
            let mut positionals: Vec<&str> = Vec::new();
            let mut enable_thinking = false;
            let mut max_tokens: usize = 24;
            let mut temperature: f32 = 0.0;
            let mut top_p: f32 = 0.95;
            let mut seed: u64 = 42;
            let mut quant_str = "bf16";
            let mut pld = true;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--json" => {}
                    "--think" => enable_thinking = true,
                    "--no-pld" => pld = false,
                    "--quant" => {
                        let Some(q) = args.get(i + 1).map(|s| s.as_str()) else {
                            eprintln!("Error: '--quant' requires 'bf16' or 'q4'.\nWhy: missing quantization mode.\nFix: pass '--quant q4' or '--quant bf16'.");
                            return ExitCode::from(2);
                        };
                        if q != "bf16" && q != "q4" {
                            eprintln!("Error: invalid '--quant' value '{q}'.\nWhy: only 'bf16' and 'q4' are supported.\nFix: pass '--quant q4' or '--quant bf16'.");
                            return ExitCode::from(2);
                        }
                        quant_str = q;
                        i += 1;
                    }
                    "--max-tokens" => {
                        let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--max-tokens' requires a positive integer.\nWhy: missing or invalid token count.\nFix: pass e.g. '--max-tokens 32'.");
                            return ExitCode::from(2);
                        };
                        max_tokens = v.clamp(1, 512);
                        i += 1;
                    }
                    "--temp" => {
                        let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f32>().ok()) else {
                            eprintln!("Error: '--temp' requires a float >= 0.0.\nWhy: missing or invalid temperature.\nFix: pass e.g. '--temp 0.6'.");
                            return ExitCode::from(2);
                        };
                        temperature = v.max(0.0);
                        i += 1;
                    }
                    "--top-p" => {
                        let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f32>().ok()) else {
                            eprintln!("Error: '--top-p' requires a float in (0.0, 1.0].\nWhy: missing or invalid top-p.\nFix: pass e.g. '--top-p 0.95'.");
                            return ExitCode::from(2);
                        };
                        top_p = v.clamp(0.01, 1.0);
                        i += 1;
                    }
                    "--seed" => {
                        let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                            eprintln!("Error: '--seed' requires an unsigned integer.\nWhy: missing or invalid RNG seed.\nFix: pass e.g. '--seed 42'.");
                            return ExitCode::from(2);
                        };
                        seed = v;
                        i += 1;
                    }
                    other if other.starts_with("--") => {
                        eprintln!("Error: unknown flag '{other}' for 'generate'.\nWhy: unrecognized option.\nFix: valid flags are --max-tokens, --quant, --think, --temp, --top-p, --seed, --json, --no-pld.");
                        return ExitCode::from(2);
                    }
                    other => positionals.push(other),
                }
                i += 1;
            }
            let (Some(&dir_arg), Some(&prompt)) = (positionals.first(), positionals.get(1)) else {
                eprintln!("Error: missing model dir or prompt.\nWhy: 'generate' requires <dir> <prompt> [--max-tokens N] [--think] [--temp F] [--top-p F] [--seed U] [--json].\nFix: run 'thinking-core generate ~/.thinking-core/models/SmolLM3-3B \"2+2=\" --max-tokens 32'.");
                return ExitCode::from(2);
            };
            if let Some(pos_max) = positionals.get(2).and_then(|s| s.parse::<usize>().ok()) {
                max_tokens = pos_max.clamp(1, 512);
            }
            let _ = (max_tokens, quant_str, pld);
            let dir = Path::new(dir_arg);
            let t0 = Instant::now();
            let tok = match load_tokenizer_from_dir(dir) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("Error: {e}");
                    return ExitCode::from(1);
                }
            };
            let formatted = format_smollm3_chat(None, prompt, enable_thinking);
            let prompt_ids = tok.encode(&formatted);
            if prompt_ids.is_empty() {
                eprintln!("Error: prompt encoded to 0 tokens.");
                return ExitCode::from(2);
            }
            let sampler = thinking_core::engine::sampler::SamplingParams {
                temperature,
                top_p,
                seed,
            };

            #[cfg(feature = "rocm")]
            {
                use thinking_core::backend_rocm::{GpuWorkspace, RocmBackend};
                use thinking_core::engine::sampler::sample_next_token;
                use thinking_core::shell::model_loader::{load_gpu_resident, GpuQuantMode};

                let quant_mode = if quant_str == "q4" { GpuQuantMode::Q4 } else { GpuQuantMode::Bf16 };
                let gpu = match RocmBackend::new() {
                    Ok(g) => g,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let mut model = match load_gpu_resident(dir, 16, 1, None, quant_mode) {
                    Ok(m) => m,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let load_s = t0.elapsed().as_secs_f64();
                let vram_gb = model.total_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
                eprintln!(
                    "[rocm] loaded {} on {} ({:.2} GiB VRAM) in {:.2}s | prompt_tokens={} | think={} | temp={:.2}",
                    model.config.id,
                    gpu.device_info().name,
                    vram_gb,
                    load_s,
                    prompt_ids.len(),
                    enable_thinking,
                    sampler.temperature
                );

                let max_seq = (prompt_ids.len() + max_tokens + 64).max(256);
                let mut caches = match model.new_gpu_kv_caches(max_seq) {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let mut ws = match GpuWorkspace::allocate(&model.config, prompt_ids.len().max(5)) {
                    Ok(w) => w,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };

                let greedy = sampler.temperature <= 0.0;
                let decode_graph = if greedy && model.can_graph_decode() {
                    model.capture_decode_graph(&gpu, &mut caches, &ws).ok()
                } else {
                    None
                };
                let t_prefill = Instant::now();
                let next_id = if greedy {
                    match model.forward_step_gpu_argmax(&gpu, &prompt_ids, 0, &mut caches, &mut ws)
                    {
                        Ok(id) => id,
                        Err(e) => {
                            eprintln!("Error: {e}");
                            return ExitCode::from(1);
                        }
                    }
                } else {
                    match model.forward_last_logits_gpu(&gpu, &prompt_ids, 0, &mut caches, &mut ws)
                    {
                        Ok(logits) => match sample_next_token(&logits, &sampler, 0) {
                            Ok(id) => id,
                            Err(e) => {
                                eprintln!("Error: {e}");
                                return ExitCode::from(1);
                            }
                        },
                        Err(e) => {
                            eprintln!("Error: {e}");
                            return ExitCode::from(1);
                        }
                    }
                };
                let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
                let pos = prompt_ids.len();
                let eos = model.config.eos_token_id;
                let t_decode = Instant::now();
                let (generated, pld_drafted, pld_accepted) = if greedy && pld {
                    use thinking_core::backend_rocm::GpuGreedySpecBackend;
                    use thinking_core::engine::spec_decode::run_greedy_speculative;
                    let mut spec_backend = GpuGreedySpecBackend {
                        model: &mut model,
                        gpu: &gpu,
                        caches: &mut caches,
                        ws: &mut ws,
                        decode_graph: decode_graph.as_ref(),
                    };
                    let spec = match run_greedy_speculative(
                        &mut spec_backend,
                        &prompt_ids,
                        next_id,
                        pos,
                        max_tokens,
                        4,
                        eos,
                    ) {
                        Ok(s) => s,
                        Err(e) => {
                            eprintln!("Error: {e}");
                            return ExitCode::from(1);
                        }
                    };
                    (spec.tokens, spec.stats.drafted, spec.stats.accepted)
                } else if greedy {
                    let mut generated = Vec::with_capacity(max_tokens);
                    let mut next = next_id;
                    let mut p = pos;
                    for step in 0..max_tokens {
                        if next == eos {
                            break;
                        }
                        generated.push(next);
                        if step + 1 < max_tokens {
                            next = match &decode_graph {
                                Some(g) => match model.forward_decode_graphed(
                                    next,
                                    p,
                                    &mut caches,
                                    &ws,
                                    g,
                                ) {
                                    Ok(id) => id,
                                    Err(e) => {
                                        eprintln!("Error: {e}");
                                        return ExitCode::from(1);
                                    }
                                },
                                None => match model.forward_step_gpu_argmax(
                                    &gpu,
                                    &[next],
                                    p,
                                    &mut caches,
                                    &mut ws,
                                ) {
                                    Ok(id) => id,
                                    Err(e) => {
                                        eprintln!("Error: {e}");
                                        return ExitCode::from(1);
                                    }
                                },
                            };
                            p += 1;
                        }
                    }
                    (generated, 0, 0)
                } else {
                    let mut generated = Vec::with_capacity(max_tokens);
                    let mut next = next_id;
                    let mut p = pos;
                    for step in 0..max_tokens {
                        if next == eos {
                            break;
                        }
                        generated.push(next);
                        if step + 1 < max_tokens {
                            next = match model.forward_last_logits_gpu(
                                &gpu,
                                &[next],
                                p,
                                &mut caches,
                                &mut ws,
                            ) {
                                Ok(logits) => match sample_next_token(&logits, &sampler, step + 1) {
                                    Ok(id) => id,
                                    Err(e) => {
                                        eprintln!("Error: {e}");
                                        return ExitCode::from(1);
                                    }
                                },
                                Err(e) => {
                                    eprintln!("Error: {e}");
                                    return ExitCode::from(1);
                                }
                            };
                            p += 1;
                        }
                    }
                    (generated, 0, 0)
                };
                let decode_s = t_decode.elapsed().as_secs_f64().max(1e-6);
                let tok_s = generated.len() as f64 / decode_s;
                let text = tok.decode(&generated, true);
                if json_mode {
                    println!(
                        "{{\"model\":\"{}\",\"quant\":\"{}\",\"text\":\"{}\",\"tokens\":{},\"prefill_ms\":{:.1},\"tok_per_sec\":{:.2},\"vram_gib\":{:.2},\"hip_graph\":{},\"pld_drafted\":{},\"pld_accepted\":{}}}",
                        json_escape(&model.config.id),
                        quant_str,
                        json_escape(&text),
                        generated.len(),
                        prefill_ms,
                        tok_s,
                        vram_gb,
                        decode_graph.is_some(),
                        pld_drafted,
                        pld_accepted,
                    );
                } else {
                    println!("{text}");
                    eprintln!(
                        "[rocm] quant={} | prefill={:.1}ms | generated={} tokens | {:.2} tok/s | hip_graph={}",
                        quant_str,
                        prefill_ms,
                        generated.len(),
                        tok_s,
                        decode_graph.is_some()
                    );
                }
                ExitCode::SUCCESS
            }

            #[cfg(not(feature = "rocm"))]
            {
                use thinking_core::engine::sampler::sample_next_token;
                use thinking_core::shell::model_loader::load_thinking_core_f32;
                let backend = CpuBackend;
                let mut model = match load_thinking_core_f32(dir, 16, 1, Some(2)) {
                    Ok(m) => m,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let mut caches = model.new_kv_caches();
                let emb = match model.embed_token_ids(&prompt_ids) {
                    Ok(e) => e,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let logits = match model.forward_with_kv_caches(&backend, &emb, 0, &mut caches) {
                    Ok(l) => l,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let last_row = &logits.data[(logits.rows - 1) * logits.cols..];
                let next_id = sample_next_token(last_row, &sampler, 0).unwrap_or(0);
                let text = tok.decode(&[next_id], true);
                if json_mode {
                    println!(
                        "{{\"model\":\"{}\",\"text\":\"{}\",\"tokens\":1,\"mode\":\"cpu-preview\"}}",
                        json_escape(&model.config.id),
                        json_escape(&text),
                    );
                } else {
                    println!("{text}");
                    eprintln!(
                        "[cpu-preview] loaded 2 layers in {:.2}s (rebuild with --features rocm for full 36-layer GPU inference)",
                        t0.elapsed().as_secs_f64()
                    );
                }
                ExitCode::SUCCESS
            }
        }
        other => {
            eprintln!("Error: unknown command '{other}'.");
            eprintln!("Why: '{other}' is not a recognized thinking-core subcommand.");
            eprintln!("Fix: run 'thinking-core --help' to list valid commands.");
            ExitCode::from(2)
        }
    }
}
