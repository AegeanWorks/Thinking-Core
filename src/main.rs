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
    println!("  eval <dir> [opts]               Run held-out math + Rust + KL + tok/s scorecard (--profile full|fast --quant q4|bf16 --experts P --think --json)");
    println!("  self-improve <dir> [opts]       Run Train self-play + GPU LoRA + Validation McNemar gate (--profile full|fast --baseline P --steps N --lr F --min-tps F --search-waves N --grow-rank R --gate-external SUITE=TSV --confirm-baseline FILE --json)");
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
                    Err(e) => (false, "rocm-unavailable", e, 0.0, 0.0),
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
        "grow-experts" => {
            use thinking_core::model::expert_merge::grow_expert_checkpoint;
            use thinking_core::shell::expert_store::{load_expert_checkpoint, save_expert_checkpoint};
            let mut input: Option<PathBuf> = None;
            let mut out: Option<PathBuf> = None;
            let mut slots = 1usize;
            let mut additive = false;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--json" => i += 1,
                    "--additive" => {
                        additive = true;
                        i += 1;
                    }
                    "--in" | "--out" => {
                        let Some(v) = args.get(i + 1) else {
                            eprintln!("Error: missing path for '{}'.\nWhy: 'grow-experts' needs --in and --out.\nFix: pass '--in <file> --out <file> --slots 1 --additive'.", args[i]);
                            return ExitCode::from(2);
                        };
                        let slot = if args[i] == "--in" { &mut input } else { &mut out };
                        *slot = Some(PathBuf::from(v));
                        i += 2;
                    }
                    "--slots" => {
                        let Some(raw) = args.get(i + 1) else {
                            eprintln!("Error: missing value for '--slots'.\nWhy: expected a positive integer.\nFix: pass '--slots 1'.");
                            return ExitCode::from(2);
                        };
                        let Some(v) = raw.parse::<usize>().ok().filter(|v| (1..=8).contains(v)) else {
                            eprintln!("Error: invalid '--slots' value '{raw}'.\nWhy: expected 1..=8.\nFix: pass '--slots 1'.");
                            return ExitCode::from(2);
                        };
                        slots = v;
                        i += 2;
                    }
                    other => {
                        eprintln!("Error: unrecognized argument '{other}'.\nWhy: 'grow-experts' accepts --in, --out, --slots, --additive and --json.");
                        return ExitCode::from(2);
                    }
                }
            }
            let (Some(input), Some(out)) = (input, out) else {
                eprintln!("Error: missing checkpoint path.\nWhy: 'grow-experts' needs --in and --out.\nFix: run 'thinking-core grow-experts --in wave33.tc --out grown.tc --slots 1 --additive'.");
                return ExitCode::from(2);
            };
            let run = (|| -> Result<usize, String> {
                let ck = load_expert_checkpoint(&input)?.ok_or_else(|| format!("No expert checkpoint at '{}'.", input.display()))?;
                let grown = grow_expert_checkpoint(&ck, slots, additive)?;
                save_expert_checkpoint(&out, &grown)?;
                Ok(grown.banks.first().map(|b| b.bank.experts.len()).unwrap_or(0))
            })();
            match run {
                Ok(total) => {
                    if json_mode {
                        println!("{{\"out\":\"{}\",\"experts\":{},\"added\":{},\"additive\":{}}}", json_escape(&out.display().to_string()), total, slots, additive);
                    } else {
                        println!("GrowExperts out={} slots={} additive={}", out.display(), total, additive);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        "zero-experts" => {
            use thinking_core::model::expert_merge::zero_expert_checkpoint;
            use thinking_core::shell::expert_store::{load_expert_checkpoint, save_expert_checkpoint};
            let mut input: Option<PathBuf> = None;
            let mut out: Option<PathBuf> = None;
            let mut rank = 1usize;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--json" => i += 1,
                    "--in" | "--out" => {
                        let Some(v) = args.get(i + 1) else {
                            eprintln!("Error: missing path for '{}'.\nWhy: 'zero-experts' needs --in and --out.\nFix: pass '--in <file> --out <file> --rank 1'.", args[i]);
                            return ExitCode::from(2);
                        };
                        let slot = if args[i] == "--in" { &mut input } else { &mut out };
                        *slot = Some(PathBuf::from(v));
                        i += 2;
                    }
                    "--rank" => {
                        let Some(raw) = args.get(i + 1) else {
                            eprintln!("Error: missing value for '--rank'.\nWhy: expected 1..=64.\nFix: pass '--rank 1'.");
                            return ExitCode::from(2);
                        };
                        let Some(v) = raw.parse::<usize>().ok().filter(|v| (1..=64).contains(v)) else {
                            eprintln!("Error: invalid '--rank' value '{raw}'.\nWhy: expected 1..=64.\nFix: pass '--rank 1'.");
                            return ExitCode::from(2);
                        };
                        rank = v;
                        i += 2;
                    }
                    other => {
                        eprintln!("Error: unrecognized argument '{other}'.\nWhy: 'zero-experts' accepts --in, --out, --rank and --json.\nFix: run 'thinking-core zero-experts --in <file> --out <file> --rank 1'.");
                        return ExitCode::from(2);
                    }
                }
            }
            let (Some(input), Some(out)) = (input, out) else {
                eprintln!("Error: missing checkpoint path.\nWhy: 'zero-experts' needs --in and --out.\nFix: pass '--in wave33.tc --out zero.tc --rank 1'.");
                return ExitCode::from(2);
            };
            let run = (|| -> Result<usize, String> {
                let ck = load_expert_checkpoint(&input)?.ok_or_else(|| format!("No expert checkpoint at '{}'.", input.display()))?;
                let zero = zero_expert_checkpoint(&ck, rank)?;
                save_expert_checkpoint(&out, &zero)?;
                Ok(zero.banks.len())
            })();
            match run {
                Ok(banks) => {
                    if json_mode {
                        println!("{{\"out\":\"{}\",\"banks\":{},\"rank\":{},\"delta\":\"zero\"}}", json_escape(&out.display().to_string()), banks, rank);
                    } else {
                        println!("ZeroExperts out={} banks={} rank={} delta=zero", out.display(), banks, rank);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        "compact-experts" => {
            use thinking_core::model::expert_checkpoint::ExpertCheckpoint;
            use thinking_core::model::expert_merge::compact_expert_checkpoint;
            use thinking_core::shell::expert_store::{load_expert_checkpoint, save_expert_checkpoint};

            let mut input: Option<PathBuf> = None;
            let mut out: Option<PathBuf> = None;
            let mut rank = 16usize;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--json" => i += 1,
                    "--in" | "--out" => {
                        let Some(v) = args.get(i + 1) else {
                            eprintln!("Error: missing path for '{}'.\nWhy: 'compact-experts' needs --in and --out.\nFix: pass '--in <file> --out <file> --rank 16'.", args[i]);
                            return ExitCode::from(2);
                        };
                        let slot = if args[i] == "--in" { &mut input } else { &mut out };
                        *slot = Some(PathBuf::from(v));
                        i += 2;
                    }
                    "--rank" => {
                        let Some(raw) = args.get(i + 1) else {
                            eprintln!("Error: missing value for '--rank'.\nWhy: expected an integer in 1..=64.\nFix: pass '--rank 16'.");
                            return ExitCode::from(2);
                        };
                        let Some(v) = raw.parse::<usize>().ok().filter(|v| (1..=64).contains(v)) else {
                            eprintln!("Error: invalid '--rank' value '{raw}'.\nWhy: expected 1..=64.\nFix: pass '--rank 16'.");
                            return ExitCode::from(2);
                        };
                        rank = v;
                        i += 2;
                    }
                    other => {
                        eprintln!("Error: unrecognized argument '{other}'.\nWhy: 'compact-experts' accepts --in, --out, --rank and --json.\nFix: run 'thinking-core compact-experts --in <file> --out <file> --rank 16'.");
                        return ExitCode::from(2);
                    }
                }
            }
            let (Some(input), Some(out)) = (input, out) else {
                eprintln!("Error: missing checkpoint path.\nWhy: 'compact-experts' needs --in and --out.\nFix: run 'thinking-core compact-experts --in wave33.tc --out wave33_r16.tc --rank 16'.");
                return ExitCode::from(2);
            };
            let run = (|| -> Result<ExpertCheckpoint, String> {
                let ck = load_expert_checkpoint(&input)?.ok_or_else(|| format!("No expert checkpoint at '{}'.", input.display()))?;
                let compacted = compact_expert_checkpoint(&ck, rank)?;
                save_expert_checkpoint(&out, &compacted)?;
                Ok(compacted)
            })();
            match run {
                Ok(compacted) => {
                    let rank_max = compacted.banks.iter().map(|r| r.bank.rank).max().unwrap_or(0);
                    if json_mode {
                        println!("{{\"out\":\"{}\",\"banks\":{},\"rank\":{}}}", json_escape(&out.display().to_string()), compacted.banks.len(), rank_max);
                    } else {
                        println!("CompactExperts out={} banks={} rank={}", out.display(), compacted.banks.len(), rank_max);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        "fuse-experts" => {
            use thinking_core::model::expert_checkpoint::ExpertCheckpoint;
            use thinking_core::model::expert_merge::fuse_expert_checkpoints;
            use thinking_core::shell::expert_store::{load_expert_checkpoint, save_expert_checkpoint};

            let mut base: Option<PathBuf> = None;
            let mut a: Option<PathBuf> = None;
            let mut b: Option<PathBuf> = None;
            let mut out: Option<PathBuf> = None;
            let mut weight_a = 0.5f32;
            let mut weight_b = 0.5f32;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--json" => i += 1,
                    "--base" | "--a" | "--b" | "--out" => {
                        let Some(v) = args.get(i + 1) else {
                            eprintln!("Error: missing path for '{}'.\nWhy: 'fuse-experts' needs three checkpoints and an output path.\nFix: pass '--base <file> --a <file> --b <file> --out <file>'.", args[i]);
                            return ExitCode::from(2);
                        };
                        let slot = match args[i].as_str() {
                            "--base" => &mut base,
                            "--a" => &mut a,
                            "--b" => &mut b,
                            _ => &mut out,
                        };
                        *slot = Some(PathBuf::from(v));
                        i += 2;
                    }
                    "--weight-a" | "--weight-b" => {
                        let Some(raw) = args.get(i + 1) else {
                            eprintln!("Error: missing value for '{}'.\nWhy: expected a finite float.\nFix: pass e.g. '--weight-a 0.5'.", args[i]);
                            return ExitCode::from(2);
                        };
                        let Some(v) = raw.parse::<f32>().ok().filter(|v| v.is_finite()) else {
                            eprintln!("Error: invalid float '{raw}' for '{}'.\nWhy: expected a finite float.\nFix: pass e.g. '--weight-a 0.5'.", args[i]);
                            return ExitCode::from(2);
                        };
                        if args[i] == "--weight-a" {
                            weight_a = v;
                        } else {
                            weight_b = v;
                        }
                        i += 2;
                    }
                    other => {
                        eprintln!("Error: unrecognized argument '{other}'.\nWhy: 'fuse-experts' accepts --base, --a, --b, --out, --weight-a, --weight-b and --json.\nFix: run 'thinking-core fuse-experts --help'.");
                        return ExitCode::from(2);
                    }
                }
            }
            let (Some(base), Some(a), Some(b), Some(out)) = (base, a, b, out) else {
                eprintln!("Error: missing checkpoint path.\nWhy: 'fuse-experts' needs --base, --a, --b and --out.\nFix: run 'thinking-core fuse-experts --base wave14.tc --a cand1.tc --b cand2.tc --out fused.tc'.");
                return ExitCode::from(2);
            };
            let load = |path: &Path| -> Result<ExpertCheckpoint, String> {
                load_expert_checkpoint(path)?.ok_or_else(|| {
                    format!(
                        "No expert checkpoint at '{}'.\nWhy: the path is missing or empty.\nFix: pass an existing experts.tc file.",
                        path.display()
                    )
                })
            };
            let run = (|| -> Result<ExpertCheckpoint, String> {
                let base_ck = load(&base)?;
                let a_ck = load(&a)?;
                let b_ck = load(&b)?;
                let fused = fuse_expert_checkpoints(&base_ck, &a_ck, &b_ck, weight_a, weight_b)?;
                save_expert_checkpoint(&out, &fused)?;
                Ok(fused)
            })();
            match run {
                Ok(fused) => {
                    let rank_max = fused.banks.iter().map(|r| r.bank.rank).max().unwrap_or(0);
                    if json_mode {
                        println!(
                            "{{\"out\":\"{}\",\"banks\":{},\"rank_max\":{},\"weight_a\":{:.6},\"weight_b\":{:.6}}}",
                            json_escape(&out.display().to_string()),
                            fused.banks.len(),
                            rank_max,
                            weight_a,
                            weight_b
                        );
                    } else {
                        println!(
                            "FusedExperts out={} banks={} rank_max={} weight_a={:.4} weight_b={:.4}",
                            out.display(),
                            fused.banks.len(),
                            rank_max,
                            weight_a,
                            weight_b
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
        "eval" => {
            let mut dir_arg: Option<String> = None;
            let mut quant_str = "q4";
            let mut experts_path: Option<PathBuf> = None;
            let mut suite_path: Option<PathBuf> = None;
            let mut split = thinking_core::eval::benchmark::EvalSplit::Validation;
            let mut save_outcomes: Option<PathBuf> = None;
            let mut audit_log_path: Option<PathBuf> = None;
            let mut compare_path: Option<PathBuf> = None;
            let mut compare_files: Option<(PathBuf, PathBuf)> = None;
            let mut compare_categories: Option<(PathBuf, PathBuf)> = None;
            let mut alpha: f64 = 0.05;
            let mut comparisons: usize = 1;
            let mut think = false;
            let mut math_count: usize = 20;
            let mut nl_math_count: usize = 0;
            let mut refactor_count: usize = 0;
            let mut test_author_count: usize = 0;
            let mut repo_patch_count: usize = 0;
            let mut long_doc_count: usize = 0;
            let mut schema_count: usize = 0;
            let mut reasoning_count: usize = 20;
            let mut pair_count: usize = 20;
            let mut code_count: usize = 15;
            let mut code_set = false;
            let mut polyglot_count: usize = 36;
            let mut polyglot_set = false;
            let mut repo_count: usize = 6;
            let mut repo_set = false;
            let mut repo_proc_count: usize = 0;
            let mut context_count: usize = 24;
            let mut context_set = false;
            let mut anvil_count: usize = 68;
            let mut repair_turns: usize = 0;
            let mut max_tokens: usize = 256;
            let mut max_tokens_set = false;
            // Apply the preset before parsing so any explicit flag, wherever it appears,
            // overrides the selected profile.
            let mut profile_set = false;
            if let Some(p) = args.iter().rposition(|a| a == "--profile") {
                let Some(prof) = args.get(p + 1).map(String::as_str) else {
                    eprintln!("Error: '--profile' requires 'full' or 'fast'.\nWhy: missing profile name.\nFix: pass '--profile full' or '--profile fast'.");
                    return ExitCode::from(2);
                };
                let Some(preset) = thinking_core::eval::profile::profile_preset(prof) else {
                    eprintln!("Error: unknown '--profile' value '{prof}'.\nWhy: expected 'full' or 'fast'.\nFix: pass '--profile full' or '--profile fast'.");
                    return ExitCode::from(2);
                };
                math_count = preset.eval.math;
                reasoning_count = preset.eval.reasoning;
                pair_count = preset.eval.pairs;
                code_count = preset.eval.code;
                code_set = true;
                polyglot_count = preset.eval.polyglot;
                polyglot_set = true;
                repo_count = preset.eval.repo;
                repo_set = true;
                context_count = preset.eval.context;
                context_set = true;
                anvil_count = preset.eval.anvil;
                max_tokens = preset.eval.max_tokens;
                profile_set = true;
            }
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--json" => {}
                    "--think" => think = true,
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
                    "--experts" => {
                        let Some(p) = args.get(i + 1) else {
                            eprintln!("Error: '--experts' requires a checkpoint path.\nWhy: missing path.\nFix: pass '--experts experts.tc'.");
                            return ExitCode::from(2);
                        };
                        experts_path = Some(PathBuf::from(p));
                        i += 1;
                    }
                    "--suite" => {
                        let Some(p) = args.get(i + 1) else {
                            eprintln!("Error: '--suite' requires a JSONL file path.\nWhy: missing path.\nFix: pass '--suite benchmark.jsonl'.");
                            return ExitCode::from(2);
                        };
                        suite_path = Some(PathBuf::from(p));
                        i += 1;
                    }
                    "--split" => {
                        let Some(s) = args.get(i + 1).map(|x| x.as_str()) else {
                            eprintln!("Error: '--split' requires val|test|all|train.\nWhy: missing split name.\nFix: pass '--split val' or '--split test'.");
                            return ExitCode::from(2);
                        };
                        split = match s {
                            "val" => thinking_core::eval::benchmark::EvalSplit::Validation,
                            "test" => thinking_core::eval::benchmark::EvalSplit::LockedTest,
                            "all" => thinking_core::eval::benchmark::EvalSplit::AllHeldOut,
                            "train" => thinking_core::eval::benchmark::EvalSplit::Train,
                            other => {
                                eprintln!("Error: invalid '--split' value '{other}'.\nWhy: expected val|test|all|train.\nFix: pass '--split val'.");
                                return ExitCode::from(2);
                            }
                        };
                        i += 1;
                    }
                    "--comparisons" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()).filter(|&n| n >= 1) else {
                            eprintln!("Error: '--comparisons' requires an integer >= 1.\nWhy: invalid Bonferroni comparison count.\nFix: pass e.g. '--comparisons 10'.");
                            return ExitCode::from(2);
                        };
                        comparisons = n;
                        i += 1;
                    }
                    "--save-outcomes" => {
                        let Some(p) = args.get(i + 1) else {
                            eprintln!("Error: '--save-outcomes' requires a file path.\nWhy: missing path.\nFix: pass '--save-outcomes wave0.tsv'.");
                            return ExitCode::from(2);
                        };
                        save_outcomes = Some(PathBuf::from(p));
                        i += 1;
                    }
                    "--audit-log" => {
                        let Some(p) = args.get(i + 1) else {
                            eprintln!("Error: '--audit-log' requires a file path.\nWhy: missing path.\nFix: pass '--audit-log locked_test_log.tsv'.");
                            return ExitCode::from(2);
                        };
                        audit_log_path = Some(PathBuf::from(p));
                        i += 1;
                    }
                    "--compare" => {
                        let Some(p) = args.get(i + 1) else {
                            eprintln!("Error: '--compare' requires a baseline outcomes file.\nWhy: missing path.\nFix: pass '--compare wave0.tsv'.");
                            return ExitCode::from(2);
                        };
                        compare_path = Some(PathBuf::from(p));
                        i += 1;
                    }
                    "--compare-categories" => {
                        let (Some(a), Some(b)) = (args.get(i + 1), args.get(i + 2)) else {
                            eprintln!("Error: '--compare-categories' requires two outcomes files.\nWhy: missing paths.\nFix: pass '--compare-categories base.tsv cand.tsv'.");
                            return ExitCode::from(2);
                        };
                        compare_categories = Some((PathBuf::from(a), PathBuf::from(b)));
                        i += 2;
                    }
                    "--compare-files" => {
                        let (Some(a), Some(b)) = (args.get(i + 1), args.get(i + 2)) else {
                            eprintln!("Error: '--compare-files' requires two outcomes files.\nWhy: missing paths.\nFix: pass '--compare-files base.tsv cand.tsv'.");
                            return ExitCode::from(2);
                        };
                        compare_files = Some((PathBuf::from(a), PathBuf::from(b)));
                        i += 2;
                    }
                    "--alpha" => {
                        let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()).filter(|v| v.is_finite() && *v > 0.0 && *v < 1.0) else {
                            eprintln!("Error: '--alpha' requires a finite number in (0, 1).\nWhy: invalid McNemar significance level.\nFix: pass e.g. '--alpha 0.05'.");
                            return ExitCode::from(2);
                        };
                        alpha = v;
                        i += 1;
                    }
                    "--math" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--math' requires an integer.\nWhy: invalid puzzle count.\nFix: pass e.g. '--math 20'.");
                            return ExitCode::from(2);
                        };
                        math_count = n.min(200);
                        i += 1;
                    }
                    "--nlmath" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--nlmath' requires an integer.\nWhy: invalid natural-language math count.\nFix: pass e.g. '--nlmath 30'.");
                            return ExitCode::from(2);
                        };
                        nl_math_count = n.min(200);
                        i += 1;
                    }
                    "--refactor" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--refactor' requires an integer.\nWhy: invalid refactor task count.\nFix: pass e.g. '--refactor 20'.");
                            return ExitCode::from(2);
                        };
                        refactor_count = n.min(20);
                        i += 1;
                    }
                    "--testauthor" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--testauthor' requires an integer.\nWhy: invalid test-authoring task count.\nFix: pass e.g. '--testauthor 20'.");
                            return ExitCode::from(2);
                        };
                        test_author_count = n.min(20);
                        i += 1;
                    }
                    "--repopatch" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--repopatch' requires an integer.\nWhy: invalid repo-patch task count.\nFix: pass e.g. '--repopatch 40'.");
                            return ExitCode::from(2);
                        };
                        repo_patch_count = n.min(40);
                        i += 1;
                    }
                    "--longdoc" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--longdoc' requires an integer.\nWhy: invalid long-document task count.\nFix: pass e.g. '--longdoc 25'.");
                            return ExitCode::from(2);
                        };
                        long_doc_count = n.min(25);
                        i += 1;
                    }
                    "--schema" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--schema' requires an integer.\nWhy: invalid schema task count.\nFix: pass e.g. '--schema 25'.");
                            return ExitCode::from(2);
                        };
                        schema_count = n.min(25);
                        i += 1;
                    }
                    "--reasoning" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--reasoning' requires an integer.\nWhy: invalid reasoning puzzle count.\nFix: pass e.g. '--reasoning 50'.");
                            return ExitCode::from(2);
                        };
                        reasoning_count = n.min(200);
                        i += 1;
                    }
                    "--pairs" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--pairs' requires an integer.\nWhy: invalid pair count.\nFix: pass e.g. '--pairs 10'.");
                            return ExitCode::from(2);
                        };
                        pair_count = n.min(100);
                        i += 1;
                    }
                    "--code" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--code' requires an integer.\nWhy: invalid coding task count.\nFix: pass e.g. '--code 15'.");
                            return ExitCode::from(2);
                        };
                        code_count = n.min(30);
                        code_set = true;
                        i += 1;
                    }
                    "--polyglot" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--polyglot' requires an integer.\nWhy: invalid polyglot task count.\nFix: pass e.g. '--polyglot 36'.");
                            return ExitCode::from(2);
                        };
                        polyglot_count = n.min(72);
                        polyglot_set = true;
                        i += 1;
                    }
                    "--repo" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--repo' requires an integer.\nWhy: invalid mini-repo task count.\nFix: pass e.g. '--repo 6'.");
                            return ExitCode::from(2);
                        };
                        repo_count = n.min(12);
                        repo_set = true;
                        i += 1;
                    }
                    "--repo-proc" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--repo-proc' requires an integer.\nWhy: invalid procedural repo task count.\nFix: pass e.g. '--repo-proc 24'.");
                            return ExitCode::from(2);
                        };
                        repo_proc_count = n.min(240);
                        i += 1;
                    }
                    "--repair-turns" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--repair-turns' requires an integer (0 or 1).\nWhy: invalid repair turn count.\nFix: pass '--repair-turns 1'.");
                            return ExitCode::from(2);
                        };
                        repair_turns = n.min(1);
                        i += 1;
                    }
                    "--context" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--context' requires an integer.\nWhy: invalid context-retrieval task count.\nFix: pass e.g. '--context 24'.");
                            return ExitCode::from(2);
                        };
                        context_count = n.min(60);
                        context_set = true;
                        i += 1;
                    }
                    "--anvil" | "--ood" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--anvil'/'--ood' requires an integer.\nWhy: invalid OOD task count.\nFix: pass e.g. '--anvil 68' or '--ood 68'.");
                            return ExitCode::from(2);
                        };
                        anvil_count = n.min(135);
                        i += 1;
                    }
                    "--profile" => {
                        // Validated and applied in the prescan above.
                        i += 1;
                    }
                    "--max-tokens" => {
                        let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                            eprintln!("Error: '--max-tokens' requires an integer.\nWhy: invalid token limit.\nFix: pass e.g. '--max-tokens 256'.");
                            return ExitCode::from(2);
                        };
                        max_tokens = n.clamp(16, 2048);
                        max_tokens_set = true;
                        i += 1;
                    }
                    other if other.starts_with("--") => {
                        eprintln!("Error: unknown flag '{other}' for 'eval'.\nWhy: unrecognized option.\nFix: valid flags are --quant, --experts, --split, --suite, --think, --profile, --math, --reasoning, --pairs, --code, --polyglot, --repo, --repo-proc, --context, --anvil, --ood, --repair-turns, --max-tokens, --save-outcomes, --audit-log, --compare, --compare-files, --alpha, --comparisons, --json.");
                        return ExitCode::from(2);
                    }
                    other => dir_arg = Some(other.to_string()),
                }
                i += 1;
            }
            if profile_set && split == thinking_core::eval::benchmark::EvalSplit::AllHeldOut {
                eprintln!("[eval] note: --profile pins the Validation task counts; --split all keeps those counts instead of doubling them per split.");
            }
            if split == thinking_core::eval::benchmark::EvalSplit::AllHeldOut {
                if !code_set {
                    code_count = 30;
                }
                if !polyglot_set {
                    polyglot_count = 72;
                }
                if !repo_set {
                    repo_count = 12;
                }
                if !context_set {
                    context_count = 48;
                }
            }
            if think && !max_tokens_set {
                max_tokens = 512;
            }
            if let Some((base_p, cand_p)) = compare_categories {
                use thinking_core::eval::benchmark::{
                    category_paired_changes, first_category_drop_beyond_ci,
                    format_category_breakdown_ci_line, summarize_outcomes_by_category,
                };
                use thinking_core::shell::eval_runner::load_eval_outcomes;
                let base = match load_eval_outcomes(&base_p) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let cand = match load_eval_outcomes(&cand_p) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let cats = summarize_outcomes_by_category(&cand);
                println!("candidate: {}", format_category_breakdown_ci_line(&cats));
                for (cat, imp, reg) in category_paired_changes(&base, &cand) {
                    println!("  {cat}: +{imp} / -{reg}");
                }
                if let Some((cat, before, after)) = first_category_drop_beyond_ci(&base, &cand) {
                    eprintln!(
                        "[gate] category '{cat}' dropped beyond its baseline 95% CI: {before} -> {after} passing"
                    );
                    return ExitCode::from(1);
                }
                println!("[gate] no category dropped beyond its baseline 95% CI");
                return ExitCode::from(0);
            }
            if let Some((base_p, cand_p)) = compare_files {
                use thinking_core::eval::mcnemar::mcnemar_by_task_id_adjusted;
                use thinking_core::shell::eval_runner::load_eval_outcomes;
                let base = match load_eval_outcomes(&base_p) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let cand = match load_eval_outcomes(&cand_p) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };
                match mcnemar_by_task_id_adjusted(&base, &cand, alpha, comparisons) {
                    Ok(rep) => {
                        if json_mode {
                            println!("{}", rep.to_json());
                        } else {
                            println!(
                                "McNemar (n={}): b(regress)={}, c(improve)={}, delta={:+.1}% (95% CI [{:+.1}%, {:+.1}%]), chi2={:.4}, p_one={:.5}, p_two={:.5}, alpha={:.4}, verdict={}",
                                rep.counts.total(), rep.counts.regressions, rep.counts.improvements,
                                rep.delta_rate * 100.0, rep.delta_ci_95.0 * 100.0, rep.delta_ci_95.1 * 100.0,
                                rep.chi2_corrected, rep.p_one_sided_improve, rep.p_two_sided, rep.alpha, rep.verdict.as_str()
                            );
                        }
                        return ExitCode::SUCCESS;
                    }
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                }
            }
            let Some(dir_str) = dir_arg else {
                eprintln!("Error: missing model directory.\nWhy: 'eval' requires a HuggingFace model directory (or '--compare-files <base> <cand>').\nFix: run 'thinking-core eval ~/.thinking-core/models/SmolLM3-3B --quant q4 --json'.");
                return ExitCode::from(2);
            };
            #[cfg(feature = "rocm")]
            {
                use thinking_core::eval::mcnemar::mcnemar_by_task_id_adjusted;
                use thinking_core::shell::eval_runner::rocm_eval::{run_gpu_eval, EvalOptions};
                use thinking_core::shell::eval_runner::{
                    append_eval_audit_log, load_eval_outcomes, save_eval_outcomes,
                };
                use thinking_core::shell::model_loader::GpuQuantMode;
                let experts_label = experts_path
                    .as_deref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "base".to_string());
                let opts = EvalOptions {
                    quant: if quant_str == "bf16" { GpuQuantMode::Bf16 } else { GpuQuantMode::Q4 },
                    experts_path,
                    suite_path,
                    split,
                    think,
                    math_count,
                    nl_math_count,
                    refactor_count,
                    test_author_count,
                    repo_patch_count,
                    long_doc_count,
                    schema_count,
                    reasoning_count,
                    pair_count,
                    code_count,
                    polyglot_count,
                    repo_count,
                    repo_proc_count,
                    context_count,
                    anvil_count,
                    repair_turns,
                    max_anvil_prompt_chars: None,
                    max_tokens,
                    skip_probes: false,
                };
                match run_gpu_eval(Path::new(&dir_str), &opts) {
                    Ok(out) => {
                        if let Some(save_p) = save_outcomes.as_deref() {
                            if let Err(e) = save_eval_outcomes(save_p, &out.outcomes) {
                                eprintln!("Error: {e}");
                                return ExitCode::from(1);
                            }
                        }
                        let mcnemar_rep = if let Some(cmp_p) = compare_path.as_deref() {
                            match load_eval_outcomes(cmp_p)
                                .and_then(|base| mcnemar_by_task_id_adjusted(&base, &out.outcomes, alpha, comparisons))
                            {
                                Ok(rep) => Some(rep),
                                Err(e) => {
                                    eprintln!("Error: {e}");
                                    return ExitCode::from(1);
                                }
                            }
                        } else {
                            None
                        };
                        let card = &out.scorecard;
                        let cats = thinking_core::eval::benchmark::summarize_outcomes_by_category(
                            &out.outcomes,
                        );
                        let pillars = thinking_core::eval::benchmark::summarize_outcomes_by_pillar(
                            &out.outcomes,
                        );
                        let subskills =
                            thinking_core::eval::benchmark::summarize_outcomes_by_subskill(
                                &out.outcomes,
                            );
                        let blocks =
                            thinking_core::eval::manifest::summarize_outcomes_by_block(
                                &out.outcomes,
                            );
                        let sources =
                            thinking_core::eval::manifest::summarize_outcomes_by_source(
                                &out.outcomes,
                            );
                        let audit_k = if let Some(log_p) = audit_log_path.as_deref() {
                            let total_ok = out.outcomes.iter().filter(|(_, ok)| *ok).count();
                            let split_name = match split {
                                thinking_core::eval::benchmark::EvalSplit::Train => "train",
                                thinking_core::eval::benchmark::EvalSplit::Validation => "val",
                                thinking_core::eval::benchmark::EvalSplit::LockedTest => "test",
                                thinking_core::eval::benchmark::EvalSplit::AllHeldOut => "all",
                            };
                            match append_eval_audit_log(
                                log_p,
                                split_name,
                                &card.model_id,
                                &experts_label,
                                total_ok,
                                out.outcomes.len(),
                                card.canary_kl,
                                mcnemar_rep.as_ref().map(|r| r.p_two_sided),
                            ) {
                                Ok(k) => Some((split_name, k)),
                                Err(e) => {
                                    eprintln!("Warning: audit log failed: {e}");
                                    None
                                }
                            }
                        } else {
                            None
                        };
                        if json_mode {
                            let base_json = card.to_json();
                            let trimmed = base_json.strip_suffix('}').unwrap_or(&base_json);
                            let cats_json =
                                thinking_core::eval::benchmark::format_category_breakdown_json(
                                    &cats,
                                );
                            let repair_json = if out.repair_total > 0 {
                                format!(
                                    ",\"repair_passed\":{},\"repair_total\":{}",
                                    out.repair_passed, out.repair_total
                                )
                            } else {
                                String::new()
                            };
                            let pillars_json =
                                thinking_core::eval::benchmark::format_category_breakdown_json(
                                    &pillars,
                                );
                            let subskills_json =
                                thinking_core::eval::benchmark::format_category_breakdown_json(
                                    &subskills,
                                );
                            let blocks_json =
                                thinking_core::eval::benchmark::format_category_breakdown_json(
                                    &blocks,
                                );
                            let sources_json =
                                thinking_core::eval::benchmark::format_category_breakdown_json(
                                    &sources,
                                );
                            if let Some(rep) = mcnemar_rep {
                                println!(
                                    "{trimmed},\"categories\":{cats_json},\"pillars\":{pillars_json},\"subskills\":{subskills_json},\"blocks\":{blocks_json},\"sources\":{sources_json}{repair_json},\"mcnemar\":{}}}",
                                    rep.to_json()
                                );
                            } else {
                                println!(
                                    "{trimmed},\"categories\":{cats_json},\"pillars\":{pillars_json},\"subskills\":{subskills_json},\"blocks\":{blocks_json},\"sources\":{sources_json}{repair_json}}}"
                                );
                            }
                        } else {
                            let anvil_part = if card.anvil_total > 0 {
                                format!(
                                    ", anvil={}/{} ({:.1}%)",
                                    card.anvil_passed,
                                    card.anvil_total,
                                    card.anvil_pass_rate() * 100.0
                                )
                            } else {
                                String::new()
                            };
                            println!(
                                "Eval {} ({}, think={}, experts={}): math={}/{} ({:.1}%), pairs={}/{}, code={}/{} ({:.1}%){}, truncated={}, canary_kl={:.5}, pure_no_pld={:.2} tok/s, avg_decode={:.2} tok/s",
                                card.model_id, card.quant, card.think_mode, card.active_experts,
                                card.math_passed, card.math_total, card.math_pass_rate() * 100.0,
                                card.pair_passed, card.pair_total,
                                card.code_passed, card.code_total, card.code_pass_rate() * 100.0,
                                anvil_part,
                                card.truncated_thoughts, card.canary_kl,
                                card.pure_no_pld_tok_per_sec, card.avg_decode_tok_per_sec
                            );
                            if !pillars.is_empty() {
                                let total_ok = out.outcomes.iter().filter(|(_, ok)| *ok).count();
                                let total_n = out.outcomes.len().max(1);
                                println!(
                                    "Pillars ({total_ok}/{total_n} = {:.1}%): {}",
                                    (total_ok as f64 / total_n as f64) * 100.0,
                                    thinking_core::eval::benchmark::format_pillar_breakdown_line(
                                        &pillars
                                    )
                                );
                            }
                            if !subskills.is_empty() {
                                println!(
                                    "Subskills: {}",
                                    thinking_core::eval::benchmark::format_category_breakdown_line(
                                        &subskills
                                    )
                                );
                            }
                            let anvil_blocks: Vec<(&'static str, usize, usize)> = blocks
                                .iter()
                                .filter(|(id, _, _)| id.starts_with("anvil-"))
                                .copied()
                                .collect();
                            if !anvil_blocks.is_empty() {
                                println!(
                                    "Anvil: {}",
                                    thinking_core::eval::benchmark::format_category_breakdown_line(
                                        &anvil_blocks
                                    )
                                );
                            }
                            if !sources.is_empty() {
                                println!(
                                    "Sources: {}",
                                    thinking_core::eval::benchmark::format_category_breakdown_line(
                                        &sources
                                    )
                                );
                            }
                            if !cats.is_empty() {
                                println!(
                                    "Categories: {}",
                                    thinking_core::eval::benchmark::format_category_breakdown_line(
                                        &cats
                                    )
                                );
                            }
                            if out.repair_total > 0 {
                                println!(
                                    "Repair@2 (failed polyglot): {}/{} ({:.1}%)",
                                    out.repair_passed,
                                    out.repair_total,
                                    (out.repair_passed as f64 / out.repair_total as f64) * 100.0
                                );
                            }
                            if let Some(rep) = mcnemar_rep {
                                println!(
                                    "McNemar (n={}): b(regress)={}, c(improve)={}, net={:+}, chi2={:.4}, p_one_improve={:.5}, p_two={:.5}, verdict={}",
                                    rep.counts.total(), rep.counts.regressions, rep.counts.improvements,
                                    rep.counts.net_gain(), rep.chi2_corrected,
                                    rep.p_one_sided_improve, rep.p_two_sided, rep.verdict.as_str()
                                );
                            }
                            if let Some((split_name, k)) = audit_k {
                                println!(
                                    "AuditLog: recorded {split_name} run #{k} (Bonferroni alpha/{k} = {:.5})",
                                    alpha / (k.max(1) as f64)
                                );
                            }
                        }
                        for f in &out.failures {
                            eprintln!("[eval-fail][{}] {}: {}", f.category, f.task_id, f.diagnostics);
                        }
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("Error: {e}");
                        ExitCode::from(1)
                    }
                }
            }
            #[cfg(not(feature = "rocm"))]
            {
                let _ = (dir_str, quant_str, experts_path, suite_path, split, save_outcomes, audit_log_path, compare_path, compare_categories, alpha, comparisons, think, math_count, nl_math_count, refactor_count, test_author_count, repo_patch_count, long_doc_count, schema_count, reasoning_count, pair_count, code_count, polyglot_count, repo_count, repo_proc_count, context_count, anvil_count, repair_turns, max_tokens);
                eprintln!("Error: 'eval' requires a ROCm-enabled build.\nWhy: live 3B held-out evaluation runs on GPU (use '--compare-files <base.tsv> <cand.tsv>' for offline McNemar tests).\nFix: build and run in WSL2 Ubuntu 24.04 with 'cargo build --release --features rocm'.");
                ExitCode::from(2)
            }
        }
        "self-improve" => {
            let mut dir_arg: Option<String> = None;
            let mut quant_str = "q4".to_string();
            let mut experts_path: Option<PathBuf> = None;
            let mut baseline_path: Option<PathBuf> = None;
            let mut suite_path: Option<PathBuf> = None;
            let mut load_traces_path: Option<PathBuf> = None;
            let mut save_traces_path: Option<PathBuf> = None;
            let mut save_cand_path: Option<PathBuf> = None;
            let mut save_cand_experts: Option<PathBuf> = None;
            let mut confirm_baseline: Option<PathBuf> = None;
            let mut cycles = 1usize;
            let mut search_waves = 0usize;
            let mut search_scale = 0.01f32;
            let mut grow_rank = 0usize;
            let mut external_gates: Vec<(PathBuf, PathBuf)> = Vec::new();
            let mut train_math = 8usize;
            let mut train_reasoning = 0usize;
            let mut train_offset = 0usize;
            let mut train_code = 4usize;
            let mut train_polyglot = 0usize;
            let mut train_repo = 0usize;
            let mut train_perturb = 0usize;
            let mut train_exact = 0usize;
            let mut train_context = 0usize;
            let mut samples = 2usize;
            let mut steps = 12usize;
            let mut train_layers = 1usize;
            let mut rank = 8usize;
            let mut lr = 1.2e-4f32;
            let mut cpo_beta = 1.0f32;
            let mut cpo_gamma = 0.5f32;
            let mut sft_weight = 0.10f32;
            let mut eval_math = 40usize;
            let mut eval_reasoning = 30usize;
            let mut eval_pairs = 30usize;
            let mut eval_code = 25usize;
            let mut eval_polyglot = 36usize;
            let mut eval_repo = 6usize;
            let mut eval_context = 24usize;
            let mut eval_anvil = 68usize;
            let mut max_tokens = 256usize;
            let mut alpha = 0.05f64;
            let mut comparisons = 1usize;
            let mut promote_net_gain: Option<usize> = None;
            let mut kl_budget = 0.05f32;
            let mut min_tps: Option<f64> = None;
            let mut think = false;
            // Apply the preset before parsing so any explicit flag, wherever it appears,
            // overrides the selected profile.
            if let Some(p) = args.iter().rposition(|a| a == "--profile") {
                let Some(prof) = args.get(p + 1).map(String::as_str) else {
                    eprintln!("Error: '--profile' requires 'full' or 'fast'.\nWhy: missing profile name.\nFix: pass '--profile full' or '--profile fast'.");
                    return ExitCode::from(2);
                };
                let Some(preset) = thinking_core::eval::profile::profile_preset(prof) else {
                    eprintln!("Error: unknown '--profile' value '{prof}'.\nWhy: expected 'full' or 'fast'.\nFix: pass '--profile full' or '--profile fast'.");
                    return ExitCode::from(2);
                };
                train_math = preset.train.math;
                train_reasoning = preset.train.reasoning;
                train_code = preset.train.code;
                train_polyglot = preset.train.polyglot;
                train_perturb = preset.train.perturb;
                train_repo = preset.train.repo;
                train_exact = preset.train.exact;
                train_context = preset.train.context;
                samples = preset.train.samples;
                eval_math = preset.eval.math;
                eval_reasoning = preset.eval.reasoning;
                eval_pairs = preset.eval.pairs;
                eval_code = preset.eval.code;
                eval_polyglot = preset.eval.polyglot;
                eval_repo = preset.eval.repo;
                eval_context = preset.eval.context;
                eval_anvil = preset.eval.anvil;
                max_tokens = preset.eval.max_tokens;
            }
            let mut i = 1;
            let parse_usize = |flag: &str, val: Option<&String>, min: usize| -> Result<usize, String> {
                let raw = val.ok_or_else(|| format!("missing value for '{flag}'."))?;
                let n = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid integer '{raw}' for '{flag}'."))?;
                if n < min {
                    return Err(format!("'{flag}' must be >= {min}, got {n}."));
                }
                Ok(n)
            };
            while i < args.len() {
                let flag = args[i].as_str();
                match flag {
                    "--json" => i += 1,
                    "--think" => {
                        think = true;
                        i += 1;
                    }
                    "--no-think" => {
                        think = false;
                        i += 1;
                    }
                    "--quant" => {
                        let Some(v) = args.get(i + 1) else {
                            eprintln!("Error: missing value for '--quant'.\nWhy: expected q4|bf16.\nFix: pass '--quant q4' or '--quant bf16'.");
                            return ExitCode::from(2);
                        };
                        quant_str = v.to_ascii_lowercase();
                        if quant_str != "q4" && quant_str != "bf16" {
                            eprintln!("Error: invalid '--quant' value '{v}'.\nWhy: expected q4|bf16.\nFix: pass '--quant q4' or '--quant bf16'.");
                            return ExitCode::from(2);
                        }
                        i += 2;
                    }
                    "--experts" | "--baseline" | "--suite" | "--load-traces" | "--save-traces"
                    | "--save-candidate" | "--save-candidate-experts" | "--confirm-baseline" => {
                        let Some(v) = args.get(i + 1) else {
                            eprintln!("Error: missing path for '{flag}'.\nWhy: '{flag}' requires a file path argument.\nFix: pass '{flag} <path>'.");
                            return ExitCode::from(2);
                        };
                        let p = PathBuf::from(v);
                        match flag {
                            "--experts" => experts_path = Some(p),
                            "--baseline" => baseline_path = Some(p),
                            "--suite" => suite_path = Some(p),
                            "--load-traces" => load_traces_path = Some(p),
                            "--save-traces" => save_traces_path = Some(p),
                            "--save-candidate" => save_cand_path = Some(p),
                            "--save-candidate-experts" => save_cand_experts = Some(p),
                            "--confirm-baseline" => confirm_baseline = Some(p),
                            _ => {}
                        }
                        i += 2;
                    }
                    "--cycles" | "--train-math" | "--train-reasoning" | "--train-offset"
                    | "--train-code" | "--train-polyglot" | "--train-repo" | "--train-perturb"
                    | "--train-exact" | "--train-context"
                    | "--samples"
                    | "--steps" | "--train-layers" | "--rank" | "--eval-math"
                    | "--eval-reasoning" | "--eval-pairs" | "--eval-code" | "--eval-polyglot"
                    | "--eval-repo" | "--eval-context" | "--eval-anvil" | "--max-tokens"
                    | "--comparisons" | "--promote-net-gain" | "--search-waves"
                    | "--grow-rank" => {
                        let min = match flag {
                            "--cycles" | "--samples" | "--steps" | "--train-layers" | "--rank"
                            | "--search-waves"
                            | "--max-tokens" | "--comparisons" | "--promote-net-gain" => 1,
                            _ => 0,
                        };
                        let val = match parse_usize(flag, args.get(i + 1), min) {
                            Ok(n) => n,
                            Err(msg) => {
                                eprintln!("Error: {msg}\nWhy: invalid numeric argument for '{flag}'.\nFix: pass an integer >= {min} after '{flag}'.");
                                return ExitCode::from(2);
                            }
                        };
                        match flag {
                            "--cycles" => cycles = val,
                            "--search-waves" => search_waves = val,
                            "--grow-rank" => grow_rank = val,
                            "--train-math" => train_math = val,
                            "--train-reasoning" => train_reasoning = val,
                            "--train-offset" => train_offset = val,
                            "--train-code" => train_code = val,
                            "--train-polyglot" => train_polyglot = val,
                            "--train-repo" => train_repo = val,
                            "--train-perturb" => train_perturb = val,
                            "--train-exact" => train_exact = val,
                            "--train-context" => train_context = val,
                            "--samples" => samples = val,
                            "--steps" => steps = val,
                            "--train-layers" => train_layers = val,
                            "--rank" => rank = val.clamp(1, 64),
                            "--eval-math" => eval_math = val,
                            "--eval-reasoning" => eval_reasoning = val,
                            "--eval-pairs" => eval_pairs = val,
                            "--eval-code" => eval_code = val,
                            "--eval-polyglot" => eval_polyglot = val.min(72),
                            "--eval-repo" => eval_repo = val.min(12),
                            "--eval-context" => eval_context = val.min(60),
                            "--eval-anvil" => eval_anvil = val.min(135),
                            "--max-tokens" => max_tokens = val,
                            "--comparisons" => comparisons = val,
                            "--promote-net-gain" => promote_net_gain = Some(val),
                            _ => {}
                        }
                        i += 2;
                    }
                    "--lr" | "--kl-budget" | "--cpo-beta" | "--cpo-gamma" | "--sft-weight"
                    | "--search-scale" => {
                        let Some(raw) = args.get(i + 1) else {
                            eprintln!("Error: missing value for '{flag}'.\nWhy: expected a finite non-negative float.\nFix: pass e.g. '{flag} 0.5'.");
                            return ExitCode::from(2);
                        };
                        let allow_zero = matches!(flag, "--cpo-gamma" | "--sft-weight");
                        let parsed = raw
                            .parse::<f32>()
                            .ok()
                            .filter(|v| v.is_finite() && if allow_zero { *v >= 0.0 } else { *v > 0.0 });
                        let Some(v) = parsed else {
                            eprintln!("Error: invalid float '{raw}' for '{flag}'.\nWhy: expected a finite float.\nFix: pass e.g. '{flag} 0.5'.");
                            return ExitCode::from(2);
                        };
                        match flag {
                            "--lr" => lr = v,
                            "--kl-budget" => kl_budget = v,
                            "--cpo-beta" => cpo_beta = v,
                            "--cpo-gamma" => cpo_gamma = v,
                            "--sft-weight" => sft_weight = v,
                            "--search-scale" => search_scale = v,
                            _ => {}
                        }
                        i += 2;
                    }
                    "--min-tps" => {
                        let Some(raw) = args.get(i + 1) else {
                            eprintln!("Error: missing value for '--min-tps'.\nWhy: expected a positive pure no-PLD tok/s floor.\nFix: pass e.g. '--min-tps 90'.");
                            return ExitCode::from(2);
                        };
                        let parsed = raw
                            .parse::<f64>()
                            .ok()
                            .filter(|v| v.is_finite() && *v > 0.0);
                        let Some(v) = parsed else {
                            eprintln!("Error: invalid '--min-tps' value '{raw}'.\nWhy: expected a finite positive float.\nFix: pass e.g. '--min-tps 90'.");
                            return ExitCode::from(2);
                        };
                        min_tps = Some(v);
                        i += 2;
                    }
                    "--gate-external" => {
                        let Some(raw) = args.get(i + 1) else {
                            eprintln!("Error: missing value for '--gate-external'.\nWhy: expected SUITE.jsonl=BASELINE.tsv.\nFix: pass '--gate-external gsm8k.jsonl=gsm8k.tsv'.");
                            return ExitCode::from(2);
                        };
                        let Some((suite, baseline)) = raw.split_once('=') else {
                            eprintln!("Error: invalid '--gate-external' value '{raw}'.\nWhy: expected SUITE.jsonl=BASELINE.tsv.\nFix: pass '--gate-external gsm8k.jsonl=gsm8k.tsv'.");
                            return ExitCode::from(2);
                        };
                        external_gates.push((PathBuf::from(suite), PathBuf::from(baseline)));
                        i += 2;
                    }
                    "--profile" => {
                        // Validated and applied in the prescan above.
                        i += 2;
                    }
                    "--alpha" => {
                        let Some(raw) = args.get(i + 1) else {
                            eprintln!("Error: missing value for '--alpha'.\nWhy: expected a float in (0, 1).\nFix: pass '--alpha 0.05'.");
                            return ExitCode::from(2);
                        };
                        let parsed = raw
                            .parse::<f64>()
                            .ok()
                            .filter(|v| v.is_finite() && *v > 0.0 && *v < 1.0);
                        let Some(v) = parsed else {
                            eprintln!("Error: invalid '--alpha' value '{raw}'.\nWhy: significance level must be in (0, 1).\nFix: pass '--alpha 0.05'.");
                            return ExitCode::from(2);
                        };
                        alpha = v;
                        i += 2;
                    }
                    other if !other.starts_with("--") && dir_arg.is_none() => {
                        dir_arg = Some(other.to_string());
                        i += 1;
                    }
                    other => {
                        eprintln!("Error: unrecognized or unexpected argument '{other}'.\nWhy: 'self-improve' rejects unknown flags and extra positional args.\nFix: valid flags are --cycles, --quant, --think, --no-think, --experts, --baseline, --suite, --load-traces, --save-traces, --save-candidate, --save-candidate-experts, --profile, --train-math, --train-reasoning, --train-offset, --train-code, --train-polyglot, --train-repo, --train-perturb, --train-exact, --train-context, --samples, --steps, --train-layers, --rank, --lr, --cpo-beta, --cpo-gamma, --sft-weight, --eval-math, --eval-reasoning, --eval-pairs, --eval-code, --eval-polyglot, --eval-repo, --eval-context, --eval-anvil, --max-tokens, --alpha, --comparisons, --promote-net-gain, --kl-budget, --min-tps, --search-waves N, --search-scale F, --grow-rank R, --gate-external SUITE=TSV, --confirm-baseline FILE, --json.");
                        return ExitCode::from(2);
                    }
                }
            }
            let Some(dir_str) = dir_arg else {
                eprintln!("Error: missing model directory.\nWhy: 'self-improve' requires a HuggingFace model directory.\nFix: run 'thinking-core self-improve ~/.thinking-core/models/SmolLM3-3B --quant q4 --baseline ~/.thinking-core/wave0_val.tsv'.");
                return ExitCode::from(2);
            };
            #[cfg(feature = "rocm")]
            {
                use thinking_core::backend_rocm::RocmBackend;
                use thinking_core::shell::gpu_lora_train::{
                    run_accuracy_search, run_continuous_self_improve, LoraTrainOptions,
                    SelfImproveCycleOptions,
                };
                use thinking_core::shell::gpu_train::restore_experts;
                use thinking_core::shell::model_loader::{load_gpu_resident, GpuQuantMode};
                use thinking_core::shell::self_play::rocm_self_play::SelfPlayOptions;

                let dir = Path::new(&dir_str);
                let quant = if quant_str == "bf16" { GpuQuantMode::Bf16 } else { GpuQuantMode::Q4 };
                enum SelfImproveOutcome {
                    Cycles(thinking_core::shell::gpu_lora_train::ContinuousImproveReport),
                    Search(thinking_core::shell::gpu_lora_train::AccuracySearchReport),
                }
                let run = (|| -> Result<SelfImproveOutcome, String> {
                    let t_load = std::time::Instant::now();
                    let tok = load_tokenizer_from_dir(dir)?;
                    let gpu = RocmBackend::new()?;
                    let mut model = load_gpu_resident(dir, 16, 1, None, quant)?;
                    if let Some(ep) = experts_path.as_deref() {
                        if ep.exists() {
                            let _ = restore_experts(&mut model, ep)?;
                        }
                    }
                    if grow_rank > 0 {
                        // Capacity growth: preserve the accepted delta bit-exactly, then let the
                        // trainer learn the new rank directions.
                        model.expand_top_half_expert_rank(grow_rank)?;
                        eprintln!("[self-improve] grow_rank={grow_rank}");
                    }
                    eprintln!("[self-improve] model_load={:.2}s", t_load.elapsed().as_secs_f64());
                    let opts = SelfImproveCycleOptions {
                        quant,
                        self_play: SelfPlayOptions {
                            math_tasks: train_math,
                            reasoning_tasks: train_reasoning,
                            train_math_offset: train_offset,
                            rust_tasks: train_code,
                            polyglot_tasks: train_polyglot,
                            repo_tasks: train_repo,
                            perturbation_tasks: train_perturb,
                            exact_code_tasks: train_exact,
                            context_tasks: train_context,
                            samples_per_task: samples,
                            max_tokens,
                            think,
                            ..SelfPlayOptions::default()
                        },
                        lora: LoraTrainOptions {
                            steps,
                            lr,
                            train_layers,
                            rank,
                            cpo_beta,
                            cpo_gamma,
                            sft_weight,
                            ..LoraTrainOptions::default()
                        },
                        eval_math,
                        eval_reasoning,
                        eval_pairs,
                        eval_code,
                        eval_polyglot,
                        eval_repo,
                        eval_context,
                        eval_anvil,
                        suite_path,
                        eval_max_tokens: max_tokens,
                        alpha,
                        num_comparisons: comparisons,
                        kl_budget,
                        min_tps,
                        promote_min_net_gain: promote_net_gain,
                        confirm_baseline,
                        search_scale,
                        external_gates,
                        ..SelfImproveCycleOptions::default()
                    };
                    if search_waves > 0 {
                        // Accuracy-aligned mode: live Validation baseline, antithetic expert
                        // search, LockedTest confirmation before persisting.
                        let rep = run_accuracy_search(
                            &mut model,
                            &gpu,
                            &tok,
                            &opts,
                            search_waves,
                            opts.confirm_baseline.as_deref(),
                            experts_path.as_deref(),
                            0x5EA2C4,
                        )?;
                        return Ok(SelfImproveOutcome::Search(rep));
                    }
                    run_continuous_self_improve(
                        &mut model,
                        &gpu,
                        &tok,
                        &opts,
                        cycles,
                        baseline_path.as_deref(),
                        load_traces_path.as_deref(),
                        save_traces_path.as_deref(),
                        save_cand_path.as_deref(),
                        experts_path.as_deref(),
                        save_cand_experts.as_deref(),
                    )
                    .map(SelfImproveOutcome::Cycles)
                })();
                match run {
                    Ok(SelfImproveOutcome::Cycles(cont)) => {
                        let rep = &cont.last_cycle;
                        let (init_nll, fin_nll, ans_toks, layers_used, paired, init_m, fin_m) = rep
                            .train_report
                            .as_ref()
                            .map_or((0.0, 0.0, 0, 0, 0, 0.0, 0.0), |t| {
                                (
                                    t.initial_nll,
                                    t.final_nll,
                                    t.total_answer_tokens,
                                    t.train_layers,
                                    t.paired_count,
                                    t.initial_margin,
                                    t.final_margin,
                                )
                            });
                        if json_mode {
                            let mc_json = rep
                                .mcnemar
                                .as_ref()
                                .map_or_else(|| "null".to_string(), |m| m.to_json());
                            let confirm_json = rep
                                .confirmation
                                .as_ref()
                                .map_or_else(|| "null".to_string(), |m| m.to_json());
                            println!(
                                "{{\"cycles_run\":{},\"promotions\":{},\"final_lr\":{:.6},\"replay_traces\":{},\"promoted\":{},\"traces_collected\":{},\"paired_traces\":{},\"train_layers\":{},\"answer_tokens\":{},\"initial_nll\":{:.6},\"final_nll\":{:.6},\"initial_margin\":{:.6},\"final_margin\":{:.6},\"canary_kl\":{:.6},\"mcnemar\":{},\"confirmation\":{},\"reason\":\"{}\"}}",
                                cont.cycles_run,
                                cont.promotions,
                                cont.final_lr,
                                cont.replay_traces,
                                rep.promoted,
                                rep.traces_collected,
                                paired,
                                layers_used,
                                ans_toks,
                                init_nll,
                                fin_nll,
                                init_m,
                                fin_m,
                                rep.canary_kl,
                                mc_json,
                                confirm_json,
                                json_escape(&rep.reason)
                            );
                        } else {
                            println!(
                                "SelfImprove cycles={} promotions={} replay={} final_lr={:.5} last_promoted={} layers={} nll={:.4}->{:.4} margin={:.4}->{:.4} canary_kl={:.6} test_confirm={} reason={}",
                                cont.cycles_run, cont.promotions, cont.replay_traces, cont.final_lr, rep.promoted, layers_used, init_nll, fin_nll, init_m, fin_m, rep.canary_kl, rep.confirmation.as_ref().map_or_else(|| "n/a".to_string(), |m| format!("{}(+{} -{})", m.verdict.as_str(), m.counts.improvements, m.counts.regressions)), rep.reason
                            );
                        }
                        ExitCode::SUCCESS
                    }
                    Ok(SelfImproveOutcome::Search(rep)) => {
                        let confirm = rep.confirmation.as_ref().map_or_else(
                            || "n/a".to_string(),
                            |m| {
                                format!(
                                    "{}(+{} -{})",
                                    m.verdict.as_str(),
                                    m.counts.improvements,
                                    m.counts.regressions
                                )
                            },
                        );
                        if json_mode {
                            let confirm_json = rep.confirmation.as_ref().map_or_else(
                                || "null".to_string(),
                                |m| m.to_json(),
                            );
                            println!(
                                "{{\"mode\":\"search\",\"waves\":{},\"accepted\":{},\"baseline_matched\":{},\"final_matched\":{},\"total\":{},\"scale\":{:.6},\"kl\":{:.6},\"persisted\":{},\"confirmation\":{},\"reason\":\"{}\"}}",
                                rep.waves,
                                rep.accepted,
                                rep.baseline_matched,
                                rep.final_matched,
                                rep.total,
                                rep.scale,
                                rep.kl,
                                rep.persisted,
                                confirm_json,
                                json_escape(&rep.reason)
                            );
                        } else {
                            println!(
                                "AccuracySearch waves={} accepted={} acc={}/{}->{}/{} scale={:.5} kl={:.6} persisted={} test_confirm={} reason={}",
                                rep.waves,
                                rep.accepted,
                                rep.baseline_matched,
                                rep.total,
                                rep.final_matched,
                                rep.total,
                                rep.scale,
                                rep.kl,
                                rep.persisted,
                                confirm,
                                rep.reason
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
            #[cfg(not(feature = "rocm"))]
            {
                let _ = (
                    dir_str, quant_str, experts_path, baseline_path, suite_path, load_traces_path,
                    save_traces_path, save_cand_path, save_cand_experts, cycles, search_waves, search_scale, grow_rank, external_gates, train_math, train_reasoning,
                    train_offset, train_code, train_polyglot, train_repo, train_perturb, train_exact, train_context, samples, steps,
                    train_layers, rank, lr, cpo_beta, cpo_gamma, sft_weight, eval_math,
                    eval_reasoning, eval_pairs, eval_code, eval_polyglot, eval_repo, eval_context, eval_anvil, max_tokens, alpha, comparisons, promote_net_gain, kl_budget, min_tps, confirm_baseline, think,
                );
                eprintln!("Error: 'self-improve' requires a ROCm-enabled build.\nWhy: self-play trace collection and GPU LoRA training run on AMD ROCm.\nFix: build and run in WSL2 Ubuntu 24.04 with 'cargo build --release --features rocm'.");
                ExitCode::from(2)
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
