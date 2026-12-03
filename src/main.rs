use std::env;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use thinking_core::backend::{CpuBackend, TensorBackend};
use thinking_core::engine::live_session::{LiveCoreSession, LiveInvariantGuard};
use thinking_core::eval::gates::Tier1KlGate;
use thinking_core::model::parts::ThinkingCoreModel;
use thinking_core::model::tokenizer::format_smollm3_chat;
use thinking_core::shell::daemon::{send_command, LocalDaemon};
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

fn print_help() {
    println!("thinking-core v{}", env!("CARGO_PKG_VERSION"));
    println!("Pure weight-level, infinitely expandable, 128K-context recursive thinking core.");
    println!();
    println!("USAGE:");
    println!("  thinking-core <command> [args] [--json]");
    println!();
    println!("COMMANDS:");
    println!("  doctor [--json]                 Verify backend, GPU VRAM, default model, and daemon");
    println!("  up [port]                       Start hot-resident 127.0.0.1 IPC daemon (default 7878)");
    println!("  status [port] [--json]          Show local or live daemon status");
    println!("  grow <label> [port]             Spawn a zero-initialized expert slot on a running daemon");
    println!("  rollback [port]                 Roll back daemon to last Tier 1.5/2 verified WaveChain node");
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
            let port = match parse_port(args.get(1), 7878) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("Error: {e}\nWhy: daemon port must be a valid u16.\nFix: run 'thinking-core up 7878'.");
                    return ExitCode::from(2);
                }
            };
            let daemon = match LocalDaemon::bind_localhost(port) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("Error: {e}\nWhy: could not bind localhost IPC port.\nFix: choose a free port.");
                    return ExitCode::from(1);
                }
            };
            let b = CpuBackend;
            let cfg = ModelConfig::micro_test();
            let mut model = ThinkingCoreModel::new_seeded(cfg, 4, 2);
            let gate = match Tier1KlGate::build(&b, &mut model, &[], 0.05, 3) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("Error: {e}");
                    return ExitCode::from(1);
                }
            };
            let mut session = LiveCoreSession::new(model, gate, LiveInvariantGuard::default_v10(), 64);
            println!("listening on {}", daemon.local_addr());
            if let Err(e) = daemon.serve_until_shutdown(&mut session) {
                eprintln!("Error: {e}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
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
            let port = parse_port(args.get(2), 7878).unwrap_or(7878);
            let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
            match send_command(addr, &format!("GROW {label}")) {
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
            let port = parse_port(args.get(1), 7878).unwrap_or(7878);
            let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
            match send_command(addr, "ROLLBACK") {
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
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--json" => {}
                    "--think" => enable_thinking = true,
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
                        eprintln!("Error: unknown flag '{other}' for 'generate'.\nWhy: unrecognized option.\nFix: valid flags are --max-tokens, --think, --temp, --top-p, --seed, --json.");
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
            let _ = max_tokens;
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
                use thinking_core::shell::model_loader::load_gpu_resident_bf16;

                let gpu = match RocmBackend::new() {
                    Ok(g) => g,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };
                let mut model = match load_gpu_resident_bf16(dir, 16, 1, None) {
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
                let mut ws = match GpuWorkspace::allocate(&model.config, prompt_ids.len()) {
                    Ok(w) => w,
                    Err(e) => {
                        eprintln!("Error: {e}");
                        return ExitCode::from(1);
                    }
                };

                let greedy = sampler.temperature <= 0.0;
                let t_prefill = Instant::now();
                let mut next_id = if greedy {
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
                let mut pos = prompt_ids.len();
                let mut generated = Vec::with_capacity(max_tokens);
                let eos = model.config.eos_token_id;
                let t_decode = Instant::now();
                for step in 0..max_tokens {
                    if next_id == eos {
                        break;
                    }
                    generated.push(next_id);
                    if step + 1 < max_tokens {
                        next_id = if greedy {
                            match model.forward_step_gpu_argmax(
                                &gpu,
                                &[next_id],
                                pos,
                                &mut caches,
                                &mut ws,
                            ) {
                                Ok(id) => id,
                                Err(e) => {
                                    eprintln!("Error: {e}");
                                    return ExitCode::from(1);
                                }
                            }
                        } else {
                            match model.forward_last_logits_gpu(
                                &gpu,
                                &[next_id],
                                pos,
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
                            }
                        };
                        pos += 1;
                    }
                }
                let decode_s = t_decode.elapsed().as_secs_f64().max(1e-6);
                let tok_s = generated.len() as f64 / decode_s;
                let text = tok.decode(&generated, true);
                if json_mode {
                    println!(
                        "{{\"model\":\"{}\",\"text\":\"{}\",\"tokens\":{},\"prefill_ms\":{:.1},\"tok_per_sec\":{:.2},\"vram_gib\":{:.2}}}",
                        json_escape(&model.config.id),
                        json_escape(&text),
                        generated.len(),
                        prefill_ms,
                        tok_s,
                        vram_gb,
                    );
                } else {
                    println!("{text}");
                    eprintln!(
                        "[rocm] prefill={:.1}ms | generated={} tokens | {:.2} tok/s",
                        prefill_ms,
                        generated.len(),
                        tok_s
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
