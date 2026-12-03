use std::env;
use std::net::SocketAddr;
use std::path::Path;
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

fn print_help() {
    println!("thinking-core v{}", env!("CARGO_PKG_VERSION"));
    println!("Pure weight-level, infinitely expandable, 128K-context recursive thinking core.");
    println!();
    println!("USAGE:");
    println!("  thinking-core <command> [args]");
    println!();
    println!("COMMANDS:");
    println!("  up [port]                       Start hot-resident 127.0.0.1 IPC daemon (default 7878)");
    println!("  status [port]                   Show local or live daemon status");
    println!("  grow <label> [port]             Spawn a zero-initialized expert slot on a running daemon");
    println!("  rollback [port]                 Roll back daemon to last Tier 1.5/2 verified WaveChain node");
    println!("  inspect-model <dir>             Inspect downloaded HF safetensors model directory");
    println!("  generate <dir> <prompt> [max]   Run live KV-cached generation (GPU when --features rocm)");
    println!("  config                          Print active Wave 0 trunk config and VRAM KV budget");
    println!("  bench-base                      Print Wave 0 KV/VRAM comparison (SmolLM3-3B vs Qwen3-1.7B)");
    println!("  version                         Print binary version");
    println!("  --help                          Show this help message");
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

    match cmd {
        "--help" | "-h" | "help" => {
            print_help();
            ExitCode::SUCCESS
        }
        "version" | "--version" | "-V" => {
            println!("thinking-core {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        "config" => {
            let cfg = ModelConfig::smollm3_3b();
            let bf16_64k_gb = (cfg.kv_bytes_per_token(2) * 65536) as f64 / (1024.0 * 1024.0 * 1024.0);
            let fp8_128k_gb = (cfg.kv_bytes_per_token(1) * 131072) as f64 / (1024.0 * 1024.0 * 1024.0);
            println!("trunk: {}", cfg.id);
            println!(
                "layers: {} | Q heads: {} | KV heads: {} | NoPE interval: {}",
                cfg.num_hidden_layers,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.no_rope_layer_interval
            );
            println!("kv_64k_bf16_gb: {:.2} | kv_128k_fp8_gb: {:.2}", bf16_64k_gb, fp8_128k_gb);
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
            if let Some(port_arg) = args.get(1) {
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
                        println!("{resp}");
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
                println!("backend: {}", backend.name());
                println!("trunk: {} (wave 0)", cfg.id);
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
            let Some(dir_arg) = args.get(1) else {
                eprintln!("Error: missing model directory.\nWhy: 'inspect-model' requires a path.\nFix: run 'thinking-core inspect-model ~/.thinking-core/models/SmolLM3-3B'.");
                return ExitCode::from(2);
            };
            match inspect_model_dir(Path::new(dir_arg)) {
                Ok(s) => {
                    let gb = s.total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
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
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        "generate" => {
            let (Some(dir_arg), Some(prompt)) = (args.get(1), args.get(2)) else {
                eprintln!("Error: missing model dir or prompt.\nWhy: 'generate' requires <dir> <prompt> [--max-tokens N] [--think] [--temp F] [--top-p F] [--seed U].\nFix: run 'thinking-core generate ~/.thinking-core/models/SmolLM3-3B \"2+2=\" --max-tokens 32'.");
                return ExitCode::from(2);
            };
            let mut enable_thinking = false;
            let mut max_tokens: usize = 24;
            let mut temperature: f32 = 0.0;
            let mut top_p: f32 = 0.95;
            let mut seed: u64 = 42;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--think" => enable_thinking = true,
                    "--max-tokens" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                            max_tokens = v.clamp(1, 512);
                            i += 1;
                        }
                    }
                    "--temp" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                            temperature = v.max(0.0);
                            i += 1;
                        }
                    }
                    "--top-p" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                            top_p = v.clamp(0.01, 1.0);
                            i += 1;
                        }
                    }
                    "--seed" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                            seed = v;
                            i += 1;
                        }
                    }
                    other => {
                        if let Ok(n) = other.parse::<usize>() {
                            max_tokens = n.clamp(1, 512);
                        }
                    }
                }
                i += 1;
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
                println!("{}", tok.decode(&generated, true));
                eprintln!(
                    "[rocm] prefill={:.1}ms | generated={} tokens | {:.2} tok/s",
                    prefill_ms,
                    generated.len(),
                    tok_s
                );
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
                println!("{}", tok.decode(&[next_id], true));
                eprintln!(
                    "[cpu-preview] loaded 2 layers in {:.2}s (rebuild with --features rocm for full 36-layer GPU inference)",
                    t0.elapsed().as_secs_f64()
                );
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
