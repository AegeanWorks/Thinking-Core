use std::env;
use std::net::SocketAddr;
use std::process::ExitCode;

use thinking_core::backend::{CpuBackend, TensorBackend};
use thinking_core::engine::live_session::{LiveCoreSession, LiveInvariantGuard};
use thinking_core::eval::gates::Tier1KlGate;
use thinking_core::model::parts::ThinkingCoreModel;
use thinking_core::shell::daemon::{send_command, LocalDaemon};
use thinking_core::types::ModelConfig;

fn print_help() {
    println!("thinking-core v{}", env!("CARGO_PKG_VERSION"));
    println!("Pure weight-level, infinitely expandable, 128K-context recursive thinking core.");
    println!();
    println!("USAGE:");
    println!("  thinking-core <command> [args]");
    println!();
    println!("COMMANDS:");
    println!("  up [port]           Start hot-resident 127.0.0.1 IPC daemon (default port 7878)");
    println!("  status [port]       Show local or live daemon status");
    println!("  grow <label> [port] Spawn a zero-initialized expert slot on a running daemon");
    println!("  rollback [port]     Roll back daemon to last Tier 1.5/2 verified WaveChain node");
    println!("  config              Print active Wave 0 trunk config and VRAM KV budget");
    println!("  bench-base          Print Wave 0 KV/VRAM comparison (SmolLM3-3B vs Qwen3-1.7B)");
    println!("  version             Print binary version");
    println!("  --help              Show this help message");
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
        other => {
            eprintln!("Error: unknown command '{other}'.");
            eprintln!("Why: '{other}' is not a recognized thinking-core subcommand.");
            eprintln!("Fix: run 'thinking-core --help' to list valid commands.");
            ExitCode::from(2)
        }
    }
}
