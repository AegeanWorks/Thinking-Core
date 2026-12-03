use std::env;
use std::process::ExitCode;

use thinking_core::backend::{CpuBackend, TensorBackend};
use thinking_core::types::ModelConfig;

fn print_help() {
    println!("thinking-core v{}", env!("CARGO_PKG_VERSION"));
    println!("Pure weight-level, infinitely expandable, 128K-context recursive thinking core.");
    println!();
    println!("USAGE:");
    println!("  thinking-core <command>");
    println!();
    println!("COMMANDS:");
    println!("  config      Print active Wave 0 trunk config and VRAM KV budget");
    println!("  status      Show active backend and Wave 0 readiness");
    println!("  version     Print binary version");
    println!("  --help      Show this help message");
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
        "status" => {
            let backend = CpuBackend;
            let cfg = ModelConfig::smollm3_3b();
            println!("backend: {}", backend.name());
            println!("trunk: {} (wave 0)", cfg.id);
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("Error: unknown command '{other}'.");
            eprintln!("Why: '{other}' is not a recognized thinking-core subcommand.");
            eprintln!("Fix: run 'thinking-core --help' to list valid commands.");
            ExitCode::from(2)
        }
    }
}
