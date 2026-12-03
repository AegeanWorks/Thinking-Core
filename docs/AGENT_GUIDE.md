# Thinking Core — Agent Quick-Start & Guardrail Guide

Read this file first before editing `thinking-core`. It gives you the exact commands, file locations, and invariants so you can make safe changes with zero guesswork.

---

## 1. Exact Copy-Paste Commands

### Windows 11 (Default Pure-Rust CPU Build — `<1 s` incremental, `<100 ms` tests)
```powershell
# Run all CPU tests (MSVC link.exe is NOT used; always use GNU toolchain on Windows)
cargo +stable-x86_64-pc-windows-gnu test

# Zero-warning lint gate
cargo +stable-x86_64-pc-windows-gnu clippy --all-targets -- -D warnings

# Run AIKit 5-gate verification (run from the parent AIKit root!)
E:\CodingWorkspace\ProgramFiles\AIKit\rust\target\release\aikit.exe check thinking-core --allow-dirty
E:\CodingWorkspace\ProgramFiles\AIKit\rust\target\release\aikit.exe fix thinking-core
```

### WSL2 Ubuntu 24.04 + AMD RX 9060 XT 16 GB (`--features rocm`)
```bash
# Always set HSA_ENABLE_DXG_DETECTION=1 and keep CARGO_TARGET_DIR on fast Linux ext4
cd /mnt/e/CodingWorkspace/ProgramFiles/AIKit/projects/thinking-core
export HSA_ENABLE_DXG_DETECTION=1
export CARGO_TARGET_DIR=$HOME/.thinking-core/target

# Run all CPU + live RX 9060 XT GPU tests
cargo test --features rocm
cargo clippy --features rocm --all-targets -- -D warnings

# Inspect environment & live SmolLM3-3B inference
cargo run --release --features rocm -- doctor --json
cargo run --release --features rocm -- inspect-model ~/.thinking-core/models/SmolLM3-3B --json
cargo run --release --features rocm -- generate ~/.thinking-core/models/SmolLM3-3B "What is 2+2?" --max-tokens 32 --json
cargo run --release --features rocm -- generate ~/.thinking-core/models/SmolLM3-3B "Solve 3x+5=20" --think --max-tokens 64
```

### Committing & Pushing (AIKit Governed)
- **Never** run `git add .` — always stage files explicitly by name.
- **Never** run raw `git push` — always push from the AIKit root via `aikit push thinking-core` (and only when the user explicitly asks to push).
- If you add or rename any top-level file or directory, update the tree in `README.md` in the same commit (`aikit check` enforces this).

---

## 2. Six Non-Negotiable Rules (`G-001`–`G-006`)

1. **Zero inference scaffolding (`G-001`):** No external RAG/memory DB, no agent harness, no `skills.md`. All reasoning capability lives in neural weights.
2. **100% Rust + optional `--features rocm` (`G-002`):** Zero Python runtime, zero external crates in `Cargo.toml` unless explicitly approved. Keep default builds zero-GPU so Windows `aikit check` stays `<1 s`.
3. **Functional Core / Imperative Shell (`G-005`):**
   - **Pure Zero-I/O Core:** `src/model/`, `src/engine/`, `src/verify/`, `src/data/`, `src/eval/`, `src/types.rs`, `src/backend.rs`. **NEVER** import `std::fs`, `std::net`, `std::process`, or `std::env` here (enforced automatically by `m15_agent_ergonomics`).
   - **Imperative Shell (I/O edges only):** `src/shell/`, `src/main.rs`, `src/backend_rocm.rs`.
4. **KV-Preserving Experts (`G-004`):** Dynamic MoLoRA experts (`GatedExpertBank`) attach **ONLY** to `q_proj`, `o_proj`, and `MLP` — **NEVER** to `k_proj` or `v_proj` (keeps 64K–128K Radix KV warm across waves).
5. **Explicit State Machines (`G-005`):** Before changing any stateful logic (`WaveFSM`, `GpuArbiter`, `LiveCoreSession`, `WaveChain`, `RadixKvCache`, `AtomicStore`, `ReusableSandbox`), read [state_machines.md](state_machines.md) and keep its invariants & tables updated.
6. **Modality-Agnostic Trunk (`G-006`):** Keep `ThinkingCoreModel::forward_hidden` operating strictly on `[seq_len, hidden_size] -> [seq_len, hidden_size]`; future modalities plug in via `ModalityEncoder<B>` / `OutputHead<B>` (`src/model/modality.rs`), and external actions go through deny-by-default `ActionPolicy` (`src/verify/actions.rs`).

---

## 3. Where Do I Edit X? (Task → File Map)

| Task | Source File(s) | Test File |
| :--- | :--- | :--- |
| Model config, DTOs, `ModelConfig` | `src/types.rs` | `tests/suite/m1_backend.rs`, `m13_loader_tokenizer_sampler.rs` |
| CPU tensor ops, Split-KV LSE | `src/backend.rs` | `tests/suite/m1_backend.rs` |
| Transformer blocks, GQA, KV cache | `src/model/parts.rs` | `tests/suite/m2_model.rs`, `m13_loader_tokenizer_sampler.rs` |
| Dynamic MoLoRA experts (`GatedExpertBank`) | `src/model/gated_experts.rs` | `tests/suite/m2_model.rs`, `m6_fsm_regressions.rs` |
| Safetensors / BF16 / `config.json` parser | `src/model/loader.rs` | `tests/suite/m13_loader_tokenizer_sampler.rs` |
| ByteLevel BPE tokenizer & chat template | `src/model/tokenizer.rs` | `tests/suite/m13_loader_tokenizer_sampler.rs` |
| Future modality traits (`ModalityEncoder`) | `src/model/modality.rs` | `tests/suite/m11_audit_fixes.rs` |
| ROCm GPU backend, BF16 GEMM, GPU KV | `src/backend_rocm.rs`, `kernels/thinking_kernels.hip`, `build.rs` | `tests/suite/m12_rocm_smoke.rs` |
| Live micro-waves, rollback, `WaveChain` | `src/engine/live_session.rs`, `wave_chain.rs`, `wave_fsm.rs`, `arbiter.rs` | `tests/suite/m6..m8`, `m14_fsm_audit_wave2.rs` |
| Token sampler (`greedy` / `top-p`) | `src/engine/sampler.rs` | `tests/suite/m13_loader_tokenizer_sampler.rs` |
| Action policy & edge executor | `src/verify/actions.rs`, `src/shell/actions.rs` | `tests/suite/m11_audit_fixes.rs` |
| Streaming disk model loader | `src/shell/model_loader.rs` | `tests/suite/m13_loader_tokenizer_sampler.rs` |
| Localhost IPC daemon, atomic store, sandbox | `src/shell/daemon.rs`, `store.rs`, `worktree.rs` | `tests/suite/m10_shell_daemon.rs`, `m14_fsm_audit_wave2.rs` |
| CLI commands (`doctor`, `generate`, `--json`) | `src/main.rs` | `tests/suite/m15_agent_ergonomics.rs` |

---

## 4. Machine-Readable CLI for Agents (`--json`)

Every inspection/generation command supports `--json` for deterministic single-line JSON output (no prose parsing needed):

- `thinking-core doctor --json` — environment, backend, GPU VRAM, default model readiness, daemon status.
- `thinking-core config --json` — Wave 0 trunk dimensions and 64K/128K KV budgets.
- `thinking-core status [port] --json` — local or live daemon state.
- `thinking-core inspect-model <dir> --json` — shard count, tensor count, weight GiB, tokenizer status.
- `thinking-core generate <dir> <prompt> [--quant bf16|q4] [--max-tokens N] [--think] [--temp F] [--top-p F] [--seed U] --json` — generated text, quant mode, token count, prefill ms, tok/s, `hip_graph` active flag.
- `thinking-core up --model <dir> [--quant bf16|q4] [--max-seq 2048] [port]` + `thinking-core ask <prompt> [--port 7878] [--max-tokens N] [--think] --json` — zero-reload hot-resident GPU daemon serving.

> **WSL2 ROCm Parsing Note:** AMD's `librocdxg.so` prints `Load/Unload librocdxg.so` diagnostic lines to stdout on WSL2. Always parse the stdout line starting with `{` when consuming `--json` output on WSL2.
