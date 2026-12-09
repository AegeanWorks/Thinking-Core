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

# Manual 3B PLD benchmark: one 5-row Q4 verification batch vs 5 sequential steps
TC_BENCH_QUANT=q4 cargo test --release --features rocm --test all rocm_live_q4_pld -- --ignored --nocapture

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
- Rust and polyglot eval tasks shell out to `rustc`. Run eval/self-improve from a login shell or `export PATH="$HOME/.cargo/bin:$PATH"`; without it those tasks fail with `Failed spawning subprocess` and the same expert file scores about two tasks lower.

---

## 2. Six Non-Negotiable Rules (`G-001`–`G-006`)

1. **Zero inference scaffolding (`G-001`):** No external RAG/memory DB, no agent harness, no `skills.md`. All reasoning capability lives in neural weights.
2. **100% Rust + optional `--features rocm` (`G-002`):** Zero Python runtime, zero external crates in `Cargo.toml` unless explicitly approved. Keep default builds zero-GPU so Windows `aikit check` stays `<1 s`.
3. **Functional Core / Imperative Shell (`G-005`):**
   - **Pure Zero-I/O Core:** `src/model/`, `src/engine/`, `src/verify/`, `src/data/`, `src/eval/`, `src/types.rs`, `src/backend.rs`. **NEVER** import `std::fs`, `std::net`, `std::process`, or `std::env` here (enforced automatically by `m15_agent_ergonomics`).
   - **Imperative Shell (I/O edges only):** `src/shell/`, `src/main.rs`, `src/backend_rocm.rs`.
4. **KV-Preserving Experts (`G-004`):** Dynamic MoLoRA experts (`GatedExpertBank`) attach **ONLY** to `q_proj`, `o_proj`, and `MLP` — **NEVER** to `k_proj` or `v_proj` (keeps 64K–128K Radix KV warm across waves).
5. **Additive growth (`G-007`):** `GatedExpertBank.additive` sums every unmasked slot with weight 1 so a new zero-B slot is output-neutral at birth and trainable; one-slot banks remain bit-identical to top-k gating. Router-aware multi-slot persistence is tracked by ADR-004.
6. **Explicit State Machines (`G-005`):** Before changing any stateful logic (`WaveFSM`, `GpuArbiter`, `LiveCoreSession`, `WaveChain`, `RadixKvCache`, `AtomicStore`, `ReusableSandbox`), read [state_machines.md](state_machines.md) and keep its invariants & tables updated.
7. **Modality-Agnostic Trunk (`G-006`):** Keep `ThinkingCoreModel::forward_hidden` operating strictly on `[seq_len, hidden_size] -> [seq_len, hidden_size]`; future modalities plug in via `ModalityEncoder<B>` / `OutputHead<B>` (`src/model/modality.rs`), and external actions go through deny-by-default `ActionPolicy` (`src/verify/actions.rs`).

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
| Greedy PLD speculative verification (gamma=4) | `src/engine/spec_decode.rs`, `backend_rocm.rs`, `kernels/thinking_kernels.hip` | `tests/suite/m17_pld_spec_decode.rs`, `m12_rocm_smoke.rs` |
| Stateful chat transcript & streaming IPC | `src/engine/conversation.rs`, `shell/daemon.rs`, `main.rs` | `tests/suite/m18_conversation_stream.rs` |
| Verified-task GPU micro-waves & expert persistence | `src/engine/self_improve.rs`, `engine/micro_trainer.rs`, `model/expert_checkpoint.rs`, `shell/gpu_train.rs`, `shell/expert_store.rs` | `tests/suite/m19_self_improve.rs`, `m12_rocm_smoke.rs` |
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
- `thinking-core generate <dir> <prompt> [--quant bf16|q4] [--max-tokens N] [--think] [--temp F] [--top-p F] [--seed U] [--no-pld] --json` — generated text, quant mode, token count, prefill ms, tok/s, `hip_graph` active flag.
- `thinking-core eval <dir> [--quant bf16|q4] [--experts PATH] [--split val|test|all|train] [--suite JSONL] [--think] [--profile full|fast] [--math N] [--reasoning N] [--pairs N] [--code N] [--polyglot N] [--repo N] [--nlmath N] [--refactor N] [--testauthor N] [--repopatch N] [--longdoc N] [--schema N] [--repo-proc N] [--context N] [--anvil N|--ood N] [--repair-turns 0|1] [--max-tokens N] [--save-outcomes FILE] [--audit-log FILE] [--compare FILE] [--compare-files A B] [--compare-categories A B] [--alpha F] [--comparisons N] --json` — unified 3-way split math/5-family reasoning/Rust/Python/C++/HTML/mini-repo/context/Anvil/JSONL eval with 3-pillar + readable sub-skill breakdown, Wilson/Newcombe 95% CIs, Bonferroni-adjusted exact McNemar's test, optional `Repair@2`, Wave-0 canary KL, and pure `--no-pld` `tok/s`. `--profile full` pins the balanced 241-task Validation suite (92 Coding & SWE, 82 Reasoning & Math, 67 Context & Recall); any explicit count flag still overrides the preset, regardless of flag order. `--think` raises the token cap to 512 unless `--max-tokens` is explicit, and `--split all` keeps the preset counts rather than doubling them per split. Anvil is the internal OOD suite; reports split it into code comprehension, exact recall, long context and short reasoning. `--repo-proc N` adds N procedural supplemental repo tasks; they are not part of frozen v1 and are reported under `mini_repo`. `--longdoc N` adds answer+citation long-document tasks (`doc-*` ids) and `--schema N` adds JSON-schema tasks (`schema-*` ids). `--repopatch N` adds repo-patch tasks from the vendored, pinned `heck` snapshot (visible failing test + hidden case, unified diff applied, `patch-*` ids). `--refactor N` adds multi-file Rust refactor tasks (full-file rename, compile+tests+stale-symbol+API checks) and `--testauthor N` adds mutation-scored test-authoring tasks (`refac-*`/`tsta-*` ids). `--nlmath N` adds benchmark-v2 natural-language math tasks (`nlm-*` ids) from five unseen templates with exact integer answers and disjoint Train/Validation/LockedTest seed bands. External `--suite` JSONL tasks accept `kind` `math` (integer expected), `exact` (string match), `rust` (harness compiled with rustc) or `python` (response plus harness run by the sandboxed Python interpreter), so GSM8K and HumanEval/MBPP can be evaluated through the same batched decoder.
- `thinking-core self-improve <dir> [--cycles N] [--quant bf16|q4] [--think|--no-think] [--experts PATH] [--baseline FILE] [--suite JSONL] [--load-traces FILE] [--save-traces FILE] [--save-candidate FILE] [--save-candidate-experts PATH] [--profile full|fast] [--train-math N] [--train-reasoning N] [--train-offset N] [--train-code N] [--train-polyglot N] [--train-repo N] [--train-perturb N] [--train-exact N] [--samples K] [--steps N] [--train-layers K] [--rank R] [--lr F] [--cpo-beta F] [--cpo-gamma F] [--sft-weight F] [--eval-math N] [--eval-reasoning N] [--eval-pairs N] [--eval-code N] [--eval-polyglot N] [--eval-repo N] [--eval-context N] [--eval-anvil N] [--max-tokens N] [--alpha F] [--comparisons K] [--kl-budget F] [--min-tps F] [--search-waves N] [--search-scale F] [--grow-rank R] [--gate-external SUITE=TSV] [--confirm-baseline FILE] --json` — continuous multi-cycle loop with rotating `Train` seeds, replay-buffer accumulation, frozen-prefix top-K GPU LoRA + CPO-SimPO, immutable Wave-0 KL anchor, unified `Validation` McNemar ratchet, and adaptive LR backoff. `--profile full` selects the balanced 241-task evaluation mix with a 24-task Rust train batch (15 rotating static + 9 fresh procedural tasks per cycle); explicit flags override the preset. `--min-tps F` adds a pure no-PLD single-stream throughput floor to the promotion gate; when set, each cycle uses the median of three 128-token probes and rolls back a candidate below the floor. `--confirm-baseline FILE` makes a dev-gate pass conditional on a LockedTest (240) comparison against FILE; a failed confirmation rolls back the candidate instead of saving it. `--train-perturb N` adds N Train-only counterfactual math pairs (correct count vs boundary-flipped count, two hard CPO examples each). `--train-repo N` adds N procedural mini-repo Train tasks (supplemental; never part of frozen v1) with greedy, batched-retry and reference-fallback traces. Unsolved Train math tasks contribute a locally generated, verifier-checked parity derivation (process supervision) when the prompt matches the parity-counting family, and other families fall back to the exact reference answer (the model's wrong attempt stays the CPO negative); context tasks draw from a dedicated fresh offset band (seeds 12k+) while remaining Train-only. `--search-waves N` switches to accuracy-aligned antithetic expert search: it evaluates the live Validation suite, perturbs the active slot `B` with a Rademacher radius that follows KL headroom (`--search-scale`, default 0.01; doubles while a rejection stays under half the budget, halves near it), accepts only a strict matched-accuracy gain inside the Wave-0 KL budget (equal accuracy never passes), confirms every accepted wave on LockedTest when `--confirm-baseline FILE` is given, and persists only the final accepted state; `--baseline` and trace flags are ignored in this mode. `--save-candidate-experts PATH` persists the trained slot even when the gate rejects it, for offline fusion; `compact-experts --in FILE --out FILE --rank R --json` truncates a fused delta back to rank R with a QR + one-sided Jacobi SVD, so another fusion can stack under the rank-64 ceiling; `grow-experts --in FILE --out FILE --slots N --additive --json` appends zero-B slots and switches the bank to additive mode (checkpoint v2 persists the flag, v1 still reads as routed); `fuse-experts --base FILE --a FILE --b FILE --out FILE [--weight-a F] [--weight-b F] --json` combines checkpoints exactly by rank concatenation so the fused delta is `(1-wa-wb)*base + wa*a + wb*b` with no SVD. `--gate-external SUITE.jsonl=BASELINE.tsv` (repeatable) makes the external regression gate mandatory: after the Validation and LockedTest gates pass, the candidate is evaluated on the suite and rolled back unless its improvements are at least its regressions against the fixed baseline, so internal gains can never be bought with public-benchmark loss. `--grow-rank R` (with `--experts`) expands every top-half bank from its checkpointed rank to R (<=64) by embedding the accepted delta in the first rows/columns, seeding new `A` columns and zeroing new `B` rows, so the output is bit-identical at birth while the trainer learns the new directions.
- `thinking-core up --model <dir> [--quant bf16|q4] [--max-seq 2048] [--train] [--train-every N] [--train-tasks N] [--kl-budget F] [--train-scale F] [--experts PATH] [port]` + `thinking-core ask <prompt> [--port 7878] [--max-tokens N] [--think] [--stream] --json` — zero-reload hot-resident GPU daemon with stateful multi-turn history and optional autonomous expert micro-waves.
- `thinking-core reset [port]` — clear the daemon conversation history and KV prefix record.
- `thinking-core train [waves] [port]` — run verified-task expert micro-waves on a running hot daemon (works even without `--train`).

### Stateful multi-turn & streaming

`up --model` keeps a token-ID transcript (`ChatTranscript`) across `ask` calls: each turn appends the SmolLM3 user turn, and the next prefill starts at the exact verified KV prefix, so only the new user turn plus the prior unverified pending token are prefilled. Measured on RX 9060 XT Q4: first-turn prefill 950.6 ms, follow-up turn prefill 71.3 ms with `reused_prefix=88`; a two-turn conversation recalled a fact stated in turn 1. JSON adds `prompt_tokens`, `history_turns`, and `history_reset`.

History resets (reported as `history_reset=true`) when `--think` toggles, when `reset` is sent, or when `prompt + max_tokens + 4 (+8 template slack)` would exceed `--max-seq`; the current user turn is re-added after the reset. Draft windows are clamped to remaining KV rows, so a γ=4 batch never overflows the cache. The final emitted token may have no KV row (`SpecDecodeOutput::kv_tokens`); the next turn re-prefills it.

`ask --stream` sends `GENERATE_STREAM <max_tokens> <0|1> <prompt>` (the 0/1 is the think flag). The daemon writes `TOKEN <hex-utf8>` lines as each committed token decodes (only complete UTF-8 prefixes are emitted, so multi-byte characters never split), then one `END <json>` line; failures end with `ERR <msg>`. Live measurement: first token 80.8 ms vs 846.5 ms total for 48 tokens. `RESET` replies `OK reset`; streaming requires `up --model` (the CPU daemon returns an explicit error).

### Live GPU self-improvement micro-waves

`up --train` runs one verified-task wave before every `--train-every`-th turn (default 4), and `train [waves]` triggers waves on demand. Each wave:

1. Builds procedural modular-arithmetic tasks whose exact integer answers are generated and verified locally (`engine/self_improve.rs`, anti-memorization), and primes the assistant turn with `The answer is ` so teacher-forced scoring measures the integer prediction instead of prose.
2. Scores the committed expert state by teacher-forced mean NLL and argmax correctness of every canonical-answer token (`GpuResidentModel::forward_all_logits_gpu`). Accuracy is the primary acceptance signal; NLL only breaks accuracy ties, so the loop optimizes what the task actually verifies.
3. Tries an antithetic pair of deterministic Rademacher perturbations (`+scale` and `-scale`, initial 0.002) on the active (last) slot `B` of every top-half Q/O/MLP expert bank. The radius adapts: halves after rejections, grows 1.5x after accepts, floor 1e-4.
4. Rescores the suite and measures KL drift of the next-token distribution on a fixed anchor prompt.
5. Keeps the better side only when verified-answer accuracy strictly improves (or ties with NLL improved by >= 1e-6) and KL <= `--kl-budget`; every rejected or errored trial is undone exactly (bit-identical weights).

Accepted deltas plus wave/accepted counters and the adaptive radius are written atomically (temp + fsync + rename + `.bak`) to `<model_dir>/experts.tc` (or `--experts PATH`) with an FNV-1a checksum, magic, shape and ordering validation, so an interrupted restart resumes with the same perturbation scale. Startup reloads that file even without `--train`; a corrupt primary falls back to `.bak`, and validation failures only warn. Training uses its own KV caches/workspace, so serving KV prefix reuse and conversation state are untouched; the daemon stays single-threaded to avoid GPU races, so automatic waves add latency to the triggering turn (~2.6 s per wave with 2 tasks on RX 9060 XT Q4).

Live proof (WSL2, SmolLM3-3B Q4): 4 daemon waves accepted 4/4 (last baseline 5.74140 -> 5.68345 NLL/token, KL 0.00107, verified-answer accuracy held at 1/4 with NLL tie-break), persisted a 14 MB `experts.tc`, and a restart resumed that baseline with the saved radius 0.01013; the next accepted wave took it to 0.01519. `status` reports `train_enabled`, `train_waves`, `train_accepted`, `train_slots`, `turns_since_train`; counters reflect the last persisted checkpoint, and TRAIN output includes `acc=<matched>/<tokens>` and the adaptive `scale`.

> **PLD note:** Greedy decode uses adaptive Prompt Lookup speculative decoding (gamma=4). A 5-row Q4 verification batch uses the shared-weight multirow kernel (`1.76x` faster than five sequential steps on RX 9060 XT); low-acceptance batches automatically fall back to plain greedy for 16 steps. JSON adds `pld_drafted` and `pld_accepted`; pass `--no-pld` to `generate` for A/B benchmarks.
> **WSL2 ROCm Parsing Note:** AMD's `librocdxg.so` prints `Load/Unload librocdxg.so` diagnostic lines to stdout on WSL2. Always parse the stdout line starting with `{` when consuming `--json` output on WSL2.
