# Thinking Core

<!-- aegean:media:start -->
<p align="center"><img src="assets/social-preview.svg" alt="Thinking-Core social preview" width="100%"></p>
<p align="center"><a href="LICENSE"><img src="https://img.shields.io/badge/license-AL--1.1-2f9e44" alt="License"></a> <a href="https://github.com/AegeanWorks/AIKit"><img src="https://img.shields.io/badge/AIKit-integrated-6f42c1" alt="AIKit Integrated"></a></p>
<!-- aegean:media:end -->


Pure weight-level, infinitely expandable, 128K-context recursive thinking core in Rust + ROCm for fast thinking, coding, and multi-file editing.

> **Archived**: Retired by operator request on 2026-12-11. (archived 2026-12-11). This project is read-only; its GitHub repository is archived.

## ⚡ 30-Second Cold-Start Quick Reference

- **Runtime Prerequisites**: Rust `1.85+` / Cargo (Windows & WSL2); optional WSL2 Ubuntu 24.04 + ROCm 7.2.1+ (`librocdxg`) for live AMD RX 9060 XT 16 GB execution.
- **Agent Quick-Start**: Read [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md) for exact Windows/WSL2 commands, file map, `--json` CLI contracts, and guardrails.
- **Canonical Regression Shield Gate**:
```bash
cargo +stable-x86_64-pc-windows-gnu test
```

### 🛠️ AIKit Commands (run from the AIKit folder)
| Role | Command |
|---|---|
| Status, task and gates | `aikit status thinking-core` |
| Phase 4: every gate | `aikit check thinking-core` |
| Repair memory and map, then check | `aikit fix thinking-core` |
| Resume an interrupted task | `aikit resume thinking-core` |

## Benchmark Profiles & 3-Pillar Scorecard

`thinking-core eval --profile full` runs the balanced 241-task Validation suite: **92 Coding & SWE** (code generation, repo patching, code tracing), **82 Reasoning & Math** (math, reasoning, counterfactual pairs), and **67 Context & Recall** (long-context retrieval and exact recall). The summary prints both the three capability pillars and the readable sub-skill labels (`code-gen`, `repo-patch`, `code-trace`, `math`, `reasoning`, `counterfactual`, `long-context`, `recall`). `--profile fast` is a short smoke mix. Individual `--math`/`--code`/... and `--train-*` flags override any preset value, in any argument order. `--think` still raises the token cap to 512 unless `--max-tokens` is explicit, and `--split all` keeps the preset counts instead of doubling them per split. The 241 suite is an internal composite (173 custom + 68 embedded Anvil tasks), not a public benchmark; see [`benchmarks/BENCHMARK_CARD.md`](benchmarks/BENCHMARK_CARD.md) for the frozen v1 composition, scoring, provenance, splits and limitations. Anvil is the internal OOD suite, reported as code comprehension, exact recall, long context and short reasoning; `--anvil`/`--ood` controls its count. `--repo-proc N` runs N procedural supplemental repo tasks; they are separate from the frozen 241 v1 suite.

On-policy self-play batches up to four samples per prompt (shared-prompt prefill) and verifies with a work-stealing pool of 4-8 sandbox workers. Rust training also draws fresh procedural tasks each cycle, so continuous waves are no longer limited to the fixed Train set. When a Train math puzzle stays unsolved, the trace now teaches a locally generated parity derivation re-counted against the exact answer instead of a bare integer, so hard examples supervise reasoning rather than a guessed answer. The measured wave-17..32 plateau and the controlled experiments behind this recipe are recorded in [`docs/self_improve_plateau.md`](docs/self_improve_plateau.md). `self-improve --search-waves N` adds an accuracy-aligned mode: it evaluates Validation live, perturbs the active expert slot with an adaptive Rademacher radius, keeps only strict matched-accuracy gains inside the KL budget, and confirms on LockedTest before persisting. `--grow-rank R` expands the accepted expert bank to rank R (<=64) without changing its output at birth, giving the trainer capacity that the rank-16 slot did not have. `--save-candidate-experts PATH` keeps rejected trained deltas, and `fuse-experts` combines checkpoints exactly by rank concatenation, so independently improved deltas can be merged instead of discarded; `compact-experts` truncates a fused delta back to a lower rank with a QR + Jacobi SVD when the 64-rank ceiling would block another fusion.

## Speculative Decoding (PLD)

Greedy decode uses adaptive Prompt Lookup speculative decoding (`gamma = 4`). One batched verification pass checks up to `1 + gamma` tokens, and a shared-weight Q4 multi-row kernel reads each packed weight once per 8-row tile. Low-acceptance batches disable drafting for 16 steps, so chat never regresses below plain greedy decode. On RX 9060 XT Q4, a 5-row verification batch is 1.76x faster than five sequential decode steps; pass `--no-pld` to `generate` for A/B benchmarks.

## Multi-Turn Chat & Streaming

`up --model` keeps the conversation as token IDs and reuses the exact verified KV prefix, so follow-up turns prefill only the new user message (measured 950.6 ms first turn vs 71.3 ms follow-up on RX 9060 XT Q4). `ask --stream` prints tokens as they decode through `GENERATE_STREAM`/`TOKEN` IPC lines (first token at 80.8 ms of an 846.5 ms, 48-token reply), and `thinking-core reset [port]` clears history. History resets automatically on think-mode changes or KV budget overflow and reports `history_reset` in JSON.
## Self-Improving Micro-Waves

`up --train` autonomously adapts the top-half expert adapters from procedurally generated math tasks with exactly verified integer answers: it primes the assistant turn with `The answer is`, tries an antithetic perturbation pair with an adaptive radius, rescores verified-answer token accuracy and teacher-forced NLL, gates on anchor-prompt KL drift, keeps only accepted deltas, and atomically persists them (with the adaptive radius) to `<model_dir>/experts.tc` (checksummed, `.bak` recovery) for reload across restarts. `train [waves]` triggers waves on demand and `status` reports `train_waves`/`train_accepted`/`train_slots`. The loop is random-search based (no backprop), operates on its own KV caches, and leaves serving conversation state untouched.

## 📦 What's Inside

```text
thinking-core/
├── .gitattributes            <- LF line endings on every platform
├── .gitignore                <- transient AIKit state, target/, and local weights excluded
├── Cargo.toml                <- Single fast-compiling Rust crate (`--features rocm` optional)
├── Cargo.lock                <- Reproducible dependency lockfile
├── build.rs                  <- Optional `--features rocm` linker hook (`/opt/rocm/lib`)
├── LICENSE                   <- Aegean License 1.1 (AL-1.1): free personal use
├── COMMERCIAL.md             <- Commercial licensing terms
├── LICENSES/                 <- REUSE license texts
├── REUSE.toml                <- Machine-readable SPDX metadata
├── README.md
├── inventory.py              <- AI-compat inventory: kind|name|locator lines (ADR-315)
├── demo.py                   <- AI-compat scripted drive: WORLD-DELTA lines (ADR-315)
├── assets/                   <- Approved AegeanWorks brand SVG assets
├── configs/                  <- SmolLM3-3B (Apache 2.0) & RX 9060 XT 16 GB VRAM budget
├── docs/                     <- State-machine inventory, invariants, and transition tables
├── kernels/                  <- Optional `--features rocm` fused RDNA 4 (`gfx1200`) HIP kernels
├── scripts/                  <- WSL2 Ubuntu 24.04 + ROCm 7.2+ (`librocdxg`) verify script
├── benchmarks/               <- Disjoint Anvil JSONL validation & locked_test suites
├── bench_v2/                 <- Pinned vendored crates (license, PIN, SHA256) for repo-patch tasks
├── src/                      <- Rust core: model/, engine/, verify/, data/, eval/
├── tests/                    <- Consolidated `all.rs` + `suite/` (<100ms CPU tests)
└── .aikit/                   <- AIKit project memory: record, ledger, guidelines, ADRs
```

<!-- aegean:brand-assets:start -->
## 🎨 Brand Assets

> **AI-Generated Brand Artwork.** The banner and logo are **AI-generated brand assets**. They are illustrative and may not literally depict every feature or the full project scope.
<!-- aegean:brand-assets:end -->

## 📜 License

Free for personal use under the Aegean License 1.1 (AL-1.1); see [LICENSE](LICENSE). Any commercial use needs the Aegean Commercial License 1.0 (ACL-1.0); see [COMMERCIAL.md](COMMERCIAL.md).
