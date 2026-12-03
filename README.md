# Thinking Core

[![Built with AIKit](https://img.shields.io/badge/built%20with-AIKit-6f42c1)](https://github.com/AegeanWorks/AIKit)

Pure weight-level, infinitely expandable, 128K-context recursive thinking core in Rust + ROCm for fast thinking, coding, and multi-file editing.

## ⚡ 30-Second Cold-Start Quick Reference

- **Runtime Prerequisites**: Rust `1.85+` / Cargo (Windows & WSL2); optional WSL2 Ubuntu 24.04 + ROCm 7.2.1+ (`librocdxg`) for live AMD RX 9060 XT 16 GB execution.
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
├── configs/                  <- SmolLM3-3B (Apache 2.0) & RX 9060 XT 16 GB VRAM budget
├── docs/                     <- State-machine inventory, invariants, and transition tables
├── scripts/                  <- WSL2 Ubuntu 24.04 + ROCm 7.2+ (`librocdxg`) verify script
├── src/                      <- Rust core: model/, engine/, verify/, data/, eval/
├── tests/                    <- Consolidated `all.rs` + `suite/` (<100ms CPU tests)
└── .aikit/                   <- AIKit project memory: record, ledger, guidelines, ADRs
```

## 📜 License

Free for personal use under the Aegean License 1.1 (AL-1.1); see [LICENSE](LICENSE). Any commercial use needs the Aegean Commercial License 1.0 (ACL-1.0); see [COMMERCIAL.md](COMMERCIAL.md).
