# Decisions

Why this project is built the way it is, oldest first. One entry per decision that changes a
contract, a dependency, a data format or the architecture; IDs are consecutive and never reused.

<!-- Entry format:
### ADR-NNN: <decision in one line>
- **Date**: YYYY-MM-DD
- **Status**: Accepted
- **Context**: <what forced the decision>
- **Decision**: <what was decided>
- **Consequences**: <what follows, including what it costs>
-->

### ADR-001: Pure-Weight Rust + ROCm Expandable Thinking Core (v10)
- **Date**: 2026-12-03
- **Status**: Accepted
- **Context**: Need a fast, high-context (64K-128K), infinitely expandable pure-weight thinking core for coding, surgical editing, and reasoning on AMD RX 9060 XT 16 GB (WSL2 ROCm 7.2+).
- **Decision**: Single-crate Rust with --features rocm gating tch-rs (libtorch ROCm), SmolLM3-3B native bf16 trunk, Sparse Gated Expandable Experts on MLP+q/o_proj, Zero-Copy Split-KV LSE attention, 4 static HIP graphs, pre-warmed git-worktree verifiers, and 3-tier anti-gaming eval gates.
- **Consequences**: Default cargo test and aikit check run in <100ms on Windows and WSL2 without libtorch; live GPU execution uses --features rocm in WSL2.
