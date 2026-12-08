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

### ADR-002: Verifier-checked process supervision for unsolved Train math traces
- **Date**: 2026-12-08
- **Status**: Accepted
- **Context**: Waves 17-32 never promoted: candidates changed only 1-31 of 241 Validation tasks with net -11..+0. A controlled 12-step, 4-layer run improved train NLL 2.2614->2.2033 inside the KL budget but regressed Validation math 21->16, because 32 of the 128 wave-32 math traces taught a bare reference integer (34 of 95 pooled) with no derivation, so stronger optimization learned to guess numbers.
- **Decision**: `math_logic::procedural_reference_solution` generates a parity derivation for the procedural parity-counting family, re-counts it locally, and is used as the winning reply for unsolved Train math puzzles; other families keep the bare exact answer. The trace TSV format and expert checkpoint format are unchanged.
- **Consequences**: Hard-example supervision teaches the derivable step instead of only the answer, and every generated solution is re-verified before it can enter the replay buffer. Longer training no longer sees a "blurt the integer" target; the A/B against the unfixed traces is the acceptance evidence.

### ADR-003: Grow expert capacity by rank expansion, not slot replacement
- **Date**: 2026-12-08
- **Status**: Accepted
- **Context**: Waves 17-32 never promoted. LoRA gradients (1-4 layers, 6-40 steps, four objective mixes), cross-wave data, category-focused batches and accuracy-aligned B perturbations (three waves, 0.01-0.08 radius) all netted <= 0 on Validation; W14 is a local optimum of the single rank-16 slot that every wave overwrites. The project's growth claim needs new capacity, not another step in the same subspace.
- **Decision**: Add a rank-expansion path that embeds the accepted slot's delta into a higher-rank slot: copy `A` into the first r columns and `B` into the first r rows so `A@B` is bit-identical, seed the new `A` columns at the existing 0.02 scale and leave the new `B` rows zero. The single active slot keeps its routing and output at birth; the trainer (rank <= 64) then learns directions that did not exist in rank 16. The checkpoint format already stores rank, so no format change is needed.
- **Consequences**: Capacity grows additively without touching the router; a rank-expanded candidate passes the same Validation/LockedTest gate and is discarded on failure. Training cost and slot VRAM scale with rank/16. A CPU test must prove the delta is preserved bit-exactly before any GPU run.

### ADR-004: Additive expert growth for a selectable new slot
- **Date**: 2026-12-08
- **Status**: Accepted
- **Context**: The loop overwrites one rank-16/32 slot per bank and the fused 123/241 state is a sharp optimum: retraining nets -5..-10, fusion of new candidates 114..123, and rank compaction below 32 loses the gains. With top-k=1, a newly spawned zero-bias slot has logit 0 and is never selected when the existing slot's logit is positive, so capacity cannot grow without a router change.
- **Decision**: Add `GatedExpertBank.additive`: when set, every unmasked slot contributes with weight 1 instead of softmax routing. A single-slot bank is bit-identical to top-k gating (the only gate weight is 1), and a newly spawned zero-B slot is exactly output-neutral at birth while receiving the full training gradient. The mode is pure bank state, proven by tests; checkpoint persistence and multi-slot trainer/GPU support are the follow-up milestones.
- **Consequences**: Capacity can grow additively without a learned router. Existing single-slot checkpoints behave identically. Multi-slot evaluation/training requires the GPU expert mirror and top-K LoRA trainer to stop assuming exactly one slot, and the checkpoint format needs a per-bank mode byte (v2) with v1 read compatibility.

### ADR-005: Benchmark v2 categories and mandatory external gates
- **Date**: 2026-12-08
- **Status**: Accepted
- **Context**: The 241-task internal suite measures seed generalization over the project's own generators: internal 92 -> 123 while GSM8K fell 148 -> 143 and HumanEval 62 -> 54. A promotion gate on the internal suite alone therefore selects suite overfitting, not capability.
- **Decision**: Adopt the six benchmark-v2 categories in `docs/benchmark_v2_plan.md` (natural-language math, real repo patches, multi-file refactor, test authoring by mutation score, long-document retrieval, instruction/schema) and make external anchors mandatory: `--gate-external SUITE=BASELINE` (repeatable) rolls back any candidate whose external regressions exceed its improvements, after the internal and LockedTest gates.
- **Consequences**: Promotions can no longer trade public capability for internal tasks. New datasets are vendored with licenses and hashes (no network at eval). The full suite grows to ~470 tasks, so routine waves use category subsets and releases run the full suite. The external gate itself is proven: a wave14 candidate that passed the internal base gate was rejected with "gsm8k200.jsonl lost ground (14 regressions vs 11 improvements)".
