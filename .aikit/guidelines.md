# Project Guidelines

Rules for this project only, written by people or AI agents. They add to AIKit's principles and
rank below them: a guideline never overrides a principle (PRINCIPLE-000 R6, PRINCIPLE-001 R4).
Add one with `aikit guideline <name> "<rule>" --source <user|ADR-NNN|person>`, or by
hand as one line below in the form `- **G-NNN** (source): rule`; IDs are never reused.

Persisted state carries a format version. A loader refuses a version it does not support,
without modifying or quarantining that file; older versions migrate when a migration exists.

## Rules
- **G-001** (user): Pure-weight inference invariant: zero external memory system, zero agent harness, and zero skills.md; all capability lives inside model weights.
- **G-002** (user): 100% Rust core with optional --features rocm (tch-rs C++ libtorch ROCm 7.2+); zero Python runtime and no custom .hip kernels unless profiling demands them.
- **G-003** (user): Everything must be lightning fast: <1.5s default builds, <100ms CPU tests, 200-350+ tok/s inference, <50ms incremental prefill, 0.5-1.0s micro-wave updates, 40-70ms Tier 1 KL gate.
- **G-004** (user): Default base model is HuggingFaceTB/SmolLM3-3B (Apache 2.0, 4 KV heads, NoPE, native <think>, 128K context) with Sparse Gated Expandable Experts on MLP+q/o_proj for infinite O(1) capability growth.
- **G-005** (user): Architecture discipline: Functional Core / Imperative Shell, push all I/O strictly to the edges (src/shell/ and main.rs), model all stateful behavior with explicit zero-I/O state machines, and optimize for maximum speed.
- **G-006** (user): Keep ThinkingCoreModel strictly modality-agnostic ([seq_len, hidden_size] -> [seq_len, hidden_size]) with dyn-safe ModalityEncoder<B> inputs, OutputHead<B> outputs, and deny-by-default policy-gated ActionExecutor edge plugins.
