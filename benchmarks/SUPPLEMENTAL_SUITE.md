# Supplemental capability suite (post-v1)

> **Status:** the 24-task procedural repo tranche is implemented in `src/verify/repo_proc.rs` and
> exposed as `eval --repo-proc N`. These tasks are **not** part of frozen benchmark v1 and must be
> reported with their own baseline. v1 remains the promotion headline.
>
> Coverage: `procedural_repo_suite_has_24_unique_4_family_tasks` (fast) and
> `procedural_repo_reference_solutions_pass` (ignored, runs all 24 Python repos).

## Why

v1 has blocks too small for inference: repo (6), Anvil short reasoning (2), Anvil long context (7),
Rust (15), counterfactual pairs (20), exact recall (24). The supplemental suite raises those blocks
to a descriptive minimum without changing v1 or invalidating `v3_base_val_241.tsv`.

## Target composition

| Block | v1 | New | Target | Source |
|---|---:|---:|---:|---|
| Repo patch | 6 | +24 | 30 | custom mini-repo |
| Anvil short reasoning | 2 | +28 | 30 | custom Anvil JSONL |
| Anvil long context | 7 | +23 | 30 | custom Anvil JSONL |
| Rust code generation | 15 | +15 | 30 | custom procedural |
| Counterfactual pairs | 20 | +10 | 30 | custom procedural |
| Exact recall | 24 | +6 | 30 | custom Anvil JSONL |
| **Total** | **74** | **+106** | **180** | |

## Repo task design

The current 6 repo tasks are 3 fault-localization + 3 multi-file Python patches. A first
supplement should add **24 tasks in four families** (6 each), not 24 copies of the same shape:

1. fault localization (exact `file:function`),
2. cross-file precedence/config merge patch,
3. state/queue/ordering patch,
4. normalization/validation patch.

Implemented as `procedural_repo_tasks(offset, count)` in `src/verify/repo_proc.rs`: 24 tasks
(6 per family), deterministic module/function names, values and test assertions, with a reference
response per task. Use `eval --repo 0 --repo-proc 24` for the supplemental run. Keep these tasks in
the separate supplemental suite; do not add them to v1.

## Token-size evidence (measured)

On the current 6 repo tasks with wave14 experts:

| --max-tokens | Repo result | Truncation | Failures |
|---:|---:|---:|---|
| 256 | 1/6 | 0 | same 5 failures |
| 512 | 1/6 | 0 | same 5 failures |

**Conclusion:** for these repo tasks the bottleneck is patch correctness/answer format, not output
length. Do not raise the global eval token budget. Use a larger per-block budget only if a new,
longer repo task family shows truncation; test it on that family alone.

The implemented 24-task procedural tranche reproduces the same result: base `7/24` at 256,
wave14 `7/24` at 256, and wave14 `7/24` at 512. Token size does not move this block; repo training
signal is the missing ingredient.

## Repo training gap

The v1/v4 run showed many repo-proc failures were **format contamination** (the model put prose or a
fenced block after the `=== FILE:` header). The parser now extracts the first fenced Python block
even when preceded by prose. Measured effect:

- Parser fix + original prompts: `7/24` (neutral; syntax errors become real patch failures).
- Parser fix + tighter "no explanations/fences" prompts: `1/24` (regression; reverted).
- Remaining failures are logical patch errors (wrong precedence/order/normalization), not truncation.

Treat the repo block as a capability gap requiring repo training, not a prompt-format issue.

The eval was flat at `7/24` on the procedural repo tranche before that parser fix and `1/6` on the static v1 repo block,
while no Train self-play category currently collects repo traces. The next improvement is a
**Train-only procedural repo category**:

- use `procedural_repo_tasks(1000 + offset, count)` so Train IDs/prompts are disjoint from the
eval supplement (offset 0);
- add `repo_tasks` to `SelfPlayOptions`, `--train-repo N`, and the `full` profile train mix;
- collect greedy and sampled patches, verify with `verify_mini_repo_sandboxed`, and fall back to
the reference patch for a winning trace;
- record `repo` phase seconds in the self-play log;
- evaluate on the 241 suite and the repo-proc 24 suite after the wave.

Do not add these Train tasks to v1 or the supplemental eval set.

## Statistical note

- n=6 is an anecdote: one task moves the rate by 16.7 pp.
- n=30 is descriptive: at p≈0.5 the 95% CI is roughly ±18 pp; at p≈0.17 it is roughly ±13 pp.
- A 10 pp repo claim needs roughly 100+ tasks (and paired power depends on discordant pairs), or a
  public repo benchmark with its own harness and contamination check.
- Do not call n=30 "proper inference"; call it a descriptive minimum.

## Rules

- Separate task IDs and a separate outcome file; never merged into v1.
- Same verifier and pass@1 semantics as v1.
- Disjoint from v1 Train/Validation/LockedTest and from existing Anvil Validation/LockedTest.
- Report n, pass rate, Wilson CI and discordant counts per block.
- A block-level inferential claim still requires a power check; n=30 is descriptive, not a guarantee.
- Once the supplemental suite is stable, it can become benchmark v2 with a new baseline.

## Acceptance

- 106 new verified tasks, no duplicate prompts with v1.
- A supplemental baseline and a wave14 comparison.
- No change to the v1 241 manifest or saved v1 outcomes.
