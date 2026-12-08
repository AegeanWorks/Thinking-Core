# Benchmark Card — v1 (241-task internal composite)

> **Status:** frozen v1. This is an **internal** benchmark for regression tracking and promotion.
> It is **not** a public benchmark and its scores are not comparable to public model leaderboards.

## What it measures

The v1 suite is a task-weighted composite of coding, reasoning, and context/recall tasks.
The primary endpoint is the paired Validation pass rate over all 241 tasks.

## Claim status (2026-12-08)

- **Development set (241 Validation):** base `92/241`, Wave14 `120/241` (`+28`, exact McNemar `p=0.00009`).
- **Held-out confirmation (240 LockedTest):** base `97/240`, Wave14 `104/240` (`+7`, 25 gains / 18 losses, exact one-sided McNemar `p=0.18`).
- **Verdict:** Wave14 is the best checkpoint on the development set, but **no out-of-sample improvement is confirmed**. Do not present the +28 dev result as a general improvement; 241 is the iteration signal and 240 is the confirmation set.

| Block | Skill | Source | n |
|---|---|---|---:|
| Math | math | custom-procedural | 30 |
| Reasoning | reasoning | custom-procedural | 30 |
| Counterfactual pairs | counterfactual | custom-procedural | 20 |
| Rust code generation | code-gen (Rust) | custom-procedural | 15 |
| Python code generation | code-gen (Python) | custom-procedural | 12 |
| C++ code generation | code-gen (C++) | custom-procedural | 12 |
| HTML generation | code-gen (HTML) | custom-procedural | 12 |
| Repo patch | repo-patch | custom-procedural | 6 |
| Long context (custom) | long-context | custom-procedural | 36 |
| Code comprehension (Anvil) | code-comprehension | custom-anvil | 35 |
| Exact recall (Anvil) | exact-recall | custom-anvil | 24 |
| Long context (Anvil) | long-context | custom-anvil | 7 |
| Short reasoning (Anvil) | short-reasoning | custom-anvil | 2 |
| **Total** | | **173 custom + 68 Anvil** | **241** |

The machine-readable block manifest is `BENCHMARK_V1_BLOCKS` in `src/eval/manifest.rs`.
The test `benchmark_v1_manifest_matches_generated_tasks` expands the generators and verifies every
task ID maps to exactly one block with the counts above.

## Scoring and estimand

- **Pass@1**, no partial credit.
- Math/reasoning/counterfactual: exact answer match.
- Rust: hidden `#[cfg(test)]` harness compiled and run with `rustc`.
- Python/C++/HTML: sandboxed language test harness.
- Repo patch: sandboxed file patch plus tests.
- Anvil: exact answer match.
- **Primary estimand:** task-weighted pass rate over the 241 Validation tasks.
- **Primary test:** exact McNemar on paired per-task outcomes, 95% CI, alpha 0.05, with
  Bonferroni correction across the wave count being compared.
- **Secondary:** the three pillars and the skill blocks. Block results are exploratory; do not
  promote on a block with too few tasks/discordant pairs.

## Splits

- **Train:** self-play only; never evaluated for promotion.
- **Validation:** the 241-task v1 suite; used for iteration and the primary McNemar.
- **LockedTest:** the full `--split test` suite — **240 tasks** (173 custom held-out + 67 Anvil);
  reserved for final confirmation before a "better" claim. It is **not** the 67-task Anvil block alone.

## Promotion policy

- Validation McNemar is the iteration/promotion signal for a wave.
- A candidate may be called **better** only after the full LockedTest suite (240 tasks) also confirms it.
- The current `self-improve` cycle gate uses Validation; `--confirm-baseline FILE` now adds a blocking LockedTest comparison before a checkpoint is saved.
- Block-level results are diagnostic and do not promote on their own.

## Provenance

- **100% internal.** The custom procedural families and the embedded Anvil JSONL suites are authored
  in this repository.
- **Anvil is not a public benchmark.** It is an internal embedded OOD suite with four blocks:
  code comprehension (35), exact recall (24), long context (7), short reasoning (2).
- There is currently **no public benchmark anchor** in v1. External claims require a separate public
  benchmark harness and contamination check.

## Contamination policy

- Train / Validation / LockedTest task IDs and prompts are tested for disjointness.
- Anvil Validation and LockedTest are disjoint.
- Procedural Train seeds are disjoint from Validation and LockedTest seed bands.
- If public anchors are added later, they need their own contamination check (training-data overlap)
  before they can be used for promotion.

## Known limitations

- Several blocks are underpowered for inference: repo (6), Anvil short reasoning (2),
  Anvil long context (7), Rust (15), counterfactual pairs (20), exact recall (24).
- The evaluation is deterministic greedy; the task sample is the unit of variance. Repeated runs on
  the same tasks do not add statistical power.
- The composite is task-weighted, so large blocks dominate the headline.
- The suite is internal-only and does not establish external validity.
- The supplemental plan for underpowered blocks is [`SUPPLEMENTAL_SUITE.md`](SUPPLEMENTAL_SUITE.md); it is separate from frozen v1.

## v1 observed result and power (base vs wave14)

| Block | n | Base | Wave14 | Improve | Regress | Wilson 95% (wave14) |
|---|---:|---:|---:|---:|---:|---:|
| math | 30 | 14/30 | 21/30 | 9 | 2 | [52.1, 83.3] |
| reasoning | 30 | 13/30 | 13/30 | 4 | 4 | [27.4, 60.8] |
| counterfactual | 20 | 7/20 | 6/20 | 1 | 2 | [14.5, 51.9] |
| rust | 15 | 2/15 | 2/15 | 0 | 0 | [3.7, 37.9] |
| python | 12 | 6/12 | 7/12 | 1 | 0 | [32.0, 80.7] |
| cpp | 12 | 7/12 | 8/12 | 2 | 1 | [39.1, 86.2] |
| html | 12 | 9/12 | 9/12 | 0 | 0 | [46.8, 91.1] |
| repo | 6 | 1/6 | 1/6 | 1 | 1 | [3.0, 56.4] |
| context | 36 | 16/36 | 22/36 | 6 | 0 | [44.9, 75.2] |
| Anvil code | 35 | 2/35 | 14/35 | 12 | 0 | [25.6, 56.4] |
| Anvil recall | 24 | 12/24 | 13/24 | 2 | 1 | [35.1, 72.1] |
| Anvil context | 7 | 2/7 | 2/7 | 0 | 0 | [8.2, 64.1] |
| Anvil reasoning | 2 | 1/2 | 2/2 | 1 | 0 | [34.2, 100.0] |

Power policy:
- The overall composite is the primary endpoint (+28/241, exact McNemar p=0.00009).
- A block is **descriptive** at n < 30, even if its raw delta looks large.
- A block-level inferential claim additionally needs enough **discordant pairs**; raw n alone is not power.
- The observed gains are concentrated in Anvil code (+12, zero regressions), math (net +7), and context (+6, zero regressions). Reasoning and counterfactual are mixed and underpowered.

## Fresh v4 reproduction (2026-12-08)

- Base 241: `92/241`; pillars `27/92`, `35/82`, `30/67`; pure no-PLD median `104.62 tok/s`.
- Wave14 241: `120/241`; pillars `41/92`, `42/82`, `37/67`; pure no-PLD median `99.48 tok/s`.
- Paired: `11` regressions, `39` improvements, delta `+11.6 pp`, 95% CI `[+6.0,+17.1]`, exact McNemar `p=0.00009`.
- **LockedTest confirmation (240 tasks, fresh run 2026-12-08):** base `97/240`, Wave14 `104/240` (`+7`, 25 gains / 18 losses, exact one-sided McNemar `p=0.18`). The 241 dev-set gain is not yet statistically confirmed out-of-sample; treat 241 as the development signal and 240 as the confirmation set.
- Supplemental repo-proc 24: base `7/24`, wave14 `7/24`; wave14 at `--max-tokens 512` also `7/24`.
- The earlier single-probe wave14 reading of `89.14 tok/s` did not reproduce; the 3-probe median is `99.48 tok/s` (`-4.9%` vs base). Short supplemental runs can still read `77-97 tok/s` depending on GPU thermal state, so a 5% speed floor is within probe noise; use the 241-run median and a conservative floor.

## Reproduction

```bash
# Validation v1 (241 tasks)
thinking-core eval ~/.thinking-core/models/SmolLM3-3B --profile full --quant q4 \
  --save-outcomes v1_base.tsv

# Candidate with experts
thinking-core eval ~/.thinking-core/models/SmolLM3-3B --profile full --quant q4 \
  --experts wave14_experts.tc --save-outcomes v1_wave14.tsv

# Paired comparison
thinking-core eval --compare-files v1_base.tsv v1_wave14.tsv --comparisons 14
```

## Reference artifacts (v1)

- Base outcomes: `~/.thinking-core/v3_base_val_241.tsv` (241 rows, base model, experts off).
- Wave14 outcomes: `~/.thinking-core/v3_latest_val_241.tsv` (241 rows, wave14 experts).
- Wave14 checkpoint: `~/.thinking-core/wave14_experts.tc`.
- Verified paired result: `11` regressions, `39` improvements, delta `+11.6 pp`,
  95% CI `[+6.0,+17.1]`, exact McNemar `p = 0.00009`.

## Versioning

- **v1 is frozen.** Do not add or remove tasks and compare against the v1 baseline.
- Any task, count, or scoring change creates **v2** and requires a new baseline.
- The Anvil task IDs and `--anvil` flag remain for v1 baseline compatibility. Display names may
  change; a full ID rename requires a versioned migration with aliases.
