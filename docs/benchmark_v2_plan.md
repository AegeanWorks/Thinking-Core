# Benchmark v2 Plan: From Seed Generalization to Real Work

Status: **M1-M6 complete (2026-12-08)**. Six categories, 160 tasks, measured on three
states; promotion now requires external no-regression and no category drop beyond its
baseline 95% CI. See [`BENCHMARK_CARD.md`](BENCHMARK_CARD.md) and ADR-005.

## Goal

The current 241-task suite measures generalization across seeds of the project's own
procedural generators. It is a good regression shield, but it does not predict real work:
the internal score rose 92 -> 123 while GSM8K fell 148 -> 143 and HumanEval 62 -> 54.
Benchmark v2 adds executable, real-work categories, splits them honestly, and makes
external anchors mandatory in the promotion gate.

## Principles

1. **Executable or exact.** Every task is verified by running code/tests or by an exact
   answer, never by an LLM judge.
2. **Pinned and offline.** Datasets and repos are vendored by commit/SHA256 with their
   licenses; evaluation never needs the network.
3. **Three-way splits.** Every category has Train / Validation / LockedTest task IDs; the
   LockedTest is never used for tuning or adoption.
4. **No generator overlap between train and eval.** Same-generator and new-generator
   accuracy are reported separately.
5. **CIs and effect sizes.** Per-category Wilson CIs, bootstrap deltas, pass@k for code;
   promotion needs a real effect, not +2 tasks.
6. **Budgets.** Full suite under 10 minutes on RX 9060 XT; 3 s per Python/Rust test, 20 s
   per compile; fast unit/integration test tiers unchanged.

## Categories

| id | category | tasks | input | verification |
|---|---|---:|---|---|
| nl-math | natural-language multi-step math | 100 | word problems with unseen templates | final integer exact match |
| repo-patch | real repository issue to patch | 40 | repo snapshot + failing test | hidden tests pass, full suite no regressions |
| refactor | multi-file refactor | 20 | symbol + target invariant | compile, tests, no stale refs, API snapshot |
| test-author | test authoring by mutation score | 20 | function + spec | tests pass on original, kill >= k of N seeded mutants |
| long-doc | long real-document retrieval | 30 | 8k-32k token docs/code | exact answer + citation span contains token |
| schema | instruction following / schema | 20 | JSON-schema and negative constraints | parser + schema + regex checks |

Total new: **230 tasks**; combined suite ~470. Split 40/30/30 per category.

## Milestones

### M1 - Taxonomy, manifest and contamination audit

- Extend `eval/manifest.rs` with the six category IDs and their block/source labels.
- Add a manifest test proving every new task ID appears in exactly one split.
- Add a contamination audit: 8-gram overlap between train traces and each eval prompt;
  fail the build if any eval prompt overlaps a train prompt.
- Acceptance: manifest test green, contamination report committed, README/BENCHMARK_CARD
  stubs updated; full CPU suite and 6/6 gates.

### M2 - Natural-language math (100 tasks)

- New pure generator in `verify/` with at least five templates unseen in Train:
  rates, unit conversion, percentages, multi-step totals, date/interval arithmetic.
- Exact integer answers, anti-memorization seeds, three splits, no reuse of the parity
  generator.
- Acceptance: 100 verified tasks, all answers recomputed by an independent path; eval
  wired through the existing math pool; base/W14/W33 measured; tests and gates.

### M3 - Refactor and test-authoring (40 tasks)

- Refactor tasks: small in-repo modules; prompt asks for a rename/extract/move; verifier
  compiles, runs tests, greps for stale identifiers and checks an API snapshot.
- Test-authoring: deterministic mutant generator (constant flips, boundary, operator swap);
  score = fraction of mutants killed by the model's tests, original must pass.
- Acceptance: sandbox reuse of `verify_rust_code_sandboxed`/Python runner; 40 tasks with
  hidden expected checks; measured on the three states; tests and gates.

### M4 - Repo-patch v2 (40 tasks)

- 10-15 small MIT/Apache repositories pinned by commit, vendored as patch-sized snapshots
  with licenses and SHA256.
- Each task: a real bug, a failing test, and a hidden test; the model emits a unified diff;
  verifier applies it in a worktree, runs the hidden test and the repo's suite for
  regressions.
- Acceptance: 40 tasks reproduce (failing -> passing) with the reference patch; model
  patches scored; runtime under budget via a pre-warmed worktree; licenses recorded; tests
  and gates.

### M5 - Long-doc and schema categories (50 tasks)

- Long-doc: real, license-safe documents/code pinned by hash; answer + citation span.
- Schema: JSON-schema/negative/length constraints checked by parser and regex.
- Acceptance: 50 tasks, deterministic verification, measured on the three states; tests
  and gates.

### M6 - Gate integration, re-baseline, delivery

- Category-aware scorecard (human + JSON) with per-category CIs and split labels.
- Promotion rule: internal Validation net gain AND LockedTest confirmation AND mandatory
  external no-regression (`--gate-external`) AND no new-category regression beyond its CI.
- Re-baseline base / wave14 / wave33 / new candidates on the ~470-task suite.
- Update README, AGENT_GUIDE, BENCHMARK_CARD (composition, provenance, splits, limitations).
- Acceptance: measured report, docs synced, 6/6 gates, clean tree.

## Data and licensing

- Repos: MIT or Apache-2.0 only, pinned commit, snapshot size < 5 MB each, license text
  vendored under `benchmarks/licenses/`.
- Documents: public-domain or permissive; SHA256 manifest; no personal data.
- All datasets live under `benchmarks/` with a generated `manifest.json` (id, split,
  source, hash) checked by a test.

## Reporting

- Per category: accuracy, Wilson 95% CI, n, split.
- Same-generator vs new-generator blocks reported separately.
- Code categories: pass@1 (greedy) and pass@k (k=5) with fixed seeds.
- External anchors (GSM8K-200, HumanEval-164) in every promotion report.
- Contamination report per release.

## Risks and mitigations

| risk | mitigation |
|---|---|
| repo snapshots bloat the repo | size cap, patch-sized snapshots, hashes, optional local cache |
| flaky repo tests | pin toolchain, retries=1 with recorded flake rate, exclude flaky suites |
| mutation testing slow | 5 mutants per task, shape-only fast mutants, parallel sandbox workers |
| new suite becomes the next overfit target | rotate LockedTest per release, external gates, report train/eval overlap |
| harness sensitivity (PATH, batch geometry) | pinned geometry, explicit toolchain checks, determinism tests |
| bigger suite slows the loop | category subsets for routine waves; full suite on release |

## First wave (recommended order)

M1 -> M2 -> M3 (fast, executable, no external data) -> M4 (highest real-work value) ->
M5 -> M6. If time is tight, deliver M1-M3 first; the suite already becomes materially
more honest, and M4 can follow as a separate task.
