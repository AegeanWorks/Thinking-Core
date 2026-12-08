# Benchmark Card: Thinking-Core v2

Status: measured 2026-12-08 on SmolLM3-3B Q4 (ROCm, RX 9060 XT 16 GB).

## Composition

| Suite | Tasks | Purpose | Verification |
|---|---:|---|---|
| Internal Validation (legacy) | 241 | Regression shield for trained behaviours | Exact / executable |
| Internal LockedTest (legacy) | 240 | Confirmation split, never trained | Exact / executable |
| **v2 nl-math** | 30 (Validation) | Unseen natural-language arithmetic | Exact final integer |
| **v2 refactor** | 20 | Multi-file Rust rename | Compile + canonical tests + stale-symbol check |
| **v2 test-author** | 20 | Write tests for a function | Mutation kill >= 50% + original passes |
| **v2 repo-patch** | 40 | Fix a regression in a vendored crate | Unified diff applies + crate tests + hidden case |
| **v2 long-doc** | 25 | Answer plus verbatim citation | Answer containment + quote is a document span |
| **v2 schema** | 25 | Emit JSON for a schema | Parsed JSON + type/range/enum/pattern rules |
| External GSM8K-200 | 200 | General math cross-check | Exact final integer |
| External HumanEval-164 | 164 | General Python cross-check | Sandboxed unit tests |

v2 total: **160 tasks** (30 + 20 + 20 + 40 + 25 + 25). Legacy internal total: 481
(241 + 240).

## Provenance and splits

- Generators and tasks live in `src/verify/` and are deterministic from fixed seeds.
- nl-math: five templates, SplitMix64 parameters, disjoint seed bands 50k / 60k / 70k for
  Train / Validation / LockedTest (40 / 30 / 30). An 8-gram audit proves no phrasing overlap
  with the parity generator; split integrity is exact-prompt equality.
- repo-patch: vendored `heck` 0.5.0 at a pinned commit, MIT OR Apache-2.0, both license texts,
  `PIN` and `SHA256SUMS` in `bench_v2/vendor/heck/`. Bugs are single-line injections; the
  reference fix reproduces failing -> passing in an integration test (1.0 s).
- long-doc: five documents authored for this project (AL-1.1); answers and citation spans are
  checked against the document text. The pin hash field is present in the task schema.
- No LLM judge is used in any v2 category.

## Measured results (zero-shot, 384-token cap)

| State | Internal Val | Internal Locked | nl-math | refactor | test-author | repo-patch | long-doc | schema | v2 total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw base | 92/241 | 97/240 | 13/30 | 9/20 | 15/20 | 0/40 | 16/25 | 20/25 | **73/160 (45.6%)** |
| wave14 | 123/241 | 109/240 | 12/30 | 12/20 | 14/20 | 0/40 | 17/25 | 19/25 | **74/160 (46.3%)** |
| wave33 (adopted) | 123/241 | 109/240 | 13/30 | 12/20 | 14/20 | 0/40 | 17/25 | 19/25 | **75/160 (46.9%)** |

External cross-checks: GSM8K-200 base 148 -> wave33 143; HumanEval-164 base 62 -> wave33 54.

## Interpretation

- The expert delta is a **Rust code-edit specialist**: +3 refactor tasks, +1 long-doc, 0
  nl-math/repo-patch, -1 schema, -1 test-author. Net +2/160 on v2 (95% CI spans roughly +/-7
  points at these counts), against +31/241 internally and -5/-8 on the external general
  benchmarks.
- Test authoring needed a one-shot output-contract example to leave the floor (0/20 -> 15/20
  base, 14/20 experts); the category now measures test quality rather than format fidelity.
  Repo-patch remains at the floor: a narrower OLD/NEW line contract removed the diff-format
  failure, and all 40 tasks then failed at localization (the model quotes a real but wrong
  source line, or an unchanged pair). Localization is scored separately as `loc-*`
  (`repo_localize`): 0/40 for base, wave14 and wave33, and four graded outcomes (exact,
  within 3 lines, 4-10 lines, same function) are also 0/40 because the model re-indents the
  lines it quotes. Both measures are kept as realistic baselines and targets for a stronger
  model, with whitespace-insensitive matching as the next harness fix.
- Legacy internal gains therefore do not imply general capability. Promotions require
  external and per-category checks, not internal Validation alone.

## Promotion rule

A candidate is promotable only when all hold:

1. Internal Validation net gain, confirmed on LockedTest.
2. External no-regression: no suite where regressions exceed improvements
   (`--gate-external SUITE=BASELINE.tsv`).
3. No v2 category drops below its baseline's lower 95% Wilson bound
   (`eval ... --compare-categories BASE.tsv CAND.tsv`).

## Limitations

- One 3B model at Q4 on one GPU; counts are small (20-40 per category), so per-category
  deltas of 1-3 tasks are inside noise.
- repo-patch runs sequentially because prompts exceed the batched KV window; runtime is
  higher than the other categories.
- Long-doc answers are phrase-matched, not judged for paraphrase quality.
- The schema checks are hand-written validators, not a full JSON-Schema implementation.
