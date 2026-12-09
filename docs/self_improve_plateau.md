# Self-Improvement Plateau: Measured Diagnosis (2026-12-08)

This note records why the GPU self-improvement loop stopped promoting between waves 17
and 32, what controlled experiments showed, and which levers remain. It is a measurement
record, not a benchmark claim: all numbers are internal, single-run greedy evaluations on
the frozen 241-task Validation suite with SmolLM3-3B Q4 on one RX 9060 XT 16 GB.

## Method

Every wave starts from `wave14_experts.tc` (the last accepted expert checkpoint) and is
compared with `wave14_241.tsv` (120/241) by the Bonferroni-adjusted exact McNemar gate:
promote on a significant improvement, or on net gain `improve - regress >= 2` with
`regress <= 3` inside the Wave-0 KL budget (0.05).

Per-wave candidate outcomes were aligned by task ID against the accepted baseline and
split into improve / regress / net.

## Plateau

Waves 17-32 (16 attempts) changed only 1-31 of 241 tasks; net was -11..0 and never
positive enough to promote:

| wave | changed | net | wave | changed | net |
|---|---|---|---|---|---|
| 17 | 12 | 0 | 25 | 7 | -1 |
| 18 | 27 | -9 | 26 | 9 | -3 |
| 19 | 9 | -1 | 27 | 1 | -1 |
| 20 | 31 | -11 | 28 | 5 | -1 |
| 21 | 8 | -2 | 29 | 2 | -2 |
| 22 | 11 | -1 | 30 | 9 | -1 |
| 23 | 11 | -1 | 31 | 14 | -4 |
| 24 | 13 | -5 | 32 | 6 | 0 |

The 6-step, 1-layer default is behaviorally tiny; the 8-step, 4-layer wave 19 improved
train NLL 2.0615 -> 1.9193 yet still netted -1 on Validation.

## Controlled experiments

All runs reuse the same 128 verified traces (`wave32_traces.tsv`) unless noted, start
from `wave14_experts.tc`, and differ only in the listed settings.

| run | settings | train NLL | canary KL | improve / regress | net | math |
|---|---|---|---|---|---|---|
| wave 32 | 6 steps, 1 layer, lr 5e-5, 3 cycles | 2.2614 -> 2.2633 | 0.0073 | 3 / 3 (final cycle) | 0 | 21/30 |
| A | 40 steps, 4 layers, lr 1e-4 | 2.2614 -> 2.4962 | **0.7548** | not evaluated (KL fast-fail) | - | - |
| B | 12 steps, 4 layers, lr 6e-5 | 2.2614 -> 2.2033 | 0.0260 | 12 / 19 | -7 | 16/30 |
| D | B + verifier-checked parity solutions for bare math targets | 2.4857 -> 2.4452 | 0.0225 | 8 / 17 | -9 | 16/30 |
| E | B with all math traces removed from the batch | 2.3701 -> 2.3399 | 0.0233 | 8 / 16 | -8 | 18/30 |
| F | 24 steps, 4 layers, lr 1e-5 | 2.2614 -> 2.2383 | 0.0101 | 6 / 12 | -6 | 21/30 |
| G | 8 steps, 4 layers, lr 4e-5, stratified 300-trace pool from all 16 waves | 1.8774 -> 1.8188 | 0.0100 | 5 / 5 | 0 | 21/30 |
| H | 6 steps, 1 layer, lr 5e-5, math-only batch (36 traces) | 2.5970 -> 2.5551 | 0.0051 | 4 / 9 | -5 | 20/30 |

Findings:

1. The update budget is not simply "too small". 40 steps at lr 1e-4 diverges (KL 0.75),
   and 12 steps already maximise train NLL gains while regressing held-out accuracy.
2. The 12-step regressions are concentrated in math (21 -> 16; 8 regressions) and Rust
   (2 -> 0), while context and counterfactual pairs stay flat or gain one.
3. Math regressions are **not caused by math supervision**: run E removed every math
   trace and still lost 3 math tasks, while run D taught derivations and still lost 5.
   Different runs flip different math tasks (B and D share only 12 differing outcomes in
   total), i.e. the model sits on a brittle decision boundary and any LoRA step moves it.
4. NLL on the training batch is therefore not aligned with task-level accuracy at this
   scale: the loop optimises what it measures, and what it measures is not the gate.
5. The step budget is not the answer either. F uses a sixth of B's learning rate for twice
   the steps and still nets -6, and G replays a stratified 300-trace pool from all sixteen
   waves instead of one wave's 128 and nets exactly 0.
6. Updates are **global, not category-local**. H trains only 36 math traces at the gentle
   six-step, one-layer setting: math moves 21 -> 20 while *reasoning* loses 4 tasks and Rust
   loses 2, with context and Anvil unchanged. Training a category does not target that
   category, so a category-focused curriculum cannot localise the gain either.

## What the fix does

Unsolved Train math puzzles used to store a bare integer as `winning_reply` (32 of 128
wave-32 traces, 34 of 95 pooled math traces). `math_logic::procedural_reference_solution`
now builds a parity derivation, re-counts it against `exact_answer`, and `self_play` uses
it for that family. The A/B (B vs D) shows no aggregate accuracy change at 12 steps; the
value is that hard-example supervision no longer teaches "blurt a number", and every
generated target is re-verified before it can enter the replay buffer.

## Accuracy-aligned search (first result)

`self-improve --search-waves N` evaluates the live Validation suite in-process, perturbs
the active expert slot `B` with an antithetic Rademacher pair, and commits only a strict
matched-accuracy gain inside the KL budget; `--confirm-baseline` adds the LockedTest
net-gain check before persisting.

The first wave (initial radius 0.01, 441 s) scored **120/241 on both sides** with
`kl=0.00157`: at that radius the perturbation does not flip a single task, and the old
"halve on rejection" rule would have shrunk an already-too-small step. The radius now
follows KL headroom (`next_search_scale`): a rejection under half the budget doubles it,
a rejection near the budget halves it, an acceptance grows it 1.5x.

A three-wave run starting at 0.04 (1048 s) accepted **0/3**: waves 1-2 tied 120/241,
the auto-grown 0.08 radius breached KL (`kl=0.3419`, 92/241), the radius halved back to
0.04, and no state was persisted. Combined with the gradient results, the active-slot
`B` subspace has no accuracy direction the loop can find: small radii are inert and the
KL-stable radius is flat. The search mode remains useful infrastructure (in-process
baseline, strict accuracy acceptance, cumulative KL, LockedTest confirmation), but it
does not break the plateau on its own.

## Weight-space fusion (first positive result)

Rejected candidates fix different tasks, so `--save-candidate-experts` keeps their deltas and
`fuse-experts` combines them exactly by rank concatenation. Starting from `wave14_experts.tc`:

| state | improve / regress | total | net |
|---|---|---|---|
| candidate A (wave32 traces, 6 steps, 1 layer) | 4 / 8 | 116 | -4 |
| candidate B (300-trace pool, 6 steps, 1 layer) | 1 / 1 | 120 | 0 |
| fused A+B 50/50 (rank 32) | 2 / 1 | 121 | +1 |
| fused A+B 0.6/0.4 | 4 / 2 | 122 | +2 |
| **fused A+B 0.4/0.6** | **4 / 1** | **123** | **+3** |

The 0.4/0.6 fusion is the first state since wave 14 to pass the net-gain rule
(improve - regress >= 2, regress <= 3): math 21 -> 22, counterfactual pairs 6 -> 7,
one Python task lost, canary KL 0.0327. **LockedTest confirms it: 104 -> 109 / 240,
7 improve / 2 regress (net +5)**, so the fused checkpoint is adopted as the new best
state (`v4/wave33_experts.tc`). This is the first confirmed gain since wave 14 and it
comes from combining rejected deltas, not from a longer training run.

## Public cross-check: GSM8K does not transfer

The internal 241-task suite cannot support an external model-quality claim, so the first
200 GSM8K test problems were converted to the external JSONL math suite (final integer
after `####`, commas stripped) and evaluated zero-shot under identical Q4 decoding
(256 tokens, same chat template):

| model state | GSM8K first-200 (all-batched) |
|---|---|
| raw SmolLM3-3B Q4 | **148/200 = 74.0%** |
| wave14 experts | 146/200 = 73.0% |
| adopted wave33 fused | 143/200 = 71.5% |

The +31-task internal gain (92 -> 123) **does not transfer** to GSM8K. The expert states are
2-5 tasks below the base (well inside the ~±6 pp 95% interval for n=200): a small, not
significant specialisation cost rather than a gain. (The earlier sequential-decode run gave
145/144/143, so absolute GSM8K numbers carry ~2% batch-geometry drift; the three states above
share the same batched geometry, which is what makes their comparison valid.) The expert deltas specialise
on the internal procedural families (parity counting, counterfactual pairs, context routing)
and leave general grade-school arithmetic unchanged. Any publication must therefore frame the
result as suite-internal, not as a general model improvement.

### HumanEval cross-check

A new `python` external-suite kind reuses the sandboxed Python verifier (response code plus
the task's test harness and `check(entry_point)`). All 164 HumanEval tasks were evaluated
zero-shot under the same decoded settings (512 tokens):

| model state | HumanEval pass@1 |
|---|---|
| raw SmolLM3-3B Q4 | **62/164 = 37.8%** |
| wave14 experts | 57/164 = 34.8% |
| adopted wave33 fused | 54/164 = 32.9% |

Combined with GSM8K (148 base -> 146 wave14 -> 143 wave33), the external picture is consistent and general:
the internal 92 -> 123 gain costs **2-13 tasks across two independent public benchmarks**,
monotonically from base to wave14 to wave33. The loop's acceptance metric rewards the custom
procedural families and selects against general math and coding. This is suite overfitting,
not capability growth, and it must be the headline of any write-up.

Harness finding: external suites were decoded **one task at a time** in their scoring loop,
bypassing batched decode, and the batch cap ignored them. They now run through
`generate_batch` with the cap counting external tasks and allocation retries halving the
width; a 32-problem probe dropped from 89 s to 29 s with identical outcomes, making public
benchmarks practical.

## Benchmark v2 M2: natural-language math

The first real-work category is live: five generator templates (rate x time, square-yard
conversion, percentage discount, multi-step totals, trip minutes) with exact integer
answers, split 40/30/30 over disjoint seed bands (50k/60k/70k), a SplitMix64 parameter
stream to prevent cross-split collisions, and an 8-gram audit proving no phrasing overlap
with the parity generator. On the 30-task Validation split, zero-shot at 256 tokens:

| model state | nl-math Validation |
|---|---|
| raw SmolLM3-3B Q4 | 13/30 = 43.3% |
| wave14 experts | 12/30 = 40.0% |
| adopted wave33 | 13/30 = 43.3% |

The experts are neutral on this unseen distribution: unlike the parity template (70% with
wave14), natural-language math is hard for the 3B Q4 model and the internal delta neither
helps nor hurts it. That is the expected shape for a category that is genuinely out of the
training distribution.

## Benchmark v2 M3: refactor and test authoring

Two executable categories are live. Refactor tasks give a two-file Rust crate and ask for
a full-file rename; the verifier parses the returned files, rejects stale identifiers,
compiles and runs canonical tests. Test-authoring gives a function and spec and scores the
model's tests by mutation kill (tests must pass on the original and fail on at least half
of four mutants).

| state | refactor 20 | test-author 20 |
|---|---|---|
| raw SmolLM3-3B Q4 | 9/20 (45%) | 15/20 (75%) |
| wave14 experts | 12/20 (60%) | 14/20 (70%) |
| adopted wave33 | 12/20 (60%) | 14/20 (70%) |

**This is the first new category where the expert delta improves a real-work task**: +3
tasks (15 pp, n=20, wide CI) on multi-file Rust refactoring, which is close to the Rust
code-editing distribution the experts were trained on. Test authoring was initially at the floor: with a
384-token cap, a prompt that forbids benchmarks, robust extraction of the first balanced
module and an injected `use super::*`, the 3B model still omitted `!` on `assert_eq` or
hallucinated tokens inside the module. A one-shot output-contract example (a complete test
module for a different function `add_two`) fixed the format: the category now measures
mutation-killing quality (base 15/20, wave14 14/20, wave33 14/20) instead of format fidelity,
and slightly favours the raw model. The updated v2 totals are base 73/160, wave14 74/160 and
wave33 75/160. The contrast with
GSM8K/HumanEval (slight loss) supports the specialisation story: the delta transfers to
Rust code edits, not to general math or Python algorithms.

## Benchmark v2 M4: repo patches on a vendored crate

A real third-party crate is now vendored at a pinned commit: `heck` 0.5.0
(withoutboats/heck, MIT OR Apache-2.0), with `PIN`, `SHA256SUMS` and both license texts.
Forty tasks inject one of four single-line word-segmentation regressions and ship a visible
failing test; the verifier applies the model's unified diff to the snapshot, appends a hidden
case, compiles with `rustc --test` and runs the crate's own suite. The reference patch
reproduces failing -> passing (covered by an integration test, 1.0 s).

| state | repo-patch 40 |
|---|---|
| raw SmolLM3-3B Q4 | 0/40 |
| wave14 experts | 0/40 |
| adopted wave33 | 0/40 |

Every miss is a diff that parses but does not apply: the model quotes hallucinated context
lines ("// Update the mode") instead of lines from the file, so strict application rejects
it. None reached compilation or the hidden test. The category is therefore at the floor for
this 3B zero-shot setting, and the diff-context contract itself, not the bug reasoning, is
the blocker. It stays in the suite as a realistic baseline and a target for a stronger model
or a scaffold that anchors context lines.

## Benchmark v2 M5: long documents and schema

Fifty exact-verification tasks. Long-doc gives five SHA-256-pinned license-safe documents,
each with five factual questions requiring an answer and a verbatim supporting quote; the
quote must be a real span of the document. Schema gives five JSON schemas with five value
sets each; the verifier parses the reply with a dependency-free JSON parser and checks
types, ranges, enumerations, prefixes, emails, HTTPS URLs and ISO-8601 timestamps.

| state | long-doc 25 | schema 25 |
|---|---|---|
| raw SmolLM3-3B Q4 | 16/25 (64%) | 20/25 (80%) |
| wave14 experts | 17/25 (68%) | 19/25 (76%) |
| adopted wave33 | 17/25 (68%) | 19/25 (76%) |

Both categories are usable and near-neutral for the expert delta: +1 long-doc, -1 schema.
The 3B model can copy a supporting sentence and emit mostly valid JSON zero-shot, so these
measure format and grounding fidelity rather than deep reasoning, which is what makes them
stable regression shields for real work.

## Benchmark v2 M6: re-baseline and promotion rule

The six categories are aggregated over the same three states (zero-shot, 384 tokens). The
category map now distinguishes `nl_math`, `refactor`, `test_author`, `repo_patch`,
`long_doc` and `schema` (repo-patch ids are `patch-*` so they do not collide with the legacy
mini-repo `repo-*` classifier), and every category reports a 95% Wilson interval.

| state | nl-math | refactor | test-author | repo-patch | long-doc | schema | v2 total |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 13/30 | 9/20 | 15/20 | 0/40 | 16/25 | 20/25 | 73/160 |
| wave14 | 12/30 | 12/20 | 14/20 | 0/40 | 17/25 | 19/25 | 74/160 |
| wave33 | 13/30 | 12/20 | 14/20 | 0/40 | 17/25 | 19/25 | 75/160 |

Promotion is now gated on internal Validation plus LockedTest, external no-regression, and
no category below its baseline's lower 95% Wilson bound (`--compare-categories`). The full
composition, provenance, splits and limitations are in
[`BENCHMARK_CARD.md`](BENCHMARK_CARD.md).

## Repo-patch scaffold experiment

The repo-patch floor was attacked with a narrower output contract: instead of a unified diff
the model may reply with an exact OLD/NEW line pair, and the verifier constructs the hunk by
locating the old line in `src/lib.rs`. The reference OLD/NEW fix passes end to end (the
integration test compiles the patched crate plus the hidden case), so the scaffold itself is
sound. Measurement over all 40 tasks:

| state | repo-patch 40 | failure mode |
|---|---:|---|
| raw base | 0/40 | 31 wrong line, 7 identical OLD/NEW |
| wave14 | 0/40 | 39 wrong line, 1 identical |
| wave33 | 0/40 | 37 wrong line, 3 identical |

The failure moved from diff formatting to **localization**: the model does quote real source
lines, but the wrong ones (or emits an unchanged pair). No attempt reached the apply, compile
or hidden-test stage. To measure that separately, every repo-patch task now also emits a
`loc-*` outcome that passes only when the quoted OLD line equals the exact injected buggy
line. All three states score **0/40** on localization as well. Inspecting the misses shows
two behaviours: some responses echo the placeholder text back, and others quote an adjacent
real line (for example `let mut char_indices = word.char_indices().peekable();` when the
regression is the `init` initialization). The 3B model can name nearby code but cannot pick
the mutated line zero-shot. A graded version was then measured with four outcomes per task:
exact (mutated line), near (within 3 lines), band (4-10 lines) and same-function. All four
were **0/40 for base, wave14 and wave33**. The inspection explains why: the model does quote
real lines from the buggy function (`let mut char_indices = word.char_indices().peekable();`)
but re-indents them (4 spaces instead of the source's 8). Matching both sides whitespace-
insensitively converts those quotes into signal:

| state | exact | near <=3 | band 4-10 | same function |
|---|---:|---:|---:|---:|
| raw base | 0/40 | 3/40 | 0/40 | 6/40 |
| wave14 | 0/40 | 0/40 | 0/40 | 0/40 |
| wave33 | 0/40 | 0/40 | 0/40 | 0/40 |

The raw model has a weak ability to name the right function, which the expert delta removes
entirely; exact line selection is still zero everywhere. `repo_localize` is therefore a real,
if small, signal for the base model and a warning that the current experts trade localization
away.

## Fresh self-play sweep from wave33

Four independent on-policy candidates were trained from the adopted 123 state with distinct
seeds, mixes and budgets, then ranked against `baseline_123`:

| candidate | self-play mix | improve / regress | net |
|---|---|---|---|
| math | 12 math / 8 reasoning / 4 code / 4 context, offset 21k | 2 / 11 | -9 |
| code | 2 math / 2 reasoning / 12 code / 8 polyglot / 6 repo, offset 22k | 4 / 14 | -10 |
| context | 2 math / 4 code / 16 context, offset 23k | 3 / 12 | -9 |
| mixed | 6/6/6/4/4/8 + 5 samples, offset 24k | 3 / 12 | -9 |

A 50/50 exact fusion of the best two (mixed + context) scored **114/241**, losing 15 tasks
against 123. Fresh on-policy data from the adopted state is therefore strongly negative at
these budgets, and fusion cannot rescue it.

## Additive growth (first experiment)

`GatedExpertBank.additive` sums every unmasked slot with weight 1. Tests prove a one-slot
bank is bit-identical to top-k gating and a newly spawned zero-B slot is exactly neutral at
birth (ADR-004). GPU inference of multi-slot banks already works through the existing CPU
delta fallback, so additive evaluation needed no backend change.

A first additive experiment trained a fresh rank-16 slot from the **base** model on 62 new
self-play traces (alone: 9 improve / 35 regress against W14) and summed it with wave33
exactly through a rank-1 zero base (rank 49). The sum scored **121/241**, losing
`proc-math-50002` and `proc-math-50026`: a slot learned out of context is strong enough to
damage the fused state. In-context training is now implemented end to end: checkpoint v2 persists the additive mode
(v1 still reads as routed), `grow-experts` appends zero-B slots, and the top-K trainer trains
the **last** slot of a multi-slot additive bank while older slots stay frozen (the GPU path
falls back to the CPU delta bridge for multi-slot banks). A 6-step run from wave33 on the
standard 128 traces scored **122/241** against 123 (1 improve / 2 regress: lost
proc-math-50018 and proc-reason-250008, gained val-py-group-anagrams). The new slot trains
safely but adds no gain at this budget. Two more growth configurations were also below the
best: grown3 (fresh 62-trace pool, 8 steps, lr 3e-5) 121/241 (1 improve / 3 regress) and
grown4 (wave29 traces, 6 steps, 2 layers, lr 4e-5) 122/241 (1 improve / 2 regress).
Additive growth is now infrastructure-ready for a search over slots, radii and data. A second sweep with
larger budgets and more slots continued the pattern: deep12 (2 slots, 12 steps, lr 3e-5,
mixed wave26+29 pool of 243 traces) 122/241 (1 improve / 2 regress), slot3 (3 additive
slots, 6 steps, 2 layers, lr 4e-5, same pool) 120/241 (1 improve / 4 regress), and deepslow
(2 slots, 12 steps, lr 2e-5, wave32 traces) 122/241 (1 improve / 2 regress). No growth
configuration, budget or slot count tested beats the adopted 123/241 / 109/240 state.

## Rank compaction

`compact-experts` truncates a fused delta with QR(A) plus a one-sided Jacobi SVD of R*B
(B' is derived as M^T U / sqrt(S), so no n x n V matrix is built). Compacting the adopted
123 state at ranks 16, 24 and 28 all score **120/241**, losing exactly the same three tasks
(`proc-math-50002`, `proc-reason-250021`, `val-cpp-count-vowels`). Ranks 30 and 31 also score 120 with the identical three losses, and an approximation test
confirms the SVD itself is sound: a rank-4 delta compacted to rank 3 has a small relative
error. The three fused gains therefore ride in the single weakest singular direction, which
every rank below 32 discards. Compaction cannot unlock another fusion. However, the
adopted rank-32 state can still fuse once with a rank-16 candidate (rank 48) without any
compaction. Small weights of the near-neutral d1 into it score 122 (0.10) and 121 (0.15),
so even a 10% move away from the adopted point loses a task: the 123 optimum is sharp in
weight space as well as in rank. A fresh self-play candidate from a new seed mix
(`--train-offset 9000`) was also negative alone (5 improve / 12 regress), and fusing it
into the best at 0.05 and 0.10 both land back at 123/241 with a different task mix
(coding 41/40, reasoning 45/46): the total has plateaued at 123. No tested state beats the
adopted `wave33_experts.tc` (123/241 Validation, 109/240 LockedTest).

## Pre-14 wave inventory

Decoding every saved checkpoint's last-layer MLP `B` matrix shows waves 1-19 contain only
five distinct deltas:

| state | waves | B norm | Validation (241) |
|---|---|---|---|
| I | 1, 2 | 0.242-0.257 | 93 |
| II | 3 | 0.4665 | 104 |
| III | 4 | 0.5128 | 110 |
| IV | 5-13 (8 is absent) | 0.3726 | 113 |
| V | 14-19 | 0.3793 | 120 |

Within each group the B cosine is 1.00, so replaying those waves was evaluating the same
checkpoint. Mixing the early state-III delta (W4, itself 110/241) into the fused 123 state at 0.2 and 0.35
weight produced 116 and 113: the early deltas are near-orthogonal to the later ones
(cosine -0.1) but much weaker, so they dilute rather than complement. The pre-14 waves
are therefore not a source of extra gains.

### Best-of-K fusions

From the adopted 123 state, three fresh candidates on different trace pools (wave29,
wave26, wave31 at 1-2 layers) all regressed: net -7, -5 and -8. Their pairwise 50/50
fusions scored 117 (c1+c2), 116 (c1+c3) and 114 (c2+c3) against 123. Refining the fused
point therefore does not compound.

Searching again around the original 120 baseline produced one near-neutral candidate
(d1: 195-trace merged pool, 3 improve / 2 regress) and one negative (d2: wave27, 0/2).
Three-way fusions diluted the winning pair (A and B are the two candidates fused into the 123 state): (A+B+d1)/3 scored 118, (A+B+d2)/3 scored 119,
and AB-best + 0.25*d1 scored 121. The 123 optimum is narrow; adding a third independent
delta costs more than it contributes. A fine sweep around the winning weights confirms it:
0.35/0.65 -> 121, 0.45/0.55 -> 121, 0.30/0.70 -> 120, versus 123 at 0.40/0.60. The peak is
sharp and single-point, so the best confirmed state remains `wave33_experts.tc`
(123/241 Validation, 109/240 LockedTest), built from two rank-16 candidates fused exactly.

Iterative fusion from the new 123 state was tested too: a fresh candidate trained on the
same 128 traces regressed 2 improve / 12 regress against `baseline_123` (`kl=0.0116`), and
fusing it back at 0.40 and 0.55 weight scored 117 and 114. One fusion pass extracted the
available complementarity between independent candidates; refining the same point further
does not compound. The confirmed best remains the adopted `wave33_experts.tc`
(123/241 Validation, 109/240 LockedTest).

## Rank-expanded capacity (first result)

`--grow-rank R` embeds the accepted rank-16 delta into a rank-R slot bit-exactly (new A
columns seeded at 0.02, new B rows zero) so the model output at birth is unchanged while
the trainer gains directions that did not exist. A rank-32 wave on the standard 128 traces
(6 steps, 1 layer) scored **3 improve / 9 regress (net -6)**, NLL 2.2614 -> 2.2626,
`kl=0.0084`: the extra capacity does not create an accuracy direction on its own. Capacity
growth is now available as a mechanism (ADR-003) but is not a plateau fix at this strength.

## Thinking mode is not the missing capability

The same frozen `wave14_experts.tc` evaluated with `--think` (512-token cap) scored
**56/241 (23.2%)** versus 120/241 without thinking, with 189 truncated replies and math at
1/60. The model's native reasoning is longer than the 512-token budget, so thinking mode
is unusable under the project's speed/context targets and cannot be the improvement path.

## Open levers

1. **Accuracy-aligned search.** Accept expert deltas by verified accuracy (the daemon
   micro-wave policy) instead of NLL/CPO gradients, so the optimised signal is the gate.
2. **Capacity growth.** The LoRA loop overwrites one rank-16 slot per bank and never
   trains the router, so `spawn_zero_init_expert_slot_top_half` cannot add usable
   capacity; training a new slot plus its router bias would make growth additive.
3. **Eval batched decode under memory pressure.** Self-improve evaluations run at
   b=2..23 depending on free VRAM, which triples eval time when the desktop holds memory.
   Instrumentation on 2026-12-08 cleared the suspected trainer leak: free VRAM after
   training is 6479 MiB (1 layer) vs 6461 MiB (4 layers) on a tiny eval, and 4171 vs 4153
   MiB on the full suite, with the model at 1652 MiB. The cause is external GPU pressure,
   not a retained allocation. The batched KV ceiling was reduced from 1536 to
   `max_tokens + 768` so slot size follows the measured p90 (706) instead of a 1514-token
   outlier. Controlled A/B on the same `wave14_experts.tc` and 5.4 GiB free: old ceiling
   1536 ran 11 groups at b=25 in 151 s; new ceiling 1024 ran 8 groups at b=32 in 146 s,
   both **120/241 with 0/241 outcome differences**. Under the memory pressure that
   produced b=2..6, halving per-slot KV raises the batch by ~1.4-1.5x instead.

## Evaluation reproducibility check

The gate compares a fresh candidate against a stored baseline TSV, so the metric must not
depend on batch geometry or the shell environment. Two controls on 2026-12-08:

- The same `wave14_experts.tc` evaluated at b=23 and b=32 produced **0 differing outcomes**
  in 241 tasks (118/241 both times). Batch geometry does not change decoded tokens.
- The same file evaluated with `rustc` absent from `PATH` scored 118/241: the two missing
  tasks were exactly `rust-merge-sorted` and `rust-two-sum-indices`, both failing with
  `Failed spawning subprocess: No such file or directory`. With `~/.cargo/bin` on `PATH`
  the file scored **120/241, identical to the stored `wave14_241.tsv`**.

The baseline is therefore sound and the wave-17..32 plateau is a real weight effect, not
measurement drift. Evaluation runs must use a login shell (or export `~/.cargo/bin`), or
Rust and polyglot tasks silently fail.
