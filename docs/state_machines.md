# Thinking Core — Explicit & Implicit State Machines

This document inventories every **explicit** and **implicit** state machine in `thinking-core`, their states, invariants, transition tables, and confirmed reachable invalid states/transitions (including retry and concurrency paths).

---

## 1. Explicit FSM: Recursive Wave Loop (`src/engine/wave_fsm.rs`)

### States
- `Idle { wave, micro_wave }`
- `RollingOut { wave, micro_wave }`
- `Verified { wave, micro_wave, passed, total }`
- `DebuggingFailure { wave, micro_wave }`
- `CandidateReady { wave, micro_wave, alpha }`
- `AutoGrowPending { wave, micro_wave, conflict_count }`

### Invariants
1. `Verified` always satisfies `1 <= passed <= total`.
2. `CandidateReady` always satisfies `alpha.is_finite() && 0.0 < alpha && alpha <= 1.0`.
3. `Dampen` transitions strictly decrease `alpha` (`0.0 < next_alpha < current_alpha`), preventing infinite retry loops.
4. Every non-terminal state has a clean recovery path back to `Idle` (including `AutoGrowPending` on spawn failure).

### Transition Table

| From State | Event | Guard | To State | Emitted `ShellEffect` |
| :--- | :--- | :--- | :--- | :--- |
| `Idle` | `StartTask` | — | `RollingOut` | `RunRollouts` |
| `RollingOut` | `RolloutsVerified { passed, total }` | `total > 0 && passed == 0` | `DebuggingFailure` | `RunErrorGuidedDebug` |
| `RollingOut` | `RolloutsVerified { passed, total }` | `total > 0 && 1 <= passed <= total` | `Verified` | `SnapshotAndUpdate { alpha: 1.0 }` |
| `DebuggingFailure` | `DebugRecovered` | — | `Verified { 1, 1 }` | `SnapshotAndUpdate { alpha: 1.0 }` |
| `DebuggingFailure` | `DebugExhausted` | — | `Idle` | `None` |
| `Verified` | `UpdateApplied { alpha }` | `alpha.is_finite() && 0.0 < alpha <= 1.0` | `CandidateReady` | `None` |
| `CandidateReady` | `Tier1Verdict(Commit)` | — | `Idle { micro_wave + 1 }` | `CommitWeights` |
| `CandidateReady` | `Tier1Verdict(Dampen { next_alpha })` | `0.0 < next_alpha < alpha` | `CandidateReady { alpha: next_alpha }` | `ApplyDampening` |
| `CandidateReady` | `Tier1Verdict(Rollback)` | — | `Idle` | `RestoreSnapshot` |
| `CandidateReady` | `Tier1Verdict(AutoGrow)` | — | `AutoGrowPending` | `SpawnZeroInitExpert` |
| `AutoGrowPending` | `ExpertSpawned` | — | `Verified { 1, 1 }` | `SnapshotAndUpdate { alpha: 1.0 }` |
| `AutoGrowPending` | `ExpertSpawnFailed` | — | `Idle` | `RestoreSnapshot` |

---

## 2. Explicit FSM (Upgraded from Implicit): GPU Execution Arbiter (`src/engine/arbiter.rs`)

### States (`ArbiterState`)
- `Idle` — GPU is free.
- `RunningUser(GpuJob)` — Priority 1 user turn holds exclusive GPU ownership.
- `RunningBackground(GpuJob)` — Priority 2 micro-wave holds exclusive GPU ownership.
- `PreemptingBackground(GpuJob)` — A `UserTurn` arrived while background work is active; background must yield at the next step boundary before `UserTurn` starts.

### Invariants
1. **Strict GPU Mutual Exclusion:** At most **one** job can hold the GPU at any instant (prevents concurrent `train()`/`eval()` HIP Graph corruption).
2. **Preemption Without Loss:** Submitting a `UserTurn` during `RunningBackground` moves to `PreemptingBackground`; calling `yield_background()` re-queues the background job at the **front** of `background_queue` and frees the GPU for the waiting `UserTurn`.
3. **Priority:** When `Idle`, `start_next()` always dispatches `user_queue` before `background_queue`.

### Transition Table

| From State | Action | To State | Result |
| :--- | :--- | :--- | :--- |
| `Idle` | `start_next()` (user queued) | `RunningUser(j)` | `Some(j)` |
| `Idle` | `start_next()` (only bg queued) | `RunningBackground(j)` | `Some(j)` |
| `RunningBackground(j)` | `submit(UserTurn)` | `PreemptingBackground(j)` | Queues user; `should_yield_background() == true` |
| `RunningUser(_)` / `RunningBackground(_)` / `PreemptingBackground(_)` | `start_next()` | *(unchanged)* | `None` (mutual exclusion enforced) |
| `PreemptingBackground(j)` | `yield_background()` | `Idle` | Re-queues `j` at front of `background_queue` |
| `RunningUser(_)` / `RunningBackground(_)` / `PreemptingBackground(_)` | `finish_active()` | `Idle` | Releases GPU |

---

## 3. Implicit FSM: Radix Prefix KV Cache (`src/engine/kv_cache.rs`)

### States
- `Empty` → `Populated { pages, clock }` → `Full { pages.len() == max_pages }` (triggers leaf LRU eviction on insert).

### Invariants
1. **Prefix-Tree Connectivity (No Orphans):** Every page with `parent = Some(pid)` must have an ancestor page `pid` present in `pages`.
2. **Deterministic Leaf-Only LRU Eviction:** `evict_if_full()` evicts only a **leaf** page (no children referencing its `page_id`), choosing lowest `(last_access, page_id)` deterministically.

---

## 4. Implicit FSM: Sparse Gated Expert Bank (`src/model/gated_experts.rs`)

### States
- Active slots (`experts: Vec<LowRankExpert>`), per-slot `frozen: bool`, optional `masked_slot: Option<usize>`.

### Invariants
1. **Zero-Init Birth:** `spawn_zero_init` produces `0.0` output delta until trained.
2. **At Least One Trainable Slot on Warmup:** `freeze_existing_for_warmup(active_slot)` fails with `Err` if `active_slot >= experts.len()`.
3. **Mask Index Integrity Across Compaction:** `prune_dead_slots` remaps `masked_slot` to its new compacted index (or `None` if the masked slot itself was pruned).

---

## 5. Implicit FSM: Tier 1 Anchor KL Gate (`src/eval/gates.rs`)

### States
- `consecutive_conflicts: usize` in `0..conflict_threshold`.

### Invariants
1. **Non-Finite / Invalid Drift Safety:** `NaN`, `Inf`, negative `kl_drift`, or non-finite `current_alpha` immediately returns `GateVerdict::Rollback` **without** incrementing `consecutive_conflicts` or triggering `AutoGrow`.
2. **Conflict Escalation:** Only finite KL drift exceeding budget at minimal `alpha <= 0.30` increments `consecutive_conflicts`; reaching `conflict_threshold` resets to `0` and emits `GateVerdict::AutoGrow`.

---

## 6. Implicit FSM: Transactional Snapshot (`src/engine/snapshot.rs`)

### Invariants
1. **Atomic Weights + Optimizer Restore:** `restore_into` restores both `GatedExpertBank` and `OptimizerState` together.
2. **Bounded Dampening Factor:** `apply_alpha_dampening` requires `alpha.is_finite() && (0.0..=1.0).contains(&alpha)` and rejects `NaN` or out-of-range values before mutating any weights.

---

## Confirmed Reachable Bugs (Prioritized by Impact)

| Priority | Issue | Bug & Evidence | Reachability (incl. Retries / Concurrency) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | **Issue 1** | **`RadixKvCache::evict_if_full` orphans child pages:** `kv_cache.rs` evicted oldest page from `HashMap` without checking children or deterministic tie-break; evicting root `P0` permanently orphaned `P1, P2`. | Reached whenever `max_pages` fills on a multi-page prompt or retry. | **Fixed** (`bug1a_radix_kv_eviction_must_not_orphan_child_pages`, `bug1a_and_1b_extended_orphan_invariant_and_freeze_bounds`) |
| **P0** | **Issue 1** | **`GatedExpertBank::prune_dead_slots` corrupts `masked_slot` & OOB `freeze_existing_for_warmup` freezes all experts:** `gated_experts.rs` shifted expert indices without remapping `masked_slot`, silently masking the wrong expert or leaving an OOB index. | Reached on Tier 2 pruning while ablation masking is active or on invalid slot index. | **Fixed** (`bug1b_prune_dead_slots_must_remap_masked_slot_index`, `bug1a_and_1b_extended_orphan_invariant_and_freeze_bounds`) |
| **P1** | **Issue 2** | **`GpuArbiter` allows concurrent GPU dispatch & drops yielded background work:** `arbiter.rs` popped jobs without tracking in-flight GPU ownership, so a `UserTurn` could start while `BackgroundMicroWave` was still executing on the GPU. | Reached whenever a user prompt arrives during a background micro-wave. | **Fixed** (`bug2a_gpu_arbiter_enforces_mutual_exclusion_and_zero_loss_preemption`) |
| **P1** | **Issue 3** | **`WaveFSM` accepts `passed > total`, `NaN`/out-of-range `alpha`, infinite `Dampen` loops, and wedges in `AutoGrowPending`:** `wave_fsm.rs` lacked bounds checks and had no `ExpertSpawnFailed` recovery transition. | Reached on retried dampening verdict, corrupted alpha, or OOM during expert spawn. | **Fixed** (`bug3a_wave_fsm_rejects_impossible_counts_nan_alpha_and_non_monotonic_dampen`, `bug3a_wave_fsm_recovers_cleanly_from_expert_spawn_failure`) |
| **P1** | **Issue 3** | **`Tier1KlGate::decide` triggers `AutoGrow` on `NaN` KL drift:** `gates.rs` treated `NaN` overflow as a repeated capacity conflict instead of an immediate rollback. | Reached on FP8/bf16 NaN gradient spike. | **Fixed** (`bug3b_tier1_kl_gate_must_rollback_immediately_on_nan_without_autogrow`) |
| **P2** | **Issue 3** | **`TransactionalSnapshot::apply_alpha_dampening` corrupts weights on `NaN` / out-of-range `alpha`:** `snapshot.rs` had no `0.0..=1.0` finite guard. | Reached if caller passes invalid dampening factor. | **Fixed** (`bug3c_snapshot_dampening_rejects_nan_and_out_of_range_alpha`) |

---

## 7. On-the-Run Coordinator: `LiveCoreSession` (`src/engine/live_session.rs`)

Composes `WaveFSM`, `GpuArbiter`, `TransactionalSnapshot`, `Tier1KlGate`, and `LiveInvariantGuard` to guarantee **zero speed loss** and **zero function loss** during live weight upgrades:

- **Zero Speed Loss Invariants:**
  1. `kv_epoch` stays **constant** across all rapid micro-waves (`k_proj`/`v_proj` untouched → `64K–128K` Radix prefix KV stays warm).
  2. `active_hot_slots <= max_hot_slots` and `top_k == fixed_top_k` (`O(1)` active compute enforced before commit and before auto-grow).
  3. `repetition_ratio <= max_repetition_ratio` (prevents rambling latency blowup).
  4. `arbiter.should_yield_background()` defers immediately whenever a `UserTurn` is waiting.
- **Zero Function Loss Invariants:**
  1. Finite-weight check + `Tier1KlGate` (`kl_drift <= kl_budget`) gate every live commit.
  2. Continuous `α·Δθ` dampening (`1.0 → 0.5 → 0.25`) salvages marginal updates; repeated conflict triggers zero-init `AutoGrow` (`0.0000%` disturbance); any violation atomically restores both weights and `OptimizerState`.

---

## 8. Hash-Linked Quality Rollback Chain: `WaveChain` (`src/engine/wave_chain.rs`)

### States & Node Lifecycle
- Each committed node is immutable with `NodeStatus::Active` or `NodeStatus::Quarantined` and `VerificationTier` (`Tier1Kl < Tier15Canary < Tier2Milestone`).
- Rolling back from head `v_bad` to the last ancestor verified at `>= min_tier` (`v_good`) marks `v_good..=v_bad` (excluding `v_good`) as `Quarantined` and branches the next commit from `parent = v_good` (non-destructive).

### Invariants
1. **Exact Shape & Optimizer Restoration:** Each node stores a full `TopHalfSnapshot`, so rolling back across an `AutoGrow` event restores exact `router_weight` columns, `slot_count`, `active_slot`, and `OptimizerState`.
2. **Anchor-Pinned Eviction & `rollback_parent` Splicing:** `evict_unpinned_if_full()` never evicts the current `head_version` or the latest active `Tier15Canary` / `Tier2Milestone` anchors. When intermediate deltas are evicted after head keyframe compaction, surviving children splice `rollback_parent` across the evicted node and merge evicted `source_task_ids` so rollback and poison quarantine stay 100% intact.
3. **Poison-Batch Quarantine Feedback:** Rolling back returns all `source_task_ids` from quarantined nodes, and `LiveCoreSession::rollback_quality_to_verified` removes them from `PrioritizedReplayBuffer` to prevent infinite regression loops.
4. **Structural Hash Integrity:** Every node's FNV-1a `content_hash` binds `(parent_hash, version, kv_epoch, active_slot, slot_count, router, expert weights)` and is checked by `verify_chain_integrity()`.
