# Thinking Core — Explicit & Implicit State Machines

This document inventories every **explicit** and **implicit** state machine in `thinking-core`, their states, invariants, transition tables, and confirmed reachable invalid states/transitions (including retry, partial-failure, and concurrency paths).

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

## 2. Explicit FSM: GPU Execution Arbiter (`src/engine/arbiter.rs`)

### States (`ArbiterState`)
- `Idle` — GPU is free.
- `RunningUser(GpuJob)` — Priority 1 user turn holds exclusive GPU ownership.
- `RunningBackground(GpuJob)` — Priority 2 micro-wave holds exclusive GPU ownership.
- `PreemptingBackground(GpuJob)` — A `UserTurn` arrived while background work is active; background must yield at the next step boundary before `UserTurn` starts.

### Invariants
1. **Strict GPU Mutual Exclusion:** At most **one** job can hold the GPU at any instant (prevents concurrent `train()`/`eval()` HIP Graph corruption).
2. **Preemption Without Loss:** Submitting a `UserTurn` during `RunningBackground` moves to `PreemptingBackground`; calling `yield_background()` re-queues the background job at the **front** of `background_queue` and frees the GPU for the waiting `UserTurn`.
3. **Priority & Non-Lossy Deferral:** When `Idle`, `start_next()` always dispatches `user_queue` before `background_queue`. Background runners MUST check `has_pending_user_turn()` before calling `start_next()` so queued user turns are never popped and discarded.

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

## 3. Implicit Coordinator FSM: `LiveCoreSession` (`src/engine/live_session.rs`)

### States
Composed from `(arbiter.state(), wave_state, weight_version, active_slot, kv_epoch)`:
- `Quiescent`: `arbiter == Idle && wave_state == Idle`
- `ExecutingMicroWave`: `arbiter == RunningBackground && wave_state in {RollingOut, Verified, CandidateReady, AutoGrowPending}`
- `RollingBack / Growing`: exclusive mutations permitted **only** when `arbiter == Idle && wave_state == Idle`

### Invariants
1. **Error-Path Atomicity (No Wedging):** Any `Err(...)` inside `run_live_micro_wave` (e.g., backend error in `measure_kl_drift`, dampening error, or warmup error) MUST restore `snap`, reset `wave_state` to `Idle`, and release `arbiter` (`finish_active()`) before returning.
2. **Zero Dropped User Turns:** If `arbiter.has_pending_user_turn()` is true, `run_live_micro_wave` returns `DeferredForUser` without popping `user_queue`.
3. **Rollback Consistency:** `rollback_quality_to_verified` requires `arbiter == Idle` and resets `kl_gate.consecutive_conflicts = 0` so quarantined-branch conflicts never trigger spurious `AutoGrow`.

---

## 4. Implicit DAG FSM: Hash-Linked `WaveChain` (`src/engine/wave_chain.rs`)

### States (`NodeStatus`, `VerificationTier`, `NodePayload`)
- Per-node lifecycle: `Active` → `Quarantined` (monotonic; quarantined nodes never become `Active` again).
- Per-node tier: `Tier1Kl (1)` → `Tier15Canary (2)` → `Tier2Milestone (3)` (monotonic promotion).
- Per-node payload: `FullTopHalf(TopHalfSnapshot)` (keyframe) or `ActiveSlotDelta` (compact diff against ancestor).

### Invariants
1. **Anchor-Pinned Eviction:** Eviction never drops `head_version`, the latest `Tier15Canary`/`Tier2Milestone` anchors, or any keyframe ancestor needed to reconstruct a pinned node.
2. **Rollback Parent Splicing & Poison Preservation:** Evicting intermediate nodes splices `rollback_parent` to the nearest surviving ancestor and merges evicted `source_task_ids` so rollback never hits a broken link or misses poisoned replay tasks.

---

## 5. Implicit FSM: Radix Prefix KV Cache (`src/engine/kv_cache.rs`)

### States
- `Empty` → `Populated { pages, clock }` → `Full { pages.len() == max_pages }` (triggers leaf LRU eviction on insert).

### Invariants
1. **Prefix-Tree Connectivity (No Orphans):** Every page with `parent = Some(pid)` must have an ancestor page `pid` present in `pages`.
2. **Deterministic Leaf-Only LRU Eviction:** `evict_if_full()` evicts only a **leaf** page (no children referencing its `page_id`), choosing lowest `(last_access, page_id)` deterministically.

---

## 6. Implicit FSM: GPU-Resident KV Cache & Workspace (`src/backend_rocm.rs`, `kernels/thinking_kernels.hip`)

### States
- `GpuLayerKvCache { seq_len: 0..=max_seq }`: `Empty (seq_len == 0)` → `Populated (0 < seq_len <= max_seq)` → `Reset (start_pos == 0 -> seq_len = 0)`.

### Invariants
1. **Prompt Isolation:** Starting a new forward pass at `start_pos == 0` resets `cache.seq_len = 0` so stale tail tokens from a longer previous prompt are never attended to.
2. **Kernel Safety:** `head_dim <= 256` enforced before launching `tc_gqa_sdpa_f32_to_bf16`; shared-memory WAR barrier (`__syncthreads()`) separates `smem[0]` read from next-step `smem[tid]` write; any `NaN` logit in `tc_argmax_f32` returns `u32::MAX` -> `Err`.

---

## 7. Implicit FSM: Sparse Gated Expert Bank (`src/model/gated_experts.rs`)

### States
- Active slots (`experts: Vec<LowRankExpert>`), per-slot `frozen: bool`, optional `masked_slot: Option<usize>`.

### Invariants
1. **Zero-Init Birth:** `spawn_zero_init` produces `0.0` output delta (`has_nonzero_output() == false`) until trained.
2. **At Least One Trainable Slot on Warmup:** `freeze_existing_for_warmup(active_slot)` fails with `Err` if `active_slot >= experts.len()`.
3. **Mask Index Integrity Across Compaction:** `prune_dead_slots` remaps `masked_slot` to its new compacted index (or `None` if the masked slot itself was pruned).

---

## 8. Implicit FSM: Tier 1 KL Gate & Tier 2 Holdout (`src/eval/gates.rs`, `src/eval/holdout.rs`)

### States
- Tier 1: `consecutive_conflicts: usize` in `0..conflict_threshold`.
- Tier 2: Stateless verdict `should_promote_milestone(baseline, candidate, max_anchor_drop)`.

### Invariants
1. **Non-Finite Rejection:** Any `NaN` / `Inf` in Tier 1 `kl_drift`/`alpha` forces immediate `Rollback` without incrementing `consecutive_conflicts`. Any `NaN` / `Inf` in Tier 2 `HoldoutReport` or negative/non-finite `max_anchor_drop` forces `Err` (never silently promotes!).
2. **Conflict Escalation:** Only finite KL drift exceeding budget at minimal `alpha <= 0.30` increments `consecutive_conflicts`; reaching `conflict_threshold` resets to `0` and emits `GateVerdict::AutoGrow`.

---

## 9. Implicit FSM: Transactional Snapshot (`src/engine/snapshot.rs`)

### Invariants
1. **Atomic Weights + Optimizer Restore:** `restore_into` restores both `GatedExpertBank` and `OptimizerState` together.
2. **Bounded Dampening Factor:** `apply_alpha_dampening` requires `alpha.is_finite() && (0.0..=1.0).contains(&alpha)` and rejects `NaN` or out-of-range values before mutating any weights.

---

## 10. Implicit Edge FSM: Atomic Persistence (`src/shell/store.rs`)

### States
- `Clean` → `TempWritten (.tmp_<pid>_<seq>, fsynced)` → `BackupCopied (.bak)` → `Committed (renamed to primary)`.

### Invariants
1. **Thread-Safe Temp Isolation:** Each write uses a unique `(pid, AtomicU64 seq)` temp filename so concurrent writes in the same process never collide or corrupt each other.
2. **No Temp Leak on Error:** Failed writes remove their temp file before returning `Err`.

---

## 11. Implicit Edge FSM: Reusable Sandbox & Local IPC Daemon (`src/shell/worktree.rs`, `src/shell/daemon.rs`)

### States
- `ReusableSandbox`: `Clean (originals empty)` → `Patched (originals/created_files tracked)` → `Clean (reset)`.
- `LocalDaemon`: `Bound (127.0.0.1)` → `Serving (sequential single-threaded loop)` → `Stopped (SHUTDOWN)`.

### Invariants
1. **Non-Empty Search & Safe Paths:** Every hunk rejects empty `SEARCH` blocks and path traversal (`..`, absolute, drive prefixes).
2. **Retry-Safe Idempotent `reset()`:** `reset()` removes entries from `originals` / `created_files` ONLY after each file's disk restore/delete succeeds, so retrying `reset()` after a transient I/O error never loses un-restored originals.
3. **Daemon Fault Isolation & Arbiter Mutual Exclusion:** Client EOF/timeout errors are isolated per connection; `GENERATE` acquires a `UserTurn` on `session.arbiter` (rejecting if busy and unconditionally calling `finish_active()` even on error).

---

## 12. Implicit GPU Lifecycle FSM: `GpuDecodeGraph` & `GpuWorkspace` (`src/backend_rocm.rs`)

### States
- `Uncaptured` → `Capturing(stream)` → `Instantiated { ws_generation, caches_ptr, caches_len, first_k_ptr }` → `Invalidated (buffer tuple mismatch)` → `Recaptured` / `Dropped`.

### Invariants
1. **Zero Dangling GPU Pointers:** `GpuWorkspace` carries a monotonic `generation: u64` incremented on every reallocation (`ensure_rows`). `GpuDecodeGraph` records `(ws_generation, caches_ptr, caches_len, first_k_ptr)` at capture time; `forward_decode_graphed` refuses to launch (`Err`) if `ws` reallocates or `caches` moves/reallocates/changes length, preventing GPU use-after-free.
2. **Clean Capture Unwind:** If any error occurs during `hipStreamBeginCapture`, `capture_decode_graph` MUST call `hipStreamEndCapture` (destroying any partial graph) and restore `rocblas_set_stream(handle, null)` before destroying `stream`.
3. **Decode Cache Reset:** Calling `forward_decode_graphed` with `start_pos == 0` resets `cache.seq_len` to `1` instead of retaining stale length from a previous prompt.

---

## Confirmed Reachable Bugs (Prioritized by Impact)

### Wave 1 Audit (Issues 1–3 — All Fixed)

| Priority | Issue | Bug & Evidence | Reachability (incl. Retries / Concurrency) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | **Issue 1** | **`RadixKvCache::evict_if_full` orphans child pages:** `kv_cache.rs` evicted oldest page from `HashMap` without checking children or deterministic tie-break; evicting root `P0` permanently orphaned `P1, P2`. | Reached whenever `max_pages` fills on a multi-page prompt or retry. | **Fixed** (`m6_fsm_regressions`) |
| **P0** | **Issue 1** | **`GatedExpertBank::prune_dead_slots` corrupts `masked_slot` & OOB `freeze_existing_for_warmup` freezes all experts:** `gated_experts.rs` shifted expert indices without remapping `masked_slot`. | Reached on Tier 2 pruning while ablation masking is active or on invalid slot index. | **Fixed** (`m6_fsm_regressions`) |
| **P1** | **Issue 2** | **`GpuArbiter` allows concurrent GPU dispatch & drops yielded background work:** `arbiter.rs` popped jobs without tracking in-flight GPU ownership. | Reached whenever a user prompt arrives during a background micro-wave. | **Fixed** (`m6_fsm_regressions`) |
| **P1** | **Issue 3** | **`WaveFSM` accepts `passed > total`, `NaN`/out-of-range `alpha`, infinite `Dampen` loops, and wedges in `AutoGrowPending`:** `wave_fsm.rs` lacked bounds checks and `ExpertSpawnFailed` recovery. | Reached on retried dampening verdict, corrupted alpha, or OOM during expert spawn. | **Fixed** (`m6_fsm_regressions`) |
| **P1** | **Issue 3** | **`Tier1KlGate::decide` triggers `AutoGrow` on `NaN` KL drift:** `gates.rs` treated `NaN` overflow as a repeated capacity conflict. | Reached on FP8/bf16 NaN gradient spike. | **Fixed** (`m6_fsm_regressions`) |
| **P2** | **Issue 3** | **`TransactionalSnapshot::apply_alpha_dampening` corrupts weights on `NaN` / out-of-range `alpha`:** `snapshot.rs` had no `0.0..=1.0` finite guard. | Reached if caller passes invalid dampening factor. | **Fixed** (`m6_fsm_regressions`) |

### Wave 2 Audit (Issues 4–7 — Fixed in `m14_fsm_audit_wave2`)

| Priority | Issue | Bug & Evidence | Reachability (incl. Retries / Concurrency) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | **Issue 4** | **`LiveCoreSession::run_live_micro_wave` wedges `arbiter` + `wave_state` and leaves unverified weights live on any `?` error (`live_session.rs:290-317`):** Early `?` return from `measure_kl_drift`, `apply_alpha_dampening`, or `transition` skipped snapshot restore, `wave_state` reset, and `arbiter.finish_active()`. | Reached on any backend/GPU error during a micro-wave; permanently blocks all future user turns and waves. | **Fixed** (`m14_fsm_audit_wave2`) |
| **P0** | **Issue 4** | **`LiveCoreSession::run_live_micro_wave` silently drops queued `UserTurn` (`live_session.rs:246-252`):** Calling `arbiter.start_next()` popped the waiting `UserTurn`, then called `finish_active()` and returned `DeferredForUser`, permanently discarding the user's job from `user_queue`. | Reached whenever a background micro-wave attempts to run while a `UserTurn` is waiting in `user_queue`. | **Fixed** (`m14_fsm_audit_wave2`) |
| **P0** | **Issue 5** | **`write_atomic_with_bak` temp-file collision across concurrent threads (`store.rs:16-20`):** `temp_path` used only `std::process::id()`, so two threads writing concurrently raced on the same `.tmp_<pid>` file and leaked temp files on error. | Reached under concurrent persistence from multiple threads in the same process. | **Fixed** (`m14_fsm_audit_wave2`) |
| **P1** | **Issue 4** | **`rollback_quality_to_verified` allowed while `arbiter` busy & leaked stale `kl_gate.consecutive_conflicts` (`live_session.rs:219-230`):** Could mutate weights mid-GPU-job and carry quarantined conflict counts into the restored branch. | Reached on IPC `ROLLBACK` during active job or on first micro-wave after rollback. | **Fixed** (`m14_fsm_audit_wave2`) |
| **P1** | **Issue 6** | **`ReusableSandbox::apply_patch` allows empty `SEARCH` & `reset()` drains state before disk write (`worktree.rs:68-111`):** Empty `SEARCH` matched empty files; `originals.drain()` discarded un-restored originals if `fs::write` failed and caller retried `reset()`. | Reached on empty-file patch or retried `reset()` after transient Windows file lock. | **Fixed** (`m14_fsm_audit_wave2`) |
| **P1** | **Issue 7** | **`should_promote_milestone` silently promotes `NaN` Tier 2 reports (`holdout.rs:49-81`):** All `<` comparisons against `NaN` evaluate to `false`, returning `Ok(())` for corrupt `NaN` holdout metrics. | Reached when any holdout metric or `max_anchor_drop` is `NaN`/`Inf`. | **Fixed** (`m14_fsm_audit_wave2`) |

### Wave 3 Audit (Issues 8–9 — Fixed in `m12_rocm_smoke` & `m14_fsm_audit_wave2`)

| Priority | Issue | Bug & Evidence | Reachability (incl. Retries / Concurrency) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | **Issue 8** | **Dangling GPU pointers in `GpuDecodeGraph` after `GpuWorkspace::ensure_rows` reallocation (`backend_rocm.rs:885, 1375`, `main.rs:287`):** `up --model` captured `decode_graph` against `ws` (`max_rows=512`), then a `>512`-token prompt caused `ws.ensure_rows()` to free old VRAM buffers via `Drop` and reallocate; the next `hipGraphLaunch` executed against freed GPU addresses. | Reached on the first prompt longer than `512` tokens sent to `thinking-core up --model`. | **Fixed** (`m12_rocm_smoke`: `rocm_gpu_expert_delta_kv_reset_and_hip_graph_parity`) |
| **P0** | **Issue 8** | **`capture_decode_graph` destroys actively capturing HIP stream on error (`backend_rocm.rs:1309-1350`):** Early `?` return skipped `hipStreamEndCapture` before `hipStreamDestroy`. | Reached if any kernel/guard fails during `hipStreamBeginCapture`. | **Fixed** (`backend_rocm.rs`) |
| **P1** | **Issue 9** | **`LocalDaemon` `GENERATE` bypasses `session.arbiter` mutual exclusion (`daemon.rs:116-127`):** Dispatched GPU generation without verifying `arbiter == Idle` or acquiring/releasing a `UserTurn`. | Reached if `GENERATE` arrives while `arbiter` holds a background micro-wave. | **Fixed** (`m14_fsm_audit_wave2`: `issue9a_daemon_generate_enforces_gpu_arbiter_mutual_exclusion`) |
| **P1** | **Issue 9** | **`forward_decode_graphed` retains stale `cache.seq_len` if called at `start_pos == 0` (`backend_rocm.rs:1395`):** Used `.max(start_pos + 1)` without resetting on `start_pos == 0`. | Reached when reusing KV caches from `start_pos == 0` in graphed decode. | **Fixed** (`m12_rocm_smoke`) |
