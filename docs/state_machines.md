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
3. **Daemon Fault Isolation & Arbiter Mutual Exclusion:** Client EOF/timeout errors are isolated per connection; `GENERATE` acquires a `UserTurn` on `session.arbiter`; `GROW` validates before GPU hook; `ROLLBACK` syncs `target_slots` to `gpu_model` and clears `cached_prompt_tokens`.

---

## 12. Implicit GPU Lifecycle FSM: `GpuDecodeGraph` & `GpuWorkspace` (`src/backend_rocm.rs`)

### States
- `Uncaptured` → `Capturing(stream)` → `Instantiated { ws_generation, caches_ptr, caches_len, caches_hash, expert_revision_hash }` → `Invalidated (buffer/expert tuple mismatch)` → `Recaptured` / `Dropped`.

### Invariants
1. **Zero Dangling GPU Pointers & Fresh Experts:** `GpuWorkspace` carries a monotonic `generation: u64`; each `GpuLayerKvCache` carries `cache_gen: u64`. `GpuDecodeGraph` hashes all layers' `(cache_gen, k_buf, v_buf)` + `expert_revision_hash`; `forward_decode_graphed` refuses to launch (`Err`) if `ws` reallocates, any layer's cache moves/changes, or any active expert revision/mirror changes. Pre-RoPE `q_experts` accumulate strided into `ws.d_qkv` (`beta=1`).
2. **Clean Capture Unwind:** If any error occurs during `hipStreamBeginCapture`, `capture_decode_graph` MUST call `hipStreamEndCapture` (destroying any partial graph) and restore `rocblas_set_stream(handle, null)` before destroying `stream`.
3. **Decode Cache Reset & Prefix Reuse:** Calling `forward_decode_graphed` with `start_pos == 0` resets `cache.seq_len` to `1` instead of retaining stale length from a previous prompt. In `up --model`, `cached_prompt_tokens` is cleared *before* prefix-truncated prefill, ALL layers are verified (`caches.iter().all(|c| c.seq_len >= reuse)`), and `cached_prompt_tokens` is restored only after prefill succeeds.

---

## 13. Implicit Disk Cache FSM: `Q4CacheWriter` & `Q4CacheHeader` (`src/shell/model_loader.rs`, `src/model/quant.rs`)

### States
- `Absent` → `WritingTmp(.tmp.<pid>.<seq>)` → `Synced` → `Committed(.thinking-core-q4-v2.tc)` / `Aborted (Drop removes .tmp)` → `CacheHit (header + source_fingerprint + 64-bit digest match)` / `CacheMiss (fallback to BF16 re-quantize)`.

### Invariants
1. **Unique Concurrent Temp Files:** Every `Q4CacheWriter` uses monotonic `Q4_CACHE_TMP_SEQ` + PID (`.tmp.<pid>.<seq>`) so concurrent in-process writers never collide or interleave.
2. **Stale Weight Invalidation:** `Q4CacheHeader` embeds `source_fingerprint: u64` (sorted `.safetensors` filenames + byte lengths + mtimes) alongside model geometry so updated weights of the same shape automatically invalidate the cache.
3. **Fail-Closed Integrity:** Partial writes, truncated files, or checksum mismatches clean up `.tmp` via `Drop` and fall back cleanly to parallel BF16 quantization.


## Confirmed Reachable Bugs (Prioritized by Impact — All Fixed)

| Wave | Prio | Issue | Bug, Evidence & Reachability | Regression Shield |
| :--- | :--- | :--- | :--- | :--- |
| **W1** | **P0** | **1** | `RadixKvCache::evict_if_full` (`kv_cache.rs`): evicted oldest page without checking children; orphaned `P1, P2` on full `max_pages`. | `m6_fsm_regressions` |
| **W1** | **P0** | **1** | `GatedExpertBank::prune_dead_slots` (`gated_experts.rs`): shifted indices without remapping `masked_slot`; OOB freeze froze all slots. | `m6_fsm_regressions` |
| **W1** | **P1** | **2** | `GpuArbiter` (`arbiter.rs`): popped jobs without in-flight GPU lock; allowed concurrent dispatch & dropped yielded background work. | `m6_fsm_regressions` |
| **W1** | **P1** | **3** | `WaveFSM` (`wave_fsm.rs`): allowed `passed > total`, `NaN`/OOB `alpha`, infinite `Dampen`, and wedging in `AutoGrowPending`. | `m6_fsm_regressions` |
| **W1** | **P1** | **3** | `Tier1KlGate::decide` (`gates.rs`): triggered `AutoGrow` on `NaN` KL drift instead of immediate rollback. | `m6_fsm_regressions` |
| **W1** | **P2** | **3** | `TransactionalSnapshot::apply_alpha_dampening` (`snapshot.rs`): lacked finite `0.0..=1.0` `alpha` guard. | `m6_fsm_regressions` |
| **W2** | **P0** | **4** | `run_live_micro_wave` (`live_session.rs:290-317`): early `?` error wedged `arbiter`+`wave_state` & left unverified weights live. | `m14_fsm_audit_wave2` |
| **W2** | **P0** | **4** | `run_live_micro_wave` (`live_session.rs:246-252`): `start_next()` popped & dropped queued `UserTurn` on `DeferredForUser`. | `m14_fsm_audit_wave2` |
| **W2** | **P0** | **5** | `write_atomic_with_bak` (`store.rs:16-20`): `.tmp_<pid>` collided across concurrent threads in same process. | `m14_fsm_audit_wave2` |
| **W2** | **P1** | **4** | `rollback_quality_to_verified` (`live_session.rs:219-230`): allowed while `arbiter` busy & leaked `kl_gate.consecutive_conflicts`. | `m14_fsm_audit_wave2` |
| **W2** | **P1** | **6** | `ReusableSandbox` (`worktree.rs:68-111`): empty `SEARCH` matched empty files; `reset()` drained `originals` before disk write. | `m14_fsm_audit_wave2` |
| **W2** | **P1** | **7** | `should_promote_milestone` (`holdout.rs:49-81`): `NaN` comparisons returned `false`, promoting corrupt `NaN` Tier 2 reports. | `m14_fsm_audit_wave2` |
| **W3** | **P0** | **8** | `GpuDecodeGraph` (`backend_rocm.rs`, `main.rs`): `ws.ensure_rows()` freed VRAM under captured graph -> GPU UAF on `>512`-tok prompt. | `m12_rocm_smoke` |
| **W3** | **P0** | **8** | `capture_decode_graph` (`backend_rocm.rs`): early `?` error destroyed actively capturing HIP stream & left rocBLAS stream bound. | `backend_rocm.rs` |
| **W3** | **P1** | **9** | `LocalDaemon` `GENERATE` (`daemon.rs`): bypassed `session.arbiter` mutual exclusion while background wave active. | `m14_fsm_audit_wave2` |
| **W3** | **P1** | **9** | `forward_decode_graphed` (`backend_rocm.rs`): retained stale `cache.seq_len` when called at `start_pos == 0`. | `m12_rocm_smoke` |
| **W4–7** | **P1** | **10** | `Q4CacheWriter` (`model_loader.rs`): `.tmp.<pid>` lacked monotonic seq counter -> concurrent in-process writer collision. | `Q4_CACHE_TMP_SEQ` |
| **W4–7** | **P1** | **10** | `Q4CacheHeader` (`quant.rs`): geometry-only check served stale Q4 cache when safetensors weights updated in-place. | `Q4_CACHE_VERSION=2`, `m16_q4_quant` |
| **W4–7** | **P1** | **11** | `LocalDaemon` `GROW` (`daemon.rs`): mutated `session` before GPU hook; failed GPU `GROW` left `session` desynced from `gpu_model`. | `validate_grow_expert_slot`, `m14_fsm_audit_wave2` |
| **W4–7** | **P1** | **11** | `up --model` prefix KV reuse (`main.rs`): checked only `caches.first().seq_len` instead of all layers (`caches.iter().all`). | `main.rs` |


## 14. Implicit FSM: Greedy PLD Speculative Decode (`src/engine/spec_decode.rs`)

- Draft controller `Enabled` <-> `Cooldown(16)`; each step yields a `GreedyVerdict`.

1. `accepted` = first mismatch index; `keep_rows = accepted + 1`; `next_token = predictions[accepted]`.
2. KV truncates to `start_pos + 1 + accepted`; rejected rows never influence decode; EOS is never emitted.
3. Draft windows clamp to `max_kv_rows - start_pos - 1`, so `1 + gamma` never overflows.
4. Profit gate: `valid <= 2` requires all accepted; `valid >= 3` requires 2. Unprofitable -> cooldown 16.
5. `m in 2..=8` uses the shared-weight multirow Q4 kernel; `m = 1` GEMV; `m >= 9` dequant + Tensor Cores.

| From | Event | To |
| :--- | :--- | :--- |
| Enabled | profitable verify | Enabled (emit `1 + accepted`) |
| Enabled | unprofitable verify | Cooldown(16) |
| Cooldown(n > 1) | step | Cooldown(n - 1) |
| Cooldown(1) | step | Enabled |


## 15. Implicit FSM: Chat Transcript & Streaming (`engine/conversation.rs`, `shell/daemon.rs`)

- Transcript `Fresh(header) -> UserTurnOpen -> AssistantDone`; reset on `RESET`, think toggle, or budget overflow.
- `verified_len` counts KV-backed IDs only; assistant end and pending token re-prefill.
- Budget reset when `len + max_tokens + gamma + 8 > max_seq`; drafts clamp to remaining KV.
- Stream only complete UTF-8 prefixes and one `END`; any error restores the transcript snapshot.


## 16. Implicit FSM: Verified-Task GPU Micro-Wave (`engine/micro_trainer.rs`, `shell/gpu_train.rs`)

`Idle -> Trial(+scale) -> Trial(-scale) -> Rescore(best) -> Committed | Restored`; `Persisted` only after `Committed`.

1. **Verified data:** rotating procedural tasks with exact integer answers; prompt + canonical answer are teacher-forced.
2. **Exact reversibility:** trials restore from exact `b.data` snapshots (zero `f32` cancellation drift); persist failures unwind memory and counters.
3. **Quality gate:** verified-answer argmax accuracy is primary; NLL tie-breaks equal accuracy. Both step KL and cumulative Wave-0 anchor KL <= budget; NaN never accepts.
4. **Isolation:** separate training KV caches/workspace; `TRAIN` operates on live in-memory slots (never clobbering `GROW`), invalidates `cached_prompt_tokens` and `GpuDecodeGraph` on accept, and `ROLLBACK` resets slot-0 + removes `experts.tc`.
5. **Checkpoint safety:** `TCEXP` magic + checksum + shape checks; atomic write with `.bak`; startup warns, never serves corrupt experts.

| From | Event | To |
| :--- | :--- | :--- |
| Idle | `turn % every == 0` or `TRAIN` | Perturbed |
| Perturbed | score + KL accepted | Committed (persist; new baseline) |
| Perturbed | rejected or KL breach | Restored (bit-exact) |
| Perturbed | eval/KL error | Restored + error reported |
