# Codebase Map & Symbol Catalog 🗺️

> **AUTO-GENERATED & VERIFIED BY `aikit update-kb`**
> This document catalogues source modules, types, and exported functions. See Map Coverage for any stack it does not index.

---

## 📊 Codebase Metrics
- **Total Python Modules**: `2`
- **Total Rust Modules**: `79`
- **Total Python Classes**: `0`
- **Total Python Top-Level Functions**: `1`
- **Total Python Class Methods**: `0`
- **Total Python Source Lines**: `28`
- **Total Rust Types**: `183`
- **Total Rust Public Functions**: `565`
- **Total Rust Source Lines**: `33135`

## 🧭 Map Coverage
- **Indexed**: python (`2` module(s)), rust (`79` module(s))
- **Not indexed by this map**: none (all source languages are indexed)

---

## 📦 Modules & Exported Symbols

### [`demo.py`](demo.py)
> *Headless scripted drive: prints WORLD-DELTA lines, no input, exits 0.*

**Size**: `22` lines

**Functions:**
- `def _parse_seed(argv)`

---

### [`inventory.py`](inventory.py)
> *Project-owned UI inventory: one `kind|name|locator` line per control.*

**Size**: `6` lines

---

## 🦀 Rust Modules

### `bench_v2/vendor/heck/src/kebab.rs` (75 lines)
- **Types**: `ToKebabCase`, `AsKebabCase`

### `bench_v2/vendor/heck/src/lib.rs` (192 lines)
> **heck** is a case conversion library.

### `bench_v2/vendor/heck/src/lower_camel.rs` (88 lines)
- **Types**: `ToLowerCamelCase`, `AsLowerCamelCase`

### `bench_v2/vendor/heck/src/shouty_kebab.rs` (73 lines)
- **Types**: `ToShoutyKebabCase`, `AsShoutyKebabCase`

### `bench_v2/vendor/heck/src/shouty_snake.rs` (87 lines)
- **Types**: `ToShoutySnakeCase`, `ToShoutySnekCase`, `AsShoutySnakeCase`

### `bench_v2/vendor/heck/src/snake.rs` (101 lines)
- **Types**: `ToSnakeCase`, `ToSnekCase`, `AsSnakeCase`

### `bench_v2/vendor/heck/src/title.rs` (75 lines)
- **Types**: `ToTitleCase`, `AsTitleCase`

### `bench_v2/vendor/heck/src/train.rs` (86 lines)
- **Types**: `ToTrainCase`, `AsTrainCase`

### `bench_v2/vendor/heck/src/upper_camel.rs` (89 lines)
- **Types**: `ToUpperCamelCase`, `ToPascalCase`, `AsUpperCamelCase`

### `build.rs` (62 lines)
> Build script for optional `--features rocm` linking against `/opt/rocm/lib`

### `src/backend.rs` (361 lines)
> Razor-thin TensorBackend abstraction.
- **Types**: `Tensor2D`, `TensorBackend`, `CpuBackend`
- **Functions**: `new`, `zeros`, `seeded`, `get`, `set`, `transpose`, `max_abs_diff`

### `src/backend_rocm.rs` (6806 lines)
> Direct Rust FFI GPU backend for AMD ROCm 7.2+ (`libamdhip64` + `librocblas` + fused `gfx1200` HIP kernels).
- **Types**: `RocmDeviceInfo`, `DeviceBuf`, `GpuBf16Matrix`, `GpuQ4Matrix`, `GpuLinearWeight`, `GpuDecodeGraph`, `RocmBackend`, `GpuLayerKvCache`, `GpuWorkspace`, `GpuTransformerBlock`, `GpuBlockExpertCache`, `GpuSingleSlotExpert`, `GpuResidentModel`, `GpuTopKLayerCache`, `GpuTopKSeqPool`, `GpuTopKGradAccum`, `FinalLayerActivations`, `GpuBatchedLayerKvCache`, `TopKLayerActivations`, `TopKBackwardActivations`, `GpuGreedySpecBackend`
- **Functions**: `rocm_device_info`, `alloc_bytes`, `from_raw_bytes`, `from_f32_slice`, `from_i32_slice`, `upload_f32_slice`, `upload_i32_slice`, `upload_u64_slice`, `upload_u16_slice`, `copy_to_f32_slice`, `copy_offset_to_f32_slice`, `copy_to_u16_slice`, `copy_offset_to_u16_slice`, `copy_to_u32_scalar`, `copy_to_u32_slice`, `vram_bytes`, `from_bf16_bytes`, `from_concat_bf16_bytes`, `vram_bytes`, `from_q4_matrix`, `vram_bytes`, `in_features`, `out_features`, `vram_bytes`, `matches_buffers`, `matches_model`, `new`, `device_info`, `release_scratch`, `linear_transpose_bf16_gpu`, `linear_q4`, `linear_bf16`, `kernel_rms_norm_bf16_parity`, `kernel_swiglu_bf16_parity`, `kernel_argmax_parity`, `sgemm_f32_dev_ex`, `sgemm_f32_dev`, `gpu_single_slot_expert_delta_parity`, `allocate`, `vram_bytes`, `reset`, `truncate`, `allocate`, `generation`, `ensure_rows`, `has_nonzero_experts`, `can_graph_decode`, `forward_in_place_gpu`, `forward_in_place_gpu_cached`, `forward_in_place_gpu_cached_mlp_from`, `vram_bytes`, `total_vram_bytes`, `has_any_nonzero_experts`, `can_graph_decode`, `expert_revision_hash`, `prepare_gpu_experts`, `top_half_expert_slots`, `spawn_zero_init_expert_slot_top_half`, `top_half_expert_rank`, `expand_top_half_expert_rank`, `trim_top_half_expert_slots`, `reset_top_half_experts_to_zero`, `snapshot_active_slot_top_half_b`, `restore_active_slot_top_half_b`, `export_top_half_expert_banks`, `restore_top_half_expert_banks`, `perturb_active_slot_top_half`, `restore_active_slot_top_half`, `new_gpu_kv_caches`, `embed_token_ids`, `forward_multi_argmax_gpu`, `capture_decode_graph`, `forward_decode_graphed`, `forward_decode_graphed_logits`, `forward_step_gpu_argmax`, `forward_last_logits_gpu`, `forward_all_logits_gpu`, `forward_final_layer_activations_gpu`, `cache_lm_head_bf16_gpu`, `cache_top_k_layer_bf16_gpu`, `cache_top_k_mlp_bf16_gpu`, `lm_head_backward_rows_gpu_cached`, `lm_head_backward_rows_gpu`, `snapshot_final_mlp_slot_ab`, `restore_final_mlp_slot_ab`, `forward_frozen_prefix_gpu`, `forward_frozen_prefix_pair_gpu`, `forward_top_k_from_prefix_gpu`, `forward_top_k_ce_backward_gpu`, `mlp_backward_gpu`, `mlp_backward_gpu_dev`, `new_gpu_batched_kv_caches`, `forward_batched_decode_argmax_gpu`, `forward_batched_decode_argmax_slots_gpu`, `forward_batched_decode_sample_slots_gpu`, `forward_batched_decode_logits_slots_gpu`, `snapshot_top_k_mlp_slots_ab`, `restore_top_k_mlp_slots_ab`, `snapshot_top_k_o_slots_ab`, `restore_top_k_o_slots_ab`, `restore_top_k_mlp_and_o_slots_ab`, `forward_top_k_ce_backward_pooled_gpu`, `forward_top_k_append_pool_gpu`, `run_packed_lm_head_ce_backward_gpu`, `backprop_top_k_pooled_gpu`, `backprop_top_k_pooled_rows_gpu`, `allocate`, `allocate`, `begin_step`, `download_grads`, `allocate`, `copy_slot_from`

### `src/data/context_slicer.rs` (134 lines)
> Zero-dependency pure-Rust import/symbol dependency + distractor context slicer.
- **Types**: `SlicedFile`, `SliceRole`
- **Functions**: `extract_import_stems`, `slice_repo_context`

### `src/data/mod.rs` (2 lines)

### `src/data/replay_buffer.rs` (71 lines)
> Prioritized Surprise Replay Buffer (training-only, never read at inference).
- **Types**: `PrioritizedReplayBuffer`
- **Functions**: `new`, `push`, `len`, `is_empty`, `update_surprise`, `quarantine_tasks`, `sample_prioritized`

### `src/engine/arbiter.rs` (140 lines)
> Explicit Preemptive Single-Threaded GPU Execution Arbiter State Machine.
- **Types**: `JobPriority`, `GpuJob`, `ArbiterState`, `GpuArbiter`
- **Functions**: `new`, `state`, `has_pending_user_turn`, `submit`, `start_next`, `finish_active`, `yield_background`, `next_job`, `should_yield_background`, `pending_count`

### `src/engine/conversation.rs` (167 lines)
> Stateful multi-turn chat transcript for the SmolLM3 template.
- **Types**: `ChatTranscript`, `Utf8StreamCommitter`
- **Functions**: `new`, `thinking`, `ids`, `len`, `is_empty`, `verified_len`, `turns`, `resets`, `begin_user_turn`, `finish_assistant_turn`, `reset`, `ensure_thinking`, `would_overflow`, `sent_bytes`, `advance`

### `src/engine/cpo_simpo.rs` (134 lines)
> Length-normalized CPO-SimPO loss, chunked Cut-Cross-Entropy, length-bucket
- **Functions**: `cpo_simpo_loss`, `cpo_simpo_grad_scales`, `chunked_cross_entropy_nll`, `assign_length_bucket`, `mine_closest_prefix_negative`

### `src/engine/debugger.rs` (34 lines)
> Error-guided debugging (first) and hindsight-checked STaR rationalization
- **Functions**: `build_error_guided_debug_prompt`, `build_rationalization_fallback_prompt`, `is_hindsight_leap`

### `src/engine/kv_cache.rs` (253 lines)
> Incremental Radix Prefix KV Page Manager (<5us lookup) and Fixed-Window
- **Types**: `KvPage`, `PrefixMatch`, `RadixKvCache`, `PromptLookupDrafter`
- **Functions**: `new`, `match_and_insert`, `cached_page_count`, `has_orphan_pages`, `new`, `reset`, `push_token`, `push_slice`, `draft_from_index`, `draft_fixed_window`, `reusable_prefix_len`

### `src/engine/live_session.rs` (446 lines)
> On-the-run live self-improvement coordinator (`LiveCoreSession`).
- **Types**: `LiveInvariantGuard`, `LiveUpdateOutcome`, `LiveCoreSession`
- **Functions**: `default_v10`, `verify_active_slot_speed_and_integrity`, `new`, `enqueue_verified_work`, `submit_user_turn`, `mark_current_wave_verified`, `validate_grow_expert_slot`, `grow_expert_slot`, `record_external_train_wave`, `end_expert_warmup`, `rollback_quality_to_verified`, `run_live_micro_wave`

### `src/engine/lora_grad.rs` (273 lines)
> Exact analytical LoRA `(A, B)` backpropagation math, RMSNorm backward, cross-entropy
- **Functions**: `cross_entropy_grad_row`, `rms_norm_backward`, `rms_norm_backward_add_into`, `accumulate_lora_ab_grads`, `accumulate_lora_ab_grads_rect`, `adamw_step_clipped`, `next_cycle_lr`, `should_promote_net_gain`, `should_confirm_locked_test`, `confirmation_baseline_warning`

### `src/engine/micro_trainer.rs` (153 lines)
> One micro-wave orchestration: evaluate the committed baseline, try an
- **Types**: `MicroWaveEvaluator`, `MicroWaveReport`
- **Functions**: `accuracy_gain`, `run_micro_wave`

### `src/engine/mod.rs` (15 lines)

### `src/engine/sampler.rs` (112 lines)
> Deterministic greedy & top-p nucleus token sampler (Functional Core — zero I/O).
- **Types**: `SamplingParams`
- **Functions**: `greedy`, `sample_next_token`

### `src/engine/self_improve.rs` (374 lines)
> Verified-task self-improvement primitives for GPU micro-waves.
- **Types**: `TrainingTask`, `RademacherStream`, `MicroWavePolicy`, `WaveReason`, `WaveScore`, `AdaptivePerturbScale`
- **Functions**: `from_seed`, `is_verified`, `sequence`, `build_task_suite`, `new`, `apply`, `undo`, `new`, `accuracy`, `is_finite`, `decide_wave_quality`, `decide_wave`, `kl_divergence_logits`, `log_softmax_inplace`, `new`, `current`, `on_accepted`, `on_rejected`, `first_failed_external_gate`, `next_search_scale`, `direction_seed`, `direction_sign`, `trial_seed`

### `src/engine/snapshot.rs` (156 lines)
> Transactional DDR5 `(Expert + Router + Optimizer)` snapshots and continuous
- **Types**: `OptimizerState`, `TransactionalSnapshot`, `TopHalfSnapshot`
- **Functions**: `zeros`, `capture`, `restore_into`, `apply_alpha_dampening`, `capture`, `restore_into`, `apply_alpha_dampening`, `slot_count`

### `src/engine/spec_decode.rs` (257 lines)
> Pure greedy speculative-decoding verdict and loop for Prompt Lookup Decoding
- **Types**: `GreedyVerdict`, `SpecDecodeStats`, `SpecDecodeOutput`, `SpecDecodeBackend`
- **Functions**: `committed`, `verify_greedy`, `record`, `acceptance_rate`, `batch_is_profitable`, `run_greedy_speculative`, `run_greedy_speculative_streaming`

### `src/engine/trace_buffer.rs` (182 lines)
> Verified-trace buffer for STaR rejection sampling and CPO/SimPO preference pairs.
- **Types**: `VerifiedTrace`, `TraceBuffer`
- **Functions**: `new`, `len`, `is_empty`, `traces`, `preference_pair_count`, `push`, `merge`, `trim_keep_recent`, `encode_traces`, `decode_traces`

### `src/engine/wave_chain.rs` (541 lines)
> Hash-linked, non-destructive `WaveChain` with compact `ActiveSlotDelta` storage
- **Types**: `VerificationTier`, `NodeStatus`, `BankSlotDelta`, `ActiveSlotDelta`, `NodePayload`, `WaveNode`, `ChainRollbackReport`, `WaveChain`
- **Functions**: `from_top_half`, `apply_to_snapshot`, `compute_payload_hash`, `new`, `head_version`, `len`, `is_empty`, `get`, `commit_node`, `mark_head_verified`, `reconstruct_snapshot`, `rollback_to_last_verified`, `verify_chain_integrity`

### `src/engine/wave_fsm.rs` (171 lines)
> Explicit, zero-I/O, stack-allocated state machine for the Recursive Wave Loop.
- **Types**: `WaveState`, `WaveEvent`, `ShellEffect`
- **Functions**: `transition`

### `src/eval/benchmark.rs` (1413 lines)
> Objective held-out evaluation benchmark suite and scorecard DTO (Zero-I/O Functional Core).
- **Types**: `EvalSplit`, `EvalScorecard`, `ExternalTaskKind`, `ExternalSuiteTask`
- **Functions**: `as_str`, `math_base_seed`, `strip_think_block`, `verify_math_response`, `math_puzzles_for_split`, `perturbation_pairs_for_split`, `math_puzzles_for_train_offset`, `perturbation_train_pairs`, `reasoning_puzzles_for_split`, `exact_code_tasks_for_train_offset`, `anvil_tasks_for_split`, `held_out_math_puzzles`, `held_out_perturbation_pairs`, `math_pass_rate`, `code_pass_rate`, `anvil_pass_rate`, `to_json`, `classify_outcome_category`, `summarize_outcomes_by_category`, `format_category_breakdown_line`, `format_category_breakdown_json`, `wilson_interval`, `format_category_breakdown_ci_line`, `category_paired_changes`, `first_category_drop_beyond_ci`, `classify_outcome_pillar`, `summarize_outcomes_by_pillar`, `summarize_outcomes_by_subskill`, `format_pillar_breakdown_line`, `context_tasks_for_split`, `context_tasks_for_train_offset`, `parse_external_suite_jsonl`

### `src/eval/gates.rs` (185 lines)
> Three-tier anti-collapse & anti-Goodhart evaluation gates:
- **Types**: `CachedAnchor`, `Tier1KlGate`, `RotatingCanaryPool`, `SprtDecision`
- **Functions**: `build`, `measure_kl_drift`, `decide`, `new`, `next_slice`, `sprt_evaluate`

### `src/eval/holdout.rs` (106 lines)
> Tier 2 anti-gaming Milestone Holdout coordinator (Pure Functional Core).
- **Types**: `PerturbationOutcome`, `HoldoutReport`
- **Functions**: `compute_perturbation_adaptation_rate`, `pass_rate`, `should_promote_milestone`

### `src/eval/manifest.rs` (268 lines)
> Benchmark v1 manifest: the checked-in block definition for the 241-task Validation suite.
- **Types**: `BenchmarkBlock`, `BenchmarkCategory`
- **Functions**: `summarize_outcomes_by_block`, `summarize_outcomes_by_source`, `v2_category`, `v2_category_record`, `validate_v2_manifest`, `shared_ngram_hits`, `contamination_hits`, `benchmark_block`

### `src/eval/mcnemar.rs` (388 lines)
> Exact paired McNemar's test for comparing baseline vs. candidate binary task outcomes.
- **Types**: `McNemarCounts`, `McNemarVerdict`, `McNemarReport`
- **Functions**: `total`, `discordant`, `net_gain`, `as_str`, `to_json`, `wilson_ci_95`, `newcombe_paired_ci_95`, `adjusted_alpha`, `binomial_upper_tail_half`, `mcnemar_exact`, `mcnemar_from_counts`, `mcnemar_by_task_id_adjusted`, `mcnemar_by_task_id`, `encode_task_outcomes`, `decode_task_outcomes`

### `src/eval/mod.rs` (6 lines)

### `src/eval/profile.rs` (110 lines)
> Single source of truth for the `--profile` presets shared by `eval` and `self-improve`.
- **Types**: `EvalProfileCounts`, `TrainProfileCounts`, `ProfilePreset`
- **Functions**: `profile_preset`, `batched_seq_ceiling`

### `src/lib.rs` (12 lines)
> Pure weight-level, infinitely expandable, 128K-context recursive thinking core.

### `src/main.rs` (2901 lines)

### `src/model/expert_checkpoint.rs` (352 lines)
> Pure binary checkpoint for top-half expert banks (learned micro-wave deltas).
- **Types**: `ExpertBankKind`, `TopHalfExpertBank`, `ExpertCheckpoint`
- **Functions**: `encode_expert_checkpoint`, `decode_expert_checkpoint`

### `src/model/expert_merge.rs` (456 lines)
> Pure weight-space fusion of top-half expert checkpoints.
- **Functions**: `fuse_expert_checkpoints`, `same_kind`, `grow_expert_checkpoint`, `zero_expert_checkpoint`, `compact_expert_checkpoint`

### `src/model/gated_experts.rs` (444 lines)
> Sparse Gated Expandable Expert Bank (Dynamic MoLoRA) — "Just a Gate".
- **Types**: `LowRankExpert`, `GatedExpertBank`
- **Functions**: `new`, `spawn_zero_init`, `truncate_slots`, `bump_revision`, `set_masked_slot`, `from_checkpoint_parts`, `set_additive`, `has_nonzero_output`, `expand_rank`, `freeze_existing_for_warmup`, `unfreeze_all`, `forward`, `load_balance_loss`, `routing_entropy`, `prune_dead_slots`

### `src/model/loader.rs` (706 lines)
> Pure zero-dependency `.safetensors`, `index.json`, and `config.json` parsers
- **Types**: `SafetensorsHeader`, `SafetensorsDType`, `SafetensorsTensorInfo`
- **Functions**: `elem_bytes`, `parse`, `num_elements`, `byte_len`, `parse_safetensors_header`, `bf16_to_f32`, `f32_to_bf16`, `f16_to_f32`, `decode_tensor_f32`, `decode_tensor_2d`, `decode_tensor_bf16_raw`, `parse_safetensors_tensors`, `parse_safetensors_index_json`, `parse_hf_config_json`

### `src/model/mod.rs` (8 lines)

### `src/model/modality.rs` (131 lines)
> Modality-agnostic input/output contracts (`dyn`-safe, zero-bloat foundation).
- **Types**: `TokenEmbedder`, `InputSegment`, `ModalityEncoder`, `OutputHead`, `TextLmHead`
- **Functions**: `new`, `seeded`, `hidden_size`, `embed_tokens`, `compose_inputs`, `new`

### `src/model/parts.rs` (424 lines)
> Composable transformer building blocks for SmolLM3-3B / Qwen3-1.7B.
- **Types**: `LayerKvCache`, `TransformerBlock`, `ThinkingCoreModel`
- **Functions**: `empty`, `seq_len`, `append`, `apply_rope_heads`, `new_seeded`, `forward`, `forward_with_kv`, `new_seeded`, `new_kv_caches`, `embed_token_ids`, `project_logits`, `forward_with_kv_caches`, `forward_bottom_half`, `forward_top_half_hidden`, `forward_hidden`, `forward_top_half`, `forward`, `spawn_expert_slot`

### `src/model/quant.rs` (357 lines)
> Pure-Rust Functional Core group-32 symmetric Q4_0 weight quantizer & CPU reference.
- **Types**: `Q4Matrix`, `Q4CacheHeader`, `Q4CacheDigest`
- **Functions**: `quantize_f32`, `quantize_bf16_bytes`, `concat_rows`, `byte_size`, `dequantize_f32`, `matvec_f32`, `matmul_f32`, `to_bytes`, `from_bytes`, `new`, `update`, `finish`

### `src/model/tokenizer.rs` (571 lines)
> Pure-Rust, zero-dependency ByteLevel BPE tokenizer for SmolLM3-3B / Llama-3 / Qwen3
- **Types**: `BpeTokenizer`
- **Functions**: `from_json`, `vocab_size`, `token_to_id`, `encode_ordinary`, `encode_smollm3_user_turn`, `encode`, `decode`, `decode_bytes`, `format_smollm3_chat`, `format_smollm3_multiturn_chat`, `smollm3_system_header`, `smollm3_user_turn`

### `src/shell/actions.rs` (45 lines)
> Imperative Shell contract for OS, Web Search, Browser, and Custom action plugins.
- **Types**: `ActionExecutor`, `DisabledExecutor`
- **Functions**: `execute_with_policy`

### `src/shell/daemon.rs` (453 lines)
> Hot-resident localhost (`127.0.0.1`) IPC daemon with strict safety bounds:
- **Types**: `DaemonGpuEvent`, `LocalDaemon`
- **Functions**: `bind_localhost`, `local_addr`, `serve_until_shutdown`, `serve_with_generate_hook`, `serve_with_event_hook`, `serve_with_writer_hook`, `send_command`, `send_command_with_timeout`, `hex_encode`, `send_stream_command`

### `src/shell/eval_runner.rs` (2294 lines)
> Sandboxed Rust code verifier and GPU held-out evaluation runner (Imperative Shell).
- **Types**: `EvalFailure`, `EvalOptions`, `EvalRunOutput`
- **Functions**: `run_command_with_timeout`, `verify_rust_code_sandboxed`, `verify_refactor_sandboxed`, `verify_test_author_sandboxed`, `verify_repo_patch_sandboxed`, `verify_long_doc_sandboxed`, `verify_schema_sandboxed`, `verify_polyglot_code_sandboxed`, `verify_mini_repo_sandboxed`, `save_eval_outcomes`, `load_eval_outcomes`, `append_eval_audit_log`, `run_gpu_eval`, `run_gpu_eval_on_loaded`

### `src/shell/expert_store.rs` (68 lines)
> Edge persistence for learned expert deltas (atomic write + `.bak` recovery).
- **Functions**: `save_expert_checkpoint`, `remove_expert_checkpoint`, `load_expert_checkpoint`

### `src/shell/gpu_lora_train.rs` (2106 lines)
> Multi-layer top-K GPU LoRA `(A, B)` trainer with frozen-prefix caching, analytical
- **Types**: `LoraTrainOptions`, `LoraTrainReport`, `SelfImproveCycleOptions`, `SelfImproveCycleReport`, `ContinuousImproveReport`, `AccuracySearchReport`
- **Functions**: `train_top_k_lora_pairs`, `train_final_layer_lora_token_sequences`, `train_final_layer_lora_traces`, `should_promote_speed`, `run_self_improve_cycle`, `run_accuracy_search`, `run_continuous_self_improve`

### `src/shell/gpu_train.rs` (485 lines)
> GPU verified-task micro-wave evaluator: teacher-forced NLL on procedural math
- **Types**: `GpuTaskTrainer`, `TrainingOptions`, `TrainingSummary`
- **Functions**: `new`, `with_task_seed`, `persist_path`, `slots`, `current_scale`, `ensure_baseline`, `checkpoint`, `persist`, `run_wave`, `to_wire`, `restore_experts`, `run_training_waves`

### `src/shell/io.rs` (27 lines)
> Edge filesystem adapters feeding pure bytes into the Functional Core.
- **Functions**: `read_safetensors_header_from_file`

### `src/shell/mod.rs` (15 lines)
> Imperative Shell: all filesystem, process, and IPC I/O lives strictly at the edges.

### `src/shell/model_loader.rs` (835 lines)
> Imperative Shell streaming safetensors model directory loader & inspector.
- **Types**: `ModelDirSummary`, `ShardIndex`, `GpuQuantMode`
- **Functions**: `open`, `tensor_count`, `shard_count`, `read_tensor_raw`, `read_tensor_1d_f32`, `read_tensor_2d_f32`, `load_config_from_dir`, `inspect_model_dir`, `load_tokenizer_from_dir`, `load_thinking_core_f32`, `load_gpu_resident_bf16`, `load_gpu_resident`

### `src/shell/self_play.rs` (1125 lines)
> Self-play verified trace collector (Imperative Shell): samples candidate solutions on the
- **Types**: `SelfPlayStats`, `SelfPlayOptions`
- **Functions**: `save_traces`, `load_traces`, `format_self_play_stats`, `collect_train_traces`

### `src/shell/store.rs` (104 lines)
> Crash-resilient atomic edge persistence (AIKit PRINCIPLE-013).
- **Functions**: `write_atomic_with_bak`, `read_with_bak_fallback`

### `src/shell/worktree.rs` (135 lines)
> Pre-warmed reusable sandbox workspace with <5ms tracked + untracked reset.
- **Types**: `ReusableSandbox`
- **Functions**: `new`, `root`, `apply_patch`, `track_created_file`, `reset`

### `src/types.rs` (196 lines)
> Frozen DTOs and configuration contracts for the pure-weight Thinking Core.
- **Types**: `ModelConfig`, `TaskKind`, `Task`, `PatchHunk`, `MultiFilePatch`, `Rollout`, `VerificationResult`, `PreferencePair`, `ExpertSlot`, `GateVerdict`, `WaveMetrics`
- **Functions**: `smollm3_3b`, `qwen3_1_7b`, `micro_test`, `uses_rope`, `kv_bytes_per_token`

### `src/verify/actions.rs` (271 lines)
> Pure Functional Core foundation for OS, Web Search, Browser, and Custom actions.
- **Types**: `BrowserOp`, `ActionRequest`, `ActionObservation`, `ActionPolicy`
- **Functions**: `deny_all`, `validate`, `validate_https_public_url`, `parse_action_tag`

### `src/verify/curriculum.rs` (77 lines)
> Self-curriculum ZPD frontier filter (20%-70%), structural AST/token dedup,
- **Types**: `CurriculumFilter`
- **Functions**: `is_in_zpd_frontier`, `structural_fingerprint`, `new`, `accept_candidate`

### `src/verify/json_value.rs` (266 lines)
> Minimal dependency-free JSON parser and path lookup for benchmark-v2 schema tasks.
- **Types**: `Json`
- **Functions**: `get_path`, `as_str`, `as_i64`, `as_array`, `parse`

### `src/verify/long_doc.rs` (112 lines)
> Long-document tasks for benchmark v2 (category long-doc).
- **Types**: `LongDocTask`
- **Functions**: `long_doc_tasks`, `long_doc_prompt`, `normalize`, `check_long_doc`

### `src/verify/math_logic.rs` (178 lines)
> Native Rust exact integer/rational math verifier, parametric procedural puzzle
- **Types**: `ProceduralPuzzle`
- **Functions**: `generate_procedural_puzzle`, `generate_perturbation_pair`, `procedural_reference_solution`, `verify_integer_answer`

### `src/verify/mini_repo.rs` (243 lines)
> Localized multi-file mini-repo bug-fix and fault-localization benchmarks
- **Types**: `MiniRepoKind`, `MiniRepoTask`
- **Functions**: `parse_file_patches`, `val_mini_repo_tasks`, `locked_test_mini_repo_tasks`, `mini_repo_tasks_for_split`

### `src/verify/mod.rs` (16 lines)

### `src/verify/nl_math.rs` (106 lines)
> Natural-language math generator for benchmark v2 (category nl-math).
- **Types**: `NlMathTask`
- **Functions**: `nl_math_task`, `nl_math_tasks`

### `src/verify/patcher.rs` (134 lines)
> Multi-file surgical `SEARCH/REPLACE` patch parser, verifier, and applier.
- **Functions**: `parse_multi_file_patch`, `apply_patch_in_memory`, `patch_diff_ratio`

### `src/verify/polyglot_code.rs` (923 lines)
> Pure-Rust verifiable polyglot (Python, C++20, structural HTML) coding benchmark tasks
- **Types**: `PolyglotLang`, `PolyglotTask`, `OwnedPolyglotTask`
- **Functions**: `as_str`, `fence_tags`, `extract_fenced_code`, `train_polyglot_tasks`, `val_polyglot_tasks`, `locked_test_polyglot_tasks`, `polyglot_tasks_for_split`, `train_polyglot_reference_solution`, `procedural_polyglot_train_tasks`

### `src/verify/refactor_tasks.rs` (135 lines)
> Multi-file refactor tasks for benchmark v2 (category refactor).
- **Types**: `RefactorTask`
- **Functions**: `refactor_tasks`, `prompt`, `extract_files`, `contains_word`

### `src/verify/repo_patch_tasks.rs` (285 lines)
> Repo-patch tasks for benchmark v2 (category repo-patch).
- **Types**: `RepoPatchTask`
- **Functions**: `heck_snapshot`, `bug_mutations`, `inject_bug`, `buggy_line`, `buggy_index`, `localization_distance`, `same_function`, `verify_localization`, `fixed_source_for`, `api_method`, `visible_test_source`, `hidden_test_source`, `repo_patch_tasks`, `prompt`

### `src/verify/repo_proc.rs` (212 lines)
> Procedural multi-file mini-repo tasks for the supplemental capability suite.
- **Types**: `OwnedMiniRepoTask`
- **Functions**: `into_static`, `procedural_repo_tasks`

### `src/verify/rust_code.rs` (927 lines)
> Pure-Rust verifiable micro-coding benchmark tasks and code-block extractor.
- **Types**: `RustCodeTask`, `OwnedRustCodeTask`
- **Functions**: `extract_rust_code`, `assemble_test_source`, `held_out_rust_tasks`, `locked_test_rust_tasks`, `train_rust_tasks`, `train_rust_reference_solution`, `rust_tasks_for_split`, `procedural_rust_train_tasks`

### `src/verify/schema_tasks.rs` (266 lines)
> Schema tasks for benchmark v2 (category schema).
- **Types**: `Rule`, `SchemaTask`
- **Functions**: `schema_tasks`, `prompt`, `check_rule`

### `src/verify/test_author.rs` (199 lines)
> Test-authoring tasks for benchmark v2 (category test-author).
- **Types**: `TestAuthorTask`
- **Functions**: `prompt`, `first_test_module`, `scope_test_module`, `test_author_tasks`

### `src/verify/unified_diff.rs` (349 lines)
> Strict unified-diff parsing and application for repo-patch tasks.
- **Types**: `FileDiff`, `Hunk`
- **Functions**: `extract_diff_text`, `parse_unified_diff`, `extract_old_line`, `parse_line_pair`, `apply_unified_diff`
