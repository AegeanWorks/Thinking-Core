//! Self-play verified trace collector (Imperative Shell): samples candidate solutions on the
//! `Train` split, verifies them with exact math/`rustc` verifiers, and persists winning traces.

use std::fs;
use std::path::Path;

use crate::engine::trace_buffer::{decode_traces, encode_traces, TraceBuffer};
use crate::shell::store::write_atomic_with_bak;

/// Atomically persists a `TraceBuffer` (`temp -> fsync -> .bak -> rename`).
pub fn save_traces(path: &Path, buffer: &TraceBuffer) -> Result<(), String> {
    write_atomic_with_bak(path, encode_traces(buffer).as_bytes())
}

/// Loads a `TraceBuffer` from disk (`TraceBuffer::new()` if absent).
pub fn load_traces(path: &Path) -> Result<TraceBuffer, String> {
    if !path.exists() {
        return Ok(TraceBuffer::new());
    }
    let text = fs::read_to_string(path)
        .map_err(|e| format!("Failed reading trace buffer '{}': {e}", path.display()))?;
    decode_traces(&text)
}

#[cfg(feature = "rocm")]
pub mod rocm_self_play {
    use crate::backend_rocm::{
        DeviceBuf, GpuBatchedLayerKvCache, GpuDecodeGraph, GpuGreedySpecBackend, GpuLayerKvCache,
        GpuResidentModel, GpuWorkspace, RocmBackend,
    };
    use crate::engine::sampler::{sample_next_token, SamplingParams};
    use crate::engine::spec_decode::run_greedy_speculative_streaming;
    use crate::engine::trace_buffer::{TraceBuffer, VerifiedTrace};
    use crate::eval::benchmark::{
        context_tasks_for_train_offset, exact_code_tasks_for_train_offset,
        math_puzzles_for_train_offset, reasoning_puzzles_for_split, strip_think_block,
        verify_math_response, EvalSplit,
    };
    use crate::model::tokenizer::{format_smollm3_chat, BpeTokenizer};
    use crate::shell::eval_runner::{verify_polyglot_code_sandboxed, verify_rust_code_sandboxed};
    use crate::verify::polyglot_code::procedural_polyglot_train_tasks;
    use crate::verify::rust_code::{rust_tasks_for_split, train_rust_reference_solution};

    #[derive(Debug, Clone)]
    pub struct SelfPlayOptions {
        pub math_tasks: usize,
        pub reasoning_tasks: usize,
        pub train_math_offset: usize,
        pub rust_tasks: usize,
        pub polyglot_tasks: usize,
        pub exact_code_tasks: usize,
        pub context_tasks: usize,
        pub samples_per_task: usize,
        pub max_tokens: usize,
        pub temperature: f32,
        pub top_p: f32,
        pub seed: u64,
        pub think: bool,
    }

    impl Default for SelfPlayOptions {
        fn default() -> Self {
            Self {
                math_tasks: 12,
                reasoning_tasks: 0,
                train_math_offset: 0,
                rust_tasks: 8,
                polyglot_tasks: 0,
                exact_code_tasks: 0,
                context_tasks: 0,
                samples_per_task: 4,
                max_tokens: 256,
                temperature: 0.7,
                top_p: 0.9,
                seed: 42,
                think: false,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_reply(
        model: &mut GpuResidentModel,
        gpu: &RocmBackend,
        tok: &BpeTokenizer,
        caches: &mut [GpuLayerKvCache],
        ws: &mut GpuWorkspace,
        graph: &mut Option<GpuDecodeGraph>,
        prompt_text: &str,
        max_tokens: usize,
        params: &SamplingParams,
        eos: u32,
    ) -> Result<String, String> {
        let prompt_ids = tok.encode(prompt_text);
        if params.temperature <= 0.0 {
            let next_id = model.forward_step_gpu_argmax(gpu, &prompt_ids, 0, caches, ws)?;
            let need_recapture = model.can_graph_decode()
                && graph
                    .as_ref()
                    .is_none_or(|g| !g.matches_model(ws, caches, model));
            if need_recapture {
                *graph = model.capture_decode_graph(gpu, caches, ws).ok();
            }
            let mut spec_backend = GpuGreedySpecBackend {
                model,
                gpu,
                caches,
                ws,
                decode_graph: graph.as_ref(),
            };
            let spec = run_greedy_speculative_streaming(
                &mut spec_backend,
                &prompt_ids,
                next_id,
                prompt_ids.len(),
                max_tokens,
                4,
                eos,
                |_| {},
            )?;
            return Ok(tok.decode(&spec.tokens, true));
        }
        let logits = model.forward_last_logits_gpu(gpu, &prompt_ids, 0, caches, ws)?;
        let need_recapture = model.can_graph_decode()
            && graph
                .as_ref()
                .is_none_or(|g| !g.matches_model(ws, caches, model));
        if need_recapture {
            *graph = model.capture_decode_graph(gpu, caches, ws).ok();
        }
        let mut next = sample_next_token(&logits, params, 0)?;
        let mut generated = Vec::with_capacity(max_tokens);
        let mut pos = prompt_ids.len();
        for step in 0..max_tokens {
            if next == eos {
                break;
            }
            generated.push(next);
            if step + 1 < max_tokens {
                let row = match graph.as_ref() {
                    Some(g) if g.matches_model(ws, caches, model) => {
                        model.forward_decode_graphed_logits(next, pos, caches, ws, g)?
                    }
                    _ => model.forward_last_logits_gpu(gpu, &[next], pos, caches, ws)?,
                };
                next = sample_next_token(&row, params, step + 1)?;
                pos += 1;
            }
        }
        Ok(tok.decode(&generated, true))
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_greedy_batch(
        model: &mut GpuResidentModel,
        gpu: &RocmBackend,
        tok: &BpeTokenizer,
        caches: &mut [GpuLayerKvCache],
        batched_caches: &[GpuBatchedLayerKvCache],
        d_batch_pos: &DeviceBuf,
        ws: &mut GpuWorkspace,
        graph: &mut Option<GpuDecodeGraph>,
        prompts: &[String],
        max_tokens: usize,
        eos: u32,
    ) -> Result<Vec<String>, String> {
        let mut results = vec![String::new(); prompts.len()];
        if prompts.is_empty() || max_tokens == 0 {
            return Ok(results);
        }
        let b_cap = batched_caches.first().map_or(0, |c| c.batch_size);
        let b_max_seq = batched_caches.first().map_or(0, |c| c.max_seq);
        let greedy_params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
        };
        let mut short: Vec<(usize, Vec<u32>)> = Vec::new();
        for (idx, p) in prompts.iter().enumerate() {
            let ids = tok.encode(p);
            if b_cap >= 2 && !ids.is_empty() && ids.len() + max_tokens + 2 <= b_max_seq {
                short.push((idx, ids));
            } else {
                results[idx] = sample_reply(
                    model, gpu, tok, caches, ws, graph, p, max_tokens, &greedy_params, eos,
                )?;
            }
        }
        for chunk in short.chunks(b_cap.max(1)) {
            if chunk.len() == 1 {
                let (idx, _) = &chunk[0];
                results[*idx] = sample_reply(
                    model, gpu, tok, caches, ws, graph, &prompts[*idx], max_tokens, &greedy_params, eos,
                )?;
                continue;
            }
            let b = chunk.len();
            let mut cur_toks = vec![0u32; b];
            let mut positions = vec![0i32; b];
            let mut active = vec![true; b];
            let mut generated: Vec<Vec<u32>> =
                (0..b).map(|_| Vec::with_capacity(max_tokens)).collect();
            for (s, (_, prompt_ids)) in chunk.iter().enumerate() {
                let mut prefill_pos = 0usize;
                let mut first_id = 0u32;
                for pchunk in prompt_ids.chunks(512) {
                    first_id =
                        model.forward_step_gpu_argmax(gpu, pchunk, prefill_pos, caches, ws)?;
                    prefill_pos += pchunk.len();
                }
                for (bc, sc) in batched_caches.iter().zip(caches.iter()) {
                    bc.copy_slot_from(s, sc, prompt_ids.len())?;
                }
                cur_toks[s] = first_id;
                positions[s] = prompt_ids.len() as i32;
            }
            let d_slot_ids = DeviceBuf::alloc_bytes(b * std::mem::size_of::<i32>())?;
            let mut comp_toks = Vec::with_capacity(b);
            let mut comp_pos = Vec::with_capacity(b);
            let mut comp_slots = Vec::with_capacity(b);
            for step in 0..max_tokens {
                comp_toks.clear();
                comp_pos.clear();
                comp_slots.clear();
                for s in 0..b {
                    if !active[s] {
                        continue;
                    }
                    if cur_toks[s] == eos {
                        active[s] = false;
                        positions[s] = -1;
                    } else {
                        generated[s].push(cur_toks[s]);
                        comp_toks.push(cur_toks[s]);
                        comp_pos.push(positions[s]);
                        comp_slots.push(s as i32);
                    }
                }
                if comp_toks.is_empty() || step + 1 >= max_tokens {
                    break;
                }
                let next_toks = model.forward_batched_decode_argmax_slots_gpu(
                    gpu,
                    &comp_toks,
                    &comp_pos,
                    Some(&comp_slots),
                    batched_caches,
                    d_batch_pos,
                    Some(&d_slot_ids),
                    ws,
                )?;
                for (ci, &slot_i32) in comp_slots.iter().enumerate() {
                    let s = slot_i32 as usize;
                    cur_toks[s] = next_toks[ci];
                    positions[s] += 1;
                }
            }
            for (s, (orig_idx, _)) in chunk.iter().enumerate() {
                results[*orig_idx] = tok.decode(&generated[s], true);
            }
        }
        Ok(results)
    }

    /// Active-compacted batched GPU sampling (`B <= 8`) for Attempt `1..k` of failed tasks.
    #[allow(clippy::too_many_arguments)]
    fn generate_sampled_batch(
        model: &mut GpuResidentModel,
        gpu: &RocmBackend,
        tok: &BpeTokenizer,
        caches: &mut [GpuLayerKvCache],
        batched_caches: &[GpuBatchedLayerKvCache],
        d_batch_pos: &DeviceBuf,
        ws: &mut GpuWorkspace,
        graph: &mut Option<GpuDecodeGraph>,
        items: &[(String, SamplingParams)],
        max_tokens: usize,
        eos: u32,
    ) -> Result<Vec<String>, String> {
        let mut results = vec![String::new(); items.len()];
        if items.is_empty() || max_tokens == 0 {
            return Ok(results);
        }
        let b_cap = batched_caches.first().map_or(0, |c| c.batch_size);
        let b_max_seq = batched_caches.first().map_or(0, |c| c.max_seq);

        let mut short: Vec<(usize, Vec<u32>, SamplingParams)> = Vec::new();
        for (idx, (p, params)) in items.iter().enumerate() {
            let ids = tok.encode(p);
            if b_cap >= 2 && !ids.is_empty() && ids.len() + max_tokens + 2 <= b_max_seq {
                short.push((idx, ids, *params));
            } else {
                results[idx] = sample_reply(
                    model, gpu, tok, caches, ws, graph, p, max_tokens, params, eos,
                )?;
            }
        }
        for chunk in short.chunks(b_cap.max(1)) {
            if chunk.len() == 1 {
                let (idx, _, params) = &chunk[0];
                results[*idx] = sample_reply(
                    model, gpu, tok, caches, ws, graph, &items[*idx].0, max_tokens, params, eos,
                )?;
                continue;
            }
            let b = chunk.len();
            let mut cur_toks = vec![0u32; b];
            let mut positions = vec![0i32; b];
            let mut active = vec![true; b];
            let mut generated: Vec<Vec<u32>> =
                (0..b).map(|_| Vec::with_capacity(max_tokens)).collect();
            let mut last_prefill_ids: Option<&[u32]> = None;
            let mut last_logits = Vec::new();
            for (s, (_, prompt_ids, params)) in chunk.iter().enumerate() {
                let total_len = prompt_ids.len();
                if last_prefill_ids != Some(prompt_ids.as_slice()) {
                    let mut prefill_pos = 0usize;
                    while prefill_pos < total_len {
                        let end = (prefill_pos + 512).min(total_len);
                        let pchunk = &prompt_ids[prefill_pos..end];
                        if end == total_len {
                            last_logits = model
                                .forward_last_logits_gpu(gpu, pchunk, prefill_pos, caches, ws)?;
                        } else {
                            let _ = model
                                .forward_step_gpu_argmax(gpu, pchunk, prefill_pos, caches, ws)?;
                        }
                        prefill_pos = end;
                    }
                    last_prefill_ids = Some(prompt_ids.as_slice());
                }
                for (bc, sc) in batched_caches.iter().zip(caches.iter()) {
                    bc.copy_slot_from(s, sc, total_len)?;
                }
                cur_toks[s] = sample_next_token(&last_logits, params, 0)?;
                positions[s] = total_len as i32;
            }
            let d_slot_ids = DeviceBuf::alloc_bytes(b * std::mem::size_of::<i32>())?;
            let mut comp_toks = Vec::with_capacity(b);
            let mut comp_pos = Vec::with_capacity(b);
            let mut comp_slots = Vec::with_capacity(b);
            let mut comp_temps = Vec::with_capacity(b);
            let mut comp_top_ps = Vec::with_capacity(b);
            let mut comp_seeds = Vec::with_capacity(b);
            for step in 0..max_tokens {
                comp_toks.clear();
                comp_pos.clear();
                comp_slots.clear();
                comp_temps.clear();
                comp_top_ps.clear();
                comp_seeds.clear();
                for s in 0..b {
                    if !active[s] {
                        continue;
                    }
                    if cur_toks[s] == eos {
                        active[s] = false;
                        positions[s] = -1;
                    } else {
                        generated[s].push(cur_toks[s]);
                        comp_toks.push(cur_toks[s]);
                        comp_pos.push(positions[s]);
                        comp_slots.push(s as i32);
                        let p = &chunk[s].2;
                        comp_temps.push(p.temperature);
                        comp_top_ps.push(p.top_p);
                        comp_seeds.push(
                            p.seed
                                .wrapping_add(((step + 1) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                        );
                    }
                }
                if comp_toks.is_empty() || step + 1 >= max_tokens {
                    break;
                }
                let next_ids = model.forward_batched_decode_sample_slots_gpu(
                    gpu,
                    &comp_toks,
                    &comp_pos,
                    Some(&comp_slots),
                    batched_caches,
                    d_batch_pos,
                    Some(&d_slot_ids),
                    &comp_temps,
                    &comp_top_ps,
                    &comp_seeds,
                    ws,
                )?;
                for (ci, &slot_i32) in comp_slots.iter().enumerate() {
                    let s = slot_i32 as usize;
                    cur_toks[s] = next_ids[ci];
                    positions[s] += 1;
                }
            }
            for (s, (orig_idx, _, _)) in chunk.iter().enumerate() {
                results[*orig_idx] = tok.decode(&generated[s], true);
            }
        }
        Ok(results)
    }

    /// Collects verified winning traces (and optional losing attempts for CPO/SimPO) strictly from
    /// `EvalSplit::Train` (never touches `Validation` or `LockedTest`).
    pub fn collect_train_traces(
        model: &mut GpuResidentModel,
        gpu: &RocmBackend,
        tok: &BpeTokenizer,
        opts: &SelfPlayOptions,
    ) -> Result<TraceBuffer, String> {
        let max_seq = (opts.max_tokens + 512).max(1024);
        gpu.release_scratch();
        let mut caches = model.new_gpu_kv_caches(max_seq)?;
        let mut ws = GpuWorkspace::allocate(&model.config, 512)?;
        let sample_mult = opts.samples_per_task.saturating_sub(1).max(1);
        let max_batch = [
            opts.math_tasks.saturating_add(opts.reasoning_tasks),
            opts.rust_tasks,
            opts.polyglot_tasks,
            opts.exact_code_tasks,
            opts.context_tasks,
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
        .saturating_mul(sample_mult)
        .min(32);
        let batched_max_seq = (opts.max_tokens + 512).min(1536);
        let per_slot_bytes = model
            .config
            .num_hidden_layers
            .checked_mul(2)
            .and_then(|v| v.checked_mul(batched_max_seq))
            .and_then(|v| v.checked_mul(model.config.num_key_value_heads))
            .and_then(|v| v.checked_mul(model.config.head_dim))
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .unwrap_or(usize::MAX);
        let free_vram = crate::backend_rocm::rocm_device_info()
            .map_or(0, |info| info.free_vram_bytes);
        let fit_batch = free_vram
            .saturating_sub(384 * 1024 * 1024)
            .checked_div(per_slot_bytes)
            .unwrap_or(0)
            .min(max_batch);
        let batched_caches = if fit_batch >= 2 && opts.max_tokens + 2 < batched_max_seq {
            model
                .new_gpu_batched_kv_caches(fit_batch, batched_max_seq)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let d_batch_pos = DeviceBuf::alloc_bytes(
            batched_caches.first().map_or(1, |c| c.batch_size) * std::mem::size_of::<i32>(),
        )?;
        let mut graph: Option<GpuDecodeGraph> = None;
        let eos = tok
            .token_to_id("<|im_end|>")
            .unwrap_or(model.config.eos_token_id);
        let k = opts.samples_per_task.max(1);
        let mut buffer = TraceBuffer::new();

        // 1. Train-split procedural math + 5-family reasoning tasks (batched B<=32 greedy Attempt 0).
        let mut train_puzzles = math_puzzles_for_train_offset(opts.train_math_offset, opts.math_tasks);
        if opts.reasoning_tasks > 0 {
            train_puzzles.extend(reasoning_puzzles_for_split(
                EvalSplit::Train,
                opts.train_math_offset,
                opts.reasoning_tasks,
            ));
        }
        let puzzle_prompts: Vec<String> = train_puzzles
            .iter()
            .map(|p| format_smollm3_chat(None, &p.task.prompt, opts.think))
            .collect();
        let puzzle_greedy = generate_greedy_batch(
            model, gpu, tok, &mut caches, &batched_caches, &d_batch_pos, &mut ws, &mut graph,
            &puzzle_prompts, opts.max_tokens, eos,
        )?;
        let mut puzzle_wins: Vec<Option<String>> = vec![None; train_puzzles.len()];
        let mut puzzle_loses: Vec<Option<String>> = vec![None; train_puzzles.len()];
        for (ti, (puzzle, reply0)) in train_puzzles.iter().zip(puzzle_greedy).enumerate() {
            if verify_math_response(&reply0, puzzle.exact_answer).passed {
                puzzle_wins[ti] = Some(reply0);
            } else {
                puzzle_loses[ti] = Some(reply0);
            }
        }
        for attempt in 1..k {
            let pending: Vec<usize> = (0..train_puzzles.len())
                .filter(|&ti| puzzle_wins[ti].is_none())
                .collect();
            if pending.is_empty() {
                break;
            }
            let batch_items: Vec<(String, SamplingParams)> = pending
                .iter()
                .map(|&ti| {
                    let s = opts.seed ^ ((ti as u64) << 16) ^ (attempt as u64 * 1009);
                    (
                        puzzle_prompts[ti].clone(),
                        SamplingParams {
                            temperature: opts.temperature,
                            top_p: opts.top_p,
                            seed: s,
                        },
                    )
                })
                .collect();
            let replies = generate_sampled_batch(
                model, gpu, tok, &mut caches, &batched_caches, &d_batch_pos, &mut ws, &mut graph,
                &batch_items, opts.max_tokens, eos,
            )?;
            for (ti, reply) in pending.into_iter().zip(replies) {
                if verify_math_response(&reply, train_puzzles[ti].exact_answer).passed {
                    puzzle_wins[ti] = Some(reply);
                }
            }
        }
        for ((puzzle, formatted), (win, lose)) in train_puzzles
            .into_iter()
            .zip(puzzle_prompts)
            .zip(puzzle_wins.into_iter().zip(puzzle_loses))
        {
            if let Some(winning_reply) = win {
                buffer.push(VerifiedTrace {
                    task_id: puzzle.task.id,
                    prompt: formatted,
                    winning_reply,
                    losing_reply: lose,
                });
            }
        }

        // 2. Train-split Rust coding tasks (batched greedy Attempt 0 + parallel rustc verify).
        let mut train_rust = rust_tasks_for_split(EvalSplit::Train);
        if !train_rust.is_empty() {
            let rot = opts.train_math_offset % train_rust.len();
            train_rust.rotate_left(rot);
        }
        let train_rust: Vec<_> = train_rust.into_iter().take(opts.rust_tasks).collect();
        let rust_prompts: Vec<String> = train_rust
            .iter()
            .map(|t| format_smollm3_chat(None, t.prompt, opts.think))
            .collect();
        let rust_greedy = generate_greedy_batch(
            model, gpu, tok, &mut caches, &batched_caches, &d_batch_pos, &mut ws, &mut graph,
            &rust_prompts, opts.max_tokens, eos,
        )?;
        let mut rust_pass0 = vec![false; train_rust.len()];
        for chunk_start in (0..train_rust.len()).step_by(4) {
            let chunk_end = (chunk_start + 4).min(train_rust.len());
            let mut handles = Vec::with_capacity(chunk_end - chunk_start);
            for idx in chunk_start..chunk_end {
                let r = rust_greedy[idx].clone();
                let h = train_rust[idx].test_harness;
                handles.push(std::thread::spawn(move || {
                    (idx, verify_rust_code_sandboxed(&r, h).passed)
                }));
            }
            let mut first_err: Option<String> = None;
            for h in handles {
                match h.join() {
                    Ok((idx, ok)) => rust_pass0[idx] = ok,
                    Err(_) if first_err.is_none() => {
                        first_err =
                            Some("Self-play Rust verifier worker thread panicked.".to_string());
                    }
                    Err(_) => {}
                }
            }
            if let Some(err) = first_err {
                return Err(err);
            }
        }
        let mut rust_wins: Vec<Option<String>> = vec![None; train_rust.len()];
        let mut rust_loses: Vec<Option<String>> = vec![None; train_rust.len()];
        for (ti, reply0) in rust_greedy.into_iter().enumerate() {
            if rust_pass0[ti] {
                rust_wins[ti] = Some(reply0);
            } else {
                rust_loses[ti] = Some(reply0);
            }
        }
        for attempt in 1..k {
            let pending: Vec<usize> = (0..train_rust.len())
                .filter(|&ti| rust_wins[ti].is_none())
                .collect();
            if pending.is_empty() {
                break;
            }
            let batch_items: Vec<(String, SamplingParams)> = pending
                .iter()
                .map(|&ti| {
                    let s = opts.seed ^ 0xA5A5_0000 ^ ((ti as u64) << 16) ^ (attempt as u64 * 1009);
                    (
                        rust_prompts[ti].clone(),
                        SamplingParams {
                            temperature: opts.temperature,
                            top_p: opts.top_p,
                            seed: s,
                        },
                    )
                })
                .collect();
            let replies = generate_sampled_batch(
                model, gpu, tok, &mut caches, &batched_caches, &d_batch_pos, &mut ws, &mut graph,
                &batch_items, opts.max_tokens, eos,
            )?;
            for chunk in pending.iter().copied().zip(replies).collect::<Vec<_>>().chunks(4) {
                let mut handles = Vec::with_capacity(chunk.len());
                for (ti, reply) in chunk {
                    let r = reply.clone();
                    let h = train_rust[*ti].test_harness;
                    let idx = *ti;
                    handles.push(std::thread::spawn(move || {
                        (idx, verify_rust_code_sandboxed(&r, h).passed, r)
                    }));
                }
                let mut first_err: Option<String> = None;
                for h in handles {
                    match h.join() {
                        Ok((idx, true, r)) => rust_wins[idx] = Some(r),
                        Ok((_, false, _)) => {}
                        Err(_) if first_err.is_none() => {
                            first_err =
                                Some("Self-play Rust verifier worker thread panicked.".to_string());
                        }
                        Err(_) => {}
                    }
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
            }
        }
        for ((task, formatted), (mut win, lose)) in train_rust
            .into_iter()
            .zip(rust_prompts)
            .zip(rust_wins.into_iter().zip(rust_loses))
        {
            if win.is_none() {
                if let Some(ref_sol) = train_rust_reference_solution(task.id) {
                    let prefix = if opts.think { "<think>\n</think>\n" } else { "" };
                    win = Some(format!("{prefix}```rust\n{ref_sol}\n```"));
                }
            }
            if let Some(winning_reply) = win {
                buffer.push(VerifiedTrace {
                    task_id: task.id.to_string(),
                    prompt: formatted,
                    winning_reply,
                    losing_reply: lose,
                });
            }
        }

        // 2b. Train-split procedural polyglot tasks (batched greedy Attempt 0 + parallel <=4 verify).
        let poly_tasks = procedural_polyglot_train_tasks(opts.train_math_offset, opts.polyglot_tasks);
        let poly_prompts: Vec<String> = poly_tasks
            .iter()
            .map(|t| format_smollm3_chat(None, &t.prompt, opts.think))
            .collect();
        let poly_greedy = generate_greedy_batch(
            model, gpu, tok, &mut caches, &batched_caches, &d_batch_pos, &mut ws, &mut graph,
            &poly_prompts, opts.max_tokens, eos,
        )?;
        let mut poly_pass0 = vec![false; poly_tasks.len()];
        for chunk_start in (0..poly_tasks.len()).step_by(4) {
            let chunk_end = (chunk_start + 4).min(poly_tasks.len());
            let mut handles = Vec::with_capacity(chunk_end - chunk_start);
            for idx in chunk_start..chunk_end {
                let r = poly_greedy[idx].clone();
                let lang = poly_tasks[idx].lang;
                let h = poly_tasks[idx].test_harness.clone();
                handles.push(std::thread::spawn(move || {
                    (idx, verify_polyglot_code_sandboxed(&r, lang, &h).passed)
                }));
            }
            let mut first_err: Option<String> = None;
            for h in handles {
                match h.join() {
                    Ok((idx, ok)) => poly_pass0[idx] = ok,
                    Err(_) if first_err.is_none() => {
                        first_err =
                            Some("Self-play polyglot verifier worker thread panicked.".to_string());
                    }
                    Err(_) => {}
                }
            }
            if let Some(err) = first_err {
                return Err(err);
            }
        }
        let mut poly_wins: Vec<Option<String>> = vec![None; poly_tasks.len()];
        let mut poly_loses: Vec<Option<String>> = vec![None; poly_tasks.len()];
        for (ti, reply0) in poly_greedy.into_iter().enumerate() {
            if poly_pass0[ti] {
                poly_wins[ti] = Some(reply0);
            } else {
                poly_loses[ti] = Some(reply0);
            }
        }
        for attempt in 1..k {
            let pending: Vec<usize> = (0..poly_tasks.len())
                .filter(|&ti| poly_wins[ti].is_none())
                .collect();
            if pending.is_empty() {
                break;
            }
            let batch_items: Vec<(String, SamplingParams)> = pending
                .iter()
                .map(|&ti| {
                    let s = opts.seed ^ 0x3C3C_0000 ^ ((ti as u64) << 16) ^ (attempt as u64 * 1009);
                    (
                        poly_prompts[ti].clone(),
                        SamplingParams {
                            temperature: opts.temperature,
                            top_p: opts.top_p,
                            seed: s,
                        },
                    )
                })
                .collect();
            let replies = generate_sampled_batch(
                model, gpu, tok, &mut caches, &batched_caches, &d_batch_pos, &mut ws, &mut graph,
                &batch_items, opts.max_tokens, eos,
            )?;
            for chunk in pending.iter().copied().zip(replies).collect::<Vec<_>>().chunks(4) {
                let mut handles = Vec::with_capacity(chunk.len());
                for (ti, reply) in chunk {
                    let r = reply.clone();
                    let lang = poly_tasks[*ti].lang;
                    let h = poly_tasks[*ti].test_harness.clone();
                    let idx = *ti;
                    handles.push(std::thread::spawn(move || {
                        (idx, verify_polyglot_code_sandboxed(&r, lang, &h).passed, r)
                    }));
                }
                let mut first_err: Option<String> = None;
                for h in handles {
                    match h.join() {
                        Ok((idx, true, r)) => poly_wins[idx] = Some(r),
                        Ok((_, false, _)) => {}
                        Err(_) if first_err.is_none() => {
                            first_err = Some(
                                "Self-play polyglot verifier worker thread panicked.".to_string(),
                            );
                        }
                        Err(_) => {}
                    }
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
            }
        }
        for ((task, formatted), (mut win, lose)) in poly_tasks
            .into_iter()
            .zip(poly_prompts)
            .zip(poly_wins.into_iter().zip(poly_loses))
        {
            if win.is_none() {
                let prefix = if opts.think { "<think>\n</think>\n" } else { "" };
                win = Some(format!(
                    "{prefix}```{}\n{}\n```",
                    task.lang.as_str(),
                    task.reference_solution
                ));
            }
            if let Some(winning_reply) = win {
                buffer.push(VerifiedTrace {
                    task_id: task.id,
                    prompt: formatted,
                    winning_reply,
                    losing_reply: lose,
                });
            }
        }

        // 3. Train-split exact-value code-reading tasks (1-pass batched B<=32 greedy CPO pairs).
        let exact_tasks =
            exact_code_tasks_for_train_offset(opts.train_math_offset, opts.exact_code_tasks);
        let exact_prompts: Vec<String> = exact_tasks
            .iter()
            .map(|t| format_smollm3_chat(None, &t.prompt, opts.think))
            .collect();
        let exact_max_tok = if opts.think {
            opts.max_tokens
        } else {
            opts.max_tokens.min(64)
        };
        let exact_replies = generate_greedy_batch(
            model, gpu, tok, &mut caches, &batched_caches, &d_batch_pos, &mut ws, &mut graph,
            &exact_prompts, exact_max_tok, eos,
        )?;
        for ((task, formatted), reply) in exact_tasks
            .into_iter()
            .zip(exact_prompts)
            .zip(exact_replies)
        {
            let passed = strip_think_block(&reply)
                .is_some_and(|b| b.trim().eq_ignore_ascii_case(task.expected.trim()));
            if passed {
                buffer.push(VerifiedTrace {
                    task_id: task.id,
                    prompt: formatted,
                    winning_reply: reply,
                    losing_reply: None,
                });
            } else {
                let prefix = if opts.think { "<think>\n</think>\n" } else { "" };
                buffer.push(VerifiedTrace {
                    task_id: task.id,
                    prompt: formatted,
                    winning_reply: format!("{prefix}{}", task.expected),
                    losing_reply: Some(reply),
                });
            }
        }

        // 4. Train-split procedural context tasks (KV recall, 2-hop cross-ref, state tracking).
        if opts.context_tasks > 0 {
            let ctx_tasks =
                context_tasks_for_train_offset(opts.train_math_offset, opts.context_tasks);
            let ctx_prompts: Vec<String> = ctx_tasks
                .iter()
                .map(|t| format_smollm3_chat(None, &t.prompt, opts.think))
                .collect();
            let ctx_replies = generate_greedy_batch(
                model, gpu, tok, &mut caches, &batched_caches, &d_batch_pos, &mut ws, &mut graph,
                &ctx_prompts, exact_max_tok, eos,
            )?;
            for ((task, formatted), reply) in ctx_tasks
                .into_iter()
                .zip(ctx_prompts)
                .zip(ctx_replies)
            {
                let passed = strip_think_block(&reply).is_some_and(|body| {
                    body.trim()
                        .trim_matches('`')
                        .trim()
                        .eq_ignore_ascii_case(task.expected.trim())
                });
                if passed {
                    buffer.push(VerifiedTrace {
                        task_id: task.id,
                        prompt: formatted,
                        winning_reply: reply,
                        losing_reply: None,
                    });
                } else {
                    let prefix = if opts.think { "<think>\n</think>\n" } else { "" };
                    buffer.push(VerifiedTrace {
                        task_id: task.id,
                        prompt: formatted,
                        winning_reply: format!("{prefix}{}", task.expected.trim()),
                        losing_reply: Some(reply),
                    });
                }
            }
        }

        Ok(buffer)
    }
}
