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
        GpuDecodeGraph, GpuGreedySpecBackend, GpuLayerKvCache, GpuResidentModel, GpuWorkspace,
        RocmBackend,
    };
    use crate::engine::sampler::{sample_next_token, SamplingParams};
    use crate::engine::spec_decode::run_greedy_speculative_streaming;
    use crate::engine::trace_buffer::{TraceBuffer, VerifiedTrace};
    use crate::eval::benchmark::{
        exact_code_tasks_for_train_offset, math_puzzles_for_train_offset,
        reasoning_puzzles_for_split, strip_think_block, verify_math_response, EvalSplit,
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

    /// Collects verified winning traces (and optional losing attempts for CPO/SimPO) strictly from
    /// `EvalSplit::Train` (never touches `Validation` or `LockedTest`).
    pub fn collect_train_traces(
        model: &mut GpuResidentModel,
        gpu: &RocmBackend,
        tok: &BpeTokenizer,
        opts: &SelfPlayOptions,
    ) -> Result<TraceBuffer, String> {
        let max_seq = (opts.max_tokens + 512).max(1024);
        let mut caches = model.new_gpu_kv_caches(max_seq)?;
        let mut ws = GpuWorkspace::allocate(&model.config, 512)?;
        let mut graph: Option<GpuDecodeGraph> = None;
        let eos = tok
            .token_to_id("<|im_end|>")
            .unwrap_or(model.config.eos_token_id);
        let k = opts.samples_per_task.max(1);
        let mut buffer = TraceBuffer::new();

        // 1. Train-split procedural math + 5-family reasoning tasks (strictly inside Train band).
        let mut train_puzzles = math_puzzles_for_train_offset(opts.train_math_offset, opts.math_tasks);
        if opts.reasoning_tasks > 0 {
            train_puzzles.extend(reasoning_puzzles_for_split(
                EvalSplit::Train,
                opts.train_math_offset,
                opts.reasoning_tasks,
            ));
        }
        for (ti, puzzle) in train_puzzles.into_iter().enumerate() {
            let formatted = format_smollm3_chat(None, &puzzle.task.prompt, opts.think);
            let mut win: Option<String> = None;
            let mut lose: Option<String> = None;
            for attempt in 0..k {
                let s = opts.seed ^ ((ti as u64) << 16) ^ (attempt as u64 * 1009);
                let params = if attempt == 0 {
                    SamplingParams {
                        temperature: 0.0,
                        top_p: 1.0,
                        seed: s,
                    }
                } else {
                    SamplingParams {
                        temperature: opts.temperature,
                        top_p: opts.top_p,
                        seed: s,
                    }
                };
                let reply = sample_reply(
                    model, gpu, tok, &mut caches, &mut ws, &mut graph, &formatted, opts.max_tokens, &params, eos,
                )?;
                if verify_math_response(&reply, puzzle.exact_answer).passed {
                    win = Some(reply);
                    break;
                } else if lose.is_none() {
                    lose = Some(reply);
                }
            }
            if let Some(winning_reply) = win {
                buffer.push(VerifiedTrace {
                    task_id: puzzle.task.id,
                    prompt: formatted,
                    winning_reply,
                    losing_reply: lose,
                });
            }
        }

        // 2. Train-split Rust coding tasks (rotated by offset across cycles).
        let mut train_rust = rust_tasks_for_split(EvalSplit::Train);
        if !train_rust.is_empty() {
            let rot = opts.train_math_offset % train_rust.len();
            train_rust.rotate_left(rot);
        }
        for (ti, task) in train_rust.into_iter().take(opts.rust_tasks).enumerate() {
            let formatted = format_smollm3_chat(None, task.prompt, opts.think);
            let mut win: Option<String> = None;
            let mut lose: Option<String> = None;
            for attempt in 0..k {
                let s = opts.seed ^ 0xA5A5_0000 ^ ((ti as u64) << 16) ^ (attempt as u64 * 1009);
                let params = if attempt == 0 {
                    SamplingParams {
                        temperature: 0.0,
                        top_p: 1.0,
                        seed: s,
                    }
                } else {
                    SamplingParams {
                        temperature: opts.temperature,
                        top_p: opts.top_p,
                        seed: s,
                    }
                };
                let reply = sample_reply(
                    model, gpu, tok, &mut caches, &mut ws, &mut graph, &formatted, opts.max_tokens, &params, eos,
                )?;
                if verify_rust_code_sandboxed(&reply, task.test_harness).passed {
                    win = Some(reply);
                    break;
                } else if lose.is_none() {
                    lose = Some(reply);
                }
            }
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

        // 2b. Train-split procedural polyglot tasks (Python, C++20, HTML — fresh seeds every cycle!).
        for (ti, task) in procedural_polyglot_train_tasks(opts.train_math_offset, opts.polyglot_tasks)
            .into_iter()
            .enumerate()
        {
            let formatted = format_smollm3_chat(None, &task.prompt, opts.think);
            let mut win: Option<String> = None;
            let mut lose: Option<String> = None;
            for attempt in 0..k {
                let s = opts.seed ^ 0x3C3C_0000 ^ ((ti as u64) << 16) ^ (attempt as u64 * 1009);
                let params = if attempt == 0 {
                    SamplingParams {
                        temperature: 0.0,
                        top_p: 1.0,
                        seed: s,
                    }
                } else {
                    SamplingParams {
                        temperature: opts.temperature,
                        top_p: opts.top_p,
                        seed: s,
                    }
                };
                let reply = sample_reply(
                    model, gpu, tok, &mut caches, &mut ws, &mut graph, &formatted, opts.max_tokens, &params, eos,
                )?;
                if verify_polyglot_code_sandboxed(&reply, task.lang, &task.test_harness).passed {
                    win = Some(reply);
                    break;
                } else if lose.is_none() {
                    lose = Some(reply);
                }
            }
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

        // 3. Train-split exact-value code-reading tasks (1-pass on-policy hard-negative CPO pairs).
        for (ti, task) in
            exact_code_tasks_for_train_offset(opts.train_math_offset, opts.exact_code_tasks)
                .into_iter()
                .enumerate()
        {
            let formatted = format_smollm3_chat(None, &task.prompt, opts.think);
            let params = SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                seed: opts.seed ^ 0x5A5A_0000 ^ (ti as u64),
            };
            let exact_max_tok = if opts.think {
                opts.max_tokens
            } else {
                opts.max_tokens.min(64)
            };
            let reply = sample_reply(
                model,
                gpu,
                tok,
                &mut caches,
                &mut ws,
                &mut graph,
                &formatted,
                exact_max_tok,
                &params,
                eos,
            )?;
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

        Ok(buffer)
    }
}
