use thinking_core::backend::{CpuBackend, Tensor2D};
use thinking_core::engine::spec_decode::{
    run_greedy_speculative, verify_greedy, GreedyVerdict, SpecDecodeBackend, SpecDecodeStats,
};
use thinking_core::model::parts::{LayerKvCache, ThinkingCoreModel};
use thinking_core::types::ModelConfig;

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as u32
}

#[test]
fn greedy_verdict_accepts_matching_prefix_and_returns_bonus() {
    let verdict = verify_greedy(&[5, 6, 7], &[5, 6, 7, 8]).unwrap();
    assert_eq!(
        verdict,
        GreedyVerdict {
            accepted: 3,
            keep_rows: 4,
            next_token: 8
        }
    );
    let committed: Vec<u32> = verdict.committed(9, &[5, 6, 7]).collect();
    assert_eq!(committed, vec![9, 5, 6, 7]);
}

#[test]
fn greedy_verdict_stops_at_first_mismatch() {
    let verdict = verify_greedy(&[5, 9, 7], &[5, 6, 7, 8]).unwrap();
    assert_eq!(verdict.accepted, 1);
    assert_eq!(verdict.keep_rows, 2);
    assert_eq!(verdict.next_token, 6);
}

#[test]
fn greedy_verdict_rejects_immediately_when_first_draft_mismatches() {
    let verdict = verify_greedy(&[1, 2], &[3, 4, 5]).unwrap();
    assert_eq!(verdict.accepted, 0);
    assert_eq!(verdict.keep_rows, 1);
    assert_eq!(verdict.next_token, 3);
}

#[test]
fn greedy_verdict_with_no_drafts_is_a_plain_next_token_step() {
    let verdict = verify_greedy(&[], &[42]).unwrap();
    assert_eq!(verdict.accepted, 0);
    assert_eq!(verdict.keep_rows, 1);
    assert_eq!(verdict.next_token, 42);
}

#[test]
fn greedy_verdict_rejects_prediction_count_mismatch() {
    assert!(verify_greedy(&[1, 2], &[1, 2]).is_err());
    assert!(verify_greedy(&[1], &[1, 2, 3]).is_err());
}

#[test]
fn stats_track_drafted_and_accepted_tokens() {
    let mut stats = SpecDecodeStats::default();
    stats.record(4, &GreedyVerdict { accepted: 3, keep_rows: 4, next_token: 9 });
    stats.record(4, &GreedyVerdict { accepted: 0, keep_rows: 1, next_token: 2 });
    assert_eq!(stats.steps, 2);
    assert_eq!(stats.drafted, 8);
    assert_eq!(stats.accepted, 3);
    assert_eq!(stats.acceptance_rate(), 3.0 / 8.0);
}

struct ScriptedBackend {
    responses: Vec<Vec<u32>>,
    calls: Vec<(Vec<u32>, usize)>,
    truncations: Vec<usize>,
}

impl SpecDecodeBackend for ScriptedBackend {
    fn greedy_argmaxes(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<u32>, String> {
        self.calls.push((tokens.to_vec(), start_pos));
        Ok(self.responses.remove(0))
    }

    fn truncate_kv(&mut self, len: usize) {
        self.truncations.push(len);
    }
}

// Prompt tail makes the drafter propose exactly [5, 6, 1, 2] after pending 4.
const REPEATED_PROMPT: [u32; 9] = [1, 2, 3, 4, 5, 6, 1, 2, 3];

#[test]
fn pld_loop_commits_all_matching_drafts_and_scores_the_bonus() {
    let mut backend = ScriptedBackend {
        responses: vec![vec![5, 6, 1, 2, 99]],
        calls: Vec::new(),
        truncations: Vec::new(),
    };
    let out = run_greedy_speculative(
        &mut backend,
        &REPEATED_PROMPT,
        4,
        REPEATED_PROMPT.len(),
        5,
        4,
        63,
    )
    .unwrap();
    assert_eq!(out.tokens, vec![4, 5, 6, 1, 2]);
    assert_eq!(out.stats, SpecDecodeStats { steps: 1, drafted: 4, accepted: 4 });
    assert_eq!(backend.calls.len(), 1);
    assert_eq!(backend.calls[0], (vec![4, 5, 6, 1, 2], REPEATED_PROMPT.len()));
    assert!(backend.truncations.is_empty());
}

#[test]
fn pld_loop_truncates_rejected_draft_rows_from_kv() {
    let mut backend = ScriptedBackend {
        responses: vec![vec![5, 99, 1, 2, 99]],
        calls: Vec::new(),
        truncations: Vec::new(),
    };
    let out = run_greedy_speculative(
        &mut backend,
        &REPEATED_PROMPT,
        4,
        REPEATED_PROMPT.len(),
        2,
        4,
        2,
    )
    .unwrap();
    assert_eq!(out.tokens, vec![4, 5]);
    assert_eq!(out.stats.accepted, 1);
    assert_eq!(backend.truncations, vec![REPEATED_PROMPT.len() + 2]);
}

#[test]
fn pld_loop_stops_before_emitting_eos_but_keeps_cache_consistent() {
    let mut backend = ScriptedBackend {
        responses: vec![vec![5, 6, 1, 2, 99]],
        calls: Vec::new(),
        truncations: Vec::new(),
    };
    let out = run_greedy_speculative(
        &mut backend,
        &REPEATED_PROMPT,
        4,
        REPEATED_PROMPT.len(),
        5,
        4,
        6,
    )
    .unwrap();
    assert_eq!(out.tokens, vec![4, 5]);
    assert_eq!(backend.truncations, vec![REPEATED_PROMPT.len() + 2]);
}

struct CpuSpecModel<'a> {
    model: &'a mut ThinkingCoreModel,
    caches: &'a mut [LayerKvCache],
}

impl SpecDecodeBackend for CpuSpecModel<'_> {
    fn greedy_argmaxes(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<u32>, String> {
        let emb = self.model.embed_token_ids(tokens)?;
        let logits = self
            .model
            .forward_with_kv_caches(&CpuBackend, &emb, start_pos, self.caches)?;
        let mut out = Vec::with_capacity(logits.rows);
        for row in 0..logits.rows {
            let start = row * logits.cols;
            out.push(argmax(&logits.data[start..start + logits.cols]));
        }
        Ok(out)
    }

    fn truncate_kv(&mut self, len: usize) {
        for cache in self.caches.iter_mut() {
            let k_rows = cache.k.rows.min(len);
            cache.k.rows = k_rows;
            cache.k.data.truncate(k_rows * cache.k.cols);
            let v_rows = cache.v.rows.min(len);
            cache.v.rows = v_rows;
            cache.v.data.truncate(v_rows * cache.v.cols);
        }
    }
}

fn micro_model() -> ThinkingCoreModel {
    let cfg = ModelConfig::micro_test();
    let mut model = ThinkingCoreModel::new_seeded(cfg.clone(), 4, 2);
    model.embed_tokens = Some(Tensor2D::seeded(cfg.vocab_size, cfg.hidden_size, 31, 0.3));
    model
}

fn prefill(model: &mut ThinkingCoreModel, prompt: &[u32]) -> (Vec<LayerKvCache>, u32) {
    let mut caches = model.new_kv_caches();
    let emb = model.embed_token_ids(prompt).unwrap();
    let logits = model
        .forward_with_kv_caches(&CpuBackend, &emb, 0, &mut caches)
        .unwrap();
    let last = &logits.data[(logits.rows - 1) * logits.cols..];
    (caches, argmax(last))
}

fn sequential_greedy(
    model: &mut ThinkingCoreModel,
    mut caches: Vec<LayerKvCache>,
    mut next: u32,
    start_pos: usize,
    max_new: usize,
    eos: u32,
) -> (Vec<u32>, usize) {
    let mut tokens = Vec::new();
    let mut pos = start_pos;
    while tokens.len() < max_new {
        if next == eos {
            break;
        }
        tokens.push(next);
        if tokens.len() >= max_new {
            break;
        }
        let emb = model.embed_token_ids(&[next]).unwrap();
        let logits = model
            .forward_with_kv_caches(&CpuBackend, &emb, pos, &mut caches)
            .unwrap();
        next = argmax(&logits.data[(logits.rows - 1) * logits.cols..]);
        pos += 1;
    }
    (tokens, caches[0].seq_len())
}

#[test]
fn cpu_batched_argmax_matches_sequential_greedy() {
    let mut model = micro_model();
    let prompt = [3u32, 5, 7, 9];
    let (mut caches_batch, _) = prefill(&mut model, &prompt);
    let (mut caches_seq, _) = prefill(&mut model, &prompt);
    let batch = [11u32, 13, 17, 19, 23];

    let batched = {
        let mut adapter = CpuSpecModel { model: &mut model, caches: &mut caches_batch };
        adapter.greedy_argmaxes(&batch, prompt.len()).unwrap()
    };

    let mut sequential = Vec::new();
    for (pos, &tok) in (prompt.len()..).zip(batch.iter()) {
        let emb = model.embed_token_ids(&[tok]).unwrap();
        let logits = model
            .forward_with_kv_caches(&CpuBackend, &emb, pos, &mut caches_seq)
            .unwrap();
        sequential.push(argmax(&logits.data[(logits.rows - 1) * logits.cols..]));
    }
    assert_eq!(batched, sequential, "batched per-row argmax must match sequential greedy");
}

#[test]
fn cpu_speculative_loop_matches_plain_greedy_tokens_and_kv_length() {
    let mut model = micro_model();
    let prompt = [3u32, 5, 7, 9, 3, 5, 7, 9, 3, 5];
    let max_new = 12;
    let eos = 2;

    let (caches_ref, first_ref) = prefill(&mut model, &prompt);
    let (mut caches_spec, first_spec) = prefill(&mut model, &prompt);
    assert_eq!(first_ref, first_spec);

    let (reference, reference_len) =
        sequential_greedy(&mut model, caches_ref, first_ref, prompt.len(), max_new, eos);

    let out = {
        let mut adapter = CpuSpecModel { model: &mut model, caches: &mut caches_spec };
        run_greedy_speculative(
            &mut adapter,
            &prompt,
            first_spec,
            prompt.len(),
            max_new,
            4,
            eos,
        )
        .unwrap()
    };

    assert_eq!(out.tokens, reference);
    assert_eq!(
        reference_len,
        caches_spec[0].seq_len(),
        "speculative KV rows must match plain greedy KV rows"
    );
    assert!(
        caches_spec[0].seq_len() + 1 >= prompt.len() + out.tokens.len(),
        "only the final unverified pending token may be absent from KV"
    );
    assert!(out.stats.steps > 0);
}

#[test]
fn profitable_batch_threshold_reflects_q4_weight_pass_cost() {
    use thinking_core::engine::spec_decode::batch_is_profitable;
    assert!(batch_is_profitable(0, 0));
    assert!(batch_is_profitable(1, 1));
    assert!(!batch_is_profitable(1, 0));
    assert!(batch_is_profitable(2, 2));
    assert!(!batch_is_profitable(2, 1));
    assert!(batch_is_profitable(3, 2));
    assert!(!batch_is_profitable(3, 1));
    assert!(batch_is_profitable(4, 2));
    assert!(!batch_is_profitable(4, 1));
}

#[test]
fn adaptive_pld_cooldown_skips_drafting_after_unprofitable_batch() {
    let mut backend = ScriptedBackend {
        responses: vec![vec![5, 99, 1, 2, 99], vec![7], vec![8], vec![9], vec![10]],
        calls: Vec::new(),
        truncations: Vec::new(),
    };
    let out = run_greedy_speculative(
        &mut backend,
        &REPEATED_PROMPT,
        4,
        REPEATED_PROMPT.len(),
        7,
        4,
        2,
    )
    .unwrap();
    assert_eq!(out.tokens.len(), 7);
    assert_eq!(backend.calls[0].0.len(), 5);
    assert!(
        backend.calls[1..].iter().all(|(batch, _)| batch.len() == 1),
        "cooldown must fall back to single-token steps"
    );
    assert_eq!(out.stats.drafted, 4, "only the first batch may propose drafts");
}

#[test]
fn streaming_callback_receives_committed_tokens_in_order() {
    use thinking_core::engine::spec_decode::run_greedy_speculative_streaming;
    let mut backend = ScriptedBackend {
        responses: vec![vec![5, 6, 1, 2, 99]],
        calls: Vec::new(),
        truncations: Vec::new(),
    };
    let mut seen = Vec::new();
    let out = run_greedy_speculative_streaming(
        &mut backend,
        &REPEATED_PROMPT,
        4,
        REPEATED_PROMPT.len(),
        5,
        4,
        63,
        |t| seen.push(t),
    )
    .unwrap();
    assert_eq!(seen, out.tokens);
    assert_eq!(seen, vec![4, 5, 6, 1, 2]);
}
struct CappedBackend {
    inner: ScriptedBackend,
    cap: usize,
}

impl SpecDecodeBackend for CappedBackend {
    fn greedy_argmaxes(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<u32>, String> {
        self.inner.greedy_argmaxes(tokens, start_pos)
    }

    fn truncate_kv(&mut self, len: usize) {
        self.inner.truncate_kv(len);
    }

    fn max_kv_rows(&self) -> Option<usize> {
        Some(self.cap)
    }
}

#[test]
fn draft_window_is_clamped_to_remaining_kv_capacity() {
    let mut backend = CappedBackend {
        inner: ScriptedBackend {
            responses: vec![vec![5, 99]],
            calls: Vec::new(),
            truncations: Vec::new(),
        },
        cap: REPEATED_PROMPT.len() + 2,
    };
    let out = run_greedy_speculative(
        &mut backend,
        &REPEATED_PROMPT,
        4,
        REPEATED_PROMPT.len(),
        5,
        4,
        63,
    )
    .unwrap();
    // Room for exactly one draft row: the batch is 2 rows, never 1 + gamma.
    assert_eq!(backend.inner.calls.len(), 1);
    assert_eq!(backend.inner.calls[0].0, vec![4, 5]);
    assert_eq!(out.tokens, vec![4, 5, 99]);
    assert_eq!(out.kv_tokens, 2, "the last pending token has no KV row");
}