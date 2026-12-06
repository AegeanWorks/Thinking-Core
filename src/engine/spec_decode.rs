//! Pure greedy speculative-decoding verdict and loop for Prompt Lookup Decoding
//! (PLD, fixed `gamma` window).
//!
//! A single batched forward over `[pending, draft_0, ..., draft_k]` yields one
//! greedy argmax per row. Row `i` predicts the token that follows
//! `pending, draft_0..draft_{i-1}`, so the longest matching draft prefix is safe
//! to commit and the first mismatching row supplies the next pending token.
//!
//! The loop is backend-agnostic: the imperative shell supplies
//! [`SpecDecodeBackend`], keeping this module zero-I/O (G-005).

use crate::engine::kv_cache::PromptLookupDrafter;

/// Greedy verdict for one speculative batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GreedyVerdict {
    /// Number of draft tokens accepted by greedy verification.
    pub accepted: usize,
    /// Batch rows to keep in the KV cache (`pending` + accepted drafts).
    pub keep_rows: usize,
    /// Model-greedy token to emit next (first mismatch or all-drafts bonus).
    pub next_token: u32,
}

impl GreedyVerdict {
    /// Tokens from `[pending, drafts...]` committed by this verdict.
    pub fn committed<'a>(&self, pending: u32, drafts: &'a [u32]) -> impl Iterator<Item = u32> + 'a {
        std::iter::once(pending).chain(drafts[..self.accepted].iter().copied())
    }
}

/// Verifies drafts against per-row greedy predictions from one batched forward.
///
/// `predictions` must contain exactly `drafts.len() + 1` entries.
pub fn verify_greedy(drafts: &[u32], predictions: &[u32]) -> Result<GreedyVerdict, String> {
    let expected = drafts.len() + 1;
    if predictions.len() != expected {
        return Err(format!(
            "PLD verdict needs {expected} per-row predictions for {} drafts, got {}.",
            drafts.len(),
            predictions.len()
        ));
    }
    let accepted = drafts
        .iter()
        .zip(predictions.iter())
        .take_while(|(draft, predicted)| draft == predicted)
        .count();
    Ok(GreedyVerdict {
        accepted,
        keep_rows: accepted + 1,
        next_token: predictions[accepted],
    })
}

/// Running speculative metrics for one generation request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpecDecodeStats {
    pub steps: usize,
    /// Draft tokens proposed by the lookup index (pad slots excluded).
    pub drafted: usize,
    /// Draft tokens accepted by greedy verification.
    pub accepted: usize,
}

impl SpecDecodeStats {
    pub fn record(&mut self, proposed: usize, verdict: &GreedyVerdict) {
        self.steps += 1;
        self.drafted += proposed;
        self.accepted += verdict.accepted;
    }

    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }
}

/// Output of one speculative generation turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecDecodeOutput {
    pub tokens: Vec<u32>,
    pub stats: SpecDecodeStats,
    /// Generated tokens whose KV rows are committed (`tokens.len()`, or one less
    /// when the final pending token was never verified because the budget ran out).
    pub kv_tokens: usize,
}

/// Imperative-shell boundary for batched greedy verification.
pub trait SpecDecodeBackend {
    /// Runs `tokens` at `start_pos` and returns one greedy argmax per row.
    fn greedy_argmaxes(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<u32>, String>;

    /// Logically drops KV rows after `len` (rejected or unemitted draft rows).
    fn truncate_kv(&mut self, len: usize);

    /// Total KV row capacity, or `None` when unbounded. Draft windows are clamped
    /// so a `1 + gamma` verification batch never overflows the KV cache.
    fn max_kv_rows(&self) -> Option<usize> {
        None
    }
}

/// Whether a verified batch pays for its extra weight pass.
///
/// On RX 9060 XT Q4 a 5-row verification batch costs ~2.8 single-token steps,
/// so at least 3 emitted tokens (2 accepted drafts) break even; shorter drafts
/// must be accepted in full.
pub fn batch_is_profitable(valid: usize, accepted: usize) -> bool {
    if valid == 0 {
        true
    } else if valid <= 2 {
        accepted == valid
    } else {
        accepted >= 2
    }
}

/// Runs greedy PLD from an already-prefilled KV cache until `max_new_tokens`
/// or `eos_token_id`. `first_token` is the prefill's greedy token.
pub fn run_greedy_speculative<B: SpecDecodeBackend>(
    backend: &mut B,
    prompt_tokens: &[u32],
    first_token: u32,
    start_pos: usize,
    max_new_tokens: usize,
    gamma: usize,
    eos_token_id: u32,
) -> Result<SpecDecodeOutput, String> {
    run_greedy_speculative_streaming(
        backend,
        prompt_tokens,
        first_token,
        start_pos,
        max_new_tokens,
        gamma,
        eos_token_id,
        |_| {},
    )
}

/// Streaming variant: `on_token` fires once per committed token, in order.
///
/// An adaptive cooldown disables drafting for 16 steps after an unprofitable
/// batch so low-repetition chat cannot regress below plain greedy decode.
#[allow(clippy::too_many_arguments)]
pub fn run_greedy_speculative_streaming<B: SpecDecodeBackend, F: FnMut(u32)>(
    backend: &mut B,
    prompt_tokens: &[u32],
    first_token: u32,
    start_pos: usize,
    max_new_tokens: usize,
    gamma: usize,
    eos_token_id: u32,
    mut on_token: F,
) -> Result<SpecDecodeOutput, String> {
    let mut drafter = PromptLookupDrafter::new(gamma.max(1), 0);
    drafter.push_slice(prompt_tokens);

    let mut tokens = Vec::with_capacity(max_new_tokens);
    let mut stats = SpecDecodeStats::default();
    if max_new_tokens == 0 {
        return Ok(SpecDecodeOutput {
            tokens,
            stats,
            kv_tokens: 0,
        });
    }

    let mut budget_break = false;
    let mut pld_enabled = gamma > 0;
    let mut cooldown = 0usize;
    let mut pending = first_token;
    let mut pos = start_pos;
    while tokens.len() < max_new_tokens {
        if pending == eos_token_id {
            break;
        }
        tokens.push(pending);
        drafter.push_token(pending);
        on_token(pending);
        if tokens.len() >= max_new_tokens {
            budget_break = true;
            break;
        }

        let was_disabled = !pld_enabled;
        let (draft_window, mut valid) = if pld_enabled {
            drafter.draft_from_index()
        } else {
            (Vec::new(), 0)
        };
        if let Some(cap) = backend.max_kv_rows() {
            if pos + 1 > cap {
                // The pending token was emitted above but cannot be verified: KV is full.
                budget_break = true;
                break;
            }
            valid = valid.min(cap - pos - 1);
        }
        let drafts = &draft_window[..valid];
        let mut batch = Vec::with_capacity(valid + 1);
        batch.push(pending);
        batch.extend_from_slice(drafts);
        let predictions = backend.greedy_argmaxes(&batch, pos)?;
        let verdict = verify_greedy(drafts, &predictions)?;
        stats.record(valid, &verdict);

        if valid > 0 && !batch_is_profitable(valid, verdict.accepted) {
            pld_enabled = false;
            cooldown = 16;
        }

        let mut emitted = 0usize;
        let mut stopped = false;
        for &tok in &drafts[..verdict.accepted] {
            if tok == eos_token_id || tokens.len() >= max_new_tokens {
                stopped = true;
                break;
            }
            tokens.push(tok);
            drafter.push_token(tok);
            on_token(tok);
            emitted += 1;
        }

        let committed_rows = 1 + emitted;
        if committed_rows < batch.len() {
            backend.truncate_kv(pos + committed_rows);
        }
        if stopped {
            break;
        }
        pos += committed_rows;
        pending = verdict.next_token;

        if was_disabled && gamma > 0 {
            cooldown = cooldown.saturating_sub(1);
            if cooldown == 0 {
                pld_enabled = true;
            }
        }
    }

    Ok(SpecDecodeOutput {
        kv_tokens: tokens.len() - usize::from(budget_break),
        tokens,
        stats,
    })
}
