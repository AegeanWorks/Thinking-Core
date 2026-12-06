//! Stateful multi-turn chat transcript for the SmolLM3 template.
//!
//! The transcript is kept as token IDs so generated assistant tokens stay
//! byte-for-byte identical to what the model produced (a BPE round-trip is not
//! guaranteed). Each user turn appends `user + assistant opening`; each finished
//! reply appends the generated tokens plus the assistant terminator.
//!
//! `verified_len` is the prefix length the model actually processed (prompt plus
//! generated tokens); assistant end tokens are template text that the next turn
//! prefills. The imperative shell uses it for exact KV prefix reuse.
//!
//! Zero-I/O (G-005): callers pass an encoder closure.

use crate::model::tokenizer::{smollm3_system_header, smollm3_user_turn, SMOLLM3_ASSISTANT_END};

/// Token-ID transcript of one conversation.
#[derive(Debug, Clone)]
pub struct ChatTranscript {
    system: Option<String>,
    thinking: bool,
    ids: Vec<u32>,
    verified_len: usize,
    turns: usize,
    resets: usize,
}

impl ChatTranscript {
    /// Starts a fresh transcript with the system header for the given mode.
    pub fn new(
        system: Option<&str>,
        thinking: bool,
        encode: impl Fn(&str) -> Vec<u32>,
    ) -> Self {
        Self {
            system: system.map(str::to_string),
            thinking,
            ids: encode(&smollm3_system_header(system, thinking)),
            verified_len: 0,
            turns: 0,
            resets: 0,
        }
    }

    pub fn thinking(&self) -> bool {
        self.thinking
    }

    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn verified_len(&self) -> usize {
        self.verified_len
    }

    /// Completed user/assistant turns in this conversation.
    pub fn turns(&self) -> usize {
        self.turns
    }

    /// How many times the shell reset this transcript (mode change or budget).
    pub fn resets(&self) -> usize {
        self.resets
    }

    /// Appends `user` plus the assistant opening; returns the new prompt length.
    pub fn begin_user_turn(&mut self, user: &str, encode: impl Fn(&str) -> Vec<u32>) -> usize {
        self.ids
            .extend(encode(&smollm3_user_turn(user, self.thinking)));
        self.ids.len()
    }

    /// Appends generated tokens and the assistant terminator, then marks them verified.
    ///
    /// `verified_generated` is the number of generated tokens whose KV rows exist
    /// (`SpecDecodeOutput::kv_tokens`); the final unverified pending token is
    /// re-prefilled by the next turn. The terminator stays unverified so the next
    /// turn's suffix prefill includes it exactly once.
    pub fn finish_assistant_turn(
        &mut self,
        generated: &[u32],
        verified_generated: usize,
        encode: impl Fn(&str) -> Vec<u32>,
    ) {
        self.ids.extend_from_slice(generated);
        self.verified_len = self.ids.len() - generated.len() + verified_generated.min(generated.len());
        self.ids.extend(encode(SMOLLM3_ASSISTANT_END));
        self.turns += 1;
    }

    /// Clears history and starts over from the system header (preserving custom system prompt & mode).
    pub fn reset(&mut self, encode: impl Fn(&str) -> Vec<u32>) -> usize {
        self.ids = encode(&smollm3_system_header(self.system.as_deref(), self.thinking));
        self.verified_len = 0;
        self.turns = 0;
        self.resets += 1;
        self.ids.len()
    }

    /// Switches reasoning mode, resetting history because the header changes.
    ///
    /// Returns `true` when a reset happened.
    pub fn ensure_thinking(&mut self, thinking: bool, encode: impl Fn(&str) -> Vec<u32>) -> bool {
        if self.thinking == thinking {
            return false;
        }
        self.thinking = thinking;
        self.reset(encode);
        true
    }

    /// True when `extra_tokens` more would exceed `max_seq` (assistant end included).
    pub fn would_overflow(&self, extra_tokens: usize, max_seq: usize) -> bool {
        self.ids.len().saturating_add(extra_tokens).saturating_add(8) > max_seq
    }
}

/// Commits only complete UTF-8 prefixes from a growing decoded byte buffer.
///
/// Byte-level BPE tokens can split a multi-byte character across tokens; the
/// streamer must hold trailing bytes until the character completes.
#[derive(Debug, Default, Clone, Copy)]
pub struct Utf8StreamCommitter {
    sent: usize,
}

impl Utf8StreamCommitter {
    pub fn sent_bytes(&self) -> usize {
        self.sent
    }

    /// Returns newly safe text from `raw` and advances the committed offset.
    ///
    /// Incomplete trailing multi-byte sequences wait for the next token; genuinely
    /// invalid byte sequences (`error_len().is_some()`) are skipped so streaming
    /// never stalls permanently.
    pub fn advance<'a>(&mut self, raw: &'a [u8]) -> &'a str {
        if self.sent >= raw.len() {
            return "";
        }
        let start = self.sent;
        match std::str::from_utf8(&raw[start..]) {
            Ok(s) => {
                self.sent = raw.len();
                s
            }
            Err(e) => {
                let valid_end = start + e.valid_up_to();
                if let Some(bad_len) = e.error_len() {
                    // Advance past invalid byte(s) so subsequent valid tokens continue streaming.
                    self.sent = (valid_end + bad_len).min(raw.len());
                } else {
                    self.sent = valid_end;
                }
                std::str::from_utf8(&raw[start..valid_end]).expect("valid_up_to guarantees UTF-8")
            }
        }
    }
}