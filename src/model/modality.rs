//! Modality-agnostic input/output contracts (`dyn`-safe, zero-bloat foundation).
//!
//! Keeps `ThinkingCoreModel` strictly `[seq_len, hidden_size] -> [seq_len, hidden_size]`
//! so future Image, Video, 3D, and Sound encoders/heads plug in with zero core refactoring.

use crate::backend::{Tensor2D, TensorBackend};

/// Standalone text token embedding table kept outside `ThinkingCoreModel`.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenEmbedder {
    /// Row-major `[vocab_size, hidden_size]`.
    pub table: Tensor2D,
}

impl TokenEmbedder {
    pub fn new(table: Tensor2D) -> Self {
        Self { table }
    }

    pub fn seeded(vocab_size: usize, hidden_size: usize, seed: u64) -> Self {
        Self {
            table: Tensor2D::seeded(vocab_size, hidden_size, seed, 0.04),
        }
    }

    pub fn hidden_size(&self) -> usize {
        self.table.cols
    }

    pub fn embed_tokens(&self, token_ids: &[u32]) -> Result<Tensor2D, String> {
        let d = self.table.cols;
        let mut data = Vec::with_capacity(token_ids.len() * d);
        for &tid in token_ids {
            let row = tid as usize;
            if row >= self.table.rows {
                return Err(format!(
                    "TokenEmbedder: token id {tid} out of bounds (vocab_size={})",
                    self.table.rows
                ));
            }
            let start = row * d;
            data.extend_from_slice(&self.table.data[start..start + d]);
        }
        Tensor2D::new(token_ids.len(), d, data)
    }
}

/// One segment in a mixed-modality prompt sequence.
#[derive(Debug, Clone, Copy)]
pub enum InputSegment<'a> {
    TextTokens(&'a [u32]),
    /// Pre-projected latent embeddings `[n_tokens, hidden_size]` from any modality encoder.
    LatentEmbeddings(&'a Tensor2D),
}

/// Composes mixed text + latent modality segments into one `[total_len, hidden_size]` tensor.
pub fn compose_inputs(
    embedder: &TokenEmbedder,
    segments: &[InputSegment<'_>],
) -> Result<Tensor2D, String> {
    let d = embedder.hidden_size();
    let mut total_rows = 0usize;
    let mut data = Vec::new();

    for seg in segments {
        match seg {
            InputSegment::TextTokens(ids) => {
                if ids.is_empty() {
                    continue;
                }
                let emb = embedder.embed_tokens(ids)?;
                total_rows += emb.rows;
                data.extend_from_slice(&emb.data);
            }
            InputSegment::LatentEmbeddings(t) => {
                if t.cols != d {
                    return Err(format!(
                        "InputSegment hidden_size mismatch: expected {}, got {}",
                        d, t.cols
                    ));
                }
                if t.rows == 0 {
                    continue;
                }
                total_rows += t.rows;
                data.extend_from_slice(&t.data);
            }
        }
    }

    if total_rows == 0 {
        return Err("compose_inputs rejected empty input sequence (total_rows == 0).".to_string());
    }
    Tensor2D::new(total_rows, d, data)
}

/// Object-safe (`Box<dyn ModalityEncoder<B>>`) input encoder contract for future
/// Image, Video, Audio, and 3D projectors.
pub trait ModalityEncoder<B: TensorBackend> {
    fn modality_name(&self) -> &'static str;
    fn encode_to_hidden(&self, backend: &B, raw_features: &Tensor2D) -> Result<Tensor2D, String>;
}

/// Object-safe (`Box<dyn OutputHead<B>>`) output head contract for Text, Image/Video
/// diffusion conditioning, 3D latent, and Audio codec heads.
pub trait OutputHead<B: TensorBackend> {
    fn head_name(&self) -> &'static str;
    fn project(&self, backend: &B, hidden: &Tensor2D) -> Result<Tensor2D, String>;
}

/// Default text language-modeling output head `[hidden_size, vocab_size]`.
#[derive(Debug, Clone, PartialEq)]
pub struct TextLmHead {
    pub weight: Tensor2D,
}

impl TextLmHead {
    pub fn new(weight: Tensor2D) -> Self {
        Self { weight }
    }
}

impl<B: TensorBackend> OutputHead<B> for TextLmHead {
    fn head_name(&self) -> &'static str {
        "text-lm-head"
    }

    fn project(&self, backend: &B, hidden: &Tensor2D) -> Result<Tensor2D, String> {
        backend.matmul(hidden, &self.weight)
    }
}
