//! Frozen DTOs and configuration contracts for the pure-weight Thinking Core.

/// Base transformer trunk configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub id: String,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rope_theta: f32,
    pub no_rope_layer_interval: usize,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub max_context_tokens: usize,
    pub native_think_mode: bool,
}

impl ModelConfig {
    /// Default Wave 0 specialist trunk: HuggingFaceTB/SmolLM3-3B (Apache 2.0).
    pub fn smollm3_3b() -> Self {
        Self {
            id: "HuggingFaceTB/SmolLM3-3B".to_string(),
            num_hidden_layers: 36,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 128,
            hidden_size: 2048,
            intermediate_size: 11008,
            vocab_size: 128256,
            rope_theta: 5_000_000.0,
            no_rope_layer_interval: 4,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: true,
            bos_token_id: 128000,
            eos_token_id: 128012,
            max_context_tokens: 131072,
            native_think_mode: true,
        }
    }

    /// Ultra-fast alternate profile: Qwen/Qwen3-1.7B (Apache 2.0).
    pub fn qwen3_1_7b() -> Self {
        Self {
            id: "Qwen/Qwen3-1.7B".to_string(),
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            hidden_size: 2048,
            intermediate_size: 6144,
            vocab_size: 151936,
            rope_theta: 1_000_000.0,
            no_rope_layer_interval: 0,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: true,
            bos_token_id: 151643,
            eos_token_id: 151645,
            max_context_tokens: 32768,
            native_think_mode: true,
        }
    }

    /// Tiny synthetic 2-layer config for <100ms CPU tests and <2s ROCm smoke tests.
    pub fn micro_test() -> Self {
        Self {
            id: "micro-smollm3-test".to_string(),
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            hidden_size: 32,
            intermediate_size: 64,
            vocab_size: 64,
            rope_theta: 10_000.0,
            no_rope_layer_interval: 4,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: false,
            bos_token_id: 1,
            eos_token_id: 2,
            max_context_tokens: 256,
            native_think_mode: true,
        }
    }

    /// Returns whether `layer_idx` applies RoPE (SmolLM3 skips RoPE every Nth layer).
    pub fn uses_rope(&self, layer_idx: usize) -> bool {
        if self.no_rope_layer_interval == 0 {
            return true;
        }
        !(layer_idx + 1).is_multiple_of(self.no_rope_layer_interval)
    }

    /// Exact KV cache bytes per token for the given element byte width (2 = bf16, 1 = fp8).
    pub fn kv_bytes_per_token(&self, elem_bytes: usize) -> usize {
        self.num_hidden_layers * 2 * self.num_key_value_heads * self.head_dim * elem_bytes
    }
}

/// Supported task pillars feeding the recursive improvement loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaskKind {
    Coding,
    MultiFileEdit,
    MathLogic,
    Interactive,
    Curriculum,
}

/// A single unit of work submitted to the Thinking Core.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Task {
    pub id: String,
    pub kind: TaskKind,
    pub prompt: String,
    pub expected_signal: Option<String>,
}

/// One surgical SEARCH/REPLACE edit hunk targeting a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchHunk {
    pub file_path: String,
    pub search: String,
    pub replace: String,
}

/// Coordinated multi-file surgical patch output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiFilePatch {
    pub hunks: Vec<PatchHunk>,
}

/// A single raw `<think>...</think>` + answer rollout from the core.
#[derive(Debug, Clone, PartialEq)]
pub struct Rollout {
    pub task_id: String,
    pub think_trace: String,
    pub answer: String,
    pub token_count: usize,
    pub repetition_ratio: f32,
}

/// Deterministic verifier outcome for one rollout.
#[derive(Debug, Clone, PartialEq)]
pub struct VerificationResult {
    pub passed: bool,
    pub score: f32,
    pub diagnostics: String,
    pub elapsed_ms: u64,
}

/// Contrastive learning pair consumed by CPO-SimPO.
#[derive(Debug, Clone, PartialEq)]
pub struct PreferencePair {
    pub task_id: String,
    pub prompt: String,
    pub chosen_response: String,
    pub rejected_response: String,
    pub surprise: f32,
}

/// Metadata for one slot in the Sparse Gated Expandable Expert Bank.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertSlot {
    pub id: usize,
    pub label: String,
    pub rank: usize,
    pub frozen: bool,
    pub routing_hits: u64,
}

/// Verdict returned by any tier of the anti-collapse gate.
#[derive(Debug, Clone, PartialEq)]
pub enum GateVerdict {
    Commit { kl_drift: f32, alpha: f32 },
    Dampen { kl_drift: f32, next_alpha: f32 },
    Rollback { kl_drift: f32, reason: String },
    AutoGrow { kl_drift: f32, conflict_count: usize },
}

/// Summary metrics tracked across Wave 0..W.
#[derive(Debug, Clone, PartialEq)]
pub struct WaveMetrics {
    pub wave: u64,
    pub micro_waves: u64,
    pub active_experts: usize,
    pub unseen_pass_at_1: f32,
    pub unseen_pass_at_4: f32,
    pub anchor_retention: f32,
    pub last_kl_drift: f32,
}
