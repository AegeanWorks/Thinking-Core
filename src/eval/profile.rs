//! Single source of truth for the `--profile` presets shared by `eval` and `self-improve`.

/// Validation/training mix for one named profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvalProfileCounts {
    pub math: usize,
    pub reasoning: usize,
    pub pairs: usize,
    pub code: usize,
    pub polyglot: usize,
    pub repo: usize,
    pub context: usize,
    pub anvil: usize,
    pub max_tokens: usize,
}

/// Train-split self-play counts for one named profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrainProfileCounts {
    pub math: usize,
    pub reasoning: usize,
    pub code: usize,
    pub polyglot: usize,
    pub perturb: usize,
    pub repo: usize,
    pub exact: usize,
    pub context: usize,
    pub samples: usize,
}

/// Complete preset applied by `--profile <name>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProfilePreset {
    pub eval: EvalProfileCounts,
    pub train: TrainProfileCounts,
}

/// Returns the preset for `full` or `fast`, or `None` for an unknown name.
pub fn profile_preset(name: &str) -> Option<ProfilePreset> {
    match name {
        "full" => Some(ProfilePreset {
            eval: EvalProfileCounts {
                math: 30,
                reasoning: 30,
                pairs: 20,
                code: 15,
                polyglot: 36,
                repo: 6,
                context: 36,
                anvil: 68,
                max_tokens: 256,
            },
            train: TrainProfileCounts {
                math: 14,
                reasoning: 16,
                code: 24,
                polyglot: 16,
                perturb: 8,
                repo: 6,
                exact: 8,
                context: 16,
                samples: 6,
            },
        }),
        "fast" => Some(ProfilePreset {
            eval: EvalProfileCounts {
                math: 10,
                reasoning: 10,
                pairs: 0,
                code: 5,
                polyglot: 6,
                repo: 0,
                context: 10,
                anvil: 10,
                max_tokens: 128,
            },
            train: TrainProfileCounts {
                math: 6,
                reasoning: 6,
                code: 6,
                polyglot: 6,
                perturb: 0,
                repo: 0,
                exact: 4,
                context: 6,
                samples: 4,
            },
        }),
        _ => None,
    }
}

/// Total number of Validation tasks the `full` eval preset requests.
pub const FULL_EVAL_TASKS: usize = 241;

/// Upper bound for the batched KV sequence length during evaluation decode.
///
/// The batched pool is sized for the common short prompt (measured Validation
/// prompt+generation lengths: p50=374, p90=706, p99=2020), not for the longest outlier.
/// A slot's KV cache grows linearly with sequence length, so sizing every slot for a
/// ~1500-token prompt halves the batch on a 16 GiB card. Prompts that exceed the ceiling
/// already fall back to exact sequential decode, so this only changes batch geometry,
/// never the decoded tokens: it keeps the ~95th percentile in the batch, and the ceiling
/// never falls below the generation floor.
pub fn batched_seq_ceiling(max_tokens: usize) -> usize {
    max_tokens
        .saturating_add(768)
        .min(1536)
        .max(max_tokens.saturating_add(32))
}
