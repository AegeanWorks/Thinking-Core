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
