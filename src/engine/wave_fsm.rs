//! Explicit, zero-I/O, stack-allocated state machine for the Recursive Wave Loop.
//!
//! Makes illegal wave transitions unrepresentable at compile/runtime and runs
//! in nanoseconds with zero heap allocations on hot transitions.

use crate::types::GateVerdict;

/// Explicit states of a single micro-wave / wave consolidation cycle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WaveState {
    Idle { wave: u64, micro_wave: u64 },
    RollingOut { wave: u64, micro_wave: u64 },
    Verified { wave: u64, micro_wave: u64, passed: usize, total: usize },
    DebuggingFailure { wave: u64, micro_wave: u64 },
    CandidateReady { wave: u64, micro_wave: u64, alpha: f32 },
    AutoGrowPending { wave: u64, micro_wave: u64, conflict_count: usize },
}

/// Pure events driving `transition`.
#[derive(Debug, Clone, PartialEq)]
pub enum WaveEvent {
    StartTask,
    RolloutsVerified { passed: usize, total: usize },
    DebugRecovered,
    DebugExhausted,
    UpdateApplied { alpha: f32 },
    Tier1Verdict(GateVerdict),
    ExpertSpawned,
    ExpertSpawnFailed,
}

/// Side-effect command emitted by the pure FSM for the Imperative Shell to execute.
#[derive(Debug, Clone, PartialEq)]
pub enum ShellEffect {
    None,
    RunRollouts,
    RunErrorGuidedDebug,
    SnapshotAndUpdate { alpha: f32 },
    ApplyDampening { next_alpha: f32 },
    CommitWeights { new_micro_wave: u64 },
    RestoreSnapshot,
    SpawnZeroInitExpert,
}

/// Pure deterministic transition: `(WaveState, WaveEvent) -> Result<(WaveState, ShellEffect), String>`.
pub fn transition(state: WaveState, event: WaveEvent) -> Result<(WaveState, ShellEffect), String> {
    match (state, event) {
        (WaveState::Idle { wave, micro_wave }, WaveEvent::StartTask) => Ok((
            WaveState::RollingOut { wave, micro_wave },
            ShellEffect::RunRollouts,
        )),
        (WaveState::RollingOut { wave, micro_wave }, WaveEvent::RolloutsVerified { passed, total }) => {
            if total == 0 {
                return Err("RolloutsVerified requires total > 0.".to_string());
            }
            if passed > total {
                return Err(format!(
                    "RolloutsVerified impossible counts: passed ({passed}) > total ({total})."
                ));
            }
            if passed == 0 {
                Ok((
                    WaveState::DebuggingFailure { wave, micro_wave },
                    ShellEffect::RunErrorGuidedDebug,
                ))
            } else {
                Ok((
                    WaveState::Verified {
                        wave,
                        micro_wave,
                        passed,
                        total,
                    },
                    ShellEffect::SnapshotAndUpdate { alpha: 1.0 },
                ))
            }
        }
        (WaveState::DebuggingFailure { wave, micro_wave }, WaveEvent::DebugRecovered) => Ok((
            WaveState::Verified {
                wave,
                micro_wave,
                passed: 1,
                total: 1,
            },
            ShellEffect::SnapshotAndUpdate { alpha: 1.0 },
        )),
        (WaveState::DebuggingFailure { wave, micro_wave }, WaveEvent::DebugExhausted) => Ok((
            WaveState::Idle { wave, micro_wave },
            ShellEffect::None,
        )),
        (WaveState::Verified { wave, micro_wave, .. }, WaveEvent::UpdateApplied { alpha }) => {
            if !alpha.is_finite() || alpha <= 0.0 || alpha > 1.0 {
                return Err(format!(
                    "UpdateApplied requires finite alpha in (0.0, 1.0], got {alpha}."
                ));
            }
            Ok((
                WaveState::CandidateReady {
                    wave,
                    micro_wave,
                    alpha,
                },
                ShellEffect::None,
            ))
        }
        (
            WaveState::CandidateReady {
                wave,
                micro_wave,
                alpha: current_alpha,
            },
            WaveEvent::Tier1Verdict(verdict),
        ) => {
            match verdict {
                GateVerdict::Commit { .. } => {
                    let next_mw = micro_wave + 1;
                    Ok((
                        WaveState::Idle {
                            wave,
                            micro_wave: next_mw,
                        },
                        ShellEffect::CommitWeights {
                            new_micro_wave: next_mw,
                        },
                    ))
                }
                GateVerdict::Dampen { next_alpha, .. } => {
                    if !next_alpha.is_finite() || next_alpha <= 0.0 || next_alpha >= current_alpha {
                        return Err(format!(
                            "Dampen requires strictly decreasing finite 0 < next_alpha ({next_alpha}) < current_alpha ({current_alpha})."
                        ));
                    }
                    Ok((
                        WaveState::CandidateReady {
                            wave,
                            micro_wave,
                            alpha: next_alpha,
                        },
                        ShellEffect::ApplyDampening { next_alpha },
                    ))
                }
                GateVerdict::Rollback { .. } => Ok((
                    WaveState::Idle { wave, micro_wave },
                    ShellEffect::RestoreSnapshot,
                )),
                GateVerdict::AutoGrow { conflict_count, .. } => Ok((
                    WaveState::AutoGrowPending {
                        wave,
                        micro_wave,
                        conflict_count,
                    },
                    ShellEffect::SpawnZeroInitExpert,
                )),
            }
        }
        (WaveState::AutoGrowPending { wave, micro_wave, .. }, WaveEvent::ExpertSpawned) => Ok((
            WaveState::Verified {
                wave,
                micro_wave,
                passed: 1,
                total: 1,
            },
            ShellEffect::SnapshotAndUpdate { alpha: 1.0 },
        )),
        (WaveState::AutoGrowPending { wave, micro_wave, .. }, WaveEvent::ExpertSpawnFailed) => Ok((
            WaveState::Idle { wave, micro_wave },
            ShellEffect::RestoreSnapshot,
        )),
        (s, e) => Err(format!("Illegal wave FSM transition: {s:?} + {e:?}")),
    }
}
