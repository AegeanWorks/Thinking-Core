//! Explicit Preemptive Single-Threaded GPU Execution Arbiter State Machine.
//!
//! Enforces strict GPU mutual exclusion: at most ONE job can own the GPU at any
//! instant, preventing concurrent `train()` / `eval()` HIP Graph corruption.
//! Yielded background micro-waves are re-queued at the front without work loss.

use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobPriority {
    UserTurn,
    BackgroundMicroWave,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuJob {
    pub id: String,
    pub priority: JobPriority,
}

/// Explicit state machine for exclusive GPU ownership.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArbiterState {
    Idle,
    RunningUser(GpuJob),
    RunningBackground(GpuJob),
    PreemptingBackground(GpuJob),
}

/// Deterministic single-threaded GPU arbiter enforcing mutual exclusion and
/// zero-loss preemption of background micro-waves by user turns.
#[derive(Debug)]
pub struct GpuArbiter {
    state: ArbiterState,
    user_queue: VecDeque<GpuJob>,
    background_queue: VecDeque<GpuJob>,
}

impl Default for GpuArbiter {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuArbiter {
    pub fn new() -> Self {
        Self {
            state: ArbiterState::Idle,
            user_queue: VecDeque::new(),
            background_queue: VecDeque::new(),
        }
    }

    pub fn state(&self) -> &ArbiterState {
        &self.state
    }

    /// Returns true if at least one Priority 1 `UserTurn` is waiting in `user_queue`.
    pub fn has_pending_user_turn(&self) -> bool {
        !self.user_queue.is_empty()
    }

    pub fn submit(&mut self, job: GpuJob) {
        match job.priority {
            JobPriority::UserTurn => {
                self.user_queue.push_back(job);
                if let ArbiterState::RunningBackground(bg) = self.state.clone() {
                    self.state = ArbiterState::PreemptingBackground(bg);
                }
            }
            JobPriority::BackgroundMicroWave => {
                self.background_queue.push_back(job);
            }
        }
    }

    /// Dispatches the next highest-priority job ONLY when the GPU is `Idle`.
    /// Returns `None` if another job currently owns the GPU (strict mutual exclusion).
    pub fn start_next(&mut self) -> Option<GpuJob> {
        if self.state != ArbiterState::Idle {
            return None;
        }
        if let Some(u) = self.user_queue.pop_front() {
            self.state = ArbiterState::RunningUser(u.clone());
            return Some(u);
        }
        if let Some(bg) = self.background_queue.pop_front() {
            self.state = ArbiterState::RunningBackground(bg.clone());
            return Some(bg);
        }
        None
    }

    /// Finishes the currently executing job and returns the GPU to `Idle`.
    pub fn finish_active(&mut self) -> Result<GpuJob, String> {
        let prev = std::mem::replace(&mut self.state, ArbiterState::Idle);
        match prev {
            ArbiterState::RunningUser(j)
            | ArbiterState::RunningBackground(j)
            | ArbiterState::PreemptingBackground(j) => Ok(j),
            ArbiterState::Idle => Err("Cannot finish_active: GPU arbiter is already Idle.".to_string()),
        }
    }

    /// Yields a preempted background micro-wave cleanly at a step boundary,
    /// re-queuing it at the front of `background_queue` and freeing the GPU.
    pub fn yield_background(&mut self) -> Result<GpuJob, String> {
        match &self.state {
            ArbiterState::PreemptingBackground(_) | ArbiterState::RunningBackground(_) => {
                let prev = std::mem::replace(&mut self.state, ArbiterState::Idle);
                let bg = match prev {
                    ArbiterState::PreemptingBackground(j) | ArbiterState::RunningBackground(j) => j,
                    _ => unreachable!(),
                };
                self.background_queue.push_front(bg.clone());
                Ok(bg)
            }
            _ => Err(format!(
                "Cannot yield_background from arbiter state {:?}",
                self.state
            )),
        }
    }

    /// Convenience helper for sequential queue draining when no job is active.
    pub fn next_job(&mut self) -> Option<GpuJob> {
        let job = self.start_next()?;
        let _ = self.finish_active();
        Some(job)
    }

    /// Checked between atomic micro-wave steps so background work yields immediately.
    pub fn should_yield_background(&self) -> bool {
        matches!(self.state, ArbiterState::PreemptingBackground(_)) || !self.user_queue.is_empty()
    }

    pub fn pending_count(&self) -> usize {
        self.user_queue.len() + self.background_queue.len()
    }
}
