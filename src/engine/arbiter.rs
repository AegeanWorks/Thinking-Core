//! Preemptive single-threaded GPU Execution Arbiter.
//!
//! Guarantees that user inference turns (`Priority::UserTurn`) and background
//! micro-wave updates (`Priority::BackgroundMicroWave`) never race on the same
//! GPU or corrupt HIP Graphs.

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

/// Deterministic single-threaded priority queue preempting background learning
/// cleanly at atomic step boundaries whenever a user turn arrives.
#[derive(Debug, Default)]
pub struct GpuArbiter {
    user_queue: VecDeque<GpuJob>,
    background_queue: VecDeque<GpuJob>,
    background_paused: bool,
}

impl GpuArbiter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn submit(&mut self, job: GpuJob) {
        match job.priority {
            JobPriority::UserTurn => {
                self.background_paused = true;
                self.user_queue.push_back(job);
            }
            JobPriority::BackgroundMicroWave => {
                self.background_queue.push_back(job);
            }
        }
    }

    /// Always drains all Priority 1 user turns before resuming background micro-waves.
    pub fn next_job(&mut self) -> Option<GpuJob> {
        if let Some(u) = self.user_queue.pop_front() {
            if self.user_queue.is_empty() {
                self.background_paused = false;
            }
            return Some(u);
        }
        self.background_paused = false;
        self.background_queue.pop_front()
    }

    /// Checked between atomic micro-wave steps so background work yields immediately.
    pub fn should_yield_background(&self) -> bool {
        self.background_paused || !self.user_queue.is_empty()
    }

    pub fn pending_count(&self) -> usize {
        self.user_queue.len() + self.background_queue.len()
    }
}
