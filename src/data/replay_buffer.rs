//! Prioritized Surprise Replay Buffer (training-only, never read at inference).

use crate::types::PreferencePair;

/// Training-only experience buffer that oversamples past mastered tasks whose
/// loss/surprise is starting to creep up, preventing forgetting in 6-8 pair batches.
#[derive(Debug, Default, Clone)]
pub struct PrioritizedReplayBuffer {
    items: Vec<PreferencePair>,
    capacity: usize,
}

impl PrioritizedReplayBuffer {
    pub fn new(capacity: usize) -> Self {
        Self {
            items: Vec::new(),
            capacity: capacity.max(1),
        }
    }

    pub fn push(&mut self, pair: PreferencePair) {
        if self.items.len() >= self.capacity {
            // Evict the lowest-surprise mastered item.
            if let Some((min_idx, _)) = self
                .items
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.surprise.total_cmp(&b.surprise))
            {
                self.items.swap_remove(min_idx);
            }
        }
        self.items.push(pair);
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Updates a task's forgetting surprise after a micro-wave check.
    pub fn update_surprise(&mut self, task_id: &str, new_surprise: f32) -> bool {
        if let Some(item) = self.items.iter_mut().find(|p| p.task_id == task_id) {
            item.surprise = new_surprise.max(0.0);
            return true;
        }
        false
    }

    /// Removes quarantined/poisoned task IDs so rolled-back bad batches are never
    /// immediately replayed in an infinite regression loop.
    pub fn quarantine_tasks(&mut self, task_ids: &[String]) -> usize {
        let before = self.items.len();
        self.items.retain(|p| !task_ids.iter().any(|id| id == &p.task_id));
        before - self.items.len()
    }

    /// Samples up to `batch_size` pairs prioritized by descending surprise.
    pub fn sample_prioritized(&self, batch_size: usize) -> Vec<PreferencePair> {
        let mut ranked: Vec<&PreferencePair> = self.items.iter().collect();
        ranked.sort_by(|a, b| {
            b.surprise
                .total_cmp(&a.surprise)
                .then_with(|| a.task_id.cmp(&b.task_id))
        });
        ranked.into_iter().take(batch_size).cloned().collect()
    }
}
