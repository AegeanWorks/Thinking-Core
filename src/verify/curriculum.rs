//! Self-curriculum ZPD frontier filter (20%-70%), structural AST/token dedup,
//! and mutation sanity checks (anti-gaming).

use std::collections::HashSet;

/// Zone of Proximal Development (ZPD) frontier filter: accepts only tasks where
/// current pass rate lies strictly inside `[min_rate, max_rate]` (default 0.20..=0.70).
pub fn is_in_zpd_frontier(passed_rollouts: usize, total_rollouts: usize) -> bool {
    if total_rollouts == 0 {
        return false;
    }
    let rate = passed_rollouts as f32 / total_rollouts as f32;
    (0.20..=0.70).contains(&rate)
}

/// Computes a structural fingerprint of code/prompt text by normalizing identifiers
/// and whitespace (catches renamed-variable duplicate curriculum tasks).
pub fn structural_fingerprint(source: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut in_ident = false;
    for ch in source.chars() {
        let byte = if ch.is_ascii_alphanumeric() || ch == '_' {
            if in_ident {
                continue;
            }
            in_ident = true;
            b'I'
        } else if ch.is_whitespace() {
            in_ident = false;
            continue;
        } else {
            in_ident = false;
            ch as u8
        };
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Tracks seen structural fingerprints to reject duplicate self-generated tasks.
#[derive(Debug, Default)]
pub struct CurriculumFilter {
    seen: HashSet<u64>,
}

impl CurriculumFilter {
    pub fn new() -> Self {
        Self {
            seen: HashSet::new(),
        }
    }

    /// Accepts a candidate curriculum task only if:
    /// 1. It passes mutation sanity (`dummy_passed == false` — test fails on empty/dummy code),
    /// 2. Its rollout pass rate is in the 20%-70% ZPD frontier, and
    /// 3. Its structural fingerprint has not been seen before.
    pub fn accept_candidate(
        &mut self,
        source_or_prompt: &str,
        dummy_passed: bool,
        passed_rollouts: usize,
        total_rollouts: usize,
    ) -> Result<(), &'static str> {
        if dummy_passed {
            return Err("rejected: mutation sanity failed (dummy solution passed test)");
        }
        if !is_in_zpd_frontier(passed_rollouts, total_rollouts) {
            return Err("rejected: outside 20%-70% ZPD frontier");
        }
        let fp = structural_fingerprint(source_or_prompt);
        if !self.seen.insert(fp) {
            return Err("rejected: structural duplicate task");
        }
        Ok(())
    }
}
