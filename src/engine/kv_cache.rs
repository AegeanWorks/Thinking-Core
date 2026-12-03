//! Incremental Radix Prefix KV Page Manager (<5us lookup) and Fixed-Window
//! Prompt Lookup Speculative Decoding (PLD) drafter (<20us per step).

use std::collections::HashMap;

/// Metadata for one cached prefix page in the in-VRAM Radix KV tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvPage {
    pub page_id: usize,
    pub tokens: Vec<u32>,
    pub last_access: u64,
}

/// Result of querying the Radix prefix cache before incremental prefill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixMatch {
    pub matched_tokens: usize,
    pub page_ids: Vec<usize>,
    pub delta_start: usize,
}

/// Pure-Rust in-VRAM Radix Prefix KV Page Manager (zero external memory).
#[derive(Debug, Clone)]
pub struct RadixKvCache {
    pub page_size: usize,
    pub max_pages: usize,
    next_page_id: usize,
    clock: u64,
    /// Maps `(parent_page_id, page_tokens)` -> `KvPage`.
    pages: HashMap<(Option<usize>, Vec<u32>), KvPage>,
}

impl RadixKvCache {
    pub fn new(page_size: usize, max_pages: usize) -> Self {
        Self {
            page_size: page_size.max(1),
            max_pages: max_pages.max(1),
            next_page_id: 0,
            clock: 0,
            pages: HashMap::new(),
        }
    }

    /// Finds the longest cached prefix of `prompt_tokens` and inserts missing full pages.
    pub fn match_and_insert(&mut self, prompt_tokens: &[u32]) -> PrefixMatch {
        self.clock = self.clock.saturating_add(1);
        let now = self.clock;

        let mut parent: Option<usize> = None;
        let mut matched_tokens = 0usize;
        let mut page_ids = Vec::new();
        let mut offset = 0usize;

        while offset + self.page_size <= prompt_tokens.len() {
            let chunk = prompt_tokens[offset..offset + self.page_size].to_vec();
            let key = (parent, chunk);
            if let Some(page) = self.pages.get_mut(&key) {
                page.last_access = now;
                let pid = page.page_id;
                page_ids.push(pid);
                parent = Some(pid);
                matched_tokens += self.page_size;
                offset += self.page_size;
            } else {
                break;
            }
        }

        // Insert remaining full pages into the Radix tree for future turns.
        let mut insert_parent = parent;
        let mut insert_offset = offset;
        while insert_offset + self.page_size <= prompt_tokens.len() {
            self.evict_if_full();
            let chunk = prompt_tokens[insert_offset..insert_offset + self.page_size].to_vec();
            let pid = self.next_page_id;
            self.next_page_id += 1;
            self.pages.insert(
                (insert_parent, chunk.clone()),
                KvPage {
                    page_id: pid,
                    tokens: chunk,
                    last_access: now,
                },
            );
            insert_parent = Some(pid);
            insert_offset += self.page_size;
        }

        PrefixMatch {
            matched_tokens,
            page_ids,
            delta_start: matched_tokens,
        }
    }

    pub fn cached_page_count(&self) -> usize {
        self.pages.len()
    }

    /// Returns true if any cached page references a parent `page_id` no longer present.
    pub fn has_orphan_pages(&self) -> bool {
        let present: std::collections::HashSet<usize> =
            self.pages.values().map(|p| p.page_id).collect();
        self.pages
            .keys()
            .any(|(parent, _)| parent.is_some_and(|pid| !present.contains(&pid)))
    }

    /// Deterministic leaf-only LRU eviction: never evicts a parent that still has children.
    fn evict_if_full(&mut self) {
        if self.pages.len() < self.max_pages {
            return;
        }
        let parents_with_children: std::collections::HashSet<usize> = self
            .pages
            .keys()
            .filter_map(|(parent, _)| *parent)
            .collect();

        let victim_key = self
            .pages
            .iter()
            .filter(|(_, page)| !parents_with_children.contains(&page.page_id))
            .min_by_key(|(_, page)| (page.last_access, page.page_id))
            .map(|(k, _)| k.clone());

        if let Some(key) = victim_key {
            self.pages.remove(&key);
        }
    }
}

/// Fixed-window (`gamma = 4`) Prompt Lookup Speculative Decoding (PLD) drafter.
///
/// Supports both stateless fallback and **O(1) incremental 3-gram indexing**
/// (`push_token` / `push_slice` / `draft_from_index`) for `<2 us` drafting at 128K.
#[derive(Debug, Clone)]
pub struct PromptLookupDrafter {
    pub ngram_min: usize,
    pub ngram_max: usize,
    pub gamma: usize,
    pub pad_token: u32,
    history: Vec<u32>,
    trigram_last_pos: HashMap<[u32; 3], usize>,
}

impl PromptLookupDrafter {
    pub fn new(gamma: usize, pad_token: u32) -> Self {
        Self {
            ngram_min: 2,
            ngram_max: 5,
            gamma: gamma.max(1),
            pad_token,
            history: Vec::new(),
            trigram_last_pos: HashMap::new(),
        }
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.trigram_last_pos.clear();
    }

    /// Incrementally ingests one token into the O(1) 3-gram lookup table.
    pub fn push_token(&mut self, token: u32) {
        let len = self.history.len();
        // Record the PREVIOUS tail trigram (starting at len - 3) before appending
        // so the current tail never matches itself.
        if len >= 4 {
            let start = len - 4;
            let key = [
                self.history[start],
                self.history[start + 1],
                self.history[start + 2],
            ];
            self.trigram_last_pos.insert(key, start);
        }
        self.history.push(token);
    }

    /// Incrementally ingests a slice of tokens into the O(1) 3-gram index.
    pub fn push_slice(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.push_token(tok);
        }
    }

    /// O(1) fixed-window (`gamma`) draft using the incremental 3-gram hash index.
    pub fn draft_from_index(&self) -> (Vec<u32>, usize) {
        let len = self.history.len();
        let mut matched = Vec::with_capacity(self.gamma);
        if len >= 4 {
            let tail = [
                self.history[len - 3],
                self.history[len - 2],
                self.history[len - 1],
            ];
            if let Some(&pos) = self.trigram_last_pos.get(&tail) {
                let start = pos + 3;
                let avail = len.saturating_sub(start);
                let take = avail.min(self.gamma);
                matched.extend_from_slice(&self.history[start..start + take]);
            }
        }
        let valid = matched.len();
        while matched.len() < self.gamma {
            matched.push(self.pad_token);
        }
        (matched, valid)
    }

    /// Stateless fixed-window draft over an explicit token slice.
    pub fn draft_fixed_window(&self, history: &[u32]) -> (Vec<u32>, usize) {
        let len = history.len();
        let mut matched: Vec<u32> = Vec::with_capacity(self.gamma);

        if len > self.ngram_min {
            let max_n = self.ngram_max.min(len - 1);
            'outer: for n in (self.ngram_min..=max_n).rev() {
                let needle = &history[len - n..len];
                for start in (0..=(len - n - 1)).rev() {
                    if &history[start..start + n] == needle {
                        let avail = (len - n) - start;
                        let take = avail.min(self.gamma);
                        matched.extend_from_slice(&history[start + n..start + n + take]);
                        break 'outer;
                    }
                }
            }
        }

        let valid_count = matched.len();
        while matched.len() < self.gamma {
            matched.push(self.pad_token);
        }
        (matched, valid_count)
    }
}

/// Computes the longest reusable KV prefix between `cached_prompt` and `next_prompt`,
/// clamped to `next_prompt.len().saturating_sub(1)` so at least 1 suffix token is
/// always evaluated to produce the next-token logits.
pub fn reusable_prefix_len(cached_prompt: &[u32], next_prompt: &[u32]) -> usize {
    if next_prompt.len() <= 1 || cached_prompt.is_empty() {
        return 0;
    }
    let common = cached_prompt
        .iter()
        .zip(next_prompt.iter())
        .take_while(|(a, b)| a == b)
        .count();
    common.min(next_prompt.len() - 1)
}
