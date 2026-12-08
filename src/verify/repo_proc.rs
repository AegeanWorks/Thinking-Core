//! Procedural multi-file mini-repo tasks for the supplemental capability suite.
//!
//! Four families (fault localization, precedence merge, FIFO ordering, normalization) are generated
//! from deterministic templates. The tasks are supplemental: they are not part of frozen
//! benchmark v1 and use the repo-proc- ID prefix.

use crate::verify::mini_repo::{MiniRepoKind, MiniRepoTask};

/// Owned procedural mini-repo task. Convert to the static eval task with 'into_static'.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedMiniRepoTask {
    pub id: String,
    pub kind: MiniRepoKind,
    pub files: Vec<(String, String)>,
    pub prompt: String,
    pub expected_or_test: String,
    /// A response that passes the verifier; used by the ignored reference test.
    pub reference_response: String,
}

impl OwnedMiniRepoTask {
    /// Leaks the owned strings once so the existing static 'MiniRepoTask' eval path can use them.
    /// Intended for one-shot CLI evaluation, not long-running daemons.
    pub fn into_static(self) -> MiniRepoTask {
        let id: &'static str = Box::leak(self.id.into_boxed_str());
        let prompt: &'static str = Box::leak(self.prompt.into_boxed_str());
        let expected: &'static str = Box::leak(self.expected_or_test.into_boxed_str());
        let files_vec: Vec<(&'static str, &'static str)> = self
            .files
            .into_iter()
            .map(|(name, body)| {
                let name: &'static str = Box::leak(name.into_boxed_str());
                let body: &'static str = Box::leak(body.into_boxed_str());
                (name, body)
            })
            .collect();
        let files: &'static [(&'static str, &'static str)] =
            Box::leak(files_vec.into_boxed_slice());
        MiniRepoTask {
            id,
            kind: self.kind,
            files,
            prompt,
            expected_or_test: expected,
        }
    }
}

/// Generates 'count' deterministic supplemental repo tasks starting at 'offset'.
/// Families cycle: fault localization, precedence merge, FIFO ordering, normalization.
pub fn procedural_repo_tasks(offset: usize, count: usize) -> Vec<OwnedMiniRepoTask> {
    (0..count)
        .map(|i| {
            let seed = offset.wrapping_add(i);
            let variant = seed / 4;
            match seed % 4 {
                0 => fault_localization_task(seed, variant),
                1 => precedence_merge_task(seed, variant),
                2 => fifo_order_task(seed, variant),
                _ => normalization_task(seed, variant),
            }
        })
        .collect()
}

fn fault_localization_task(seed: usize, variant: usize) -> OwnedMiniRepoTask {
    let (prompt, expected) = match variant % 3 {
        0 => {
            let price = 100 + 20 * variant as i32;
            let pct = 10 + 5 * variant as i32;
            let got = price * (1 - pct);
            let expected = price * (100 - pct) / 100;
            (
                format!(
                    "Repository files:\n=== FILE: pricing.py ===\ndef apply_discount(price, pct):\n    return price * (1 - pct)\n=== FILE: cart.py ===\nfrom pricing import apply_discount\ndef checkout_total(items, pct):\n    return sum(apply_discount(p, pct) for p in items)\n\nTest failure: checkout_total([{price}], {pct}) returned {got} instead of {expected} (pct is 0..100, not 0..1).\nWhich 'file:function' contains the bug? Reply with only 'file:function'."
                ),
                "pricing.py:apply_discount",
            )
        }
        1 => {
            let value = 40 + variant as i32;
            (
                format!(
                    "Repository files:\n=== FILE: keygen.py ===\ndef make_key(ns, name):\n    return f'{{ns}}:{{name.strip().lower()}}'\n=== FILE: store.py ===\nclass Cache:\n    def __init__(self): self.data = {{}}\n    def put(self, k, v): self.data[k] = v\n    def get(self, k): return self.data.get(k.upper())\n=== FILE: service.py ===\nfrom keygen import make_key\ndef fetch(cache, ns, name):\n    return cache.get(make_key(ns, name))\n\nTest failure: cache.put('app:user', {value}); fetch(cache, 'app', 'User') returned None instead of {value}.\nWhich 'file:function' contains the bug? Reply with only 'file:function'."
                ),
                "store.py:get",
            )
        }
        _ => {
            let page = 1 + (variant % 2) as i32;
            let size = 2 + (variant % 2) as i32;
            let items = ["a", "b", "c", "d", "e", "f"].to_vec();
            let lo = ((page - 1) * size) as usize;
            let hi = (lo + size as usize).min(items.len());
            let expected_items = items[lo..hi].to_vec();
            let got_lo = (page * size) as usize;
            let got_items = if got_lo < items.len() {
                items[got_lo..].to_vec()
            } else {
                Vec::new()
            };
            (
                format!(
                    "Repository files:\n=== FILE: slice_util.py ===\ndef page_bounds(page, size):\n    start = page * size\n    return start, start + size\n=== FILE: repo.py ===\nfrom slice_util import page_bounds\ndef list_items(items, page, size):\n    lo, hi = page_bounds(page, size)\n    return items[lo:hi]\n\nTest failure: 1-indexed page={page}, size={size} on {items:?} returned {got_items:?} instead of {expected_items:?}.\nWhich 'file:function' contains the bug? Reply with only 'file:function'."
                ),
                "slice_util.py:page_bounds",
            )
        }
    };
    OwnedMiniRepoTask {
        id: format!("repo-proc-loc-{seed}"),
        kind: MiniRepoKind::FaultLocalization,
        files: Vec::new(),
        prompt,
        expected_or_test: expected.to_string(),
        reference_response: expected.to_string(),
    }
}

fn precedence_merge_task(seed: usize, variant: usize) -> OwnedMiniRepoTask {
    let key = ["port", "timeout", "debug", "workers", "retries", "region"][variant % 6];
    let default_value = 8000 + (variant as i32 * 100);
    let override_value = 9000 + (variant as i32 * 100);
    let cfg_buggy = "def merge_cfg(defaults, overrides):\n    out = dict(overrides)\n    out.update(defaults)\n    return out\n";
    let cfg_fixed = "def merge_cfg(defaults, overrides):\n    out = dict(defaults)\n    out.update(overrides)\n    return out\n";
    let app = format!(
        "from cfg import merge_cfg\ndef load_{key}(user_cfg):\n    return merge_cfg({{'{key}': {default_value}}}, user_cfg)['{key}']\n"
    );
    let prompt = format!(
        "Fix the precedence bug in this 2-file Python repo so 'overrides' take precedence over 'defaults' ('load_{key}({{'{key}': {override_value}}}) == {override_value}'):\n=== FILE: cfg.py ===\n{cfg_buggy}=== FILE: app.py ===\n{app}\nReply with the fixed file using === FILE: cfg.py === followed by the Python code."
    );
    let test = format!(
        "from app import load_{key}\nassert load_{key}({{'{key}': {override_value}}}) == {override_value}\nassert load_{key}({{}}) == {default_value}\n"
    );
    OwnedMiniRepoTask {
        id: format!("repo-proc-merge-{seed}"),
        kind: MiniRepoKind::MultiFilePatch,
        files: vec![
            ("cfg.py".to_string(), cfg_buggy.to_string()),
            ("app.py".to_string(), app),
        ],
        prompt,
        expected_or_test: test,
        reference_response: format!("=== FILE: cfg.py ===\n{cfg_fixed}"),
    }
}

fn fifo_order_task(seed: usize, variant: usize) -> OwnedMiniRepoTask {
    let items: Vec<i32> = (0..3).map(|i| (variant as i32 + 1) * 10 + i).collect();
    let items_literal = format!("{items:?}");
    let q_buggy = "class Fifo:\n    def __init__(self): self.buf = []\n    def push(self, x): self.buf.append(x)\n    def pop(self): return self.buf.pop() if self.buf else None\n";
    let q_fixed = "class Fifo:\n    def __init__(self): self.buf = []\n    def push(self, x): self.buf.append(x)\n    def pop(self): return self.buf.pop(0) if self.buf else None\n";
    let worker = "from q import Fifo\ndef drain(items):\n    f = Fifo()\n    for x in items: f.push(x)\n    out = []\n    while (v := f.pop()) is not None: out.append(v)\n    return out\n";
    let prompt = format!(
        "Fix the FIFO ordering bug in this 2-file Python repo so 'drain({items_literal}) == {items_literal}':\n=== FILE: q.py ===\n{q_buggy}=== FILE: worker.py ===\n{worker}\nReply with the fixed file using === FILE: q.py === followed by the Python code."
    );
    let test = format!(
        "from worker import drain\nassert drain({items_literal}) == {items_literal}\nassert drain([]) == []\n"
    );
    OwnedMiniRepoTask {
        id: format!("repo-proc-queue-{seed}"),
        kind: MiniRepoKind::MultiFilePatch,
        files: vec![
            ("q.py".to_string(), q_buggy.to_string()),
            ("worker.py".to_string(), worker.to_string()),
        ],
        prompt,
        expected_or_test: test,
        reference_response: format!("=== FILE: q.py ===\n{q_fixed}"),
    }
}

fn normalization_task(seed: usize, variant: usize) -> OwnedMiniRepoTask {
    let tag_sets: [Vec<&str>; 6] = [
        vec![" Rust ", "rust", "PYTHON", "  "],
        vec![" Alpha ", "alpha", "Beta", ""],
        vec![" Data ", "data", "ML", "  "],
        vec![" Java ", "java", "GO", " "],
        vec![" C++ ", "c++", "RUST", ""],
        vec![" Node ", "node", "PY", "  "],
    ];
    let tags = tag_sets[variant % tag_sets.len()].clone();
    let mut expected: Vec<String> = Vec::new();
    for tag in &tags {
        let cleaned = tag.trim().to_lowercase();
        if !cleaned.is_empty() && !expected.contains(&cleaned) {
            expected.push(cleaned);
        }
    }
    let tags_literal = format!("{tags:?}");
    let expected_literal = format!("{expected:?}");
    let norm_buggy = "def clean_tag(tag):\n    return tag.strip()\n";
    let norm_fixed = "def clean_tag(tag):\n    return tag.strip().lower()\n";
    let index = "from norm import clean_tag\ndef unique_tags(tags):\n    seen = []\n    for t in tags:\n        c = clean_tag(t)\n        if c and c not in seen:\n            seen.append(c)\n    return seen\n";
    let prompt = format!(
        "Fix the normalization bug in this 2-file Python repo so 'unique_tags({tags_literal})' returns '{expected_literal}' (case-insensitive deduplication, lowercase output):\n=== FILE: norm.py ===\n{norm_buggy}=== FILE: index.py ===\n{index}\nReply with the fixed file using === FILE: norm.py === followed by the Python code."
    );
    let test = format!(
        "from index import unique_tags\nassert unique_tags({tags_literal}) == {expected_literal}\nassert unique_tags([]) == []\n"
    );
    OwnedMiniRepoTask {
        id: format!("repo-proc-norm-{seed}"),
        kind: MiniRepoKind::MultiFilePatch,
        files: vec![
            ("norm.py".to_string(), norm_buggy.to_string()),
            ("index.py".to_string(), index.to_string()),
        ],
        prompt,
        expected_or_test: test,
        reference_response: format!("=== FILE: norm.py ===\n{norm_fixed}"),
    }
}
