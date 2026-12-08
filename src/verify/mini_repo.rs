//! Localized multi-file mini-repo bug-fix and fault-localization benchmarks
//! (Zero-I/O Functional Core).
//!
//! Mirrors real coding-agent workflows (stack-trace fault localization + localized cross-file
//! patching across 3-4 cooperating modules) within a 3B-friendly token budget (<= 1,500 tokens).

use crate::eval::benchmark::{strip_think_block, EvalSplit};

/// Kind of localized mini-repo benchmark task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MiniRepoKind {
    /// Output exact `file:function` causing the failing test trace.
    FaultLocalization,
    /// Output a structured patch (`=== FILE: <name> ===`) fixing a cross-module Python bug.
    MultiFilePatch,
}

/// One self-contained multi-file mini-repo challenge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MiniRepoTask {
    pub id: &'static str,
    pub kind: MiniRepoKind,
    /// `(relative_filename, initial_file_contents)` materialized in `TempEvalDir`.
    pub files: &'static [(&'static str, &'static str)],
    /// Prompt shown to the model (contains the modules + failing test output).
    pub prompt: &'static str,
    /// For `FaultLocalization`: exact `file:function`. For `MultiFilePatch`: test file to run via `python3 -I`.
    pub expected_or_test: &'static str,
}

/// Parses structured `=== FILE: <path> ===` blocks from a model reply (stripping `<think>` and
/// optional markdown code fences). Rejects unsafe paths (`..`, leading `/`, backslashes).
pub fn parse_file_patches(response: &str) -> Option<Vec<(String, String)>> {
    let body = strip_think_block(response)?.trim();
    if body.is_empty() {
        return None;
    }
    let mut out: Vec<(String, String)> = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_lines: Vec<&str> = Vec::new();

    let flush = |name: &mut Option<String>, lines: &mut Vec<&str>, acc: &mut Vec<(String, String)>| {
        if let Some(fname) = name.take() {
            let raw = lines.join("\n");
            let trimmed = extract_fenced_code(&raw)
                .or_else(|| {
                    let fallback = strip_outer_fence(raw.trim());
                    (!fallback.is_empty()).then_some(fallback)
                })
                .unwrap_or("");
            if !trimmed.is_empty() {
                acc.push((fname, trimmed.to_string()));
            }
        }
        lines.clear();
    };

    for line in body.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("=== FILE:").and_then(|s| s.strip_suffix("===")) {
            flush(&mut cur_name, &mut cur_lines, &mut out);
            let fname = rest.trim();
            if is_safe_rel_filename(fname) {
                cur_name = Some(fname.to_string());
            }
        } else if cur_name.is_some() {
            cur_lines.push(line);
        }
    }
    flush(&mut cur_name, &mut cur_lines, &mut out);
    (!out.is_empty()).then_some(out)
}

fn is_safe_rel_filename(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('/')
        && !name.contains("..")
        && !name.contains('\\')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '/'))
}

/// Extracts the first fenced code block from a file body, allowing the model to put an
/// explanation before the fence. Returns None when no fenced block is present.
fn extract_fenced_code(raw: &str) -> Option<&str> {
    let start = raw.find("```")?;
    let after = &raw[start + 3..];
    let after = after
        .strip_prefix("python")
        .or_else(|| after.strip_prefix("rust"))
        .unwrap_or(after);
    let end = after.find("```").unwrap_or(after.len());
    let code = after[..end].trim();
    (!code.is_empty()).then_some(code)
}

fn strip_outer_fence(s: &str) -> &str {
    let trimmed = s.trim();
    if let Some(after) = trimmed.strip_prefix("```") {
        let after = match after.find('\n') {
            Some(nl) => &after[nl + 1..],
            None => after,
        };
        let inner = match after.find("```") {
            Some(end) => &after[..end],
            None => after,
        };
        return inner.trim();
    }
    // Handle case where the entire reply was wrapped in one outer ```...``` fence
    // so only the closing ``` landed inside the final file block.
    trimmed.strip_suffix("```").unwrap_or(trimmed).trim()
}

/// Disjoint 6-task `Validation` mini-repo suite (3 fault-localization + 3 multi-file Python patches).
pub fn val_mini_repo_tasks() -> Vec<MiniRepoTask> {
    vec![
        // --- Fault Localization (3) ---
        MiniRepoTask {
            id: "repo-val-loc-discount",
            kind: MiniRepoKind::FaultLocalization,
            files: &[],
            prompt: "Repository files:\n=== FILE: pricing.py ===\ndef apply_discount(price, pct):\n    return price * (1 - pct)\n=== FILE: cart.py ===\nfrom pricing import apply_discount\ndef checkout_total(items, pct):\n    return sum(apply_discount(p, pct) for p in items)\n=== FILE: api.py ===\nfrom cart import checkout_total\ndef handle_order(req):\n    return checkout_total(req['prices'], req['pct'])\n\nTest failure: handle_order({'prices': [100], 'pct': 20}) returned -1900 instead of 80 (pct is 0..100, not 0..1).\nWhich `file:function` contains the bug? Reply with only `file:function`.",
            expected_or_test: "pricing.py:apply_discount",
        },
        MiniRepoTask {
            id: "repo-val-loc-cache",
            kind: MiniRepoKind::FaultLocalization,
            files: &[],
            prompt: "Repository files:\n=== FILE: keygen.py ===\ndef make_key(ns, name):\n    return f'{ns}:{name.strip().lower()}'\n=== FILE: store.py ===\nclass Cache:\n    def __init__(self): self.data = {}\n    def put(self, k, v): self.data[k] = v\n    def get(self, k): return self.data.get(k.upper())\n=== FILE: service.py ===\nfrom keygen import make_key\ndef fetch(cache, ns, name):\n    return cache.get(make_key(ns, name))\n\nTest failure: cache.put('app:user', 42); fetch(cache, 'app', 'User') returned None instead of 42.\nWhich `file:function` contains the bug? Reply with only `file:function`.",
            expected_or_test: "store.py:get",
        },
        MiniRepoTask {
            id: "repo-val-loc-pagination",
            kind: MiniRepoKind::FaultLocalization,
            files: &[],
            prompt: "Repository files:\n=== FILE: slice_util.py ===\ndef page_bounds(page, size):\n    start = page * size\n    return start, start + size\n=== FILE: repo.py ===\nfrom slice_util import page_bounds\ndef list_items(items, page, size):\n    lo, hi = page_bounds(page, size)\n    return items[lo:hi]\n\nTest failure: 1-indexed page=1, size=2 on ['a','b','c','d'] returned ['c','d'] instead of ['a','b'].\nWhich `file:function` contains the bug? Reply with only `file:function`.",
            expected_or_test: "slice_util.py:page_bounds",
        },
        // --- Multi-File Python Patches (3) ---
        MiniRepoTask {
            id: "repo-val-patch-tax",
            kind: MiniRepoKind::MultiFilePatch,
            files: &[
                ("rates.py", "def tax_rate(region):\n    return {'US': 0.08, 'EU': 0.20}.get(region, 0.0)\n"),
                ("invoice.py", "from rates import tax_rate\ndef total_cents(subtotal, region):\n    return int(round(subtotal * tax_rate(region)))\n"),
            ],
            prompt: "Fix the bug in this 2-file Python repo so `total_cents(1000, 'US') == 1080` and `total_cents(1000, 'OTHER') == 1000`:\n=== FILE: rates.py ===\ndef tax_rate(region):\n    return {'US': 0.08, 'EU': 0.20}.get(region, 0.0)\n=== FILE: invoice.py ===\nfrom rates import tax_rate\ndef total_cents(subtotal, region):\n    return int(round(subtotal * tax_rate(region)))\n\nReply with the fixed file using `=== FILE: invoice.py ===` followed by the Python code.",
            expected_or_test: "from invoice import total_cents\nassert total_cents(1000, 'US') == 1080\nassert total_cents(1000, 'EU') == 1200\nassert total_cents(1000, 'OTHER') == 1000\n",
        },
        MiniRepoTask {
            id: "repo-val-patch-normalize",
            kind: MiniRepoKind::MultiFilePatch,
            files: &[
                ("norm.py", "def clean_tag(tag):\n    return tag.strip()\n"),
                ("index.py", "from norm import clean_tag\ndef unique_tags(tags):\n    seen = []\n    for t in tags:\n        c = clean_tag(t)\n        if c and c not in seen:\n            seen.append(c)\n    return seen\n"),
            ],
            prompt: "Fix the bug in this 2-file Python repo so `unique_tags([' Rust ', 'rust', 'PYTHON'])` returns `['rust', 'python']` (case-insensitive deduplication, lowercase output):\n=== FILE: norm.py ===\ndef clean_tag(tag):\n    return tag.strip()\n=== FILE: index.py ===\nfrom norm import clean_tag\ndef unique_tags(tags):\n    seen = []\n    for t in tags:\n        c = clean_tag(t)\n        if c and c not in seen:\n            seen.append(c)\n    return seen\n\nReply with the fixed file using `=== FILE: norm.py ===` followed by the Python code.",
            expected_or_test: "from index import unique_tags\nassert unique_tags([' Rust ', 'rust', 'PYTHON', '  ']) == ['rust', 'python']\nassert unique_tags([]) == []\n",
        },
        MiniRepoTask {
            id: "repo-val-patch-ledger",
            kind: MiniRepoKind::MultiFilePatch,
            files: &[
                ("account.py", "class Account:\n    def __init__(self, bal=0): self.bal = bal\n    def deposit(self, amt): self.bal += amt\n    def withdraw(self, amt): self.bal += amt\n"),
                ("transfer.py", "def move(src, dst, amt):\n    if amt <= 0 or src.bal < amt: return False\n    src.withdraw(amt)\n    dst.deposit(amt)\n    return True\n"),
            ],
            prompt: "Fix the bug in this 2-file Python repo so `move(a, b, 30)` subtracts 30 from `a` and adds 30 to `b`:\n=== FILE: account.py ===\nclass Account:\n    def __init__(self, bal=0): self.bal = bal\n    def deposit(self, amt): self.bal += amt\n    def withdraw(self, amt): self.bal += amt\n=== FILE: transfer.py ===\ndef move(src, dst, amt):\n    if amt <= 0 or src.bal < amt: return False\n    src.withdraw(amt)\n    dst.deposit(amt)\n    return True\n\nReply with the fixed file using `=== FILE: account.py ===` followed by the Python code.",
            expected_or_test: "from account import Account\nfrom transfer import move\na, b = Account(100), Account(20)\nassert move(a, b, 30) is True\nassert a.bal == 70 and b.bal == 50\nassert move(a, b, 999) is False\n",
        },
    ]
}

/// Disjoint 6-task `LockedTest` mini-repo suite (3 fault-localization + 3 multi-file Python patches).
pub fn locked_test_mini_repo_tasks() -> Vec<MiniRepoTask> {
    vec![
        // --- Fault Localization (3) ---
        MiniRepoTask {
            id: "repo-test-loc-retry",
            kind: MiniRepoKind::FaultLocalization,
            files: &[],
            prompt: "Repository files:\n=== FILE: backoff.py ===\ndef delay_ms(attempt):\n    return 100 * (2 ** attempt)\n=== FILE: client.py ===\nfrom backoff import delay_ms\ndef total_wait(retries):\n    return sum(delay_ms(i) for i in range(1, retries))\n\nTest failure: total_wait(3) returned 600 instead of 700 (attempts should be 0, 1, 2 -> 100+200+400=700).\nWhich `file:function` contains the bug? Reply with only `file:function`.",
            expected_or_test: "client.py:total_wait",
        },
        MiniRepoTask {
            id: "repo-test-loc-auth",
            kind: MiniRepoKind::FaultLocalization,
            files: &[],
            prompt: "Repository files:\n=== FILE: token.py ===\ndef is_expired(now, exp):\n    return now < exp\n=== FILE: guard.py ===\nfrom token import is_expired\ndef allow_request(now, exp):\n    return not is_expired(now, exp)\n\nTest failure: allow_request(now=100, exp=200) returned False for a valid non-expired token.\nWhich `file:function` contains the bug? Reply with only `file:function`.",
            expected_or_test: "token.py:is_expired",
        },
        MiniRepoTask {
            id: "repo-test-loc-config",
            kind: MiniRepoKind::FaultLocalization,
            files: &[],
            prompt: "Repository files:\n=== FILE: parser.py ===\ndef parse_bool(val):\n    return bool(val)\n=== FILE: settings.py ===\nfrom parser import parse_bool\ndef debug_enabled(env):\n    return parse_bool(env.get('DEBUG', 'false'))\n\nTest failure: debug_enabled({'DEBUG': 'false'}) returned True instead of False.\nWhich `file:function` contains the bug? Reply with only `file:function`.",
            expected_or_test: "parser.py:parse_bool",
        },
        // --- Multi-File Python Patches (3) ---
        MiniRepoTask {
            id: "repo-test-patch-clamp",
            kind: MiniRepoKind::MultiFilePatch,
            files: &[
                ("limits.py", "def bound(val, lo, hi):\n    return min(lo, max(hi, val))\n"),
                ("slider.py", "from limits import bound\ndef set_volume(v):\n    return bound(v, 0, 100)\n"),
            ],
            prompt: "Fix the bug in this 2-file Python repo so `set_volume(50) == 50`, `set_volume(-5) == 0`, `set_volume(150) == 100`:\n=== FILE: limits.py ===\ndef bound(val, lo, hi):\n    return min(lo, max(hi, val))\n=== FILE: slider.py ===\nfrom limits import bound\ndef set_volume(v):\n    return bound(v, 0, 100)\n\nReply with the fixed file using `=== FILE: limits.py ===` followed by the Python code.",
            expected_or_test: "from slider import set_volume\nassert set_volume(50) == 50\nassert set_volume(-5) == 0\nassert set_volume(150) == 100\n",
        },
        MiniRepoTask {
            id: "repo-test-patch-merge",
            kind: MiniRepoKind::MultiFilePatch,
            files: &[
                ("cfg.py", "def merge_cfg(defaults, overrides):\n    out = dict(overrides)\n    out.update(defaults)\n    return out\n"),
                ("app.py", "from cfg import merge_cfg\ndef load_port(user_cfg):\n    return merge_cfg({'port': 8080, 'host': 'localhost'}, user_cfg)['port']\n"),
            ],
            prompt: "Fix the precedence bug in this 2-file Python repo so `overrides` take precedence over `defaults` (`load_port({'port': 9000}) == 9000`):\n=== FILE: cfg.py ===\ndef merge_cfg(defaults, overrides):\n    out = dict(overrides)\n    out.update(defaults)\n    return out\n=== FILE: app.py ===\nfrom cfg import merge_cfg\ndef load_port(user_cfg):\n    return merge_cfg({'port': 8080, 'host': 'localhost'}, user_cfg)['port']\n\nReply with the fixed file using `=== FILE: cfg.py ===` followed by the Python code.",
            expected_or_test: "from app import load_port\nassert load_port({'port': 9000}) == 9000\nassert load_port({}) == 8080\n",
        },
        MiniRepoTask {
            id: "repo-test-patch-queue",
            kind: MiniRepoKind::MultiFilePatch,
            files: &[
                ("q.py", "class Fifo:\n    def __init__(self): self.buf = []\n    def push(self, x): self.buf.append(x)\n    def pop(self): return self.buf.pop() if self.buf else None\n"),
                ("worker.py", "from q import Fifo\ndef drain(items):\n    f = Fifo()\n    for x in items: f.push(x)\n    out = []\n    while (v := f.pop()) is not None: out.append(v)\n    return out\n"),
            ],
            prompt: "Fix the FIFO ordering bug in this 2-file Python repo so `drain([1, 2, 3]) == [1, 2, 3]`:\n=== FILE: q.py ===\nclass Fifo:\n    def __init__(self): self.buf = []\n    def push(self, x): self.buf.append(x)\n    def pop(self): return self.buf.pop() if self.buf else None\n=== FILE: worker.py ===\nfrom q import Fifo\ndef drain(items):\n    f = Fifo()\n    for x in items: f.push(x)\n    out = []\n    while (v := f.pop()) is not None: out.append(v)\n    return out\n\nReply with the fixed file using `=== FILE: q.py ===` followed by the Python code.",
            expected_or_test: "from worker import drain\nassert drain([1, 2, 3]) == [1, 2, 3]\nassert drain([]) == []\n",
        },
    ]
}

/// Returns the disjoint mini-repo tasks for `split`.
pub fn mini_repo_tasks_for_split(split: EvalSplit) -> Vec<MiniRepoTask> {
    match split {
        EvalSplit::Train => Vec::new(),
        EvalSplit::Validation => val_mini_repo_tasks(),
        EvalSplit::LockedTest => locked_test_mini_repo_tasks(),
        EvalSplit::AllHeldOut => {
            let mut all = val_mini_repo_tasks();
            all.extend(locked_test_mini_repo_tasks());
            all
        }
    }
}
