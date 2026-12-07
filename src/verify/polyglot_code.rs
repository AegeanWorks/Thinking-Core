//! Pure-Rust verifiable polyglot (Python, C++20, structural HTML) coding benchmark tasks
//! and code-block extractor (Zero-I/O Functional Core).
//!
//! Subprocess execution (`python3`, `g++`/`clang++`) lives strictly in `src/shell/eval_runner.rs`.

use crate::eval::benchmark::{strip_think_block, EvalSplit};

/// Supported polyglot coding languages with objective sandboxed verifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolyglotLang {
    Python,
    Cpp,
    Html,
}

impl PolyglotLang {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Cpp => "cpp",
            Self::Html => "html",
        }
    }

    pub fn fence_tags(self) -> &'static [&'static str] {
        match self {
            Self::Python => &["python", "python3", "py"],
            Self::Cpp => &["cpp", "c++", "cxx", "cc"],
            Self::Html => &["html", "htm"],
        }
    }
}

/// One self-contained Python, C++20, or structural HTML challenge paired with an objective harness.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolyglotTask {
    pub id: &'static str,
    pub lang: PolyglotLang,
    pub prompt: &'static str,
    pub test_harness: &'static str,
}

/// Extracts source code for `lang` from a model response (stripping any `<think>...</think>` block).
///
/// Scans all fenced blocks case-insensitively with exact language-token matching, preferring the
/// **last** non-empty block matching `lang` (so bug-fix responses that quote the original code first
/// extract the final fix), then the last non-empty generic fenced block, then raw body text.
pub fn extract_fenced_code(response: &str, lang: PolyglotLang) -> Option<String> {
    let body = strip_think_block(response)?.trim();
    if body.is_empty() {
        return None;
    }
    let tags = lang.fence_tags();
    let mut last_lang_match: Option<String> = None;
    let mut last_any_block: Option<String> = None;
    let mut saw_fence = false;
    let mut rest = body;

    while let Some(open_idx) = rest.find("```") {
        saw_fence = true;
        let after_open = &rest[open_idx + 3..];
        let (header, code_start) = match after_open.find('\n') {
            Some(nl) => (&after_open[..nl], &after_open[nl + 1..]),
            None => (after_open, ""),
        };
        let (code_slice, next_rest) = match code_start.find("```") {
            Some(close_idx) => (&code_start[..close_idx], &code_start[close_idx + 3..]),
            None => (code_start, ""),
        };
        let lang_tok = header
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        let trimmed = code_slice.trim();
        if !trimmed.is_empty() {
            if tags.contains(&lang_tok.as_str()) {
                last_lang_match = Some(trimmed.to_string());
            }
            last_any_block = Some(trimmed.to_string());
        }
        rest = next_rest;
    }

    if let Some(matched) = last_lang_match {
        return Some(matched);
    }
    if let Some(any) = last_any_block {
        return Some(any);
    }
    if saw_fence {
        return None;
    }
    Some(body.to_string())
}

/// Disjoint 18-task `Train` polyglot suite (6 Python + 6 C++20 + 6 HTML), never in val/test.
pub fn train_polyglot_tasks() -> Vec<PolyglotTask> {
    vec![
        // --- Python (6) ---
        PolyglotTask {
            id: "train-py-flatten-once",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def flatten_once(nested):` that flattens one level of a list of lists. Reply with only the Python code.",
            test_harness: "assert flatten_once([[1, 2], [], [3]]) == [1, 2, 3]\nassert flatten_once([]) == []\n",
        },
        PolyglotTask {
            id: "train-py-word-freq",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def word_freq(text: str) -> dict:` returning lowercase word counts split on whitespace. Reply with only the Python code.",
            test_harness: "assert word_freq('Cat dog cat  DOG') == {'cat': 2, 'dog': 2}\nassert word_freq('   ') == {}\n",
        },
        PolyglotTask {
            id: "train-py-fix-mutable-default",
            lang: PolyglotLang::Python,
            prompt: "Fix the mutable default argument bug in this Python function:\n```python\ndef append_tag(tag, tags=[]):\n    tags.append(tag)\n    return tags\n```\nReply with only the fixed Python code.",
            test_harness: "a = append_tag('x')\nb = append_tag('y')\nassert a == ['x'] and b == ['y']\nassert append_tag('z', ['a']) == ['a', 'z']\n",
        },
        PolyglotTask {
            id: "train-py-chunk-list",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def chunk_list(items, size):` returning consecutive sublists of length `size` (empty list if `size <= 0`). Reply with only the Python code.",
            test_harness: "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]\nassert chunk_list([1, 2], 0) == []\n",
        },
        PolyglotTask {
            id: "train-py-invert-dict",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def invert_unique(d: dict) -> dict:` swapping keys and values. Reply with only the Python code.",
            test_harness: "assert invert_unique({'a': 1, 'b': 2}) == {1: 'a', 2: 'b'}\nassert invert_unique({}) == {}\n",
        },
        PolyglotTask {
            id: "train-py-running-avg",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def running_sum(nums):` returning the cumulative sum list of `nums`. Reply with only the Python code.",
            test_harness: "assert running_sum([2, -1, 5]) == [2, 1, 6]\nassert running_sum([]) == []\n",
        },
        // --- C++20 (6) ---
        PolyglotTask {
            id: "train-cpp-sum-even",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `long long sum_even(const std::vector<int>& nums)` returning the sum of all even elements. Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert(sum_even({1,2,3,4,6})==12); assert(sum_even({})==0); return 0; }\n",
        },
        PolyglotTask {
            id: "train-cpp-clamp-vec",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `std::vector<int> clamp_vec(std::vector<int> v, int lo, int hi)` clamping every element to `[lo, hi]`. Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert((clamp_vec({-5,3,20},0,10)==std::vector<int>{0,3,10})); return 0; }\n",
        },
        PolyglotTask {
            id: "train-cpp-count-gt",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `int count_gt(const std::vector<int>& v, int limit)` returning how many elements are strictly greater than `limit`. Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert(count_gt({1,5,3,7},3)==2); assert(count_gt({},0)==0); return 0; }\n",
        },
        PolyglotTask {
            id: "train-cpp-reverse-str",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `std::string rev_str(std::string s)` returning `s` reversed. Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <string>\nint main(){ assert(rev_str(\"hello\")==\"olleh\"); assert(rev_str(\"\")==\"\"); return 0; }\n",
        },
        PolyglotTask {
            id: "train-cpp-fix-unsigned-loop",
            lang: PolyglotLang::Cpp,
            prompt: "Fix the bug in this C++20 function so `int max_elem(const std::vector<int>& v)` returns the maximum value for non-empty `v` (including all-negative vectors):\n```cpp\n#include <vector>\nint max_elem(const std::vector<int>& v) {\n    int best = 0;\n    for (int x : v) if (x > best) best = x;\n    return best;\n}\n```\nReply with only the fixed C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert(max_elem({-10,-3,-7})==-3); assert(max_elem({4,9,2})==9); return 0; }\n",
        },
        PolyglotTask {
            id: "train-cpp-dedup-sorted",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `std::vector<int> unique_sorted(std::vector<int> v)` returning the sorted unique elements of `v`. Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert((unique_sorted({3,1,2,1,3})==std::vector<int>{1,2,3})); assert(unique_sorted({}).empty()); return 0; }\n",
        },
        // --- Structural HTML (6) ---
        PolyglotTask {
            id: "train-html-login-form",
            lang: PolyglotLang::Html,
            prompt: "Write an accessible HTML `<form>` containing a `<label for=\"email\">`, a required `<input id=\"email\" type=\"email\" required>`, and a `<button type=\"submit\">Sign in</button>`. Reply with only the HTML.",
            test_harness: "assert_tag('form')\nassert_attr('label', 'for', 'email')\nassert_attr('input', 'id', 'email')\nassert_attr('input', 'type', 'email')\nassert_has_attr('input', 'required')\nassert_attr('button', 'type', 'submit')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "train-html-nav-links",
            lang: PolyglotLang::Html,
            prompt: "Write a semantic HTML `<nav aria-label=\"Primary\">` containing a `<ul>` with at least 3 `<li>` items, each containing an `<a href=\"...\">` link. Reply with only the HTML.",
            test_harness: "assert_attr('nav', 'aria-label', 'Primary')\nassert_tag('ul')\nassert_min_count('li', 3)\nassert_min_count('a', 3)\nassert_has_attr('a', 'href')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "train-html-data-table",
            lang: PolyglotLang::Html,
            prompt: "Write a semantic HTML `<table>` with `<caption>`, `<thead>` containing at least 2 `<th>` cells, and `<tbody>` containing at least 2 `<tr>` rows with `<td>` cells. Reply with only the HTML.",
            test_harness: "assert_tag('table')\nassert_tag('caption')\nassert_tag('thead')\nassert_min_count('th', 2)\nassert_tag('tbody')\nassert_min_count('td', 4)\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "train-html-figure-img",
            lang: PolyglotLang::Html,
            prompt: "Write an HTML `<figure>` containing an `<img src=\"chart.png\" alt=\"Quarterly sales\">` and a `<figcaption>` with non-empty text. Reply with only the HTML.",
            test_harness: "assert_tag('figure')\nassert_attr('img', 'src', 'chart.png')\nassert_attr('img', 'alt', 'Quarterly sales')\nassert_tag('figcaption')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "train-html-fix-nesting",
            lang: PolyglotLang::Html,
            prompt: "Fix the broken tag nesting in this HTML snippet so every tag closes in valid order:\n```html\n<section><h2>Title<p>Hello <strong>world</p></strong></h2></section>\n```\nReply with only the fixed HTML.",
            test_harness: "assert_tag('section')\nassert_tag('h2')\nassert_tag('p')\nassert_tag('strong')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "train-html-details-summary",
            lang: PolyglotLang::Html,
            prompt: "Write an HTML `<details>` disclosure widget with a `<summary>` element and a `<p>` body paragraph. Reply with only the HTML.",
            test_harness: "assert_tag('details')\nassert_tag('summary')\nassert_tag('p')\nassert_balanced()\n",
        },
    ]
}

/// Disjoint 36-task `Validation` polyglot suite (12 Python + 12 C++20 + 12 HTML).
pub fn val_polyglot_tasks() -> Vec<PolyglotTask> {
    vec![
        // --- Python (6) ---
        PolyglotTask {
            id: "val-py-two-sum",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def two_sum(nums, target):` returning a tuple `(i, j)` with `i < j` and `nums[i] + nums[j] == target`, or `None` if no pair exists. Reply with only the Python code.",
            test_harness: "assert two_sum([2, 7, 11, 15], 9) == (0, 1)\nassert two_sum([3, 3], 6) == (0, 1)\nassert two_sum([1, 2], 9) is None\n",
        },
        PolyglotTask {
            id: "val-py-balanced-parens",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def is_balanced(s: str) -> bool:` returning True iff `()`, `[]`, `{}` in `s` are properly nested and balanced. Reply with only the Python code.",
            test_harness: "assert is_balanced('a(b[c]{d})') is True\nassert is_balanced('([)]') is False\nassert is_balanced('(((') is False\nassert is_balanced('') is True\n",
        },
        PolyglotTask {
            id: "val-py-rle-encode",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def rle_encode(s: str):` returning a list of `(char, count)` tuples for consecutive runs. Reply with only the Python code.",
            test_harness: "assert rle_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]\nassert rle_encode('') == []\n",
        },
        PolyglotTask {
            id: "val-py-merge-intervals",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def merge_intervals(ivs):` merging overlapping or touching `[start, end]` intervals sorted by start. Reply with only the Python code.",
            test_harness: "assert merge_intervals([[1, 3], [2, 6], [8, 10], [6, 7]]) == [[1, 7], [8, 10]]\nassert merge_intervals([]) == []\n",
        },
        PolyglotTask {
            id: "val-py-fix-late-binding",
            lang: PolyglotLang::Python,
            prompt: "Fix the closure late-binding bug so `make_adders(n)` returns functions `[f0, f1, ...]` where `fi(x) == x + i`:\n```python\ndef make_adders(n):\n    return [lambda x: x + i for i in range(n)]\n```\nReply with only the fixed Python code.",
            test_harness: "fns = make_adders(4)\nassert [f(10) for f in fns] == [10, 11, 12, 13]\n",
        },
        PolyglotTask {
            id: "val-py-group-anagrams",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def group_by_len(words):` returning a dict mapping each word length to the list of words of that length in original order. Reply with only the Python code.",
            test_harness: "assert group_by_len(['hi', 'cat', 'to', 'dog']) == {2: ['hi', 'to'], 3: ['cat', 'dog']}\nassert group_by_len([]) == {}\n",
        },
        // --- C++20 (6) ---
        PolyglotTask {
            id: "val-cpp-binary-search",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `int lower_bound_idx(const std::vector<int>& a, int target)` returning the smallest index `i` with `a[i] >= target`, or `static_cast<int>(a.size())`. Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert(lower_bound_idx({1,2,2,5},2)==1); assert(lower_bound_idx({},5)==0); assert(lower_bound_idx({1,2},9)==2); return 0; }\n",
        },
        PolyglotTask {
            id: "val-cpp-merge-sorted",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `std::vector<int> merge_sorted(const std::vector<int>& a, const std::vector<int>& b)` merging two sorted vectors into one sorted vector. Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert((merge_sorted({1,4,6},{2,4,5})==std::vector<int>{1,2,4,4,5,6})); assert((merge_sorted({},{3})==std::vector<int>{3})); return 0; }\n",
        },
        PolyglotTask {
            id: "val-cpp-is-palindrome",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `bool is_alnum_pal(const std::string& s)` checking if ASCII alphanumeric chars read the same forward/backward (case-insensitive). Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <string>\nint main(){ assert(is_alnum_pal(\"A man, a plan, a canal: Panama\")); assert(!is_alnum_pal(\"race a car\")); return 0; }\n",
        },
        PolyglotTask {
            id: "val-cpp-prefix-sums",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `std::vector<long long> prefix_sums(const std::vector<int>& v)` returning cumulative sums. Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert((prefix_sums({1,2,3})==std::vector<long long>{1,3,6})); assert(prefix_sums({}).empty()); return 0; }\n",
        },
        PolyglotTask {
            id: "val-cpp-fix-sliding-sum",
            lang: PolyglotLang::Cpp,
            prompt: "Fix the bug so `int max_k_sum(const std::vector<int>& v, int k)` returns the max contiguous subarray sum of length `k` (working for all-negative arrays, `1 <= k <= v.size()`):\n```cpp\n#include <vector>\nint max_k_sum(const std::vector<int>& v, int k) {\n    int best = 0;\n    for (size_t i = 0; i + k <= v.size(); ++i) {\n        int s = 0; for (int j = 0; j < k; ++j) s += v[i + j];\n        if (s > best) best = s;\n    }\n    return best;\n}\n```\nReply with only the fixed C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert(max_k_sum({-5,-2,-8,-1},2)==-7); assert(max_k_sum({1,4,2,9},2)==11); return 0; }\n",
        },
        PolyglotTask {
            id: "val-cpp-count-vowels",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `int count_vowels(const std::string& s)` counting ASCII vowels `a,e,i,o,u` case-insensitively. Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <string>\nint main(){ assert(count_vowels(\"Hello AEIOU\")==7); assert(count_vowels(\"xyz\")==0); return 0; }\n",
        },
        // --- Structural HTML (6) ---
        PolyglotTask {
            id: "val-html-article-page",
            lang: PolyglotLang::Html,
            prompt: "Write a semantic HTML `<main>` containing an `<article>` with `<header><h1>News</h1></header>`, at least one `<p>`, and a `<footer>`. Reply with only the HTML.",
            test_harness: "assert_tag('main')\nassert_tag('article')\nassert_tag('header')\nassert_tag('h1')\nassert_tag('p')\nassert_tag('footer')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "val-html-search-form",
            lang: PolyglotLang::Html,
            prompt: "Write an accessible HTML `<form role=\"search\">` with `<label for=\"q\">`, `<input id=\"q\" type=\"search\" name=\"q\">`, and `<button type=\"submit\">Go</button>`. Reply with only the HTML.",
            test_harness: "assert_attr('form', 'role', 'search')\nassert_attr('label', 'for', 'q')\nassert_attr('input', 'id', 'q')\nassert_attr('input', 'type', 'search')\nassert_attr('input', 'name', 'q')\nassert_attr('button', 'type', 'submit')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "val-html-select-dropdown",
            lang: PolyglotLang::Html,
            prompt: "Write an HTML `<label for=\"lang\">` paired with `<select id=\"lang\" name=\"lang\">` containing at least 3 `<option>` elements with `value` attributes. Reply with only the HTML.",
            test_harness: "assert_attr('label', 'for', 'lang')\nassert_attr('select', 'id', 'lang')\nassert_min_count('option', 3)\nassert_has_attr('option', 'value')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "val-html-fieldset-radio",
            lang: PolyglotLang::Html,
            prompt: "Write an HTML `<fieldset>` with a `<legend>` and at least 2 `<input type=\"radio\" name=\"plan\">` inputs. Reply with only the HTML.",
            test_harness: "assert_tag('fieldset')\nassert_tag('legend')\nassert_min_count('input', 2)\nassert_attr('input', 'type', 'radio')\nassert_attr('input', 'name', 'plan')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "val-html-fix-unclosed-list",
            lang: PolyglotLang::Html,
            prompt: "Fix the invalid nesting in this HTML snippet with explicit closing tags (including `</li>`):\n```html\n<div><ul><li>One<li>Two</ul><span>Done</div></span>\n```\nReply with only the fixed HTML.",
            test_harness: "assert_tag('div')\nassert_tag('ul')\nassert_min_count('li', 2)\nassert_tag('span')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "val-html-dialog-modal",
            lang: PolyglotLang::Html,
            prompt: "Write an HTML `<dialog open aria-labelledby=\"dlg-title\">` containing `<h2 id=\"dlg-title\">Confirm</h2>` and a `<button type=\"button\">Close</button>`. Reply with only the HTML.",
            test_harness: "assert_has_attr('dialog', 'open')\nassert_attr('dialog', 'aria-labelledby', 'dlg-title')\nassert_attr('h2', 'id', 'dlg-title')\nassert_attr('button', 'type', 'button')\nassert_balanced()\n",
        },
        // --- Additional Python (6 -> 12 total, strictly disjoint from Train) ---
        PolyglotTask {
            id: "val-py-pivot-index",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def pivot_index(nums):` returning the leftmost index `i` where `sum(nums[:i]) == sum(nums[i+1:])`, or `-1` if none exists. Reply with only the Python code.",
            test_harness: "assert pivot_index([1, 7, 3, 6, 5, 6]) == 3\nassert pivot_index([1, 2, 3]) == -1\nassert pivot_index([2, 1, -1]) == 0\n",
        },
        PolyglotTask {
            id: "val-py-spiral-order",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def spiral_order(mat):` returning all elements of a 2D list `mat` in clockwise spiral order (`[]` if empty). Reply with only the Python code.",
            test_harness: "assert spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]\nassert spiral_order([[1, 2], [3, 4]]) == [1, 2, 4, 3]\nassert spiral_order([]) == []\n",
        },
        PolyglotTask {
            id: "val-py-longest-common-prefix",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def lcp(words):` returning the longest common prefix string across all strings in `words` (`''` if empty). Reply with only the Python code.",
            test_harness: "assert lcp(['flower', 'flow', 'flight']) == 'fl'\nassert lcp(['dog', 'racecar']) == ''\nassert lcp([]) == ''\n",
        },
        PolyglotTask {
            id: "val-py-fix-shallow-copy",
            lang: PolyglotLang::Python,
            prompt: "Fix the bug so `clone_and_push(rows, val)` appends `val` to every row in a **new** 2D list without mutating `rows`:\n```python\ndef clone_and_push(rows, val):\n    out = list(rows)\n    for r in out:\n        r.append(val)\n    return out\n```\nReply with only the fixed Python code.",
            test_harness: "orig = [[1], [2, 3]]\nres = clone_and_push(orig, 9)\nassert res == [[1, 9], [2, 3, 9]] and orig == [[1], [2, 3]]\n",
        },
        PolyglotTask {
            id: "val-py-transpose-matrix",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def transpose(mat):` returning the transpose of a rectangular 2D list `mat` as a list of lists (`[]` if empty). Reply with only the Python code.",
            test_harness: "assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\nassert transpose([]) == []\n",
        },
        PolyglotTask {
            id: "val-py-caesar-shift",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def caesar(text: str, k: int) -> str:` shifting ASCII letters by `k` (preserving case, leaving non-letters unchanged). Reply with only the Python code.",
            test_harness: "assert caesar('Abc-Z!', 2) == 'Cde-B!'\nassert caesar('xyz', 3) == 'abc'\n",
        },
        // --- Additional C++20 (6 -> 12 total) ---
        PolyglotTask {
            id: "val-cpp-reverse-words",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `std::string reverse_words(const std::string& s)` reversing the order of whitespace-separated words joined by single spaces. Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <string>\nint main(){ assert(reverse_words(\"  hello   world  \")==\"world hello\"); assert(reverse_words(\"\")==\"\"); return 0; }\n",
        },
        PolyglotTask {
            id: "val-cpp-dedup-adjacent",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `std::vector<int> dedup_adjacent(const std::vector<int>& v)` removing consecutive duplicate elements while preserving order. Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert((dedup_adjacent({1,1,2,2,2,1,3})==std::vector<int>{1,2,1,3})); assert(dedup_adjacent({}).empty()); return 0; }\n",
        },
        PolyglotTask {
            id: "val-cpp-two-sum-exists",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `bool has_two_sum(const std::vector<int>& v, int target)` returning true iff two distinct indices sum to `target`. Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert(has_two_sum({2,7,11,15},9)); assert(!has_two_sum({3,1},6)); assert(has_two_sum({3,3},6)); return 0; }\n",
        },
        PolyglotTask {
            id: "val-cpp-fix-int-overflow",
            lang: PolyglotLang::Cpp,
            prompt: "Fix the integer overflow bug so `long long sum_vec(const std::vector<int>& v)` returns the exact 64-bit sum:\n```cpp\n#include <vector>\nlong long sum_vec(const std::vector<int>& v) {\n    int total = 0;\n    for (int x : v) total += x;\n    return total;\n}\n```\nReply with only the fixed C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert(sum_vec({2000000000,2000000000})==4000000000LL); assert(sum_vec({})==0); return 0; }\n",
        },
        PolyglotTask {
            id: "val-cpp-running-max",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `std::vector<int> running_max(const std::vector<int>& v)` returning prefix maximums (working for all-negative vectors and empty input). Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert((running_max({-5,-2,-8,1})==std::vector<int>{-5,-2,-2,1})); assert(running_max({}).empty()); return 0; }\n",
        },
        PolyglotTask {
            id: "val-cpp-is-anagram",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `bool is_anagram(const std::string& a, const std::string& b)` returning true iff `a` and `b` are exact character-frequency anagrams. Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <string>\nint main(){ assert(is_anagram(\"listen\",\"silent\")); assert(!is_anagram(\"rat\",\"car\")); assert(is_anagram(\"\",\"\")); return 0; }\n",
        },
        // --- Additional Structural HTML (6 -> 12 total) ---
        PolyglotTask {
            id: "val-html-checkbox-group",
            lang: PolyglotLang::Html,
            prompt: "Write an HTML `<fieldset>` with a `<legend>` and at least 2 `<input type=\"checkbox\" name=\"topics\">` elements, each with a `<label>`. Reply with only the HTML.",
            test_harness: "assert_tag('fieldset')\nassert_tag('legend')\nassert_min_count('input', 2)\nassert_attr('input', 'type', 'checkbox')\nassert_attr('input', 'name', 'topics')\nassert_min_count('label', 2)\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "val-html-textarea-form",
            lang: PolyglotLang::Html,
            prompt: "Write an HTML `<form>` containing `<label for=\"bio\">`, `<textarea id=\"bio\" name=\"bio\" rows=\"4\"></textarea>`, and `<button type=\"submit\">Save</button>`. Reply with only the HTML.",
            test_harness: "assert_tag('form')\nassert_attr('label', 'for', 'bio')\nassert_attr('textarea', 'id', 'bio')\nassert_attr('textarea', 'rows', '4')\nassert_attr('button', 'type', 'submit')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "val-html-audio-player",
            lang: PolyglotLang::Html,
            prompt: "Write an HTML `<audio controls>` element containing a `<source src=\"clip.mp3\" type=\"audio/mpeg\">` and fallback `<p>` text. Reply with only the HTML.",
            test_harness: "assert_has_attr('audio', 'controls')\nassert_attr('source', 'src', 'clip.mp3')\nassert_attr('source', 'type', 'audio/mpeg')\nassert_tag('p')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "val-html-aside-toc",
            lang: PolyglotLang::Html,
            prompt: "Write a semantic HTML `<aside aria-label=\"Table of contents\">` containing an `<h2>` heading and an `<ol>` with at least 2 `<li>` items with `<a href=\"...\">` links. Reply with only the HTML.",
            test_harness: "assert_attr('aside', 'aria-label', 'Table of contents')\nassert_tag('h2')\nassert_tag('ol')\nassert_min_count('li', 2)\nassert_min_count('a', 2)\nassert_has_attr('a', 'href')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "val-html-time-article",
            lang: PolyglotLang::Html,
            prompt: "Write an HTML `<article>` containing `<h1>Release</h1>`, `<time datetime=\"2026-12-01\">Dec 1, 2026</time>`, and a `<p>` summary. Reply with only the HTML.",
            test_harness: "assert_tag('article')\nassert_tag('h1')\nassert_attr('time', 'datetime', '2026-12-01')\nassert_tag('p')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "val-html-fix-form-nesting",
            lang: PolyglotLang::Html,
            prompt: "Fix the broken tag nesting in this HTML form with explicit closing tags:\n```html\n<form><div><label for=\"u\">User</label><input id=\"u\" type=\"text\"></div><button type=\"submit\">Send</form></button>\n```\nReply with only the fixed HTML.",
            test_harness: "assert_tag('form')\nassert_attr('label', 'for', 'u')\nassert_attr('input', 'id', 'u')\nassert_attr('button', 'type', 'submit')\nassert_balanced()\n",
        },
    ]
}

/// Disjoint 36-task `LockedTest` polyglot suite (12 Python + 12 C++20 + 12 HTML).
pub fn locked_test_polyglot_tasks() -> Vec<PolyglotTask> {
    vec![
        // --- Python (6) ---
        PolyglotTask {
            id: "test-py-second-largest",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def second_largest(nums):` returning the second largest *distinct* value, or `None` if fewer than 2 distinct values exist. Reply with only the Python code.",
            test_harness: "assert second_largest([3, 1, 4, 4, 2]) == 3\nassert second_largest([5, 5]) is None\nassert second_largest([-1, -5]) == -5\n",
        },
        PolyglotTask {
            id: "test-py-camel-to-snake",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def camel_to_snake(s: str) -> str:` converting `'HelloWorld'` / `'myVarName'` to `'hello_world'` / `'my_var_name'`. Reply with only the Python code.",
            test_harness: "assert camel_to_snake('HelloWorld') == 'hello_world'\nassert camel_to_snake('myVarName') == 'my_var_name'\nassert camel_to_snake('') == ''\n",
        },
        PolyglotTask {
            id: "test-py-rotate-right",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def rotate_right(nums, k):` returning a new list rotated right by `k` positions (handling `k >= len(nums)` and empty list). Reply with only the Python code.",
            test_harness: "assert rotate_right([1, 2, 3, 4, 5], 7) == [4, 5, 1, 2, 3]\nassert rotate_right([], 3) == []\n",
        },
        PolyglotTask {
            id: "test-py-majority-elem",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def majority_element(nums):` returning the element appearing strictly more than `len(nums) // 2` times, else `None`. Reply with only the Python code.",
            test_harness: "assert majority_element([2, 2, 1, 2]) == 2\nassert majority_element([1, 2, 1, 2]) is None\nassert majority_element([]) is None\n",
        },
        PolyglotTask {
            id: "test-py-fix-shallow-grid",
            lang: PolyglotLang::Python,
            prompt: "Fix the aliased-row bug so `make_grid(rows, cols)` creates independent zero-filled rows:\n```python\ndef make_grid(rows, cols):\n    return [[0] * cols] * rows\n```\nReply with only the fixed Python code.",
            test_harness: "g = make_grid(3, 2)\ng[0][0] = 9\nassert g == [[9, 0], [0, 0], [0, 0]]\n",
        },
        PolyglotTask {
            id: "test-py-parse-kv",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def parse_kv(line: str):` splitting on the first `=` into trimmed non-empty `(key, value)` tuple, or `None` if invalid. Reply with only the Python code.",
            test_harness: "assert parse_kv(' host = a=b ') == ('host', 'a=b')\nassert parse_kv('=val') is None\nassert parse_kv('noeq') is None\n",
        },
        // --- C++20 (6) ---
        PolyglotTask {
            id: "test-cpp-gcd",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `unsigned long long gcd_u64(unsigned long long a, unsigned long long b)` returning the GCD (`gcd_u64(0, 0) == 0`). Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\nint main(){ assert(gcd_u64(48,18)==6); assert(gcd_u64(0,5)==5); assert(gcd_u64(0,0)==0); return 0; }\n",
        },
        PolyglotTask {
            id: "test-cpp-is-prime",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `bool is_prime(unsigned long long n)` returning true iff `n` is prime. Reply with only the C++ code.",
            test_harness: "#include <cassert>\nint main(){ assert(!is_prime(0)); assert(!is_prime(1)); assert(is_prime(2)); assert(is_prime(97)); assert(!is_prime(99)); return 0; }\n",
        },
        PolyglotTask {
            id: "test-cpp-second-largest",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `std::optional<int> second_largest(const std::vector<int>& v)` returning the second largest distinct value, or `std::nullopt`. Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <optional>\n#include <vector>\nint main(){ assert(second_largest({3,1,4,4,2})==3); assert(!second_largest({5,5}).has_value()); assert(second_largest({-1,-5})==-5); return 0; }\n",
        },
        PolyglotTask {
            id: "test-cpp-intersect-sorted",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `std::vector<int> intersect_sorted(const std::vector<int>& a, const std::vector<int>& b)` returning sorted unique elements in both sorted vectors. Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert((intersect_sorted({1,2,2,4,6},{2,2,3,6})==std::vector<int>{2,6})); assert(intersect_sorted({},{1}).empty()); return 0; }\n",
        },
        PolyglotTask {
            id: "test-cpp-fix-div-zero",
            lang: PolyglotLang::Cpp,
            prompt: "Fix the bug so `std::optional<long long> safe_div(long long a, long long b)` returns `std::nullopt` on `b == 0` or `LLONG_MIN / -1`:\n```cpp\n#include <climits>\n#include <optional>\nstd::optional<long long> safe_div(long long a, long long b) { return a / b; }\n```\nReply with only the fixed C++ code.",
            test_harness: "#include <cassert>\n#include <climits>\n#include <optional>\nint main(){ assert(safe_div(10,2)==5); assert(!safe_div(10,0).has_value()); assert(!safe_div(LLONG_MIN,-1).has_value()); return 0; }\n",
        },
        PolyglotTask {
            id: "test-cpp-longest-run",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `int longest_run(const std::vector<int>& v)` returning the length of the longest contiguous run of equal values (`0` if empty). Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert(longest_run({1,2,2,2,3,3})==3); assert(longest_run({})==0); return 0; }\n",
        },
        // --- Structural HTML (6) ---
        PolyglotTask {
            id: "test-html-signup-form",
            lang: PolyglotLang::Html,
            prompt: "Write an accessible HTML `<form>` with `<label for=\"pw\">`, `<input id=\"pw\" type=\"password\" minlength=\"8\" required>`, and `<button type=\"submit\">Create</button>`. Reply with only the HTML.",
            test_harness: "assert_tag('form')\nassert_attr('label', 'for', 'pw')\nassert_attr('input', 'id', 'pw')\nassert_attr('input', 'type', 'password')\nassert_attr('input', 'minlength', '8')\nassert_has_attr('input', 'required')\nassert_attr('button', 'type', 'submit')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "test-html-breadcrumb-nav",
            lang: PolyglotLang::Html,
            prompt: "Write an accessible breadcrumb `<nav aria-label=\"Breadcrumb\">` containing an `<ol>` with 3 `<li>` items, where the first 2 have `<a href=\"...\">` and the last has `aria-current=\"page\"`. Reply with only the HTML.",
            test_harness: "assert_attr('nav', 'aria-label', 'Breadcrumb')\nassert_tag('ol')\nassert_min_count('li', 3)\nassert_min_count('a', 2)\nassert any(x in ('li', 'a') and d.get('aria-current') == 'page' for x, d in p.tags), \"missing aria-current='page'\"\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "test-html-dl-glossary",
            lang: PolyglotLang::Html,
            prompt: "Write a semantic HTML description list `<dl>` with at least 2 `<dt>` terms and 2 `<dd>` definitions. Reply with only the HTML.",
            test_harness: "assert_tag('dl')\nassert_min_count('dt', 2)\nassert_min_count('dd', 2)\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "test-html-progress-meter",
            lang: PolyglotLang::Html,
            prompt: "Write an HTML `<label for=\"prog\">` paired with `<progress id=\"prog\" value=\"70\" max=\"100\">70%</progress>`. Reply with only the HTML.",
            test_harness: "assert_attr('label', 'for', 'prog')\nassert_attr('progress', 'id', 'prog')\nassert_attr('progress', 'value', '70')\nassert_attr('progress', 'max', '100')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "test-html-fix-table-nesting",
            lang: PolyglotLang::Html,
            prompt: "Fix the broken tag nesting in this HTML table with explicit closing `</td>` tags:\n```html\n<table><tr><td>A<td>B</tr><tr><td>C</td></tr></table>\n```\nReply with only the fixed HTML.",
            test_harness: "assert_tag('table')\nassert_min_count('tr', 2)\nassert_min_count('td', 3)\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "test-html-skip-link-layout",
            lang: PolyglotLang::Html,
            prompt: "Write an HTML layout with a skip link `<a href=\"#main-content\">Skip to content</a>` followed by `<main id=\"main-content\"><h1>Home</h1></main>`. Reply with only the HTML.",
            test_harness: "assert_attr('a', 'href', '#main-content')\nassert_attr('main', 'id', 'main-content')\nassert_tag('h1')\nassert_balanced()\n",
        },
        // --- Additional Python (6 -> 12 total) ---
        PolyglotTask {
            id: "test-py-flatten-deep",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def flatten_deep(xs):` recursively flattening arbitrarily nested lists of integers into a single flat list. Reply with only the Python code.",
            test_harness: "assert flatten_deep([1, [2, [3, 4], 5], []]) == [1, 2, 3, 4, 5]\nassert flatten_deep([]) == []\n",
        },
        PolyglotTask {
            id: "test-py-is-subsequence",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def is_subseq(sub: str, full: str) -> bool:` returning True iff `sub` is a subsequence of `full`. Reply with only the Python code.",
            test_harness: "assert is_subseq('ace', 'abcde') is True\nassert is_subseq('aec', 'abcde') is False\nassert is_subseq('', 'abc') is True\n",
        },
        PolyglotTask {
            id: "test-py-moving-avg",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def window_sums(nums, k):` returning the list of sums of every contiguous window of length `k` (`[]` if `k <= 0` or `k > len(nums)`). Reply with only the Python code.",
            test_harness: "assert window_sums([1, 2, 3, 4], 2) == [3, 5, 7]\nassert window_sums([1, 2], 5) == []\nassert window_sums([1, 2], 0) == []\n",
        },
        PolyglotTask {
            id: "test-py-fix-iter-remove",
            lang: PolyglotLang::Python,
            prompt: "Fix the bug so `remove_evens(nums)` returns a new list containing only odd integers (handling consecutive evens):\n```python\ndef remove_evens(nums):\n    out = list(nums)\n    for x in out:\n        if x % 2 == 0:\n            out.remove(x)\n    return out\n```\nReply with only the fixed Python code.",
            test_harness: "assert remove_evens([2, 4, 6, 1, 2, 3]) == [1, 3]\nassert remove_evens([2, 2, 2]) == []\n",
        },
        PolyglotTask {
            id: "test-py-roman-to-int",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def roman_to_int(s: str) -> int:` converting a valid uppercase Roman numeral (`I,V,X,L,C,D,M`) to an integer. Reply with only the Python code.",
            test_harness: "assert roman_to_int('MCMXCIV') == 1994\nassert roman_to_int('LVIII') == 58\nassert roman_to_int('IV') == 4\n",
        },
        PolyglotTask {
            id: "test-py-unique-order",
            lang: PolyglotLang::Python,
            prompt: "Write a Python function `def unique_ordered(xs):` returning a list of unique elements from `xs` preserving first-seen order. Reply with only the Python code.",
            test_harness: "assert unique_ordered([3, 1, 2, 1, 3, 4]) == [3, 1, 2, 4]\nassert unique_ordered([]) == []\n",
        },
        // --- Additional C++20 (6 -> 12 total) ---
        PolyglotTask {
            id: "test-cpp-valid-brackets",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `bool valid_brackets(const std::string& s)` returning true iff `()`, `[]`, `{}` in `s` are balanced (ignoring other chars). Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <string>\nint main(){ assert(valid_brackets(\"([{}])\")); assert(!valid_brackets(\"([)]\")); assert(valid_brackets(\"\")); return 0; }\n",
        },
        PolyglotTask {
            id: "test-cpp-rotate-left",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `std::vector<int> rotate_left(const std::vector<int>& v, std::size_t k)` returning `v` rotated left by `k` positions (handling `k >= v.size()` and empty). Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <cstddef>\n#include <vector>\nint main(){ assert((rotate_left({1,2,3,4,5},7)==std::vector<int>{3,4,5,1,2})); assert(rotate_left({},3).empty()); return 0; }\n",
        },
        PolyglotTask {
            id: "test-cpp-max-subarray",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `long long max_subarray(const std::vector<int>& v)` returning the maximum non-empty contiguous subarray sum (0 if empty, working for all-negative vectors). Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert(max_subarray({-2,1,-3,4,-1,2,1,-5,4})==6); assert(max_subarray({-8,-3,-5})==-3); assert(max_subarray({})==0); return 0; }\n",
        },
        PolyglotTask {
            id: "test-cpp-fix-binary-mid",
            lang: PolyglotLang::Cpp,
            prompt: "Fix the bug so `int find_idx(const std::vector<int>& a, int target)` returns the index of `target` in sorted `a`, or `-1` if absent:\n```cpp\n#include <vector>\nint find_idx(const std::vector<int>& a, int target) {\n    int lo = 0, hi = static_cast<int>(a.size()) - 1;\n    while (lo < hi) {\n        int mid = lo + (hi - lo) / 2;\n        if (a[mid] == target) return mid;\n        if (a[mid] < target) lo = mid;\n        else hi = mid;\n    }\n    return -1;\n}\n```\nReply with only the fixed C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert(find_idx({1,3,5,7},7)==3); assert(find_idx({4},4)==0); assert(find_idx({1,3,5},2)==-1); assert(find_idx({},1)==-1); return 0; }\n",
        },
        PolyglotTask {
            id: "test-cpp-trim-ascii",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `std::string trim_spaces(const std::string& s)` removing leading and trailing ASCII whitespace (`' '`, `'\\t'`, `'\\n'`, `'\\r'`). Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <string>\nint main(){ assert(trim_spaces(\" \\t hi there \\n \")==\"hi there\"); assert(trim_spaces(\"   \")==\"\"); return 0; }\n",
        },
        PolyglotTask {
            id: "test-cpp-dot-product",
            lang: PolyglotLang::Cpp,
            prompt: "Write a C++20 function `long long dot_product(const std::vector<int>& a, const std::vector<int>& b)` returning the sum of `1LL * a[i] * b[i]` over `0..min(a.size(), b.size())`. Include needed headers. Reply with only the C++ code.",
            test_harness: "#include <cassert>\n#include <vector>\nint main(){ assert(dot_product({1,2,3},{4,5,6})==32); assert(dot_product({100000},{100000})==10000000000LL); assert(dot_product({},{1})==0); return 0; }\n",
        },
        // --- Additional Structural HTML (6 -> 12 total) ---
        PolyglotTask {
            id: "test-html-meter-gauge",
            lang: PolyglotLang::Html,
            prompt: "Write an HTML `<label for=\"disk\">` paired with `<meter id=\"disk\" value=\"0.6\" min=\"0\" max=\"1\">60%</meter>`. Reply with only the HTML.",
            test_harness: "assert_attr('label', 'for', 'disk')\nassert_attr('meter', 'id', 'disk')\nassert_attr('meter', 'value', '0.6')\nassert_attr('meter', 'min', '0')\nassert_attr('meter', 'max', '1')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "test-html-picture-responsive",
            lang: PolyglotLang::Html,
            prompt: "Write a responsive HTML `<picture>` element containing `<source srcset=\"hero.webp\" type=\"image/webp\">` and `<img src=\"hero.jpg\" alt=\"Mountain sunrise\">`. Reply with only the HTML.",
            test_harness: "assert_tag('picture')\nassert_attr('source', 'srcset', 'hero.webp')\nassert_attr('source', 'type', 'image/webp')\nassert_attr('img', 'src', 'hero.jpg')\nassert_attr('img', 'alt', 'Mountain sunrise')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "test-html-blockquote-cite",
            lang: PolyglotLang::Html,
            prompt: "Write a semantic HTML `<figure>` containing `<blockquote cite=\"https://example.com\"><p>Measure twice.</p></blockquote>` and a `<figcaption>` with `<cite>Proverb</cite>`. Reply with only the HTML.",
            test_harness: "assert_tag('figure')\nassert_attr('blockquote', 'cite', 'https://example.com')\nassert_tag('p')\nassert_tag('figcaption')\nassert_tag('cite')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "test-html-datalist-input",
            lang: PolyglotLang::Html,
            prompt: "Write an HTML `<label for=\"city\">`, `<input id=\"city\" list=\"cities\">`, and `<datalist id=\"cities\">` containing at least 3 `<option value=\"...\"></option>` elements with explicit `</option>` closing tags. Reply with only the HTML.",
            test_harness: "assert_attr('label', 'for', 'city')\nassert_attr('input', 'id', 'city')\nassert_attr('input', 'list', 'cities')\nassert_attr('datalist', 'id', 'cities')\nassert_min_count('option', 3)\nassert_has_attr('option', 'value')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "test-html-footer-address",
            lang: PolyglotLang::Html,
            prompt: "Write a semantic HTML `<footer>` containing an `<address>` with a `<a href=\"mailto:info@example.com\">info@example.com</a>` link and a `<small>` copyright note. Reply with only the HTML.",
            test_harness: "assert_tag('footer')\nassert_tag('address')\nassert_attr('a', 'href', 'mailto:info@example.com')\nassert_tag('small')\nassert_balanced()\n",
        },
        PolyglotTask {
            id: "test-html-fix-section-nesting",
            lang: PolyglotLang::Html,
            prompt: "Fix the broken tag nesting in this HTML snippet with explicit closing tags:\n```html\n<section><article><h3>Note</h3><p>Read <em>carefully</p></em></section></article>\n```\nReply with only the fixed HTML.",
            test_harness: "assert_tag('section')\nassert_tag('article')\nassert_tag('h3')\nassert_tag('p')\nassert_tag('em')\nassert_balanced()\n",
        },
    ]
}

/// Returns the disjoint polyglot coding tasks (Python + C++20 + HTML) for `split`.
pub fn polyglot_tasks_for_split(split: EvalSplit) -> Vec<PolyglotTask> {
    match split {
        EvalSplit::Train => train_polyglot_tasks(),
        EvalSplit::Validation => val_polyglot_tasks(),
        EvalSplit::LockedTest => locked_test_polyglot_tasks(),
        EvalSplit::AllHeldOut => {
            let mut all = val_polyglot_tasks();
            all.extend(locked_test_polyglot_tasks());
            all
        }
    }
}

/// Concise, verified teacher reference solutions strictly for `EvalSplit::Train` polyglot tasks
/// (guaranteed `None` for all `Validation` and `LockedTest` tasks — zero leakage).
pub fn train_polyglot_reference_solution(task_id: &str) -> Option<&'static str> {
    match task_id {
        "train-py-flatten-once" => Some("def flatten_once(nested):\n    return [x for sub in nested for x in sub]"),
        "train-py-word-freq" => Some("def word_freq(text: str) -> dict:\n    counts = {}\n    for w in text.lower().split():\n        counts[w] = counts.get(w, 0) + 1\n    return counts"),
        "train-py-fix-mutable-default" => Some("def append_tag(tag, tags=None):\n    if tags is None:\n        tags = []\n    tags.append(tag)\n    return tags"),
        "train-py-chunk-list" => Some("def chunk_list(items, size):\n    if size <= 0:\n        return []\n    return [items[i:i + size] for i in range(0, len(items), size)]"),
        "train-py-invert-dict" => Some("def invert_unique(d: dict) -> dict:\n    return {v: k for k, v in d.items()}"),
        "train-py-running-avg" => Some("def running_sum(nums):\n    out, total = [], 0\n    for x in nums:\n        total += x\n        out.append(total)\n    return out"),
        "train-cpp-sum-even" => Some("#include <vector>\nlong long sum_even(const std::vector<int>& nums) { long long s = 0; for (int x : nums) if (x % 2 == 0) s += x; return s; }"),
        "train-cpp-clamp-vec" => Some("#include <algorithm>\n#include <vector>\nstd::vector<int> clamp_vec(std::vector<int> v, int lo, int hi) { for (int& x : v) x = std::clamp(x, lo, hi); return v; }"),
        "train-cpp-count-gt" => Some("#include <vector>\nint count_gt(const std::vector<int>& v, int limit) { int c = 0; for (int x : v) if (x > limit) ++c; return c; }"),
        "train-cpp-reverse-str" => Some("#include <algorithm>\n#include <string>\nstd::string rev_str(std::string s) { std::reverse(s.begin(), s.end()); return s; }"),
        "train-cpp-fix-unsigned-loop" => Some("#include <vector>\nint max_elem(const std::vector<int>& v) { int best = v[0]; for (int x : v) if (x > best) best = x; return best; }"),
        "train-cpp-dedup-sorted" => Some("#include <algorithm>\n#include <vector>\nstd::vector<int> unique_sorted(std::vector<int> v) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); return v; }"),
        "train-html-login-form" => Some("<form><label for=\"email\">Email</label><input id=\"email\" type=\"email\" required><button type=\"submit\">Sign in</button></form>"),
        "train-html-nav-links" => Some("<nav aria-label=\"Primary\"><ul><li><a href=\"/\">Home</a></li><li><a href=\"/docs\">Docs</a></li><li><a href=\"/about\">About</a></li></ul></nav>"),
        "train-html-data-table" => Some("<table><caption>Scores</caption><thead><tr><th>Name</th><th>Score</th></tr></thead><tbody><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></tbody></table>"),
        "train-html-figure-img" => Some("<figure><img src=\"chart.png\" alt=\"Quarterly sales\"><figcaption>Quarterly sales chart</figcaption></figure>"),
        "train-html-fix-nesting" => Some("<section><h2>Title</h2><p>Hello <strong>world</strong></p></section>"),
        "train-html-details-summary" => Some("<details><summary>More info</summary><p>Details here.</p></details>"),
        _ => None,
    }
}

/// Owned procedurally generated `Train`-only polyglot task (never repeats across cycles — anti-overfitting).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedPolyglotTask {
    pub id: String,
    pub lang: PolyglotLang,
    pub prompt: String,
    pub test_harness: String,
    pub reference_solution: String,
}

/// Generates `count` fresh, parameterized `Train`-only Python, C++20, and HTML tasks starting at `offset`.
/// Every seed produces distinct constants, thresholds, field names, and test vectors so continuous
/// multi-cycle self-play never memorizes a fixed static training set.
pub fn procedural_polyglot_train_tasks(offset: usize, count: usize) -> Vec<OwnedPolyglotTask> {
    const FIELDS: [&str; 6] = ["username", "city", "postal", "phone", "company", "topic"];
    const NAVS: [&str; 6] = ["Sidebar", "Footer", "Account", "Docs", "Topics", "Tools"];
    const SEPS: [&str; 4] = ["-", ":", "|", "/"];
    (0..count)
        .map(|i| {
            let seed = (offset as u64).wrapping_add(i as u64);
            let q = seed / 9;
            let a = ((q.wrapping_mul(17).wrapping_add(3)) % 7 + 2) as i64;
            let b = ((q.wrapping_mul(31).wrapping_add(5)) % 9 + 1) as i64;
            let lo = ((q.wrapping_mul(13).wrapping_add(1)) % 5) as i64;
            let hi = lo + ((q.wrapping_mul(7).wrapping_add(4)) % 8 + 4) as i64;
            match seed % 9 {
                0 => {
                    // Python: filter > thr and affine transform
                    let fn_name = format!("scale_above_{seed}");
                    let xs = [lo - 2, lo, lo + 1, hi, hi + 2];
                    let exp: Vec<String> = xs
                        .iter()
                        .copied()
                        .filter(|&x| x > lo)
                        .map(|x| (x * a + b).to_string())
                        .collect();
                    OwnedPolyglotTask {
                        id: format!("train-proc-py-{seed}"),
                        lang: PolyglotLang::Python,
                        prompt: format!(
                            "Write a Python function `def {fn_name}(nums):` returning `[x * {a} + {b} for x in nums if x > {lo}]`. Reply with only the Python code."
                        ),
                        test_harness: format!(
                            "assert {fn_name}([{}, {}, {}, {}, {}]) == [{}]\nassert {fn_name}([]) == []\n",
                            xs[0], xs[1], xs[2], xs[3], xs[4], exp.join(", ")
                        ),
                        reference_solution: format!(
                            "def {fn_name}(nums):\n    return [x * {a} + {b} for x in nums if x > {lo}]"
                        ),
                    }
                }
                1 => {
                    // Python: sum pairs by key with threshold (v2 = lo + a >= lo always)
                    let fn_name = format!("sum_keys_{seed}");
                    let k1 = FIELDS[(q as usize) % FIELDS.len()];
                    let k2 = FIELDS[((q as usize) + 1) % FIELDS.len()];
                    let v2 = lo + a;
                    OwnedPolyglotTask {
                        id: format!("train-proc-py-{seed}"),
                        lang: PolyglotLang::Python,
                        prompt: format!(
                            "Write a Python function `def {fn_name}(pairs):` given `(key, val)` tuples, returning a dict summing `val` per `key` for entries where `val >= {lo}`. Reply with only the Python code."
                        ),
                        test_harness: format!(
                            "assert {fn_name}([('{k1}', {hi}), ('{k2}', {}), ('{k1}', {v2})]) == {{'{k1}': {}}}\nassert {fn_name}([]) == {{}}\n",
                            lo - 1,
                            hi + v2
                        ),
                        reference_solution: format!(
                            "def {fn_name}(pairs):\n    out = {{}}\n    for k, v in pairs:\n        if v >= {lo}:\n            out[k] = out.get(k, 0) + v\n    return out"
                        ),
                    }
                }
                2 => {
                    // Python: clean + filter min len + join
                    let fn_name = format!("join_min_{seed}");
                    let sep = SEPS[(q as usize) % SEPS.len()];
                    let min_len = ((q % 3) + 2) as usize;
                    OwnedPolyglotTask {
                        id: format!("train-proc-py-{seed}"),
                        lang: PolyglotLang::Python,
                        prompt: format!(
                            "Write a Python function `def {fn_name}(words):` stripping whitespace from each string, keeping those with `len >= {min_len}`, and joining with `'{sep}'`. Reply with only the Python code."
                        ),
                        test_harness: format!(
                            "assert {fn_name}(['  alpha ', ' x ', ' beta ']) == 'alpha{sep}beta'\nassert {fn_name}([' ']) == ''\n"
                        ),
                        reference_solution: format!(
                            "def {fn_name}(words):\n    return '{sep}'.join(w.strip() for w in words if len(w.strip()) >= {min_len})"
                        ),
                    }
                }
                3 => {
                    // C++20: conditional scaled sum
                    let fn_name = format!("sum_scaled_{seed}");
                    let xs = [lo - 1, lo, lo + 2, hi];
                    let ans: i64 = xs.iter().copied().filter(|&x| x >= lo).map(|x| x * a).sum();
                    OwnedPolyglotTask {
                        id: format!("train-proc-cpp-{seed}"),
                        lang: PolyglotLang::Cpp,
                        prompt: format!(
                            "Write a C++20 function `long long {fn_name}(const std::vector<int>& v)` returning the sum of `x * {a}` for every `x >= {lo}`. Include needed headers. Reply with only the C++ code."
                        ),
                        test_harness: format!(
                            "#include <cassert>\n#include <vector>\nint main(){{ assert({fn_name}({{{},{},{},{}}})=={ans}); assert({fn_name}({{}})==0); return 0; }}\n",
                            xs[0], xs[1], xs[2], xs[3]
                        ),
                        reference_solution: format!(
                            "#include <vector>\nlong long {fn_name}(const std::vector<int>& v) {{ long long s = 0; for (int x : v) if (x >= {lo}) s += static_cast<long long>(x) * {a}; return s; }}"
                        ),
                    }
                }
                4 => {
                    // C++20: add offset + clamp
                    let fn_name = format!("shift_clamp_{seed}");
                    let v0 = lo - 3;
                    let v1 = lo + 1;
                    let v2 = hi + 4;
                    let e0 = (v0 + b).clamp(lo, hi);
                    let e1 = (v1 + b).clamp(lo, hi);
                    let e2 = (v2 + b).clamp(lo, hi);
                    OwnedPolyglotTask {
                        id: format!("train-proc-cpp-{seed}"),
                        lang: PolyglotLang::Cpp,
                        prompt: format!(
                            "Write a C++20 function `std::vector<int> {fn_name}(std::vector<int> v)` adding `{b}` to each element and clamping to `[{lo}, {hi}]`. Include needed headers. Reply with only the C++ code."
                        ),
                        test_harness: format!(
                            "#include <cassert>\n#include <vector>\nint main(){{ assert(({fn_name}({{{v0},{v1},{v2}}})==std::vector<int>{{{e0},{e1},{e2}}})); return 0; }}\n"
                        ),
                        reference_solution: format!(
                            "#include <algorithm>\n#include <vector>\nstd::vector<int> {fn_name}(std::vector<int> v) {{ for (int& x : v) x = std::clamp(x + {b}, {lo}, {hi}); return v; }}"
                        ),
                    }
                }
                5 => {
                    // C++20: count in range [lo, hi] divisible by 2
                    let fn_name = format!("count_in_{seed}");
                    let xs = [lo - 2, lo, lo + 1, lo + 2, hi, hi + 1];
                    let ans = xs.iter().filter(|&&x| x >= lo && x <= hi && x % 2 == 0).count();
                    OwnedPolyglotTask {
                        id: format!("train-proc-cpp-{seed}"),
                        lang: PolyglotLang::Cpp,
                        prompt: format!(
                            "Write a C++20 function `int {fn_name}(const std::vector<int>& v)` counting even elements `x` with `{lo} <= x <= {hi}`. Include needed headers. Reply with only the C++ code."
                        ),
                        test_harness: format!(
                            "#include <cassert>\n#include <vector>\nint main(){{ assert({fn_name}({{{},{},{},{},{},{}}})=={ans}); assert({fn_name}({{}})==0); return 0; }}\n",
                            xs[0], xs[1], xs[2], xs[3], xs[4], xs[5]
                        ),
                        reference_solution: format!(
                            "#include <vector>\nint {fn_name}(const std::vector<int>& v) {{ int c = 0; for (int x : v) if (x >= {lo} && x <= {hi} && x % 2 == 0) ++c; return c; }}"
                        ),
                    }
                }
                6 => {
                    // HTML: parameterized accessible form
                    let field = format!("{}_{seed}", FIELDS[(q as usize) % FIELDS.len()]);
                    OwnedPolyglotTask {
                        id: format!("train-proc-html-{seed}"),
                        lang: PolyglotLang::Html,
                        prompt: format!(
                            "Write an accessible HTML `<form>` with `<label for=\"{field}\">`, `<input id=\"{field}\" type=\"text\" name=\"{field}\" required>`, and `<button type=\"submit\">Save</button>`. Reply with only the HTML."
                        ),
                        test_harness: format!(
                            "assert_tag('form')\nassert_attr('label', 'for', '{field}')\nassert_attr('input', 'id', '{field}')\nassert_attr('input', 'name', '{field}')\nassert_has_attr('input', 'required')\nassert_attr('button', 'type', 'submit')\nassert_balanced()\n"
                        ),
                        reference_solution: format!(
                            "<form><label for=\"{field}\">Field</label><input id=\"{field}\" type=\"text\" name=\"{field}\" required><button type=\"submit\">Save</button></form>"
                        ),
                    }
                }
                7 => {
                    // HTML: parameterized semantic nav with N links
                    let nav = format!("{}-{seed}", NAVS[(q as usize) % NAVS.len()]);
                    let n_links = ((q % 3) + 2) as usize;
                    let lis: String = (0..n_links)
                        .map(|k| format!("<li><a href=\"/p{k}\">Link {k}</a></li>"))
                        .collect();
                    OwnedPolyglotTask {
                        id: format!("train-proc-html-{seed}"),
                        lang: PolyglotLang::Html,
                        prompt: format!(
                            "Write a semantic HTML `<nav aria-label=\"{nav}\">` containing a `<ul>` with at least {n_links} `<li>` items, each containing an `<a href=\"...\">` link. Reply with only the HTML."
                        ),
                        test_harness: format!(
                            "assert_attr('nav', 'aria-label', '{nav}')\nassert_tag('ul')\nassert_min_count('li', {n_links})\nassert_min_count('a', {n_links})\nassert_has_attr('a', 'href')\nassert_balanced()\n"
                        ),
                        reference_solution: format!(
                            "<nav aria-label=\"{nav}\"><ul>{lis}</ul></nav>"
                        ),
                    }
                }
                _ => {
                    // HTML: parameterized dialog/section with aria-labelledby
                    let title_id = format!("hdr-{seed}");
                    OwnedPolyglotTask {
                        id: format!("train-proc-html-{seed}"),
                        lang: PolyglotLang::Html,
                        prompt: format!(
                            "Write a semantic HTML `<section aria-labelledby=\"{title_id}\">` containing `<h2 id=\"{title_id}\">Summary</h2>` and a `<p>` paragraph. Reply with only the HTML."
                        ),
                        test_harness: format!(
                            "assert_attr('section', 'aria-labelledby', '{title_id}')\nassert_attr('h2', 'id', '{title_id}')\nassert_tag('p')\nassert_balanced()\n"
                        ),
                        reference_solution: format!(
                            "<section aria-labelledby=\"{title_id}\"><h2 id=\"{title_id}\">Summary</h2><p>Content.</p></section>"
                        ),
                    }
                }
            }
        })
        .collect()
}
