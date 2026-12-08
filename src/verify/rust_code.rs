//! Pure-Rust verifiable micro-coding benchmark tasks and code-block extractor.
//!
//! Zero-I/O Functional Core: compilation and test execution live strictly in
//! `src/shell/eval_runner.rs`.

use crate::eval::benchmark::{strip_think_block, EvalSplit};

/// One self-contained Rust coding challenge paired with a hidden `#[test]` harness.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RustCodeTask {
    pub id: &'static str,
    pub prompt: &'static str,
    pub test_harness: &'static str,
}

/// Extracts Rust source code from a model response (stripping any `<think>...</think>` block).
///
/// Returns `None` if the response was truncated inside an unclosed `<think>` block or contains
/// no non-empty code.
pub fn extract_rust_code(response: &str) -> Option<String> {
    let body = strip_think_block(response)?.trim();
    if body.is_empty() {
        return None;
    }
    // Prefer an explicit ```rust ... ``` fence, then any ``` ... ``` fence.
    if let Some(start) = body.find("```rust") {
        let after = &body[start + 7..];
        let after = match after.find('\n') {
            Some(nl) => &after[nl + 1..],
            None => after,
        };
        let code = match after.find("```") {
            Some(end) => &after[..end],
            None => after,
        };
        let trimmed = code.trim();
        return (!trimmed.is_empty()).then(|| trimmed.to_string());
    }
    if let Some(start) = body.find("```") {
        let after = &body[start + 3..];
        let after = match after.find('\n') {
            Some(nl) => &after[nl + 1..],
            None => after,
        };
        let code = match after.find("```") {
            Some(end) => &after[..end],
            None => after,
        };
        let trimmed = code.trim();
        return (!trimmed.is_empty()).then(|| trimmed.to_string());
    }
    Some(body.to_string())
}

/// Combines model-generated Rust code with the task's hidden `#[test]` harness.
pub fn assemble_test_source(code: &str, harness: &str) -> String {
    format!("#![allow(dead_code)]\n{code}\n\n{harness}\n")
}

/// Held-out Validation suite of 15 pure-Rust algorithmic, ownership, and lifetime tasks.
pub fn held_out_rust_tasks() -> Vec<RustCodeTask> {
    vec![
        RustCodeTask {
            id: "rust-dedup-preserve-order",
            prompt: "Write a Rust function `pub fn dedup_preserve(nums: &[i32]) -> Vec<i32>` that returns a new Vec containing the unique elements of `nums` in their first-seen order. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t_dedup() {
        assert_eq!(dedup_preserve(&[]), Vec::<i32>::new());
        assert_eq!(dedup_preserve(&[3, 1, 3, 2, 1, 4]), vec![3, 1, 2, 4]);
        assert_eq!(dedup_preserve(&[-1, -1, 0, -1]), vec![-1, 0]);
    }
}"#,
        },
        RustCodeTask {
            id: "rust-balanced-brackets",
            prompt: "Write a Rust function `pub fn is_balanced(s: &str) -> bool` that returns true iff all brackets `()`, `[]`, `{}` in `s` are properly nested and balanced (ignore non-bracket characters). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t_balanced() {
        assert!(is_balanced(""));
        assert!(is_balanced("a(b[c{d}e]f)g"));
        assert!(!is_balanced("([)]"));
        assert!(!is_balanced("((("));
        assert!(!is_balanced("]"));
    }
}"#,
        },
        RustCodeTask {
            id: "rust-binary-search-first",
            prompt: "Write a Rust function `pub fn lower_bound(sorted: &[i32], target: i32) -> usize` that returns the smallest index `i` such that `sorted[i] >= target`, or `sorted.len()` if all elements are `< target`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t_lb() {
        assert_eq!(lower_bound(&[], 5), 0);
        assert_eq!(lower_bound(&[1, 2, 2, 2, 5], 2), 1);
        assert_eq!(lower_bound(&[1, 2, 5], 0), 0);
        assert_eq!(lower_bound(&[1, 2, 5], 9), 3);
    }
}"#,
        },
        RustCodeTask {
            id: "rust-checked-sum",
            prompt: "Write a Rust function `pub fn checked_sum(nums: &[i64]) -> Option<i64>` that returns `Some(sum)` or `None` on signed 64-bit integer overflow. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t_sum() {
        assert_eq!(checked_sum(&[]), Some(0));
        assert_eq!(checked_sum(&[10, -3, 5]), Some(12));
        assert_eq!(checked_sum(&[i64::MAX, 1]), None);
        assert_eq!(checked_sum(&[i64::MIN, -1]), None);
    }
}"#,
        },
        RustCodeTask {
            id: "rust-longest-word-lifetime",
            prompt: "Write a Rust function `pub fn longest_word<'a>(s: &'a str) -> Option<&'a str>` that returns the first whitespace-separated word with the maximum byte length, or `None` if `s` has no words. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t_longest() {
        assert_eq!(longest_word("   "), None);
        assert_eq!(longest_word("cat dog bird"), Some("bird"));
        assert_eq!(longest_word("aa bb cc"), Some("aa"));
    }
}"#,
        },
        RustCodeTask {
            id: "rust-rle-encode",
            prompt: "Write a Rust function `pub fn rle_encode(bytes: &[u8]) -> Vec<(u8, usize)>` that run-length encodes consecutive identical bytes into `(byte, count)` pairs. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t_rle() {
        assert_eq!(rle_encode(b""), vec![]);
        assert_eq!(rle_encode(b"aaabbc"), vec![(b'a', 3), (b'b', 2), (b'c', 1)]);
        assert_eq!(rle_encode(b"x"), vec![(b'x', 1)]);
    }
}"#,
        },
        RustCodeTask {
            id: "rust-merge-sorted",
            prompt: "Write a Rust function `pub fn merge_sorted(a: &[i32], b: &[i32]) -> Vec<i32>` that merges two sorted slices into a single sorted Vec in O(n+m) time. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t_merge() {
        assert_eq!(merge_sorted(&[], &[1, 2]), vec![1, 2]);
        assert_eq!(merge_sorted(&[1, 4, 6], &[2, 4, 5]), vec![1, 2, 4, 4, 5, 6]);
    }
}"#,
        },
        RustCodeTask {
            id: "rust-two-sum-indices",
            prompt: "Write a Rust function `pub fn two_sum(nums: &[i32], target: i32) -> Option<(usize, usize)>` returning `Some((i, j))` with `i < j` and `nums[i] + nums[j] == target`, or `None` if no pair exists. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t_two_sum() {
        assert_eq!(two_sum(&[2, 7, 11, 15], 9), Some((0, 1)));
        assert_eq!(two_sum(&[3, 3], 6), Some((0, 1)));
        assert_eq!(two_sum(&[1, 2, 3], 10), None);
    }
}"#,
        },
        RustCodeTask {
            id: "rust-is-palindrome-alnum",
            prompt: "Write a Rust function `pub fn is_alnum_palindrome(s: &str) -> bool` that checks if ASCII alphanumeric characters in `s` read the same forward and backward (case-insensitive). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t_pal() {
        assert!(is_alnum_palindrome("A man, a plan, a canal: Panama"));
        assert!(!is_alnum_palindrome("race a car"));
        assert!(is_alnum_palindrome(" "));
    }
}"#,
        },
        RustCodeTask {
            id: "rust-max-subarray-sum",
            prompt: "Write a Rust function `pub fn max_subarray(nums: &[i32]) -> Option<i32>` returning the maximum sum of a non-empty contiguous subarray, or `None` if empty. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t_kadane() {
        assert_eq!(max_subarray(&[]), None);
        assert_eq!(max_subarray(&[-2, 1, -3, 4, -1, 2, 1, -5, 4]), Some(6));
        assert_eq!(max_subarray(&[-5, -2, -8]), Some(-2));
    }
}"#,
        },
        RustCodeTask {
            id: "rust-rotate-right",
            prompt: "Write a Rust function `pub fn rotate_right(nums: &mut [i32], k: usize)` that rotates `nums` to the right in-place by `k` positions. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t_rot() {
        let mut a = vec![1, 2, 3, 4, 5];
        rotate_right(&mut a, 2);
        assert_eq!(a, vec![4, 5, 1, 2, 3]);
        let mut e: Vec<i32> = vec![];
        rotate_right(&mut e, 3);
        assert_eq!(e, vec![]);
    }
}"#,
        },
        RustCodeTask {
            id: "rust-reverse-words",
            prompt: "Write a Rust function `pub fn reverse_words(s: &str) -> String` that reverses the order of whitespace-separated words joined by single spaces. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t_rev_words() {
        assert_eq!(reverse_words("  hello   world  "), "world hello");
        assert_eq!(reverse_words(""), "");
        assert_eq!(reverse_words("rust"), "rust");
    }
}"#,
        },
        RustCodeTask {
            id: "rust-fib-checked",
            prompt: "Write a Rust function `pub fn fib_checked(n: u32) -> Option<u64>` computing the `n`-th Fibonacci number (`fib(0)=0, fib(1)=1`) or `None` on u64 overflow. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t_fib() {
        assert_eq!(fib_checked(0), Some(0));
        assert_eq!(fib_checked(1), Some(1));
        assert_eq!(fib_checked(10), Some(55));
        assert_eq!(fib_checked(94), None);
    }
}"#,
        },
        RustCodeTask {
            id: "rust-count-vowels",
            prompt: "Write a Rust function `pub fn count_vowels(s: &str) -> usize` counting ASCII vowels `a,e,i,o,u` (case-insensitive) in `s`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t_vowels() {
        assert_eq!(count_vowels("Hello RustAEIOU"), 7);
        assert_eq!(count_vowels("xyz"), 0);
    }
}"#,
        },
        RustCodeTask {
            id: "rust-flatten-ranges",
            prompt: "Write a Rust function `pub fn expand_ranges(ranges: &[(i32, i32)]) -> Vec<i32>` that expands each inclusive `(lo, hi)` pair (skipping pairs where `lo > hi`) into one flat Vec. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn t_ranges() {
        assert_eq!(expand_ranges(&[(1, 3), (5, 4), (7, 7)]), vec![1, 2, 3, 7]);
        assert_eq!(expand_ranges(&[]), vec![]);
    }
}"#,
        },
        RustCodeTask {
            id: "rust-fix-sliding-max",
            prompt: "Fix the bug in this Rust function so `pub fn max_window_sum(nums: &[i32], k: usize) -> Option<i32>` returns the maximum sum of any contiguous window of length `k` (or `None` if `k == 0 || k > nums.len()`):\n```rust\npub fn max_window_sum(nums: &[i32], k: usize) -> Option<i32> {\n    if k == 0 || k > nums.len() { return None; }\n    let mut best = 0;\n    for w in nums.windows(k) {\n        let s: i32 = w.iter().sum();\n        if s > best { best = s; }\n    }\n    Some(best)\n}\n```\nReply with only the fixed Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(max_window_sum(&[-5, -2, -8, -1], 2), Some(-7)); assert_eq!(max_window_sum(&[1, 4, 2, 9], 2), Some(11)); assert_eq!(max_window_sum(&[1], 2), None); } }"#,
        },
        RustCodeTask {
            id: "rust-fix-binary-search-overflow",
            prompt: "Fix the bug in this Rust function so `pub fn find_exact(sorted: &[i32], target: i32) -> Option<usize>` returns `Some(idx)` when `target` is present and `None` otherwise (including empty slices and target < sorted[0]):\n```rust\npub fn find_exact(sorted: &[i32], target: i32) -> Option<usize> {\n    let mut lo = 0usize;\n    let mut hi = sorted.len() - 1;\n    while lo <= hi {\n        let mid = lo + (hi - lo) / 2;\n        if sorted[mid] == target { return Some(mid); }\n        if sorted[mid] < target { lo = mid + 1; } else { hi = mid - 1; }\n    }\n    None\n}\n```\nReply with only the fixed Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(find_exact(&[], 1), None); assert_eq!(find_exact(&[5, 10, 15], 1), None); assert_eq!(find_exact(&[5, 10, 15], 10), Some(1)); } }"#,
        },
        RustCodeTask {
            id: "rust-partition-even-odd",
            prompt: "Write a Rust function `pub fn partition_parity(nums: &[i32]) -> (Vec<i32>, Vec<i32>)` returning `(evens, odds)` preserving original relative order. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(partition_parity(&[3, 2, 5, 4, 0]), (vec![2, 4, 0], vec![3, 5])); } }"#,
        },
        RustCodeTask {
            id: "rust-most-frequent-byte",
            prompt: "Write a Rust function `pub fn mode_byte(bytes: &[u8]) -> Option<u8>` returning the most frequent byte in `bytes` (breaking ties by smallest byte value), or `None` if empty. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(mode_byte(b"bbcaa"), Some(b'a')); assert_eq!(mode_byte(b""), None); } }"#,
        },
        RustCodeTask {
            id: "rust-rotate-vec-right",
            prompt: "Write a Rust function `pub fn rotate_vec_right(nums: &[i32], k: usize) -> Vec<i32>` returning a new Vec rotated right by `k` positions (handling `k >= nums.len()` and empty slices). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(rotate_vec_right(&[1, 2, 3, 4, 5], 7), vec![4, 5, 1, 2, 3]); assert_eq!(rotate_vec_right(&[], 3), vec![]); } }"#,
        },
        RustCodeTask {
            id: "rust-top-k-sorted",
            prompt: "Write a Rust function `pub fn top_k_desc(nums: &[i32], k: usize) -> Vec<i32>` returning the `k` largest elements of `nums` in descending order (fewer if `nums.len() < k`). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(top_k_desc(&[3, 1, 9, 4, 9], 3), vec![9, 9, 4]); assert_eq!(top_k_desc(&[2], 5), vec![2]); } }"#,
        },
        RustCodeTask {
            id: "rust-snake-to-camel",
            prompt: "Write a Rust function `pub fn snake_to_camel(s: &str) -> String` converting ASCII `\"hello_world_rust\"` to `\"helloWorldRust\"` (ignoring leading/trailing/repeated underscores). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(snake_to_camel("hello_world_rust"), "helloWorldRust"); assert_eq!(snake_to_camel("__a__b_"), "aB"); assert_eq!(snake_to_camel(""), ""); } }"#,
        },
        RustCodeTask {
            id: "rust-window-averages",
            prompt: "Write a Rust function `pub fn window_floor_avg(nums: &[i64], k: usize) -> Vec<i64>` returning the integer floor average `sum.div_euclid(k as i64)` for each contiguous window of length `k` (empty if `k == 0 || k > nums.len()`). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(window_floor_avg(&[1, 3, 5, 7], 2), vec![2, 4, 6]); assert_eq!(window_floor_avg(&[1, 2], 0), vec![]); } }"#,
        },
        RustCodeTask {
            id: "rust-fix-char-index",
            prompt: "Fix the bug in this Rust function so `pub fn nth_char(s: &str, idx: usize) -> Option<char>` works for UTF-8 strings without panicking:\n```rust\npub fn nth_char(s: &str, idx: usize) -> Option<char> {\n    Some(s.as_bytes()[idx] as char)\n}\n```\nReply with only the fixed Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(nth_char("rust", 2), Some('s')); assert_eq!(nth_char("hi", 5), None); assert_eq!(nth_char("αβγ", 1), Some('β')); } }"#,
        },
        RustCodeTask {
            id: "rust-counter-struct",
            prompt: "Define `pub struct Counter { n: i64 }` with `pub fn new(start: i64) -> Self`, `pub fn inc(&mut self, by: i64)`, and `pub fn value(&self) -> i64`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { let mut c = Counter::new(5); c.inc(3); c.inc(-2); assert_eq!(c.value(), 6); } }"#,
        },
    ]
}

/// Disjoint 20-task locked test suite touched ONLY at milestone promotion.
pub fn locked_test_rust_tasks() -> Vec<RustCodeTask> {
    vec![
        RustCodeTask {
            id: "test-rust-gcd",
            prompt: "Write a Rust function `pub fn gcd(a: u64, b: u64) -> u64` returning the greatest common divisor of `a` and `b` (`gcd(0, 0) == 0`). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(gcd(48, 18), 6); assert_eq!(gcd(0, 5), 5); assert_eq!(gcd(0, 0), 0); } }"#,
        },
        RustCodeTask {
            id: "test-rust-is-prime",
            prompt: "Write a Rust function `pub fn is_prime(n: u64) -> bool` returning true iff `n` is a prime number. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert!(!is_prime(0)); assert!(!is_prime(1)); assert!(is_prime(2)); assert!(is_prime(97)); assert!(!is_prime(99)); } }"#,
        },
        RustCodeTask {
            id: "test-rust-second-largest",
            prompt: "Write a Rust function `pub fn second_largest(nums: &[i32]) -> Option<i32>` returning the second largest *distinct* value in `nums`, or `None` if fewer than 2 distinct values exist. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(second_largest(&[5, 5, 5]), None); assert_eq!(second_largest(&[3, 1, 4, 4, 2]), Some(3)); assert_eq!(second_largest(&[-1, -5]), Some(-5)); } }"#,
        },
        RustCodeTask {
            id: "test-rust-trim-zeros",
            prompt: "Write a Rust function `pub fn trim_zeros<'a>(nums: &'a [i32]) -> &'a [i32]` returning a subslice with leading and trailing `0` elements removed. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(trim_zeros(&[0, 0, 1, 0, 2, 0]), &[1, 0, 2]); assert_eq!(trim_zeros(&[0, 0]), &[]); } }"#,
        },
        RustCodeTask {
            id: "test-rust-chunk-sums",
            prompt: "Write a Rust function `pub fn chunk_sums(nums: &[i32], size: usize) -> Vec<i32>` returning the sum of each chunk of `size` elements (returning empty Vec if `size == 0`). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(chunk_sums(&[1, 2, 3, 4, 5], 2), vec![3, 7, 5]); assert_eq!(chunk_sums(&[1, 2], 0), vec![]); } }"#,
        },
        RustCodeTask {
            id: "test-rust-camel-to-snake",
            prompt: "Write a Rust function `pub fn camel_to_snake(s: &str) -> String` converting ASCII CamelCase like `\"HelloWorld\"` or `\"myVarName\"` to `\"hello_world\"` / `\"my_var_name\"`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(camel_to_snake("HelloWorld"), "hello_world"); assert_eq!(camel_to_snake("myVarName"), "my_var_name"); assert_eq!(camel_to_snake(""), ""); } }"#,
        },
        RustCodeTask {
            id: "test-rust-merge-intervals",
            prompt: "Write a Rust function `pub fn merge_intervals(mut ivs: Vec<(i32, i32)>) -> Vec<(i32, i32)>` that merges all overlapping or touching inclusive intervals `(start, end)` sorted by `start`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(merge_intervals(vec![(1, 3), (2, 6), (8, 10)]), vec![(1, 6), (8, 10)]); assert_eq!(merge_intervals(vec![]), vec![]); } }"#,
        },
        RustCodeTask {
            id: "test-rust-majority-element",
            prompt: "Write a Rust function `pub fn majority_element(nums: &[i32]) -> Option<i32>` returning `Some(x)` if `x` appears strictly more than `nums.len() / 2` times, else `None`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(majority_element(&[2, 2, 1, 2]), Some(2)); assert_eq!(majority_element(&[1, 2, 1, 2]), None); assert_eq!(majority_element(&[]), None); } }"#,
        },
        RustCodeTask {
            id: "test-rust-parse-kv",
            prompt: "Write a Rust function `pub fn parse_kv<'a>(line: &'a str) -> Option<(&'a str, &'a str)>` splitting on the first `=` into trimmed non-empty `(key, value)`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(parse_kv(" host = a=b "), Some(("host", "a=b"))); assert_eq!(parse_kv("=val"), None); assert_eq!(parse_kv("noeq"), None); } }"#,
        },
        RustCodeTask {
            id: "test-rust-prefix-sums",
            prompt: "Write a Rust function `pub fn prefix_sums(nums: &[i64]) -> Vec<i64>` returning the running cumulative sums (`prefix_sums(&[1, 2, 3]) == vec![1, 3, 6]`). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(prefix_sums(&[1, 2, 3]), vec![1, 3, 6]); assert_eq!(prefix_sums(&[]), vec![]); } }"#,
        },
        RustCodeTask {
            id: "test-rust-fix-running-max",
            prompt: "Fix the bug in this Rust function so `pub fn running_max(nums: &[i32]) -> Vec<i32>` returns the cumulative maximum at each index (working for all-negative slices too):\n```rust\npub fn running_max(nums: &[i32]) -> Vec<i32> {\n    let mut best = 0;\n    nums.iter().map(|&x| { if x > best { best = x; } best }).collect()\n}\n```\nReply with only the fixed Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(running_max(&[-5, -2, -8, -1]), vec![-5, -2, -2, -1]); assert_eq!(running_max(&[]), vec![]); } }"#,
        },
        RustCodeTask {
            id: "test-rust-fix-slice-tail",
            prompt: "Fix the bug in this Rust function so `pub fn last_n<'a>(nums: &'a [i32], n: usize) -> &'a [i32]` returns the last `n` elements (or all of `nums` if `n >= nums.len()`):\n```rust\npub fn last_n<'a>(nums: &'a [i32], n: usize) -> &'a [i32] {\n    &nums[nums.len() - n..]\n}\n```\nReply with only the fixed Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(last_n(&[1, 2, 3], 2), &[2, 3]); assert_eq!(last_n(&[1, 2], 5), &[1, 2]); assert_eq!(last_n(&[], 1), &[]); } }"#,
        },
        RustCodeTask {
            id: "test-rust-interleave",
            prompt: "Write a Rust function `pub fn interleave(a: &[i32], b: &[i32]) -> Vec<i32>` alternating elements from `a` and `b`, appending any remaining tail from the longer slice. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(interleave(&[1, 3, 5], &[2, 4]), vec![1, 2, 3, 4, 5]); assert_eq!(interleave(&[], &[9]), vec![9]); } }"#,
        },
        RustCodeTask {
            id: "test-rust-count-inversions",
            prompt: "Write a Rust function `pub fn count_inversions(nums: &[i32]) -> usize` counting pairs `(i, j)` with `i < j` and `nums[i] > nums[j]`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(count_inversions(&[3, 1, 2]), 2); assert_eq!(count_inversions(&[1, 2, 3]), 0); } }"#,
        },
        RustCodeTask {
            id: "test-rust-parse-csv-ints",
            prompt: "Write a Rust function `pub fn parse_csv_ints(s: &str) -> Option<Vec<i32>>` parsing comma-separated trimmed integers (returning `Some(vec![])` for whitespace-only input, `None` if any item is invalid). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(parse_csv_ints(" 1, -2 , 3 "), Some(vec![1, -2, 3])); assert_eq!(parse_csv_ints("   "), Some(vec![])); assert_eq!(parse_csv_ints("1, x"), None); } }"#,
        },
        RustCodeTask {
            id: "test-rust-group-len",
            prompt: "Write a Rust function `pub fn longest_run(nums: &[i32]) -> usize` returning the length of the longest contiguous run of equal elements (`0` if empty). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(longest_run(&[1, 2, 2, 2, 3, 3]), 3); assert_eq!(longest_run(&[]), 0); } }"#,
        },
        RustCodeTask {
            id: "test-rust-fix-div-zero",
            prompt: "Fix the bug in this Rust function so `pub fn safe_ratio(a: i64, b: i64) -> Option<i64>` returns `None` when `b == 0` or on `i64::MIN / -1` overflow:\n```rust\npub fn safe_ratio(a: i64, b: i64) -> Option<i64> {\n    Some(a / b)\n}\n```\nReply with only the fixed Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(safe_ratio(10, 2), Some(5)); assert_eq!(safe_ratio(10, 0), None); assert_eq!(safe_ratio(i64::MIN, -1), None); } }"#,
        },
        RustCodeTask {
            id: "test-rust-intersect-sorted",
            prompt: "Write a Rust function `pub fn intersect_sorted(a: &[i32], b: &[i32]) -> Vec<i32>` returning the unique sorted elements present in both sorted slices `a` and `b`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(intersect_sorted(&[1, 2, 2, 4, 6], &[2, 2, 3, 6]), vec![2, 6]); assert_eq!(intersect_sorted(&[], &[1]), vec![]); } }"#,
        },
        RustCodeTask {
            id: "test-rust-stack-struct",
            prompt: "Define `pub struct MinStack { vals: Vec<i32>, mins: Vec<i32> }` with `pub fn new() -> Self`, `pub fn push(&mut self, x: i32)`, `pub fn pop(&mut self) -> Option<i32>`, and `pub fn min(&self) -> Option<i32>` in O(1). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { let mut s = MinStack::new(); s.push(3); s.push(1); s.push(2); assert_eq!(s.min(), Some(1)); assert_eq!(s.pop(), Some(2)); assert_eq!(s.pop(), Some(1)); assert_eq!(s.min(), Some(3)); } }"#,
        },
        RustCodeTask {
            id: "test-rust-word-lengths",
            prompt: "Write a Rust function `pub fn word_byte_lens(s: &str) -> Vec<usize>` returning the byte length of each whitespace-separated word in `s`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(word_byte_lens("  rust  is fast "), vec![4, 2, 4]); assert_eq!(word_byte_lens("   "), vec![]); } }"#,
        },
    ]
}

/// Disjoint 34-task training suite strictly for self-play/distillation (never in val/test).
pub fn train_rust_tasks() -> Vec<RustCodeTask> {
    vec![
        RustCodeTask {
            id: "train-rust-sum-even",
            prompt: "Write a Rust function `pub fn sum_even(nums: &[i32]) -> i32` returning the sum of all even numbers in `nums`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(sum_even(&[1, 2, 3, 4]), 6); assert_eq!(sum_even(&[]), 0); } }"#,
        },
        RustCodeTask {
            id: "train-rust-clamp-slice",
            prompt: "Write a Rust function `pub fn clamp_all(nums: &mut [i32], lo: i32, hi: i32)` clamping each element in place to `[lo, hi]`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { let mut v = vec![-5, 3, 20]; clamp_all(&mut v, 0, 10); assert_eq!(v, vec![0, 3, 10]); } }"#,
        },
        RustCodeTask {
            id: "train-rust-is-sorted",
            prompt: "Write a Rust function `pub fn is_non_decreasing(nums: &[i32]) -> bool` returning true iff `nums` is sorted in non-decreasing order. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert!(is_non_decreasing(&[1, 2, 2, 5])); assert!(!is_non_decreasing(&[1, 3, 2])); assert!(is_non_decreasing(&[])); } }"#,
        },
        RustCodeTask {
            id: "train-rust-count-bits",
            prompt: "Write a Rust function `pub fn total_ones(nums: &[u32]) -> u32` returning the total number of set `1` bits across all elements. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(total_ones(&[0, 3, 7]), 5); assert_eq!(total_ones(&[]), 0); } }"#,
        },
        RustCodeTask {
            id: "train-rust-dot-product",
            prompt: "Write a Rust function `pub fn dot(a: &[i64], b: &[i64]) -> i64` returning the dot product over `a.len().min(b.len())` elements. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(dot(&[1, 2, 3], &[4, 5]), 14); assert_eq!(dot(&[], &[1]), 0); } }"#,
        },
        RustCodeTask {
            id: "train-rust-first-unique",
            prompt: "Write a Rust function `pub fn first_unique_char(s: &str) -> Option<char>` returning the first character in `s` that appears exactly once. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(first_unique_char("aabcbd"), Some('c')); assert_eq!(first_unique_char("aabb"), None); } }"#,
        },
        RustCodeTask {
            id: "train-rust-transpose-rect",
            prompt: "Write a Rust function `pub fn transpose(m: &[Vec<i32>]) -> Vec<Vec<i32>>` returning the transpose of a rectangular matrix (empty if `m` or `m[0]` is empty). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(transpose(&[vec![1, 2, 3], vec![4, 5, 6]]), vec![vec![1, 4], vec![2, 5], vec![3, 6]]); assert_eq!(transpose(&[]), Vec::<Vec<i32>>::new()); } }"#,
        },
        RustCodeTask {
            id: "train-rust-zip-max",
            prompt: "Write a Rust function `pub fn zip_max(a: &[i32], b: &[i32]) -> Vec<i32>` returning elementwise maxima up to `a.len().min(b.len())`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(zip_max(&[1, 5, 3], &[4, 2]), vec![4, 5]); } }"#,
        },
        RustCodeTask {
            id: "train-rust-count-gt",
            prompt: "Write a Rust function `pub fn count_greater(nums: &[i32], limit: i32) -> usize` returning how many elements in `nums` are strictly greater than `limit`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(count_greater(&[1, 5, 3, 7], 3), 2); assert_eq!(count_greater(&[], 0), 0); } }"#,
        },
        RustCodeTask {
            id: "train-rust-min-max",
            prompt: "Write a Rust function `pub fn min_max(nums: &[i32]) -> Option<(i32, i32)>` returning `Some((min, max))` of `nums`, or `None` if empty. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(min_max(&[4, -1, 9, 2]), Some((-1, 9))); assert_eq!(min_max(&[]), None); } }"#,
        },
        RustCodeTask {
            id: "train-rust-join-nonempty",
            prompt: "Write a Rust function `pub fn join_nonempty(parts: &[&str], sep: &str) -> String` joining all trimmed non-empty strings in `parts` with `sep`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(join_nonempty(&[" a ", "", "  ", "b"], ","), "a,b"); assert_eq!(join_nonempty(&["  "], "-"), ""); } }"#,
        },
        RustCodeTask {
            id: "train-rust-sort-by-abs",
            prompt: "Write a Rust function `pub fn sort_by_abs(mut nums: Vec<i32>) -> Vec<i32>` sorting `nums` by `(x.abs(), x)` ascending. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(sort_by_abs(vec![-2, 2, -1, 3, 0]), vec![0, -1, -2, 2, 3]); } }"#,
        },
        RustCodeTask {
            id: "train-rust-char-freq",
            prompt: "Write a Rust function `pub fn count_char(s: &str, target: char) -> usize` returning the number of occurrences of `target` in `s`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(count_char("banana", 'a'), 3); assert_eq!(count_char("", 'a'), 0); } }"#,
        },
        RustCodeTask {
            id: "train-rust-strip-prefix-zeros",
            prompt: "Write a Rust function `pub fn strip_leading_zeros<'a>(nums: &'a [i32]) -> &'a [i32]` returning the subslice after all leading `0` elements. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(strip_leading_zeros(&[0, 0, 3, 0, 1]), &[3, 0, 1]); assert_eq!(strip_leading_zeros(&[0, 0]), &[]); } }"#,
        },
        RustCodeTask {
            id: "train-rust-pow-u64",
            prompt: "Write a Rust function `pub fn int_pow(mut base: u64, mut exp: u32) -> u64` computing `base^exp` iteratively (`int_pow(x, 0) == 1`). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(int_pow(2, 10), 1024); assert_eq!(int_pow(5, 0), 1); } }"#,
        },
        RustCodeTask {
            id: "train-rust-pair-diffs",
            prompt: "Write a Rust function `pub fn adjacent_diffs(nums: &[i32]) -> Vec<i32>` returning `nums[i+1] - nums[i]` for each adjacent pair (empty if `nums.len() < 2`). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(adjacent_diffs(&[10, 13, 11, 20]), vec![3, -2, 9]); assert_eq!(adjacent_diffs(&[5]), vec![]); } }"#,
        },
        RustCodeTask {
            id: "train-rust-split-once-colon",
            prompt: "Write a Rust function `pub fn split_colon<'a>(s: &'a str) -> Option<(&'a str, &'a str)>` splitting `s` on the first `:` into trimmed `(left, right)`, returning `None` if no `:` exists. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(split_colon(" a : b:c "), Some(("a", "b:c"))); assert_eq!(split_colon("plain"), None); } }"#,
        },
        RustCodeTask {
            id: "train-rust-filter-pos-sum",
            prompt: "Write a Rust function `pub fn sum_positive(nums: &[i64]) -> i64` returning the sum of all strictly positive numbers in `nums`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(sum_positive(&[-3, 0, 4, -1, 6]), 10); assert_eq!(sum_positive(&[-2, -5]), 0); } }"#,
        },
        RustCodeTask {
            id: "train-rust-fix-min-val",
            prompt: "Fix the bug in this Rust function so `pub fn min_val(nums: &[i32]) -> Option<i32>` returns the minimum value (working for all-positive slices too):\n```rust\npub fn min_val(nums: &[i32]) -> Option<i32> {\n    if nums.is_empty() { return None; }\n    let mut best = 0;\n    for &x in nums { if x < best { best = x; } }\n    Some(best)\n}\n```\nReply with only the fixed Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(min_val(&[10, 4, 7]), Some(4)); assert_eq!(min_val(&[]), None); } }"#,
        },
        RustCodeTask {
            id: "train-rust-fix-take-prefix",
            prompt: "Fix the bug in this Rust function so `pub fn first_n<'a>(nums: &'a [i32], n: usize) -> &'a [i32]` returns the first `n` elements without panicking when `n > nums.len()`:\n```rust\npub fn first_n<'a>(nums: &'a [i32], n: usize) -> &'a [i32] {\n    &nums[..n]\n}\n```\nReply with only the fixed Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(first_n(&[1, 2, 3], 2), &[1, 2]); assert_eq!(first_n(&[1, 2], 5), &[1, 2]); } }"#,
        },
        RustCodeTask {
            id: "train-rust-fix-checked-mul",
            prompt: "Fix the bug in this Rust function so `pub fn checked_product(nums: &[i64]) -> Option<i64>` returns `None` on overflow instead of panicking:\n```rust\npub fn checked_product(nums: &[i64]) -> Option<i64> {\n    Some(nums.iter().product())\n}\n```\nReply with only the fixed Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(checked_product(&[2, 3, 4]), Some(24)); assert_eq!(checked_product(&[i64::MAX, 2]), None); } }"#,
        },
        RustCodeTask {
            id: "train-rust-dedup-adjacent",
            prompt: "Write a Rust function `pub fn dedup_adjacent(nums: &[i32]) -> Vec<i32>` removing only consecutive duplicate elements. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(dedup_adjacent(&[1, 1, 2, 1, 1, 3]), vec![1, 2, 1, 3]); assert_eq!(dedup_adjacent(&[]), vec![]); } }"#,
        },
        RustCodeTask {
            id: "train-rust-count-words",
            prompt: "Write a Rust function `pub fn word_count(s: &str) -> usize` returning the number of whitespace-separated words in `s`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(word_count("  one   two\tthree\n"), 3); assert_eq!(word_count("   "), 0); } }"#,
        },
        RustCodeTask {
            id: "train-rust-index-of-max",
            prompt: "Write a Rust function `pub fn argmax(nums: &[i32]) -> Option<usize>` returning the first index of the maximum element in `nums`, or `None` if empty. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(argmax(&[3, 9, 4, 9]), Some(1)); assert_eq!(argmax(&[]), None); } }"#,
        },
        RustCodeTask {
            id: "train-rust-chunk-max",
            prompt: "Write a Rust function `pub fn chunk_max(nums: &[i32], size: usize) -> Vec<i32>` returning the maximum of each chunk of `size` elements (empty if `size == 0`). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(chunk_max(&[1, 5, 2, 8, 3], 2), vec![5, 8, 3]); assert_eq!(chunk_max(&[1, 2], 0), vec![]); } }"#,
        },
        RustCodeTask {
            id: "train-rust-count-freq-map",
            prompt: "Write a Rust function `pub fn most_common_i32(nums: &[i32]) -> Option<i32>` returning the most frequent integer (tie-break by smallest value), or `None` if empty. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(most_common_i32(&[3, 1, 3, 1, 2]), Some(1)); assert_eq!(most_common_i32(&[]), None); } }"#,
        },
        RustCodeTask {
            id: "train-rust-sort-pairs-first",
            prompt: "Write a Rust function `pub fn sort_pairs(mut pairs: Vec<(i32, i32)>) -> Vec<(i32, i32)>` sorting `pairs` ascending by `(a, b)`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(sort_pairs(vec![(2, 5), (1, 9), (2, 1)]), vec![(1, 9), (2, 1), (2, 5)]); } }"#,
        },
        RustCodeTask {
            id: "train-rust-u64-digit-sum",
            prompt: "Write a Rust function `pub fn digit_sum_u64(mut n: u64) -> u64` returning the sum of base-10 digits of `n`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(digit_sum_u64(12345), 15); assert_eq!(digit_sum_u64(0), 0); } }"#,
        },
        RustCodeTask {
            id: "train-rust-parse-int-list",
            prompt: "Write a Rust function `pub fn parse_ws_ints(s: &str) -> Option<Vec<i32>>` parsing whitespace-separated integers, returning `None` if any token fails to parse. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(parse_ws_ints(" 10 -3 42 "), Some(vec![10, -3, 42])); assert_eq!(parse_ws_ints("10 bad"), None); } }"#,
        },
        RustCodeTask {
            id: "train-rust-accumulator-struct",
            prompt: "Define `pub struct RunningSum { total: i64 }` with `pub fn new() -> Self`, `pub fn add(&mut self, x: i64)`, and `pub fn total(&self) -> i64`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { let mut r = RunningSum::new(); r.add(4); r.add(-1); assert_eq!(r.total(), 3); } }"#,
        },
        RustCodeTask {
            id: "train-rust-binary-search-idx",
            prompt: "Write a Rust function `pub fn bsearch_eq(sorted: &[i32], target: i32) -> Option<usize>` returning an index of `target` in `sorted`, or `None`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(bsearch_eq(&[1, 4, 7, 9], 7), Some(2)); assert_eq!(bsearch_eq(&[], 1), None); } }"#,
        },
        RustCodeTask {
            id: "train-rust-fix-sub-underflow",
            prompt: "Fix the bug in this Rust function so `pub fn abs_diff_u64(a: u64, b: u64) -> u64` never underflows:\n```rust\npub fn abs_diff_u64(a: u64, b: u64) -> u64 {\n    (a - b).abs()\n}\n```\nReply with only the fixed Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(abs_diff_u64(3, 10), 7); assert_eq!(abs_diff_u64(10, 3), 7); } }"#,
        },
        RustCodeTask {
            id: "train-rust-trim-suffix-zeros",
            prompt: "Write a Rust function `pub fn strip_trailing_zeros<'a>(nums: &'a [i32]) -> &'a [i32]` returning the subslice with all trailing `0` elements removed. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(strip_trailing_zeros(&[1, 0, 2, 0, 0]), &[1, 0, 2]); assert_eq!(strip_trailing_zeros(&[0, 0]), &[]); } }"#,
        },
        RustCodeTask {
            id: "train-rust-window-sum-max",
            prompt: "Write a Rust function `pub fn best_pair_sum(nums: &[i32]) -> Option<i32>` returning the maximum sum of any two adjacent elements (`nums[i] + nums[i+1]`), or `None` if `nums.len() < 2`. Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(best_pair_sum(&[-5, -1, -4]), Some(-5)); assert_eq!(best_pair_sum(&[7]), None); } }"#,
        },
    ]
}

/// Concise, idiomatic, `rustc`-verified reference solutions strictly for `EvalSplit::Train`
/// Rust tasks (returns `None` for every `Validation` and `LockedTest` task — zero leakage).
/// Used as a teacher-distillation fallback in `self_play` ONLY when all on-policy attempts fail.
pub fn train_rust_reference_solution(task_id: &str) -> Option<&'static str> {
    match task_id {
        "train-rust-sum-even" => Some("pub fn sum_even(nums: &[i32]) -> i32 { nums.iter().copied().filter(|x| x % 2 == 0).sum() }"),
        "train-rust-clamp-slice" => Some("pub fn clamp_all(nums: &mut [i32], lo: i32, hi: i32) { for x in nums.iter_mut() { *x = (*x).clamp(lo, hi); } }"),
        "train-rust-is-sorted" => Some("pub fn is_non_decreasing(nums: &[i32]) -> bool { nums.windows(2).all(|w| w[0] <= w[1]) }"),
        "train-rust-count-bits" => Some("pub fn total_ones(nums: &[u32]) -> u32 { nums.iter().map(|x| x.count_ones()).sum() }"),
        "train-rust-dot-product" => Some("pub fn dot(a: &[i64], b: &[i64]) -> i64 { a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum() }"),
        "train-rust-first-unique" => Some("pub fn first_unique_char(s: &str) -> Option<char> { let mut c = std::collections::HashMap::new(); for ch in s.chars() { *c.entry(ch).or_insert(0usize) += 1; } s.chars().find(|ch| c.get(ch) == Some(&1)) }"),
        "train-rust-transpose-rect" => Some("pub fn transpose(m: &[Vec<i32>]) -> Vec<Vec<i32>> { if m.is_empty() || m[0].is_empty() { return vec![]; } (0..m[0].len()).map(|j| m.iter().map(|r| r[j]).collect()).collect() }"),
        "train-rust-zip-max" => Some("pub fn zip_max(a: &[i32], b: &[i32]) -> Vec<i32> { a.iter().zip(b.iter()).map(|(&x, &y)| x.max(y)).collect() }"),
        "train-rust-count-gt" => Some("pub fn count_greater(nums: &[i32], limit: i32) -> usize { nums.iter().filter(|&&x| x > limit).count() }"),
        "train-rust-min-max" => Some("pub fn min_max(nums: &[i32]) -> Option<(i32, i32)> { let (&first, rest) = nums.split_first()?; Some(rest.iter().fold((first, first), |(lo, hi), &x| (lo.min(x), hi.max(x)))) }"),
        "train-rust-join-nonempty" => Some("pub fn join_nonempty(parts: &[&str], sep: &str) -> String { parts.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).collect::<Vec<_>>().join(sep) }"),
        "train-rust-sort-by-abs" => Some("pub fn sort_by_abs(mut nums: Vec<i32>) -> Vec<i32> { nums.sort_by_key(|&x| (x.abs(), x)); nums }"),
        "train-rust-char-freq" => Some("pub fn count_char(s: &str, target: char) -> usize { s.chars().filter(|&c| c == target).count() }"),
        "train-rust-strip-prefix-zeros" => Some("pub fn strip_leading_zeros<'a>(nums: &'a [i32]) -> &'a [i32] { let i = nums.iter().position(|&x| x != 0).unwrap_or(nums.len()); &nums[i..] }"),
        "train-rust-pow-u64" => Some("pub fn int_pow(mut base: u64, mut exp: u32) -> u64 { let mut acc = 1u64; while exp > 0 { if exp & 1 == 1 { acc *= base; } base *= base; exp >>= 1; } acc }"),
        "train-rust-pair-diffs" => Some("pub fn adjacent_diffs(nums: &[i32]) -> Vec<i32> { nums.windows(2).map(|w| w[1] - w[0]).collect() }"),
        "train-rust-split-once-colon" => Some("pub fn split_colon<'a>(s: &'a str) -> Option<(&'a str, &'a str)> { let (a, b) = s.split_once(':')?; Some((a.trim(), b.trim())) }"),
        "train-rust-filter-pos-sum" => Some("pub fn sum_positive(nums: &[i64]) -> i64 { nums.iter().copied().filter(|&x| x > 0).sum() }"),
        "train-rust-fix-min-val" => Some("pub fn min_val(nums: &[i32]) -> Option<i32> { nums.iter().copied().min() }"),
        "train-rust-fix-take-prefix" => Some("pub fn first_n<'a>(nums: &'a [i32], n: usize) -> &'a [i32] { &nums[..n.min(nums.len())] }"),
        "train-rust-fix-checked-mul" => Some("pub fn checked_product(nums: &[i64]) -> Option<i64> { nums.iter().try_fold(1i64, |acc, &x| acc.checked_mul(x)) }"),
        "train-rust-dedup-adjacent" => Some("pub fn dedup_adjacent(nums: &[i32]) -> Vec<i32> { let mut v = nums.to_vec(); v.dedup(); v }"),
        "train-rust-count-words" => Some("pub fn word_count(s: &str) -> usize { s.split_whitespace().count() }"),
        "train-rust-index-of-max" => Some("pub fn argmax(nums: &[i32]) -> Option<usize> { let mut best = 0usize; if nums.is_empty() { return None; } for (i, &x) in nums.iter().enumerate() { if x > nums[best] { best = i; } } Some(best) }"),
        "train-rust-chunk-max" => Some("pub fn chunk_max(nums: &[i32], size: usize) -> Vec<i32> { if size == 0 { return vec![]; } nums.chunks(size).filter_map(|c| c.iter().copied().max()).collect() }"),
        "train-rust-count-freq-map" => Some("pub fn most_common_i32(nums: &[i32]) -> Option<i32> { let mut m = std::collections::BTreeMap::new(); for &x in nums { *m.entry(x).or_insert(0usize) += 1; } m.into_iter().fold(None, |best, (k, v)| match best { None => Some((k, v)), Some((_, bv)) if v > bv => Some((k, v)), other => other }).map(|(k, _)| k) }"),
        "train-rust-sort-pairs-first" => Some("pub fn sort_pairs(mut pairs: Vec<(i32, i32)>) -> Vec<(i32, i32)> { pairs.sort(); pairs }"),
        "train-rust-u64-digit-sum" => Some("pub fn digit_sum_u64(mut n: u64) -> u64 { let mut s = 0; while n > 0 { s += n % 10; n /= 10; } s }"),
        "train-rust-parse-int-list" => Some("pub fn parse_ws_ints(s: &str) -> Option<Vec<i32>> { s.split_whitespace().map(|t| t.parse::<i32>().ok()).collect() }"),
        "train-rust-accumulator-struct" => Some("pub struct RunningSum { total: i64 }\nimpl RunningSum { pub fn new() -> Self { Self { total: 0 } } pub fn add(&mut self, x: i64) { self.total += x; } pub fn total(&self) -> i64 { self.total } }"),
        "train-rust-binary-search-idx" => Some("pub fn bsearch_eq(sorted: &[i32], target: i32) -> Option<usize> { sorted.binary_search(&target).ok() }"),
        "train-rust-fix-sub-underflow" => Some("pub fn abs_diff_u64(a: u64, b: u64) -> u64 { a.abs_diff(b) }"),
        "train-rust-trim-suffix-zeros" => Some("pub fn strip_trailing_zeros<'a>(nums: &'a [i32]) -> &'a [i32] { let end = nums.iter().rposition(|&x| x != 0).map_or(0, |i| i + 1); &nums[..end] }"),
        "train-rust-window-sum-max" => Some("pub fn best_pair_sum(nums: &[i32]) -> Option<i32> { nums.windows(2).map(|w| w[0] + w[1]).max() }"),
        _ => None,
    }
}

/// Returns the disjoint Rust coding tasks for the requested `EvalSplit`.
pub fn rust_tasks_for_split(split: EvalSplit) -> Vec<RustCodeTask> {
    match split {
        EvalSplit::Train => train_rust_tasks(),
        EvalSplit::Validation => held_out_rust_tasks(),
        EvalSplit::LockedTest => locked_test_rust_tasks(),
        EvalSplit::AllHeldOut => {
            let mut all = held_out_rust_tasks();
            all.extend(locked_test_rust_tasks());
            all
        }
    }
}

/// Owned procedurally generated `Train`-only Rust task (never repeats across cycles - anti-overfitting).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedRustCodeTask {
    pub id: String,
    pub prompt: String,
    pub test_harness: String,
    pub reference_solution: String,
}

/// Generates `count` fresh, parameterized `Train`-only Rust tasks starting at `offset`.
///
/// Eight disjoint families cover slice filtering/mapping, weighted iterator folding, `Option`
/// parsing, string normalization, borrow-safe struct methods, checked `Result` arithmetic,
/// chunked iteration, and exact token counting. Every seed injects fresh function/struct names,
/// numeric thresholds, and test vectors, so continuous multi-cycle self-play never memorizes a
/// fixed static training set. IDs are prefixed `train-proc-rust-` (always classified as `rust`)
/// and can never collide with the fixed `Train`, `Validation`, or `LockedTest` suites.
pub fn procedural_rust_train_tasks(offset: usize, count: usize) -> Vec<OwnedRustCodeTask> {
    (0..count)
        .map(|i| {
            let seed = (offset as u64).wrapping_add(i as u64);
            // SplitMix64: every seed gets its own parameter set, not one set per 8-seed family block.
            let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let q = z ^ (z >> 31);
            let qi = (q % 3) as usize;
            let a = ((q.wrapping_mul(17).wrapping_add(3)) % 7 + 2) as i32;
            let b = ((q.wrapping_mul(31).wrapping_add(5)) % 9 + 1) as i32;
            let lo = ((q.wrapping_mul(13).wrapping_add(1)) % 5) as i32;
            let hi = lo + ((q.wrapping_mul(7).wrapping_add(4)) % 8 + 4) as i32;
            let (prompt, test_harness, reference_solution) = match seed % 8 {
                0 => {
                    let f = format!("scale_above_{seed}");
                    let xs = [lo - 2, lo, lo + 1, hi, hi + 2];
                    let expected: Vec<String> = xs
                        .iter()
                        .copied()
                        .filter(|&x| x > lo)
                        .map(|x| (x * a + b).to_string())
                        .collect();
                    (
                        format!(
                            "Write a Rust function `pub fn {f}(nums: &[i32]) -> Vec<i32>` returning each `x * {a} + {b}` for every `x > {lo}`, preserving order. Reply with only the Rust code."
                        ),
                        format!(
                            "#[cfg(test)] mod tests {{ use super::*; #[test] fn t() {{ assert_eq!({f}(&[{}, {}, {}, {}, {}]), vec![{}]); assert_eq!({f}(&[]), Vec::<i32>::new()); }} }}",
                            xs[0], xs[1], xs[2], xs[3], xs[4], expected.join(", ")
                        ),
                        format!(
                            "pub fn {f}(nums: &[i32]) -> Vec<i32> {{ nums.iter().copied().filter(|&x| x > {lo}).map(|x| x * {a} + {b}).collect() }}"
                        ),
                    )
                }
                1 => {
                    let f = format!("weighted_sum_{seed}");
                    let xs = [lo as i64 - 2, lo as i64 - 1, lo as i64, lo as i64 + 1, hi as i64];
                    let expected: i64 = xs
                        .iter()
                        .enumerate()
                        .filter(|(_, &x)| x >= lo as i64)
                        .map(|(i, &x)| (i as i64 + 1) * x)
                        .sum();
                    (
                        format!(
                            "Write a Rust function `pub fn {f}(nums: &[i64]) -> i64` returning the sum of `(i + 1) * x` for each element `x` at index `i` with `x >= {lo}`. Reply with only the Rust code."
                        ),
                        format!(
                            "#[cfg(test)] mod tests {{ use super::*; #[test] fn t() {{ assert_eq!({f}(&[{}, {}, {}, {}, {}]), {expected}); assert_eq!({f}(&[]), 0); }} }}",
                            xs[0], xs[1], xs[2], xs[3], xs[4]
                        ),
                        format!(
                            "pub fn {f}(nums: &[i64]) -> i64 {{ nums.iter().enumerate().filter(|(_, &x)| x >= {lo}).map(|(i, &x)| (i as i64 + 1) * x).sum() }}"
                        ),
                    )
                }
                2 => {
                    let f = format!("parse_span_{seed}");
                    let sep = [":", "|", "/"][qi];
                    (
                        format!(
                            "Write a Rust function `pub fn {f}(s: &str) -> Option<(i32, i32)>` that splits `s` on the first `{sep}` into two trimmed integers and returns `Some((left, right))` only when both parse and `left <= right`; otherwise return `None`. Reply with only the Rust code."
                        ),
                        format!(
                            r#"#[cfg(test)] mod tests {{ use super::*; #[test] fn t() {{ assert_eq!({f}("{lo}{sep}{hi}"), Some(({lo}, {hi}))); assert_eq!({f}("{hi}{sep}{lo}"), None); assert_eq!({f}("bad"), None); assert_eq!({f}("{lo}{sep}x"), None); }} }}"#
                        ),
                        format!(
                            "pub fn {f}(s: &str) -> Option<(i32, i32)> {{ let (a, b) = s.split_once('{sep}')?; let a = a.trim().parse::<i32>().ok()?; let b = b.trim().parse::<i32>().ok()?; (a <= b).then_some((a, b)) }}"
                        ),
                    )
                }
                3 => {
                    let f = format!("normalize_{seed}");
                    let sep = ["-", "_", "."][qi];
                    (
                        format!(
                            "Write a Rust function `pub fn {f}(s: &str) -> String` that trims, lowercases each whitespace-separated word with `to_ascii_lowercase`, and joins them with `{sep}`. Reply with only the Rust code."
                        ),
                        format!(
                            r#"#[cfg(test)] mod tests {{ use super::*; #[test] fn t() {{ assert_eq!({f}("  Hello   WORLD "), "hello{sep}world"); assert_eq!({f}("   "), ""); }} }}"#
                        ),
                        format!(
                            r#"pub fn {f}(s: &str) -> String {{ s.split_whitespace().map(|w| w.to_ascii_lowercase()).collect::<Vec<_>>().join("{sep}") }}"#
                        ),
                    )
                }
                4 => {
                    let name = format!("SliceStats_{seed}");
                    let vals = [lo, hi, lo + 1];
                    let span = hi - lo;
                    let count_at_least = vals.iter().filter(|&&x| x > lo).count();
                    (
                        format!(
                            "Define `pub struct {name}<'a> {{ data: &'a [i32] }}` with `pub fn new(data: &'a [i32]) -> Self`, `pub fn span(&self) -> Option<i32>` returning `max - min` (or `None` if empty), and `pub fn count_at_least(&self, limit: i32) -> usize` counting elements `>= limit`. Reply with only the Rust code."
                        ),
                        format!(
                            r#"#[cfg(test)] mod tests {{ use super::*; #[test] fn t() {{ let s = {name}::new(&[{}, {}, {}]); assert_eq!(s.span(), Some({span})); assert_eq!(s.count_at_least({}), {count_at_least}); let e = {name}::new(&[]); assert_eq!(e.span(), None); assert_eq!(e.count_at_least(0), 0); }} }}"#,
                            vals[0], vals[1], vals[2], lo + 1
                        ),
                        format!(
                            "pub struct {name}<'a> {{ data: &'a [i32] }} impl<'a> {name}<'a> {{ pub fn new(data: &'a [i32]) -> Self {{ Self {{ data }} }} pub fn span(&self) -> Option<i32> {{ let min = *self.data.iter().min()?; let max = *self.data.iter().max()?; Some(max - min) }} pub fn count_at_least(&self, limit: i32) -> usize {{ self.data.iter().filter(|&&x| x >= limit).count() }} }}"
                        ),
                    )
                }
                5 => {
                    let f = format!("checked_div_{seed}");
                    let x = a * 10 + 3;
                    let y = b + 1;
                    (
                        format!(
                            r#"Write a Rust function `pub fn {f}(a: i64, b: i64) -> Result<i64, String>` returning `Ok(a / b)`; return `Err("division by zero".to_string())` when `b == 0` and `Err("division overflow".to_string())` for `i64::MIN / -1`. Reply with only the Rust code."#
                        ),
                        format!(
                            r#"#[cfg(test)] mod tests {{ use super::*; #[test] fn t() {{ assert_eq!({f}({x}, {y}), Ok({})); assert_eq!({f}({x}, 0), Err("division by zero".to_string())); assert_eq!({f}(i64::MIN, -1), Err("division overflow".to_string())); }} }}"#,
                            x / y
                        ),
                        format!(
                            r#"pub fn {f}(a: i64, b: i64) -> Result<i64, String> {{ a.checked_div(b).ok_or_else(|| if b == 0 {{ "division by zero".to_string() }} else {{ "division overflow".to_string() }}) }}"#
                        ),
                    )
                }
                6 => {
                    let f = format!("chunk_sums_{seed}");
                    let size = (q % 3 + 2) as usize;
                    let xs = [lo - 2, lo, lo + 1, hi, hi + 2];
                    let expected: Vec<String> = xs
                        .chunks(size)
                        .map(|c| c.iter().sum::<i32>().to_string())
                        .collect();
                    (
                        format!(
                            "Write a Rust function `pub fn {f}(nums: &[i32], size: usize) -> Vec<i32>` returning the sum of each consecutive chunk of `size` elements (the last chunk may be shorter); return an empty `Vec` when `size == 0`. Reply with only the Rust code."
                        ),
                        format!(
                            "#[cfg(test)] mod tests {{ use super::*; #[test] fn t() {{ assert_eq!({f}(&[{}, {}, {}, {}, {}], {size}), vec![{}]); assert_eq!({f}(&[], {size}), Vec::<i32>::new()); assert_eq!({f}(&[1, 2, 3], 0), Vec::<i32>::new()); }} }}",
                            xs[0], xs[1], xs[2], xs[3], xs[4], expected.join(", ")
                        ),
                        format!(
                            "pub fn {f}(nums: &[i32], size: usize) -> Vec<i32> {{ if size == 0 {{ return Vec::new(); }} nums.chunks(size).map(|c| c.iter().sum()).collect() }}"
                        ),
                    )
                }
                _ => {
                    let f = format!("count_token_{seed}");
                    let target = ["alpha", "beta", "gamma", "delta"][qi];
                    let repeats = (q % 3 + 1) as usize;
                    let mut words = vec!["start".to_string(), target.to_string()];
                    for _ in 1..repeats {
                        words.push(target.to_string());
                    }
                    words.push("end".to_string());
                    let sentence = words.join(" ");
                    (
                        format!(
                            "Write a Rust function `pub fn {f}(s: &str, word: &str) -> usize` counting whitespace-separated tokens in `s` that equal `word` exactly. Reply with only the Rust code."
                        ),
                        format!(
                            r#"#[cfg(test)] mod tests {{ use super::*; #[test] fn t() {{ assert_eq!({f}("{sentence}", "{target}"), {repeats}); assert_eq!({f}("", "{target}"), 0); }} }}"#
                        ),
                        format!(
                            "pub fn {f}(s: &str, word: &str) -> usize {{ s.split_whitespace().filter(|t| *t == word).count() }}"
                        ),
                    )
                }
            };
            OwnedRustCodeTask {
                id: format!("train-proc-rust-{seed}"),
                prompt,
                test_harness,
                reference_solution,
            }
        })
        .collect()
}
