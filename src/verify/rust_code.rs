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
            id: "rust-rotate-right",
            prompt: "Write a Rust function `pub fn rotate_vec_right(nums: &[i32], k: usize) -> Vec<i32>` returning a new Vec rotated right by `k` positions (handling `k >= nums.len()` and empty slices). Reply with only the Rust code.",
            test_harness: r#"#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!(rotate_vec_right(&[1, 2, 3, 4, 5], 7), vec![4, 5, 1, 2, 3]); assert_eq!(rotate_vec_right(&[], 3), vec![]); } }"#,
        },
    ]
}

/// Disjoint 10-task locked test suite touched ONLY at milestone promotion.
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
    ]
}

/// Disjoint 8-task training suite strictly for Milestone 3 self-play (never in val/test).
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
    ]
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
