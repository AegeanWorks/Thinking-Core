//! Natural-language math generator for benchmark v2 (category nl-math).
//!
//! Five unseen templates with exact integer answers: rate x time, square-yard to
//! square-foot conversion, percentage discount, multi-step totals and trip minutes.
//! None of them reuse the parity-counting template that the Train split is built from,
//! so an accuracy gain here cannot come from memorising the procedural generator.

/// One natural-language math task with an exact integer answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NlMathTask {
    pub id: String,
    pub prompt: String,
    pub expected: i64,
}

const INSTRUCTION: &str = " End with the final integer.";

/// SplitMix64 stream: strong decorrelation between nearby seeds, so split bands cannot
/// collide on the same parameter tuple (an LCG's low bits did).
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Builds one deterministic task from a seed (template = seed % 5).
pub fn nl_math_task(seed: u64) -> NlMathTask {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    let template = seed % 5;
    let (prompt, expected) = match template {
        0 => {
            // Rate x time.
            let rate = 7 + next(&mut state) % 991;
            let minutes = 11 + next(&mut state) % 991;
            (
                format!(
                    "A pump moves {rate} liters of water every minute. How many liters does it move in {minutes} minutes?"
                ),
                (rate * minutes) as i64,
            )
        }
        1 => {
            // Square yards to square feet.
            let yards = 3 + next(&mut state) % 997;
            (
                format!(
                    "A carpet covers {yards} square yards. One square yard is 9 square feet. How many square feet does the carpet cover?"
                ),
                (yards * 9) as i64,
            )
        }
        2 => {
            // Percentage discount with an exact whole-dollar result.
            let price = 10 * (1 + next(&mut state) % 997);
            let percent = [10, 20, 25, 50][(next(&mut state) % 4) as usize];
            let discount = price * percent / 100;
            (
                format!(
                    "A jacket costs {price} dollars and is discounted by {percent} percent. What is the sale price in whole dollars?"
                ),
                (price - discount) as i64,
            )
        }
        3 => {
            // Multi-step totals.
            let start = 100 + next(&mut state) % 99_991;
            let sold = 5 + next(&mut state) % 991;
            let bought = 3 + next(&mut state) % 991;
            let gave = 1 + next(&mut state) % 991;
            let left = start as i64 - sold as i64 + bought as i64 - gave as i64;
            (
                format!(
                    "A farmer starts with {start} apples, sells {sold}, buys {bought} more, then gives away {gave}. How many apples are left?"
                ),
                left.max(0),
            )
        }
        _ => {
            // Trip duration in minutes (no clock wrap).
            let hour = 1 + next(&mut state) % 12;
            let minute = next(&mut state) % 60;
            let hours = 1 + next(&mut state) % 99;
            let mins = 5 + next(&mut state) % 95;
            (
                format!(
                    "A train leaves at {hour}:{minute:02} and arrives {hours} hours and {mins} minutes later. How many minutes does the trip take?"
                ),
                (hours * 60 + mins) as i64,
            )
        }
    };
    NlMathTask {
        id: format!("nlm-{seed}"),
        prompt: format!("{prompt}{INSTRUCTION}"),
        expected,
    }
}

/// Builds the requested number of deterministic tasks starting at the given seed.
pub fn nl_math_tasks(count: usize, base_seed: u64) -> Vec<NlMathTask> {
    (0..count as u64)
        .map(|i| nl_math_task(base_seed.wrapping_add(i)))
        .collect()
}
