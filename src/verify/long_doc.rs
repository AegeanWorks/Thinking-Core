//! Long-document tasks for benchmark v2 (category long-doc).
//!
//! Five license-safe documents (authored for this project under AL-1.1) are embedded below.
//! Each task asks one factual question and requires a verbatim supporting quote, so
//! the verifier checks both the answer and the citation span against the document itself.

/// One long-document question with its expected answer and citation sentence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LongDocTask {
    pub id: &'static str,
    pub doc: &'static str,
    pub sha256: &'static str,
    pub question: &'static str,
    pub answer: &'static str,
    pub citation: &'static str,
}

/// The pinned documents (index matches the task table).
pub const DOCUMENTS: [&str; 5] = [
    r#"Incident 118: cache stampede
On 2026-02-11 at 14:05 UTC the recommendation service stalled for nine minutes. A 60-second TTL expired on the same second across three shards, so 18,000 requests rebuilt identical entries at once. p99 latency rose to 2.4 seconds and the queue depth peaked at 4,100. The on-call engineer disabled the refresher at 14:11 and re-enabled it at 14:14 after adding a ten-percent random jitter to every TTL. No data was lost. The postmortem action was to cap concurrent rebuilds at 32 per shard."#,
    r#"Model card: SmolLM3-3B Q4
This build runs SmolLM3-3B at 4-bit quantization. The Q4 weights occupy 2.1 GiB of the 16 GiB available on the RX 9060 XT. The context window is 32,768 tokens and the default sampling temperature is zero for evaluation. On the 241-task Validation suite the build reaches 123 passing tasks; on the 240-task LockedTest suite it reaches 109. Greedy decode sustains 38.4 tokens per second after a 16.4-second load. Thinking mode is disabled for all benchmark runs."#,
    r#"RFC 7: expert bank rank growth
The expert bank began at rank 16 and was expanded to rank 32 by concatenating two independently trained deltas. Fusion preserves the output at birth, so the merged model is bit-identical until further training. A KL budget of 0.02 bounds each search step, and only strict matched-accuracy gains survive. Before fusion the Validation score was 92 out of 241 and the LockedTest score was 97 out of 240. After the wave-33 fusion they were 123 and 109. Compaction uses a QR decomposition followed by a Jacobi SVD."#,
    r#"Runbook: ROCm build on WSL2
Install Ubuntu 24.04 with ROCm 7.2 or newer; the gfx1200 target is required for the RX 9060 XT. Build inside WSL with cargo build --release --features rocm. A clean release build takes about 28 seconds. The linker hook adds /opt/rocm/lib, and the ROCm feature is optional so the default CPU build stays dependency-free. Verification runs the 241-task CPU suite, then a single GPU smoke test that prints the detected device name and VRAM. If the device is not detected, check that the user is in the render group."#,
    r#"Benchmark v2 design note
Benchmark v2 replaces the internal regression suite with six real-work categories: natural-language math, refactor, test authoring, repo patch, long documents and schema. It adds roughly 230 tasks, split 40 percent Train, 30 percent Validation and 30 percent LockedTest. Verification is executable or exact; no LLM judge is used. The repo-patch category vendors heck 0.5.0 at a pinned commit with both license texts and SHA-256 sums. External no-regression is checked against a 200-task GSM8K slice and a 164-task HumanEval slice."#
];

/// 25 tasks: 5 documents x 5 questions.
pub fn long_doc_tasks() -> Vec<LongDocTask> {
    vec![
        LongDocTask { id: "doc-00", doc: DOCUMENTS[0], sha256: "", question: "At what time did the recommendation service stall?", answer: "14:05 UTC", citation: "On 2026-02-11 at 14:05 UTC the recommendation service stalled" },
        LongDocTask { id: "doc-01", doc: DOCUMENTS[0], sha256: "", question: "How long did the stall last?", answer: "nine minutes", citation: "stalled for nine minutes" },
        LongDocTask { id: "doc-02", doc: DOCUMENTS[0], sha256: "", question: "What was the peak p99 latency?", answer: "2.4 seconds", citation: "p99 latency rose to 2.4 seconds" },
        LongDocTask { id: "doc-03", doc: DOCUMENTS[0], sha256: "", question: "What TTL caused the stampede?", answer: "60-second", citation: "A 60-second TTL expired on the same second" },
        LongDocTask { id: "doc-04", doc: DOCUMENTS[0], sha256: "", question: "What jitter was added to every TTL?", answer: "ten-percent", citation: "adding a ten-percent random jitter to every TTL" },
        LongDocTask { id: "doc-10", doc: DOCUMENTS[1], sha256: "", question: "How much memory do the Q4 weights occupy?", answer: "2.1 GiB", citation: "The Q4 weights occupy 2.1 GiB" },
        LongDocTask { id: "doc-11", doc: DOCUMENTS[1], sha256: "", question: "What is the context window size?", answer: "32,768", citation: "The context window is 32,768 tokens" },
        LongDocTask { id: "doc-12", doc: DOCUMENTS[1], sha256: "", question: "How many Validation tasks pass?", answer: "123", citation: "reaches 123 passing tasks" },
        LongDocTask { id: "doc-13", doc: DOCUMENTS[1], sha256: "", question: "What decode speed is sustained?", answer: "38.4 tokens per second", citation: "sustains 38.4 tokens per second" },
        LongDocTask { id: "doc-14", doc: DOCUMENTS[1], sha256: "", question: "How long does loading take?", answer: "16.4-second", citation: "after a 16.4-second load" },
        LongDocTask { id: "doc-20", doc: DOCUMENTS[2], sha256: "", question: "At what rank did the expert bank begin?", answer: "rank 16", citation: "The expert bank began at rank 16" },
        LongDocTask { id: "doc-21", doc: DOCUMENTS[2], sha256: "", question: "To what rank was the bank expanded?", answer: "rank 32", citation: "expanded to rank 32" },
        LongDocTask { id: "doc-22", doc: DOCUMENTS[2], sha256: "", question: "What KL budget bounds each search step?", answer: "0.02", citation: "A KL budget of 0.02 bounds each search step" },
        LongDocTask { id: "doc-23", doc: DOCUMENTS[2], sha256: "", question: "What was the Validation score before fusion?", answer: "92", citation: "the Validation score was 92 out of 241" },
        LongDocTask { id: "doc-24", doc: DOCUMENTS[2], sha256: "", question: "What two decompositions does compaction use?", answer: "QR decomposition followed by a Jacobi SVD", citation: "Compaction uses a QR decomposition followed by a Jacobi SVD" },
        LongDocTask { id: "doc-30", doc: DOCUMENTS[3], sha256: "", question: "Which Ubuntu release is required?", answer: "Ubuntu 24.04", citation: "Install Ubuntu 24.04" },
        LongDocTask { id: "doc-31", doc: DOCUMENTS[3], sha256: "", question: "Which GPU target is required?", answer: "gfx1200", citation: "the gfx1200 target is required" },
        LongDocTask { id: "doc-32", doc: DOCUMENTS[3], sha256: "", question: "How long does a clean release build take?", answer: "28 seconds", citation: "takes about 28 seconds" },
        LongDocTask { id: "doc-33", doc: DOCUMENTS[3], sha256: "", question: "Which directory does the linker hook add?", answer: "/opt/rocm/lib", citation: "The linker hook adds /opt/rocm/lib" },
        LongDocTask { id: "doc-34", doc: DOCUMENTS[3], sha256: "", question: "Which group must the user belong to?", answer: "render", citation: "check that the user is in the render group" },
        LongDocTask { id: "doc-40", doc: DOCUMENTS[4], sha256: "", question: "How many categories does benchmark v2 define?", answer: "six", citation: "six real-work categories" },
        LongDocTask { id: "doc-41", doc: DOCUMENTS[4], sha256: "", question: "Roughly how many tasks does benchmark v2 add?", answer: "230", citation: "It adds roughly 230 tasks" },
        LongDocTask { id: "doc-42", doc: DOCUMENTS[4], sha256: "", question: "What is the Train split percentage?", answer: "40 percent", citation: "split 40 percent Train" },
        LongDocTask { id: "doc-43", doc: DOCUMENTS[4], sha256: "", question: "Which heck version is vendored?", answer: "0.5.0", citation: "vendors heck 0.5.0" },
        LongDocTask { id: "doc-44", doc: DOCUMENTS[4], sha256: "", question: "How many GSM8K tasks are in the external slice?", answer: "200", citation: "a 200-task GSM8K slice" },
    ]
}

/// Prompt: document + question + a strict two-line contract.
pub fn long_doc_prompt(task: &LongDocTask) -> String {
    format!(
        "Read the document, then answer the question using only the document.\n\n--- document ---\n{doc}\n--- end document ---\n\nQuestion: {q}\n\nReply with exactly two lines and nothing else:\nANSWER: <short answer>\nQUOTE: <one sentence copied verbatim from the document that supports the answer>",
        doc = task.doc,
        q = task.question
    )
}

/// Normalizes for comparison: lowercase and collapse runs of whitespace.
pub fn normalize(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// True when the response has both lines, the answer matches, and the quote is a real span.
pub fn check_long_doc(response: &str, task: &LongDocTask) -> Result<(), String> {
    let mut answer = None;
    let mut quote = None;
    for line in response.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("ANSWER:") {
            answer = Some(rest.trim().to_string());
        } else if let Some(rest) = trimmed.strip_prefix("QUOTE:") {
            quote = Some(rest.trim().to_string());
        }
    }
    if response.lines().filter(|l| !l.trim().is_empty()).count() != 2 {
        return Err("response must be exactly two non-empty lines".to_string());
    }
    let answer = answer.ok_or("missing ANSWER: line")?;
    let quote = quote.ok_or("missing QUOTE: line")?;
    if !normalize(&answer).contains(&normalize(task.answer)) {
        return Err(format!("answer {:?} does not contain {:?}", answer, task.answer));
    }
    let doc = normalize(task.doc);
    let quote_n = normalize(&quote);
    if quote_n.is_empty() {
        return Err("empty quote".to_string());
    }
    if !doc.contains(&quote_n) {
        return Err("quote is not a verbatim span of the document".to_string());
    }
    if !quote_n.contains(&normalize(task.citation)) {
        return Err(format!("quote does not contain the required support {:?}", task.citation));
    }
    Ok(())
}
