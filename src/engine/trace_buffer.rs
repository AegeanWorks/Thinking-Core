//! Verified-trace buffer for STaR rejection sampling and CPO/SimPO preference pairs.
//!
//! Zero-I/O Functional Core: atomic persistence and GPU sampling live in `src/shell/self_play.rs`.

/// One verifier-approved training trace (optionally paired with a rejected attempt for CPO/SimPO).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedTrace {
    pub task_id: String,
    pub prompt: String,
    pub winning_reply: String,
    pub losing_reply: Option<String>,
}

/// Deduplicated collection of verified traces.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TraceBuffer {
    traces: Vec<VerifiedTrace>,
}

impl TraceBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.traces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.traces.is_empty()
    }

    pub fn traces(&self) -> &[VerifiedTrace] {
        &self.traces
    }

    pub fn preference_pair_count(&self) -> usize {
        self.traces.iter().filter(|t| t.losing_reply.is_some()).count()
    }

    /// Inserts a verified trace, deduplicating by `(task_id, winning_reply)`.
    /// If an existing identical win lacks a `losing_reply` and the new one supplies one, upgrades it.
    pub fn push(&mut self, trace: VerifiedTrace) -> bool {
        if trace.task_id.trim().is_empty() || trace.winning_reply.trim().is_empty() {
            return false;
        }
        if let Some(existing) = self
            .traces
            .iter_mut()
            .find(|t| t.task_id == trace.task_id && t.winning_reply == trace.winning_reply)
        {
            if existing.losing_reply.is_none() && trace.losing_reply.is_some() {
                existing.losing_reply = trace.losing_reply;
            }
            return false;
        }
        self.traces.push(trace);
        true
    }

    /// Merges another `TraceBuffer` into `self` with deduplication and pair upgrades.
    /// Returns the number of newly inserted traces.
    pub fn merge(&mut self, other: TraceBuffer) -> usize {
        let mut added = 0usize;
        for trace in other.traces {
            if self.push(trace) {
                added += 1;
            }
        }
        added
    }

    /// Caps the replay buffer to `max_len` traces, keeping the most recent paired CPO traces
    /// first and filling remaining capacity with the most recent unpaired SFT traces.
    pub fn trim_keep_recent(&mut self, max_len: usize) {
        if max_len == 0 {
            self.traces.clear();
            return;
        }
        if self.traces.len() <= max_len {
            return;
        }
        let mut paired: Vec<VerifiedTrace> = Vec::new();
        let mut unpaired: Vec<VerifiedTrace> = Vec::new();
        for t in self.traces.drain(..) {
            if t.losing_reply.is_some() {
                paired.push(t);
            } else {
                unpaired.push(t);
            }
        }
        if paired.len() >= max_len {
            let start = paired.len() - max_len;
            self.traces = paired.split_off(start);
        } else {
            let rem = max_len - paired.len();
            let u_start = unpaired.len().saturating_sub(rem);
            self.traces = unpaired.split_off(u_start);
            self.traces.extend(paired);
        }
    }
}

fn escape_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            other => out.push(other),
        }
    }
    out
}

fn unescape_field(s: &str) -> Result<String, String> {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('\\') => out.push('\\'),
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some(other) => {
                    return Err(format!("Unknown escape '\\{other}' in trace buffer."));
                }
                None => return Err("Trailing backslash in trace buffer.".to_string()),
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

/// Encodes traces as escaped 4-column TSV lines (`task_id\tprompt\twinning\tlosing`).
pub fn encode_traces(buf: &TraceBuffer) -> String {
    let mut out = String::new();
    for t in buf.traces() {
        out.push_str(&escape_field(&t.task_id));
        out.push('\t');
        out.push_str(&escape_field(&t.prompt));
        out.push('\t');
        out.push_str(&escape_field(&t.winning_reply));
        out.push('\t');
        if let Some(lose) = t.losing_reply.as_deref() {
            out.push_str(&escape_field(lose));
        }
        out.push('\n');
    }
    out
}

/// Decodes escaped 4-column TSV lines into a `TraceBuffer`.
pub fn decode_traces(text: &str) -> Result<TraceBuffer, String> {
    let mut buf = TraceBuffer::new();
    for (idx, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 4 {
            return Err(format!(
                "Invalid trace buffer line {} (expected 4 TSV columns, got {}).",
                idx + 1,
                cols.len()
            ));
        }
        let losing = unescape_field(cols[3])?;
        buf.push(VerifiedTrace {
            task_id: unescape_field(cols[0])?,
            prompt: unescape_field(cols[1])?,
            winning_reply: unescape_field(cols[2])?,
            losing_reply: (!losing.is_empty()).then_some(losing),
        });
    }
    Ok(buf)
}
