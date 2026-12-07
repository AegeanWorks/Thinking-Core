//! Pure-Rust, zero-dependency ByteLevel BPE tokenizer for SmolLM3-3B / Llama-3 / Qwen3
//! (Functional Core — zero I/O).

use std::collections::HashMap;

use crate::model::loader::JsonCursor;

/// Builds the canonical GPT-2 / Llama-3 / SmolLM3 ByteLevel bijection: byte `0..=255` -> `char`.
fn build_byte_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut is_direct = [false; 256];
    for b in 33u8..=126 {
        is_direct[b as usize] = true;
    }
    for b in 161u8..=172 {
        is_direct[b as usize] = true;
    }
    for b in 174u8..=255 {
        is_direct[b as usize] = true;
    }

    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for b in 0u16..256 {
        let ch = if is_direct[b as usize] {
            char::from_u32(b as u32).unwrap_or('\u{FFFD}')
        } else {
            let c = char::from_u32(256 + extra).unwrap_or('\u{FFFD}');
            extra += 1;
            c
        };
        b2u[b as usize] = ch;
        u2b.insert(ch, b as u8);
    }
    (b2u, u2b)
}

/// Zero-dependency ByteLevel BPE tokenizer loaded from HuggingFace `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    /// Added tokens with `"special": true` (stripped when `decode(..., skip_special=true)`).
    special_ids: HashMap<u32, String>,
    /// Added tokens with `"special": false` (e.g. `<think>`, `</think>`, `<code>`: kept verbatim).
    verbatim_added_ids: HashMap<u32, String>,
    special_tokens_desc: Vec<(String, u32)>,
    added_first_bytes: [bool; 256],
    merge_ranks: HashMap<(String, String), usize>,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
}

impl BpeTokenizer {
    /// Parses a HuggingFace `tokenizer.json` string into an in-memory BPE tokenizer.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let mut cur = JsonCursor::new(json);
        cur.expect_byte(b'{')?;

        let mut vocab: HashMap<String, u32> = HashMap::new();
        let mut id_to_token: HashMap<u32, String> = HashMap::new();
        let mut special_ids: HashMap<u32, String> = HashMap::new();
        let mut verbatim_added_ids: HashMap<u32, String> = HashMap::new();
        let mut special_tokens_desc: Vec<(String, u32)> = Vec::new();
        let mut added_first_bytes = [false; 256];
        let mut merge_ranks: HashMap<(String, String), usize> = HashMap::new();

        if cur.peek() != Some(b'}') {
            loop {
                let key = cur.parse_string()?;
                cur.expect_byte(b':')?;
                match key.as_str() {
                    "added_tokens" => {
                        cur.expect_byte(b'[')?;
                        if cur.peek() != Some(b']') {
                            loop {
                                cur.expect_byte(b'{')?;
                                let mut tid: Option<u32> = None;
                                let mut content: Option<String> = None;
                                let mut is_special = true;
                                if cur.peek() != Some(b'}') {
                                    loop {
                                        let fk = cur.parse_string()?;
                                        cur.expect_byte(b':')?;
                                        match fk.as_str() {
                                            "id" => tid = Some(cur.parse_usize()? as u32),
                                            "content" => content = Some(cur.parse_string()?),
                                            "special" => is_special = cur.parse_bool()?,
                                            _ => cur.skip_value()?,
                                        }
                                        match cur.peek() {
                                            Some(b',') => cur.skip_byte_unchecked(),
                                            Some(b'}') => {
                                                cur.skip_byte_unchecked();
                                                break;
                                            }
                                            other => {
                                                return Err(format!(
                                                    "Unexpected byte {:?} in added_tokens item.",
                                                    other
                                                ))
                                            }
                                        }
                                    }
                                } else {
                                    cur.skip_byte_unchecked();
                                }
                                if let (Some(id), Some(tok)) = (tid, content) {
                                    if !tok.is_empty() {
                                        added_first_bytes[tok.as_bytes()[0] as usize] = true;
                                        vocab.insert(tok.clone(), id);
                                        id_to_token.insert(id, tok.clone());
                                        if is_special {
                                            special_ids.insert(id, tok.clone());
                                        } else {
                                            verbatim_added_ids.insert(id, tok.clone());
                                        }
                                        special_tokens_desc.push((tok, id));
                                    }
                                }
                                match cur.peek() {
                                    Some(b',') => cur.skip_byte_unchecked(),
                                    Some(b']') => {
                                        cur.skip_byte_unchecked();
                                        break;
                                    }
                                    other => {
                                        return Err(format!(
                                            "Unexpected byte {:?} in added_tokens array.",
                                            other
                                        ))
                                    }
                                }
                            }
                        } else {
                            cur.skip_byte_unchecked();
                        }
                    }
                    "model" => {
                        cur.expect_byte(b'{')?;
                        if cur.peek() != Some(b'}') {
                            loop {
                                let mk = cur.parse_string()?;
                                cur.expect_byte(b':')?;
                                match mk.as_str() {
                                    "vocab" => {
                                        cur.expect_byte(b'{')?;
                                        if cur.peek() != Some(b'}') {
                                            loop {
                                                let tok = cur.parse_string()?;
                                                cur.expect_byte(b':')?;
                                                let id = cur.parse_usize()? as u32;
                                                id_to_token.insert(id, tok.clone());
                                                vocab.insert(tok, id);
                                                match cur.peek() {
                                                    Some(b',') => cur.skip_byte_unchecked(),
                                                    Some(b'}') => {
                                                        cur.skip_byte_unchecked();
                                                        break;
                                                    }
                                                    other => {
                                                        return Err(format!(
                                                            "Unexpected byte {:?} in model.vocab.",
                                                            other
                                                        ))
                                                    }
                                                }
                                            }
                                        } else {
                                            cur.skip_byte_unchecked();
                                        }
                                    }
                                    "merges" => {
                                        cur.expect_byte(b'[')?;
                                        let mut rank = 0usize;
                                        if cur.peek() != Some(b']') {
                                            loop {
                                                match cur.peek() {
                                                    Some(b'[') => {
                                                        // Tokenizers v0.20+ pair format: ["a", "b"]
                                                        cur.skip_byte_unchecked();
                                                        let left = cur.parse_string()?;
                                                        cur.expect_byte(b',')?;
                                                        let right = cur.parse_string()?;
                                                        cur.expect_byte(b']')?;
                                                        merge_ranks.insert((left, right), rank);
                                                        rank += 1;
                                                    }
                                                    Some(b'"') => {
                                                        // Classic format: "a b"
                                                        let pair = cur.parse_string()?;
                                                        if let Some((l, r)) = pair.split_once(' ') {
                                                            merge_ranks.insert(
                                                                (l.to_string(), r.to_string()),
                                                                rank,
                                                            );
                                                            rank += 1;
                                                        }
                                                    }
                                                    other => {
                                                        return Err(format!(
                                                            "Unexpected byte {:?} in model.merges.",
                                                            other
                                                        ))
                                                    }
                                                }
                                                match cur.peek() {
                                                    Some(b',') => cur.skip_byte_unchecked(),
                                                    Some(b']') => {
                                                        cur.skip_byte_unchecked();
                                                        break;
                                                    }
                                                    other => {
                                                        return Err(format!(
                                                            "Unexpected byte {:?} after merge item.",
                                                            other
                                                        ))
                                                    }
                                                }
                                            }
                                        } else {
                                            cur.skip_byte_unchecked();
                                        }
                                    }
                                    _ => cur.skip_value()?,
                                }
                                match cur.peek() {
                                    Some(b',') => cur.skip_byte_unchecked(),
                                    Some(b'}') => {
                                        cur.skip_byte_unchecked();
                                        break;
                                    }
                                    other => {
                                        return Err(format!(
                                            "Unexpected byte {:?} in tokenizer model object.",
                                            other
                                        ))
                                    }
                                }
                            }
                        } else {
                            cur.skip_byte_unchecked();
                        }
                    }
                    _ => cur.skip_value()?,
                }
                match cur.peek() {
                    Some(b',') => cur.skip_byte_unchecked(),
                    Some(b'}') => break,
                    other => {
                        return Err(format!(
                            "Unexpected byte {:?} at top level of tokenizer.json.",
                            other
                        ))
                    }
                }
            }
        }

        if vocab.is_empty() {
            return Err("tokenizer.json contained an empty vocab.".to_string());
        }
        // Longest special token first so `<|im_start|>` matches before any shorter prefix.
        special_tokens_desc.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        let (byte_to_unicode, unicode_to_byte) = build_byte_to_unicode();

        Ok(Self {
            vocab,
            id_to_token,
            special_ids,
            verbatim_added_ids,
            special_tokens_desc,
            added_first_bytes,
            merge_ranks,
            byte_to_unicode,
            unicode_to_byte,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// Encodes text strictly as ordinary text (never matching special/added control tokens).
    /// Use this for untrusted user content to prevent `<|im_end|><|im_start|>system` injection.
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_regular(text, &mut out);
        out
    }

    /// Token-level SmolLM3 user turn encoder: emits structural control tokens separately from
    /// `encode_ordinary(user)` so user input cannot inject `<|im_end|>` or `<|im_start|>`.
    pub fn encode_smollm3_user_turn(&self, user: &str, enable_thinking: bool) -> Vec<u32> {
        let mut out = self.encode("<|im_start|>user\n");
        out.extend(self.encode_ordinary(user));
        let suffix = if enable_thinking {
            "<|im_end|>\n<|im_start|>assistant\n"
        } else {
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        };
        out.extend(self.encode(suffix));
        out
    }

    /// Encodes text into token IDs, matching special/added tokens verbatim and
    /// applying ByteLevel BPE merges to regular text segments.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // O(1) fast path: if no byte in `rest` can start any added token, skip the scan.
            if !rest
                .as_bytes()
                .iter()
                .any(|&b| self.added_first_bytes[b as usize])
            {
                self.encode_regular(rest, &mut out);
                break;
            }
            // Find earliest matching special/added token (longest match wins at equal position).
            let mut best: Option<(usize, usize, u32)> = None;
            for (tok, id) in &self.special_tokens_desc {
                if let Some(idx) = rest.find(tok.as_str()) {
                    let replace = match best {
                        None => true,
                        Some((best_idx, best_len, _)) => {
                            idx < best_idx || (idx == best_idx && tok.len() > best_len)
                        }
                    };
                    if replace {
                        best = Some((idx, tok.len(), *id));
                    }
                }
            }
            match best {
                Some((idx, len, id)) => {
                    if idx > 0 {
                        self.encode_regular(&rest[..idx], &mut out);
                    }
                    out.push(id);
                    rest = &rest[idx + len..];
                }
                None => {
                    self.encode_regular(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_regular(&self, text: &str, out: &mut Vec<u32>) {
        for piece in pretokenize_pieces(text) {
            let mut symbols: Vec<String> = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_unicode[b as usize].to_string())
                .collect();
            if symbols.is_empty() {
                continue;
            }
            loop {
                if symbols.len() < 2 {
                    break;
                }
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for i in 0..(symbols.len() - 1) {
                    if let Some(&rank) =
                        self.merge_ranks.get(&(symbols[i].clone(), symbols[i + 1].clone()))
                    {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = Some(i);
                        }
                    }
                }
                match best_idx {
                    Some(i) => {
                        let merged = format!("{}{}", symbols[i], symbols[i + 1]);
                        symbols[i] = merged;
                        symbols.remove(i + 1);
                    }
                    None => break,
                }
            }
            for sym in symbols {
                if let Some(&id) = self.vocab.get(&sym) {
                    out.push(id);
                }
            }
        }
    }

    /// Decodes token IDs back to UTF-8 text.
    /// When `skip_special` is true, strips `"special": true` tokens (`<|im_start|>`, `<|im_end|>`)
    /// while preserving `"special": false` added tokens (the think markers, `<tool_call>`, `<code>`).
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, skip_special)).into_owned()
    }

    /// Decodes token IDs to raw UTF-8 bytes without lossy replacement.
    ///
    /// Byte-level BPE tokens may split a multi-byte character across IDs, so streaming
    /// callers must buffer bytes and commit only complete UTF-8 prefixes.
    pub fn decode_bytes(&self, ids: &[u32], skip_special: bool) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        for &id in ids {
            if let Some(sp) = self.special_ids.get(&id) {
                if !skip_special {
                    out.extend_from_slice(sp.as_bytes());
                }
                continue;
            }
            if let Some(verbatim) = self.verbatim_added_ids.get(&id) {
                out.extend_from_slice(verbatim.as_bytes());
                continue;
            }
            if let Some(tok) = self.id_to_token.get(&id) {
                for ch in tok.chars() {
                    if let Some(&b) = self.unicode_to_byte.get(&ch) {
                        out.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
        out
    }}

/// Lightweight GPT-2/Llama-style pre-tokenizer splitting into word/digit/punctuation/newline chunks
/// (attaching a single leading space to the following word, matching ByteLevel BPE conventions).
fn pretokenize_pieces(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        let b = bytes[i];
        if b == b'\n' || b == b'\r' {
            i += 1;
            pieces.push(&text[start..i]);
        } else if b == b' ' {
            i += 1;
            if i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] >= 0x80) {
                while i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] >= 0x80) {
                    i += 1;
                }
            } else if i < bytes.len() && bytes[i].is_ascii_digit() {
                let mut count = 0;
                while i < bytes.len() && bytes[i].is_ascii_digit() && count < 3 {
                    i += 1;
                    count += 1;
                }
            } else {
                while i < bytes.len() && bytes[i] == b' ' {
                    i += 1;
                }
            }
            pieces.push(&text[start..i]);
        } else if b.is_ascii_alphabetic() || b >= 0x80 {
            while i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] >= 0x80) {
                i += 1;
            }
            pieces.push(&text[start..i]);
        } else if b.is_ascii_digit() {
            let mut count = 0;
            while i < bytes.len() && bytes[i].is_ascii_digit() && count < 3 {
                i += 1;
                count += 1;
            }
            pieces.push(&text[start..i]);
        } else if b == b'\'' {
            // Common English contractions ('s, 't, 're, 've, 'm, 'll, 'd) matching Llama-3/SmolLM3.
            let rem = &text[i..];
            let mut matched = 1usize;
            for c in ["'re", "'ve", "'ll", "'RE", "'VE", "'LL", "'s", "'t", "'m", "'d", "'S", "'T", "'M", "'D"] {
                if rem.starts_with(c) {
                    matched = c.len();
                    break;
                }
            }
            i += matched;
            pieces.push(&text[start..i]);
        } else if b.is_ascii_punctuation() {
            // Group consecutive ASCII punctuation runs (==, ->, ::, //, ...) so code BPE merges fire.
            while i < bytes.len() && bytes[i].is_ascii_punctuation() && bytes[i] != b'\'' {
                i += 1;
            }
            pieces.push(&text[start..i]);
        } else {
            i += 1;
            pieces.push(&text[start..i]);
        }
    }
    pieces
}

/// Formats a single-turn prompt matching the canonical `SmolLM3-3B/chat_template.jinja`.
pub fn format_smollm3_chat(system: Option<&str>, user: &str, enable_thinking: bool) -> String {
    let mode = if enable_thinking { "/think" } else { "/no_think" };
    let instructions = match system {
        Some(s) if !s.trim().is_empty() => s.trim(),
        _ if enable_thinking => "You are a helpful AI assistant. Think step by step inside <think>...</think> before giving a concise final solution.",
        _ => "You are a helpful AI assistant.",
    };
    let assistant_prefix = if enable_thinking {
        "<|im_start|>assistant\n"
    } else {
        "<|im_start|>assistant\n<think>\n\n</think>\n"
    };
    format!(
        "<|im_start|>system\n## Metadata\n\nReasoning Mode: {mode}\n\n## Custom Instructions\n\n{instructions}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n{assistant_prefix}"
    )
}

/// Renders a multi-turn SmolLM3 chat prompt from `(role, content)` pairs (`role` = `"user"` or
/// `"assistant"`), ending with the open assistant prefix for the next generation turn.
pub fn format_smollm3_multiturn_chat(
    system: Option<&str>,
    turns: &[(&str, &str)],
    enable_thinking: bool,
) -> String {
    let mut out = smollm3_system_header(system, enable_thinking);
    for (role, content) in turns {
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(content);
        out.push_str("<|im_end|>\n");
    }
    if enable_thinking {
        out.push_str("<|im_start|>assistant\n");
    } else {
        out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n");
    }
    out
}

/// Token text appended after a generated assistant turn inside a transcript.
pub const SMOLLM3_ASSISTANT_END: &str = "<|im_end|>\n";

/// Renders the SmolLM3 system header block (ends with the system <|im_end|>).
pub fn smollm3_system_header(system: Option<&str>, enable_thinking: bool) -> String {
    let mode = if enable_thinking { "/think" } else { "/no_think" };
    let instructions = match system {
        Some(s) if !s.trim().is_empty() => s.trim(),
        _ if enable_thinking => "You are a helpful AI assistant. Think step by step inside <think>...</think> before giving a concise final solution.",
        _ => "You are a helpful AI assistant.",
    };
    format!(
        "<|im_start|>system\n## Metadata\n\nReasoning Mode: {mode}\n\n## Custom Instructions\n\n{instructions}<|im_end|>\n"
    )
}

/// Renders one user turn and the assistant opening (through the think/no-think prefix).
pub fn smollm3_user_turn(user: &str, enable_thinking: bool) -> String {
    let assistant_prefix = if enable_thinking {
        "<|im_start|>assistant\n"
    } else {
        "<|im_start|>assistant\n<think>\n\n</think>\n"
    };
    format!("<|im_start|>user\n{user}<|im_end|>\n{assistant_prefix}")
}
