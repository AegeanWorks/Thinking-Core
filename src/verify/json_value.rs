//! Minimal dependency-free JSON parser and path lookup for benchmark-v2 schema tasks.
//!
//! Supports the full JSON grammar needed by the task schemas (objects, arrays, strings with
//! escapes, numbers, booleans, null) and is strict: trailing data, unquoted keys and control
//! characters are rejected. Schema verification walks a flat path such as `items[0].sku`.

/// A parsed JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    /// Resolves a path of the form `a.b[0].c` against this value.
    pub fn get_path(&self, path: &str) -> Option<&Json> {
        let mut cur = self;
        for part in path.split('.') {
            let mut name = part;
            let mut index: Option<usize> = None;
            if let Some(open) = part.find('[') {
                if let Some(close) = part.find(']') {
                    name = &part[..open];
                    index = part[open + 1..close].parse().ok();
                }
            }
            if !name.is_empty() {
                let Json::Object(fields) = cur else { return None };
                cur = &fields.iter().find(|(k, _)| k == name)?.1;
            }
            if let Some(i) = index {
                let Json::Array(items) = cur else { return None };
                cur = items.get(i)?;
            }
        }
        Some(cur)
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Number(n) if n.fract() == 0.0 => Some(*n as i64),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// Parses a complete JSON document. Rejects trailing non-whitespace bytes.
pub fn parse(text: &str) -> Result<Json, String> {
    let bytes: Vec<char> = text.chars().collect();
    let mut pos = 0usize;
    let value = parse_value(&bytes, &mut pos)?;
    skip_ws(&bytes, &mut pos);
    if pos != bytes.len() {
        return Err(format!("trailing data at char {pos}"));
    }
    Ok(value)
}

fn skip_ws(b: &[char], pos: &mut usize) {
    while *pos < b.len() && b[*pos].is_whitespace() {
        *pos += 1;
    }
}

fn parse_value(b: &[char], pos: &mut usize) -> Result<Json, String> {
    skip_ws(b, pos);
    let Some(&c) = b.get(*pos) else {
        return Err("unexpected end of input".to_string());
    };
    match c {
        '{' => parse_object(b, pos),
        '[' => parse_array(b, pos),
        '"' => Ok(Json::String(parse_string(b, pos)?)),
        't' => expect(b, pos, "true").map(|_| Json::Bool(true)),
        'f' => expect(b, pos, "false").map(|_| Json::Bool(false)),
        'n' => expect(b, pos, "null").map(|_| Json::Null),
        '-' | '0'..='9' => parse_number(b, pos),
        _ => Err(format!("unexpected character {c:?}")),
    }
}

fn expect(b: &[char], pos: &mut usize, word: &str) -> Result<(), String> {
    for want in word.chars() {
        if b.get(*pos) != Some(&want) {
            return Err(format!("expected {word:?}"));
        }
        *pos += 1;
    }
    Ok(())
}

fn parse_object(b: &[char], pos: &mut usize) -> Result<Json, String> {
    *pos += 1;
    let mut fields = Vec::new();
    skip_ws(b, pos);
    if b.get(*pos) == Some(&'}') {
        *pos += 1;
        return Ok(Json::Object(fields));
    }
    loop {
        skip_ws(b, pos);
        if b.get(*pos) != Some(&'"') {
            return Err(format!("object key must be a string at char {pos}"));
        }
        let key = parse_string(b, pos)?;
        skip_ws(b, pos);
        if b.get(*pos) != Some(&':') {
            return Err(format!("expected ':' at char {pos}"));
        }
        *pos += 1;
        let value = parse_value(b, pos)?;
        fields.push((key, value));
        skip_ws(b, pos);
        match b.get(*pos) {
            Some(',') => *pos += 1,
            Some('}') => {
                *pos += 1;
                return Ok(Json::Object(fields));
            }
            _ => return Err(format!("expected ',' or '}}' at char {pos}")),
        }
    }
}

fn parse_array(b: &[char], pos: &mut usize) -> Result<Json, String> {
    *pos += 1;
    let mut items = Vec::new();
    skip_ws(b, pos);
    if b.get(*pos) == Some(&']') {
        *pos += 1;
        return Ok(Json::Array(items));
    }
    loop {
        items.push(parse_value(b, pos)?);
        skip_ws(b, pos);
        match b.get(*pos) {
            Some(',') => *pos += 1,
            Some(']') => {
                *pos += 1;
                return Ok(Json::Array(items));
            }
            _ => return Err(format!("expected ',' or ']' at char {pos}")),
        }
    }
}

fn parse_string(b: &[char], pos: &mut usize) -> Result<String, String> {
    *pos += 1;
    let mut out = String::new();
    while let Some(&c) = b.get(*pos) {
        match c {
            '"' => {
                *pos += 1;
                return Ok(out);
            }
            '\\' => {
                *pos += 1;
                let Some(&esc) = b.get(*pos) else {
                    return Err("unterminated escape".to_string());
                };
                out.push(match esc {
                    '"' => '"',
                    '\\' => '\\',
                    '/' => '/',
                    'b' => '\u{8}',
                    'f' => '\u{c}',
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    'u' => {
                        let mut code = 0u32;
                        for _ in 0..4 {
                            *pos += 1;
                            let Some(d) = b.get(*pos).and_then(|c| c.to_digit(16)) else {
                                return Err("bad \\u escape".to_string());
                            };
                            code = code * 16 + d;
                        }
                        char::from_u32(code).unwrap_or('\u{fffd}')
                    }
                    other => return Err(format!("bad escape \\{other}")),
                });
                *pos += 1;
            }
            c if (c as u32) < 0x20 => return Err("control character in string".to_string()),
            _ => {
                out.push(c);
                *pos += 1;
            }
        }
    }
    Err("unterminated string".to_string())
}

fn parse_number(b: &[char], pos: &mut usize) -> Result<Json, String> {
    let start = *pos;
    if b.get(*pos) == Some(&'-') {
        *pos += 1;
    }
    while matches!(b.get(*pos), Some('0'..='9')) {
        *pos += 1;
    }
    if b.get(*pos) == Some(&'.') {
        *pos += 1;
        while matches!(b.get(*pos), Some('0'..='9')) {
            *pos += 1;
        }
    }
    if matches!(b.get(*pos), Some('e') | Some('E')) {
        *pos += 1;
        if matches!(b.get(*pos), Some('+') | Some('-')) {
            *pos += 1;
        }
        while matches!(b.get(*pos), Some('0'..='9')) {
            *pos += 1;
        }
    }
    let text: String = b[start..*pos].iter().collect();
    text.parse::<f64>()
        .map(Json::Number)
        .map_err(|e| format!("bad number {text:?}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nested_document_and_paths() {
        let value = parse(r#"{"user":{"name":"Ada","age":37,"tags":["rust","ml"]},"ok":true}"#)
            .expect("parse");
        assert_eq!(value.get_path("user.name").and_then(Json::as_str), Some("Ada"));
        assert_eq!(value.get_path("user.age").and_then(Json::as_i64), Some(37));
        assert_eq!(
            value.get_path("user.tags[1]").and_then(Json::as_str),
            Some("ml")
        );
        assert!(value.get_path("user.missing").is_none());
    }

    #[test]
    fn rejects_trailing_and_malformed_input() {
        assert!(parse("{\"a\":1} trailing").is_err());
        assert!(parse("{\"a\":}").is_err());
        assert!(parse("{\"a\":1,}").is_err());
        assert!(parse("").is_err());
    }
}
