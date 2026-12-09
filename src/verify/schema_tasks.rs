//! Schema tasks for benchmark v2 (category schema).
//!
//! Each task gives a compact schema and the exact values to use; the verifier parses the
//! model's JSON with the dependency-free parser and checks types, ranges, enumerations,
//! patterns and the literal values. No regex engine is needed: patterns are expressed as
//! prefix + digit-length, email/URL/ISO checks are hand-written.

use crate::verify::json_value::Json;

/// One machine-checkable constraint on a path inside the JSON object.
#[derive(Debug, Clone, Copy)]
pub enum Rule {
    ExactStr(&'static str),
    ExactInt(i64),
    /// Structural equality with a compact JSON literal (arrays and objects).
    ExactJson(&'static str),
    Int(i64, i64),
    StrLen(usize, usize),
    ArrayLen(usize, usize),
    Enum(&'static [&'static str]),
    /// Prefix followed by exactly N ASCII digits.
    Digits(&'static str, usize),
    Email,
    HttpsUrl,
    IsoDate,
}

/// One schema task: schema text, required literal values, and additional checks.
#[derive(Debug, Clone)]
pub struct SchemaTask {
    pub id: String,
    pub schema: &'static str,
    pub values: Vec<(&'static str, &'static str)>,
    pub checks: Vec<(&'static str, Rule)>,
}

fn base_checks(schema: usize) -> Vec<(&'static str, Rule)> {
    match schema {
        0 => vec![
            ("user.name", Rule::StrLen(3, 20)),
            ("user.age", Rule::Int(0, 120)),
            ("user.email", Rule::Email),
            ("user.tags", Rule::ArrayLen(1, 3)),
        ],
        1 => vec![
            ("order.id", Rule::Digits("ORD-", 6)),
            ("order.items", Rule::ArrayLen(1, 3)),
            ("order.items[0].sku", Rule::Digits("SKU-", 4)),
            ("order.items[0].qty", Rule::Int(1, 99)),
            ("order.total", Rule::Int(1, 1_000_000)),
            ("order.currency", Rule::Enum(&["USD", "EUR", "GBP"])),
        ],
        2 => vec![
            ("config.mode", Rule::Enum(&["strict", "balanced", "fast"])),
            ("config.retries", Rule::Int(0, 10)),
            ("config.timeout_ms", Rule::Int(100, 60_000)),
            ("config.endpoints", Rule::ArrayLen(1, 3)),
            ("config.endpoints[0]", Rule::HttpsUrl),
        ],
        3 => vec![
            ("event.type", Rule::Enum(&["click", "view", "purchase"])),
            ("event.ts", Rule::IsoDate),
            ("event.severity", Rule::Enum(&["low", "medium", "high"])),
            ("event.payload.attempt", Rule::Int(1, 5)),
        ],
        _ => vec![
            ("page.page", Rule::Int(1, 1000)),
            ("page.per_page", Rule::Int(1, 100)),
            ("page.sort", Rule::Enum(&["asc", "desc"])),
            ("page.filters", Rule::ArrayLen(0, 3)),
        ],
    }
}

const SCHEMAS: [&str; 5] = [
    r#"{"user": {"name": string(3-20), "age": integer(0-120), "email": valid email, "tags": array(1-3 strings)}}"#,
    r#"{"order": {"id": "ORD-" + 6 digits, "items": array(1-3) of {"sku": "SKU-" + 4 digits, "qty": integer(1-99)}, "total": integer(1-1000000), "currency": one of USD/EUR/GBP}}"#,
    r#"{"config": {"mode": one of strict/balanced/fast, "retries": integer(0-10), "timeout_ms": integer(100-60000), "endpoints": array(1-3) of https URLs}}"#,
    r#"{"event": {"type": one of click/view/purchase, "ts": ISO-8601 UTC like 2026-03-14T09:30:00Z, "severity": one of low/medium/high, "payload": {"attempt": integer(1-5)}}}"#,
    r#"{"page": {"page": integer(1-1000), "per_page": integer(1-100), "sort": one of asc/desc, "filters": array(0-3 strings)}}"#,
];

/// Five value sets per schema; the model must reproduce them inside a valid object.
const VARIANTS: [[&[(&str, &str)]; 5]; 5] = [
    [
        &[("user.name", "Ada"), ("user.age", "37"), ("user.email", "ada@example.com"), ("user.tags", "[\"rust\",\"ml\"]")],
        &[("user.name", "Grace"), ("user.age", "52"), ("user.email", "grace@navy.mil"), ("user.tags", "[\"compilers\"]")],
        &[("user.name", "Linus"), ("user.age", "29"), ("user.email", "linus@kernel.org"), ("user.tags", "[\"c\",\"git\",\"os\"]")],
        &[("user.name", "Mira"), ("user.age", "64"), ("user.email", "mira@lab.dev"), ("user.tags", "[\"vision\",\"robotics\"]")],
        &[("user.name", "Omar"), ("user.age", "41"), ("user.email", "omar@data.io"), ("user.tags", "[\"etl\"]")],
    ],
    [
        &[("order.id", "ORD-102938"), ("order.items", "[{\"sku\":\"SKU-4411\",\"qty\":2}]"), ("order.total", "3999"), ("order.currency", "USD")],
        &[("order.id", "ORD-550017"), ("order.items", "[{\"sku\":\"SKU-9021\",\"qty\":1}]"), ("order.total", "12500"), ("order.currency", "EUR")],
        &[("order.id", "ORD-884402"), ("order.items", "[{\"sku\":\"SKU-1002\",\"qty\":9}]"), ("order.total", "780"), ("order.currency", "GBP")],
        &[("order.id", "ORD-203344"), ("order.items", "[{\"sku\":\"SKU-7755\",\"qty\":4}]"), ("order.total", "64000"), ("order.currency", "USD")],
        &[("order.id", "ORD-777001"), ("order.items", "[{\"sku\":\"SKU-3003\",\"qty\":1}]"), ("order.total", "199"), ("order.currency", "EUR")],
    ],
    [
        &[("config.mode", "strict"), ("config.retries", "3"), ("config.timeout_ms", "5000"), ("config.endpoints", "[\"https://api.example.com/v1\"]")],
        &[("config.mode", "balanced"), ("config.retries", "0"), ("config.timeout_ms", "1200"), ("config.endpoints", "[\"https://edge.example.net\"]")],
        &[("config.mode", "fast"), ("config.retries", "10"), ("config.timeout_ms", "60000"), ("config.endpoints", "[\"https://a.example.org\",\"https://b.example.org\"]")],
        &[("config.mode", "strict"), ("config.retries", "5"), ("config.timeout_ms", "250"), ("config.endpoints", "[\"https://cache.example.dev\"]")],
        &[("config.mode", "balanced"), ("config.retries", "2"), ("config.timeout_ms", "30000"), ("config.endpoints", "[\"https://svc.example.io\"]")],
    ],
    [
        &[("event.type", "purchase"), ("event.ts", "2026-03-14T09:30:00Z"), ("event.severity", "high"), ("event.payload.attempt", "1")],
        &[("event.type", "click"), ("event.ts", "2026-01-02T23:59:59Z"), ("event.severity", "low"), ("event.payload.attempt", "3")],
        &[("event.type", "view"), ("event.ts", "2025-12-31T00:00:00Z"), ("event.severity", "medium"), ("event.payload.attempt", "2")],
        &[("event.type", "purchase"), ("event.ts", "2026-06-01T12:00:00Z"), ("event.severity", "medium"), ("event.payload.attempt", "5")],
        &[("event.type", "click"), ("event.ts", "2026-09-09T09:09:09Z"), ("event.severity", "high"), ("event.payload.attempt", "4")],
    ],
    [
        &[("page.page", "1"), ("page.per_page", "25"), ("page.sort", "asc"), ("page.filters", "[\"status:open\"]")],
        &[("page.page", "7"), ("page.per_page", "100"), ("page.sort", "desc"), ("page.filters", "[]")],
        &[("page.page", "1000"), ("page.per_page", "1"), ("page.sort", "asc"), ("page.filters", "[\"team:core\",\"label:bug\"]")],
        &[("page.page", "42"), ("page.per_page", "50"), ("page.sort", "desc"), ("page.filters", "[\"owner:me\"]")],
        &[("page.page", "3"), ("page.per_page", "10"), ("page.sort", "asc"), ("page.filters", "[]")],
    ],
];

/// Builds the 25 schema tasks (5 schemas x 5 value sets).
pub fn schema_tasks() -> Vec<SchemaTask> {
    let mut out = Vec::with_capacity(25);
    for (s, variants) in VARIANTS.iter().enumerate() {
        for (v, values) in variants.iter().enumerate() {
            let mut checks = base_checks(s);
            for (path, value) in values.iter() {
                let rule = if value.starts_with('[') || value.starts_with('{') {
                    Rule::ExactJson(value)
                } else if let Ok(n) = value.parse::<i64>() {
                    Rule::ExactInt(n)
                } else {
                    Rule::ExactStr(value)
                };
                checks.push((path, rule));
            }
            out.push(SchemaTask {
                id: format!("schema-{s}{v}"),
                schema: SCHEMAS[s],
                values: values.to_vec(),
                checks,
            });
        }
    }
    out
}

impl SchemaTask {
    /// Prompt: schema + exact values + a strict JSON-only output contract.
    pub fn prompt(&self) -> String {
        let values = self
            .values
            .iter()
            .map(|(path, value)| format!("{path} = {value}"))
            .collect::<Vec<_>>()
            .join("\n");
        format!(
            "Return one JSON object that satisfies this schema:\n{schema}\n\nUse exactly these values (paths are relative to the object root):\n{values}\n\nReply with only the JSON object, no prose and no code fences.",
            schema = self.schema
        )
    }
}

/// Checks one rule against a parsed value.
pub fn check_rule(rule: Rule, value: Option<&Json>) -> Result<(), String> {
    let Some(value) = value else {
        return Err("missing value".to_string());
    };
    match rule {
        Rule::ExactStr(want) => match value.as_str() {
            Some(got) if got == want => Ok(()),
            Some(got) => Err(format!("expected {want:?}, got {got:?}")),
            None => Err(format!("expected string {want:?}")),
        },
        Rule::ExactJson(want) => {
            let expected = crate::verify::json_value::parse(want)?;
            if &expected == value {
                Ok(())
            } else {
                Err(format!("expected JSON {want}"))
            }
        }
        Rule::ExactInt(want) => match value.as_i64() {
            Some(got) if got == want => Ok(()),
            Some(got) => Err(format!("expected {want}, got {got}")),
            None => Err(format!("expected integer {want}")),
        },
        Rule::StrLen(min, max) => match value.as_str() {
            Some(got) if got.chars().count() >= min && got.chars().count() <= max => Ok(()),
            Some(got) => Err(format!("string length {} outside [{min}, {max}]", got.chars().count())),
            None => Err("expected string".to_string()),
        },
        Rule::Int(min, max) => match value.as_i64() {
            Some(got) if got >= min && got <= max => Ok(()),
            Some(got) => Err(format!("{got} outside [{min}, {max}]")),
            None => Err("expected integer".to_string()),
        },
        Rule::ArrayLen(min, max) => match value.as_array() {
            Some(items) if items.len() >= min && items.len() <= max => Ok(()),
            Some(items) => Err(format!("array length {} outside [{min}, {max}]", items.len())),
            None => Err("expected array".to_string()),
        },
        Rule::Enum(allowed) => match value.as_str() {
            Some(got) if allowed.contains(&got) => Ok(()),
            Some(got) => Err(format!("{got:?} not in {allowed:?}")),
            None => Err(format!("expected one of {allowed:?}")),
        },
        Rule::Digits(prefix, len) => match value.as_str() {
            Some(got)
                if got.starts_with(prefix)
                    && got.len() == prefix.len() + len
                    && got[prefix.len()..].chars().all(|c| c.is_ascii_digit()) =>
            {
                Ok(())
            }
            Some(got) => Err(format!("{got:?} is not {prefix} + {len} digits")),
            None => Err(format!("expected {prefix} + {len} digits")),
        },
        Rule::Email => match value.as_str() {
            Some(got) if is_email(got) => Ok(()),
            Some(got) => Err(format!("{got:?} is not an email")),
            None => Err("expected email string".to_string()),
        },
        Rule::HttpsUrl => match value.as_str() {
            Some(got) if got.starts_with("https://") && got.len() > 8 && !got.contains(' ') => Ok(()),
            Some(got) => Err(format!("{got:?} is not an https URL")),
            None => Err("expected https URL".to_string()),
        },
        Rule::IsoDate => match value.as_str() {
            Some(got) if is_iso_utc(got) => Ok(()),
            Some(got) => Err(format!("{got:?} is not ISO-8601 UTC")),
            None => Err("expected ISO-8601 UTC string".to_string()),
        },
    }
}

fn is_email(s: &str) -> bool {
    let mut parts = s.split('@');
    let (Some(local), Some(domain), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    !local.is_empty()
        && domain.contains('.')
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && !s.contains(' ')
}

fn is_iso_utc(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 20 {
        return false;
    }
    let digits_at = |idx: &[usize]| idx.iter().all(|&i| b[i].is_ascii_digit());
    let seps = b[4] == b'-' && b[7] == b'-' && b[10] == b'T' && b[13] == b':' && b[16] == b':' && b[19] == b'Z';
    if !(seps && digits_at(&[0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18])) {
        return false;
    }
    let num = |from: usize, to: usize| s[from..to].parse::<u32>().unwrap_or(0);
    (1..=12).contains(&num(5, 7))
        && (1..=31).contains(&num(8, 10))
        && num(11, 13) <= 23
        && num(14, 16) <= 59
        && num(17, 19) <= 60
}
