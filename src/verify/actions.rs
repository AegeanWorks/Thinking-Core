//! Pure Functional Core foundation for OS, Web Search, Browser, and Custom actions.
//!
//! Zero I/O: parses `<action>...</action>` invocations and enforces deny-by-default
//! `ActionPolicy` (basename shell-wrapper blocklist, allowlisted programs/domains,
//! bracketed IPv6 + IPv4-mapped SSRF protection) before any edge executor runs.

use std::net::{IpAddr, Ipv4Addr};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrowserOp {
    Navigate,
    Click,
    Type,
    ReadDom,
    Screenshot,
}

/// Typed action emitted by the Thinking Core's weights inside `<action>...</action>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActionRequest {
    OsCommand {
        program: String,
        args: Vec<String>,
    },
    WebSearch {
        query: String,
        max_results: usize,
    },
    Browser {
        op: BrowserOp,
        target: String,
        value: Option<String>,
    },
    /// Extensible plugin action (audio, 3D, Blender, DB, etc.) — deny-by-default.
    Custom {
        domain: String,
        op: String,
        payload: String,
    },
}

/// Bounded observation returned from an edge `ActionExecutor` to the core.
/// `binary_payload` bridges visual/audio observations (e.g. screenshots) into `ModalityEncoder`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionObservation {
    pub ok: bool,
    pub output: String,
    pub binary_payload: Option<Vec<u8>>,
    pub truncated: bool,
}

/// Deny-by-default safety policy validating every `ActionRequest` in pure Rust.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionPolicy {
    pub allowed_programs: Vec<String>,
    pub allow_web_search: bool,
    pub allow_browser: bool,
    pub allowed_custom_domains: Vec<String>,
    pub max_observation_bytes: usize,
}

impl Default for ActionPolicy {
    fn default() -> Self {
        Self::deny_all()
    }
}

impl ActionPolicy {
    pub fn deny_all() -> Self {
        Self {
            allowed_programs: Vec::new(),
            allow_web_search: false,
            allow_browser: false,
            allowed_custom_domains: Vec::new(),
            max_observation_bytes: 64 * 1024,
        }
    }

    /// Validates `req` strictly before any Imperative Shell execution.
    pub fn validate(&self, req: &ActionRequest) -> Result<(), String> {
        match req {
            ActionRequest::OsCommand { program, .. } => validate_os_program(program, &self.allowed_programs),
            ActionRequest::WebSearch { query, max_results } => {
                if !self.allow_web_search {
                    return Err("ActionPolicy denied: web search is disabled.".to_string());
                }
                if query.trim().is_empty() || *max_results == 0 || *max_results > 20 {
                    return Err("ActionPolicy denied: invalid web search query or max_results.".to_string());
                }
                Ok(())
            }
            ActionRequest::Browser { op, target, .. } => {
                if !self.allow_browser {
                    return Err("ActionPolicy denied: browser actions are disabled.".to_string());
                }
                if *op == BrowserOp::Navigate {
                    validate_https_public_url(target)?;
                } else if target.trim().is_empty() {
                    return Err("ActionPolicy denied: empty browser target.".to_string());
                }
                Ok(())
            }
            ActionRequest::Custom { domain, op, .. } => {
                if domain.trim().is_empty() || op.trim().is_empty() {
                    return Err("ActionPolicy denied: empty custom domain or op.".to_string());
                }
                if !self.allowed_custom_domains.iter().any(|d| d == domain) {
                    return Err(format!(
                        "ActionPolicy denied: custom domain '{domain}' is not allowlisted."
                    ));
                }
                Ok(())
            }
        }
    }
}

fn normalized_program_stem(program: &str) -> String {
    let base = program.rsplit(['/', '\\']).next().unwrap_or(program);
    let lower = base.to_ascii_lowercase();
    lower.strip_suffix(".exe").unwrap_or(&lower).to_string()
}

fn validate_os_program(program: &str, allowlist: &[String]) -> Result<(), String> {
    if program.trim().is_empty() {
        return Err("ActionPolicy denied: empty OS program.".to_string());
    }
    let stem = normalized_program_stem(program);
    const SHELL_WRAPPERS: [&str; 6] = ["sh", "bash", "zsh", "cmd", "powershell", "pwsh"];
    if SHELL_WRAPPERS.contains(&stem.as_str()) {
        return Err(format!(
            "ActionPolicy denied: shell wrapper '{program}' is forbidden."
        ));
    }
    if !allowlist.iter().any(|a| normalized_program_stem(a) == stem) {
        return Err(format!(
            "ActionPolicy denied: OS program '{program}' is not in allowed_programs."
        ));
    }
    Ok(())
}

fn is_forbidden_ipv4(ip: Ipv4Addr) -> bool {
    ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_unspecified()
        || ip.is_broadcast()
        || ip.is_multicast()
}

/// Validates strictly `https://` public URLs, properly handling `user@`, bracketed
/// `[ipv6]:port`, IPv4/IPv6 addresses, and IPv4-mapped IPv6 (`::ffff:127.0.0.1`).
pub fn validate_https_public_url(url: &str) -> Result<(), String> {
    let trimmed = url.trim();
    let rest = trimmed
        .strip_prefix("https://")
        .ok_or_else(|| format!("ActionPolicy denied: URL '{trimmed}' must use https://."))?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() {
        return Err("ActionPolicy denied: URL has empty host.".to_string());
    }
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let host = if let Some(after_open) = host_port.strip_prefix('[') {
        after_open
            .split(']')
            .next()
            .ok_or_else(|| "ActionPolicy denied: malformed IPv6 bracket host.".to_string())?
    } else {
        host_port.split(':').next().unwrap_or(host_port)
    };

    let host_lower = host.to_ascii_lowercase();
    if host_lower.is_empty()
        || host_lower == "localhost"
        || host_lower.ends_with(".localhost")
        || host_lower.ends_with(".local")
    {
        return Err(format!("ActionPolicy denied: local host '{host}' blocked (SSRF)."));
    }

    if let Ok(ip) = host_lower.parse::<IpAddr>() {
        let blocked = match ip {
            IpAddr::V4(v4) => is_forbidden_ipv4(v4),
            IpAddr::V6(v6) => {
                v6.is_loopback()
                    || v6.is_unspecified()
                    || v6.is_multicast()
                    || v6.is_unique_local()
                    || v6.is_unicast_link_local()
                    || v6.to_ipv4_mapped().is_some_and(is_forbidden_ipv4)
            }
        };
        if blocked {
            return Err(format!("ActionPolicy denied: private/loopback IP '{host}' blocked (SSRF)."));
        }
    }
    Ok(())
}

/// Parses a single `<action>...</action>` tag of the form:
/// - `<action>os: git status</action>`
/// - `<action>search: rust rocm</action>`
/// - `<action>browser: navigate https://example.com</action>`
/// - `<action>custom: audio synth C4</action>`
pub fn parse_action_tag(raw: &str) -> Result<ActionRequest, String> {
    let start = raw
        .find("<action>")
        .ok_or_else(|| "No <action> tag found.".to_string())?
        + "<action>".len();
    let end = raw[start..]
        .find("</action>")
        .ok_or_else(|| "Unterminated <action> tag.".to_string())?
        + start;
    let body = raw[start..end].trim();

    if let Some(rest) = body.strip_prefix("os:") {
        let parts: Vec<String> = rest.split_whitespace().map(String::from).collect();
        let Some((program, args)) = parts.split_first() else {
            return Err("Empty os: action.".to_string());
        };
        return Ok(ActionRequest::OsCommand {
            program: program.clone(),
            args: args.to_vec(),
        });
    }
    if let Some(rest) = body.strip_prefix("search:") {
        let query = rest.trim();
        if query.is_empty() {
            return Err("Empty search: action.".to_string());
        }
        return Ok(ActionRequest::WebSearch {
            query: query.to_string(),
            max_results: 5,
        });
    }
    if let Some(rest) = body.strip_prefix("browser:") {
        let mut parts = rest.split_whitespace();
        let op_str = parts.next().unwrap_or("");
        let target = parts.next().unwrap_or("").to_string();
        let value = {
            let rem: Vec<&str> = parts.collect();
            if rem.is_empty() {
                None
            } else {
                Some(rem.join(" "))
            }
        };
        let op = match op_str {
            "navigate" => BrowserOp::Navigate,
            "click" => BrowserOp::Click,
            "type" => BrowserOp::Type,
            "read_dom" => BrowserOp::ReadDom,
            "screenshot" => BrowserOp::Screenshot,
            other => return Err(format!("Unknown browser op '{other}'.")),
        };
        return Ok(ActionRequest::Browser { op, target, value });
    }
    if let Some(rest) = body.strip_prefix("custom:") {
        let mut parts = rest.split_whitespace();
        let domain = parts.next().unwrap_or("").to_string();
        let op = parts.next().unwrap_or("").to_string();
        let payload = parts.collect::<Vec<&str>>().join(" ");
        return Ok(ActionRequest::Custom {
            domain,
            op,
            payload,
        });
    }
    Err(format!("Unrecognized <action> payload: '{body}'."))
}
