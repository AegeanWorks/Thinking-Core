//! Hot-resident localhost (`127.0.0.1`) IPC daemon with strict safety bounds:
//! - Binds strictly `127.0.0.1` (never `0.0.0.0`).
//! - Caps request lines at `4 MiB` (`MAX_REQUEST_BYTES`).
//! - Sets explicit socket read/write timeouts (zero indefinite hangs).
//! - Clean `SHUTDOWN` command for zero-orphan RAII teardown.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::Duration;

use crate::engine::arbiter::{ArbiterState, GpuJob, JobPriority};
use crate::engine::live_session::LiveCoreSession;
use crate::engine::wave_chain::VerificationTier;

pub const MAX_REQUEST_BYTES: u64 = 4 * 1024 * 1024;
const CONNECT_TIMEOUT: Duration = Duration::from_millis(200);
const SOCKET_TIMEOUT: Duration = Duration::from_secs(5);

/// Events forwarded from `LocalDaemon` to an attached hot-resident GPU model.
pub enum DaemonGpuEvent<'a> {
    Generate {
        max_tokens: usize,
        think: bool,
        prompt: &'a str,
    },
    /// Same as `Generate`, but the hook may write `TOKEN <hex>` lines directly
    /// to the client stream before returning the final `END <json>` payload.
    GenerateStream {
        max_tokens: usize,
        think: bool,
        prompt: &'a str,
    },
    Reset,
    /// Run `waves` verified-task micro-waves now.
    Train {
        waves: usize,
    },
    /// STATUS extension: the hook may append learned-expert/training counters.
    Status,
    Grow {
        label: &'a str,
        max_hot_slots: usize,
    },
    Rollback {
        target_slots: usize,
    },
}

/// Single-threaded localhost IPC daemon wrapping `LiveCoreSession`.
pub struct LocalDaemon {
    listener: TcpListener,
    local_addr: SocketAddr,
}

impl LocalDaemon {
    /// Binds strictly on `127.0.0.1:<port>` (pass `0` for an ephemeral test port).
    pub fn bind_localhost(port: u16) -> Result<Self, String> {
        let addr = format!("127.0.0.1:{port}");
        let listener = TcpListener::bind(&addr)
            .map_err(|e| format!("Failed binding localhost daemon on '{addr}': {e}"))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| format!("Failed reading bound daemon address: {e}"))?;
        Ok(Self {
            listener,
            local_addr,
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Serves requests sequentially until `SHUTDOWN` is received (zero concurrent GPU races).
    /// Per-connection I/O errors are isolated so a single bad client never kills the daemon.
    pub fn serve_until_shutdown(&self, session: &mut LiveCoreSession) -> Result<(), String> {
        self.serve_with_generate_hook(session, |_, _, _| {
            Err("No hot-resident model loaded. Start daemon with 'thinking-core up --model <dir>'.".to_string())
        })
    }

    /// Serves IPC commands including `GENERATE <max_tokens> <think:0|1> <prompt>` via `on_generate`.
    pub fn serve_with_generate_hook<F>(
        &self,
        session: &mut LiveCoreSession,
        mut on_generate: F,
    ) -> Result<(), String>
    where
        F: FnMut(usize, bool, &str) -> Result<String, String>,
    {
        self.serve_with_event_hook(session, |ev| match ev {
            DaemonGpuEvent::Generate {
                max_tokens,
                think,
                prompt,
            } => on_generate(max_tokens, think, prompt),
            DaemonGpuEvent::GenerateStream { .. } => {
                Err("streaming requires 'thinking-core up --model <dir>'.".to_string())
            }
            DaemonGpuEvent::Reset => Ok(String::new()),
            DaemonGpuEvent::Train { .. } => {
                Err("training requires `thinking-core up --model <dir> --train`.".to_string())
            }
            DaemonGpuEvent::Status => Ok(String::new()),
            DaemonGpuEvent::Grow { .. } | DaemonGpuEvent::Rollback { .. } => Ok(String::new()),
        })
    }

    /// Serves IPC commands and forwards both `GENERATE` and `GROW` events to a hot GPU model.
    pub fn serve_with_event_hook<F>(
        &self,
        session: &mut LiveCoreSession,
        mut on_event: F,
    ) -> Result<(), String>
    where
        F: FnMut(DaemonGpuEvent<'_>) -> Result<String, String>,
    {
        self.serve_with_writer_hook(session, |ev, _| on_event(ev))
    }

    /// Serves IPC commands and forwards an optional client writer for streaming events.
    pub fn serve_with_writer_hook<F>(
        &self,
        session: &mut LiveCoreSession,
        mut on_event: F,
    ) -> Result<(), String>
    where
        F: FnMut(DaemonGpuEvent<'_>, Option<&mut TcpStream>) -> Result<String, String>,
    {
        for incoming in self.listener.incoming() {
            let stream = match incoming {
                Ok(s) => s,
                Err(e) => return Err(format!("Daemon accept error: {e}")),
            };
            match handle_connection(stream, session, &mut on_event) {
                Ok(true) => break,
                Ok(false) => {}
                Err(e) => {
                    // Isolate client disconnect/timeout; keep hot daemon alive.
                    eprintln!("Daemon client error: {e}");
                }
            }
        }
        Ok(())
    }
}

fn handle_connection<F>(
    mut stream: TcpStream,
    session: &mut LiveCoreSession,
    on_event: &mut F,
) -> Result<bool, String>
where
    F: FnMut(DaemonGpuEvent<'_>, Option<&mut TcpStream>) -> Result<String, String>,
{
    let _ = stream.set_read_timeout(Some(SOCKET_TIMEOUT));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));

    let limited = stream.try_clone().map_err(|e| format!("Clone stream: {e}"))?.take(MAX_REQUEST_BYTES);
    let mut reader = BufReader::new(limited);
    let mut line = String::new();
    let bytes_read = reader
        .read_line(&mut line)
        .map_err(|e| format!("Daemon read error: {e}"))?;
    if bytes_read == 0 {
        return Ok(false);
    }

    let cmd = line.trim();
    let (reply, shutdown) = match cmd {
        "PING" => ("PONG".to_string(), false),
        "STATUS" => {
            let extra = match on_event(DaemonGpuEvent::Status, None) {
                Ok(s) if !s.is_empty() => format!(" {s}"),
                _ => String::new(),
            };
            (
                format!(
                    "OK version={} kv_epoch={} active_slot={} chain_len={}{extra}",
                    session.weight_version,
                    session.kv_epoch,
                    session.active_slot,
                    session.chain.len()
                ),
                false,
            )
        }
        "ROLLBACK" => match session.rollback_quality_to_verified(VerificationTier::Tier15Canary) {
            Ok(rep) => {
                let target_slots = session
                    .model
                    .blocks
                    .last()
                    .map_or(1, |b| b.mlp_experts.experts.len());
                match on_event(DaemonGpuEvent::Rollback { target_slots }, None) {
                    Ok(extra) if !extra.is_empty() => (
                        format!(
                            "OK restored={} quarantined={} {extra}",
                            rep.restored_version,
                            rep.quarantined_versions.len()
                        ),
                        false,
                    ),
                    Ok(_) => (
                        format!(
                            "OK restored={} quarantined={}",
                            rep.restored_version,
                            rep.quarantined_versions.len()
                        ),
                        false,
                    ),
                    Err(e) => (format!("ERR {e}"), false),
                }
            }
            Err(e) => (format!("ERR {e}"), false),
        },
        "RESET" => {
            if session.arbiter.state() != &ArbiterState::Idle {
                ("ERR gpu_arbiter_busy".to_string(), false)
            } else {
                match on_event(DaemonGpuEvent::Reset, None) {
                    Ok(extra) if !extra.is_empty() => (format!("OK reset {extra}"), false),
                    Ok(_) => ("OK reset".to_string(), false),
                    Err(e) => (format!("ERR {e}"), false),
                }
            }
        }
        other if other == "TRAIN" || other.starts_with("TRAIN ") => {
            if session.arbiter.state() != &ArbiterState::Idle {
                ("ERR gpu_arbiter_busy".to_string(), false)
            } else {
                let arg = other.strip_prefix("TRAIN").unwrap_or("").trim();
                let parsed_waves = if arg.is_empty() {
                    Ok(1usize)
                } else {
                    arg.parse::<usize>().map(|n| n.clamp(1, 8))
                };
                match parsed_waves {
                    Err(_) => (format!("ERR invalid_train_waves '{arg}'"), false),
                    Ok(waves) => match on_event(DaemonGpuEvent::Train { waves }, None) {
                        Ok(extra) if !extra.is_empty() => {
                            if extra
                                .split_whitespace()
                                .find_map(|tok| tok.strip_prefix("accepted_now="))
                                .and_then(|v| v.parse::<usize>().ok())
                                .is_some_and(|n| n > 0)
                            {
                                session.record_external_train_wave("gpu");
                            }
                            (format!("OK {extra}"), false)
                        }
                        Ok(_) => ("OK train".to_string(), false),
                        Err(e) => (format!("ERR {e}"), false),
                    },
                }
            }
        }
        "SHUTDOWN" => ("OK shutting_down".to_string(), true),
        other if other.starts_with("GROW ") => {
            let label = other.strip_prefix("GROW ").unwrap_or("").trim();
            if let Err(e) = session.validate_grow_expert_slot(label) {
                (format!("ERR {e}"), false)
            } else {
                match on_event(
                    DaemonGpuEvent::Grow {
                        label,
                        max_hot_slots: session.guard.max_hot_slots,
                    },
                    None,
                ) {
                    Ok(extra) => match session.grow_expert_slot(label) {
                        Ok(slot) if !extra.is_empty() => {
                            (format!("OK spawned_slot={slot} {extra}"), false)
                        }
                        Ok(slot) => (format!("OK spawned_slot={slot}"), false),
                        Err(e) => (format!("ERR {e}"), false),
                    },
                    Err(e) => (format!("ERR {e}"), false),
                }
            }
        }
        other if other.starts_with("GENERATE ") || other.starts_with("GENERATE_STREAM ") => {
            let streaming = other.starts_with("GENERATE_STREAM ");
            let rest = if streaming {
                other.strip_prefix("GENERATE_STREAM ").unwrap_or("")
            } else {
                other.strip_prefix("GENERATE ").unwrap_or("")
            };
            let mut parts = rest.splitn(3, ' ');
            let max_tokens = parts.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(32).clamp(1, 512);
            let think = parts.next().map(|s| s == "1").unwrap_or(false);
            let prompt = parts.next().unwrap_or("").trim();
            if prompt.is_empty() {
                ("ERR empty_prompt".to_string(), false)
            } else if session.arbiter.state() != &ArbiterState::Idle {
                ("ERR gpu_arbiter_busy".to_string(), false)
            } else {
                session.arbiter.submit(GpuJob {
                    id: "ipc-generate".to_string(),
                    priority: JobPriority::UserTurn,
                });
                let _ = session.arbiter.start_next();
                let res = if streaming {
                    on_event(
                        DaemonGpuEvent::GenerateStream {
                            max_tokens,
                            think,
                            prompt,
                        },
                        Some(&mut stream),
                    )
                } else {
                    on_event(
                        DaemonGpuEvent::Generate {
                            max_tokens,
                            think,
                            prompt,
                        },
                        None,
                    )
                };
                let _ = session.arbiter.finish_active();
                match res {
                    Ok(resp) => (resp.replace('\n', "\\n"), false),
                    Err(e) => (format!("ERR {e}"), false),
                }
            }
        }
        other => (format!("ERR unknown_command '{other}'"), false),
    };

    let wire_reply = reply.replace(['\r', '\n'], " ");
    stream
        .write_all(format!("{wire_reply}\n").as_bytes())
        .map_err(|e| format!("Daemon write error: {e}"))?;
    let _ = stream.flush();
    Ok(shutdown)
}

/// Thin `<1 ms` localhost IPC client helper.
pub fn send_command(addr: SocketAddr, command: &str) -> Result<String, String> {
    send_command_with_timeout(addr, command, SOCKET_TIMEOUT)
}

/// Localhost IPC client helper with configurable response timeout (used by `ask` for long generations).
pub fn send_command_with_timeout(
    addr: SocketAddr,
    command: &str,
    timeout: Duration,
) -> Result<String, String> {
    let mut stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT)
        .map_err(|e| format!("Failed connecting to daemon at {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(SOCKET_TIMEOUT));
    stream
        .write_all(format!("{command}\n").as_bytes())
        .map_err(|e| format!("Failed sending command '{command}': {e}"))?;
    let _ = stream.flush();

    let mut reader = BufReader::new(stream.take(MAX_REQUEST_BYTES));
    let mut reply = String::new();
    let n = reader
        .read_line(&mut reply)
        .map_err(|e| format!("Failed reading daemon reply: {e}"))?;
    if n == 0 {
        return Err("Daemon closed connection without replying (EOF).".to_string());
    }
    Ok(reply.trim().to_string())
}

/// Lowercase hex encoding for stream `TOKEN <hex>` payloads.
pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn preview_utf8(s: &str, max_bytes: usize) -> &str {
    let mut end = s.len().min(max_bytes);
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn hex_decode(hex: &str) -> Result<Vec<u8>, String> {
    if !hex.len().is_multiple_of(2) {
        return Err(format!("Odd-length hex stream token '{}'.", preview_utf8(hex, 32)));
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    let bytes = hex.as_bytes();
    let nibble = |c: u8| -> Result<u8, String> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(format!("Invalid hex stream token '{}'.", preview_utf8(hex, 32))),
        }
    };
    let mut i = 0;
    while i < bytes.len() {
        out.push((nibble(bytes[i])? << 4) | nibble(bytes[i + 1])?);
        i += 2;
    }
    Ok(out)
}

/// Sends a streaming command and forwards each `TOKEN <hex>` payload to `on_token`.
///
/// Returns the final `END ...` or `ERR ...` line. `timeout` is the per-read socket
/// timeout, so a slow generation resets it on every streamed token.
pub fn send_stream_command<F>(
    addr: SocketAddr,
    command: &str,
    timeout: Duration,
    mut on_token: F,
) -> Result<String, String>
where
    F: FnMut(&[u8]),
{
    let mut stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT)
        .map_err(|e| format!("Failed connecting to daemon at {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(SOCKET_TIMEOUT));
    stream
        .write_all(format!("{command}\n").as_bytes())
        .map_err(|e| format!("Failed sending command '{command}': {e}"))?;
    let _ = stream.flush();

    let mut reader = BufReader::new(stream.take(64 * 1024 * 1024));
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("Failed reading daemon stream: {e}"))?;
        if n == 0 {
            return Err("Daemon closed the stream before END.".to_string());
        }
        let reply = line.trim_end_matches(['\r', '\n']);
        if let Some(payload) = reply.strip_prefix("TOKEN ") {
            on_token(&hex_decode(payload.trim())?);
        } else if reply.starts_with("END ") || reply.starts_with("ERR ") {
            return Ok(reply.to_string());
        } else {
            return Err(format!("Unexpected daemon stream reply: {reply}"));
        }
    }
}