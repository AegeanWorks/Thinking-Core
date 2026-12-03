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
const SOCKET_TIMEOUT: Duration = Duration::from_secs(5);

/// Events forwarded from `LocalDaemon` to an attached hot-resident GPU model.
pub enum DaemonGpuEvent<'a> {
    Generate {
        max_tokens: usize,
        think: bool,
        prompt: &'a str,
    },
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
        for incoming in self.listener.incoming() {
            let stream = match incoming {
                Ok(s) => s,
                Err(e) => return Err(format!("Daemon accept error: {e}")),
            };
            match handle_connection(stream, session, &mut on_event) {
                Ok(true) => break,
                Ok(false) => {}
                Err(_) => {
                    // Isolate client disconnect/timeout; keep hot daemon alive.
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
    F: FnMut(DaemonGpuEvent<'_>) -> Result<String, String>,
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
        "STATUS" => (
            format!(
                "OK version={} kv_epoch={} active_slot={} chain_len={}",
                session.weight_version,
                session.kv_epoch,
                session.active_slot,
                session.chain.len()
            ),
            false,
        ),
        "ROLLBACK" => match session.rollback_quality_to_verified(VerificationTier::Tier15Canary) {
            Ok(rep) => {
                let target_slots = session
                    .model
                    .blocks
                    .last()
                    .map_or(1, |b| b.mlp_experts.experts.len());
                let extra = match on_event(DaemonGpuEvent::Rollback { target_slots }) {
                    Ok(s) if !s.is_empty() => format!(" {s}"),
                    _ => String::new(),
                };
                (
                    format!(
                        "OK restored={} quarantined={}{extra}",
                        rep.restored_version,
                        rep.quarantined_versions.len()
                    ),
                    false,
                )
            }
            Err(e) => (format!("ERR {e}"), false),
        },
        "SHUTDOWN" => ("OK shutting_down".to_string(), true),
        other if other.starts_with("GROW ") => {
            let label = other.trim_start_matches("GROW ").trim();
            if let Err(e) = session.validate_grow_expert_slot(label) {
                (format!("ERR {e}"), false)
            } else {
                match on_event(DaemonGpuEvent::Grow {
                    label,
                    max_hot_slots: session.guard.max_hot_slots,
                }) {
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
        other if other.starts_with("GENERATE ") => {
            let rest = other.trim_start_matches("GENERATE ");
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
                let res = on_event(DaemonGpuEvent::Generate {
                    max_tokens,
                    think,
                    prompt,
                });
                let _ = session.arbiter.finish_active();
                match res {
                    Ok(resp) => (resp.replace('\n', "\\n"), false),
                    Err(e) => (format!("ERR {e}"), false),
                }
            }
        }
        other => (format!("ERR unknown_command '{other}'"), false),
    };

    stream
        .write_all(format!("{reply}\n").as_bytes())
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
    let mut stream = TcpStream::connect_timeout(&addr, SOCKET_TIMEOUT)
        .map_err(|e| format!("Failed connecting to daemon at {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(SOCKET_TIMEOUT));
    stream
        .write_all(format!("{command}\n").as_bytes())
        .map_err(|e| format!("Failed sending command '{command}': {e}"))?;
    let _ = stream.flush();

    let mut reader = BufReader::new(stream.take(MAX_REQUEST_BYTES));
    let mut reply = String::new();
    reader
        .read_line(&mut reply)
        .map_err(|e| format!("Failed reading daemon reply: {e}"))?;
    Ok(reply.trim().to_string())
}
