//! Hot-resident localhost (`127.0.0.1`) IPC daemon with strict safety bounds:
//! - Binds strictly `127.0.0.1` (never `0.0.0.0`).
//! - Caps request lines at `4 MiB` (`MAX_REQUEST_BYTES`).
//! - Sets explicit socket read/write timeouts (zero indefinite hangs).
//! - Clean `SHUTDOWN` command for zero-orphan RAII teardown.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::Duration;

use crate::engine::live_session::LiveCoreSession;
use crate::engine::wave_chain::VerificationTier;

pub const MAX_REQUEST_BYTES: u64 = 4 * 1024 * 1024;
const SOCKET_TIMEOUT: Duration = Duration::from_secs(5);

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
        for incoming in self.listener.incoming() {
            let stream = match incoming {
                Ok(s) => s,
                Err(e) => return Err(format!("Daemon accept error: {e}")),
            };
            match handle_connection(stream, session) {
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

fn handle_connection(mut stream: TcpStream, session: &mut LiveCoreSession) -> Result<bool, String> {
    let _ = stream.set_read_timeout(Some(SOCKET_TIMEOUT));
    let _ = stream.set_write_timeout(Some(SOCKET_TIMEOUT));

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
            Ok(rep) => (
                format!(
                    "OK restored={} quarantined={}",
                    rep.restored_version,
                    rep.quarantined_versions.len()
                ),
                false,
            ),
            Err(e) => (format!("ERR {e}"), false),
        },
        "SHUTDOWN" => ("OK shutting_down".to_string(), true),
        other if other.starts_with("GROW ") => {
            let label = other.trim_start_matches("GROW ").trim();
            match session.grow_expert_slot(label) {
                Ok(slot) => (format!("OK spawned_slot={slot}"), false),
                Err(e) => (format!("ERR {e}"), false),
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
    let mut stream = TcpStream::connect_timeout(&addr, SOCKET_TIMEOUT)
        .map_err(|e| format!("Failed connecting to daemon at {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(SOCKET_TIMEOUT));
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
