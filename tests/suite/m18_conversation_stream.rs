//! Unit tests for the stateful multi-turn transcript, incremental UTF-8 stream
//! committer, and the daemon `GENERATE_STREAM` / `RESET` IPC path.

use std::io::Write;
use std::thread;
use std::time::Duration;

use thinking_core::backend::CpuBackend;
use thinking_core::engine::conversation::{ChatTranscript, Utf8StreamCommitter};
use thinking_core::engine::live_session::{LiveCoreSession, LiveInvariantGuard};
use thinking_core::eval::gates::Tier1KlGate;
use thinking_core::model::parts::ThinkingCoreModel;
use thinking_core::model::tokenizer::{
    format_smollm3_chat, smollm3_system_header, smollm3_user_turn, BpeTokenizer,
    SMOLLM3_ASSISTANT_END,
};
use thinking_core::shell::daemon::{
    send_command, send_stream_command, DaemonGpuEvent, LocalDaemon,
};
use thinking_core::types::ModelConfig;

/// Identity byte encoder: one token id per UTF-8 byte, so transcripts are text.
fn byte_encoder(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

fn ids_to_text(ids: &[u32]) -> String {
    String::from_utf8(ids.iter().map(|&b| b as u8).collect()).unwrap()
}

#[test]
fn chat_transcript_appends_turns_and_keeps_verified_prefix_stable() {
    let mut tr = ChatTranscript::new(None, false, byte_encoder);
    let header_len = tr.len();
    assert_eq!(header_len, smollm3_system_header(None, false).len());
    assert_eq!(tr.verified_len(), 0);
    assert_eq!(tr.turns(), 0);

    let prompt_len = tr.begin_user_turn("hi", byte_encoder);
    assert!(prompt_len > header_len);
    assert_eq!(
        ids_to_text(tr.ids()),
        format!("{}{}", smollm3_system_header(None, false), smollm3_user_turn("hi", false))
    );

    tr.finish_assistant_turn(&[b'y' as u32, b'o' as u32], 2, byte_encoder);
    assert_eq!(tr.turns(), 1);
    assert_eq!(tr.verified_len(), prompt_len + 2);
    assert_eq!(tr.len(), prompt_len + 2 + SMOLLM3_ASSISTANT_END.len());
    assert!(ids_to_text(tr.ids()).ends_with("yo<|im_end|>\n"));

    // Next turn: everything before the new user turn is byte-identical (exact KV reuse).
    let verified_before: Vec<u32> = tr.ids()[..tr.verified_len()].to_vec();
    tr.begin_user_turn("again", byte_encoder);
    assert_eq!(&tr.ids()[..verified_before.len()], verified_before.as_slice());
    assert!(ids_to_text(tr.ids()).ends_with(&smollm3_user_turn("again", false)));
}

#[test]
fn chat_transcript_switches_mode_and_resets_budget_safely() {
    let mut tr = ChatTranscript::new(None, false, byte_encoder);
    tr.begin_user_turn("hi", byte_encoder);
    tr.finish_assistant_turn(&[], 0, byte_encoder);

    assert!(tr.would_overflow(10_000, 1024));
    assert!(!tr.would_overflow(1, 1024));

    assert!(tr.ensure_thinking(true, byte_encoder));
    assert!(tr.thinking());
    assert_eq!(tr.turns(), 0);
    assert_eq!(tr.len(), smollm3_system_header(None, true).len());
    assert!(!tr.ensure_thinking(true, byte_encoder), "same mode must not reset");

    assert!(tr.ensure_thinking(false, byte_encoder));
    let resets = tr.resets();
    tr.reset(byte_encoder);
    assert_eq!(tr.resets(), resets + 1);
    assert_eq!(tr.len(), smollm3_system_header(None, false).len());
}

#[test]
fn format_smollm3_chat_is_exactly_header_plus_turn() {
    for think in [false, true] {
        assert_eq!(
            format_smollm3_chat(None, "2+2?", think),
            format!(
                "{}{}",
                smollm3_system_header(None, think),
                smollm3_user_turn("2+2?", think)
            )
        );
        assert_eq!(
            format_smollm3_chat(Some("Be terse."), "q", think),
            format!(
                "{}{}",
                smollm3_system_header(Some("Be terse."), think),
                smollm3_user_turn("q", think)
            )
        );
    }
}

#[test]
fn utf8_committer_holds_partial_multibyte_sequences() {
    let e_acute = "é".as_bytes();
    let mut c = Utf8StreamCommitter::default();
    assert_eq!(c.advance(&e_acute[..1]), "");
    assert_eq!(c.advance(e_acute), "é");
    assert_eq!(c.advance(e_acute), "");
    assert_eq!(c.sent_bytes(), e_acute.len());

    let rocket = "🚀".as_bytes();
    let mut c = Utf8StreamCommitter::default();
    for end in 1..rocket.len() {
        let mut raw = Vec::new();
        raw.extend_from_slice(&rocket[..end]);
        assert_eq!(c.advance(&raw), "", "byte {end} must not commit");
    }
    let mut full = rocket[..rocket.len() - 1].to_vec();
    full.push(rocket[rocket.len() - 1]);
    assert_eq!(c.advance(&full), "🚀");
}

#[test]
fn tokenizer_decode_bytes_matches_string_decode() {
    let tok_json = r#"{
      "added_tokens": [
        {"id": 100, "content": "<|im_start|>", "special": true},
        {"id": 101, "content": "<|im_end|>", "special": true},
        {"id": 102, "content": "think", "special": true},
        {"id": 103, "content": "endthink", "special": true}
      ],
      "model": {
        "type": "BPE",
        "vocab": {"h": 0, "i": 1, "hi": 2, "a": 4, "b": 5, "ab": 6},
        "merges": [["h", "i"], ["a", "b"]]
      }
    }"#;
    let tok = BpeTokenizer::from_json(tok_json).unwrap();
    let ids = tok.encode("<|im_start|>hi ab<|im_end|>");
    for skip in [false, true] {
        assert_eq!(
            tok.decode_bytes(&ids, skip),
            tok.decode(&ids, skip).as_bytes(),
            "decode_bytes must be lossless-equal to decode (skip_special={skip})"
        );
    }
}

fn session() -> LiveCoreSession {
    let b = CpuBackend;
    let cfg = ModelConfig::micro_test();
    let mut model = ThinkingCoreModel::new_seeded(cfg, 4, 2);
    let gate = Tier1KlGate::build(&b, &mut model, &[], 0.05, 3).unwrap();
    LiveCoreSession::new(model, gate, LiveInvariantGuard::default_v10(), 16)
}

#[test]
fn daemon_generate_stream_forwards_token_lines_and_reset() {
    let daemon = LocalDaemon::bind_localhost(0).unwrap();
    let addr = daemon.local_addr();
    let handle = thread::spawn(move || {
        let mut session = session();
        daemon
            .serve_with_writer_hook(&mut session, |ev, writer| match ev {
                DaemonGpuEvent::GenerateStream { prompt, .. } => {
                    let w = writer.ok_or_else(|| "stream writer missing".to_string())?;
                    w.write_all(b"TOKEN 6865\nTOKEN 6c6c6f\n")
                        .map_err(|e| e.to_string())?;
                    w.flush().map_err(|e| e.to_string())?;
                    Ok(format!("END {{\"text\":\"{prompt}\"}}"))
                }
                DaemonGpuEvent::Reset => Ok(String::new()),
                _ => Ok(String::new()),
            })
            .unwrap();
    });

    let mut text = String::new();
    let final_line = send_stream_command(
        addr,
        "GENERATE_STREAM 4 0 hi",
        Duration::from_secs(5),
        |bytes| text.push_str(&String::from_utf8_lossy(bytes)),
    )
    .unwrap();
    assert_eq!(text, "hello");
    assert_eq!(final_line, "END {\"text\":\"hi\"}");
    assert_eq!(send_command(addr, "RESET").unwrap(), "OK reset");

    let _ = send_command(addr, "SHUTDOWN").unwrap();
    handle.join().unwrap();
}

#[test]
fn daemon_stream_rejects_missing_writer_and_unknown_commands() {
    let daemon = LocalDaemon::bind_localhost(0).unwrap();
    let addr = daemon.local_addr();
    let handle = thread::spawn(move || {
        let mut session = session();
        daemon
            .serve_with_writer_hook(&mut session, |ev, writer| match ev {
                DaemonGpuEvent::GenerateStream { .. } => Ok(format!(
                    "END writer={}",
                    writer.is_some()
                )),
                _ => Ok(String::new()),
            })
            .unwrap();
    });

    let final_line = send_stream_command(
        addr,
        "GENERATE_STREAM 4 0 hi",
        Duration::from_secs(5),
        |_| {},
    )
    .unwrap();
    assert_eq!(final_line, "END writer=true");
    assert_eq!(
        send_command(addr, "NOPE").unwrap(),
        "ERR unknown_command 'NOPE'"
    );

    let _ = send_command(addr, "SHUTDOWN").unwrap();
    handle.join().unwrap();
}

#[test]
fn wave15_m4_utf8_invalid_byte_recovery_and_custom_system_reset() {
    let mut c = Utf8StreamCommitter::default();
    let buf = [b'o', b'k', 0xFF, b'!', b'?'];
    assert_eq!(c.advance(&buf), "ok");
    // Must not stall permanently on 0xFF; next advance emits trailing valid ASCII.
    assert_eq!(c.advance(&buf), "!?");

    let enc = |s: &str| s.as_bytes().iter().map(|&b| b as u32).collect::<Vec<u32>>();
    let mut t = ChatTranscript::new(Some("CUSTOM_SYS"), false, enc);
    let init_ids = t.ids().to_vec();
    t.begin_user_turn("hello", enc);
    t.reset(enc);
    assert_eq!(
        t.ids(),
        init_ids.as_slice(),
        "reset() must preserve custom system prompt"
    );
}
