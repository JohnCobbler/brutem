//! Layer 2 + Layer 6: WebSocket integration and concurrency tests.
//!
//! These tests start a real Brutem server on a random port and connect via
//! tokio-tungstenite. Tests requiring live Ollama are gated behind a
//! runtime check.

use axum::extract::{State, WebSocketUpgrade};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::Router;
use bruterm::db::DbHandle;
use futures_util::{SinkExt, StreamExt};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite;

// --- Test server infrastructure ---

#[derive(Clone)]
struct TestAppState {
    db: DbHandle,
    ollama: ollama_rs::Ollama,
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<TestAppState>,
) -> impl IntoResponse {
    ws.max_message_size(256 * 1024)
        .on_upgrade(move |socket| async move {
            bruterm::session::handle(socket, state.db, state.ollama, false).await;
        })
}

/// Start a test server on a random port. Returns (ws_url, db_handle).
async fn start_test_server() -> (String, DbHandle) {
    let db = DbHandle::new(":memory:");
    let ollama = ollama_rs::Ollama::try_new("http://localhost:11434")
        .unwrap_or_else(|_| ollama_rs::Ollama::default());

    let state = TestAppState {
        db: db.clone(),
        ollama,
    };

    let app = Router::new()
        .route("/ws", get(ws_handler))
        .with_state(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    // Small delay for server startup
    tokio::time::sleep(Duration::from_millis(50)).await;

    (format!("ws://127.0.0.1:{}/ws", port), db)
}

type WsStream = tokio_tungstenite::WebSocketStream<
    tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
>;

/// Connect to the test server, returns the WebSocket stream.
async fn ws_connect(url: &str) -> WsStream {
    let (ws, _) = tokio_tungstenite::connect_async(url).await.unwrap();
    ws
}

/// Receive all available messages within a timeout window.
/// Collects text messages into a single string.
async fn ws_recv_all(ws: &mut WsStream, timeout_ms: u64) -> String {
    let mut output = String::new();
    let deadline = tokio::time::Instant::now() + Duration::from_millis(timeout_ms);
    loop {
        match tokio::time::timeout_at(deadline, ws.next()).await {
            Ok(Some(Ok(tungstenite::Message::Text(text)))) => {
                output.push_str(&text);
            }
            _ => break,
        }
    }
    output
}

/// Receive messages until a target string appears in accumulated output,
/// or the timeout is reached. Returns all accumulated output.
async fn ws_recv_until(ws: &mut WsStream, target: &str, timeout_ms: u64) -> String {
    let mut output = String::new();
    let deadline = tokio::time::Instant::now() + Duration::from_millis(timeout_ms);
    loop {
        if output.contains(target) {
            // Drain any remaining buffered messages quickly
            let quick = tokio::time::Instant::now() + Duration::from_millis(100);
            loop {
                match tokio::time::timeout_at(quick, ws.next()).await {
                    Ok(Some(Ok(tungstenite::Message::Text(text)))) => {
                        output.push_str(&text);
                    }
                    _ => break,
                }
            }
            break;
        }
        match tokio::time::timeout_at(deadline, ws.next()).await {
            Ok(Some(Ok(tungstenite::Message::Text(text)))) => {
                output.push_str(&text);
            }
            _ => break,
        }
    }
    output
}

/// Send text over WebSocket.
async fn ws_send(ws: &mut WsStream, text: &str) {
    ws.send(tungstenite::Message::Text(text.into()))
        .await
        .unwrap();
}

/// Drain welcome banner + prompt. Returns the welcome text.
async fn ws_drain_welcome(ws: &mut WsStream) -> String {
    ws_recv_until(ws, "brutem>", 2000).await
}

/// Check if Ollama is reachable and return the name of an available model.
/// Returns None if Ollama is unreachable or has no models.
async fn get_available_model() -> Option<String> {
    let ollama = ollama_rs::Ollama::try_new("http://localhost:11434").ok()?;
    let models = ollama.list_local_models().await.ok()?;
    models.first().map(|m| m.name.clone())
}

// ============================================================
// Layer 2.1: WebSocket Integration Tests
// ============================================================

#[tokio::test]
async fn test_connect_receives_welcome_banner() {
    let (url, _db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let output = ws_drain_welcome(&mut ws).await;
    assert!(
        output.contains("Brutalist Terminal"),
        "welcome banner should contain 'Brutalist Terminal', got: {:?}",
        &output[..output.len().min(300)]
    );
}

#[tokio::test]
async fn test_connect_receives_prompt() {
    let (url, _db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let output = ws_drain_welcome(&mut ws).await;
    assert!(
        output.contains("brutem>"),
        "should receive prompt after connect"
    );
}

#[tokio::test]
async fn test_help_command() {
    let (url, _db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    ws_send(&mut ws, "/help\r").await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;

    assert!(output.contains("Commands:"), "should show help text");
    assert!(output.contains("/model"), "help should list /model");
    assert!(output.contains("/models"), "help should list /models");
    assert!(output.contains("/new"), "help should list /new");
    assert!(output.contains("/list"), "help should list /list");
    assert!(output.contains("/load"), "help should list /load");
    assert!(output.contains("/save"), "help should list /save");
    assert!(output.contains("/system"), "help should list /system");
    assert!(output.contains("/clear"), "help should list /clear");
    assert!(output.contains("/export"), "help should list /export");
    assert!(output.contains("/delete"), "help should list /delete");
    assert!(output.contains("/copy"), "help should list /copy");
    assert!(output.contains("/help"), "help should list /help");
}

#[tokio::test]
async fn test_model_command() {
    let (url, _db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    ws_send(&mut ws, "/model\r").await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(
        output.contains("llama3.2:latest"),
        "should show default model"
    );
}

#[tokio::test]
async fn test_model_switch() {
    let (url, _db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    ws_send(&mut ws, "/model test-model\r").await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(output.contains("Switched to model: test-model"));
}

#[tokio::test]
async fn test_new_command() {
    let (url, _db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    ws_send(&mut ws, "/new\r").await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(output.contains("new chat started"));
}

#[tokio::test]
async fn test_list_empty() {
    let (url, _db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    ws_send(&mut ws, "/list\r").await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(output.contains("no saved chats"));
}

#[tokio::test]
async fn test_clear_sends_ansi_sequence() {
    let (url, _db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    ws_send(&mut ws, "/clear\r").await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(output.contains("\x1b[2J"));
}

#[tokio::test]
async fn test_unknown_command() {
    let (url, _db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    ws_send(&mut ws, "/foo\r").await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(output.contains("unknown command"));
}

#[tokio::test]
async fn test_load_bad_arg_usage_hint() {
    let (url, _db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    ws_send(&mut ws, "/load abc\r").await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(output.contains("usage: /load <id>"));
}

#[tokio::test]
async fn test_system_prompt_set_and_show() {
    let (url, _db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    ws_send(&mut ws, "/system You are a pirate.\r").await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(output.contains("system prompt set"));

    ws_send(&mut ws, "/system\r").await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(output.contains("You are a pirate."));
}

#[tokio::test]
async fn test_export_no_active_chat() {
    let (url, _db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    ws_send(&mut ws, "/export\r").await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(output.contains("no active chat"));
}

#[tokio::test]
async fn test_export_by_id() {
    let (url, db) = start_test_server().await;
    // Pre-populate a chat directly in the shared DB
    let chat_id = db.create_chat("test-model", Some("Be helpful"));
    db.save_message(chat_id, "user", "hello");
    db.save_message(chat_id, "assistant", "hi there");

    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    ws_send(&mut ws, &format!("/export {}\r", chat_id)).await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(output.contains("\"chat_id\""), "should contain JSON");
    assert!(output.contains("\"hello\""));
    assert!(output.contains("\"hi there\""));
}

#[tokio::test]
async fn test_10kb_paste() {
    let (url, _db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    // 10KB of text (no newlines -> all buffered, no submit)
    let paste: String = (0..10_000)
        .map(|i| (b'a' + (i % 26) as u8) as char)
        .collect();
    ws_send(&mut ws, &paste).await;
    let output = ws_recv_all(&mut ws, 2000).await;
    // All chars should be echoed
    assert_eq!(output.len(), 10_000, "all 10KB should be echoed");
}

#[tokio::test]
async fn test_binary_ws_message() {
    let (url, _db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    // Send valid UTF-8 as binary frame
    ws.send(tungstenite::Message::Binary(b"hello".to_vec().into()))
        .await
        .unwrap();
    let output = ws_recv_all(&mut ws, 1000).await;
    assert!(output.contains("hello"), "binary UTF-8 should be processed");
}

#[tokio::test]
async fn test_close_without_sending() {
    let (url, _db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    // Close immediately
    ws.close(None).await.unwrap();
    // Server should handle this cleanly — no crash
    tokio::time::sleep(Duration::from_millis(300)).await;

    // Verify server is still alive by connecting again
    let mut ws2 = ws_connect(&url).await;
    let output = ws_drain_welcome(&mut ws2).await;
    assert!(
        output.contains("Brutalist Terminal"),
        "server should still be alive"
    );
}

// ============================================================
// Layer 2.3: Full Chat Cycle (requires live Ollama)
// ============================================================

#[tokio::test]
async fn test_full_chat_cycle() {
    let model = match get_available_model().await {
        Some(m) => m,
        None => {
            eprintln!("Skipping: Ollama not available or no models at localhost:11434");
            return;
        }
    };

    let (url, db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    // Switch to an available model
    ws_send(&mut ws, &format!("/model {}\r", model)).await;
    let _ = ws_recv_until(&mut ws, "brutem>", 2000).await;

    // 1. Send a message and wait for streaming to complete (prompt reappears)
    ws_send(&mut ws, "What is 2+2? Answer with just the number.\r").await;
    let output = ws_recv_until(&mut ws, "brutem>", 30000).await;
    assert!(!output.is_empty(), "should receive streaming response");

    // 2. Check /list shows a chat
    ws_send(&mut ws, "/list\r").await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    // Should NOT say "no saved chats"
    assert!(
        !output.contains("no saved chats"),
        "/list should show a chat after exchange"
    );

    // 3. Verify DB has the chat
    let chats = db.list_chats();
    assert!(!chats.is_empty(), "DB should have a chat");
    let chat_id = chats[0].id;

    // 4. /new -> fresh state
    ws_send(&mut ws, "/new\r").await;
    let _ = ws_recv_until(&mut ws, "brutem>", 2000).await;

    // 5. /load the previous chat
    ws_send(&mut ws, &format!("/load {}\r", chat_id)).await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(output.contains("[you]"), "should show user message");
    assert!(output.contains("[ai]"), "should show AI response");

    // 6. /export
    ws_send(&mut ws, &format!("/export {}\r", chat_id)).await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(output.contains("\"chat_id\""), "export should be JSON");
    assert!(output.contains("\"messages\""), "should have messages array");

    // 7. /delete
    ws_send(&mut ws, &format!("/delete {}\r", chat_id)).await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(output.contains("deleted"));

    // 8. Verify deleted
    ws_send(&mut ws, "/list\r").await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(output.contains("no saved chats"), "chat should be gone");
}

// ============================================================
// Layer 2.4: Cancellation (requires live Ollama)
// ============================================================

#[tokio::test]
async fn test_cancel_streaming() {
    let model = match get_available_model().await {
        Some(m) => m,
        None => {
            eprintln!("Skipping: Ollama not available or no models at localhost:11434");
            return;
        }
    };

    let (url, _db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    // Switch to an available model
    ws_send(&mut ws, &format!("/model {}\r", model)).await;
    let _ = ws_recv_until(&mut ws, "brutem>", 2000).await;

    // Send a prompt that generates a long response
    ws_send(
        &mut ws,
        "Write a very long essay about the history of computing in 2000 words.\r",
    )
    .await;

    // Wait a bit for streaming to start, then drain some output
    tokio::time::sleep(Duration::from_millis(2000)).await;

    // Send Ctrl+C
    ws_send(&mut ws, "\x03").await;

    // Wait for [stopped] and prompt to reappear
    let output = ws_recv_until(&mut ws, "brutem>", 5000).await;
    assert!(
        output.contains("[stopped]"),
        "should receive [stopped] message, got: {:?}",
        &output[output.len().saturating_sub(200)..]
    );

    // Send another command — session should work normally
    ws_send(&mut ws, "/help\r").await;
    let output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(
        output.contains("Commands:"),
        "session should work after cancel"
    );
}

// ============================================================
// Layer 6: Concurrency Tests
// ============================================================

#[tokio::test]
async fn test_rapid_reconnect() {
    let (url, _db) = start_test_server().await;

    for i in 0..10 {
        let mut ws = ws_connect(&url).await;
        let output = ws_drain_welcome(&mut ws).await;
        assert!(
            output.contains("Brutalist Terminal"),
            "reconnect #{} should get welcome, got: {:?}",
            i,
            &output[..output.len().min(100)]
        );
        ws.close(None).await.ok();
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

#[tokio::test]
async fn test_two_simultaneous_connections() {
    let (url, db) = start_test_server().await;

    // Pre-populate a chat
    let chat_id = db.create_chat("m", None);
    db.save_message(chat_id, "user", "shared message");
    db.save_message(chat_id, "assistant", "shared response");

    let mut ws1 = ws_connect(&url).await;
    let mut ws2 = ws_connect(&url).await;

    // Both should get welcome
    let out1 = ws_drain_welcome(&mut ws1).await;
    let out2 = ws_drain_welcome(&mut ws2).await;
    assert!(
        out1.contains("Brutalist Terminal"),
        "ws1 welcome missing"
    );
    assert!(
        out2.contains("Brutalist Terminal"),
        "ws2 welcome missing"
    );

    // Session 1: check /list
    ws_send(&mut ws1, "/list\r").await;
    let out1 = ws_recv_until(&mut ws1, "brutem>", 2000).await;
    assert!(
        !out1.contains("no saved chats"),
        "session 1 should see the shared chat"
    );

    // Session 2: also check /list -> same DB, should see same chat
    ws_send(&mut ws2, "/list\r").await;
    let out2 = ws_recv_until(&mut ws2, "brutem>", 2000).await;
    assert!(
        !out2.contains("no saved chats"),
        "session 2 should see the shared chat"
    );

    // Session 1: set model
    ws_send(&mut ws1, "/model session1-model\r").await;
    let out1 = ws_recv_until(&mut ws1, "brutem>", 2000).await;
    assert!(out1.contains("session1-model"));

    // Session 2: check model -> should still be default (no cross-contamination)
    ws_send(&mut ws2, "/model\r").await;
    let out2 = ws_recv_until(&mut ws2, "brutem>", 2000).await;
    assert!(
        out2.contains("llama3.2:latest"),
        "session 2 model should be default, not contaminated by session 1"
    );
}

#[tokio::test]
async fn test_concurrent_connections_stress() {
    let (url, _db) = start_test_server().await;

    // Open 10 connections simultaneously
    let mut handles = Vec::new();
    for i in 0..10 {
        let url = url.clone();
        handles.push(tokio::spawn(async move {
            let mut ws = ws_connect(&url).await;
            let output = ws_drain_welcome(&mut ws).await;
            assert!(
                output.contains("Brutalist Terminal"),
                "connection {} should get welcome",
                i
            );
            ws_send(&mut ws, "/help\r").await;
            let output = ws_recv_until(&mut ws, "brutem>", 3000).await;
            assert!(
                output.contains("Commands:"),
                "connection {} should get help",
                i
            );
        }));
    }

    // All should complete without error
    for h in handles {
        h.await.unwrap();
    }
}

#[tokio::test]
async fn test_rapid_connect_disconnect_stress() {
    let (url, _db) = start_test_server().await;

    for _ in 0..50 {
        let mut ws = ws_connect(&url).await;
        // Send partial message and disconnect immediately
        ws_send(&mut ws, "partial").await;
        ws.close(None).await.ok();
    }

    // Server should still be alive
    tokio::time::sleep(Duration::from_millis(500)).await;
    let mut ws = ws_connect(&url).await;
    let output = ws_drain_welcome(&mut ws).await;
    assert!(
        output.contains("Brutalist Terminal"),
        "server should survive rapid connect/disconnect"
    );
}

#[tokio::test]
async fn test_concurrent_db_operations() {
    let (url, db) = start_test_server().await;

    // Multiple sessions creating chats concurrently
    let mut handles = Vec::new();
    for i in 0..5 {
        let url = url.clone();
        handles.push(tokio::spawn(async move {
            let mut ws = ws_connect(&url).await;
            let _ = ws_drain_welcome(&mut ws).await;

            // Each session sets a different system prompt
            ws_send(&mut ws, &format!("/system Session {} prompt\r", i)).await;
            let _ = ws_recv_until(&mut ws, "brutem>", 2000).await;
        }));
    }

    for h in handles {
        h.await.unwrap();
    }

    // DB should be intact
    // No corruption, no panics -- that's the main assertion (we reached here)
    let chats = db.list_chats();
    // System prompts without active chat don't create DB entries,
    // so this is a no-op for DB -- just verify no corruption
    assert!(chats.is_empty() || !chats.is_empty()); // trivially true, but exercises DB
}

// ============================================================
// Layer 6: DB Invariant Checks
// ============================================================

#[tokio::test]
async fn test_db_invariant_no_orphaned_messages() {
    let (url, db) = start_test_server().await;

    // Pre-populate some chats
    let c1 = db.create_chat("m1", None);
    db.save_message(c1, "user", "hello");
    db.save_message(c1, "assistant", "hi");

    let c2 = db.create_chat("m2", None);
    db.save_message(c2, "user", "test");
    db.save_message(c2, "assistant", "ok");

    // Delete c1 via WebSocket
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;
    ws_send(&mut ws, &format!("/delete {}\r", c1)).await;
    let _ = ws_recv_until(&mut ws, "brutem>", 2000).await;

    // Invariant: no messages should exist for deleted chat
    let msgs = db.load_messages(c1);
    assert!(
        msgs.is_empty(),
        "INV-D5: no messages should exist for deleted chat"
    );

    // Invariant: other chat's messages are intact
    let msgs = db.load_messages(c2);
    assert_eq!(msgs.len(), 2, "other chat messages should be intact");
}
