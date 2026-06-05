//! Streaming race condition tests.
//!
//! These tests exercise the server under adversarial timing:
//! input during active streams, Ctrl+C followed by immediate input,
//! rapid message barrages, and command injection during generation.
//!
//! ALL tests require a live Ollama instance and are gated behind
//! `get_available_model()`.

use axum::extract::{State, WebSocketUpgrade};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::Router;
use bruterm::db::DbHandle;
use futures_util::{SinkExt, StreamExt};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite;

// --- Test server infrastructure (copied from ws_integration.rs) ---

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
    tokio::time::sleep(Duration::from_millis(50)).await;
    (format!("ws://127.0.0.1:{}/ws", port), db)
}

type WsStream = tokio_tungstenite::WebSocketStream<
    tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
>;

async fn ws_connect(url: &str) -> WsStream {
    let (ws, _) = tokio_tungstenite::connect_async(url).await.unwrap();
    ws
}

#[allow(dead_code)]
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

async fn ws_recv_until(ws: &mut WsStream, target: &str, timeout_ms: u64) -> String {
    let mut output = String::new();
    let deadline = tokio::time::Instant::now() + Duration::from_millis(timeout_ms);
    loop {
        if output.contains(target) {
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

async fn ws_send(ws: &mut WsStream, text: &str) {
    ws.send(tungstenite::Message::Text(text.into()))
        .await
        .unwrap();
}

async fn ws_drain_welcome(ws: &mut WsStream) -> String {
    ws_recv_until(ws, "brutem>", 2000).await
}

async fn get_available_model() -> Option<String> {
    let ollama = ollama_rs::Ollama::try_new("http://localhost:11434").ok()?;
    let models = ollama.list_local_models().await.ok()?;
    models.first().map(|m| m.name.clone())
}

// --- Helper: switch to an available model, return the model name ---

async fn switch_to_model(ws: &mut WsStream, model: &str) {
    ws_send(ws, &format!("/model {}\r", model)).await;
    let _ = ws_recv_until(ws, "brutem>", 2000).await;
}

/// Verify the session is still alive and responsive by sending /help.
async fn assert_session_alive(ws: &mut WsStream) {
    ws_send(ws, "/help\r").await;
    let output = ws_recv_until(ws, "brutem>", 5000).await;
    assert!(
        output.contains("Commands:"),
        "session should still be alive and respond to /help, got: {:?}",
        &output[..output.len().min(300)]
    );
}

/// Check that output contains no panic indicators.
fn assert_no_panic(output: &str) {
    assert!(
        !output.contains("thread '"),
        "output should not contain panic indicators"
    );
    assert!(
        !output.contains("panicked"),
        "output should not contain panic indicators"
    );
}

// ============================================================
// R1: Input During Active Stream
// ============================================================

#[tokio::test]
async fn r1_input_during_active_stream() {
    let model = match get_available_model().await {
        Some(m) => m,
        None => {
            eprintln!("Skipping r1: Ollama not available");
            return;
        }
    };

    let (url, db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    // 1. Switch to available model
    switch_to_model(&mut ws, &model).await;

    // 2. Send a long prompt to trigger streaming
    ws_send(
        &mut ws,
        "Write a detailed 5-paragraph essay about photosynthesis\r",
    )
    .await;

    // 3. Wait 200ms — streaming should be in progress
    tokio::time::sleep(Duration::from_millis(200)).await;

    // 4. Send "INTERRUPT\r" while stream is active
    //    Since generating=true, this should be silently dropped.
    ws_send(&mut ws, "INTERRUPT\r").await;

    // 5. Wait for the stream to complete (prompt reappears)
    let output = ws_recv_until(&mut ws, "brutem>", 60000).await;
    assert_no_panic(&output);

    // 6. The stream should have completed normally (no [stopped])
    //    The "INTERRUPT\r" was silently dropped because generating=true.
    assert!(
        !output.contains("[stopped]"),
        "stream should complete normally — INTERRUPT input should be silently dropped"
    );

    // 7. Session should still be usable
    assert_session_alive(&mut ws).await;

    // 8. Check DB: should have exactly 1 chat with 1 user + 1 assistant message
    let chats = db.list_chats();
    assert_eq!(
        chats.len(),
        1,
        "should have exactly 1 chat after one completed exchange"
    );
    let msgs = db.load_messages(chats[0].id);
    assert_eq!(
        msgs.len(),
        2,
        "should have exactly 2 messages (user + assistant)"
    );
    assert_eq!(msgs[0].role, "user");
    assert_eq!(msgs[1].role, "assistant");
    assert!(
        !msgs[1].content.is_empty(),
        "assistant response should not be empty"
    );
}

// ============================================================
// R2: Ctrl+C Followed Immediately by Input
// ============================================================

#[tokio::test]
async fn r2_ctrl_c_then_immediate_input() {
    let model = match get_available_model().await {
        Some(m) => m,
        None => {
            eprintln!("Skipping r2: Ollama not available");
            return;
        }
    };

    let (url, db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    switch_to_model(&mut ws, &model).await;

    // 1. Send a prompt long enough to still be streaming at 500ms, short enough to cancel cleanly
    ws_send(
        &mut ws,
        "Count slowly from one to thirty, spelling each number out in full\r",
    )
    .await;

    // 2. Wait for streaming to start (500ms is enough even under Ollama load)
    tokio::time::sleep(Duration::from_millis(500)).await;

    // 3. Send Ctrl+C to cancel
    ws_send(&mut ws, "\x03").await;

    // 4. Wait for [stopped] and prompt to reappear
    let cancel_output = ws_recv_until(&mut ws, "brutem>", 10000).await;
    assert!(
        cancel_output.contains("[stopped]"),
        "should receive [stopped] after Ctrl+C, got: {:?}",
        &cancel_output[cancel_output.len().saturating_sub(300)..]
    );
    assert_no_panic(&cancel_output);

    // 5. Now send "hello\r" — session should process it normally
    ws_send(&mut ws, "hello\r").await;

    // 6. Wait for streaming response to complete
    let hello_output = ws_recv_until(&mut ws, "brutem>", 30000).await;
    assert_no_panic(&hello_output);

    // 7. "hello" was processed and got a response (not empty)
    assert!(
        !hello_output.is_empty(),
        "should receive a response to 'hello'"
    );

    // 8. Check DB:
    //    - Cancelled stream should NOT be saved (response=None)
    //    - "hello" exchange should be saved
    let chats = db.list_chats();
    assert_eq!(
        chats.len(),
        1,
        "should have exactly 1 chat (only 'hello' exchange saved, cancelled one not saved)"
    );
    let msgs = db.load_messages(chats[0].id);
    assert_eq!(
        msgs.len(),
        2,
        "should have exactly 2 messages (user 'hello' + assistant response)"
    );
    assert_eq!(msgs[0].role, "user");
    assert_eq!(msgs[0].content, "hello");
    assert_eq!(msgs[1].role, "assistant");
    assert!(
        !msgs[1].content.is_empty(),
        "assistant response should not be empty"
    );

    // 9. Session should still be usable
    assert_session_alive(&mut ws).await;
}

// ============================================================
// R3: Rapid Message Barrage During Stream
// ============================================================

#[tokio::test]
async fn r3_rapid_message_barrage_during_stream() {
    let model = match get_available_model().await {
        Some(m) => m,
        None => {
            eprintln!("Skipping r3: Ollama not available");
            return;
        }
    };

    let (url, db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    switch_to_model(&mut ws, &model).await;

    // 1. Send a prompt that triggers streaming — short enough to complete in <30s under load
    ws_send(&mut ws, "Say exactly this: alpha beta gamma delta epsilon zeta eta theta\r").await;

    // 2. Wait 500ms for streaming to begin (enough even under Ollama load)
    tokio::time::sleep(Duration::from_millis(500)).await;

    // 3. Send 10 messages rapidly — no delay between them
    //    All should be silently dropped because generating=true.
    for i in 1..=10 {
        ws_send(&mut ws, &format!("msg{}\r", i)).await;
    }

    // 4. Wait for everything to settle — stream completes, prompt reappears
    let output = ws_recv_until(&mut ws, "brutem>", 60000).await;
    assert_no_panic(&output);

    // 5. Stream should have completed normally (no corruption)
    assert!(
        !output.contains("[stopped]"),
        "stream should complete normally despite barrage"
    );

    // 6. Session should still be usable
    assert_session_alive(&mut ws).await;

    // 7. DB state should be consistent: exactly 1 chat, 1 user + 1 assistant
    //    The 10 barrage messages were silently dropped.
    let chats = db.list_chats();
    assert_eq!(
        chats.len(),
        1,
        "should have exactly 1 chat (barrage messages silently dropped)"
    );
    let msgs = db.load_messages(chats[0].id);
    assert_eq!(
        msgs.len(),
        2,
        "should have exactly 2 messages (original user + assistant), barrage dropped"
    );
    assert_eq!(msgs[0].role, "user");
    assert_eq!(msgs[1].role, "assistant");
}

// ============================================================
// R4: /new During Active Stream
// ============================================================

#[tokio::test]
async fn r4_new_command_during_active_stream() {
    let model = match get_available_model().await {
        Some(m) => m,
        None => {
            eprintln!("Skipping r4: Ollama not available");
            return;
        }
    };

    let (url, db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    switch_to_model(&mut ws, &model).await;

    // 1. Send a prompt — short enough to complete in <30s under load
    ws_send(&mut ws, "Say exactly this: one two three four five six seven eight nine\r").await;

    // 2. Wait 500ms — streaming in progress (enough even under Ollama load)
    tokio::time::sleep(Duration::from_millis(500)).await;

    // 3. Send /new\r while streaming
    //    Expected: silently dropped because generating=true
    ws_send(&mut ws, "/new\r").await;

    // 4. Wait for stream to complete
    let output = ws_recv_until(&mut ws, "brutem>", 60000).await;
    assert_no_panic(&output);

    // 5. /new should NOT have taken effect — no "[new chat started]" message
    //    (it was silently dropped during generation)
    assert!(
        !output.contains("new chat started"),
        "/new should be silently dropped during streaming"
    );

    // 6. The original chat should have been saved
    let chats = db.list_chats();
    assert_eq!(
        chats.len(),
        1,
        "should have exactly 1 chat (original exchange saved)"
    );
    let msgs = db.load_messages(chats[0].id);
    assert_eq!(
        msgs.len(),
        2,
        "should have 2 messages (user + assistant)"
    );

    // 7. Verify via /list that chat exists
    ws_send(&mut ws, "/list\r").await;
    let list_output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(
        !list_output.contains("no saved chats"),
        "/list should show the saved chat"
    );

    // 8. Session should still be usable
    assert_session_alive(&mut ws).await;
}

// ============================================================
// R5: /delete of Active Chat During Stream
// ============================================================

#[tokio::test]
async fn r5_delete_active_chat_during_stream() {
    let model = match get_available_model().await {
        Some(m) => m,
        None => {
            eprintln!("Skipping r5: Ollama not available");
            return;
        }
    };

    let (url, db) = start_test_server().await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    switch_to_model(&mut ws, &model).await;

    // 1. Create a chat by sending a message and waiting for response
    ws_send(&mut ws, "Say hello\r").await;
    let _ = ws_recv_until(&mut ws, "brutem>", 30000).await;

    // 2. Get the chat ID from /list
    ws_send(&mut ws, "/list\r").await;
    let list_output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(
        !list_output.contains("no saved chats"),
        "should have a chat after first exchange"
    );

    // Extract the chat ID from DB directly (more reliable than parsing terminal output)
    let chats = db.list_chats();
    assert_eq!(chats.len(), 1, "should have exactly 1 chat");
    let chat_id = chats[0].id;

    // 3. Send another prompt — short enough to complete in <30s under load
    ws_send(&mut ws, "Say exactly this: red green blue yellow orange purple white black\r").await;

    // 4. Wait 500ms — streaming in progress (enough even under Ollama load)
    tokio::time::sleep(Duration::from_millis(500)).await;

    // 5. Send /delete <id>\r while streaming
    //    Expected: silently dropped because generating=true
    ws_send(&mut ws, &format!("/delete {}\r", chat_id)).await;

    // 6. Wait for stream to complete
    let output = ws_recv_until(&mut ws, "brutem>", 60000).await;
    assert_no_panic(&output);

    // 7. /delete should NOT have taken effect
    assert!(
        !output.contains("deleted"),
        "/delete should be silently dropped during streaming"
    );

    // 8. Chat should still exist
    let chats_after = db.list_chats();
    assert!(
        !chats_after.is_empty(),
        "chat should still exist after /delete was dropped during streaming"
    );
    assert!(
        db.get_chat(chat_id).is_some(),
        "original chat should still exist"
    );

    // 9. Verify via /list
    ws_send(&mut ws, "/list\r").await;
    let list_output = ws_recv_until(&mut ws, "brutem>", 2000).await;
    assert!(
        !list_output.contains("no saved chats"),
        "chat should still appear in /list"
    );

    // 10. The second exchange should also be saved (4 messages total now)
    let msgs = db.load_messages(chat_id);
    assert_eq!(
        msgs.len(),
        4,
        "should have 4 messages: 2 from first exchange + 2 from second exchange"
    );

    // 11. Session should still be usable
    assert_session_alive(&mut ws).await;
}
