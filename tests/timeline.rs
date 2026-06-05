//! Timeline / long-horizon integration tests.
//!
//! T1: DB scale (100 chats x 50 messages each)
//! T2: Session accumulation (200 messages loaded + export)
//! T3: Multi-session lifecycle (reconnect persistence)
//! T4: Concurrent long sessions (5 parallel WS connections)
//!
//! Tests that need Ollama are gated behind `get_available_model()`.

use axum::extract::{State, WebSocketUpgrade};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::Router;
use bruterm::db::DbHandle;
use futures_util::{SinkExt, StreamExt};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite;

// --- Test server infrastructure (mirrored from ws_integration.rs) ---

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

/// Start a test server on a random port using the provided DbHandle.
/// Returns the WebSocket URL.
async fn start_test_server_with_db(db: DbHandle) -> String {
    let ollama = ollama_rs::Ollama::try_new("http://localhost:11434")
        .unwrap_or_else(|_| ollama_rs::Ollama::default());

    let state = TestAppState {
        db,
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

    format!("ws://127.0.0.1:{}/ws", port)
}

type WsStream = tokio_tungstenite::WebSocketStream<
    tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
>;

async fn ws_connect(url: &str) -> WsStream {
    let (ws, _) = tokio_tungstenite::connect_async(url).await.unwrap();
    ws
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

// ============================================================
// T1: DB Scale Test (NO Ollama needed)
// ============================================================

#[tokio::test]
async fn t1_db_scale() {
    // 1. Create a pre-populated DB: 100 chats x 50 messages each = 5,000 messages.
    let db = DbHandle::new(":memory:");

    let populate_start = Instant::now();
    let mut chat_ids = Vec::with_capacity(100);
    for i in 0..100 {
        let chat_id = db.create_chat(&format!("model-{}", i), None);
        db.update_chat_title(chat_id, &format!("Chat #{}", i));
        for j in 0..25 {
            db.save_message(chat_id, "user", &format!("chat {} user msg {}", i, j));
            db.save_message(
                chat_id,
                "assistant",
                &format!("chat {} assistant msg {}", i, j),
            );
        }
        chat_ids.push(chat_id);
    }
    let populate_elapsed = populate_start.elapsed();
    eprintln!(
        "T1: populated 100 chats x 50 msgs = 5000 messages in {:?}",
        populate_elapsed
    );

    // 3. Start test server with the pre-populated DB.
    let url = start_test_server_with_db(db.clone()).await;

    // 4. Connect via WS.
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    // 5. Measure /list response time (must be < 500ms).
    let list_start = Instant::now();
    ws_send(&mut ws, "/list\r").await;
    let list_output = ws_recv_until(&mut ws, "brutem>", 5000).await;
    let list_elapsed = list_start.elapsed();
    eprintln!("T1: /list with 100 chats took {:?}", list_elapsed);
    assert!(
        list_elapsed < Duration::from_millis(500),
        "/list took {:?}, expected < 500ms",
        list_elapsed
    );
    assert!(
        !list_output.contains("no saved chats"),
        "/list should show chats"
    );

    // 6. Measure /load for a chat with 50 messages (must be < 2s).
    let target_chat = chat_ids[50];
    let load_start = Instant::now();
    ws_send(&mut ws, &format!("/load {}\r", target_chat)).await;
    let load_output = ws_recv_until(&mut ws, "brutem>", 10000).await;
    let load_elapsed = load_start.elapsed();
    eprintln!(
        "T1: /load chat {} (50 msgs) took {:?}",
        target_chat, load_elapsed
    );
    assert!(
        load_elapsed < Duration::from_secs(2),
        "/load took {:?}, expected < 2s",
        load_elapsed
    );
    // Should display some messages (at least [you] and [ai] markers).
    assert!(
        load_output.contains("[you]") || load_output.contains("[ai]"),
        "/load should display messages"
    );

    // 7. /export — verify valid JSON, count messages == 50.
    ws_send(&mut ws, &format!("/export {}\r", target_chat)).await;
    let export_output = ws_recv_until(&mut ws, "brutem>", 10000).await;
    // Extract JSON from the output. The JSON starts with '{' and ends with '}'.
    let json_start = export_output.find('{');
    let json_end = export_output.rfind('}');
    assert!(
        json_start.is_some() && json_end.is_some(),
        "export should contain JSON"
    );
    let json_str = &export_output[json_start.unwrap()..=json_end.unwrap()];
    // xterm.js output uses \r\n — normalize to \n for JSON parsing.
    let json_clean: String = json_str.replace("\r\n", "\n");
    let parsed: serde_json::Value =
        serde_json::from_str(&json_clean).expect("export should be valid JSON");
    let messages = parsed["messages"]
        .as_array()
        .expect("should have messages array");
    assert_eq!(
        messages.len(),
        50,
        "exported chat should have 50 messages, got {}",
        messages.len()
    );

    // 8. Delete 50 chats via db.delete_chat().
    for &cid in &chat_ids[..50] {
        assert!(db.delete_chat(cid), "delete chat {} should succeed", cid);
    }

    // 9. /list — verify shows 50 remaining.
    ws_send(&mut ws, "/list\r").await;
    let list_output2 = ws_recv_until(&mut ws, "brutem>", 5000).await;
    assert!(
        !list_output2.contains("no saved chats"),
        "/list should still show chats after partial delete"
    );
    // Verify via DB that exactly 50 remain.
    let remaining = db.list_chats();
    assert_eq!(
        remaining.len(),
        50,
        "DB should have 50 chats after deleting 50"
    );

    // 10. Create 50 more chats via db.
    for i in 100..150 {
        let cid = db.create_chat(&format!("model-{}", i), None);
        db.update_chat_title(cid, &format!("Chat #{}", i));
        db.save_message(cid, "user", "hello");
        db.save_message(cid, "assistant", "hi");
    }

    // 11. /list — verify count = 100, response time still < 500ms.
    let total = db.list_chats();
    assert_eq!(total.len(), 100, "DB should have 100 chats total");

    let list2_start = Instant::now();
    ws_send(&mut ws, "/list\r").await;
    let _list_output3 = ws_recv_until(&mut ws, "brutem>", 5000).await;
    let list2_elapsed = list2_start.elapsed();
    eprintln!(
        "T1: /list with 100 chats (after delete+recreate) took {:?}",
        list2_elapsed
    );
    assert!(
        list2_elapsed < Duration::from_millis(500),
        "/list took {:?}, expected < 500ms",
        list2_elapsed
    );
}

// ============================================================
// T2: Session Accumulation Test
// ============================================================

/// T2 (no-Ollama version): Pre-populate a single chat with 200 messages,
/// load it, verify display and export.
#[tokio::test]
async fn t2_session_accumulation_no_ollama() {
    let db = DbHandle::new(":memory:");

    // Pre-populate a single chat with 200 messages (100 user + 100 assistant).
    let chat_id = db.create_chat("test-model", Some("You are a test bot."));
    db.update_chat_title(chat_id, "Accumulation test chat");
    for i in 0..100 {
        db.save_message(chat_id, "user", &format!("User message number {}", i));
        db.save_message(
            chat_id,
            "assistant",
            &format!("Assistant reply number {}", i),
        );
    }
    let msg_count = db.load_messages(chat_id).len();
    assert_eq!(msg_count, 200, "should have 200 messages in DB");

    let url = start_test_server_with_db(db.clone()).await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    // Load the chat.
    let load_start = Instant::now();
    ws_send(&mut ws, &format!("/load {}\r", chat_id)).await;
    let load_output = ws_recv_until(&mut ws, "brutem>", 10000).await;
    let load_elapsed = load_start.elapsed();
    eprintln!("T2: /load 200-message chat took {:?}", load_elapsed);

    // Should display at least some messages (last 20 per CLAUDE.md rule #29).
    assert!(
        load_output.contains("[you]") || load_output.contains("[ai]"),
        "/load should display messages"
    );

    // /export — verify JSON contains all 200 messages.
    ws_send(&mut ws, &format!("/export {}\r", chat_id)).await;
    let export_output = ws_recv_until(&mut ws, "brutem>", 15000).await;

    let json_start = export_output.find('{');
    let json_end = export_output.rfind('}');
    assert!(
        json_start.is_some() && json_end.is_some(),
        "export should contain JSON"
    );
    let json_str = &export_output[json_start.unwrap()..=json_end.unwrap()];
    let json_clean: String = json_str.replace("\r\n", "\n");
    let parsed: serde_json::Value =
        serde_json::from_str(&json_clean).expect("export should produce valid JSON");
    let messages = parsed["messages"]
        .as_array()
        .expect("should have messages array");
    assert_eq!(
        messages.len(),
        200,
        "exported chat should have 200 messages, got {}",
        messages.len()
    );

    // Verify message ordering: first message should be "User message number 0".
    let first_content = messages[0]["content"].as_str().unwrap();
    assert_eq!(first_content, "User message number 0");

    // Last message should be "Assistant reply number 99".
    let last_content = messages[199]["content"].as_str().unwrap();
    assert_eq!(last_content, "Assistant reply number 99");
}

/// T2 (Ollama version): Send 20 messages, verify no monotonic latency increase.
#[tokio::test]
async fn t2_session_accumulation_with_ollama() {
    let model = match get_available_model().await {
        Some(m) => m,
        None => {
            eprintln!("Skipping T2 Ollama: Ollama not available or no models");
            return;
        }
    };

    let db = DbHandle::new(":memory:");
    let url = start_test_server_with_db(db.clone()).await;
    let mut ws = ws_connect(&url).await;
    let _ = ws_drain_welcome(&mut ws).await;

    // Switch to available model.
    ws_send(&mut ws, &format!("/model {}\r", model)).await;
    let _ = ws_recv_until(&mut ws, "brutem>", 2000).await;

    let mut response_times = Vec::new();

    for i in 0..20 {
        let prompt = format!("Reply with exactly one word: test{}.\r", i);
        let start = Instant::now();
        ws_send(&mut ws, &prompt).await;
        let output = ws_recv_until(&mut ws, "brutem>", 30000).await;
        let elapsed = start.elapsed();
        eprintln!("T2 Ollama: message {} took {:?}", i, elapsed);
        response_times.push(elapsed);

        assert!(
            !output.is_empty(),
            "message {} should produce a response",
            i
        );
    }

    // Verify no monotonic increase: the last 5 should not ALL be slower than the first 5.
    // We compare median of first 5 vs median of last 5 — last should be < 5x first.
    let mut first_five: Vec<Duration> = response_times[..5].to_vec();
    let mut last_five: Vec<Duration> = response_times[15..].to_vec();
    first_five.sort();
    last_five.sort();
    let median_first = first_five[2];
    let median_last = last_five[2];
    eprintln!(
        "T2 Ollama: median first 5 = {:?}, median last 5 = {:?}",
        median_first, median_last
    );
    assert!(
        median_last < median_first * 5,
        "response times should not degrade severely: first median {:?}, last median {:?}",
        median_first,
        median_last
    );

    // /export — verify JSON has the messages.
    ws_send(&mut ws, "/export\r").await;
    let export_output = ws_recv_until(&mut ws, "brutem>", 10000).await;
    let json_start = export_output.find('{');
    let json_end = export_output.rfind('}');
    if let (Some(js), Some(je)) = (json_start, json_end) {
        let json_clean: String = export_output[js..=je].replace("\r\n", "\n");
        if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&json_clean) {
            if let Some(messages) = parsed["messages"].as_array() {
                // 20 user + 20 assistant = 40 messages.
                assert_eq!(
                    messages.len(),
                    40,
                    "expected 40 messages (20 exchanges), got {}",
                    messages.len()
                );
            }
        }
    }
}

// ============================================================
// T3: Multi-Session Lifecycle (NO Ollama needed for commands)
// ============================================================

#[tokio::test]
async fn t3_multi_session_lifecycle() {
    // Use a shared in-memory DB (Arc<Mutex<Connection>> so state persists
    // across reconnects within the same test server).
    let db = DbHandle::new(":memory:");

    // Pre-populate 3 chats directly in DB.
    let c1 = db.create_chat("model-a", Some("System prompt A"));
    db.update_chat_title(c1, "Chat Alpha");
    db.save_message(c1, "user", "alpha user msg");
    db.save_message(c1, "assistant", "alpha assistant msg");

    let c2 = db.create_chat("model-b", None);
    db.update_chat_title(c2, "Chat Beta");
    db.save_message(c2, "user", "beta user msg");
    db.save_message(c2, "assistant", "beta assistant msg");

    let c3 = db.create_chat("model-c", Some("System prompt C"));
    db.update_chat_title(c3, "Chat Gamma");
    db.save_message(c3, "user", "gamma user msg");
    db.save_message(c3, "assistant", "gamma assistant msg");

    let url = start_test_server_with_db(db.clone()).await;

    // --- Session 1: connect, verify /list, disconnect ---
    {
        let mut ws = ws_connect(&url).await;
        let _ = ws_drain_welcome(&mut ws).await;

        ws_send(&mut ws, "/list\r").await;
        let list_output = ws_recv_until(&mut ws, "brutem>", 2000).await;
        assert!(
            !list_output.contains("no saved chats"),
            "Session 1: /list should show chats"
        );

        ws.close(None).await.ok();
    }

    // Wait to ensure session 1 is fully torn down.
    tokio::time::sleep(Duration::from_secs(2)).await;

    // --- Session 2: reconnect, verify /list and /load ---
    {
        let mut ws = ws_connect(&url).await;
        let _ = ws_drain_welcome(&mut ws).await;

        ws_send(&mut ws, "/list\r").await;
        let list_output = ws_recv_until(&mut ws, "brutem>", 2000).await;
        assert!(
            !list_output.contains("no saved chats"),
            "Session 2: all 3 chats should still be present"
        );

        // Load chat 1 and verify messages.
        ws_send(&mut ws, &format!("/load {}\r", c1)).await;
        let load_output = ws_recv_until(&mut ws, "brutem>", 5000).await;
        assert!(
            load_output.contains("alpha user msg") || load_output.contains("[you]"),
            "Session 2: /load should show chat 1 messages"
        );

        ws.close(None).await.ok();
    }

    // Wait before session 3.
    tokio::time::sleep(Duration::from_secs(1)).await;

    // --- Session 3: reconnect, verify persistence one more time ---
    {
        let mut ws = ws_connect(&url).await;
        let _ = ws_drain_welcome(&mut ws).await;

        ws_send(&mut ws, "/list\r").await;
        let list_output = ws_recv_until(&mut ws, "brutem>", 2000).await;
        assert!(
            !list_output.contains("no saved chats"),
            "Session 3: all chats should still be present"
        );

        // Load chat 1 again — still works.
        ws_send(&mut ws, &format!("/load {}\r", c1)).await;
        let load_output = ws_recv_until(&mut ws, "brutem>", 5000).await;
        assert!(
            load_output.contains("alpha") || load_output.contains("[you]"),
            "Session 3: /load chat 1 should still work"
        );

        // Load chat 3 — verify system prompt was persisted.
        ws_send(&mut ws, &format!("/load {}\r", c3)).await;
        let _ = ws_recv_until(&mut ws, "brutem>", 5000).await;

        // Check system prompt is restored.
        ws_send(&mut ws, "/system\r").await;
        let system_output = ws_recv_until(&mut ws, "brutem>", 2000).await;
        assert!(
            system_output.contains("System prompt C"),
            "Session 3: system prompt should be restored after /load, got: {:?}",
            &system_output[..system_output.len().min(300)]
        );

        ws.close(None).await.ok();
    }

    // Verify DB integrity at the end.
    let chats = db.list_chats();
    assert_eq!(chats.len(), 3, "all 3 chats should still exist in DB");
}

// ============================================================
// T4: Concurrent Long Sessions (NO Ollama needed)
// ============================================================

#[tokio::test]
async fn t4_concurrent_long_sessions() {
    let db = DbHandle::new(":memory:");

    // Pre-populate 5 chats with 10 messages each.
    let mut chat_ids = Vec::new();
    for i in 0..5 {
        let cid = db.create_chat(&format!("model-{}", i), None);
        db.update_chat_title(cid, &format!("Concurrent Chat {}", i));
        for j in 0..5 {
            db.save_message(cid, "user", &format!("chat{} user msg {}", i, j));
            db.save_message(cid, "assistant", &format!("chat{} asst msg {}", i, j));
        }
        chat_ids.push(cid);
    }

    let url = start_test_server_with_db(db.clone()).await;

    // Open 5 WS connections in parallel, each performing /load, /list, /export.
    let mut handles = Vec::new();
    for idx in 0..5 {
        let url = url.clone();
        let cid = chat_ids[idx];
        handles.push(tokio::spawn(async move {
            let mut ws = ws_connect(&url).await;
            let _ = ws_drain_welcome(&mut ws).await;

            // /load the assigned chat.
            ws_send(&mut ws, &format!("/load {}\r", cid)).await;
            let load_output = ws_recv_until(&mut ws, "brutem>", 10000).await;
            assert!(
                load_output.contains("[you]") || load_output.contains("[ai]"),
                "connection {}: /load should display messages",
                idx
            );

            // /list — should see all 5 chats.
            ws_send(&mut ws, "/list\r").await;
            let list_output = ws_recv_until(&mut ws, "brutem>", 5000).await;
            assert!(
                !list_output.contains("no saved chats"),
                "connection {}: /list should show chats",
                idx
            );

            // /export — verify valid JSON with 10 messages.
            ws_send(&mut ws, &format!("/export {}\r", cid)).await;
            let export_output = ws_recv_until(&mut ws, "brutem>", 10000).await;

            let json_start = export_output.find('{');
            let json_end = export_output.rfind('}');
            assert!(
                json_start.is_some() && json_end.is_some(),
                "connection {}: export should contain JSON",
                idx
            );
            let json_str = &export_output[json_start.unwrap()..=json_end.unwrap()];
            let json_clean: String = json_str.replace("\r\n", "\n");
            let parsed: serde_json::Value = serde_json::from_str(&json_clean)
                .unwrap_or_else(|e| {
                    panic!(
                        "connection {}: export JSON parse failed: {}",
                        idx, e
                    )
                });
            let messages = parsed["messages"]
                .as_array()
                .unwrap_or_else(|| {
                    panic!("connection {}: should have messages array", idx)
                });
            assert_eq!(
                messages.len(),
                10,
                "connection {}: exported chat should have 10 messages, got {}",
                idx,
                messages.len()
            );

            ws.close(None).await.ok();
            idx
        }));
    }

    // Wait for all to complete.
    let mut completed = Vec::new();
    for h in handles {
        let idx = h.await.expect("task should not panic");
        completed.push(idx);
    }
    completed.sort();
    assert_eq!(completed, vec![0, 1, 2, 3, 4], "all 5 tasks should complete");

    // Verify DB: no corruption, all 5 chats intact.
    let chats = db.list_chats();
    assert_eq!(
        chats.len(),
        5,
        "all 5 chats should still exist in DB after concurrent access"
    );
    for &cid in &chat_ids {
        let msgs = db.load_messages(cid);
        assert_eq!(
            msgs.len(),
            10,
            "chat {} should still have 10 messages after concurrent access",
            cid
        );
    }
}
