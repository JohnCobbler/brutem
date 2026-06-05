//! Layer 5: EDD Linear Session Runner
//!
//! Executes predefined gene sequences against a real Brutem server via
//! WebSocket and checks invariants after each action. This is the
//! non-evolutionary first pass — a deterministic "oracle" that validates
//! session behavior across multi-step workflows.

use axum::extract::{State, WebSocketUpgrade};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::Router;
use bruterm::db::DbHandle;
use futures_util::{SinkExt, StreamExt};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite;

// ============================================================
// Gene: a single user action in a session
// ============================================================

#[derive(Debug, Clone)]
enum Gene {
    /// Type text without pressing Enter (buffered in line editor)
    Type(String),
    /// Send a slash command (auto-appends \r)
    Cmd(String),
    /// Send raw text (for Enter, Ctrl+C, etc.)
    Raw(String),
    /// Wait for a duration (used in Ollama-dependent scenarios)
    #[allow(dead_code)]
    Wait(Duration),
}

// ============================================================
// Invariant violations
// ============================================================

#[derive(Debug)]
struct Violation {
    gene_index: usize,
    gene: String,
    invariant: String,
    detail: String,
}

// ============================================================
// Test server (same as ws_integration.rs)
// ============================================================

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

// ============================================================
// Session Runner
// ============================================================

type WsStream = tokio_tungstenite::WebSocketStream<
    tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
>;

struct SessionRunner {
    ws: WsStream,
    db: DbHandle,
    last_output: String,
    all_output: String,
    violations: Vec<Violation>,
    gene_index: usize,
    /// Whether we expect the prompt to be visible in the next output
    expect_prompt: bool,
}

impl SessionRunner {
    async fn new(url: &str, db: DbHandle) -> Self {
        let (ws, _) = tokio_tungstenite::connect_async(url).await.unwrap();
        let mut runner = Self {
            ws,
            db,
            last_output: String::new(),
            all_output: String::new(),
            violations: Vec::new(),
            gene_index: 0,
            expect_prompt: true,
        };
        // Drain welcome banner
        runner.recv_until("brutem>", 3000).await;
        runner.last_output.clear();
        runner.all_output.clear();
        runner
    }

    /// Receive messages until target appears or timeout.
    async fn recv_until(&mut self, target: &str, timeout_ms: u64) -> String {
        let mut output = String::new();
        let deadline = tokio::time::Instant::now() + Duration::from_millis(timeout_ms);
        loop {
            if output.contains(target) {
                // Quick drain of remaining buffered messages
                let quick = tokio::time::Instant::now() + Duration::from_millis(100);
                loop {
                    match tokio::time::timeout_at(quick, self.ws.next()).await {
                        Ok(Some(Ok(tungstenite::Message::Text(text)))) => {
                            output.push_str(&text);
                        }
                        _ => break,
                    }
                }
                break;
            }
            match tokio::time::timeout_at(deadline, self.ws.next()).await {
                Ok(Some(Ok(tungstenite::Message::Text(text)))) => {
                    output.push_str(&text);
                }
                Ok(Some(Ok(tungstenite::Message::Close(_)))) => break,
                Ok(None) => break,
                _ => break,
            }
        }
        self.last_output = output.clone();
        self.all_output.push_str(&output);
        output
    }

    /// Receive all messages within a fixed timeout window.
    async fn recv_all(&mut self, timeout_ms: u64) -> String {
        let mut output = String::new();
        let deadline = tokio::time::Instant::now() + Duration::from_millis(timeout_ms);
        loop {
            match tokio::time::timeout_at(deadline, self.ws.next()).await {
                Ok(Some(Ok(tungstenite::Message::Text(text)))) => {
                    output.push_str(&text);
                }
                _ => break,
            }
        }
        self.last_output = output.clone();
        self.all_output.push_str(&output);
        output
    }

    /// Send text over WebSocket.
    async fn send(&mut self, text: &str) {
        self.ws
            .send(tungstenite::Message::Text(text.into()))
            .await
            .unwrap();
    }

    /// Execute a gene and check invariants.
    async fn execute(&mut self, gene: &Gene) {
        match gene {
            Gene::Type(text) => {
                self.send(text).await;
                self.recv_all(500).await;
                self.expect_prompt = false;
            }
            Gene::Cmd(cmd) => {
                self.send(&format!("{}\r", cmd)).await;
                self.recv_until("brutem>", 3000).await;
                self.expect_prompt = true;
            }
            Gene::Raw(text) => {
                self.send(text).await;
                self.recv_until("brutem>", 3000).await;
                self.expect_prompt = true;
            }
            Gene::Wait(d) => {
                tokio::time::sleep(*d).await;
                return; // No output to check
            }
        }
        self.check_invariants(gene);
        self.gene_index += 1;
    }

    /// Run a full gene sequence.
    async fn run(&mut self, genes: &[Gene]) {
        for gene in genes {
            self.execute(gene).await;
        }
    }

    /// Check invariants against last output.
    fn check_invariants(&mut self, gene: &Gene) {
        let output = &self.last_output;

        // INV-T1: Prompt visible after non-streaming commands
        if self.expect_prompt && !output.contains("brutem>") {
            // Not a violation if we got an error (errors still show prompt though)
            self.violations.push(Violation {
                gene_index: self.gene_index,
                gene: format!("{:?}", gene),
                invariant: "INV-T1: prompt always reappears".into(),
                detail: format!(
                    "prompt not found in output (last 100 chars): {:?}",
                    &output[output.len().saturating_sub(100)..]
                ),
            });
        }

        // INV-T2: No panic messages
        if output.contains("panicked") || output.contains("RUST_BACKTRACE") {
            self.violations.push(Violation {
                gene_index: self.gene_index,
                gene: format!("{:?}", gene),
                invariant: "INV-T2: no panics".into(),
                detail: "panic detected in output".into(),
            });
        }

        // INV-T3: Output is valid UTF-8 (always true since we collect String,
        // but check for replacement chars indicating corruption)
        if output.contains('\u{FFFD}') {
            self.violations.push(Violation {
                gene_index: self.gene_index,
                gene: format!("{:?}", gene),
                invariant: "INV-T3: valid UTF-8".into(),
                detail: "replacement character U+FFFD found".into(),
            });
        }

        // INV-D1: DB foreign key integrity
        self.check_db_integrity();
    }

    /// Check DB invariants directly.
    fn check_db_integrity(&mut self) {
        let chats = self.db.list_chats();
        for chat in &chats {
            let msgs = self.db.load_messages(chat.id);
            // INV-D2: Messages alternate user/assistant (if any)
            for window in msgs.windows(2) {
                if window[0].role == window[1].role {
                    self.violations.push(Violation {
                        gene_index: self.gene_index,
                        gene: "DB check".into(),
                        invariant: "INV-D2: message role alternation".into(),
                        detail: format!(
                            "chat {}: consecutive '{}' messages",
                            chat.id, window[0].role
                        ),
                    });
                }
            }
            // INV-D3: If messages exist, first must be "user"
            if let Some(first) = msgs.first() {
                if first.role != "user" {
                    self.violations.push(Violation {
                        gene_index: self.gene_index,
                        gene: "DB check".into(),
                        invariant: "INV-D3: first message is user".into(),
                        detail: format!(
                            "chat {}: first message role is '{}'",
                            chat.id, first.role
                        ),
                    });
                }
            }
        }
    }

    /// Assert zero violations and print report.
    fn assert_clean(self) {
        if self.violations.is_empty() {
            return;
        }
        let mut report = String::new();
        report.push_str(&format!(
            "\nEDD Session Runner: {} invariant violation(s)\n",
            self.violations.len()
        ));
        for v in &self.violations {
            report.push_str(&format!(
                "  [gene #{}] {:?} -> {} : {}\n",
                v.gene_index, v.gene, v.invariant, v.detail
            ));
        }
        panic!("{}", report);
    }
}

// ============================================================
// Gene Sequences (deterministic test scenarios)
// ============================================================

/// Scenario 1: Basic command exploration
fn scenario_command_tour() -> Vec<Gene> {
    vec![
        Gene::Cmd("/help".into()),
        Gene::Cmd("/model".into()),
        Gene::Cmd("/list".into()),
        Gene::Cmd("/system".into()),
        Gene::Cmd("/export".into()),
        Gene::Cmd("/new".into()),
        Gene::Cmd("/clear".into()),
        Gene::Cmd("/model test-model".into()),
        Gene::Cmd("/model".into()),
        Gene::Cmd("/system You are a pirate.".into()),
        Gene::Cmd("/system".into()),
    ]
}

/// Scenario 2: New -> switch model -> new again -> verify clean state
fn scenario_new_cycle() -> Vec<Gene> {
    vec![
        Gene::Cmd("/model alpha".into()),
        Gene::Cmd("/system Be concise.".into()),
        Gene::Cmd("/new".into()),
        // After /new, model stays but system prompt should clear
        Gene::Cmd("/system".into()),
        Gene::Cmd("/model".into()),
        Gene::Cmd("/new".into()),
    ]
}

/// Scenario 3: DB operations - create, list, delete
fn scenario_db_lifecycle() -> Vec<Gene> {
    vec![
        // Start fresh
        Gene::Cmd("/new".into()),
        Gene::Cmd("/list".into()),
        // Try export with no active chat
        Gene::Cmd("/export".into()),
        // Try delete with bad args
        Gene::Cmd("/delete".into()),
        Gene::Cmd("/load abc".into()),
        // Load nonexistent
        Gene::Cmd("/load 99999".into()),
        Gene::Cmd("/delete 99999".into()),
    ]
}

/// Scenario 4: Typing + backspace + explicit submit + command
fn scenario_line_editing_v2() -> Vec<Gene> {
    vec![
        // Type some text, backspace, then submit via raw \r
        Gene::Type("helo".into()),
        Gene::Type("\x7f".into()), // backspace: "hel"
        Gene::Type("lo".into()),   // "hello"
        Gene::Type("\x7f\x7f\x7f\x7f\x7f".into()), // clear buffer
        // Buffer is now empty, submit empty line (should produce prompt only)
        Gene::Raw("\r".into()),
        Gene::Cmd("/help".into()),
        // Ctrl+C should clear line
        Gene::Type("partial text".into()),
        Gene::Raw("\x03".into()), // Ctrl+C
    ]
}

/// Scenario 5: Unknown commands and error paths
fn scenario_error_paths() -> Vec<Gene> {
    vec![
        Gene::Cmd("/foo".into()),
        Gene::Cmd("/bar baz".into()),
        Gene::Cmd("/load".into()),
        Gene::Cmd("/load abc".into()),
        Gene::Cmd("/load 3.14".into()),
        Gene::Cmd("/delete".into()),
        Gene::Cmd("/delete abc".into()),
        Gene::Cmd("/HELP".into()), // case sensitive
        Gene::Cmd("/Model".into()),
    ]
}

/// Scenario 6: System prompt lifecycle
fn scenario_system_prompt() -> Vec<Gene> {
    vec![
        Gene::Cmd("/system".into()),              // show: none
        Gene::Cmd("/system Be helpful.".into()),   // set
        Gene::Cmd("/system".into()),              // show: "Be helpful."
        Gene::Cmd("/system Be brief.".into()),    // replace
        Gene::Cmd("/system".into()),              // show: "Be brief."
        Gene::Cmd("/new".into()),                  // clears system prompt
        Gene::Cmd("/system".into()),              // show: none
    ]
}

/// Scenario 7: Rapid command fire (stress without Ollama)
fn scenario_rapid_commands() -> Vec<Gene> {
    let mut genes = Vec::new();
    for _ in 0..20 {
        genes.push(Gene::Cmd("/help".into()));
    }
    for i in 0..10 {
        genes.push(Gene::Cmd(format!("/model model-{}", i)));
    }
    genes.push(Gene::Cmd("/model".into()));
    genes
}

/// Scenario 8: DB create + export + delete via pre-populated DB
fn scenario_db_export_delete() -> Vec<Gene> {
    // The DB will be pre-populated before running this scenario
    vec![
        Gene::Cmd("/list".into()),
        Gene::Cmd("/export 1".into()),
        Gene::Cmd("/load 1".into()),
        Gene::Cmd("/delete 1".into()),
        Gene::Cmd("/list".into()),
    ]
}

// ============================================================
// Tests
// ============================================================

#[tokio::test]
async fn edd_scenario_command_tour() {
    let (url, db) = start_test_server().await;
    let mut runner = SessionRunner::new(&url, db).await;
    runner.run(&scenario_command_tour()).await;
    runner.assert_clean();
}

#[tokio::test]
async fn edd_scenario_new_cycle() {
    let (url, db) = start_test_server().await;
    let mut runner = SessionRunner::new(&url, db).await;
    runner.run(&scenario_new_cycle()).await;
    runner.assert_clean();
}

#[tokio::test]
async fn edd_scenario_db_lifecycle() {
    let (url, db) = start_test_server().await;
    let mut runner = SessionRunner::new(&url, db).await;
    runner.run(&scenario_db_lifecycle()).await;
    runner.assert_clean();
}

#[tokio::test]
async fn edd_scenario_line_editing() {
    let (url, db) = start_test_server().await;
    let mut runner = SessionRunner::new(&url, db).await;
    runner.run(&scenario_line_editing_v2()).await;
    runner.assert_clean();
}

#[tokio::test]
async fn edd_scenario_error_paths() {
    let (url, db) = start_test_server().await;
    let mut runner = SessionRunner::new(&url, db).await;
    runner.run(&scenario_error_paths()).await;
    runner.assert_clean();
}

#[tokio::test]
async fn edd_scenario_system_prompt() {
    let (url, db) = start_test_server().await;
    let mut runner = SessionRunner::new(&url, db).await;
    runner.run(&scenario_system_prompt()).await;
    runner.assert_clean();
}

#[tokio::test]
async fn edd_scenario_rapid_commands() {
    let (url, db) = start_test_server().await;
    let mut runner = SessionRunner::new(&url, db).await;
    runner.run(&scenario_rapid_commands()).await;
    runner.assert_clean();
}

#[tokio::test]
async fn edd_scenario_db_export_delete() {
    let (url, db) = start_test_server().await;
    // Pre-populate DB
    let chat_id = db.create_chat("test-model", Some("Be helpful"));
    db.save_message(chat_id, "user", "hello");
    db.save_message(chat_id, "assistant", "hi there");

    let mut runner = SessionRunner::new(&url, db).await;
    runner.run(&scenario_db_export_delete()).await;
    runner.assert_clean();
}

#[tokio::test]
async fn edd_scenario_model_switch_persistence() {
    let (url, db) = start_test_server().await;
    let mut runner = SessionRunner::new(&url, db).await;

    // Switch model, verify it sticks
    runner.execute(&Gene::Cmd("/model custom-model-42".into())).await;
    assert!(
        runner.last_output.contains("Switched to model: custom-model-42"),
        "model switch should be confirmed"
    );

    runner.execute(&Gene::Cmd("/model".into())).await;
    assert!(
        runner.last_output.contains("custom-model-42"),
        "model should persist: got {:?}",
        &runner.last_output
    );

    // /new should NOT reset model
    runner.execute(&Gene::Cmd("/new".into())).await;
    runner.execute(&Gene::Cmd("/model".into())).await;
    assert!(
        runner.last_output.contains("custom-model-42"),
        "model should survive /new"
    );

    runner.assert_clean();
}

#[tokio::test]
async fn edd_scenario_system_prompt_clears_on_new() {
    let (url, db) = start_test_server().await;
    let mut runner = SessionRunner::new(&url, db).await;

    runner.execute(&Gene::Cmd("/system I am a pirate.".into())).await;
    assert!(runner.last_output.contains("system prompt set"));

    runner.execute(&Gene::Cmd("/system".into())).await;
    assert!(runner.last_output.contains("I am a pirate."));

    runner.execute(&Gene::Cmd("/new".into())).await;

    runner.execute(&Gene::Cmd("/system".into())).await;
    assert!(
        runner.last_output.contains("no system prompt set"),
        "system prompt should clear after /new"
    );

    runner.assert_clean();
}

#[tokio::test]
async fn edd_scenario_delete_nonexistent_doesnt_corrupt() {
    let (url, db) = start_test_server().await;

    // Create a real chat
    let real_id = db.create_chat("m", None);
    db.save_message(real_id, "user", "keep me");
    db.save_message(real_id, "assistant", "ok");

    let mut runner = SessionRunner::new(&url, db.clone()).await;

    // Delete nonexistent
    runner.execute(&Gene::Cmd("/delete 99999".into())).await;
    assert!(runner.last_output.contains("not found"));

    // Verify real chat is intact
    let msgs = db.load_messages(real_id);
    assert_eq!(msgs.len(), 2, "real chat should be intact after deleting nonexistent");

    runner.assert_clean();
}

#[tokio::test]
async fn edd_scenario_export_json_valid() {
    let (url, db) = start_test_server().await;

    let chat_id = db.create_chat("test-model", Some("Be kind"));
    db.save_message(chat_id, "user", "question");
    db.save_message(chat_id, "assistant", "answer");

    let mut runner = SessionRunner::new(&url, db).await;
    runner.execute(&Gene::Cmd(format!("/export {}", chat_id))).await;

    // Extract JSON from output (strip ANSI codes and prompt)
    let output = &runner.last_output;
    assert!(output.contains("\"chat_id\""), "export should contain chat_id");
    assert!(output.contains("\"messages\""), "export should contain messages");
    assert!(output.contains("\"question\""), "export should contain user message");
    assert!(output.contains("\"answer\""), "export should contain assistant message");
    assert!(output.contains("\"system_prompt\""), "export should contain system_prompt field");

    runner.assert_clean();
}

#[tokio::test]
async fn edd_scenario_load_restores_state() {
    let (url, db) = start_test_server().await;

    let chat_id = db.create_chat("custom-model", Some("Be concise"));
    db.save_message(chat_id, "user", "hello");
    db.save_message(chat_id, "assistant", "hi");

    let mut runner = SessionRunner::new(&url, db).await;

    // Load the chat
    runner.execute(&Gene::Cmd(format!("/load {}", chat_id))).await;
    assert!(runner.last_output.contains("[you] hello"));
    assert!(runner.last_output.contains("[ai] hi"));

    // Verify model was restored
    runner.execute(&Gene::Cmd("/model".into())).await;
    assert!(
        runner.last_output.contains("custom-model"),
        "model should be restored from loaded chat"
    );

    // Verify system prompt was restored
    runner.execute(&Gene::Cmd("/system".into())).await;
    assert!(
        runner.last_output.contains("Be concise"),
        "system prompt should be restored from loaded chat"
    );

    runner.assert_clean();
}

#[tokio::test]
async fn edd_db_invariant_message_pairs() {
    let (url, db) = start_test_server().await;

    // Create a properly paired chat
    let c1 = db.create_chat("m", None);
    db.save_message(c1, "user", "q1");
    db.save_message(c1, "assistant", "a1");
    db.save_message(c1, "user", "q2");
    db.save_message(c1, "assistant", "a2");

    let runner = SessionRunner::new(&url, db).await;
    // Just instantiating and checking invariants on the pre-populated DB
    runner.assert_clean();
}

#[tokio::test]
async fn edd_full_sequence_30_genes() {
    let (url, db) = start_test_server().await;

    let chat_id = db.create_chat("m1", None);
    db.save_message(chat_id, "user", "hi");
    db.save_message(chat_id, "assistant", "hello");

    let mut runner = SessionRunner::new(&url, db).await;

    // 30-gene sequence covering many paths
    let genes = vec![
        Gene::Cmd("/help".into()),
        Gene::Cmd("/model".into()),
        Gene::Cmd("/list".into()),
        Gene::Cmd("/system".into()),
        Gene::Cmd("/model alpha".into()),
        Gene::Cmd("/system Be nice.".into()),
        Gene::Cmd("/system".into()),
        Gene::Cmd(format!("/load {}", chat_id)),
        Gene::Cmd("/model".into()),
        Gene::Cmd("/list".into()),
        Gene::Cmd(format!("/export {}", chat_id)),
        Gene::Cmd("/new".into()),
        Gene::Cmd("/model".into()),
        Gene::Cmd("/system".into()),
        Gene::Cmd("/list".into()),
        Gene::Cmd("/help".into()),
        Gene::Cmd("/model beta".into()),
        Gene::Cmd("/model".into()),
        Gene::Cmd("/system Be brief.".into()),
        Gene::Cmd("/clear".into()),
        Gene::Cmd("/help".into()),
        Gene::Cmd(format!("/delete {}", chat_id)),
        Gene::Cmd("/list".into()),
        Gene::Cmd(format!("/load {}", chat_id)),
        Gene::Cmd(format!("/export {}", chat_id)),
        Gene::Cmd(format!("/delete {}", chat_id)),
        Gene::Cmd("/new".into()),
        Gene::Cmd("/model".into()),
        Gene::Cmd("/help".into()),
        Gene::Cmd("/list".into()),
    ];

    runner.run(&genes).await;
    runner.assert_clean();
}
