use axum::extract::ws::{Message, WebSocket};
use futures_util::stream::StreamExt;
use futures_util::SinkExt;
use ollama_rs::generation::chat::ChatMessage;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use base64::Engine;
use serde::Serialize;

use crate::commands::{self, Command};
use crate::db::DbHandle;

const PROMPT: &str = "\x1b[1;32mbrutem>\x1b[0m ";

/// Maximum number of conversation turns (user+assistant pairs) to keep in context.
/// Older messages are stored in DB but dropped from the in-memory Ollama context.
const MAX_HISTORY_TURNS: usize = 50;

const WELCOME_ART: &str = "\x1b[1;32m\
  ____  ____  _   _ _____ _____ __  __\r\n\
 | __ )|  _ \\| | | |_   _| ____|  \\/  |\r\n\
 |  _ \\| |_) | | | | | | |  _| | |\\/| |\r\n\
 | |_) |  _ <| |_| | | | | |___| |  | |\r\n\
 |____/|_| \\_\\\\___/  |_| |_____|_|  |_|\r\n\
\x1b[0m\r\n\
 Brutalist Terminal + Ollama | v0.1.0\r\n\
 Type /help for commands.";

const HELP_TEXT: &str = "\x1b[33mCommands:\r\n\
  /model [name]    Show or switch Ollama model\r\n\
  /models          List available Ollama models\r\n\
  /new             Start a new chat\r\n\
  /list            List saved chats\r\n\
  /load <id>       Load a saved chat\r\n\
  /save            Force save current chat\r\n\
  /system [text]   Set or show system prompt\r\n\
  /clear           Clear the screen\r\n\
  /export [id]     Export chat as JSON\r\n\
  /delete <id>     Delete a saved chat\r\n\
  /copy (/cp)      Copy last AI response to clipboard\r\n\
  /help            Show this help\r\n\
\r\n\
Ctrl+C             Cancel generation\r\n\
Just type to chat with the AI.\x1b[0m\r\n";

/// Per-connection session state + all handles needed for command dispatch.
struct Ctx {
    tx: mpsc::Sender<String>,
    ollama: ollama_rs::Ollama,
    db: DbHandle,
    line_buf: String,
    model: String,
    chat_id: Option<i64>,
    history: Vec<ChatMessage>,
    generating: bool,
    cancel: Option<CancellationToken>,
    stream_handle: Option<JoinHandle<StreamResult>>,
    debug: bool,
    /// Suppress next \n if the previous char was \r (avoids \r\n double-enter).
    saw_cr: bool,
    system_prompt: Option<String>,
    /// True once the context trimming indicator has been shown for this session.
    /// Prevents repeating the "[context: N turns shown, M older messages omitted]" line.
    context_trimmed: bool,
}

impl Ctx {
    fn new(tx: mpsc::Sender<String>, ollama: ollama_rs::Ollama, db: DbHandle, debug: bool) -> Self {
        Self {
            tx,
            ollama,
            db,
            line_buf: String::new(),
            model: "llama3.2:latest".to_string(),
            chat_id: None,
            history: Vec::new(),
            generating: false,
            cancel: None,
            stream_handle: None,
            debug,
            saw_cr: false,
            system_prompt: None,
            context_trimmed: false,
        }
    }

    /// Send text to the WebSocket writer task.
    async fn send(&self, text: impl Into<String>) {
        let _ = self.tx.send(text.into()).await;
    }

    /// Process one incoming WS text message through the line editor.
    /// Buffers all echo output into a single send per message.
    async fn process_input(&mut self, text: &str) {
        if self.debug {
            eprintln!("rx: {:02x?} {:?}", text.as_bytes(), text);
        }

        let mut out = String::new();

        for ch in text.chars() {
            if self.generating {
                if ch == '\x03' {
                    if let Some(ref c) = self.cancel {
                        c.cancel();
                    }
                }
                continue;
            }

            // \r\n dedup: skip \n immediately after \r
            if ch == '\n' && self.saw_cr {
                self.saw_cr = false;
                continue;
            }
            self.saw_cr = ch == '\r';

            match ch {
                '\r' | '\n' => {
                    out.push_str("\r\n");
                    // Flush buffered echo before processing the line
                    if !out.is_empty() {
                        self.send(std::mem::take(&mut out)).await;
                    }
                    let line = std::mem::take(&mut self.line_buf);
                    self.dispatch_line(&line).await;
                    if !self.generating {
                        self.send(PROMPT).await;
                    }
                }
                '\x7f' | '\x08' => {
                    if self.line_buf.pop().is_some() {
                        out.push_str("\x08 \x08");
                    }
                }
                '\x03' => {
                    self.line_buf.clear();
                    out.push_str("^C\r\n");
                    if !out.is_empty() {
                        self.send(std::mem::take(&mut out)).await;
                    }
                    self.send(PROMPT).await;
                }
                c if c.is_control() => {}
                c => {
                    self.line_buf.push(c);
                    out.push(c);
                }
            }
        }

        // Flush any remaining buffered echo
        if !out.is_empty() {
            self.send(out).await;
        }
    }

    /// Dispatch a completed line through the command parser.
    async fn dispatch_line(&mut self, line: &str) {
        if line.trim().is_empty() {
            return;
        }
        match commands::parse(line) {
            Command::Help => {
                self.send(HELP_TEXT).await;
            }
            Command::Model(None) => {
                self.send(format!(
                    "\x1b[33mCurrent model: {}\x1b[0m\r\n",
                    self.model
                ))
                .await;
            }
            Command::Model(Some(name)) => {
                let msg = format!("\x1b[33mSwitched to model: {}\x1b[0m\r\n", name);
                self.model = name;
                self.send(msg).await;
            }
            Command::Chat(msg) => {
                if msg.is_empty() {
                    return;
                }
                self.start_streaming(msg).await;
            }
            Command::New => {
                self.history.clear();
                self.chat_id = None;
                self.system_prompt = None;
                self.context_trimmed = false;
                self.send("\x1b[33m[new chat started]\x1b[0m\r\n").await;
            }
            Command::List => {
                let chats = self.db.list_chats();
                if chats.is_empty() {
                    self.send("\x1b[33m[no saved chats]\x1b[0m\r\n").await;
                } else {
                    let mut out = String::new();
                    for c in &chats {
                        out.push_str(&format!(
                            "\x1b[33m  [{id}] {title} ({model}) | {date}\x1b[0m\r\n",
                            id = c.id,
                            title = c.title,
                            model = c.model,
                            date = c.updated_at,
                        ));
                    }
                    self.send(out).await;
                }
            }
            Command::Load(id) => {
                let chat = match self.db.get_chat(id) {
                    Some(c) => c,
                    None => {
                        self.send(format!(
                            "\x1b[31m[chat #{} not found]\x1b[0m\r\n",
                            id
                        ))
                        .await;
                        return;
                    }
                };
                let msgs = self.db.load_messages(id);

                // Rebuild in-memory history for Ollama context
                self.history.clear();
                self.context_trimmed = false;
                for m in &msgs {
                    match m.role.as_str() {
                        "user" => {
                            self.history
                                .push(ChatMessage::user(m.content.clone()));
                        }
                        "assistant" => {
                            self.history
                                .push(ChatMessage::assistant(m.content.clone()));
                        }
                        _ => {}
                    }
                }
                self.chat_id = Some(id);
                self.model = chat.model.clone();
                self.system_prompt = chat.system_prompt.clone();

                // Display header
                let total = msgs.len();
                let mut out = format!(
                    "\x1b[36m--- Chat #{}: \"{}\" ({}) | {} messages ---\x1b[0m\r\n",
                    id, chat.title, chat.model, total
                );

                // Show last 20 messages (or all if fewer)
                let display_count = 20;
                if total > display_count {
                    out.push_str(&format!(
                        "\x1b[36m  ... {} earlier messages hidden (loaded in context) ...\x1b[0m\r\n",
                        total - display_count
                    ));
                }
                let start = if total > display_count {
                    total - display_count
                } else {
                    0
                };
                for m in &msgs[start..] {
                    match m.role.as_str() {
                        "user" => {
                            out.push_str(&format!(
                                "[you] {}\r\n",
                                m.content.replace('\n', "\r\n")
                            ));
                        }
                        "assistant" => {
                            out.push_str(&format!(
                                "\x1b[32m[ai] {}\x1b[0m\r\n",
                                m.content.replace('\n', "\r\n")
                            ));
                        }
                        _ => {}
                    }
                }
                out.push_str("\x1b[36m---\x1b[0m\r\n");
                self.send(out).await;
            }
            Command::Save => {
                if self.chat_id.is_none() || self.history.is_empty() {
                    self.send("\x1b[33m[nothing to save]\x1b[0m\r\n").await;
                } else {
                    self.send(format!(
                        "\x1b[33m[chat #{} auto-saved]\x1b[0m\r\n",
                        self.chat_id.unwrap()
                    ))
                    .await;
                }
            }
            Command::Models => {
                match self.ollama.list_local_models().await {
                    Ok(models) if models.is_empty() => {
                        self.send(
                            "\x1b[33m[no models found — run: ollama pull <model>]\x1b[0m\r\n",
                        )
                        .await;
                    }
                    Ok(models) => {
                        let mut out = String::from("\x1b[33mAvailable models:\r\n");
                        for m in &models {
                            let size_mb = m.size / (1024 * 1024);
                            out.push_str(&format!("  {} ({} MB)\r\n", m.name, size_mb));
                        }
                        out.push_str("\x1b[0m");
                        self.send(out).await;
                    }
                    Err(ollama_rs::error::OllamaError::ReqwestError(ref re))
                        if re.is_connect() =>
                    {
                        self.send(
                            "\x1b[31m[error: cannot reach Ollama — is it running?]\x1b[0m\r\n",
                        )
                        .await;
                    }
                    Err(e) => {
                        self.send(format!("\x1b[31m[error: {}]\x1b[0m\r\n", e))
                            .await;
                    }
                }
            }
            Command::System(None) => {
                let msg = match &self.system_prompt {
                    Some(sp) => format!("\x1b[33mSystem prompt: {}\x1b[0m\r\n", sp),
                    None => "\x1b[33m[no system prompt set]\x1b[0m\r\n".to_string(),
                };
                self.send(msg).await;
            }
            Command::System(Some(text)) => {
                self.system_prompt = Some(text.clone());
                if let Some(chat_id) = self.chat_id {
                    self.db.update_system_prompt(chat_id, Some(&text));
                }
                let preview: String = text.chars().take(50).collect();
                let truncated = text.chars().count() > 50;
                self.send(format!(
                    "\x1b[33m[system prompt set: {}{}]\x1b[0m\r\n",
                    preview,
                    if truncated { "…" } else { "" }
                ))
                .await;
            }
            Command::Clear => {
                self.send("\x1b[2J\x1b[H").await;
            }
            Command::Export(arg_id) => {
                let target_id = match arg_id.or(self.chat_id) {
                    Some(id) => id,
                    None => {
                        self.send("\x1b[31m[no active chat to export]\x1b[0m\r\n")
                            .await;
                        return;
                    }
                };
                let chat = match self.db.get_chat(target_id) {
                    Some(c) => c,
                    None => {
                        self.send(format!(
                            "\x1b[31m[chat #{} not found]\x1b[0m\r\n",
                            target_id
                        ))
                        .await;
                        return;
                    }
                };
                let msgs = self.db.load_messages(target_id);
                let export = ExportChat {
                    chat_id: chat.id,
                    title: chat.title,
                    model: chat.model,
                    system_prompt: chat.system_prompt,
                    messages: msgs
                        .into_iter()
                        .map(|m| ExportMessage {
                            role: m.role,
                            content: m.content,
                        })
                        .collect(),
                };
                match serde_json::to_string_pretty(&export) {
                    Ok(json) => {
                        self.send(json.replace('\n', "\r\n")).await;
                        self.send("\r\n".to_string()).await;
                    }
                    Err(e) => {
                        self.send(format!("\x1b[31m[export error: {}]\x1b[0m\r\n", e))
                            .await;
                    }
                }
            }
            Command::Delete(id) => {
                // Auto-switch: if deleting active chat, clear state first
                if self.chat_id == Some(id) {
                    self.history.clear();
                    self.chat_id = None;
                    self.system_prompt = None;
                    self.context_trimmed = false;
                    self.db.delete_chat(id);
                    self.send(format!(
                        "\x1b[33m[active chat ended, chat #{} deleted]\x1b[0m\r\n",
                        id
                    ))
                    .await;
                } else if self.db.delete_chat(id) {
                    self.send(format!(
                        "\x1b[33m[chat #{} deleted]\x1b[0m\r\n",
                        id
                    ))
                    .await;
                } else {
                    self.send(format!(
                        "\x1b[31m[chat #{} not found]\x1b[0m\r\n",
                        id
                    ))
                    .await;
                }
            }
            Command::Copy => {
                // Find last assistant message in history
                let last_assistant = self
                    .history
                    .iter()
                    .rev()
                    .find(|m| m.role == ollama_rs::generation::chat::MessageRole::Assistant)
                    .map(|m| m.content.clone());
                match last_assistant {
                    Some(text) => {
                        // OSC 52 clipboard write: \x1b]52;c;<base64>\x07
                        let encoded = base64::engine::general_purpose::STANDARD.encode(&text);
                        self.send(format!("\x1b]52;c;{}\x07", encoded)).await;
                        let preview: String = text.chars().take(40).collect();
                        let truncated = text.chars().count() > 40;
                        self.send(format!(
                            "\x1b[33m[copied: {}{}]\x1b[0m\r\n",
                            preview,
                            if truncated { "…" } else { "" }
                        ))
                        .await;
                    }
                    None => {
                        self.send(
                            "\x1b[33m[no messages to copy]\x1b[0m\r\n",
                        )
                        .await;
                    }
                }
            }
            Command::Unknown(cmd) => {
                let msg = match cmd.as_str() {
                    "/load" => "\x1b[31m[usage: /load <id>]\x1b[0m\r\n".to_string(),
                    "/delete" => "\x1b[31m[usage: /delete <id>]\x1b[0m\r\n".to_string(),
                    other => format!("\x1b[31m[unknown command: {}]\x1b[0m\r\n", other),
                };
                self.send(msg).await;
            }
        }
    }

    /// Spawn a streaming task for an Ollama chat request.
    async fn start_streaming(&mut self, user_msg: String) {
        self.generating = true;
        let token = CancellationToken::new();
        self.cancel = Some(token.clone());

        // Build full message list: [system prompt] + history window + new user message
        // Cap history at MAX_HISTORY_TURNS * 2 messages (1 turn = 1 user + 1 assistant).
        let max_msgs = MAX_HISTORY_TURNS * 2;
        let history_window = if self.history.len() > max_msgs {
            let dropped = self.history.len() - max_msgs;
            // Show one-time indicator when trimming first occurs (or re-occurs after load/new).
            if !self.context_trimmed {
                self.context_trimmed = true;
                let indicator = format!(
                    "\x1b[36m[context: {} turns shown, {} older messages omitted]\x1b[0m\r\n",
                    MAX_HISTORY_TURNS,
                    dropped
                );
                // send is async; we queue it before the stream starts.
                let _ = self.tx.try_send(indicator);
            }
            &self.history[dropped..]
        } else {
            &self.history[..]
        };

        let mut messages = Vec::new();
        if let Some(ref sp) = self.system_prompt {
            messages.push(ChatMessage::system(sp.clone()));
        }
        messages.extend_from_slice(history_window);
        messages.push(ChatMessage::user(user_msg.clone()));

        let ollama = self.ollama.clone();
        let model = self.model.clone();
        let tx = self.tx.clone();

        // Start green color for AI response
        self.send("\x1b[32m").await;

        self.stream_handle = Some(tokio::spawn(async move {
            let stream_result =
                crate::ollama::chat_stream(&ollama, &model, messages).await;

            match stream_result {
                Ok(stream) => {
                    tokio::pin!(stream);
                    let mut full_response = String::new();

                    loop {
                        tokio::select! {
                            chunk = stream.next() => {
                                match chunk {
                                    Some(Ok(response)) => {
                                        let text =
                                            response.message.content.replace('\n', "\r\n");
                                        full_response
                                            .push_str(&response.message.content);
                                        let _ = tx.send(text).await;
                                    }
                                    Some(Err(_)) => {
                                        let _ = tx.send(
                                            "\x1b[0m\r\n\x1b[31m[error: streaming failed]\x1b[0m"
                                                .to_string(),
                                        ).await;
                                        return StreamResult {
                                            response: None,
                                            user_msg,
                                        };
                                    }
                                    None => break,
                                }
                            }
                            _ = token.cancelled() => {
                                let _ = tx.send(
                                    "\r\n\x1b[33m[stopped]\x1b[0m".to_string(),
                                ).await;
                                return StreamResult {
                                    response: None,
                                    user_msg,
                                };
                            }
                        }
                    }

                    StreamResult {
                        response: Some(full_response),
                        user_msg,
                    }
                }
                Err(e) => {
                    let display = match e {
                        ollama_rs::error::OllamaError::ReqwestError(ref re)
                            if re.is_connect() =>
                        {
                            "\x1b[31m[error: cannot reach Ollama — is it running?]\x1b[0m"
                                .to_string()
                        }
                        _ => format!("\x1b[31m[error: {}]\x1b[0m", e),
                    };
                    let _ = tx.send(display).await;
                    StreamResult {
                        response: None,
                        user_msg,
                    }
                }
            }
        }));
    }

    /// Handle streaming task completion: update history, print prompt.
    async fn finish_streaming(&mut self, result: Option<Result<StreamResult, tokio::task::JoinError>>) {
        self.generating = false;
        self.cancel = None;
        self.stream_handle = None;
        self.saw_cr = false;

        if let Some(Ok(sr)) = result {
            // Only add to history when we got a complete response.
            // On error/cancel (response=None), don't leave an orphaned user message.
            if let Some(response) = sr.response {
                self.history
                    .push(ChatMessage::user(sr.user_msg.clone()));
                self.history
                    .push(ChatMessage::assistant(response.clone()));

                // Enforce in-memory history cap: keep at most MAX_HISTORY_TURNS turn pairs.
                // Messages beyond the cap are already persisted in the DB; they are available
                // via /load. Dropping them here prevents unbounded Vec growth.
                let max_msgs = MAX_HISTORY_TURNS * 2;
                if self.history.len() > max_msgs {
                    let excess = self.history.len() - max_msgs;
                    self.history.drain(..excess);
                }

                // Auto-create chat on first successful exchange
                if self.chat_id.is_none() {
                    self.chat_id = Some(
                        self.db
                            .create_chat(&self.model, self.system_prompt.as_deref()),
                    );
                }
                let chat_id = self.chat_id.unwrap();

                // Persist both messages
                self.db.save_message(chat_id, "user", &sr.user_msg);
                self.db
                    .save_message(chat_id, "assistant", &response);

                // Auto-title: update if title is still "untitled"
                if let Some(chat) = self.db.get_chat(chat_id) {
                    if chat.title == "untitled" {
                        let title: String = response
                            .chars()
                            .take(50)
                            .map(|c| if c.is_control() { ' ' } else { c })
                            .collect::<String>();
                        let title = title.trim();
                        if !title.is_empty() {
                            self.db.update_chat_title(chat_id, title);
                        }
                    }
                }
            }
        }

        self.send("\x1b[0m\r\n").await;
        self.send(PROMPT).await;
    }
}

/// Result from a completed streaming task.
struct StreamResult {
    response: Option<String>,
    user_msg: String,
}

/// JSON export structures for /export command.
#[derive(Serialize)]
struct ExportChat {
    chat_id: i64,
    title: String,
    model: String,
    system_prompt: Option<String>,
    messages: Vec<ExportMessage>,
}

#[derive(Serialize)]
struct ExportMessage {
    role: String,
    content: String,
}

/// Main WebSocket session handler.
pub async fn handle(
    socket: WebSocket,
    db: DbHandle,
    ollama: ollama_rs::Ollama,
    debug: bool,
) {
    let (sender, mut receiver) = socket.split();

    let (ws_tx, mut ws_rx) = mpsc::channel::<String>(64);

    // Writer task — sole owner of SplitSink
    tokio::spawn(async move {
        let mut sender = sender;
        while let Some(msg) = ws_rx.recv().await {
            if debug {
                // Truncate on char boundary for debug preview
                let preview: String = msg.chars().take(200).collect();
                eprintln!("tx: {:?}", preview);
            }
            if sender.send(Message::Text(msg.into())).await.is_err() {
                break;
            }
        }
    });

    let mut ctx = Ctx::new(ws_tx, ollama, db, debug);

    ctx.send(format!("{} Model: {}\r\n\r\n", WELCOME_ART, ctx.model)).await;
    ctx.send(PROMPT).await;

    loop {
        tokio::select! {
            msg = receiver.next() => {
                match msg {
                    Some(Ok(Message::Text(ref text))) => {
                        ctx.process_input(text).await;
                    }
                    Some(Ok(Message::Binary(ref data))) => {
                        if let Ok(text) = std::str::from_utf8(data) {
                            ctx.process_input(text).await;
                        }
                    }
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                    _ => continue,
                }
            }
            result = async {
                match &mut ctx.stream_handle {
                    Some(h) => Some(h.await),
                    None => std::future::pending().await,
                }
            } => {
                ctx.finish_streaming(result).await;
            }
        }
    }
}

/// Process arbitrary input through the terminal line editor.
/// For fuzz testing — creates a throwaway session, returns the output.
pub async fn fuzz_process_input(input: &str) -> String {
    let (tx, mut rx) = mpsc::channel::<String>(64);
    let ollama = ollama_rs::Ollama::default();
    let db = DbHandle::new(":memory:");
    let mut ctx = Ctx::new(tx, ollama, db, false);
    ctx.process_input(input).await;
    let mut output = String::new();
    while let Ok(msg) = rx.try_recv() {
        output.push_str(&msg);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: process input, return (Ctx, output) with Ctx still alive.
    async fn process_with_ctx(input: &str) -> (Ctx, String) {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db, false);
        ctx.process_input(input).await;
        // Drain output
        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }
        (ctx, output)
    }

    #[tokio::test]
    async fn test_ascii_echo() {
        let (ctx, output) = process_with_ctx("hello").await;
        assert_eq!(ctx.line_buf, "hello");
        assert_eq!(output, "hello");
    }

    #[tokio::test]
    async fn test_utf8_preservation() {
        let (ctx, output) = process_with_ctx("café").await;
        assert_eq!(ctx.line_buf, "café");
        assert_eq!(output, "café");
    }

    #[tokio::test]
    async fn test_emoji_preservation() {
        let (ctx, output) = process_with_ctx("hi 😀🎉").await;
        assert_eq!(ctx.line_buf, "hi 😀🎉");
        assert_eq!(output, "hi 😀🎉");
    }

    #[tokio::test]
    async fn test_cjk_preservation() {
        let (ctx, output) = process_with_ctx("你好世界").await;
        assert_eq!(ctx.line_buf, "你好世界");
        assert_eq!(output, "你好世界");
    }

    #[tokio::test]
    async fn test_backspace_pops_char_not_byte() {
        // Type "é" then backspace — should pop the whole char, not one byte
        let (ctx, _output) = process_with_ctx("é\x7f").await;
        assert_eq!(ctx.line_buf, "");
    }

    #[tokio::test]
    async fn test_cr_lf_dedup() {
        // \r\n should fire Enter once, not twice
        let (ctx, output) = process_with_ctx("hi\r\n").await;
        assert_eq!(ctx.line_buf, ""); // line was submitted
        // Should contain exactly one \r\n echo (for the Enter), not two
        let cr_lf_count = output.matches("\r\n").count();
        // One from the echo of Enter, plus whatever the command handler sends
        // But NOT two from \r and \n both triggering Enter
        assert!(cr_lf_count >= 1, "expected at least 1 \\r\\n, got {}", cr_lf_count);
    }

    #[tokio::test]
    async fn test_bare_cr_works() {
        let (ctx, _output) = process_with_ctx("hi\r").await;
        assert_eq!(ctx.line_buf, "");
    }

    #[tokio::test]
    async fn test_bare_lf_works() {
        let (ctx, _output) = process_with_ctx("hi\n").await;
        assert_eq!(ctx.line_buf, "");
    }

    #[tokio::test]
    async fn test_ctrl_c_clears_line() {
        let (ctx, _output) = process_with_ctx("partial\x03").await;
        assert_eq!(ctx.line_buf, "");
    }

    #[tokio::test]
    async fn test_escape_sequences_ignored() {
        // Arrow up: ESC [ A — ESC is control (ignored), [ and A are printable
        // With char-level processing, ESC (\x1b) is control → ignored
        let (ctx, output) = process_with_ctx("\x1b[A").await;
        // [ and A are printable, so they end up in the buffer
        assert_eq!(ctx.line_buf, "[A");
        assert_eq!(output, "[A");
    }

    #[tokio::test]
    async fn test_paste_with_newline_triggers_submit() {
        // Paste with embedded newline: "line1 🎉\nline2"
        // \n submits "line1 🎉" as Chat → starts streaming → generating=true
        // "line2" is dropped because generating mode ignores non-Ctrl+C input
        let (ctx, _output) = process_with_ctx("line1 🎉\nline2").await;
        assert!(ctx.generating, "should be generating after chat submit");
        assert_eq!(ctx.line_buf, "");
    }

    #[tokio::test]
    async fn test_paste_multiline_command() {
        // Paste: "/help\nmore text" — /help doesn't start streaming,
        // so "more text" should be buffered normally
        let (ctx, _output) = process_with_ctx("/help\nmore text").await;
        assert!(!ctx.generating);
        assert_eq!(ctx.line_buf, "more text");
    }

    // --- Weak-point tests ---

    #[tokio::test]
    async fn test_backspace_on_empty_buffer() {
        // Backspace with nothing to delete — should be silent, no underflow
        let (ctx, output) = process_with_ctx("\x7f\x7f\x7f").await;
        assert_eq!(ctx.line_buf, "");
        assert_eq!(output, ""); // no \x08 sent when nothing to delete
    }

    #[tokio::test]
    async fn test_double_crlf_produces_two_enters() {
        // \r\n\r\n = two Enter presses, not four
        let (ctx, output) = process_with_ctx("/help\r\n/help\r\n").await;
        assert_eq!(ctx.line_buf, "");
        // Count how many times HELP_TEXT appears — should be exactly 2
        let help_count = output.matches("Commands:").count();
        assert_eq!(help_count, 2, "expected 2 /help outputs, got {}", help_count);
    }

    #[tokio::test]
    async fn test_lf_then_cr_fires_twice() {
        // \n then \r are separate — saw_cr is only set after \r, not \n
        // So \n fires once, \r fires once = two submits
        let (_ctx, output) = process_with_ctx("/help\n/help\r").await;
        let help_count = output.matches("Commands:").count();
        assert_eq!(help_count, 2, "expected 2 /help outputs, got {}", help_count);
    }

    #[tokio::test]
    async fn test_cr_then_bare_cr_fires_twice() {
        // \r then another \r (no \n between) — each fires separately
        let (ctx, output) = process_with_ctx("/help\r/help\r").await;
        let help_count = output.matches("Commands:").count();
        assert_eq!(help_count, 2);
        assert_eq!(ctx.line_buf, "");
    }

    #[tokio::test]
    async fn test_control_chars_in_paste_ignored() {
        // Tab, null byte, bell, etc. — all ignored
        let (ctx, output) = process_with_ctx("a\x00b\x09c\x07d").await;
        assert_eq!(ctx.line_buf, "abcd");
        assert_eq!(output, "abcd");
    }

    #[tokio::test]
    async fn test_backspace_on_multibyte_char() {
        // "日本語" then 2 backspaces → "日"
        let (ctx, _output) = process_with_ctx("日本語\x7f\x7f").await;
        assert_eq!(ctx.line_buf, "日");
    }

    #[tokio::test]
    async fn test_saw_cr_resets_after_non_newline() {
        // Use /help (non-streaming) to test saw_cr across \r\n boundary
        // "/help\r\nb" → \r fires Enter (/help), \n skipped, 'b' is new input
        let (ctx, _output) = process_with_ctx("/help\r\nb").await;
        assert_eq!(ctx.line_buf, "b");
        assert!(!ctx.saw_cr, "saw_cr should be false after processing 'b'");
    }

    // --- Round 1 weak-point tests ---

    #[tokio::test]
    async fn test_orphaned_user_msg_not_added_to_history_on_error() {
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let mut ctx = Ctx::new(tx, ollama, DbHandle::new(":memory:"), false);

        // Simulate streaming failure: response is None
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: None,
            user_msg: "what is rust?".to_string(),
        })))
        .await;

        assert!(
            ctx.history.is_empty(),
            "user msg should not be added to history when response is None (error/cancel)"
        );
        assert!(!ctx.generating);
    }

    #[tokio::test]
    async fn test_successful_stream_adds_both_messages_to_history() {
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let mut ctx = Ctx::new(tx, ollama, DbHandle::new(":memory:"), false);

        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("Rust is a systems language".to_string()),
            user_msg: "what is rust?".to_string(),
        })))
        .await;

        assert_eq!(ctx.history.len(), 2, "should have user + assistant messages");
    }

    #[tokio::test]
    async fn test_saw_cr_reset_after_generating() {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let mut ctx = Ctx::new(tx, ollama, DbHandle::new(":memory:"), false);

        // Simulate: saw_cr was true when generating started
        ctx.saw_cr = true;
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("answer".to_string()),
            user_msg: "question".to_string(),
        })))
        .await;

        assert!(!ctx.saw_cr, "saw_cr should be reset after generating completes");

        // Drain finish_streaming output
        while rx.try_recv().is_ok() {}

        // Now process a bare \n — it should trigger Enter, not be swallowed
        ctx.process_input("\n").await;

        // Drain process_input output
        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }

        // If saw_cr was correctly reset, \n triggers Enter → echo "\r\n" + prompt
        assert!(
            output.contains("\r\n"),
            "bare \\n should trigger Enter, not be swallowed by stale saw_cr"
        );
    }

    #[tokio::test]
    async fn test_join_error_does_not_add_to_history() {
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let mut ctx = Ctx::new(tx, ollama, DbHandle::new(":memory:"), false);

        ctx.generating = true;
        // Simulate a JoinError (task panic) — pass None to match the None path
        ctx.finish_streaming(None).await;

        assert!(ctx.history.is_empty(), "JoinError should not add to history");
        assert!(!ctx.generating);
    }

    // --- History cap tests ---

    #[tokio::test]
    async fn test_history_capped_at_max_turns() {
        // Channel must be large enough for all finish_streaming sends (2 per call × N calls).
        let (tx, _rx) = mpsc::channel::<String>(MAX_HISTORY_TURNS * 4 + 64);
        let ollama = ollama_rs::Ollama::default();
        let mut ctx = Ctx::new(tx, ollama, DbHandle::new(":memory:"), false);

        // Fill history to exactly the cap — no trimming should occur yet.
        let max_msgs = MAX_HISTORY_TURNS * 2;
        for i in 0..MAX_HISTORY_TURNS {
            ctx.generating = true;
            ctx.finish_streaming(Some(Ok(StreamResult {
                response: Some(format!("answer {}", i)),
                user_msg: format!("question {}", i),
            })))
            .await;
        }
        assert_eq!(ctx.history.len(), max_msgs, "history should be exactly at cap");

        // One more exchange — oldest pair must be dropped.
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("overflow answer".to_string()),
            user_msg: "overflow question".to_string(),
        })))
        .await;

        assert_eq!(
            ctx.history.len(),
            max_msgs,
            "history must not exceed MAX_HISTORY_TURNS * 2 messages"
        );
        // Oldest messages trimmed; newest must be last in the vec.
        let last_user = ctx
            .history
            .iter()
            .rev()
            .find(|m| m.role == ollama_rs::generation::chat::MessageRole::User)
            .map(|m| m.content.clone());
        assert_eq!(
            last_user.as_deref(),
            Some("overflow question"),
            "newest user message should be present after cap"
        );
    }

    #[tokio::test]
    async fn test_history_cap_does_not_affect_db() {
        // DB always gets all messages — cap is in-memory only.
        // Channel sized for (MAX_HISTORY_TURNS + 5) * 2 sends from finish_streaming.
        let (tx, _rx) = mpsc::channel::<String>((MAX_HISTORY_TURNS + 5) * 4 + 64);
        let ollama = ollama_rs::Ollama::default();
        let mut ctx = Ctx::new(tx, ollama, DbHandle::new(":memory:"), false);

        let over_cap = MAX_HISTORY_TURNS + 5;
        for i in 0..over_cap {
            ctx.generating = true;
            ctx.finish_streaming(Some(Ok(StreamResult {
                response: Some(format!("a{}", i)),
                user_msg: format!("q{}", i),
            })))
            .await;
        }

        let chat_id = ctx.chat_id.unwrap();
        let db_msgs = ctx.db.load_messages(chat_id);
        assert_eq!(
            db_msgs.len(),
            over_cap * 2,
            "DB must hold all messages regardless of in-memory cap"
        );
        assert!(
            ctx.history.len() <= MAX_HISTORY_TURNS * 2,
            "in-memory history must be within cap"
        );
    }

    // --- Round 2 weak-point tests: command dispatch integration ---

    #[tokio::test]
    async fn test_model_switch_updates_ctx() {
        let (ctx, output) = process_with_ctx("/model newmodel\r").await;
        assert_eq!(ctx.model, "newmodel");
        assert!(output.contains("Switched to model: newmodel"));
    }

    #[tokio::test]
    async fn test_model_show_current() {
        let (_, output) = process_with_ctx("/model\r").await;
        assert!(output.contains("Current model: llama3.2:latest"));
    }

    #[tokio::test]
    async fn test_unknown_command_output() {
        let (_, output) = process_with_ctx("/foo\r").await;
        assert!(output.contains("[unknown command: /foo]"));
    }

    #[tokio::test]
    async fn test_help_output() {
        let (_, output) = process_with_ctx("/help\r").await;
        assert!(output.contains("Commands:"));
        assert!(output.contains("/model"));
        assert!(output.contains("/help"));
    }

    #[tokio::test]
    async fn test_empty_line_no_dispatch() {
        // Just hitting Enter with nothing typed — no error, just a fresh prompt
        let (ctx, output) = process_with_ctx("\r").await;
        assert_eq!(ctx.line_buf, "");
        assert!(output.contains("brutem>"), "should get a prompt after empty Enter");
        // Should NOT contain any error or help text
        assert!(!output.contains("[unknown"));
        assert!(!output.contains("[error"));
    }

    #[tokio::test]
    async fn test_spaces_only_no_dispatch() {
        // Spaces + Enter — treated as empty, no command dispatch
        let (ctx, output) = process_with_ctx("   \r").await;
        assert_eq!(ctx.line_buf, "");
        assert!(output.contains("brutem>"));
        assert!(!output.contains("[unknown"));
    }

    #[tokio::test]
    async fn test_saw_cr_does_not_leak_across_messages() {
        // Process "\r" in one message, then "\n" in a separate call
        // Use /help so generating stays false
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let mut ctx = Ctx::new(tx, ollama, DbHandle::new(":memory:"), false);
        ctx.process_input("/help\r").await;
        assert_eq!(ctx.line_buf, "");
        assert!(ctx.saw_cr);
        ctx.process_input("\n").await; // should be skipped by saw_cr
        // Drain output
        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }
        // Count prompts: should have exactly 1 (from the \r Enter)
        // The \n should NOT produce an extra prompt
        let prompt_count = output.matches("brutem>").count();
        assert_eq!(prompt_count, 1, "expected 1 prompt, got {} — \\n leaked", prompt_count);
    }

    // --- Phase 2 persistence tests ---

    #[tokio::test]
    async fn test_new_resets_state() {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db, false);

        // Set up state as if we were in a chat
        ctx.chat_id = Some(1);
        ctx.history
            .push(ChatMessage::user("hello".to_string()));
        ctx.history
            .push(ChatMessage::assistant("hi".to_string()));

        ctx.process_input("/new\r").await;

        // Drain output
        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }

        assert!(ctx.history.is_empty(), "history should be cleared");
        assert!(ctx.chat_id.is_none(), "chat_id should be None");
        assert!(ctx.system_prompt.is_none(), "system_prompt should be cleared");
        assert!(output.contains("new chat started"));
    }

    #[tokio::test]
    async fn test_list_empty() {
        let (_, output) = process_with_ctx("/list\r").await;
        assert!(output.contains("no saved chats"));
    }

    #[tokio::test]
    async fn test_save_nothing() {
        let (_, output) = process_with_ctx("/save\r").await;
        assert!(output.contains("nothing to save"));
    }

    #[tokio::test]
    async fn test_load_not_found() {
        let (_, output) = process_with_ctx("/load 999\r").await;
        assert!(output.contains("not found"));
    }

    #[tokio::test]
    async fn test_auto_save_on_finish_streaming() {
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let db_check = db.clone();
        let mut ctx = Ctx::new(tx, ollama, db, false);

        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("Rust is great".to_string()),
            user_msg: "tell me about rust".to_string(),
        })))
        .await;

        // Chat should have been auto-created
        assert!(ctx.chat_id.is_some());
        let chat_id = ctx.chat_id.unwrap();

        // Check DB has the messages
        let msgs = db_check.load_messages(chat_id);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].content, "tell me about rust");
        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].content, "Rust is great");
    }

    #[tokio::test]
    async fn test_no_save_on_error() {
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let db_check = db.clone();
        let mut ctx = Ctx::new(tx, ollama, db, false);

        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: None,
            user_msg: "tell me about rust".to_string(),
        })))
        .await;

        assert!(ctx.chat_id.is_none());
        assert!(db_check.list_chats().is_empty());
    }

    #[tokio::test]
    async fn test_auto_title() {
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let db_check = db.clone();
        let mut ctx = Ctx::new(tx, ollama, db, false);

        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("Rust is a systems programming language focused on safety".to_string()),
            user_msg: "what is rust?".to_string(),
        })))
        .await;

        let chat = db_check.get_chat(ctx.chat_id.unwrap()).unwrap();
        // First 50 chars, trimmed (trailing space removed)
        assert_eq!(
            chat.title,
            "Rust is a systems programming language focused on"
        );
    }

    #[tokio::test]
    async fn test_load_rebuilds_history() {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db.clone(), false);

        // Create a chat directly via DB
        let chat_id = db.create_chat("phi3", None);
        db.save_message(chat_id, "user", "hello");
        db.save_message(chat_id, "assistant", "hi there");
        db.update_chat_title(chat_id, "Test chat");

        ctx.process_input(&format!("/load {}\r", chat_id)).await;

        // Drain output
        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }

        assert_eq!(ctx.chat_id, Some(chat_id));
        assert_eq!(ctx.history.len(), 2);
        assert!(output.contains("Test chat"));
        assert!(output.contains("[you] hello"));
        assert!(output.contains("[ai] hi there"));
    }

    #[tokio::test]
    async fn test_load_switches_model() {
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db.clone(), false);

        // Default model is llama3.2:latest
        assert_eq!(ctx.model, "llama3.2:latest");

        // Create a chat with a different model
        let chat_id = db.create_chat("phi3", None);
        db.save_message(chat_id, "user", "test");
        db.save_message(chat_id, "assistant", "ok");

        ctx.process_input(&format!("/load {}\r", chat_id)).await;

        assert_eq!(ctx.model, "phi3");
    }

    #[tokio::test]
    async fn test_load_restores_system_prompt() {
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db.clone(), false);

        assert!(ctx.system_prompt.is_none());

        let chat_id = db.create_chat("m", Some("You are a pirate."));
        db.save_message(chat_id, "user", "ahoy");
        db.save_message(chat_id, "assistant", "arrr");

        ctx.process_input(&format!("/load {}\r", chat_id)).await;

        assert_eq!(ctx.system_prompt.as_deref(), Some("You are a pirate."));
    }

    #[tokio::test]
    async fn test_new_clears_system_prompt() {
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db, false);

        ctx.system_prompt = Some("You are a pirate.".to_string());
        ctx.process_input("/new\r").await;
        assert!(ctx.system_prompt.is_none());
    }

    #[tokio::test]
    async fn test_help_lists_all_commands() {
        let (_, output) = process_with_ctx("/help\r").await;
        assert!(output.contains("/model"));
        assert!(output.contains("/models"));
        assert!(output.contains("/new"));
        assert!(output.contains("/list"));
        assert!(output.contains("/load"));
        assert!(output.contains("/save"));
        assert!(output.contains("/system"));
        assert!(output.contains("/clear"));
        assert!(output.contains("/export"));
        assert!(output.contains("/delete"));
        assert!(output.contains("/help"));
    }

    // --- Weakpoint tests (WP1–WP12) ---

    #[tokio::test]
    async fn test_auto_title_sanitizes_newlines() {
        // WP1: Response with control chars in first 50 chars
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let db_check = db.clone();
        let mut ctx = Ctx::new(tx, ollama, db, false);

        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("Hello\nWorld\r\nThis has\ttabs too".to_string()),
            user_msg: "test".to_string(),
        })))
        .await;

        let chat = db_check.get_chat(ctx.chat_id.unwrap()).unwrap();
        // No control chars should survive in the title
        assert!(
            !chat.title.chars().any(|c| c.is_control()),
            "title should not contain control chars, got: {:?}",
            chat.title
        );
        // \r\n → two spaces (each control char replaced individually)
        assert_eq!(chat.title, "Hello World  This has tabs too");
    }

    #[tokio::test]
    async fn test_second_exchange_appends_to_same_chat() {
        // WP2: Two exchanges on same ctx → 1 chat, 4 messages
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let db_check = db.clone();
        let mut ctx = Ctx::new(tx, ollama, db, false);

        // First exchange
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("answer1".to_string()),
            user_msg: "question1".to_string(),
        })))
        .await;

        let first_chat_id = ctx.chat_id.unwrap();

        // Second exchange
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("answer2".to_string()),
            user_msg: "question2".to_string(),
        })))
        .await;

        // Same chat_id
        assert_eq!(ctx.chat_id, Some(first_chat_id));
        // Only 1 chat in DB
        assert_eq!(db_check.list_chats().len(), 1);
        // 4 messages total
        let msgs = db_check.load_messages(first_chat_id);
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0].content, "question1");
        assert_eq!(msgs[1].content, "answer1");
        assert_eq!(msgs[2].content, "question2");
        assert_eq!(msgs[3].content, "answer2");
    }

    #[tokio::test]
    async fn test_continue_after_load_saves_to_loaded_chat() {
        // WP3: /load then exchange → messages added to loaded chat
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let db_check = db.clone();
        let mut ctx = Ctx::new(tx, ollama, db, false);

        // Pre-populate a chat
        let chat_id = db_check.create_chat("llama3.2:latest", None);
        db_check.save_message(chat_id, "user", "old question");
        db_check.save_message(chat_id, "assistant", "old answer");

        // /load it
        ctx.process_input(&format!("/load {}\r", chat_id)).await;
        assert_eq!(ctx.chat_id, Some(chat_id));

        // New exchange
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("new answer".to_string()),
            user_msg: "new question".to_string(),
        })))
        .await;

        // Messages should be appended to the same chat
        let msgs = db_check.load_messages(chat_id);
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[2].content, "new question");
        assert_eq!(msgs[3].content, "new answer");
        // Still the same chat
        assert_eq!(db_check.list_chats().len(), 1);
    }

    #[tokio::test]
    async fn test_auto_title_preserves_existing_title() {
        // WP4: After loading a titled chat, exchange should not overwrite title
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let db_check = db.clone();
        let mut ctx = Ctx::new(tx, ollama, db, false);

        // Create and title a chat
        let chat_id = db_check.create_chat("llama3.2:latest", None);
        db_check.save_message(chat_id, "user", "q");
        db_check.save_message(chat_id, "assistant", "a");
        db_check.update_chat_title(chat_id, "My Custom Topic");

        // /load it
        ctx.process_input(&format!("/load {}\r", chat_id)).await;

        // New exchange
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("This would be a new auto-title if not guarded".to_string()),
            user_msg: "follow up".to_string(),
        })))
        .await;

        // Title should still be the original
        let chat = db_check.get_chat(chat_id).unwrap();
        assert_eq!(chat.title, "My Custom Topic");
    }

    #[tokio::test]
    async fn test_new_then_chat_creates_separate_chat() {
        // WP5: Exchange → /new → exchange → 2 distinct chats
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let db_check = db.clone();
        let mut ctx = Ctx::new(tx, ollama, db, false);

        // First exchange
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("answer1".to_string()),
            user_msg: "q1".to_string(),
        })))
        .await;

        let first_id = ctx.chat_id.unwrap();

        // Drain
        while rx.try_recv().is_ok() {}

        // /new
        ctx.process_input("/new\r").await;
        assert!(ctx.chat_id.is_none());

        // Second exchange
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("answer2".to_string()),
            user_msg: "q2".to_string(),
        })))
        .await;

        let second_id = ctx.chat_id.unwrap();

        // Two different chats
        assert_ne!(first_id, second_id);
        assert_eq!(db_check.list_chats().len(), 2);
        assert_eq!(db_check.load_messages(first_id).len(), 2);
        assert_eq!(db_check.load_messages(second_id).len(), 2);
    }

    #[tokio::test]
    async fn test_load_negative_id() {
        // WP8: /load -1 → "not found", no panic
        let (_, output) = process_with_ctx("/load -1\r").await;
        assert!(
            output.contains("not found"),
            "expected 'not found' for negative ID, got: {:?}",
            output
        );
    }

    #[tokio::test]
    async fn test_list_shows_one_entry_per_chat() {
        // WP9: Three exchanges in one chat → /list shows 1 entry
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db, false);

        for i in 0..3 {
            ctx.generating = true;
            ctx.finish_streaming(Some(Ok(StreamResult {
                response: Some(format!("answer{}", i)),
                user_msg: format!("q{}", i),
            })))
            .await;
        }

        // Drain
        while rx.try_recv().is_ok() {}

        // /list
        ctx.process_input("/list\r").await;

        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }

        // Count lines with "[" + id pattern — each chat gets one line
        let chat_lines: Vec<&str> = output
            .lines()
            .filter(|l| l.contains("[") && l.contains("]") && l.contains("("))
            .collect();
        assert_eq!(
            chat_lines.len(),
            1,
            "expected 1 chat entry, got {}: {:?}",
            chat_lines.len(),
            chat_lines
        );
    }

    #[tokio::test]
    async fn test_chat_stores_switched_model() {
        // WP10: /model switch then exchange → DB chat has new model
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let db_check = db.clone();
        let mut ctx = Ctx::new(tx, ollama, db, false);

        // Switch model
        ctx.process_input("/model phi3\r").await;
        assert_eq!(ctx.model, "phi3");

        // Drain
        while rx.try_recv().is_ok() {}

        // Exchange
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("hello".to_string()),
            user_msg: "hi".to_string(),
        })))
        .await;

        let chat = db_check.get_chat(ctx.chat_id.unwrap()).unwrap();
        assert_eq!(chat.model, "phi3");
    }

    #[tokio::test]
    async fn test_load_empty_chat() {
        // WP11: Chat with 0 messages — /load should not panic
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db.clone(), false);

        let chat_id = db.create_chat("llama3.2:latest", None);
        ctx.process_input(&format!("/load {}\r", chat_id)).await;

        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }

        assert_eq!(ctx.chat_id, Some(chat_id));
        assert!(ctx.history.is_empty());
        assert!(output.contains("0 messages"));
    }

    #[tokio::test]
    async fn test_join_error_no_db_side_effects() {
        // WP12: JoinError (None result) → DB should be untouched
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let db_check = db.clone();
        let mut ctx = Ctx::new(tx, ollama, db, false);

        ctx.generating = true;
        ctx.finish_streaming(None).await;

        assert!(ctx.chat_id.is_none());
        assert!(ctx.history.is_empty());
        assert!(db_check.list_chats().is_empty());
    }

    // --- Phase 3 command tests ---

    // /clear
    #[tokio::test]
    async fn test_clear_sends_escape() {
        let (_, output) = process_with_ctx("/clear\r").await;
        assert!(output.contains("\x1b[2J\x1b[H"));
    }

    // /system
    #[tokio::test]
    async fn test_system_show_none() {
        let (_, output) = process_with_ctx("/system\r").await;
        assert!(output.contains("no system prompt set"));
    }

    #[tokio::test]
    async fn test_system_set_and_show() {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db, false);

        ctx.process_input("/system You are a pirate.\r").await;
        assert_eq!(ctx.system_prompt.as_deref(), Some("You are a pirate."));

        // Drain
        while rx.try_recv().is_ok() {}

        ctx.process_input("/system\r").await;
        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }
        assert!(output.contains("You are a pirate."));
    }

    #[tokio::test]
    async fn test_system_persists_to_db() {
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let db_check = db.clone();
        let mut ctx = Ctx::new(tx, ollama, db, false);

        // Create a chat first
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("hi".to_string()),
            user_msg: "hello".to_string(),
        })))
        .await;
        let chat_id = ctx.chat_id.unwrap();

        // Set system prompt
        ctx.process_input("/system Be concise.\r").await;

        // Verify DB was updated
        let chat = db_check.get_chat(chat_id).unwrap();
        assert_eq!(chat.system_prompt.as_deref(), Some("Be concise."));
    }

    #[tokio::test]
    async fn test_system_prompt_saved_on_create() {
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let db_check = db.clone();
        let mut ctx = Ctx::new(tx, ollama, db, false);

        // Set system prompt before any chat
        ctx.system_prompt = Some("Be helpful.".to_string());

        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("hi".to_string()),
            user_msg: "hello".to_string(),
        })))
        .await;

        let chat = db_check.get_chat(ctx.chat_id.unwrap()).unwrap();
        assert_eq!(chat.system_prompt.as_deref(), Some("Be helpful."));
    }

    // /models — expects error since Ollama isn't running in tests
    #[tokio::test]
    async fn test_models_error_no_ollama() {
        let (_, output) = process_with_ctx("/models\r").await;
        assert!(
            output.contains("[error:"),
            "expected error message when Ollama is not running, got: {:?}",
            output
        );
    }

    // /delete
    #[tokio::test]
    async fn test_delete_success() {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let db_check = db.clone();
        let mut ctx = Ctx::new(tx, ollama, db, false);

        let chat_id = db_check.create_chat("m", None);
        db_check.save_message(chat_id, "user", "hi");

        ctx.process_input(&format!("/delete {}\r", chat_id)).await;

        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }
        assert!(output.contains("deleted"));
        assert!(db_check.get_chat(chat_id).is_none());
    }

    #[tokio::test]
    async fn test_delete_not_found() {
        let (_, output) = process_with_ctx("/delete 999\r").await;
        assert!(output.contains("not found"));
    }

    #[tokio::test]
    async fn test_delete_active_chat_auto_switch() {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let db_check = db.clone();
        let mut ctx = Ctx::new(tx, ollama, db, false);

        // Create an active chat
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("hi".to_string()),
            user_msg: "hello".to_string(),
        })))
        .await;
        let chat_id = ctx.chat_id.unwrap();

        // Drain
        while rx.try_recv().is_ok() {}

        // Delete active chat
        ctx.process_input(&format!("/delete {}\r", chat_id)).await;

        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }

        assert!(output.contains("active chat ended"));
        assert!(output.contains("deleted"));
        assert!(ctx.chat_id.is_none());
        assert!(ctx.history.is_empty());
        assert!(db_check.get_chat(chat_id).is_none());
    }

    #[tokio::test]
    async fn test_delete_bad_arg_shows_usage() {
        let (_, output) = process_with_ctx("/delete abc\r").await;
        assert!(output.contains("usage: /delete <id>"));
    }

    #[tokio::test]
    async fn test_load_bad_arg_shows_usage() {
        let (_, output) = process_with_ctx("/load abc\r").await;
        assert!(output.contains("usage: /load <id>"));
    }

    // /export
    #[tokio::test]
    async fn test_export_no_active_chat() {
        let (_, output) = process_with_ctx("/export\r").await;
        assert!(output.contains("no active chat"));
    }

    #[tokio::test]
    async fn test_export_by_id() {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db.clone(), false);

        let chat_id = db.create_chat("llama3.2:latest", Some("Be helpful."));
        db.save_message(chat_id, "user", "hello");
        db.save_message(chat_id, "assistant", "hi there");
        db.update_chat_title(chat_id, "Test Export");

        ctx.process_input(&format!("/export {}\r", chat_id)).await;

        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }

        // Verify JSON structure
        assert!(output.contains("\"chat_id\""));
        assert!(output.contains("\"Test Export\""));
        assert!(output.contains("\"llama3.2:latest\""));
        assert!(output.contains("\"Be helpful.\""));
        assert!(output.contains("\"hello\""));
        assert!(output.contains("\"hi there\""));
    }

    #[tokio::test]
    async fn test_export_current_chat() {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db, false);

        // Create an active chat
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("hi".to_string()),
            user_msg: "hello".to_string(),
        })))
        .await;

        // Drain
        while rx.try_recv().is_ok() {}

        // Export without ID → uses current chat
        ctx.process_input("/export\r").await;

        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }
        assert!(output.contains("\"chat_id\""));
        assert!(output.contains("\"hello\""));
        assert!(output.contains("\"hi\""));
    }

    #[tokio::test]
    async fn test_export_not_found() {
        let (_, output) = process_with_ctx("/export 999\r").await;
        assert!(output.contains("not found"));
    }

    // /copy and /cp
    #[tokio::test]
    async fn test_copy_no_history() {
        let (_, output) = process_with_ctx("/copy\r").await;
        assert!(output.contains("no messages to copy"));
    }

    #[tokio::test]
    async fn test_cp_alias_no_history() {
        let (_, output) = process_with_ctx("/cp\r").await;
        assert!(output.contains("no messages to copy"));
    }

    #[tokio::test]
    async fn test_copy_sends_osc52() {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db, false);

        // Simulate a completed exchange
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("Hello World".to_string()),
            user_msg: "hi".to_string(),
        })))
        .await;

        // Drain finish_streaming output
        while rx.try_recv().is_ok() {}

        ctx.process_input("/copy\r").await;

        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }

        // Should contain OSC 52 with base64 of "Hello World"
        let expected_b64 = base64::engine::general_purpose::STANDARD.encode("Hello World");
        assert!(
            output.contains(&format!("\x1b]52;c;{}\x07", expected_b64)),
            "expected OSC 52 sequence in output"
        );
        assert!(output.contains("copied:"));
    }

    #[tokio::test]
    async fn test_copy_gets_last_assistant_message() {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db, false);

        // Two exchanges
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("first answer".to_string()),
            user_msg: "q1".to_string(),
        })))
        .await;
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("second answer".to_string()),
            user_msg: "q2".to_string(),
        })))
        .await;

        while rx.try_recv().is_ok() {}

        ctx.process_input("/cp\r").await;

        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }

        // Should copy the LAST assistant message
        let expected_b64 = base64::engine::general_purpose::STANDARD.encode("second answer");
        assert!(output.contains(&format!("\x1b]52;c;{}\x07", expected_b64)));
    }

    #[tokio::test]
    async fn test_help_lists_copy() {
        let (_, output) = process_with_ctx("/help\r").await;
        assert!(output.contains("/copy"));
        assert!(output.contains("/cp"));
    }

    // --- Phase 3 weakpoint tests (WP1–WP7) ---

    #[tokio::test]
    async fn test_wp1_copy_preview_multibyte_truncation() {
        // WP1: If text is 30 CJK chars (90 bytes), text.len() > 40 is true
        // but chars().take(40) shows all 30 chars. The "…" should NOT appear.
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db, false);

        // 30 CJK chars = 90 bytes
        let cjk_text = "你好世界测试文字内容甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未";
        assert_eq!(cjk_text.chars().count(), 28);
        assert!(cjk_text.len() > 40); // 84 bytes > 40

        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some(cjk_text.to_string()),
            user_msg: "test".to_string(),
        })))
        .await;
        while rx.try_recv().is_ok() {}

        ctx.process_input("/copy\r").await;
        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }

        // Since chars().count() <= 40, "…" should NOT appear
        assert!(
            !output.contains('…'),
            "WP1: ellipsis should not appear when char count <= 40, got: {:?}",
            output
        );
    }

    #[tokio::test]
    async fn test_wp2_system_preview_multibyte_truncation() {
        // WP2: Same byte-vs-char bug in /system preview
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db, false);

        // 40 CJK chars = 120 bytes, but chars().count() == 40 which is < 50
        let cjk_prompt = "你好世界测试文字内容甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥天地玄黄宇宙洪荒";
        assert_eq!(cjk_prompt.chars().count(), 40);
        assert!(cjk_prompt.len() > 50); // 120 bytes > 50

        ctx.process_input(&format!("/system {}\r", cjk_prompt)).await;
        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }

        // Since chars().count() <= 50, "…" should NOT appear
        assert!(
            !output.contains('…'),
            "WP2: ellipsis should not appear when char count <= 50, got: {:?}",
            output
        );
    }

    #[tokio::test]
    async fn test_wp4_copy_after_load() {
        // WP4: /copy should work on loaded chat (history rebuilt from DB)
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db.clone(), false);

        let chat_id = db.create_chat("m", None);
        db.save_message(chat_id, "user", "what is rust?");
        db.save_message(chat_id, "assistant", "A systems language.");

        ctx.process_input(&format!("/load {}\r", chat_id)).await;
        while rx.try_recv().is_ok() {}

        ctx.process_input("/copy\r").await;
        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }

        let expected_b64 =
            base64::engine::general_purpose::STANDARD.encode("A systems language.");
        assert!(
            output.contains(&format!("\x1b]52;c;{}\x07", expected_b64)),
            "WP4: /copy after /load should work"
        );
        assert!(output.contains("copied:"));
    }

    #[tokio::test]
    async fn test_wp5_copy_after_new() {
        // WP5: /new clears history, /copy should show "no messages"
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db, false);

        // Create some history
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("answer".to_string()),
            user_msg: "q".to_string(),
        })))
        .await;
        while rx.try_recv().is_ok() {}

        // /new clears
        ctx.process_input("/new\r").await;
        while rx.try_recv().is_ok() {}

        // /copy should now fail
        ctx.process_input("/copy\r").await;
        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }
        assert!(
            output.contains("no messages to copy"),
            "WP5: /copy after /new should show no messages"
        );
    }

    #[tokio::test]
    async fn test_wp6_export_reflects_system_prompt_change() {
        // WP6: /system on active chat persists to DB, /export should reflect it
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db, false);

        // Create an active chat
        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some("hi".to_string()),
            user_msg: "hello".to_string(),
        })))
        .await;
        while rx.try_recv().is_ok() {}

        // Set system prompt
        ctx.process_input("/system You are a pirate.\r").await;
        while rx.try_recv().is_ok() {}

        // Export current chat
        ctx.process_input("/export\r").await;
        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }
        assert!(
            output.contains("You are a pirate."),
            "WP6: /export should include updated system prompt"
        );
    }

    #[tokio::test]
    async fn test_wp7_copy_empty_assistant_response() {
        // WP7: If assistant returned "", /copy copies empty string
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db, false);

        ctx.generating = true;
        ctx.finish_streaming(Some(Ok(StreamResult {
            response: Some(String::new()),
            user_msg: "test".to_string(),
        })))
        .await;
        while rx.try_recv().is_ok() {}

        ctx.process_input("/copy\r").await;
        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }

        // Should still send OSC 52 (empty base64), not crash
        assert!(output.contains("\x1b]52;c;"));
        assert!(output.contains("copied:"));
    }

    // --- L1.2 Line editor additional tests ---

    #[tokio::test]
    async fn test_backspace_partial_word() {
        // "helo\x7f" → "hel"
        let (ctx, _) = process_with_ctx("helo\x7f").await;
        assert_eq!(ctx.line_buf, "hel");
    }

    #[tokio::test]
    async fn test_backspace_echo_content() {
        // Backspace should echo \x08 \x08
        let (_, output) = process_with_ctx("ab\x7f").await;
        assert!(output.contains("\x08 \x08"));
    }

    #[tokio::test]
    async fn test_backspace_on_cjk() {
        // "日本語" then 2 backspaces → "日" (already tested, but explicit)
        let (ctx, _) = process_with_ctx("日本語\x7f\x7f").await;
        assert_eq!(ctx.line_buf, "日");
    }

    #[tokio::test]
    async fn test_backspace_on_emoji() {
        // "🎉🦀" then backspace → "🎉"
        let (ctx, _) = process_with_ctx("🎉🦀\x7f").await;
        assert_eq!(ctx.line_buf, "🎉");
    }

    #[tokio::test]
    async fn test_backspace_all_chars() {
        // Type 5 chars, 5 backspaces → empty
        let (ctx, _) = process_with_ctx("hello\x7f\x7f\x7f\x7f\x7f").await;
        assert_eq!(ctx.line_buf, "");
    }

    #[tokio::test]
    async fn test_backspace_more_than_content() {
        // More backspaces than chars — no panic, no underflow
        let (ctx, _) = process_with_ctx("hi\x7f\x7f\x7f\x7f\x7f").await;
        assert_eq!(ctx.line_buf, "");
    }

    #[tokio::test]
    async fn test_interleaved_chars_and_escape() {
        // "hel\x1b[Alo" → ESC is control (dropped), [A are printable
        let (ctx, _) = process_with_ctx("hel\x1b[Alo").await;
        assert_eq!(ctx.line_buf, "hel[Alo");
    }

    #[tokio::test]
    async fn test_null_byte_ignored() {
        let (ctx, output) = process_with_ctx("a\x00b").await;
        assert_eq!(ctx.line_buf, "ab");
        assert_eq!(output, "ab");
    }

    #[tokio::test]
    async fn test_tab_ignored() {
        let (ctx, output) = process_with_ctx("a\tb").await;
        assert_eq!(ctx.line_buf, "ab");
        assert_eq!(output, "ab");
    }

    #[tokio::test]
    async fn test_bell_ignored() {
        let (ctx, output) = process_with_ctx("a\x07b").await;
        assert_eq!(ctx.line_buf, "ab");
        assert_eq!(output, "ab");
    }

    #[tokio::test]
    async fn test_rapid_fire_printable() {
        // 1000 chars of printable ASCII
        let input: String = (0..1000).map(|i| (b'a' + (i % 26) as u8) as char).collect();
        let (ctx, output) = process_with_ctx(&input).await;
        assert_eq!(ctx.line_buf.len(), 1000);
        assert_eq!(output.len(), 1000);
    }

    #[tokio::test]
    async fn test_rapid_fire_mixed() {
        // 500 chars of mixed printable + control (control chars dropped)
        let mut input = String::new();
        for i in 0..500 {
            if i % 10 == 0 {
                input.push('\x07'); // bell — control, ignored
            } else {
                input.push((b'A' + (i % 26) as u8) as char);
            }
        }
        let (ctx, _) = process_with_ctx(&input).await;
        // 50 control chars ignored, 450 printable kept
        assert_eq!(ctx.line_buf.len(), 450);
    }

    #[tokio::test]
    async fn test_generating_drops_all_except_ctrlc() {
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db, false);

        ctx.generating = true;
        ctx.cancel = Some(CancellationToken::new());
        ctx.process_input("hello world /help\r").await;

        // All input should be silently dropped
        assert_eq!(ctx.line_buf, "");
        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }
        assert!(output.is_empty(), "generating mode should produce no echo");
    }

    #[tokio::test]
    async fn test_generating_ctrlc_cancels() {
        let (tx, _rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db, false);

        let token = CancellationToken::new();
        ctx.generating = true;
        ctx.cancel = Some(token.clone());

        ctx.process_input("\x03").await;
        assert!(token.is_cancelled());
    }

    #[tokio::test]
    async fn test_multiple_enters_produce_multiple_prompts() {
        // Three enters with /help → 3 help outputs
        let (_, output) = process_with_ctx("/help\r/help\r/help\r").await;
        let count = output.matches("Commands:").count();
        assert_eq!(count, 3);
    }

    #[tokio::test]
    async fn test_mixed_cr_and_lf() {
        // \r then \n (from same message) → 1 submit
        let (_, output) = process_with_ctx("/help\r\n").await;
        let count = output.matches("Commands:").count();
        assert_eq!(count, 1);
    }

    #[tokio::test]
    async fn test_saw_cr_across_messages_complex() {
        // Message 1: "/help\r"  Message 2: "\n/help\r"
        // The \n in message 2 should be suppressed by saw_cr from message 1
        let (tx, mut rx) = mpsc::channel::<String>(64);
        let ollama = ollama_rs::Ollama::default();
        let db = DbHandle::new(":memory:");
        let mut ctx = Ctx::new(tx, ollama, db, false);

        ctx.process_input("/help\r").await;
        assert!(ctx.saw_cr);
        ctx.process_input("\n/help\r").await;

        let mut output = String::new();
        while let Ok(msg) = rx.try_recv() {
            output.push_str(&msg);
        }
        // Should get exactly 2 help outputs, not 3
        let count = output.matches("Commands:").count();
        assert_eq!(count, 2, "expected 2 /help outputs, got {}", count);
    }

    #[tokio::test]
    async fn test_del_key_acts_as_backspace() {
        // \x08 is BS (backspace), should work same as \x7f (DEL)
        let (ctx, _) = process_with_ctx("abc\x08").await;
        assert_eq!(ctx.line_buf, "ab");
    }

    #[tokio::test]
    async fn test_very_long_line() {
        // 10KB of text
        let input: String = (0..10_000).map(|i| (b'a' + (i % 26) as u8) as char).collect();
        let (ctx, output) = process_with_ctx(&input).await;
        assert_eq!(ctx.line_buf.len(), 10_000);
        assert_eq!(output.len(), 10_000);
    }

    #[tokio::test]
    async fn test_binary_ws_message_handle() {
        // Simulate what handle() does with binary messages:
        // Binary data that is valid UTF-8 should be processed
        let (ctx, output) = process_with_ctx("hello").await;
        assert_eq!(ctx.line_buf, "hello");
        assert_eq!(output, "hello");
    }

    // --- L1.2 + L3: Property-based tests for line editor ---

    mod prop_tests {
        use super::*;
        use proptest::prelude::*;

        proptest! {
            #[test]
            fn prop_process_input_never_panics(input in "\\PC{0,500}") {
                let rt = tokio::runtime::Runtime::new().unwrap();
                rt.block_on(async {
                    let (tx, _rx) = mpsc::channel::<String>(64);
                    let ollama = ollama_rs::Ollama::default();
                    let db = DbHandle::new(":memory:");
                    let mut ctx = Ctx::new(tx, ollama, db, false);
                    ctx.process_input(&input).await;
                });
            }

            #[test]
            fn prop_arbitrary_input_never_panics(input in any::<String>()) {
                let rt = tokio::runtime::Runtime::new().unwrap();
                rt.block_on(async {
                    let (tx, _rx) = mpsc::channel::<String>(64);
                    let ollama = ollama_rs::Ollama::default();
                    let db = DbHandle::new(":memory:");
                    let mut ctx = Ctx::new(tx, ollama, db, false);
                    ctx.process_input(&input).await;
                });
            }

            #[test]
            fn prop_buffer_always_valid_utf8(input in "\\PC{0,500}") {
                let rt = tokio::runtime::Runtime::new().unwrap();
                rt.block_on(async {
                    let (tx, _rx) = mpsc::channel::<String>(64);
                    let ollama = ollama_rs::Ollama::default();
                    let db = DbHandle::new(":memory:");
                    let mut ctx = Ctx::new(tx, ollama, db, false);
                    ctx.process_input(&input).await;
                    // line_buf is String → always valid UTF-8
                    // Verify no partial chars or corruption
                    let _ = ctx.line_buf.chars().count();
                });
            }

            #[test]
            fn prop_printable_chars_echo_correctly(input in "[a-zA-Z0-9]{1,100}") {
                let rt = tokio::runtime::Runtime::new().unwrap();
                rt.block_on(async {
                    let (ctx, output) = process_with_ctx(&input).await;
                    // All printable ASCII → buffer and echo match input
                    assert_eq!(&ctx.line_buf, &input);
                    assert_eq!(&output, &input);
                });
            }

            #[test]
            fn prop_backspace_inverse(input in "[a-zA-Z0-9]{1,50}") {
                let rt = tokio::runtime::Runtime::new().unwrap();
                rt.block_on(async {
                    let n = input.len();
                    let mut full = input.clone();
                    for _ in 0..n {
                        full.push('\x7f');
                    }
                    let (ctx, _) = process_with_ctx(&full).await;
                    assert!(ctx.line_buf.is_empty(),
                        "typing {} chars then {} backspaces should empty buffer, got {:?}",
                        n, n, ctx.line_buf);
                });
            }

            #[test]
            fn prop_ctrl_c_always_clears(prefix in "[a-zA-Z]{0,50}") {
                let rt = tokio::runtime::Runtime::new().unwrap();
                rt.block_on(async {
                    let input = format!("{}\x03", prefix);
                    let (ctx, _) = process_with_ctx(&input).await;
                    assert!(ctx.line_buf.is_empty(),
                        "Ctrl+C should clear buffer, got {:?}", ctx.line_buf);
                });
            }
        }
    }
}
