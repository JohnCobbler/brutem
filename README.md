# brutem

Single-binary Rust terminal chat UI for Ollama. One static binary serves a browser-based xterm.js terminal that streams LLM responses token-by-token, backed by SQLite chat persistence.

**Phases complete:** 0 (echo terminal) + 1 (Ollama streaming) + 2 (SQLite persistence) + 3 (full command set + polish).

## Build & Run

```bash
# Standard build
cargo build --release
./target/release/bruterm

# Static musl build (portable, no libc dependency)
rustup target add x86_64-unknown-linux-musl
cargo build --release --target x86_64-unknown-linux-musl
# Verify: file target/x86_64-unknown-linux-musl/release/bruterm → "statically linked"

# Dev run
cargo run
```

Open `http://127.0.0.1:8080` in a browser. Green-on-black xterm.js terminal.

## Configuration (environment variables)

| Variable | Default | Description |
|----------|---------|-------------|
| `BRUTEM_BIND` | `127.0.0.1:8080` | Bind address |
| `BRUTEM_OLLAMA_URL` | `http://localhost:11434` | Ollama URL |
| `BRUTEM_DB` | `./bruterm.db` | SQLite database path |
| `BRUTEM_DEBUG` | (unset) | Set to `1` for hex+text WS traffic dump |

```bash
BRUTEM_BIND=0.0.0.0:9090 BRUTEM_OLLAMA_URL=http://localhost:11434 cargo run
```

## Commands

```
/model [name]    Show or switch Ollama model
/models          List available Ollama models
/new             Start a new chat
/list            List saved chats
/load <id> [n]   Load a previous chat (show last n messages, default 20)
/save            Force-save current chat
/system [text]   Set or show system prompt for this chat
/clear           Clear the screen
/export [id]     Export chat as JSON
/delete <id>     Delete a saved chat
/copy            Copy last AI response to clipboard (OSC 52, localhost only)
/help            Show this help

Ctrl+C           Cancel in-progress generation
```

Plain text (anything not starting with `/`) is sent to Ollama as a chat message.

## Testing

```bash
cargo test          # 111 tests, must stay at 0 warnings
```

## Architecture

Single binary embeds all static assets (xterm.js, CSS, HTML) via `rust-embed`. No CDN, no Node, no Python. Air-gapped friendly.

| File | Purpose |
|------|---------|
| `src/main.rs` | Axum router, shared state, static asset serving |
| `src/session.rs` | Per-connection WebSocket session, line editing, `Ctx` struct |
| `src/commands.rs` | Stateless command parser, returns `Command` enum |
| `src/ollama.rs` | Thin wrapper: `chat_stream()` returns a token stream |
| `src/db.rs` | `DbHandle` wraps `Arc<Mutex<rusqlite::Connection>>` — sync, Clone+Send+Sync |
| `src/lib.rs` | Module declarations |
| `assets/` | Vendored xterm.js + index.html (embedded at compile time) |

See `CLAUDE.md` for architecture rules and hard-won lessons. See `plans/PLAN.md` for the full implementation plan.

---

*Built with Rust (Axum, Tokio, rusqlite, ollama-rs, rust-embed).*
