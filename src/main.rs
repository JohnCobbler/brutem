use axum::{
    Router,
    extract::{Path, State, WebSocketUpgrade},
    http::{header, StatusCode},
    response::{Html, IntoResponse},
    routing::get,
};
use rust_embed::Embed;
use std::env;

use bruterm::db::DbHandle;

#[derive(Embed)]
#[folder = "assets/"]
struct Assets;

#[derive(Clone)]
struct AppState {
    db: DbHandle,
    ollama: ollama_rs::Ollama,
    debug: bool,
}

#[tokio::main]
async fn main() {
    let bind = env::var("BRUTEM_BIND").unwrap_or_else(|_| "127.0.0.1:8080".into());
    let debug = env::var("BRUTEM_DEBUG").map(|v| v == "1").unwrap_or(false);

    let ollama_url = env::var("BRUTEM_OLLAMA_URL")
        .unwrap_or_else(|_| "http://localhost:11434".into());
    let ollama = ollama_rs::Ollama::try_new(&ollama_url).unwrap_or_else(|e| {
        eprintln!("Warning: invalid BRUTEM_OLLAMA_URL '{}': {}, using default", ollama_url, e);
        ollama_rs::Ollama::default()
    });

    let state = AppState {
        db: DbHandle::new("bruterm.db"),
        ollama,
        debug,
    };

    let app = Router::new()
        .route("/", get(root_handler))
        .route("/assets/*path", get(asset_handler))
        .route("/ws", get(ws_handler))
        .with_state(state);

    eprintln!("Brutem listening on http://{}", bind);
    let listener = tokio::net::TcpListener::bind(&bind).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

async fn root_handler() -> impl IntoResponse {
    match Assets::get("index.html") {
        Some(content) => Html(content.data.to_vec()).into_response(),
        None => (StatusCode::INTERNAL_SERVER_ERROR, "index.html not found").into_response(),
    }
}

async fn asset_handler(Path(path): Path<String>) -> impl IntoResponse {
    match Assets::get(&path) {
        Some(content) => {
            let mime = mime_guess::from_path(&path).first_or_octet_stream();
            (
                [(header::CONTENT_TYPE, mime.as_ref().to_string())],
                content.data.to_vec(),
            )
                .into_response()
        }
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
) -> impl IntoResponse {
    ws.max_message_size(256 * 1024)
        .on_upgrade(move |socket| async move {
            bruterm::session::handle(socket, state.db, state.ollama, state.debug).await;
        })
}
