use crate::chromosome::Chromosome;
use crate::fitness::{OperationTiming, SessionResult};
use crate::gene::Gene;
use crate::invariants::{InvariantChecker, Violation};
use crate::observer::Observer;
use crate::reset::{self, Config};
use futures_util::{SinkExt, StreamExt};
use std::collections::HashSet;
use std::time::{Duration, Instant};
use tokio::net::TcpStream;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

/// Default timeout for reading responses after commands.
const CMD_TIMEOUT: Duration = Duration::from_secs(5);
/// Timeout for reading responses after chat input (may involve Ollama).
const CHAT_TIMEOUT: Duration = Duration::from_secs(30);
/// Timeout for initial connection.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

type WsStream = WebSocketStream<MaybeTlsStream<TcpStream>>;

/// Execute a chromosome against a live brutem instance and return the session result.
pub async fn run_session(
    chromosome: &Chromosome,
    config: &Config,
    invariant_checker: &InvariantChecker,
) -> SessionResult {
    let mut result = SessionResult::empty();
    let mut observer = Observer::new();
    let mut violations: Vec<Violation> = Vec::new();
    let mut operations: Vec<OperationTiming> = Vec::new();
    let mut unique_error_types: HashSet<String> = HashSet::new();
    let mut states_visited: HashSet<u64> = HashSet::new();
    let mut transitions = 0usize;
    let mut chaos_events = 0usize;
    let mut successful_recoveries = 0usize;

    // Connect to brutem
    let mut ws: Option<WsStream> = match connect_ws(&config.ws_url()).await {
        Ok(stream) => {
            observer.mark_connected();
            Some(stream)
        }
        Err(e) => {
            eprintln!("[edd] Failed to connect: {}", e);
            result.violations.push(Violation {
                invariant_id: "CONN".to_string(),
                description: format!("Failed initial WS connection: {}", e),
                signature: format!("CONN:initial:{}", e),
            });
            return result;
        }
    };

    // Read welcome banner
    if let Some(ref mut stream) = ws {
        let welcome = read_until_quiet(stream, Duration::from_secs(3)).await;
        observer.observe(&welcome);
        record_state(&mut states_visited, &observer);
    }

    // Execute each gene
    let mut server_child: Option<tokio::process::Child> = None;
    let mut ollama_blocked = false;

    for (idx, gene) in chromosome.genes.iter().enumerate() {
        let start = Instant::now();
        let prev_state = observer.state.fingerprint();

        match gene {
            Gene::TypeLine(text) => {
                if let Some(ref mut stream) = ws {
                    // Send each char then \r for enter
                    let payload = format!("{}\r", text);
                    if let Err(e) = stream.send(Message::Text(payload)).await {
                        eprintln!("[edd] Send error at gene {}: {}", idx, e);
                        ws = None;
                        observer.mark_disconnected();
                    } else {
                        // Wait for response
                        let response_timeout = if text.starts_with('/') {
                            CMD_TIMEOUT
                        } else {
                            CHAT_TIMEOUT
                        };
                        let output = read_until_quiet(stream, response_timeout).await;
                        observer.observe(&output);
                    }
                }
            }

            Gene::TypeCommand(cmd) => {
                if let Some(ref mut stream) = ws {
                    let payload = format!("{}\r", cmd);
                    if let Err(e) = stream.send(Message::Text(payload)).await {
                        eprintln!("[edd] Send error at gene {}: {}", idx, e);
                        ws = None;
                        observer.mark_disconnected();
                    } else {
                        let output = read_until_quiet(stream, CMD_TIMEOUT).await;
                        observer.observe(&output);
                    }
                }
            }

            Gene::PasteBlob(blob) => {
                if let Some(ref mut stream) = ws {
                    // Try to send as binary, fall back to text
                    let send_result = if blob.iter().all(|b| *b < 128) {
                        let text = String::from_utf8_lossy(blob).into_owned();
                        stream.send(Message::Text(text)).await
                    } else {
                        stream.send(Message::Binary(blob.clone())).await
                    };

                    match send_result {
                        Ok(()) => {
                            let output = read_until_quiet(stream, CMD_TIMEOUT).await;
                            observer.observe(&output);
                        }
                        Err(e) => {
                            eprintln!("[edd] Blob send error at gene {}: {}", idx, e);
                            ws = None;
                            observer.mark_disconnected();
                        }
                    }
                }
            }

            Gene::ControlChar(ch) => {
                if let Some(ref mut stream) = ws {
                    let payload = String::from(*ch as char);
                    if let Err(e) = stream.send(Message::Text(payload)).await {
                        eprintln!("[edd] Control char send error: {}", e);
                        ws = None;
                        observer.mark_disconnected();
                    } else {
                        let output = read_until_quiet(stream, Duration::from_secs(1)).await;
                        observer.observe(&output);
                    }
                }
            }

            Gene::EscapeSequence(seq) => {
                if let Some(ref mut stream) = ws {
                    let payload = String::from_utf8_lossy(seq).into_owned();
                    if let Err(e) = stream.send(Message::Text(payload)).await {
                        eprintln!("[edd] Escape seq send error: {}", e);
                        ws = None;
                        observer.mark_disconnected();
                    } else {
                        let output = read_until_quiet(stream, Duration::from_secs(1)).await;
                        observer.observe(&output);
                    }
                }
            }

            Gene::Wait(duration) => {
                tokio::time::sleep(*duration).await;
            }

            Gene::Disconnect => {
                if let Some(mut stream) = ws.take() {
                    let _ = stream.close(None).await;
                    observer.mark_disconnected();
                }
            }

            Gene::Reconnect => {
                if ws.is_none() && observer.state.server_alive {
                    match connect_ws(&config.ws_url()).await {
                        Ok(stream) => {
                            ws = Some(stream);
                            observer.mark_connected();
                            // Read welcome banner on reconnect
                            if let Some(ref mut s) = ws {
                                let welcome =
                                    read_until_quiet(s, Duration::from_secs(3)).await;
                                observer.observe(&welcome);
                            }
                            successful_recoveries += 1;
                        }
                        Err(e) => {
                            eprintln!("[edd] Reconnect failed: {}", e);
                            unique_error_types.insert("reconnect_failed".to_string());
                        }
                    }
                }
            }

            Gene::KillServer => {
                chaos_events += 1;
                // Kill the server via the process handle if we have it,
                // or try to find the process
                if let Some(ref child) = server_child {
                    let _ = reset::kill_brutem(child);
                }
                observer.mark_server_killed();
                if let Some(mut stream) = ws.take() {
                    let _ = stream.close(None).await;
                }
            }

            Gene::RestartServer => {
                chaos_events += 1;
                match reset::start_brutem(config).await {
                    Ok(child) => {
                        // Wait for readiness
                        match reset::wait_for_ready(config, Duration::from_secs(10)).await {
                            Ok(()) => {
                                server_child = Some(child);
                                observer.mark_server_restarted();
                                successful_recoveries += 1;
                            }
                            Err(e) => {
                                eprintln!("[edd] Server restart wait failed: {}", e);
                                unique_error_types.insert("restart_wait_failed".to_string());
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("[edd] Server restart failed: {}", e);
                        unique_error_types.insert("restart_failed".to_string());
                    }
                }
            }

            Gene::BlockOllama => {
                chaos_events += 1;
                ollama_blocked = true;
                // We can't actually block network in a portable way without root.
                // Instead, we note the state. The test is still useful because
                // if Ollama is unreachable (e.g., not running), brutem should handle it.
                eprintln!("[edd] BlockOllama: noted (simulated)");
            }

            Gene::UnblockOllama => {
                if ollama_blocked {
                    ollama_blocked = false;
                    successful_recoveries += 1;
                    eprintln!("[edd] UnblockOllama: noted (simulated)");
                }
            }

            Gene::FillDisk => {
                chaos_events += 1;
                let fill_path = format!("{}/edd_fill_disk.tmp", config.work_dir);
                // Create a moderately large file to simulate pressure
                // (not actually filling the disk, just creating a big file)
                match std::fs::write(&fill_path, vec![0u8; 10 * 1024 * 1024]) {
                    Ok(()) => {
                        eprintln!("[edd] FillDisk: created 10MB temp file");
                    }
                    Err(e) => {
                        eprintln!("[edd] FillDisk failed: {}", e);
                    }
                }
            }

            Gene::FreeDisk => {
                let fill_path = format!("{}/edd_fill_disk.tmp", config.work_dir);
                if std::fs::remove_file(&fill_path).is_ok() {
                    successful_recoveries += 1;
                    eprintln!("[edd] FreeDisk: removed temp file");
                }
            }
        }

        // Record timing
        let elapsed = start.elapsed();
        operations.push(OperationTiming {
            gene_index: idx,
            gene_label: gene.label().to_string(),
            duration_ms: elapsed.as_millis() as u64,
        });

        // Record state transition
        let new_state = observer.state.fingerprint();
        if new_state != prev_state {
            transitions += 1;
        }
        record_state(&mut states_visited, &observer);

        // Check invariants periodically (every 5 genes or at end)
        if idx % 5 == 0 || idx == chromosome.genes.len() - 1 {
            let new_violations =
                invariant_checker.check_all(observer.all_output(), &observer.state);
            for v in new_violations {
                if !violations.iter().any(|existing| existing.signature == v.signature) {
                    violations.push(v);
                }
            }
        }

        // Collect error types from observer
        for err in &observer.state.error_messages {
            unique_error_types.insert(categorize_error(err));
        }
    }

    // Final invariant check
    let final_violations =
        invariant_checker.check_all(observer.all_output(), &observer.state);
    for v in final_violations {
        if !violations.iter().any(|existing| existing.signature == v.signature) {
            violations.push(v);
        }
    }

    // Clean up: close WS if still open
    if let Some(mut stream) = ws.take() {
        let _ = stream.close(None).await;
    }

    // Clean up: kill any server we started
    if let Some(ref child) = server_child {
        let _ = reset::kill_brutem(child);
    }

    // Clean up temp files
    reset::cleanup_work_dir(config);

    // Build result
    result.unique_states = states_visited.len();
    result.violations = violations;
    result.unique_error_types = unique_error_types;
    result.transitions_exercised = transitions;
    result.operations = operations;
    result.chaos_events = chaos_events;
    result.successful_recoveries = successful_recoveries;
    result.ws_connected = observer.state.ws_connected;
    result.last_output = observer.state.last_command.clone().unwrap_or_default();
    result.all_output = observer.all_output().to_string();
    result.states_visited = states_visited;

    result
}

/// Connect to the brutem WebSocket endpoint.
async fn connect_ws(url: &str) -> Result<WsStream, String> {
    let result = timeout(CONNECT_TIMEOUT, tokio_tungstenite::connect_async(url)).await;

    match result {
        Ok(Ok((stream, _response))) => Ok(stream),
        Ok(Err(e)) => Err(format!("WebSocket connection failed: {}", e)),
        Err(_) => Err("WebSocket connection timed out".to_string()),
    }
}

/// Read from WebSocket until no more data arrives within the timeout.
/// This is a "quiet detector" -- it keeps reading until the server
/// stops sending for `quiet_timeout`.
async fn read_until_quiet(ws: &mut WsStream, quiet_timeout: Duration) -> String {
    let mut output = String::new();
    let read_timeout = Duration::from_millis(quiet_timeout.as_millis().min(500) as u64);

    loop {
        match timeout(read_timeout, ws.next()).await {
            Ok(Some(Ok(msg))) => match msg {
                Message::Text(text) => {
                    output.push_str(&text);
                }
                Message::Binary(data) => {
                    output.push_str(&String::from_utf8_lossy(&data));
                }
                Message::Close(_) => break,
                _ => {}
            },
            Ok(Some(Err(e))) => {
                eprintln!("[edd] WS read error: {}", e);
                break;
            }
            Ok(None) => {
                // Stream ended
                break;
            }
            Err(_) => {
                // Timeout - no more data coming
                break;
            }
        }
    }

    output
}

/// Record the current state fingerprint.
fn record_state(states: &mut HashSet<u64>, observer: &Observer) {
    states.insert(observer.state.fingerprint());
}

/// Categorize an error message into a type string for diversity tracking.
fn categorize_error(error: &str) -> String {
    let lower = error.to_lowercase();
    if lower.contains("connection") || lower.contains("connect") {
        "connection_error".to_string()
    } else if lower.contains("not found") {
        "not_found".to_string()
    } else if lower.contains("unknown command") {
        "unknown_command".to_string()
    } else if lower.contains("usage") {
        "usage_error".to_string()
    } else if lower.contains("no saved") || lower.contains("no chat") {
        "no_data".to_string()
    } else if lower.contains("failed") {
        "operation_failed".to_string()
    } else if lower.contains("error") {
        "generic_error".to_string()
    } else {
        "other".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_categorize_error() {
        assert_eq!(
            categorize_error("[error: connection refused]"),
            "connection_error"
        );
        assert_eq!(
            categorize_error("[Chat 999 not found]"),
            "not_found"
        );
        assert_eq!(
            categorize_error("[unknown command: /foo]"),
            "unknown_command"
        );
        assert_eq!(
            categorize_error("[usage: /load <id>]"),
            "usage_error"
        );
        assert_eq!(
            categorize_error("[No saved chats]"),
            "no_data"
        );
        assert_eq!(
            categorize_error("[Failed to export]"),
            "operation_failed"
        );
        assert_eq!(
            categorize_error("[some generic error occurred]"),
            "generic_error"
        );
        assert_eq!(categorize_error("something weird"), "other");
    }

    #[test]
    fn test_session_result_empty() {
        let result = SessionResult::empty();
        assert_eq!(result.unique_states, 0);
        assert!(result.violations.is_empty());
        assert!(!result.ws_connected);
    }
}
