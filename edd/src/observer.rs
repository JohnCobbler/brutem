use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// Observed session state inferred from WebSocket output.
///
/// The observer parses the raw terminal output from brutem
/// and tracks the logical state of the session.
#[derive(Clone, Debug)]
pub struct ObservedState {
    /// Whether the prompt ("brutem>") is currently visible/expected.
    pub prompt_visible: bool,
    /// Whether the session appears to be in generating mode.
    pub generating: bool,
    /// Error messages seen in the output.
    pub error_messages: Vec<String>,
    /// The last command that was dispatched.
    pub last_command: Option<String>,
    /// Whether the WebSocket is currently connected.
    pub ws_connected: bool,
    /// Whether the server process is believed to be alive.
    pub server_alive: bool,
}

impl Default for ObservedState {
    fn default() -> Self {
        Self {
            prompt_visible: false,
            generating: false,
            error_messages: Vec::new(),
            last_command: None,
            ws_connected: false,
            server_alive: true,
        }
    }
}

impl ObservedState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Compute a hash fingerprint of the current state for state-space tracking.
    pub fn fingerprint(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.prompt_visible.hash(&mut hasher);
        self.generating.hash(&mut hasher);
        self.ws_connected.hash(&mut hasher);
        self.server_alive.hash(&mut hasher);
        self.error_messages.len().hash(&mut hasher);
        if let Some(ref cmd) = self.last_command {
            cmd.hash(&mut hasher);
        }
        hasher.finish()
    }
}

/// Observer that tracks session state by analyzing WebSocket output.
pub struct Observer {
    /// Current observed state.
    pub state: ObservedState,
    /// Buffer of all output seen so far.
    output_buffer: String,
    /// Known error patterns.
    error_patterns: Vec<&'static str>,
}

impl Observer {
    pub fn new() -> Self {
        Self {
            state: ObservedState::new(),
            output_buffer: String::new(),
            error_patterns: vec![
                "[error",
                "[err:",
                "connection refused",
                "Connection refused",
                "not found",
                "No saved chats",
                "No chat loaded",
                "unknown command",
                "usage:",
                "Failed",
                "failed",
            ],
        }
    }

    /// Process new WebSocket output and update observed state.
    pub fn observe(&mut self, output: &str) {
        self.output_buffer.push_str(output);

        // Check for prompt
        // The brutem prompt is: \x1b[1;32mbrutem>\x1b[0m
        // After ANSI stripping, it's "brutem> "
        if output.contains("brutem>") {
            self.state.prompt_visible = true;
            self.state.generating = false;
        }

        // Detect start of generation (user submitted text, waiting for response)
        // When generating, the prompt disappears and assistant output streams in
        if self.state.prompt_visible && !output.contains("brutem>") && !output.is_empty() {
            // If we see text that isn't a prompt and isn't a command response,
            // it might be streaming output
            let stripped = strip_ansi(output);
            if !stripped.trim().is_empty()
                && !stripped.contains("Commands:")
                && !stripped.contains("[")
                && stripped.len() > 5
            {
                // Possibly generating
                self.state.generating = true;
                self.state.prompt_visible = false;
            }
        }

        // Detect command dispatches
        if output.contains("brutem>") {
            // Look for command text before the next prompt
            let stripped = strip_ansi(output);
            for line in stripped.lines() {
                let trimmed = line.trim();
                if trimmed.starts_with('/') {
                    self.state.last_command = Some(trimmed.to_string());
                }
            }
        }

        // Detect error messages
        let stripped = strip_ansi(output);
        for pattern in &self.error_patterns {
            if stripped.contains(pattern) {
                // Extract the line containing the error
                for line in stripped.lines() {
                    if line.contains(pattern) {
                        let error_msg = line.trim().to_string();
                        if !self.state.error_messages.contains(&error_msg) {
                            self.state.error_messages.push(error_msg);
                        }
                    }
                }
            }
        }

        // Detect welcome banner (session start)
        if output.contains("BRUTEM") || output.contains("Brutalist Terminal") {
            self.state.prompt_visible = true;
            self.state.generating = false;
            self.state.ws_connected = true;
        }

        // Detect Ctrl+C cancellation
        if output.contains("[cancelled]") || output.contains("[Cancelled]") {
            self.state.generating = false;
            self.state.prompt_visible = true;
        }
    }

    /// Mark the WebSocket as connected.
    pub fn mark_connected(&mut self) {
        self.state.ws_connected = true;
    }

    /// Mark the WebSocket as disconnected.
    pub fn mark_disconnected(&mut self) {
        self.state.ws_connected = false;
        self.state.prompt_visible = false;
    }

    /// Mark the server as killed.
    pub fn mark_server_killed(&mut self) {
        self.state.server_alive = false;
        self.state.ws_connected = false;
        self.state.prompt_visible = false;
    }

    /// Mark the server as restarted.
    pub fn mark_server_restarted(&mut self) {
        self.state.server_alive = true;
    }

    /// Get all accumulated output.
    pub fn all_output(&self) -> &str {
        &self.output_buffer
    }

    /// Get the total number of unique error types seen.
    pub fn unique_error_count(&self) -> usize {
        self.state.error_messages.len()
    }

    /// Reset the observer for a new session.
    pub fn reset(&mut self) {
        self.state = ObservedState::new();
        self.output_buffer.clear();
    }
}

impl Default for Observer {
    fn default() -> Self {
        Self::new()
    }
}

/// Strip ANSI escape sequences from text for analysis.
fn strip_ansi(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            // Skip the escape sequence
            if let Some(&next) = chars.peek() {
                if next == '[' {
                    chars.next(); // consume '['
                    // Read until we find a letter (terminator)
                    while let Some(&c) = chars.peek() {
                        chars.next();
                        if c.is_ascii_alphabetic() || c == '~' {
                            break;
                        }
                    }
                } else if next == ']' {
                    // OSC sequence: skip until ST (\x1b\\ or \x07)
                    chars.next(); // consume ']'
                    while let Some(c) = chars.next() {
                        if c == '\x07' {
                            break;
                        }
                        if c == '\x1b' {
                            if let Some(&'\\') = chars.peek() {
                                chars.next();
                                break;
                            }
                        }
                    }
                } else {
                    // Other escape: skip one more char
                    chars.next();
                }
            }
        } else {
            result.push(ch);
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_strip_ansi() {
        let input = "\x1b[1;32mbrutem>\x1b[0m hello";
        let stripped = strip_ansi(input);
        assert_eq!(stripped, "brutem> hello");
    }

    #[test]
    fn test_strip_ansi_osc() {
        let input = "\x1b]52;c;aGVsbG8=\x07rest";
        let stripped = strip_ansi(input);
        assert_eq!(stripped, "rest");
    }

    #[test]
    fn test_strip_ansi_no_sequences() {
        let input = "plain text";
        let stripped = strip_ansi(input);
        assert_eq!(stripped, "plain text");
    }

    #[test]
    fn test_observer_detects_prompt() {
        let mut obs = Observer::new();
        obs.observe("\x1b[1;32mbrutem>\x1b[0m ");
        assert!(obs.state.prompt_visible);
        assert!(!obs.state.generating);
    }

    #[test]
    fn test_observer_detects_welcome() {
        let mut obs = Observer::new();
        obs.observe("Brutalist Terminal + Ollama | v0.1.0");
        assert!(obs.state.ws_connected);
        assert!(obs.state.prompt_visible);
    }

    #[test]
    fn test_observer_detects_errors() {
        let mut obs = Observer::new();
        obs.observe("[error: connection refused]\r\n");
        assert!(!obs.state.error_messages.is_empty());
    }

    #[test]
    fn test_observer_fingerprint_changes() {
        let mut obs = Observer::new();
        let fp1 = obs.state.fingerprint();

        obs.observe("\x1b[1;32mbrutem>\x1b[0m ");
        let fp2 = obs.state.fingerprint();

        assert_ne!(fp1, fp2, "fingerprint should change when state changes");
    }

    #[test]
    fn test_observer_mark_disconnected() {
        let mut obs = Observer::new();
        obs.observe("brutem> ");
        assert!(obs.state.prompt_visible);

        obs.mark_disconnected();
        assert!(!obs.state.ws_connected);
        assert!(!obs.state.prompt_visible);
    }

    #[test]
    fn test_observer_mark_server_killed() {
        let mut obs = Observer::new();
        obs.mark_connected();
        obs.mark_server_killed();
        assert!(!obs.state.server_alive);
        assert!(!obs.state.ws_connected);
    }

    #[test]
    fn test_observer_reset() {
        let mut obs = Observer::new();
        obs.observe("brutem> some text");
        obs.state.error_messages.push("test".into());
        assert!(!obs.all_output().is_empty());

        obs.reset();
        assert!(obs.all_output().is_empty());
        assert!(obs.state.error_messages.is_empty());
        assert!(!obs.state.prompt_visible);
    }

    #[test]
    fn test_observer_dedup_errors() {
        let mut obs = Observer::new();
        obs.observe("[error: connection refused]\r\n");
        obs.observe("[error: connection refused]\r\n");
        assert_eq!(obs.state.error_messages.len(), 1);
    }

    #[test]
    fn test_observer_cancellation_detection() {
        let mut obs = Observer::new();
        obs.state.generating = true;
        obs.observe("[cancelled]\r\nbrutem> ");
        assert!(!obs.state.generating);
        assert!(obs.state.prompt_visible);
    }

    #[test]
    fn test_default_state() {
        let state = ObservedState::default();
        assert!(!state.prompt_visible);
        assert!(!state.generating);
        assert!(state.error_messages.is_empty());
        assert!(state.last_command.is_none());
        assert!(!state.ws_connected);
        assert!(state.server_alive);
    }
}
