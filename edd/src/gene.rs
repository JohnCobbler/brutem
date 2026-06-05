use rand::distributions::Distribution;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// A single action gene in the evolutionary test sequence.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Gene {
    /// Type a line of text followed by Enter (\r).
    TypeLine(String),
    /// Type a slash command followed by Enter (\r).
    TypeCommand(String),
    /// Paste a raw byte blob into the WS connection.
    PasteBlob(Vec<u8>),
    /// Send a single control character (0x00-0x1F).
    ControlChar(u8),
    /// Send an escape sequence.
    EscapeSequence(Vec<u8>),
    /// Wait for a duration before the next action.
    Wait(Duration),
    /// Disconnect the WebSocket.
    Disconnect,
    /// Reconnect the WebSocket after a disconnect.
    Reconnect,
    /// Kill the brutem server process (SIGKILL).
    KillServer,
    /// Restart the brutem server process.
    RestartServer,
    /// Block access to Ollama (e.g., iptables or proxy).
    BlockOllama,
    /// Unblock access to Ollama.
    UnblockOllama,
    /// Simulate disk full (create large temp file in working dir).
    FillDisk,
    /// Free disk (remove the temp file).
    FreeDisk,
}

/// All known slash commands and their argument generators.
const COMMANDS: &[&str] = &[
    "/help",
    "/model",
    "/models",
    "/new",
    "/list",
    "/load",
    "/save",
    "/system",
    "/clear",
    "/export",
    "/delete",
    "/copy",
    "/cp",
];

impl Gene {
    /// Generate a random gene with the specified distribution.
    ///
    /// Distribution (approximate):
    /// - 70% TypeLine
    /// - 15% TypeCommand
    /// - 5% ControlChar
    /// - 3% Wait
    /// - 2% Disconnect (always paired with Reconnect via chromosome builder)
    /// - 3% PasteBlob
    /// - 2% Chaos genes (KillServer, RestartServer, BlockOllama, UnblockOllama,
    ///   FillDisk, FreeDisk) -- only if chaos_enabled, otherwise TypeLine
    pub fn random<R: Rng>(rng: &mut R, chaos_enabled: bool) -> Self {
        let roll: f64 = rng.gen();

        if roll < 0.70 {
            Gene::TypeLine(random_text(rng, 1, 200))
        } else if roll < 0.85 {
            Gene::TypeCommand(random_command(rng))
        } else if roll < 0.90 {
            Gene::ControlChar(random_control_char(rng))
        } else if roll < 0.93 {
            Gene::Wait(random_wait(rng))
        } else if roll < 0.95 {
            Gene::Disconnect
        } else if roll < 0.98 {
            Gene::PasteBlob(random_blob(rng))
        } else {
            // 2% chaos
            if chaos_enabled {
                random_chaos_gene(rng)
            } else {
                Gene::TypeLine(random_text(rng, 1, 200))
            }
        }
    }

    /// Return a short label for this gene type (for metrics/display).
    pub fn label(&self) -> &'static str {
        match self {
            Gene::TypeLine(_) => "type_line",
            Gene::TypeCommand(_) => "type_command",
            Gene::PasteBlob(_) => "paste_blob",
            Gene::ControlChar(_) => "control_char",
            Gene::EscapeSequence(_) => "escape_seq",
            Gene::Wait(_) => "wait",
            Gene::Disconnect => "disconnect",
            Gene::Reconnect => "reconnect",
            Gene::KillServer => "kill_server",
            Gene::RestartServer => "restart_server",
            Gene::BlockOllama => "block_ollama",
            Gene::UnblockOllama => "unblock_ollama",
            Gene::FillDisk => "fill_disk",
            Gene::FreeDisk => "free_disk",
        }
    }
}

/// Generate random text with a mix of ASCII and Unicode characters.
fn random_text<R: Rng>(rng: &mut R, min_len: usize, max_len: usize) -> String {
    let len = rng.gen_range(min_len..=max_len);
    let mut s = String::with_capacity(len);
    for _ in 0..len {
        let roll: f64 = rng.gen();
        if roll < 0.80 {
            // ASCII printable
            s.push(rng.gen_range(0x20u8..=0x7E) as char);
        } else if roll < 0.90 {
            // Common Unicode (CJK)
            let cp = rng.gen_range(0x4E00u32..=0x9FFF);
            if let Some(ch) = char::from_u32(cp) {
                s.push(ch);
            } else {
                s.push('?');
            }
        } else if roll < 0.95 {
            // Emoji range
            let emojis = ['🦀', '🎉', '💻', '🔥', '🌍', '🐛', '⚡', '🧪', '📦', '🏴'];
            s.push(emojis[rng.gen_range(0..emojis.len())]);
        } else {
            // Latin extended / accented
            let cp = rng.gen_range(0xC0u32..=0xFF);
            if let Some(ch) = char::from_u32(cp) {
                s.push(ch);
            } else {
                s.push('a');
            }
        }
    }
    s
}

/// Generate a random slash command with valid or invalid arguments.
fn random_command<R: Rng>(rng: &mut R) -> String {
    let cmd = COMMANDS[rng.gen_range(0..COMMANDS.len())];

    match cmd {
        "/model" => {
            if rng.gen_bool(0.5) {
                "/model".to_string()
            } else {
                let long_model = "a".repeat(500);
                let models = [
                    "llama3.2:latest",
                    "phi3",
                    "mistral",
                    "nonexistent-model",
                    "",
                    long_model.as_str(),
                ];
                let model = models[rng.gen_range(0..models.len())];
                if model.is_empty() {
                    "/model".to_string()
                } else {
                    format!("/model {}", model)
                }
            }
        }
        "/load" => {
            let roll: f64 = rng.gen();
            if roll < 0.3 {
                // Valid ID
                format!("/load {}", rng.gen_range(1..100))
            } else if roll < 0.5 {
                // Invalid ID
                format!("/load {}", random_text(rng, 1, 10))
            } else if roll < 0.7 {
                // No arg
                "/load".to_string()
            } else if roll < 0.85 {
                // Zero/negative
                format!("/load {}", rng.gen_range(-10..=0))
            } else {
                // Huge number
                format!("/load {}", i64::MAX)
            }
        }
        "/delete" => {
            let roll: f64 = rng.gen();
            if roll < 0.3 {
                format!("/delete {}", rng.gen_range(1..100))
            } else if roll < 0.5 {
                format!("/delete {}", random_text(rng, 1, 5))
            } else if roll < 0.7 {
                "/delete".to_string()
            } else {
                format!("/delete {}", rng.gen_range(-10..=0))
            }
        }
        "/export" => {
            let roll: f64 = rng.gen();
            if roll < 0.4 {
                "/export".to_string()
            } else if roll < 0.7 {
                format!("/export {}", rng.gen_range(1..100))
            } else {
                format!("/export {}", random_text(rng, 1, 5))
            }
        }
        "/system" => {
            if rng.gen_bool(0.3) {
                "/system".to_string()
            } else {
                format!("/system {}", random_text(rng, 1, 100))
            }
        }
        _ => cmd.to_string(),
    }
}

/// Generate a random control character, weighted 70% toward Ctrl+C (0x03).
fn random_control_char<R: Rng>(rng: &mut R) -> u8 {
    if rng.gen_bool(0.70) {
        0x03 // Ctrl+C
    } else {
        rng.gen_range(0x00..=0x1F)
    }
}

/// Generate a log-uniform wait duration between 10ms and 5s.
fn random_wait<R: Rng>(rng: &mut R) -> Duration {
    let log_min = (10.0f64).ln();
    let log_max = (5000.0f64).ln();
    let uniform = rand::distributions::Uniform::new(log_min, log_max);
    let ms = uniform.sample(rng).exp();
    Duration::from_millis(ms as u64)
}

/// Generate a random byte blob of 1-10000 bytes.
fn random_blob<R: Rng>(rng: &mut R) -> Vec<u8> {
    let len = rng.gen_range(1..=10000);
    let mut blob = vec![0u8; len];
    rng.fill(&mut blob[..]);
    blob
}

/// Generate a random chaos gene.
fn random_chaos_gene<R: Rng>(rng: &mut R) -> Gene {
    match rng.gen_range(0..6) {
        0 => Gene::KillServer,
        1 => Gene::RestartServer,
        2 => Gene::BlockOllama,
        3 => Gene::UnblockOllama,
        4 => Gene::FillDisk,
        _ => Gene::FreeDisk,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn test_random_gene_no_chaos() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        for _ in 0..1000 {
            let gene = Gene::random(&mut rng, false);
            // No chaos genes should appear
            match gene {
                Gene::KillServer
                | Gene::RestartServer
                | Gene::BlockOllama
                | Gene::UnblockOllama
                | Gene::FillDisk
                | Gene::FreeDisk => panic!("chaos gene appeared without chaos_enabled"),
                _ => {}
            }
        }
    }

    #[test]
    fn test_random_gene_with_chaos() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let mut saw_chaos = false;
        for _ in 0..10000 {
            let gene = Gene::random(&mut rng, true);
            match gene {
                Gene::KillServer
                | Gene::RestartServer
                | Gene::BlockOllama
                | Gene::UnblockOllama
                | Gene::FillDisk
                | Gene::FreeDisk => {
                    saw_chaos = true;
                }
                _ => {}
            }
        }
        assert!(saw_chaos, "expected at least one chaos gene in 10000 samples");
    }

    #[test]
    fn test_random_text_length() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(99);
        for _ in 0..100 {
            let text = random_text(&mut rng, 5, 50);
            assert!(text.len() >= 5);
        }
    }

    #[test]
    fn test_label_coverage() {
        let genes = vec![
            Gene::TypeLine("x".into()),
            Gene::TypeCommand("/help".into()),
            Gene::PasteBlob(vec![0]),
            Gene::ControlChar(3),
            Gene::EscapeSequence(vec![0x1b]),
            Gene::Wait(Duration::from_millis(10)),
            Gene::Disconnect,
            Gene::Reconnect,
            Gene::KillServer,
            Gene::RestartServer,
            Gene::BlockOllama,
            Gene::UnblockOllama,
            Gene::FillDisk,
            Gene::FreeDisk,
        ];
        for g in &genes {
            assert!(!g.label().is_empty());
        }
    }

    #[test]
    fn test_serialization_roundtrip() {
        let gene = Gene::TypeLine("hello world".to_string());
        let json = serde_json::to_string(&gene).unwrap();
        let back: Gene = serde_json::from_str(&json).unwrap();
        match back {
            Gene::TypeLine(s) => assert_eq!(s, "hello world"),
            _ => panic!("wrong variant"),
        }
    }
}
