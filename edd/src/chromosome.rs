use crate::gene::Gene;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// A chromosome is an ordered sequence of genes representing a test scenario.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Chromosome {
    pub genes: Vec<Gene>,
}

impl Chromosome {
    /// Create a new chromosome with the given genes.
    pub fn new(genes: Vec<Gene>) -> Self {
        Self { genes }
    }

    /// Generate a random chromosome with length between min_len and max_len.
    /// Disconnect genes are always followed by a Reconnect.
    pub fn random<R: Rng>(rng: &mut R, min_len: usize, max_len: usize, chaos: bool) -> Self {
        let target_len = rng.gen_range(min_len..=max_len);
        let mut genes = Vec::with_capacity(target_len);

        while genes.len() < target_len {
            let gene = Gene::random(rng, chaos);
            match gene {
                Gene::Disconnect => {
                    genes.push(Gene::Disconnect);
                    // Insert a small wait then reconnect
                    genes.push(Gene::Wait(std::time::Duration::from_millis(
                        rng.gen_range(50..500),
                    )));
                    genes.push(Gene::Reconnect);
                }
                Gene::KillServer => {
                    genes.push(Gene::KillServer);
                    genes.push(Gene::Wait(std::time::Duration::from_millis(
                        rng.gen_range(200..1000),
                    )));
                    genes.push(Gene::RestartServer);
                    genes.push(Gene::Wait(std::time::Duration::from_millis(
                        rng.gen_range(500..2000),
                    )));
                    genes.push(Gene::Reconnect);
                }
                Gene::BlockOllama => {
                    genes.push(Gene::BlockOllama);
                    // Do some actions while blocked, then unblock
                    let blocked_actions = rng.gen_range(1..=5);
                    for _ in 0..blocked_actions {
                        genes.push(Gene::TypeLine(format!("test while blocked")));
                    }
                    genes.push(Gene::UnblockOllama);
                }
                Gene::FillDisk => {
                    genes.push(Gene::FillDisk);
                    let fill_actions = rng.gen_range(1..=3);
                    for _ in 0..fill_actions {
                        genes.push(Gene::TypeCommand("/save".to_string()));
                    }
                    genes.push(Gene::FreeDisk);
                }
                other => {
                    genes.push(other);
                }
            }
        }

        // Truncate to max_len if pairing pushed us over
        genes.truncate(max_len);

        Chromosome { genes }
    }

    /// Serialize this chromosome to a JSON file.
    pub fn save_to_file(&self, path: &Path) -> std::io::Result<()> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        std::fs::write(path, json)
    }

    /// Load a chromosome from a JSON file.
    pub fn load_from_file(path: &Path) -> std::io::Result<Self> {
        let json = std::fs::read_to_string(path)?;
        serde_json::from_str(&json)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
    }

    /// Return a compact fingerprint of this chromosome (for diversity calculation).
    pub fn fingerprint(&self) -> String {
        self.genes
            .iter()
            .map(|g| g.label())
            .collect::<Vec<_>>()
            .join(",")
    }

    /// Return the number of genes.
    pub fn len(&self) -> usize {
        self.genes.len()
    }

    /// Check if the chromosome is empty.
    pub fn is_empty(&self) -> bool {
        self.genes.is_empty()
    }
}

/// Create a set of hardcoded adversarial chromosomes for seeding.
pub fn adversarial_chromosomes() -> Vec<Chromosome> {
    vec![
        // 1. Rapid-fire Ctrl+C during idle
        Chromosome::new(vec![
            Gene::ControlChar(0x03),
            Gene::ControlChar(0x03),
            Gene::ControlChar(0x03),
            Gene::ControlChar(0x03),
            Gene::ControlChar(0x03),
        ]),
        // 2. Empty lines barrage
        Chromosome::new(vec![
            Gene::TypeLine(String::new()),
            Gene::TypeLine(String::new()),
            Gene::TypeLine(String::new()),
            Gene::TypeLine(String::new()),
            Gene::TypeLine(String::new()),
        ]),
        // 3. Very long input line
        Chromosome::new(vec![Gene::TypeLine("A".repeat(100_000))]),
        // 4. UTF-8 multibyte stress
        Chromosome::new(vec![
            Gene::TypeLine("你好世界🦀🎉".repeat(1000)),
            Gene::TypeCommand("/help".to_string()),
        ]),
        // 5. Rapid command switching
        Chromosome::new(vec![
            Gene::TypeCommand("/new".to_string()),
            Gene::TypeCommand("/help".to_string()),
            Gene::TypeCommand("/models".to_string()),
            Gene::TypeCommand("/list".to_string()),
            Gene::TypeCommand("/new".to_string()),
            Gene::TypeCommand("/save".to_string()),
            Gene::TypeCommand("/list".to_string()),
            Gene::TypeCommand("/clear".to_string()),
        ]),
        // 6. Load nonexistent chat
        Chromosome::new(vec![
            Gene::TypeCommand("/load 99999".to_string()),
            Gene::TypeCommand("/load -1".to_string()),
            Gene::TypeCommand("/load 0".to_string()),
            Gene::TypeCommand(format!("/load {}", i64::MAX)),
        ]),
        // 7. Delete active chat then continue
        Chromosome::new(vec![
            Gene::TypeLine("hello".to_string()),
            Gene::Wait(std::time::Duration::from_secs(3)),
            Gene::TypeCommand("/save".to_string()),
            Gene::TypeCommand("/list".to_string()),
            Gene::TypeCommand("/delete 1".to_string()),
            Gene::TypeLine("still here?".to_string()),
        ]),
        // 8. System prompt manipulation
        Chromosome::new(vec![
            Gene::TypeCommand("/system You are a pirate.".to_string()),
            Gene::TypeLine("hello".to_string()),
            Gene::Wait(std::time::Duration::from_secs(3)),
            Gene::TypeCommand("/system".to_string()),
            Gene::TypeCommand("/system ".to_string()),
            Gene::TypeCommand("/system A very long system prompt: ".to_string()),
        ]),
        // 9. Binary garbage paste
        Chromosome::new(vec![
            Gene::PasteBlob(vec![0xFF; 5000]),
            Gene::TypeCommand("/help".to_string()),
            Gene::PasteBlob((0u8..=255).collect()),
        ]),
        // 10. Backspace overflow
        Chromosome::new(vec![
            Gene::TypeLine("abc".to_string()),
            Gene::ControlChar(0x08), // backspace
            Gene::ControlChar(0x08),
            Gene::ControlChar(0x08),
            Gene::ControlChar(0x08), // one more than buffer
            Gene::ControlChar(0x08),
            Gene::TypeLine("xyz".to_string()),
        ]),
        // 11. Escape sequences
        Chromosome::new(vec![
            Gene::EscapeSequence(b"\x1b[A".to_vec()),       // Up arrow
            Gene::EscapeSequence(b"\x1b[B".to_vec()),       // Down arrow
            Gene::EscapeSequence(b"\x1b[C".to_vec()),       // Right arrow
            Gene::EscapeSequence(b"\x1b[D".to_vec()),       // Left arrow
            Gene::EscapeSequence(b"\x1b[3~".to_vec()),      // Delete
            Gene::EscapeSequence(b"\x1b[H".to_vec()),       // Home
            Gene::EscapeSequence(b"\x1b[F".to_vec()),       // End
            Gene::TypeCommand("/help".to_string()),
        ]),
        // 12. Mixed \r and \r\n endings
        Chromosome::new(vec![
            Gene::PasteBlob(b"hello\r".to_vec()),
            Gene::PasteBlob(b"world\r\n".to_vec()),
            Gene::PasteBlob(b"test\n".to_vec()),
            Gene::PasteBlob(b"\r\n\r\n\r\n".to_vec()),
        ]),
        // 13. Disconnect and reconnect
        Chromosome::new(vec![
            Gene::TypeCommand("/help".to_string()),
            Gene::Disconnect,
            Gene::Wait(std::time::Duration::from_millis(100)),
            Gene::Reconnect,
            Gene::TypeCommand("/help".to_string()),
        ]),
        // 14. Export without any chat
        Chromosome::new(vec![
            Gene::TypeCommand("/export".to_string()),
            Gene::TypeCommand("/export 999".to_string()),
            Gene::TypeCommand("/copy".to_string()),
            Gene::TypeCommand("/cp".to_string()),
        ]),
        // 15. Null bytes and control chars
        Chromosome::new(vec![
            Gene::ControlChar(0x00),
            Gene::ControlChar(0x01),
            Gene::ControlChar(0x04), // Ctrl+D (EOF)
            Gene::ControlChar(0x1A), // Ctrl+Z
            Gene::ControlChar(0x1B), // ESC
            Gene::TypeCommand("/help".to_string()),
        ]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn test_random_chromosome_length() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        for _ in 0..50 {
            let c = Chromosome::random(&mut rng, 5, 20, false);
            assert!(c.len() >= 5);
            assert!(c.len() <= 20);
        }
    }

    #[test]
    fn test_serialization_roundtrip() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let c = Chromosome::random(&mut rng, 10, 20, false);
        let json = serde_json::to_string(&c).unwrap();
        let back: Chromosome = serde_json::from_str(&json).unwrap();
        assert_eq!(back.len(), c.len());
    }

    #[test]
    fn test_adversarial_chromosomes() {
        let advs = adversarial_chromosomes();
        assert!(!advs.is_empty());
        for a in &advs {
            assert!(!a.is_empty(), "adversarial chromosome should not be empty");
        }
    }

    #[test]
    fn test_fingerprint() {
        let c = Chromosome::new(vec![
            Gene::TypeLine("hello".into()),
            Gene::TypeCommand("/help".into()),
        ]);
        let fp = c.fingerprint();
        assert_eq!(fp, "type_line,type_command");
    }

    #[test]
    fn test_file_roundtrip() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let c = Chromosome::random(&mut rng, 5, 10, false);
        let dir = std::env::temp_dir();
        let path = dir.join("test_chromosome.json");
        c.save_to_file(&path).unwrap();
        let loaded = Chromosome::load_from_file(&path).unwrap();
        assert_eq!(loaded.len(), c.len());
        std::fs::remove_file(&path).ok();
    }
}
