use crate::chromosome::Chromosome;
use crate::gene::Gene;
use rand::Rng;
use std::time::Duration;

/// Apply mutation to a chromosome with the given mutation rate.
/// Each gene has `mutation_rate` probability of being mutated.
/// Additionally, structural mutations (insert, delete, reverse, duplicate)
/// are applied with lower probability.
pub fn mutate<R: Rng>(chromosome: &Chromosome, mutation_rate: f64, chaos: bool, rng: &mut R) -> Chromosome {
    let mut genes = chromosome.genes.clone();

    // Per-gene mutations
    let original_len = genes.len();
    for i in 0..original_len {
        if i >= genes.len() {
            break;
        }
        if rng.gen::<f64>() < mutation_rate {
            let operator = rng.gen_range(0..9);
            match operator {
                0 => action_swap(&mut genes, i, rng),
                1 => payload_mutate(&mut genes, i, rng),
                2 => timing_shift(&mut genes, i, rng),
                3 => action_insert(&mut genes, i, chaos, rng),
                4 => action_delete(&mut genes, i),
                5 => chaos_inject(&mut genes, i, chaos, rng),
                6 => sequence_reverse(&mut genes, i, rng),
                7 => duplicate(&mut genes, i),
                8 => persona_shift(&mut genes, i, rng),
                _ => unreachable!(),
            }
        }
    }

    // Ensure non-empty
    if genes.is_empty() {
        genes.push(Gene::TypeCommand("/help".to_string()));
    }

    // Cap length to prevent unbounded growth
    genes.truncate(200);

    Chromosome::new(genes)
}

/// Operator 0: Swap this gene with a random other gene in the chromosome.
fn action_swap<R: Rng>(genes: &mut Vec<Gene>, idx: usize, rng: &mut R) {
    if genes.len() < 2 || idx >= genes.len() {
        return;
    }
    let other = rng.gen_range(0..genes.len());
    genes.swap(idx, other);
}

/// Operator 1: Mutate the payload of this gene while keeping its type.
fn payload_mutate<R: Rng>(genes: &mut Vec<Gene>, idx: usize, rng: &mut R) {
    if idx >= genes.len() {
        return;
    }
    genes[idx] = match &genes[idx] {
        Gene::TypeLine(s) => {
            let mut chars: Vec<char> = s.chars().collect();
            if chars.is_empty() {
                Gene::TypeLine(random_char(rng).to_string())
            } else {
                let mutation_type = rng.gen_range(0..4);
                match mutation_type {
                    0 => {
                        // Flip a random character
                        let pos = rng.gen_range(0..chars.len());
                        chars[pos] = random_char(rng);
                        Gene::TypeLine(chars.into_iter().collect())
                    }
                    1 => {
                        // Insert a character
                        let pos = rng.gen_range(0..=chars.len());
                        chars.insert(pos, random_char(rng));
                        Gene::TypeLine(chars.into_iter().collect())
                    }
                    2 => {
                        // Delete a character
                        let pos = rng.gen_range(0..chars.len());
                        chars.remove(pos);
                        Gene::TypeLine(chars.into_iter().collect())
                    }
                    _ => {
                        // Repeat a segment
                        let start = rng.gen_range(0..chars.len());
                        let len = rng.gen_range(1..=(chars.len() - start).min(20));
                        let segment: Vec<char> = chars[start..start + len].to_vec();
                        let pos = rng.gen_range(0..=chars.len());
                        for (i, ch) in segment.into_iter().enumerate() {
                            chars.insert((pos + i).min(chars.len()), ch);
                        }
                        Gene::TypeLine(chars.into_iter().collect())
                    }
                }
            }
        }
        Gene::TypeCommand(_) => {
            // Replace with a different random command
            Gene::TypeCommand(random_command_str(rng))
        }
        Gene::PasteBlob(blob) => {
            let mut new_blob = blob.clone();
            if new_blob.is_empty() {
                new_blob.push(rng.gen());
            } else {
                let pos = rng.gen_range(0..new_blob.len());
                new_blob[pos] = rng.gen();
            }
            Gene::PasteBlob(new_blob)
        }
        Gene::ControlChar(_) => Gene::ControlChar(rng.gen_range(0x00..=0x1F)),
        Gene::EscapeSequence(_) => {
            let seqs: &[&[u8]] = &[
                b"\x1b[A", b"\x1b[B", b"\x1b[C", b"\x1b[D",
                b"\x1b[3~", b"\x1b[H", b"\x1b[F", b"\x1bOP",
            ];
            Gene::EscapeSequence(seqs[rng.gen_range(0..seqs.len())].to_vec())
        }
        Gene::Wait(d) => {
            // Jitter the wait time by +/- 50%
            let ms = d.as_millis() as f64;
            let factor = rng.gen_range(0.5..1.5);
            let new_ms = (ms * factor).max(1.0) as u64;
            Gene::Wait(Duration::from_millis(new_ms.min(10000)))
        }
        other => other.clone(), // Disconnect, Reconnect, chaos genes: no payload to mutate
    };
}

/// Operator 2: Shift timing (add or modify Wait genes around this position).
fn timing_shift<R: Rng>(genes: &mut Vec<Gene>, idx: usize, rng: &mut R) {
    if idx >= genes.len() {
        return;
    }
    match &genes[idx] {
        Gene::Wait(_) => {
            // Replace with a very different duration
            let ms = rng.gen_range(1..=10000u64);
            genes[idx] = Gene::Wait(Duration::from_millis(ms));
        }
        _ => {
            // Insert a Wait before or after this gene
            let wait = Gene::Wait(Duration::from_millis(rng.gen_range(10..=2000)));
            if rng.gen_bool(0.5) && idx < genes.len() {
                genes.insert(idx, wait);
            } else {
                let pos = (idx + 1).min(genes.len());
                genes.insert(pos, wait);
            }
        }
    }
}

/// Operator 3: Insert a new random gene at this position.
fn action_insert<R: Rng>(genes: &mut Vec<Gene>, idx: usize, chaos: bool, rng: &mut R) {
    if genes.len() >= 200 {
        return; // Prevent unbounded growth
    }
    let new_gene = Gene::random(rng, chaos);
    let pos = idx.min(genes.len());
    genes.insert(pos, new_gene);
}

/// Operator 4: Delete this gene (if chromosome would remain non-empty).
fn action_delete(genes: &mut Vec<Gene>, idx: usize) {
    if genes.len() > 1 && idx < genes.len() {
        genes.remove(idx);
    }
}

/// Operator 5: Inject a chaos gene (or TypeLine if chaos disabled).
fn chaos_inject<R: Rng>(genes: &mut Vec<Gene>, idx: usize, chaos: bool, rng: &mut R) {
    if idx >= genes.len() {
        return;
    }
    if chaos {
        let chaos_gene = match rng.gen_range(0..4) {
            0 => Gene::KillServer,
            1 => Gene::BlockOllama,
            2 => Gene::FillDisk,
            _ => Gene::Disconnect,
        };
        genes[idx] = chaos_gene;

        // Insert the corresponding "recovery" gene after
        let recovery = match &genes[idx] {
            Gene::KillServer => Gene::RestartServer,
            Gene::BlockOllama => Gene::UnblockOllama,
            Gene::FillDisk => Gene::FreeDisk,
            Gene::Disconnect => Gene::Reconnect,
            _ => return,
        };
        let pos = (idx + 1).min(genes.len());
        if genes.len() < 200 {
            genes.insert(
                pos.min(genes.len()),
                Gene::Wait(Duration::from_millis(rng.gen_range(100..1000))),
            );
        }
        if genes.len() < 200 {
            genes.insert((pos + 1).min(genes.len()), recovery);
        }
    } else {
        // Fallback: replace with a TypeLine
        genes[idx] = Gene::TypeLine(random_char(rng).to_string().repeat(rng.gen_range(1..50)));
    }
}

/// Operator 6: Reverse a short subsequence around this position.
fn sequence_reverse<R: Rng>(genes: &mut Vec<Gene>, idx: usize, rng: &mut R) {
    if genes.len() < 3 {
        return;
    }
    let len = rng.gen_range(2..=5.min(genes.len()));
    let start = if idx + len > genes.len() {
        genes.len().saturating_sub(len)
    } else {
        idx
    };
    let end = (start + len).min(genes.len());
    genes[start..end].reverse();
}

/// Operator 7: Duplicate this gene (insert a copy immediately after).
fn duplicate(genes: &mut Vec<Gene>, idx: usize) {
    if genes.len() >= 200 || idx >= genes.len() {
        return;
    }
    let copy = genes[idx].clone();
    genes.insert(idx + 1, copy);
}

/// Operator 8: Change the "persona" of a TypeCommand gene (swap command family).
fn persona_shift<R: Rng>(genes: &mut Vec<Gene>, idx: usize, rng: &mut R) {
    if idx >= genes.len() {
        return;
    }
    match &genes[idx] {
        Gene::TypeLine(_) => {
            // Convert to command
            genes[idx] = Gene::TypeCommand(random_command_str(rng));
        }
        Gene::TypeCommand(_) => {
            // Convert to line
            genes[idx] = Gene::TypeLine(random_text_short(rng));
        }
        Gene::ControlChar(_) => {
            // Switch to a different control char
            genes[idx] = Gene::ControlChar(rng.gen_range(0x00..=0x1F));
        }
        _ => {
            // Replace with a random gene of a different type
            genes[idx] = Gene::random(rng, false);
        }
    }
}

/// Helper: generate a random printable character.
fn random_char<R: Rng>(rng: &mut R) -> char {
    let roll: f64 = rng.gen();
    if roll < 0.8 {
        rng.gen_range(0x20u8..=0x7E) as char
    } else if roll < 0.95 {
        let cp = rng.gen_range(0x4E00u32..=0x9FFF);
        char::from_u32(cp).unwrap_or('?')
    } else {
        let emojis = ['🦀', '🎉', '💻', '🔥', '🌍'];
        emojis[rng.gen_range(0..emojis.len())]
    }
}

/// Helper: generate a short random text.
fn random_text_short<R: Rng>(rng: &mut R) -> String {
    let len = rng.gen_range(1..=30);
    (0..len).map(|_| random_char(rng)).collect()
}

/// Helper: generate a random command string.
fn random_command_str<R: Rng>(rng: &mut R) -> String {
    let commands = [
        "/help", "/model", "/models", "/new", "/list",
        "/load 1", "/load 999", "/save", "/system test",
        "/clear", "/export", "/delete 1", "/copy", "/cp",
    ];
    commands[rng.gen_range(0..commands.len())].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn make_chromosome() -> Chromosome {
        Chromosome::new(vec![
            Gene::TypeLine("hello".into()),
            Gene::TypeCommand("/help".into()),
            Gene::Wait(Duration::from_millis(100)),
            Gene::ControlChar(0x03),
            Gene::TypeLine("world".into()),
            Gene::PasteBlob(vec![1, 2, 3]),
        ])
    }

    #[test]
    fn test_mutation_preserves_non_empty() {
        let c = make_chromosome();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        for _ in 0..100 {
            let mutated = mutate(&c, 0.5, false, &mut rng);
            assert!(!mutated.is_empty(), "mutation should never produce empty chromosome");
        }
    }

    #[test]
    fn test_mutation_with_high_rate_changes_genes() {
        let c = make_chromosome();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        let mutated = mutate(&c, 1.0, false, &mut rng);
        // With 100% mutation rate, something should change
        assert!(
            mutated.fingerprint() != c.fingerprint() || mutated.len() != c.len(),
            "100% mutation rate should change the chromosome"
        );
    }

    #[test]
    fn test_mutation_with_zero_rate_preserves() {
        let c = make_chromosome();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        let mutated = mutate(&c, 0.0, false, &mut rng);
        assert_eq!(mutated.len(), c.len());
        assert_eq!(mutated.fingerprint(), c.fingerprint());
    }

    #[test]
    fn test_mutation_cap_at_200() {
        // Start with a long chromosome and mutate heavily
        let genes: Vec<Gene> = (0..180)
            .map(|_| Gene::TypeLine("x".into()))
            .collect();
        let c = Chromosome::new(genes);
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        let mutated = mutate(&c, 1.0, false, &mut rng);
        assert!(
            mutated.len() <= 200,
            "mutation should cap at 200 genes, got {}",
            mutated.len()
        );
    }

    #[test]
    fn test_chaos_inject_with_chaos_enabled() {
        let c = Chromosome::new(vec![Gene::TypeLine("x".into()); 10]);

        let mut saw_chaos = false;
        for seed in 0..100 {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let mutated = mutate(&c, 0.5, true, &mut rng);
            for gene in &mutated.genes {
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
            if saw_chaos {
                break;
            }
        }
        assert!(saw_chaos, "chaos injection should produce chaos genes");
    }

    #[test]
    fn test_all_operators_dont_panic() {
        let c = make_chromosome();

        // Run enough mutations to exercise all 9 operators
        for seed in 0..1000 {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let _ = mutate(&c, 0.8, true, &mut rng);
        }
    }

    #[test]
    fn test_empty_chromosome_mutation() {
        let c = Chromosome::new(vec![]);
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        let mutated = mutate(&c, 1.0, false, &mut rng);
        assert!(!mutated.is_empty(), "empty chromosome should gain at least one gene");
    }

    #[test]
    fn test_action_swap() {
        let mut genes = vec![
            Gene::TypeLine("A".into()),
            Gene::TypeCommand("/help".into()),
        ];
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        action_swap(&mut genes, 0, &mut rng);
        // Just verify it doesn't panic and length is preserved
        assert_eq!(genes.len(), 2);
    }

    #[test]
    fn test_sequence_reverse() {
        let mut genes = vec![
            Gene::TypeLine("A".into()),
            Gene::TypeLine("B".into()),
            Gene::TypeLine("C".into()),
            Gene::TypeLine("D".into()),
        ];
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        sequence_reverse(&mut genes, 0, &mut rng);
        assert_eq!(genes.len(), 4);
    }

    #[test]
    fn test_duplicate() {
        let mut genes = vec![Gene::TypeLine("A".into())];
        duplicate(&mut genes, 0);
        assert_eq!(genes.len(), 2);
    }
}
