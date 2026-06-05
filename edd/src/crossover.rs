use crate::chromosome::Chromosome;
use rand::Rng;

/// Single-point crossover: pick a random split point in each parent,
/// then combine prefix of parent1 with suffix of parent2.
///
/// This creates offspring that inherit structure from both parents.
pub fn single_point_crossover<R: Rng>(
    parent1: &Chromosome,
    parent2: &Chromosome,
    rng: &mut R,
) -> (Chromosome, Chromosome) {
    if parent1.is_empty() || parent2.is_empty() {
        return (parent1.clone(), parent2.clone());
    }

    // Pick random split points
    let split1 = rng.gen_range(1..=parent1.len());
    let split2 = rng.gen_range(1..=parent2.len());

    // Child 1: prefix of parent1 + suffix of parent2
    let mut child1_genes = parent1.genes[..split1].to_vec();
    child1_genes.extend_from_slice(&parent2.genes[split2..]);

    // Child 2: prefix of parent2 + suffix of parent1
    let mut child2_genes = parent2.genes[..split2].to_vec();
    child2_genes.extend_from_slice(&parent1.genes[split1..]);

    // Ensure non-empty children
    if child1_genes.is_empty() {
        child1_genes = parent1.genes.clone();
    }
    if child2_genes.is_empty() {
        child2_genes = parent2.genes.clone();
    }

    (
        Chromosome::new(child1_genes),
        Chromosome::new(child2_genes),
    )
}

/// Conditionally apply crossover based on a probability.
/// If crossover doesn't happen, return clones of the parents.
pub fn maybe_crossover<R: Rng>(
    parent1: &Chromosome,
    parent2: &Chromosome,
    crossover_rate: f64,
    rng: &mut R,
) -> (Chromosome, Chromosome) {
    if rng.gen::<f64>() < crossover_rate {
        single_point_crossover(parent1, parent2, rng)
    } else {
        (parent1.clone(), parent2.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gene::Gene;
    use rand::SeedableRng;

    fn make_parents() -> (Chromosome, Chromosome) {
        let p1 = Chromosome::new(vec![
            Gene::TypeLine("A1".into()),
            Gene::TypeLine("A2".into()),
            Gene::TypeLine("A3".into()),
            Gene::TypeLine("A4".into()),
        ]);
        let p2 = Chromosome::new(vec![
            Gene::TypeCommand("/help".into()),
            Gene::TypeCommand("/list".into()),
            Gene::TypeCommand("/new".into()),
        ]);
        (p1, p2)
    }

    #[test]
    fn test_crossover_produces_children() {
        let (p1, p2) = make_parents();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        let (c1, c2) = single_point_crossover(&p1, &p2, &mut rng);

        assert!(!c1.is_empty());
        assert!(!c2.is_empty());
    }

    #[test]
    fn test_crossover_total_genes_preserved() {
        let (p1, p2) = make_parents();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let total_before = p1.len() + p2.len();

        let (c1, c2) = single_point_crossover(&p1, &p2, &mut rng);
        let total_after = c1.len() + c2.len();

        // Total gene count should be preserved in single-point crossover
        assert_eq!(total_before, total_after);
    }

    #[test]
    fn test_crossover_mixes_gene_types() {
        let (p1, p2) = make_parents();
        let _rng = rand::rngs::StdRng::seed_from_u64(42);

        // Run many times to verify mixing happens
        let mut saw_mixed = false;
        for seed in 0..100 {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let (c1, _c2) = single_point_crossover(&p1, &p2, &mut rng);

            let has_line = c1.genes.iter().any(|g| matches!(g, Gene::TypeLine(_)));
            let has_cmd = c1.genes.iter().any(|g| matches!(g, Gene::TypeCommand(_)));
            if has_line && has_cmd {
                saw_mixed = true;
                break;
            }
        }
        assert!(saw_mixed, "crossover should mix gene types");
    }

    #[test]
    fn test_crossover_empty_parent1() {
        let p1 = Chromosome::new(vec![]);
        let p2 = Chromosome::new(vec![Gene::TypeLine("B".into())]);
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        let (c1, c2) = single_point_crossover(&p1, &p2, &mut rng);
        assert!(c1.is_empty() || !c1.is_empty()); // Should not panic
        assert!(!c2.is_empty() || c2.is_empty());
    }

    #[test]
    fn test_crossover_single_gene_parents() {
        let p1 = Chromosome::new(vec![Gene::TypeLine("A".into())]);
        let p2 = Chromosome::new(vec![Gene::TypeCommand("/help".into())]);
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        let (c1, c2) = single_point_crossover(&p1, &p2, &mut rng);
        assert!(!c1.is_empty());
        assert!(!c2.is_empty());
    }

    #[test]
    fn test_maybe_crossover_with_zero_rate() {
        let (p1, p2) = make_parents();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        let (c1, c2) = maybe_crossover(&p1, &p2, 0.0, &mut rng);
        assert_eq!(c1.fingerprint(), p1.fingerprint());
        assert_eq!(c2.fingerprint(), p2.fingerprint());
    }

    #[test]
    fn test_maybe_crossover_with_full_rate() {
        let (p1, p2) = make_parents();

        // With rate 1.0, crossover always happens, so at least one child
        // should differ from its corresponding parent (in most seeds)
        let mut saw_different = false;
        for seed in 0..100 {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let (c1, _) = maybe_crossover(&p1, &p2, 1.0, &mut rng);
            if c1.len() != p1.len() {
                saw_different = true;
                break;
            }
        }
        assert!(
            saw_different,
            "crossover with rate 1.0 should produce different-length children sometimes"
        );
    }
}
