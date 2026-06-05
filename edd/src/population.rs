use crate::chromosome::{adversarial_chromosomes, Chromosome};
use rand::Rng;
use std::collections::HashSet;

/// A population of chromosomes for evolutionary testing.
pub struct Population {
    pub chromosomes: Vec<Chromosome>,
}

impl Population {
    /// Create a new population from a vector of chromosomes.
    pub fn new(chromosomes: Vec<Chromosome>) -> Self {
        Self { chromosomes }
    }

    /// Seed an initial population of the given size.
    ///
    /// Composition:
    /// - 30% adversarial (hardcoded edge cases)
    /// - 70% random
    pub fn seed(size: usize, chaos: bool) -> Self {
        let mut rng = rand::thread_rng();
        let mut chromosomes = Vec::with_capacity(size);

        // Add adversarial chromosomes (up to 30% of population)
        let adversarial = adversarial_chromosomes();
        let adversarial_count = (size * 30) / 100;
        let adversarial_count = adversarial_count.min(adversarial.len());

        for i in 0..adversarial_count {
            chromosomes.push(adversarial[i % adversarial.len()].clone());
        }

        // If we have more adversarial slots than unique adversarial chromosomes,
        // fill with duplicates (they will mutate anyway)
        let remaining_adversarial = ((size * 30) / 100).saturating_sub(adversarial_count);
        for i in 0..remaining_adversarial {
            chromosomes.push(adversarial[i % adversarial.len()].clone());
        }

        // Fill the rest with random chromosomes (70% or remainder)
        while chromosomes.len() < size {
            chromosomes.push(Chromosome::random(&mut rng, 5, 50, chaos));
        }

        Self { chromosomes }
    }

    /// Measure diversity as the ratio of unique gene-label fingerprints
    /// to total chromosomes. Range: [0.0, 1.0].
    pub fn diversity(scored: &[(Chromosome, f64)]) -> f64 {
        if scored.is_empty() {
            return 0.0;
        }

        let mut fingerprints = HashSet::new();
        for (chromosome, _) in scored {
            fingerprints.insert(chromosome.fingerprint());
        }

        fingerprints.len() as f64 / scored.len() as f64
    }

    /// Return the size of the population.
    pub fn len(&self) -> usize {
        self.chromosomes.len()
    }

    /// Check if the population is empty.
    pub fn is_empty(&self) -> bool {
        self.chromosomes.is_empty()
    }

    /// Replace the population with a new generation.
    pub fn replace(&mut self, new_chromosomes: Vec<Chromosome>) {
        self.chromosomes = new_chromosomes;
    }

    /// Inject immigrant chromosomes to maintain diversity.
    /// Replaces the worst-performing `count` chromosomes with fresh random ones.
    pub fn inject_immigrants<R: Rng>(&mut self, count: usize, chaos: bool, rng: &mut R) {
        let inject_count = count.min(self.chromosomes.len());
        let start = self.chromosomes.len() - inject_count;
        for i in start..self.chromosomes.len() {
            self.chromosomes[i] = Chromosome::random(rng, 5, 50, chaos);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_seed_population_size() {
        let pop = Population::seed(50, false);
        assert_eq!(pop.len(), 50);
    }

    #[test]
    fn test_seed_population_has_adversarial() {
        let pop = Population::seed(100, false);
        // Should have some adversarial chromosomes (30% of 100 = 30)
        // The adversarial chromosomes have distinctive patterns
        let adversarial_count = pop
            .chromosomes
            .iter()
            .filter(|c| {
                // Adversarial chromosomes tend to be short and specific
                c.len() <= 15
            })
            .count();
        assert!(
            adversarial_count > 0,
            "should have some short adversarial chromosomes"
        );
    }

    #[test]
    fn test_diversity_all_unique() {
        use crate::gene::Gene;
        let scored: Vec<(Chromosome, f64)> = vec![
            (
                Chromosome::new(vec![Gene::TypeLine("a".into())]),
                1.0,
            ),
            (
                Chromosome::new(vec![Gene::TypeCommand("/help".into())]),
                0.5,
            ),
            (
                Chromosome::new(vec![Gene::ControlChar(3)]),
                0.3,
            ),
        ];
        let d = Population::diversity(&scored);
        assert!((d - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_diversity_all_same() {
        use crate::gene::Gene;
        let scored: Vec<(Chromosome, f64)> = vec![
            (
                Chromosome::new(vec![Gene::TypeLine("a".into())]),
                1.0,
            ),
            (
                Chromosome::new(vec![Gene::TypeLine("b".into())]),
                0.5,
            ),
            (
                Chromosome::new(vec![Gene::TypeLine("c".into())]),
                0.3,
            ),
        ];
        let d = Population::diversity(&scored);
        // All have same fingerprint "type_line"
        assert!((d - 1.0 / 3.0).abs() < 0.01);
    }

    #[test]
    fn test_diversity_empty() {
        let scored: Vec<(Chromosome, f64)> = vec![];
        let d = Population::diversity(&scored);
        assert!((d - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_inject_immigrants() {
        let mut pop = Population::seed(20, false);
        let mut rng = rand::thread_rng();
        let old_len = pop.len();
        pop.inject_immigrants(5, false, &mut rng);
        assert_eq!(pop.len(), old_len);
    }

    #[test]
    fn test_small_population() {
        let pop = Population::seed(3, false);
        assert_eq!(pop.len(), 3);
    }
}
