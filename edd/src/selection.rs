use crate::chromosome::Chromosome;
use rand::Rng;

/// Tournament selection: pick k random individuals, return the best (highest fitness).
///
/// Standard k=5 tournament selection provides good selective pressure
/// while maintaining diversity.
pub fn tournament_select<R: Rng>(
    population: &[(Chromosome, f64)],
    k: usize,
    rng: &mut R,
) -> Chromosome {
    assert!(
        !population.is_empty(),
        "cannot select from empty population"
    );

    let k = k.min(population.len());
    let mut best_idx = rng.gen_range(0..population.len());
    let mut best_fitness = population[best_idx].1;

    for _ in 1..k {
        let idx = rng.gen_range(0..population.len());
        if population[idx].1 > best_fitness {
            best_idx = idx;
            best_fitness = population[idx].1;
        }
    }

    population[best_idx].0.clone()
}

/// Select two parents for crossover using tournament selection.
/// Ensures the two parents are different individuals (if population > 1).
pub fn select_parents<R: Rng>(
    population: &[(Chromosome, f64)],
    k: usize,
    rng: &mut R,
) -> (Chromosome, Chromosome) {
    let parent1 = tournament_select(population, k, rng);

    // Try to select a different parent (by fingerprint)
    let fp1 = parent1.fingerprint();
    let mut attempts = 0;
    let parent2 = loop {
        let candidate = tournament_select(population, k, rng);
        attempts += 1;
        if candidate.fingerprint() != fp1 || attempts > 10 || population.len() <= 1 {
            break candidate;
        }
    };

    (parent1, parent2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gene::Gene;
    use rand::SeedableRng;

    fn make_population() -> Vec<(Chromosome, f64)> {
        vec![
            (
                Chromosome::new(vec![Gene::TypeLine("low".into())]),
                0.1,
            ),
            (
                Chromosome::new(vec![Gene::TypeLine("medium".into())]),
                0.5,
            ),
            (
                Chromosome::new(vec![Gene::TypeCommand("/help".into())]),
                0.9,
            ),
            (
                Chromosome::new(vec![Gene::ControlChar(3)]),
                0.3,
            ),
            (
                Chromosome::new(vec![Gene::TypeLine("also low".into())]),
                0.2,
            ),
        ]
    }

    #[test]
    fn test_tournament_selects_best_of_k() {
        let pop = make_population();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        // With enough selections, the highest-fitness individual should win more often
        let mut best_wins = 0;
        let trials = 1000;
        for _ in 0..trials {
            let selected = tournament_select(&pop, 5, &mut rng);
            if selected.fingerprint() == "type_command" {
                best_wins += 1;
            }
        }

        // With k=5 out of 5 (sampling with replacement), the best individual
        // should win most tournaments. The probability of the best NOT being picked
        // in k=5 draws is (4/5)^5 ~ 32.8%, so best wins ~67% of the time.
        assert!(
            best_wins > trials / 2,
            "best individual should win majority of tournaments: {} / {}",
            best_wins,
            trials
        );
    }

    #[test]
    fn test_tournament_k1_is_random() {
        // Use a population with distinct fingerprints
        let pop: Vec<(Chromosome, f64)> = vec![
            (Chromosome::new(vec![Gene::TypeLine("a".into())]), 0.1),
            (Chromosome::new(vec![Gene::TypeCommand("/help".into())]), 0.5),
            (Chromosome::new(vec![Gene::ControlChar(3)]), 0.3),
            (Chromosome::new(vec![Gene::Wait(std::time::Duration::from_millis(10))]), 0.2),
        ];
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        let fps: Vec<String> = pop.iter().map(|(c, _)| c.fingerprint()).collect();
        let mut counts = vec![0usize; pop.len()];

        let trials = 10000;
        for _ in 0..trials {
            let selected = tournament_select(&pop, 1, &mut rng);
            let fp = selected.fingerprint();
            for (i, expected_fp) in fps.iter().enumerate() {
                if fp == *expected_fp {
                    counts[i] += 1;
                    break;
                }
            }
        }

        // With k=1, each should be selected roughly uniformly (25% each)
        for (i, count) in counts.iter().enumerate() {
            assert!(
                *count > trials / 10, // At least 10% of trials
                "individual {} was selected too rarely: {} / {}",
                i,
                count,
                trials
            );
        }
    }

    #[test]
    fn test_select_parents() {
        let pop = make_population();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        let (p1, p2) = select_parents(&pop, 5, &mut rng);
        // Both parents should be valid chromosomes
        assert!(!p1.is_empty());
        assert!(!p2.is_empty());
    }

    #[test]
    fn test_single_individual_population() {
        let pop = vec![(
            Chromosome::new(vec![Gene::TypeLine("only".into())]),
            1.0,
        )];
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        let selected = tournament_select(&pop, 5, &mut rng);
        assert_eq!(selected.fingerprint(), "type_line");
    }

    #[test]
    #[should_panic(expected = "cannot select from empty population")]
    fn test_empty_population_panics() {
        let pop: Vec<(Chromosome, f64)> = vec![];
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        tournament_select(&pop, 5, &mut rng);
    }
}
