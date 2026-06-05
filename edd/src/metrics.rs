use crate::chromosome::Chromosome;
use crate::fitness::SessionResult;
use crate::population::Population;
use std::collections::HashSet;

/// Metrics collected for a single generation of the evolutionary process.
#[derive(Clone, Debug)]
pub struct GenerationMetrics {
    /// Generation number (0-indexed).
    pub generation: usize,
    /// Mean fitness across the population.
    pub mean_fitness: f64,
    /// Maximum fitness in the population.
    pub max_fitness: f64,
    /// Minimum fitness in the population.
    pub min_fitness: f64,
    /// Number of new findings (novel violations) in this generation.
    pub new_findings: usize,
    /// Total findings accumulated so far.
    pub total_findings: usize,
    /// Number of unique states covered across the population.
    pub state_coverage: usize,
    /// Population diversity score (0.0 to 1.0).
    pub diversity: f64,
    /// Consecutive generations without new findings (for convergence check).
    pub generations_without_findings: usize,
    /// Total chromosomes evaluated.
    pub total_evaluated: usize,
    /// Number of chromosomes that triggered at least one violation.
    pub violating_chromosomes: usize,
    /// Average chromosome length.
    pub avg_chromosome_length: f64,
}

/// Tracker that accumulates metrics across generations.
pub struct MetricsTracker {
    /// All generation metrics collected so far.
    pub history: Vec<GenerationMetrics>,
    /// Total novel violations found across all generations.
    pub total_findings: usize,
    /// Consecutive generations without new findings.
    pub generations_without_findings: usize,
    /// All known violation signatures.
    pub known_violations: HashSet<String>,
}

impl MetricsTracker {
    pub fn new() -> Self {
        Self {
            history: Vec::new(),
            total_findings: 0,
            generations_without_findings: 0,
            known_violations: HashSet::new(),
        }
    }

    /// Record metrics for a completed generation.
    ///
    /// Takes the scored population (chromosome + fitness pairs) and
    /// session results, computes metrics, and returns them.
    pub fn record_generation(
        &mut self,
        generation: usize,
        scored: &[(Chromosome, f64)],
        results: &[SessionResult],
    ) -> GenerationMetrics {
        // Compute fitness statistics
        let fitnesses: Vec<f64> = scored.iter().map(|(_, f)| *f).collect();
        let mean_fitness = if fitnesses.is_empty() {
            0.0
        } else {
            fitnesses.iter().sum::<f64>() / fitnesses.len() as f64
        };
        let max_fitness = fitnesses.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let min_fitness = fitnesses.iter().cloned().fold(f64::INFINITY, f64::min);

        // Count new findings
        let mut new_findings = 0;
        for result in results {
            for violation in &result.violations {
                if !self.known_violations.contains(&violation.signature) {
                    self.known_violations.insert(violation.signature.clone());
                    new_findings += 1;
                }
            }
        }

        self.total_findings += new_findings;
        if new_findings > 0 {
            self.generations_without_findings = 0;
        } else {
            self.generations_without_findings += 1;
        }

        // State coverage (union of all states visited)
        let mut all_states: HashSet<u64> = HashSet::new();
        for result in results {
            all_states.extend(&result.states_visited);
        }

        // Diversity
        let diversity = Population::diversity(scored);

        // Violating chromosomes count
        let violating = results
            .iter()
            .filter(|r| !r.violations.is_empty())
            .count();

        // Average chromosome length
        let avg_len = if scored.is_empty() {
            0.0
        } else {
            scored.iter().map(|(c, _)| c.len() as f64).sum::<f64>() / scored.len() as f64
        };

        let metrics = GenerationMetrics {
            generation,
            mean_fitness,
            max_fitness,
            min_fitness,
            new_findings,
            total_findings: self.total_findings,
            state_coverage: all_states.len(),
            diversity,
            generations_without_findings: self.generations_without_findings,
            total_evaluated: scored.len(),
            violating_chromosomes: violating,
            avg_chromosome_length: avg_len,
        };

        self.history.push(metrics.clone());

        metrics
    }

    /// Check if the evolutionary process has converged.
    ///
    /// Convergence is defined as no new findings for `max_stale` consecutive generations.
    pub fn has_converged(&self, max_stale: usize) -> bool {
        self.generations_without_findings >= max_stale
    }

    /// Print a summary of the current generation's metrics.
    pub fn print_generation_summary(metrics: &GenerationMetrics) {
        eprintln!(
            "\n=== Generation {} ===",
            metrics.generation
        );
        eprintln!(
            "  Fitness:   mean={:.4}  max={:.4}  min={:.4}",
            metrics.mean_fitness, metrics.max_fitness, metrics.min_fitness
        );
        eprintln!(
            "  Findings:  new={}  total={}  stale_gens={}",
            metrics.new_findings,
            metrics.total_findings,
            metrics.generations_without_findings
        );
        eprintln!(
            "  Coverage:  states={}  diversity={:.3}",
            metrics.state_coverage, metrics.diversity
        );
        eprintln!(
            "  Population: evaluated={}  violating={}  avg_len={:.1}",
            metrics.total_evaluated,
            metrics.violating_chromosomes,
            metrics.avg_chromosome_length
        );
    }

    /// Get the best fitness across all generations.
    pub fn best_fitness_ever(&self) -> f64 {
        self.history
            .iter()
            .map(|m| m.max_fitness)
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Get the total number of generations recorded.
    pub fn generations_completed(&self) -> usize {
        self.history.len()
    }
}

impl Default for MetricsTracker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gene::Gene;
    use crate::invariants::Violation;

    fn make_scored() -> Vec<(Chromosome, f64)> {
        vec![
            (Chromosome::new(vec![Gene::TypeLine("a".into())]), 0.3),
            (Chromosome::new(vec![Gene::TypeCommand("/help".into())]), 0.7),
            (Chromosome::new(vec![Gene::ControlChar(3)]), 0.5),
        ]
    }

    fn make_results() -> Vec<SessionResult> {
        vec![
            SessionResult::empty(),
            SessionResult {
                violations: vec![Violation {
                    invariant_id: "INV-T2".into(),
                    description: "test".into(),
                    signature: "test-sig-1".into(),
                }],
                ..SessionResult::empty()
            },
            SessionResult::empty(),
        ]
    }

    #[test]
    fn test_record_generation_basic() {
        let mut tracker = MetricsTracker::new();
        let scored = make_scored();
        let results = make_results();

        let metrics = tracker.record_generation(0, &scored, &results);
        assert_eq!(metrics.generation, 0);
        assert!((metrics.mean_fitness - 0.5).abs() < 0.01);
        assert!((metrics.max_fitness - 0.7).abs() < 0.01);
        assert!((metrics.min_fitness - 0.3).abs() < 0.01);
        assert_eq!(metrics.new_findings, 1);
        assert_eq!(metrics.total_findings, 1);
        assert_eq!(metrics.violating_chromosomes, 1);
    }

    #[test]
    fn test_convergence_detection() {
        let mut tracker = MetricsTracker::new();
        let scored = make_scored();

        // First generation with findings
        let results_with = make_results();
        tracker.record_generation(0, &scored, &results_with);
        assert!(!tracker.has_converged(3));

        // Subsequent generations without new findings
        let empty_results = vec![
            SessionResult::empty(),
            SessionResult::empty(),
            SessionResult::empty(),
        ];
        for i in 1..=3 {
            tracker.record_generation(i, &scored, &empty_results);
        }
        assert!(tracker.has_converged(3));
    }

    #[test]
    fn test_findings_reset_stale_counter() {
        let mut tracker = MetricsTracker::new();
        let scored = make_scored();
        let empty_results = vec![
            SessionResult::empty(),
            SessionResult::empty(),
            SessionResult::empty(),
        ];

        // Two stale generations
        tracker.record_generation(0, &scored, &empty_results);
        tracker.record_generation(1, &scored, &empty_results);
        assert_eq!(tracker.generations_without_findings, 2);

        // Generation with findings resets counter
        let results_with = vec![
            SessionResult::empty(),
            SessionResult {
                violations: vec![Violation {
                    invariant_id: "NEW".into(),
                    description: "new finding".into(),
                    signature: "new-sig".into(),
                }],
                ..SessionResult::empty()
            },
            SessionResult::empty(),
        ];
        tracker.record_generation(2, &scored, &results_with);
        assert_eq!(tracker.generations_without_findings, 0);
    }

    #[test]
    fn test_duplicate_violations_not_counted_as_new() {
        let mut tracker = MetricsTracker::new();
        let scored = make_scored();

        let results1 = vec![SessionResult {
            violations: vec![Violation {
                invariant_id: "A".into(),
                description: "same".into(),
                signature: "same-sig".into(),
            }],
            ..SessionResult::empty()
        }];
        let m1 = tracker.record_generation(0, &scored, &results1);
        assert_eq!(m1.new_findings, 1);

        // Same violation in next generation
        let results2 = vec![SessionResult {
            violations: vec![Violation {
                invariant_id: "A".into(),
                description: "same".into(),
                signature: "same-sig".into(),
            }],
            ..SessionResult::empty()
        }];
        let m2 = tracker.record_generation(1, &scored, &results2);
        assert_eq!(m2.new_findings, 0);
        assert_eq!(m2.total_findings, 1);
    }

    #[test]
    fn test_empty_population_metrics() {
        let mut tracker = MetricsTracker::new();
        let scored: Vec<(Chromosome, f64)> = vec![];
        let results: Vec<SessionResult> = vec![];

        let metrics = tracker.record_generation(0, &scored, &results);
        assert_eq!(metrics.mean_fitness, 0.0);
        assert_eq!(metrics.total_evaluated, 0);
    }

    #[test]
    fn test_best_fitness_ever() {
        let mut tracker = MetricsTracker::new();
        let empty_results: Vec<SessionResult> = vec![SessionResult::empty()];

        let scored1 = vec![(Chromosome::new(vec![Gene::TypeLine("a".into())]), 0.3)];
        tracker.record_generation(0, &scored1, &empty_results);

        let scored2 = vec![(Chromosome::new(vec![Gene::TypeLine("b".into())]), 0.9)];
        tracker.record_generation(1, &scored2, &empty_results);

        let scored3 = vec![(Chromosome::new(vec![Gene::TypeLine("c".into())]), 0.5)];
        tracker.record_generation(2, &scored3, &empty_results);

        assert!((tracker.best_fitness_ever() - 0.9).abs() < f64::EPSILON);
    }
}
