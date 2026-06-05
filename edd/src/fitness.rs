use crate::invariants::Violation;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Timing information for a single operation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OperationTiming {
    pub gene_index: usize,
    pub gene_label: String,
    pub duration_ms: u64,
}

/// Result of running a single chromosome against a live brutem session.
#[derive(Clone, Debug)]
pub struct SessionResult {
    /// Number of unique application states visited.
    pub unique_states: usize,
    /// Invariant violations discovered.
    pub violations: Vec<Violation>,
    /// Set of unique error type strings encountered.
    pub unique_error_types: HashSet<String>,
    /// Number of state transitions exercised.
    pub transitions_exercised: usize,
    /// Timing data for each operation.
    pub operations: Vec<OperationTiming>,
    /// Number of chaos events executed.
    pub chaos_events: usize,
    /// Number of successful recoveries after chaos.
    pub successful_recoveries: usize,
    /// Whether WS was connected at end of session.
    pub ws_connected: bool,
    /// Last output received.
    pub last_output: String,
    /// All output concatenated.
    pub all_output: String,
    /// Hash set of state fingerprints visited.
    pub states_visited: HashSet<u64>,
}

impl SessionResult {
    pub fn empty() -> Self {
        Self {
            unique_states: 0,
            violations: Vec::new(),
            unique_error_types: HashSet::new(),
            transitions_exercised: 0,
            operations: Vec::new(),
            chaos_events: 0,
            successful_recoveries: 0,
            ws_connected: false,
            last_output: String::new(),
            all_output: String::new(),
            states_visited: HashSet::new(),
        }
    }
}

/// Global state tracking across all generations for relative scoring.
pub struct GlobalState {
    /// Total unique states discovered across all runs.
    pub total_known_states: usize,
    /// Total unique error types discovered.
    pub total_known_error_types: usize,
    /// Total state transitions defined in the application.
    pub total_defined_transitions: usize,
    /// Baseline operation latency in milliseconds.
    pub baseline_ms: u64,
    /// Set of violation signatures already known.
    pub known_violations: HashSet<String>,
    /// All states discovered across all runs.
    pub states_discovered: HashSet<u64>,
}

impl GlobalState {
    pub fn new() -> Self {
        Self {
            // Estimated values based on brutem's state space
            total_known_states: 1, // Will grow as we discover states
            total_known_error_types: 1,
            total_defined_transitions: 20, // Rough estimate of command transitions
            baseline_ms: 100,              // Will be calibrated
            known_violations: HashSet::new(),
            states_discovered: HashSet::new(),
        }
    }

    /// Update global state with results from a session.
    pub fn update(&mut self, result: &SessionResult) {
        for state in &result.states_visited {
            self.states_discovered.insert(*state);
        }
        self.total_known_states = self.total_known_states.max(self.states_discovered.len());
        self.total_known_error_types = self
            .total_known_error_types
            .max(result.unique_error_types.len());

        // Update baseline: use median of recent timings
        if !result.operations.is_empty() {
            let mut times: Vec<u64> = result.operations.iter().map(|o| o.duration_ms).collect();
            times.sort_unstable();
            let median = times[times.len() / 2];
            if median > 0 {
                // Exponential moving average
                self.baseline_ms = (self.baseline_ms * 3 + median) / 4;
            }
        }
    }

    /// Record a new violation as known.
    pub fn record_violation(&mut self, violation: &Violation) {
        self.known_violations.insert(violation.signature.clone());
    }

    /// Check if a violation is novel (not previously seen).
    pub fn is_novel_violation(&self, violation: &Violation) -> bool {
        !self.known_violations.contains(&violation.signature)
    }
}

impl Default for GlobalState {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute the multi-objective fitness score for a session result.
///
/// Fitness = 0.15 * state_coverage
///         + 0.40 * violations
///         + 0.10 * error_diversity
///         + 0.15 * transition_coverage
///         + 0.10 * perf_anomalies
///         + 0.10 * recovery_score
pub fn compute_fitness(result: &SessionResult, global: &GlobalState) -> f64 {
    let state_coverage = compute_state_coverage(result, global);
    let violations = compute_violation_score(result, global);
    let error_diversity = compute_error_diversity(result, global);
    let transition_coverage = compute_transition_coverage(result, global);
    let perf_anomalies = compute_perf_anomalies(result, global);
    let recovery_score = compute_recovery_score(result);

    0.15 * state_coverage
        + 0.40 * violations
        + 0.10 * error_diversity
        + 0.15 * transition_coverage
        + 0.10 * perf_anomalies
        + 0.10 * recovery_score
}

/// State coverage: fraction of known states visited by this chromosome.
fn compute_state_coverage(result: &SessionResult, global: &GlobalState) -> f64 {
    if global.total_known_states == 0 {
        return 0.0;
    }
    let coverage = result.unique_states as f64 / global.total_known_states.max(1) as f64;
    coverage.min(1.0)
}

/// Violation score: heavily rewards novel violations, lesser reward for known ones.
fn compute_violation_score(result: &SessionResult, global: &GlobalState) -> f64 {
    if result.violations.is_empty() {
        return 0.0;
    }

    let mut score = 0.0;
    for v in &result.violations {
        if global.is_novel_violation(v) {
            score += 1.0; // Novel violation: full point
        } else {
            score += 0.1; // Known violation: small reward for reproducibility
        }
    }

    // Normalize: diminishing returns after 5 violations
    let normalized: f64 = if score <= 5.0 {
        score / 5.0
    } else {
        1.0 + (score - 5.0_f64).ln() / 10.0
    };

    normalized.min(2.0) // Cap at 2.0 for extremely productive runs
}

/// Error diversity: fraction of unique error types found.
fn compute_error_diversity(result: &SessionResult, global: &GlobalState) -> f64 {
    if global.total_known_error_types == 0 {
        return 0.0;
    }
    let diversity =
        result.unique_error_types.len() as f64 / global.total_known_error_types.max(1) as f64;
    diversity.min(1.0)
}

/// Transition coverage: fraction of defined transitions exercised.
fn compute_transition_coverage(result: &SessionResult, global: &GlobalState) -> f64 {
    if global.total_defined_transitions == 0 {
        return 0.0;
    }
    let coverage =
        result.transitions_exercised as f64 / global.total_defined_transitions.max(1) as f64;
    coverage.min(1.0)
}

/// Performance anomaly detection: rewards finding slow operations.
fn compute_perf_anomalies(result: &SessionResult, global: &GlobalState) -> f64 {
    if result.operations.is_empty() || global.baseline_ms == 0 {
        return 0.0;
    }

    let threshold = global.baseline_ms * 10; // 10x baseline = anomaly
    let anomaly_count = result
        .operations
        .iter()
        .filter(|o| o.duration_ms > threshold)
        .count();

    if anomaly_count == 0 {
        return 0.0;
    }

    // Find the worst anomaly ratio
    let worst_ratio = result
        .operations
        .iter()
        .map(|o| o.duration_ms as f64 / global.baseline_ms.max(1) as f64)
        .fold(0.0f64, f64::max);

    let base = (anomaly_count as f64 / result.operations.len() as f64).min(1.0);
    let severity = (worst_ratio / 100.0).min(1.0); // Cap at 100x

    (base + severity) / 2.0
}

/// Recovery score: rewards successful recovery after chaos events.
fn compute_recovery_score(result: &SessionResult) -> f64 {
    if result.chaos_events == 0 {
        return 0.5; // Neutral score when no chaos
    }

    result.successful_recoveries as f64 / result.chaos_events.max(1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_result(
        unique_states: usize,
        violations: Vec<Violation>,
        transitions: usize,
    ) -> SessionResult {
        SessionResult {
            unique_states,
            violations,
            unique_error_types: HashSet::new(),
            transitions_exercised: transitions,
            operations: Vec::new(),
            chaos_events: 0,
            successful_recoveries: 0,
            ws_connected: true,
            last_output: String::new(),
            all_output: String::new(),
            states_visited: HashSet::new(),
        }
    }

    #[test]
    fn test_empty_result_low_fitness() {
        let result = SessionResult::empty();
        let global = GlobalState::new();
        let fitness = compute_fitness(&result, &global);
        // Only recovery_score contributes (0.5 * 0.10 = 0.05)
        assert!(fitness < 0.1, "empty result should have low fitness: {}", fitness);
    }

    #[test]
    fn test_violations_dominate_fitness() {
        let result = make_result(
            5,
            vec![Violation {
                invariant_id: "INV-T2".into(),
                description: "panic detected".into(),
                signature: "INV-T2:panic".into(),
            }],
            10,
        );
        let global = GlobalState::new();
        let fitness = compute_fitness(&result, &global);
        assert!(
            fitness > 0.05,
            "violations should increase fitness significantly: {}",
            fitness
        );
    }

    #[test]
    fn test_novel_vs_known_violation() {
        let violation = Violation {
            invariant_id: "INV-T2".into(),
            description: "panic".into(),
            signature: "INV-T2:panic".into(),
        };

        let mut global = GlobalState::new();
        let result_novel = make_result(0, vec![violation.clone()], 0);
        let fitness_novel = compute_fitness(&result_novel, &global);

        global.record_violation(&violation);
        let result_known = make_result(0, vec![violation], 0);
        let fitness_known = compute_fitness(&result_known, &global);

        assert!(
            fitness_novel > fitness_known,
            "novel violation should score higher: {} vs {}",
            fitness_novel,
            fitness_known
        );
    }

    #[test]
    fn test_state_coverage_scaling() {
        let mut global = GlobalState::new();
        global.total_known_states = 10;

        let result_low = make_result(2, vec![], 0);
        let result_high = make_result(8, vec![], 0);

        let fitness_low = compute_fitness(&result_low, &global);
        let fitness_high = compute_fitness(&result_high, &global);

        assert!(
            fitness_high > fitness_low,
            "higher state coverage should score higher: {} vs {}",
            fitness_high,
            fitness_low
        );
    }

    #[test]
    fn test_recovery_score_with_chaos() {
        let result_good = SessionResult {
            chaos_events: 5,
            successful_recoveries: 5,
            ..SessionResult::empty()
        };
        let result_bad = SessionResult {
            chaos_events: 5,
            successful_recoveries: 0,
            ..SessionResult::empty()
        };
        let global = GlobalState::new();

        let fitness_good = compute_fitness(&result_good, &global);
        let fitness_bad = compute_fitness(&result_bad, &global);

        assert!(
            fitness_good > fitness_bad,
            "successful recovery should score higher: {} vs {}",
            fitness_good,
            fitness_bad
        );
    }

    #[test]
    fn test_perf_anomalies() {
        let mut global = GlobalState::new();
        global.baseline_ms = 10;

        let result_normal = SessionResult {
            operations: vec![
                OperationTiming { gene_index: 0, gene_label: "type_line".into(), duration_ms: 15 },
                OperationTiming { gene_index: 1, gene_label: "type_line".into(), duration_ms: 12 },
            ],
            ..SessionResult::empty()
        };
        let result_anomaly = SessionResult {
            operations: vec![
                OperationTiming { gene_index: 0, gene_label: "type_line".into(), duration_ms: 15 },
                OperationTiming { gene_index: 1, gene_label: "type_line".into(), duration_ms: 5000 },
            ],
            ..SessionResult::empty()
        };

        let fitness_normal = compute_fitness(&result_normal, &global);
        let fitness_anomaly = compute_fitness(&result_anomaly, &global);

        assert!(
            fitness_anomaly > fitness_normal,
            "performance anomalies should increase fitness: {} vs {}",
            fitness_anomaly,
            fitness_normal
        );
    }

    #[test]
    fn test_global_state_update() {
        let mut global = GlobalState::new();
        let mut result = SessionResult::empty();
        result.states_visited.insert(1);
        result.states_visited.insert(2);
        result.states_visited.insert(3);
        result.unique_error_types.insert("connection_error".into());
        result.operations.push(OperationTiming {
            gene_index: 0,
            gene_label: "test".into(),
            duration_ms: 50,
        });

        global.update(&result);
        assert_eq!(global.states_discovered.len(), 3);
        assert!(global.total_known_states >= 3);
    }

    #[test]
    fn test_fitness_bounded() {
        // Even with extreme values, fitness should not be NaN or infinite
        let result = SessionResult {
            unique_states: 1000,
            violations: (0..100)
                .map(|i| Violation {
                    invariant_id: format!("INV-{}", i),
                    description: "test".into(),
                    signature: format!("sig-{}", i),
                })
                .collect(),
            unique_error_types: (0..50).map(|i| format!("err-{}", i)).collect(),
            transitions_exercised: 1000,
            operations: vec![OperationTiming {
                gene_index: 0,
                gene_label: "test".into(),
                duration_ms: 999999,
            }],
            chaos_events: 100,
            successful_recoveries: 50,
            ws_connected: true,
            last_output: String::new(),
            all_output: String::new(),
            states_visited: HashSet::new(),
        };
        let global = GlobalState::new();
        let fitness = compute_fitness(&result, &global);
        assert!(fitness.is_finite(), "fitness should be finite: {}", fitness);
        assert!(!fitness.is_nan(), "fitness should not be NaN");
    }
}
