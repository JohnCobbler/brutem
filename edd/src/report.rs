use crate::chromosome::Chromosome;
use crate::invariants::Violation;
use crate::metrics::MetricsTracker;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// A single finding: a violation paired with the chromosome that triggered it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Finding {
    /// The violation that was detected.
    pub violation: Violation,
    /// The chromosome that triggered the violation.
    pub chromosome: Chromosome,
    /// Generation in which it was first found.
    pub generation: usize,
    /// Fitness of the chromosome that found it.
    pub fitness: f64,
}

impl Finding {
    pub fn new(
        violation: Violation,
        chromosome: Chromosome,
        generation: usize,
        fitness: f64,
    ) -> Self {
        Self {
            violation,
            chromosome,
            generation,
            fitness,
        }
    }

    /// Save this finding to a JSON file.
    pub fn save(&self, dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let filename = format!(
            "{}_{}.json",
            self.violation.invariant_id,
            &self.violation.signature[..16.min(self.violation.signature.len())]
        );
        let path = dir.join(sanitize_filename(&filename));
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        std::fs::write(path, json)
    }

    /// Load a finding from a JSON file.
    pub fn load(path: &Path) -> std::io::Result<Self> {
        let json = std::fs::read_to_string(path)?;
        serde_json::from_str(&json)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
    }
}

/// Generate a text report summarizing all findings and metrics.
pub fn generate_report(tracker: &MetricsTracker, findings: &[Finding]) -> String {
    let mut report = String::new();

    // Header
    report.push_str("=".repeat(72).as_str());
    report.push('\n');
    report.push_str("  BRUTEM EDD -- Evolutionary Driven Development Report\n");
    report.push_str("=".repeat(72).as_str());
    report.push('\n');
    report.push('\n');

    // Summary
    report.push_str("SUMMARY\n");
    report.push_str("-".repeat(40).as_str());
    report.push('\n');
    report.push_str(&format!(
        "  Generations completed: {}\n",
        tracker.generations_completed()
    ));
    report.push_str(&format!(
        "  Total findings:        {}\n",
        tracker.total_findings
    ));
    report.push_str(&format!(
        "  Best fitness ever:     {:.4}\n",
        tracker.best_fitness_ever()
    ));
    report.push_str(&format!(
        "  Converged:             {}\n",
        if tracker.has_converged(30) {
            "Yes"
        } else {
            "No"
        }
    ));
    report.push('\n');

    // Findings breakdown by invariant
    if !findings.is_empty() {
        report.push_str("FINDINGS BY INVARIANT\n");
        report.push_str("-".repeat(40).as_str());
        report.push('\n');

        let mut by_invariant: HashMap<String, Vec<&Finding>> = HashMap::new();
        for f in findings {
            by_invariant
                .entry(f.violation.invariant_id.clone())
                .or_default()
                .push(f);
        }

        let mut keys: Vec<&String> = by_invariant.keys().collect();
        keys.sort();

        for key in keys {
            let group = &by_invariant[key];
            report.push_str(&format!("\n  {} ({} finding(s)):\n", key, group.len()));
            for (i, finding) in group.iter().enumerate() {
                report.push_str(&format!(
                    "    {}. [gen {}] {}\n",
                    i + 1,
                    finding.generation,
                    finding.violation.description
                ));
                report.push_str(&format!(
                    "       Chromosome: {} genes, fitness={:.4}\n",
                    finding.chromosome.len(),
                    finding.fitness
                ));
                report.push_str(&format!(
                    "       Signature: {}\n",
                    finding.violation.signature
                ));
            }
        }
        report.push('\n');
    } else {
        report.push_str("FINDINGS: None\n");
        report.push_str("  No invariant violations were detected.\n\n");
    }

    // Fitness progression
    if !tracker.history.is_empty() {
        report.push_str("FITNESS PROGRESSION\n");
        report.push_str("-".repeat(40).as_str());
        report.push('\n');
        report.push_str("  Gen   Mean     Max      Min      New  Diversity\n");

        for m in &tracker.history {
            report.push_str(&format!(
                "  {:4}  {:.4}   {:.4}   {:.4}   {:3}  {:.3}\n",
                m.generation,
                m.mean_fitness,
                m.max_fitness,
                m.min_fitness,
                m.new_findings,
                m.diversity
            ));
        }
        report.push('\n');
    }

    // Convergence analysis
    report.push_str("CONVERGENCE ANALYSIS\n");
    report.push_str("-".repeat(40).as_str());
    report.push('\n');
    if tracker.history.len() >= 2 {
        let first = &tracker.history[0];
        let last = tracker.history.last().unwrap();

        let fitness_delta = last.mean_fitness - first.mean_fitness;
        report.push_str(&format!(
            "  Fitness change:    {:.4} -> {:.4} (delta: {:+.4})\n",
            first.mean_fitness, last.mean_fitness, fitness_delta
        ));
        report.push_str(&format!(
            "  Diversity change:  {:.3} -> {:.3}\n",
            first.diversity, last.diversity
        ));
        report.push_str(&format!(
            "  State coverage:    {} -> {}\n",
            first.state_coverage, last.state_coverage
        ));
    }
    report.push_str(&format!(
        "  Stale generations: {}\n",
        tracker.generations_without_findings
    ));
    report.push('\n');

    report.push_str("=".repeat(72).as_str());
    report.push('\n');
    report.push_str("  End of report\n");
    report.push_str("=".repeat(72).as_str());
    report.push('\n');

    report
}

/// Generate a report from findings in a directory.
pub fn report_from_directory(findings_dir: &Path) -> String {
    let mut findings = Vec::new();

    if let Ok(entries) = std::fs::read_dir(findings_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().map(|e| e == "json").unwrap_or(false) {
                if let Ok(finding) = Finding::load(&path) {
                    findings.push(finding);
                }
            }
        }
    }

    findings.sort_by_key(|f| f.generation);

    let mut report = String::new();
    report.push_str("=".repeat(72).as_str());
    report.push('\n');
    report.push_str("  BRUTEM EDD -- Findings Report\n");
    report.push_str("=".repeat(72).as_str());
    report.push('\n');
    report.push('\n');

    report.push_str(&format!("Total findings: {}\n\n", findings.len()));

    if findings.is_empty() {
        report.push_str("No findings to report.\n");
    } else {
        let mut by_invariant: HashMap<String, Vec<&Finding>> = HashMap::new();
        for f in &findings {
            by_invariant
                .entry(f.violation.invariant_id.clone())
                .or_default()
                .push(f);
        }

        let mut keys: Vec<&String> = by_invariant.keys().collect();
        keys.sort();

        for key in keys {
            let group = &by_invariant[key];
            report.push_str(&format!("{} ({} finding(s)):\n", key, group.len()));
            for (i, finding) in group.iter().enumerate() {
                report.push_str(&format!(
                    "  {}. [gen {}] {}\n",
                    i + 1,
                    finding.generation,
                    finding.violation.description
                ));
                report.push_str(&format!(
                    "     Chromosome length: {}\n",
                    finding.chromosome.len()
                ));
            }
            report.push('\n');
        }
    }

    report.push_str("=".repeat(72).as_str());
    report.push('\n');

    report
}

/// Sanitize a filename by replacing problematic characters.
fn sanitize_filename(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '.' || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chromosome::Chromosome;
    use crate::fitness::SessionResult;
    use crate::gene::Gene;
    use crate::metrics::MetricsTracker;

    #[test]
    fn test_generate_report_no_findings() {
        let tracker = MetricsTracker::new();
        let findings: Vec<Finding> = vec![];
        let report = generate_report(&tracker, &findings);
        assert!(report.contains("BRUTEM EDD"));
        assert!(report.contains("No invariant violations"));
    }

    #[test]
    fn test_generate_report_with_findings() {
        let mut tracker = MetricsTracker::new();
        let scored = vec![(Chromosome::new(vec![Gene::TypeLine("a".into())]), 0.5)];
        let results = vec![SessionResult {
            violations: vec![Violation {
                invariant_id: "INV-T2".into(),
                description: "panic detected".into(),
                signature: "INV-T2:panic".into(),
            }],
            ..SessionResult::empty()
        }];
        tracker.record_generation(0, &scored, &results);

        let findings = vec![Finding::new(
            Violation {
                invariant_id: "INV-T2".into(),
                description: "panic detected".into(),
                signature: "INV-T2:panic".into(),
            },
            Chromosome::new(vec![Gene::TypeLine("trigger".into())]),
            0,
            0.8,
        )];

        let report = generate_report(&tracker, &findings);
        assert!(report.contains("INV-T2"));
        assert!(report.contains("panic detected"));
        assert!(report.contains("1 finding"));
    }

    #[test]
    fn test_finding_save_and_load() {
        let finding = Finding::new(
            Violation {
                invariant_id: "INV-T3".into(),
                description: "FFFD found".into(),
                signature: "INV-T3:fffd:abc123".into(),
            },
            Chromosome::new(vec![Gene::TypeLine("test".into())]),
            5,
            0.75,
        );

        let dir = std::env::temp_dir().join("edd_test_findings");
        finding.save(&dir).unwrap();

        // Find the saved file
        let entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert!(!entries.is_empty());

        let loaded = Finding::load(&entries[0].path()).unwrap();
        assert_eq!(loaded.violation.invariant_id, "INV-T3");
        assert_eq!(loaded.generation, 5);
        assert_eq!(loaded.chromosome.len(), 1);

        // Cleanup
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sanitize_filename() {
        assert_eq!(sanitize_filename("INV-T2_abc.json"), "INV-T2_abc.json");
        assert_eq!(
            sanitize_filename("INV-T2:panic:123"),
            "INV-T2_panic_123"
        );
        assert_eq!(
            sanitize_filename("bad/file\\name"),
            "bad_file_name"
        );
    }

    #[test]
    fn test_report_from_empty_directory() {
        let dir = std::env::temp_dir().join("edd_empty_findings");
        let _ = std::fs::create_dir_all(&dir);
        let report = report_from_directory(&dir);
        assert!(report.contains("No findings to report"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_report_from_directory_with_findings() {
        let dir = std::env::temp_dir().join("edd_report_test");
        let _ = std::fs::remove_dir_all(&dir);

        let finding = Finding::new(
            Violation {
                invariant_id: "INV-D1".into(),
                description: "orphaned messages".into(),
                signature: "INV-D1:orphan:abc".into(),
            },
            Chromosome::new(vec![Gene::TypeLine("test".into())]),
            3,
            0.6,
        );
        finding.save(&dir).unwrap();

        let report = report_from_directory(&dir);
        assert!(report.contains("INV-D1"));
        assert!(report.contains("orphaned messages"));
        assert!(report.contains("1"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
