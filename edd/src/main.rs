#![allow(dead_code)]

mod chromosome;
mod crossover;
mod fitness;
mod gene;
mod invariants;
mod metrics;
mod mutation;
mod observer;
mod population;
mod report;
mod reset;
mod runner;
mod selection;

use crate::chromosome::Chromosome;
use crate::crossover::maybe_crossover;
use crate::fitness::{compute_fitness, GlobalState};
use crate::invariants::InvariantChecker;
use crate::metrics::MetricsTracker;
use crate::mutation::mutate;
use crate::population::Population;
use crate::report::Finding;
use crate::reset::Config;
use crate::selection::select_parents;
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "brutem-edd")]
#[command(about = "Evolutionary Driven Development engine for brutem")]
#[command(version = "0.1.0")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run the full evolutionary testing loop.
    Evolve {
        /// Path to the brutem binary.
        #[arg(long)]
        binary: String,

        /// Port for brutem to listen on.
        #[arg(long, default_value_t = 19090)]
        port: u16,

        /// Population size.
        #[arg(long, default_value_t = 30)]
        population: usize,

        /// Maximum number of generations.
        #[arg(long, default_value_t = 100)]
        max_generations: usize,

        /// Per-gene mutation rate (0.0 to 1.0).
        #[arg(long, default_value_t = 0.15)]
        mutation_rate: f64,

        /// Enable chaos genes (KillServer, BlockOllama, FillDisk, etc.)
        #[arg(long, default_value_t = false)]
        chaos: bool,

        /// Ollama URL.
        #[arg(long, default_value = "http://localhost:11434")]
        ollama: String,

        /// Directory to store findings.
        #[arg(long, default_value = "findings")]
        findings_dir: String,

        /// Working directory for brutem instances.
        #[arg(long, default_value = "/tmp/edd_brutem")]
        work_dir: String,

        /// Crossover rate (0.0 to 1.0).
        #[arg(long, default_value_t = 0.7)]
        crossover_rate: f64,

        /// Convergence threshold: stop after this many generations without findings.
        #[arg(long, default_value_t = 30)]
        convergence: usize,

        /// Elitism: number of top individuals to carry forward unchanged.
        #[arg(long, default_value_t = 2)]
        elitism: usize,

        /// Immigration rate: fraction of population replaced with fresh random each generation.
        #[arg(long, default_value_t = 0.10)]
        immigration_rate: f64,
    },

    /// Replay a finding against a live brutem instance.
    Replay {
        /// Path to the brutem binary.
        #[arg(long)]
        binary: String,

        /// Path to the finding JSON file.
        #[arg(long)]
        finding: String,

        /// Port for brutem.
        #[arg(long, default_value_t = 19091)]
        port: u16,

        /// Ollama URL.
        #[arg(long, default_value = "http://localhost:11434")]
        ollama: String,

        /// Working directory for brutem.
        #[arg(long, default_value = "/tmp/edd_replay")]
        work_dir: String,
    },

    /// Generate a report from findings in a directory.
    Report {
        /// Path to the findings directory.
        #[arg(long, default_value = "findings")]
        findings_dir: String,
    },
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::Evolve {
            binary,
            port,
            population: pop_size,
            max_generations,
            mutation_rate,
            chaos,
            ollama,
            findings_dir,
            work_dir,
            crossover_rate,
            convergence,
            elitism,
            immigration_rate,
        } => {
            run_evolve(
                &binary,
                port,
                pop_size,
                max_generations,
                mutation_rate,
                chaos,
                &ollama,
                &findings_dir,
                &work_dir,
                crossover_rate,
                convergence,
                elitism,
                immigration_rate,
            )
            .await;
        }
        Commands::Replay {
            binary,
            finding,
            port,
            ollama,
            work_dir,
        } => {
            run_replay(&binary, &finding, port, &ollama, &work_dir).await;
        }
        Commands::Report { findings_dir } => {
            run_report(&findings_dir);
        }
    }
}

async fn run_evolve(
    binary: &str,
    port: u16,
    pop_size: usize,
    max_generations: usize,
    mutation_rate: f64,
    chaos: bool,
    ollama: &str,
    findings_dir: &str,
    work_dir: &str,
    crossover_rate: f64,
    convergence_threshold: usize,
    elitism: usize,
    immigration_rate: f64,
) {
    eprintln!("=== BRUTEM EDD: Evolutionary Driven Development ===");
    eprintln!("  Binary:          {}", binary);
    eprintln!("  Port:            {}", port);
    eprintln!("  Population:      {}", pop_size);
    eprintln!("  Max generations: {}", max_generations);
    eprintln!("  Mutation rate:   {}", mutation_rate);
    eprintln!("  Crossover rate:  {}", crossover_rate);
    eprintln!("  Chaos:           {}", chaos);
    eprintln!("  Ollama:          {}", ollama);
    eprintln!("  Convergence:     {} gens without findings", convergence_threshold);
    eprintln!();

    let config = Config {
        binary_path: binary.to_string(),
        port,
        ollama_url: ollama.to_string(),
        work_dir: work_dir.to_string(),
    };

    let findings_path = PathBuf::from(findings_dir);
    std::fs::create_dir_all(&findings_path).expect("Failed to create findings directory");

    let invariant_checker = InvariantChecker::new(&config.db_path());
    let mut global_state = GlobalState::new();
    let mut metrics_tracker = MetricsTracker::new();
    let mut all_findings: Vec<Finding> = Vec::new();
    let mut rng = rand::thread_rng();

    // Step 1: Seed population
    eprintln!("[edd] Seeding population of {} chromosomes...", pop_size);
    let mut population = Population::seed(pop_size, chaos);
    eprintln!("[edd] Population seeded: {} adversarial + {} random",
        (pop_size * 30) / 100,
        pop_size - (pop_size * 30) / 100
    );

    // Step 2: Evolutionary loop
    for gen in 0..max_generations {
        eprintln!("\n[edd] === Generation {} ===", gen);

        // 2a: Reset brutem
        let mut child = match reset::reset_brutem(&config, None).await {
            Ok(child) => child,
            Err(e) => {
                eprintln!("[edd] FATAL: Failed to reset brutem: {}", e);
                break;
            }
        };

        // 2b: Evaluate all chromosomes
        let mut scored: Vec<(Chromosome, f64)> = Vec::with_capacity(pop_size);
        let mut session_results: Vec<crate::fitness::SessionResult> = Vec::with_capacity(pop_size);

        for (i, chromosome) in population.chromosomes.iter().enumerate() {
            eprintln!(
                "[edd]   Evaluating chromosome {}/{} ({} genes)...",
                i + 1,
                population.len(),
                chromosome.len()
            );

            let result = runner::run_session(chromosome, &config, &invariant_checker).await;

            // If brutem died, try to restart for next chromosome
            if !result.ws_connected && i < population.len() - 1 {
                eprintln!("[edd]   Session ended with WS disconnected, restarting brutem...");
                match reset::reset_brutem(&config, Some(&mut child)).await {
                    Ok(new_child) => {
                        child = new_child;
                    }
                    Err(e) => {
                        eprintln!("[edd]   Failed to restart brutem: {}", e);
                        // Continue with remaining chromosomes, they'll fail too but
                        // we want their fitness scores
                    }
                }
            }

            let fitness_score = compute_fitness(&result, &global_state);

            if !result.violations.is_empty() {
                eprintln!(
                    "[edd]   Found {} violation(s)! fitness={:.4}",
                    result.violations.len(),
                    fitness_score
                );
            }

            scored.push((chromosome.clone(), fitness_score));
            session_results.push(result);
        }

        // 2c: Update global state
        for result in &session_results {
            global_state.update(result);
        }

        // 2d: Track findings
        let _gen_new_findings = track_findings(
            &scored,
            &session_results,
            gen,
            &mut global_state,
            &mut all_findings,
            &findings_path,
        );

        // 2e: Record and print metrics
        let metrics = metrics_tracker.record_generation(gen, &scored, &session_results);
        MetricsTracker::print_generation_summary(&metrics);

        // 2f: Check convergence
        if metrics_tracker.has_converged(convergence_threshold) {
            eprintln!(
                "\n[edd] CONVERGED: {} generations without new findings. Stopping.",
                convergence_threshold
            );
            break;
        }

        // 2g: Selection + crossover + mutation to create next generation
        // Sort by fitness (descending)
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut next_gen: Vec<Chromosome> = Vec::with_capacity(pop_size);

        // Elitism: carry forward top individuals unchanged
        let elite_count = elitism.min(scored.len());
        for i in 0..elite_count {
            next_gen.push(scored[i].0.clone());
        }

        // Fill the rest through selection + crossover + mutation
        while next_gen.len() < pop_size {
            let (parent1, parent2) = select_parents(&scored, 5, &mut rng);
            let (child1, child2) = maybe_crossover(&parent1, &parent2, crossover_rate, &mut rng);
            let mutant1 = mutate(&child1, mutation_rate, chaos, &mut rng);
            let mutant2 = mutate(&child2, mutation_rate, chaos, &mut rng);
            next_gen.push(mutant1);
            if next_gen.len() < pop_size {
                next_gen.push(mutant2);
            }
        }

        // Truncate to exact size
        next_gen.truncate(pop_size);

        // 2h: Inject immigrants
        population.replace(next_gen);
        let immigrant_count = (pop_size as f64 * immigration_rate).ceil() as usize;
        population.inject_immigrants(immigrant_count, chaos, &mut rng);

        // Clean up brutem for next generation
        let _ = reset::kill_brutem(&child);
        let _ = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            child.wait(),
        )
        .await;
    }

    // Final report
    eprintln!("\n{}", "=".repeat(72));
    let final_report = report::generate_report(&metrics_tracker, &all_findings);
    println!("{}", final_report);

    // Save report to file
    let report_path = findings_path.join("REPORT.txt");
    if let Err(e) = std::fs::write(&report_path, &final_report) {
        eprintln!("[edd] Failed to save report: {}", e);
    } else {
        eprintln!("[edd] Report saved to: {}", report_path.display());
    }
}

/// Track new findings from a generation's results.
/// Returns the number of new (novel) findings found.
fn track_findings(
    scored: &[(Chromosome, f64)],
    results: &[crate::fitness::SessionResult],
    generation: usize,
    global_state: &mut GlobalState,
    all_findings: &mut Vec<Finding>,
    findings_dir: &Path,
) -> usize {
    let mut new_count = 0;

    for (i, result) in results.iter().enumerate() {
        for violation in &result.violations {
            if global_state.is_novel_violation(violation) {
                global_state.record_violation(violation);

                let finding = Finding::new(
                    violation.clone(),
                    scored[i].0.clone(),
                    generation,
                    scored[i].1,
                );

                // Save to disk
                if let Err(e) = finding.save(findings_dir) {
                    eprintln!(
                        "[edd] Failed to save finding {}: {}",
                        violation.invariant_id, e
                    );
                } else {
                    eprintln!(
                        "[edd] NEW FINDING: {} - {}",
                        violation.invariant_id, violation.description
                    );
                }

                all_findings.push(finding);
                new_count += 1;
            }
        }
    }

    new_count
}

async fn run_replay(binary: &str, finding_path: &str, port: u16, ollama: &str, work_dir: &str) {
    eprintln!("=== BRUTEM EDD: Replay Mode ===");
    eprintln!("  Finding: {}", finding_path);

    // Load finding
    let finding = match Finding::load(Path::new(finding_path)) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("Failed to load finding: {}", e);
            std::process::exit(1);
        }
    };

    eprintln!(
        "  Invariant:  {}",
        finding.violation.invariant_id
    );
    eprintln!(
        "  Description: {}",
        finding.violation.description
    );
    eprintln!(
        "  Chromosome:  {} genes",
        finding.chromosome.len()
    );
    eprintln!();

    let config = Config {
        binary_path: binary.to_string(),
        port,
        ollama_url: ollama.to_string(),
        work_dir: work_dir.to_string(),
    };

    let invariant_checker = InvariantChecker::new(&config.db_path());

    // Start brutem
    let mut child = match reset::reset_brutem(&config, None).await {
        Ok(child) => child,
        Err(e) => {
            eprintln!("Failed to start brutem: {}", e);
            std::process::exit(1);
        }
    };

    // Run the chromosome
    eprintln!("[replay] Running chromosome...");
    let result = runner::run_session(&finding.chromosome, &config, &invariant_checker).await;

    // Report
    eprintln!("\n[replay] === Results ===");
    eprintln!("  States visited: {}", result.unique_states);
    eprintln!("  Violations:     {}", result.violations.len());
    eprintln!("  WS connected:   {}", result.ws_connected);

    if result.violations.is_empty() {
        eprintln!("\n[replay] No violations reproduced.");
        eprintln!("  The original finding may have been fixed or is non-deterministic.");
    } else {
        eprintln!("\n[replay] Violations reproduced:");
        for v in &result.violations {
            eprintln!("  - {}: {}", v.invariant_id, v.description);
        }
    }

    // Cleanup
    let _ = reset::kill_brutem(&child);
    let _ = child.wait().await;
}

fn run_report(findings_dir: &str) {
    let path = Path::new(findings_dir);
    if !path.exists() {
        eprintln!("Findings directory does not exist: {}", findings_dir);
        std::process::exit(1);
    }

    let report = report::report_from_directory(path);
    println!("{}", report);
}
