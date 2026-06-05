use crate::observer::ObservedState;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// A detected invariant violation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Violation {
    /// Invariant identifier (e.g., "INV-D1", "INV-T2").
    pub invariant_id: String,
    /// Human-readable description of what was violated.
    pub description: String,
    /// Unique signature for deduplication.
    pub signature: String,
}

impl Violation {
    fn new(id: &str, description: String) -> Self {
        let mut hasher = DefaultHasher::new();
        id.hash(&mut hasher);
        description.hash(&mut hasher);
        let sig = format!("{}:{:016x}", id, hasher.finish());
        Self {
            invariant_id: id.to_string(),
            description,
            signature: sig,
        }
    }
}

/// Checker that verifies brutem invariants against both the database and WS output.
pub struct InvariantChecker {
    /// Path to the brutem SQLite database file.
    pub db_path: String,
}

impl InvariantChecker {
    pub fn new(db_path: &str) -> Self {
        Self {
            db_path: db_path.to_string(),
        }
    }

    /// Run all invariant checks and return any violations found.
    pub fn check_all(&self, ws_output: &str, observed: &ObservedState) -> Vec<Violation> {
        let mut violations = Vec::new();

        // Database invariants
        if let Ok(conn) = Connection::open(&self.db_path) {
            violations.extend(self.check_inv_d1(&conn));
            violations.extend(self.check_inv_d2(&conn));
            violations.extend(self.check_inv_d3(&conn));
            violations.extend(self.check_inv_d8(&conn));
        }
        // If we can't open the DB, that's not necessarily a violation (DB might not exist yet)

        // Output invariants
        violations.extend(Self::check_inv_t2(ws_output));
        violations.extend(Self::check_inv_t3(ws_output));

        // State-based invariants
        violations.extend(Self::check_state_invariants(observed));

        violations
    }

    /// Run only the output-based invariant checks (no DB access needed).
    pub fn check_output_only(ws_output: &str, observed: &ObservedState) -> Vec<Violation> {
        let mut violations = Vec::new();
        violations.extend(Self::check_inv_t2(ws_output));
        violations.extend(Self::check_inv_t3(ws_output));
        violations.extend(Self::check_state_invariants(observed));
        violations
    }

    /// INV-D1: Every message has a valid chat_id.
    /// Uses LEFT JOIN to find orphaned messages.
    fn check_inv_d1(&self, conn: &Connection) -> Vec<Violation> {
        let mut violations = Vec::new();

        let result = conn.query_row(
            "SELECT COUNT(*) FROM messages m LEFT JOIN chats c ON m.chat_id = c.id WHERE c.id IS NULL",
            [],
            |row| row.get::<_, i64>(0),
        );

        match result {
            Ok(count) if count > 0 => {
                violations.push(Violation::new(
                    "INV-D1",
                    format!(
                        "Found {} orphaned message(s) with no matching chat_id",
                        count
                    ),
                ));
            }
            Err(e) => {
                violations.push(Violation::new(
                    "INV-D1",
                    format!("Failed to check orphaned messages: {}", e),
                ));
            }
            _ => {}
        }

        violations
    }

    /// INV-D2: All message roles are one of 'user', 'assistant', 'system'.
    fn check_inv_d2(&self, conn: &Connection) -> Vec<Violation> {
        let mut violations = Vec::new();

        let result = conn.query_row(
            "SELECT COUNT(*) FROM messages WHERE role NOT IN ('user', 'assistant', 'system')",
            [],
            |row| row.get::<_, i64>(0),
        );

        match result {
            Ok(count) if count > 0 => {
                // Get the actual invalid roles for the report
                let mut stmt = conn
                    .prepare("SELECT DISTINCT role FROM messages WHERE role NOT IN ('user', 'assistant', 'system')")
                    .unwrap();
                let bad_roles: Vec<String> = stmt
                    .query_map([], |row| row.get::<_, String>(0))
                    .unwrap()
                    .filter_map(|r| r.ok())
                    .collect();

                violations.push(Violation::new(
                    "INV-D2",
                    format!(
                        "Found {} message(s) with invalid roles: {:?}",
                        count, bad_roles
                    ),
                ));
            }
            Err(e) => {
                violations.push(Violation::new(
                    "INV-D2",
                    format!("Failed to check message roles: {}", e),
                ));
            }
            _ => {}
        }

        violations
    }

    /// INV-D3: Timestamps monotonically increase within each chat.
    fn check_inv_d3(&self, conn: &Connection) -> Vec<Violation> {
        let mut violations = Vec::new();

        // Get all chat IDs
        let mut chat_stmt = conn.prepare("SELECT id FROM chats").unwrap();
        let chat_ids: Vec<i64> = chat_stmt
            .query_map([], |row| row.get::<_, i64>(0))
            .unwrap()
            .filter_map(|r| r.ok())
            .collect();

        for chat_id in chat_ids {
            let result = conn.query_row(
                "SELECT COUNT(*) FROM (
                    SELECT created_at, LAG(created_at) OVER (ORDER BY id) as prev_at
                    FROM messages
                    WHERE chat_id = ?1
                ) WHERE prev_at IS NOT NULL AND created_at < prev_at",
                params![chat_id],
                |row| row.get::<_, i64>(0),
            );

            match result {
                Ok(count) if count > 0 => {
                    violations.push(Violation::new(
                        "INV-D3",
                        format!(
                            "Chat {} has {} non-monotonic timestamp(s) in messages",
                            chat_id, count
                        ),
                    ));
                }
                Err(e) => {
                    violations.push(Violation::new(
                        "INV-D3",
                        format!(
                            "Failed to check timestamp monotonicity for chat {}: {}",
                            chat_id, e
                        ),
                    ));
                }
                _ => {}
            }
        }

        violations
    }

    /// INV-D8: PRAGMA integrity_check passes.
    fn check_inv_d8(&self, conn: &Connection) -> Vec<Violation> {
        let mut violations = Vec::new();

        let result = conn.query_row("PRAGMA integrity_check", [], |row| {
            row.get::<_, String>(0)
        });

        match result {
            Ok(ref s) if s == "ok" => {}
            Ok(msg) => {
                violations.push(Violation::new(
                    "INV-D8",
                    format!("Database integrity check failed: {}", msg),
                ));
            }
            Err(e) => {
                violations.push(Violation::new(
                    "INV-D8",
                    format!("Failed to run integrity check: {}", e),
                ));
            }
        }

        violations
    }

    /// INV-T2: No "panic" or "thread '" substring in WS output.
    fn check_inv_t2(ws_output: &str) -> Vec<Violation> {
        let mut violations = Vec::new();
        let lower = ws_output.to_lowercase();

        if lower.contains("panic") {
            // Extract context around the panic
            if let Some(pos) = lower.find("panic") {
                let start = pos.saturating_sub(50);
                let end = (pos + 100).min(ws_output.len());
                let context: String = ws_output.chars().skip(start).take(end - start).collect();
                violations.push(Violation::new(
                    "INV-T2",
                    format!("Panic detected in output near: ...{}...", context),
                ));
            }
        }

        if ws_output.contains("thread '") {
            if let Some(pos) = ws_output.find("thread '") {
                let start = pos.saturating_sub(20);
                let end = (pos + 80).min(ws_output.len());
                let context: String = ws_output.chars().skip(start).take(end - start).collect();
                violations.push(Violation::new(
                    "INV-T2",
                    format!("Thread panic detected in output: ...{}...", context),
                ));
            }
        }

        violations
    }

    /// INV-T3: No U+FFFD replacement character in output.
    fn check_inv_t3(ws_output: &str) -> Vec<Violation> {
        let mut violations = Vec::new();

        let fffd_count = ws_output.chars().filter(|&c| c == '\u{FFFD}').count();
        if fffd_count > 0 {
            violations.push(Violation::new(
                "INV-T3",
                format!(
                    "Found {} U+FFFD replacement character(s) in output, indicating UTF-8 corruption",
                    fffd_count
                ),
            ));
        }

        violations
    }

    /// Additional state-based invariants derived from observed session state.
    fn check_state_invariants(observed: &ObservedState) -> Vec<Violation> {
        let mut violations = Vec::new();

        // Check for contradictory state: prompt visible while generating
        if observed.prompt_visible && observed.generating {
            violations.push(Violation::new(
                "INV-S1",
                "Contradictory state: prompt visible while generating".to_string(),
            ));
        }

        violations
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inv_t2_no_panic() {
        let violations = InvariantChecker::check_inv_t2("normal output here");
        assert!(violations.is_empty());
    }

    #[test]
    fn test_inv_t2_panic_detected() {
        let violations =
            InvariantChecker::check_inv_t2("something went wrong: thread 'main' panicked at ...");
        assert!(!violations.is_empty());
        assert!(violations
            .iter()
            .any(|v| v.invariant_id == "INV-T2"));
    }

    #[test]
    fn test_inv_t2_thread_panic() {
        let violations =
            InvariantChecker::check_inv_t2("error: thread 'tokio-runtime-worker' panicked");
        assert!(!violations.is_empty());
    }

    #[test]
    fn test_inv_t3_no_fffd() {
        let violations = InvariantChecker::check_inv_t3("clean utf8 output");
        assert!(violations.is_empty());
    }

    #[test]
    fn test_inv_t3_fffd_detected() {
        let violations = InvariantChecker::check_inv_t3("corrupted \u{FFFD} data");
        assert!(!violations.is_empty());
        assert!(violations
            .iter()
            .any(|v| v.invariant_id == "INV-T3"));
    }

    #[test]
    fn test_inv_t3_multiple_fffd() {
        let violations =
            InvariantChecker::check_inv_t3("bad \u{FFFD} very \u{FFFD} bad \u{FFFD}");
        assert_eq!(violations.len(), 1);
        assert!(violations[0].description.contains("3"));
    }

    #[test]
    fn test_inv_d1_clean_db() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE chats (id INTEGER PRIMARY KEY);
             CREATE TABLE messages (id INTEGER PRIMARY KEY, chat_id INTEGER, role TEXT, content TEXT, created_at TEXT);
             INSERT INTO chats VALUES (1);
             INSERT INTO messages VALUES (1, 1, 'user', 'hello', '2025-01-01');",
        )
        .unwrap();

        let checker = InvariantChecker::new(":memory:");
        let violations = checker.check_inv_d1(&conn);
        assert!(violations.is_empty());
    }

    #[test]
    fn test_inv_d1_orphaned_message() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE chats (id INTEGER PRIMARY KEY);
             CREATE TABLE messages (id INTEGER PRIMARY KEY, chat_id INTEGER, role TEXT, content TEXT, created_at TEXT);
             INSERT INTO messages VALUES (1, 999, 'user', 'orphaned', '2025-01-01');",
        )
        .unwrap();

        let checker = InvariantChecker::new(":memory:");
        let violations = checker.check_inv_d1(&conn);
        assert!(!violations.is_empty());
        assert!(violations[0].invariant_id == "INV-D1");
    }

    #[test]
    fn test_inv_d2_valid_roles() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE messages (id INTEGER PRIMARY KEY, chat_id INTEGER, role TEXT, content TEXT);
             INSERT INTO messages VALUES (1, 1, 'user', 'a');
             INSERT INTO messages VALUES (2, 1, 'assistant', 'b');
             INSERT INTO messages VALUES (3, 1, 'system', 'c');",
        )
        .unwrap();

        let checker = InvariantChecker::new(":memory:");
        let violations = checker.check_inv_d2(&conn);
        assert!(violations.is_empty());
    }

    #[test]
    fn test_inv_d2_invalid_role() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE messages (id INTEGER PRIMARY KEY, chat_id INTEGER, role TEXT, content TEXT);
             INSERT INTO messages VALUES (1, 1, 'user', 'a');
             INSERT INTO messages VALUES (2, 1, 'hacker', 'b');",
        )
        .unwrap();

        let checker = InvariantChecker::new(":memory:");
        let violations = checker.check_inv_d2(&conn);
        assert!(!violations.is_empty());
        assert!(violations[0].invariant_id == "INV-D2");
    }

    #[test]
    fn test_inv_d8_clean_db() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch("CREATE TABLE test (id INTEGER PRIMARY KEY);")
            .unwrap();

        let checker = InvariantChecker::new(":memory:");
        let violations = checker.check_inv_d8(&conn);
        assert!(violations.is_empty());
    }

    #[test]
    fn test_state_invariant_contradictory() {
        let observed = ObservedState {
            prompt_visible: true,
            generating: true,
            error_messages: vec![],
            last_command: None,
            ws_connected: true,
            server_alive: true,
        };
        let violations = InvariantChecker::check_state_invariants(&observed);
        assert!(!violations.is_empty());
        assert!(violations[0].invariant_id == "INV-S1");
    }

    #[test]
    fn test_state_invariant_normal() {
        let observed = ObservedState {
            prompt_visible: true,
            generating: false,
            error_messages: vec![],
            last_command: None,
            ws_connected: true,
            server_alive: true,
        };
        let violations = InvariantChecker::check_state_invariants(&observed);
        assert!(violations.is_empty());
    }

    #[test]
    fn test_violation_signature_deterministic() {
        let v1 = Violation::new("INV-T2", "panic detected".to_string());
        let v2 = Violation::new("INV-T2", "panic detected".to_string());
        assert_eq!(v1.signature, v2.signature);
    }

    #[test]
    fn test_violation_different_descriptions_different_signatures() {
        let v1 = Violation::new("INV-T2", "panic A".to_string());
        let v2 = Violation::new("INV-T2", "panic B".to_string());
        assert_ne!(v1.signature, v2.signature);
    }

    #[test]
    fn test_check_output_only() {
        let observed = ObservedState {
            prompt_visible: false,
            generating: false,
            error_messages: vec![],
            last_command: None,
            ws_connected: true,
            server_alive: true,
        };
        let violations = InvariantChecker::check_output_only("clean output", &observed);
        assert!(violations.is_empty());
    }
}
