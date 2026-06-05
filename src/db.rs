use std::sync::{Arc, Mutex};

use rusqlite::{params, Connection};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS chats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL DEFAULT 'untitled',
    model TEXT NOT NULL,
    system_prompt TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK(role IN ('user','assistant','system')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
";

pub struct Chat {
    pub id: i64,
    pub title: String,
    pub model: String,
    pub system_prompt: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

pub struct DbMessage {
    pub role: String,
    pub content: String,
}

/// SQLite persistence handle. Clone + Send + Sync.
/// All methods are sync — lock the mutex, run SQL, return.
#[derive(Clone)]
pub struct DbHandle {
    conn: Arc<Mutex<Connection>>,
}

impl DbHandle {
    pub fn new(path: &str) -> Self {
        let conn = Connection::open(path).expect("Failed to open database");
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;")
            .expect("Failed to set pragmas");
        conn.execute_batch(SCHEMA)
            .expect("Failed to create tables");
        DbHandle {
            conn: Arc::new(Mutex::new(conn)),
        }
    }

    pub fn create_chat(&self, model: &str, system_prompt: Option<&str>) -> i64 {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO chats (model, system_prompt) VALUES (?1, ?2)",
            params![model, system_prompt],
        )
        .expect("Failed to create chat");
        conn.last_insert_rowid()
    }

    pub fn save_message(&self, chat_id: i64, role: &str, content: &str) {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO messages (chat_id, role, content) VALUES (?1, ?2, ?3)",
            params![chat_id, role, content],
        )
        .expect("Failed to save message");
        conn.execute(
            "UPDATE chats SET updated_at = datetime('now') WHERE id = ?1",
            params![chat_id],
        )
        .expect("Failed to update chat timestamp");
    }

    pub fn list_chats(&self) -> Vec<Chat> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn
            .prepare("SELECT id, title, model, system_prompt, created_at, updated_at FROM chats ORDER BY updated_at DESC")
            .expect("Failed to prepare list_chats");
        stmt.query_map([], |row| {
            Ok(Chat {
                id: row.get(0)?,
                title: row.get(1)?,
                model: row.get(2)?,
                system_prompt: row.get(3)?,
                created_at: row.get(4)?,
                updated_at: row.get(5)?,
            })
        })
        .expect("Failed to query chats")
        .filter_map(|r| r.ok())
        .collect()
    }

    pub fn get_chat(&self, chat_id: i64) -> Option<Chat> {
        let conn = self.conn.lock().unwrap();
        conn.query_row(
            "SELECT id, title, model, system_prompt, created_at, updated_at FROM chats WHERE id = ?1",
            params![chat_id],
            |row| {
                Ok(Chat {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    model: row.get(2)?,
                    system_prompt: row.get(3)?,
                    created_at: row.get(4)?,
                    updated_at: row.get(5)?,
                })
            },
        )
        .ok()
    }

    pub fn load_messages(&self, chat_id: i64) -> Vec<DbMessage> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn
            .prepare("SELECT role, content FROM messages WHERE chat_id = ?1 ORDER BY id")
            .expect("Failed to prepare load_messages");
        stmt.query_map(params![chat_id], |row| {
            Ok(DbMessage {
                role: row.get(0)?,
                content: row.get(1)?,
            })
        })
        .expect("Failed to query messages")
        .filter_map(|r| r.ok())
        .collect()
    }

    pub fn delete_chat(&self, chat_id: i64) -> bool {
        let conn = self.conn.lock().unwrap();
        let rows = conn
            .execute("DELETE FROM chats WHERE id = ?1", params![chat_id])
            .expect("Failed to delete chat");
        rows > 0
    }

    pub fn update_system_prompt(&self, chat_id: i64, system_prompt: Option<&str>) {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE chats SET system_prompt = ?1 WHERE id = ?2",
            params![system_prompt, chat_id],
        )
        .expect("Failed to update system prompt");
    }

    pub fn update_chat_title(&self, chat_id: i64, title: &str) {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE chats SET title = ?1 WHERE id = ?2",
            params![title, chat_id],
        )
        .expect("Failed to update chat title");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_db() -> DbHandle {
        DbHandle::new(":memory:")
    }

    #[test]
    fn test_create_chat() {
        let db = test_db();
        let id = db.create_chat("llama3.2", None);
        assert!(id > 0);
        let id2 = db.create_chat("phi3", Some("You are helpful."));
        assert_eq!(id2, id + 1);
    }

    #[test]
    fn test_save_and_load_messages() {
        let db = test_db();
        let chat_id = db.create_chat("llama3.2", None);
        db.save_message(chat_id, "user", "hello");
        db.save_message(chat_id, "assistant", "hi there");
        db.save_message(chat_id, "user", "how are you?");

        let msgs = db.load_messages(chat_id);
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].content, "hello");
        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].content, "hi there");
        assert_eq!(msgs[2].role, "user");
        assert_eq!(msgs[2].content, "how are you?");
    }

    #[test]
    fn test_list_chats_ordered() {
        let db = test_db();
        let id1 = db.create_chat("model-a", None);
        let id2 = db.create_chat("model-b", None);
        // Touch id1 by saving a message → updated_at becomes newer
        db.save_message(id1, "user", "bump");

        let chats = db.list_chats();
        assert_eq!(chats.len(), 2);
        // id1 was updated more recently, so it should be first
        assert_eq!(chats[0].id, id1);
        assert_eq!(chats[1].id, id2);
    }

    #[test]
    fn test_get_chat_found_and_not_found() {
        let db = test_db();
        let id = db.create_chat("llama3.2", None);

        let found = db.get_chat(id);
        assert!(found.is_some());
        let chat = found.unwrap();
        assert_eq!(chat.id, id);
        assert_eq!(chat.model, "llama3.2");
        assert_eq!(chat.title, "untitled");

        let not_found = db.get_chat(9999);
        assert!(not_found.is_none());
    }

    #[test]
    fn test_update_title() {
        let db = test_db();
        let id = db.create_chat("llama3.2", None);
        assert_eq!(db.get_chat(id).unwrap().title, "untitled");

        db.update_chat_title(id, "Rust async patterns");
        assert_eq!(db.get_chat(id).unwrap().title, "Rust async patterns");
    }

    #[test]
    fn test_empty_db() {
        let db = test_db();
        assert!(db.list_chats().is_empty());
        assert!(db.load_messages(999).is_empty());
    }

    // --- Weakpoint tests ---

    #[test]
    fn test_messages_isolated_between_chats() {
        let db = test_db();
        let c1 = db.create_chat("m1", None);
        let c2 = db.create_chat("m2", None);
        db.save_message(c1, "user", "chat1-user");
        db.save_message(c1, "assistant", "chat1-ai");
        db.save_message(c2, "user", "chat2-user");
        db.save_message(c2, "assistant", "chat2-ai");

        let msgs1 = db.load_messages(c1);
        assert_eq!(msgs1.len(), 2);
        assert_eq!(msgs1[0].content, "chat1-user");
        assert_eq!(msgs1[1].content, "chat1-ai");

        let msgs2 = db.load_messages(c2);
        assert_eq!(msgs2.len(), 2);
        assert_eq!(msgs2[0].content, "chat2-user");
        assert_eq!(msgs2[1].content, "chat2-ai");
    }

    #[test]
    fn test_system_prompt_roundtrip() {
        let db = test_db();
        let id = db.create_chat("m", Some("You are a pirate."));
        let chat = db.get_chat(id).unwrap();
        assert_eq!(chat.system_prompt.as_deref(), Some("You are a pirate."));
    }

    #[test]
    fn test_system_prompt_null() {
        let db = test_db();
        let id = db.create_chat("m", None);
        let chat = db.get_chat(id).unwrap();
        assert!(chat.system_prompt.is_none());
    }

    #[test]
    fn test_update_system_prompt() {
        let db = test_db();
        let id = db.create_chat("m", None);
        assert!(db.get_chat(id).unwrap().system_prompt.is_none());

        db.update_system_prompt(id, Some("Be concise."));
        assert_eq!(
            db.get_chat(id).unwrap().system_prompt.as_deref(),
            Some("Be concise.")
        );

        db.update_system_prompt(id, None);
        assert!(db.get_chat(id).unwrap().system_prompt.is_none());
    }

    #[test]
    fn test_delete_chat_success() {
        let db = test_db();
        let id = db.create_chat("m", None);
        db.save_message(id, "user", "hello");
        assert!(db.delete_chat(id));
        assert!(db.get_chat(id).is_none());
        assert!(db.load_messages(id).is_empty());
    }

    #[test]
    fn test_delete_chat_not_found() {
        let db = test_db();
        assert!(!db.delete_chat(999));
    }

    #[test]
    fn test_delete_chat_isolation() {
        let db = test_db();
        let c1 = db.create_chat("m", None);
        let c2 = db.create_chat("m", None);
        db.save_message(c1, "user", "msg1");
        db.save_message(c2, "user", "msg2");

        assert!(db.delete_chat(c1));
        // c2 should be untouched
        assert!(db.get_chat(c2).is_some());
        assert_eq!(db.load_messages(c2).len(), 1);
    }

    #[test]
    fn test_utf8_roundtrip_in_db() {
        let db = test_db();
        let chat_id = db.create_chat("m", None);
        let content = "Hello 🦀 你好 café";
        db.save_message(chat_id, "user", content);

        let msgs = db.load_messages(chat_id);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].content, content);
    }

    // --- L1.3 exhaustive DB tests ---

    #[test]
    fn test_save_message_empty_content() {
        let db = test_db();
        let chat_id = db.create_chat("m", None);
        db.save_message(chat_id, "user", "");
        let msgs = db.load_messages(chat_id);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].content, "");
    }

    #[test]
    fn test_save_message_very_long_content() {
        let db = test_db();
        let chat_id = db.create_chat("m", None);
        let content = "x".repeat(1_000_000);
        db.save_message(chat_id, "user", &content);
        let msgs = db.load_messages(chat_id);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].content.len(), 1_000_000);
    }

    #[test]
    fn test_sql_injection_in_content() {
        let db = test_db();
        let chat_id = db.create_chat("m", None);
        let injection = "'; DROP TABLE messages; --";
        db.save_message(chat_id, "user", injection);
        let msgs = db.load_messages(chat_id);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].content, injection);
        // Table still works
        db.save_message(chat_id, "user", "still works");
        assert_eq!(db.load_messages(chat_id).len(), 2);
    }

    #[test]
    fn test_sql_injection_in_title() {
        let db = test_db();
        let chat_id = db.create_chat("m", None);
        db.update_chat_title(chat_id, "'; DROP TABLE chats; --");
        let chat = db.get_chat(chat_id).unwrap();
        assert_eq!(chat.title, "'; DROP TABLE chats; --");
        // Table still works
        let chat_id2 = db.create_chat("m2", None);
        assert!(chat_id2 > 0);
    }

    #[test]
    fn test_sql_injection_in_model() {
        let db = test_db();
        let chat_id = db.create_chat("'; DROP TABLE chats; --", None);
        let chat = db.get_chat(chat_id).unwrap();
        assert_eq!(chat.model, "'; DROP TABLE chats; --");
    }

    #[test]
    fn test_unicode_in_title() {
        let db = test_db();
        let chat_id = db.create_chat("m", None);
        db.update_chat_title(chat_id, "🦀 Rust 讨论 café");
        let chat = db.get_chat(chat_id).unwrap();
        assert_eq!(chat.title, "🦀 Rust 讨论 café");
    }

    #[test]
    fn test_foreign_keys_enabled() {
        let db = test_db();
        let conn = db.conn.lock().unwrap();
        let fk: i64 = conn
            .query_row("PRAGMA foreign_keys", [], |row| row.get(0))
            .unwrap();
        assert_eq!(fk, 1);
    }

    #[test]
    fn test_wal_mode_enabled() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test_wal.db");
        let db = DbHandle::new(path.to_str().unwrap());
        let conn = db.conn.lock().unwrap();
        let mode: String = conn
            .query_row("PRAGMA journal_mode", [], |row| row.get(0))
            .unwrap();
        assert_eq!(mode, "wal");
    }

    #[test]
    fn test_concurrent_saves_single_thread() {
        let db = test_db();
        let chat_id = db.create_chat("m", None);
        for i in 0..100 {
            db.save_message(chat_id, "user", &format!("msg {}", i));
        }
        let msgs = db.load_messages(chat_id);
        assert_eq!(msgs.len(), 100);
        // Verify ordering
        for (i, msg) in msgs.iter().enumerate() {
            assert_eq!(msg.content, format!("msg {}", i));
        }
    }

    #[test]
    fn test_create_many_chats() {
        let db = test_db();
        for i in 0..100 {
            db.create_chat(&format!("model-{}", i), None);
        }
        let chats = db.list_chats();
        assert_eq!(chats.len(), 100);
    }

    #[test]
    #[should_panic(expected = "Failed to save message")]
    fn test_invalid_role_rejected() {
        let db = test_db();
        let chat_id = db.create_chat("m", None);
        db.save_message(chat_id, "invalid_role", "content");
    }

    #[test]
    fn test_valid_roles_accepted() {
        let db = test_db();
        let chat_id = db.create_chat("m", None);
        db.save_message(chat_id, "user", "a");
        db.save_message(chat_id, "assistant", "b");
        db.save_message(chat_id, "system", "c");
        assert_eq!(db.load_messages(chat_id).len(), 3);
    }

    #[test]
    fn test_delete_nonexistent_chat() {
        let db = test_db();
        assert!(!db.delete_chat(999));
        assert!(!db.delete_chat(-1));
        assert!(!db.delete_chat(0));
    }

    #[test]
    fn test_load_messages_nonexistent_chat() {
        let db = test_db();
        let msgs = db.load_messages(999);
        assert!(msgs.is_empty());
    }

    #[test]
    fn test_get_chat_nonexistent() {
        let db = test_db();
        assert!(db.get_chat(999).is_none());
        assert!(db.get_chat(-1).is_none());
    }

    #[test]
    fn test_content_with_newlines_and_special_chars() {
        let db = test_db();
        let chat_id = db.create_chat("m", None);
        let content = "line1\nline2\r\nline3\ttab\0null";
        db.save_message(chat_id, "user", content);
        let msgs = db.load_messages(chat_id);
        assert_eq!(msgs[0].content, content);
    }

    #[test]
    fn test_system_prompt_with_unicode() {
        let db = test_db();
        let chat_id = db.create_chat("m", Some("你是一个海盗 🏴‍☠️"));
        let chat = db.get_chat(chat_id).unwrap();
        assert_eq!(chat.system_prompt.as_deref(), Some("你是一个海盗 🏴‍☠️"));
    }

    #[test]
    fn test_update_system_prompt_to_empty() {
        let db = test_db();
        let chat_id = db.create_chat("m", Some("initial"));
        db.update_system_prompt(chat_id, Some(""));
        let chat = db.get_chat(chat_id).unwrap();
        assert_eq!(chat.system_prompt.as_deref(), Some(""));
    }

    #[test]
    fn test_list_chats_order_after_update() {
        // NOTE: datetime('now') has second-level resolution in SQLite.
        // Operations within the same second may have identical updated_at.
        // Use explicit timestamps via raw SQL to test ordering deterministically.
        let db = test_db();
        let id1 = db.create_chat("m1", None);
        let id2 = db.create_chat("m2", None);
        let id3 = db.create_chat("m3", None);

        // Set distinct updated_at values manually for deterministic ordering
        {
            let conn = db.conn.lock().unwrap();
            conn.execute("UPDATE chats SET updated_at = '2025-01-01 00:00:01' WHERE id = ?1", params![id1]).unwrap();
            conn.execute("UPDATE chats SET updated_at = '2025-01-01 00:00:02' WHERE id = ?1", params![id2]).unwrap();
            conn.execute("UPDATE chats SET updated_at = '2025-01-01 00:00:03' WHERE id = ?1", params![id3]).unwrap();
        }

        // id3 has newest updated_at → should be first
        let chats = db.list_chats();
        assert_eq!(chats[0].id, id3);
        assert_eq!(chats[1].id, id2);
        assert_eq!(chats[2].id, id1);

        // Now bump id1 with save_message → its updated_at becomes datetime('now') which is > 2025
        db.save_message(id1, "user", "bump");
        let chats = db.list_chats();
        assert_eq!(chats[0].id, id1, "bumped chat should be first");
    }

    #[test]
    fn test_delete_cascade_removes_all_messages() {
        let db = test_db();
        let chat_id = db.create_chat("m", None);
        for i in 0..50 {
            db.save_message(chat_id, "user", &format!("msg {}", i));
        }
        assert!(db.delete_chat(chat_id));
        assert!(db.load_messages(chat_id).is_empty());
        assert!(db.get_chat(chat_id).is_none());
    }

    // --- L3 + L4: Property-based tests ---

    mod prop_tests {
        use super::*;
        use proptest::prelude::*;

        proptest! {
            #[test]
            fn prop_message_roundtrip(
                content in "\\PC{0,500}",
                role in "(user|assistant|system)"
            ) {
                let db = test_db();
                let chat_id = db.create_chat("m", None);
                db.save_message(chat_id, &role, &content);
                let msgs = db.load_messages(chat_id);
                prop_assert_eq!(msgs.len(), 1);
                prop_assert_eq!(&msgs[0].content, &content);
                prop_assert_eq!(&msgs[0].role, &role);
            }

            #[test]
            fn prop_delete_cascades(n in 1usize..50) {
                let db = test_db();
                let chat_id = db.create_chat("m", None);
                for i in 0..n {
                    db.save_message(chat_id, "user", &format!("msg {}", i));
                }
                db.delete_chat(chat_id);
                let msgs = db.load_messages(chat_id);
                prop_assert!(msgs.is_empty());
            }

            #[test]
            fn prop_chat_title_roundtrip(title in "\\PC{1,200}") {
                let db = test_db();
                let chat_id = db.create_chat("m", None);
                db.update_chat_title(chat_id, &title);
                let chat = db.get_chat(chat_id).unwrap();
                prop_assert_eq!(&chat.title, &title);
            }

            #[test]
            fn prop_system_prompt_roundtrip(prompt in "\\PC{0,500}") {
                let db = test_db();
                let chat_id = db.create_chat("m", Some(&prompt));
                let chat = db.get_chat(chat_id).unwrap();
                prop_assert_eq!(chat.system_prompt.as_deref(), Some(prompt.as_str()));
            }

            #[test]
            fn prop_list_count_matches_creates(n in 1usize..30) {
                let db = test_db();
                for _ in 0..n {
                    db.create_chat("m", None);
                }
                let chats = db.list_chats();
                prop_assert_eq!(chats.len(), n);
            }

            #[test]
            fn prop_message_count_matches_saves(n in 1usize..50) {
                let db = test_db();
                let chat_id = db.create_chat("m", None);
                for i in 0..n {
                    db.save_message(chat_id, "user", &format!("m{}", i));
                }
                let msgs = db.load_messages(chat_id);
                prop_assert_eq!(msgs.len(), n);
            }

            #[test]
            fn prop_model_name_roundtrip(model in "\\PC{1,100}") {
                let db = test_db();
                let chat_id = db.create_chat(&model, None);
                let chat = db.get_chat(chat_id).unwrap();
                prop_assert_eq!(&chat.model, &model);
            }
        }
    }
}
