#![no_main]
use libfuzzer_sys::fuzz_target;
use bruterm::db::DbHandle;

fuzz_target!(|data: &[u8]| {
    if let Ok(s) = std::str::from_utf8(data) {
        let db = DbHandle::new(":memory:");

        // Test arbitrary content as message body
        let chat_id = db.create_chat("test-model", Some(s));
        db.save_message(chat_id, "user", s);
        db.save_message(chat_id, "assistant", s);

        // Verify round-trip: content must come back exactly
        let msgs = db.load_messages(chat_id);
        assert_eq!(msgs.len(), 2, "Expected 2 messages");
        assert_eq!(msgs[0].content, s, "User message content mismatch");
        assert_eq!(msgs[1].content, s, "Assistant message content mismatch");
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[1].role, "assistant");

        // Verify chat metadata round-trips
        let chat = db.get_chat(chat_id).expect("Chat should exist");
        assert_eq!(chat.system_prompt.as_deref(), Some(s));

        // Test as title
        db.update_chat_title(chat_id, s);
        let chat2 = db.get_chat(chat_id).expect("Chat should exist");
        assert_eq!(chat2.title, s);

        // Test system prompt update
        db.update_system_prompt(chat_id, Some(s));
        let chat3 = db.get_chat(chat_id).expect("Chat should exist");
        assert_eq!(chat3.system_prompt.as_deref(), Some(s));

        // Verify list includes this chat
        let chats = db.list_chats();
        assert!(chats.iter().any(|c| c.id == chat_id));

        // Test delete
        assert!(db.delete_chat(chat_id));
        assert!(db.get_chat(chat_id).is_none());

        // Verify cascade: messages should be gone
        let msgs_after = db.load_messages(chat_id);
        assert!(msgs_after.is_empty());

        // Foreign key integrity
        let remaining_chats = db.list_chats();
        assert!(!remaining_chats.iter().any(|c| c.id == chat_id));
    }
});
