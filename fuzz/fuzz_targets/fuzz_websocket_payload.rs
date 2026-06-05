#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(s) = std::str::from_utf8(data) {
        // Process arbitrary payloads through the session handler.
        // This exercises the full command dispatch path including line editor,
        // command parser, and DB operations.
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let output = rt.block_on(bruterm::session::fuzz_process_input(s));
        // No panic occurred
        // Output should not contain "panic" or "thread '" indicators
        assert!(
            !output.contains("thread '") || !output.contains("panicked"),
            "Output suggests panic for input: {:?}",
            s
        );
    }
});
