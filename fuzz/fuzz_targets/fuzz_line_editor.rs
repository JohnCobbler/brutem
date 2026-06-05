#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(s) = std::str::from_utf8(data) {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let output = rt.block_on(bruterm::session::fuzz_process_input(s));
        // Assert: output is valid UTF-8 (it's a String, so always true)
        // Assert: no panic occurred (we got here)
        // Assert: no replacement characters in output
        assert!(
            !output.contains('\u{FFFD}'),
            "Output contains replacement char for input: {:?}",
            s
        );
    }
});
