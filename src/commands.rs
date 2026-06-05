/// Parsed command from user input.
pub enum Command {
    Help,
    Model(Option<String>),
    Models,
    New,
    List,
    Load(i64),
    Save,
    System(Option<String>),
    Clear,
    Export(Option<i64>),
    Delete(i64),
    Copy,
    Chat(String),
    Unknown(String),
}

/// Parse a line of user input into a Command.
pub fn parse(input: &str) -> Command {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Command::Chat(String::new());
    }
    if !trimmed.starts_with('/') {
        return Command::Chat(trimmed.to_string());
    }
    let (cmd, arg) = match trimmed.split_once(' ') {
        Some((c, a)) => (c, Some(a.trim())),
        None => (trimmed, None),
    };
    match cmd {
        "/help" => Command::Help,
        "/model" => {
            Command::Model(arg.filter(|s| !s.is_empty()).map(|s| s.to_string()))
        }
        "/models" => Command::Models,
        "/new" => Command::New,
        "/list" => Command::List,
        "/load" => match arg.and_then(|s| s.parse::<i64>().ok()) {
            Some(id) => Command::Load(id),
            None => Command::Unknown(cmd.to_string()),
        },
        "/save" => Command::Save,
        "/system" => {
            Command::System(arg.filter(|s| !s.is_empty()).map(|s| s.to_string()))
        }
        "/clear" => Command::Clear,
        "/export" => Command::Export(arg.and_then(|s| s.parse::<i64>().ok())),
        "/delete" => match arg.and_then(|s| s.parse::<i64>().ok()) {
            Some(id) => Command::Delete(id),
            None => Command::Unknown(cmd.to_string()),
        },
        "/copy" | "/cp" => Command::Copy,
        other => Command::Unknown(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_input() {
        assert!(matches!(parse(""), Command::Chat(s) if s.is_empty()));
        assert!(matches!(parse("   "), Command::Chat(s) if s.is_empty()));
    }

    #[test]
    fn test_plain_text() {
        assert!(matches!(parse("hello world"), Command::Chat(s) if s == "hello world"));
    }

    #[test]
    fn test_help() {
        assert!(matches!(parse("/help"), Command::Help));
        assert!(matches!(parse("  /help  "), Command::Help));
    }

    #[test]
    fn test_model_no_arg() {
        assert!(matches!(parse("/model"), Command::Model(None)));
        assert!(matches!(parse("/model   "), Command::Model(None)));
    }

    #[test]
    fn test_model_with_arg() {
        match parse("/model llama3.2") {
            Command::Model(Some(name)) => assert_eq!(name, "llama3.2"),
            other => panic!("expected Model(Some), got {:?}", std::mem::discriminant(&other)),
        }
    }

    #[test]
    fn test_model_with_extra_spaces() {
        match parse("/model   llama3.2  ") {
            Command::Model(Some(name)) => assert_eq!(name, "llama3.2"),
            other => panic!("expected Model(Some), got {:?}", std::mem::discriminant(&other)),
        }
    }

    #[test]
    fn test_unknown_command() {
        assert!(matches!(parse("/foo"), Command::Unknown(s) if s == "/foo"));
        assert!(matches!(parse("/xyz"), Command::Unknown(s) if s == "/xyz"));
    }

    #[test]
    fn test_new() {
        assert!(matches!(parse("/new"), Command::New));
        assert!(matches!(parse("  /new  "), Command::New));
    }

    #[test]
    fn test_list() {
        assert!(matches!(parse("/list"), Command::List));
    }

    #[test]
    fn test_load_with_id() {
        assert!(matches!(parse("/load 3"), Command::Load(3)));
        assert!(matches!(parse("/load  42 "), Command::Load(42)));
    }

    #[test]
    fn test_load_no_arg() {
        assert!(matches!(parse("/load"), Command::Unknown(s) if s == "/load"));
        assert!(matches!(parse("/load   "), Command::Unknown(s) if s == "/load"));
    }

    #[test]
    fn test_load_bad_arg() {
        assert!(matches!(parse("/load abc"), Command::Unknown(s) if s == "/load"));
    }

    #[test]
    fn test_save() {
        assert!(matches!(parse("/save"), Command::Save));
    }

    #[test]
    fn test_models() {
        assert!(matches!(parse("/models"), Command::Models));
    }

    #[test]
    fn test_system_no_arg() {
        assert!(matches!(parse("/system"), Command::System(None)));
        assert!(matches!(parse("/system   "), Command::System(None)));
    }

    #[test]
    fn test_system_with_arg() {
        match parse("/system You are a pirate.") {
            Command::System(Some(s)) => assert_eq!(s, "You are a pirate."),
            other => panic!("expected System(Some), got {:?}", std::mem::discriminant(&other)),
        }
    }

    #[test]
    fn test_clear() {
        assert!(matches!(parse("/clear"), Command::Clear));
    }

    #[test]
    fn test_export_no_arg() {
        assert!(matches!(parse("/export"), Command::Export(None)));
    }

    #[test]
    fn test_export_with_id() {
        assert!(matches!(parse("/export 5"), Command::Export(Some(5))));
    }

    #[test]
    fn test_export_bad_arg() {
        // Bad arg → None (export current), not Unknown
        assert!(matches!(parse("/export abc"), Command::Export(None)));
    }

    #[test]
    fn test_delete_with_id() {
        assert!(matches!(parse("/delete 3"), Command::Delete(3)));
    }

    #[test]
    fn test_delete_no_arg() {
        assert!(matches!(parse("/delete"), Command::Unknown(s) if s == "/delete"));
    }

    #[test]
    fn test_delete_bad_arg() {
        assert!(matches!(parse("/delete abc"), Command::Unknown(s) if s == "/delete"));
    }

    #[test]
    fn test_copy() {
        assert!(matches!(parse("/copy"), Command::Copy));
        assert!(matches!(parse("  /copy  "), Command::Copy));
    }

    #[test]
    fn test_cp_alias() {
        assert!(matches!(parse("/cp"), Command::Copy));
        assert!(matches!(parse("  /cp  "), Command::Copy));
    }

    // --- L1.1 exhaustive edge cases ---

    #[test]
    fn test_load_negative_id() {
        // -1 is valid i64, parses successfully
        assert!(matches!(parse("/load -1"), Command::Load(-1)));
    }

    #[test]
    fn test_load_zero() {
        assert!(matches!(parse("/load 0"), Command::Load(0)));
    }

    #[test]
    fn test_load_large_id() {
        let max = i64::MAX;
        match parse(&format!("/load {}", max)) {
            Command::Load(id) => assert_eq!(id, max),
            _ => panic!("expected Load(i64::MAX)"),
        }
    }

    #[test]
    fn test_load_overflow() {
        // Beyond i64::MAX → parse error → Unknown
        assert!(matches!(
            parse("/load 99999999999999999999"),
            Command::Unknown(_)
        ));
    }

    #[test]
    fn test_load_with_extra_arg() {
        // "3 20" doesn't parse as single i64
        assert!(matches!(parse("/load 3 20"), Command::Unknown(_)));
    }

    #[test]
    fn test_load_float() {
        assert!(matches!(parse("/load 3.14"), Command::Unknown(_)));
    }

    #[test]
    fn test_case_sensitivity() {
        assert!(matches!(parse("/HELP"), Command::Unknown(ref s) if s == "/HELP"));
        assert!(matches!(parse("/Help"), Command::Unknown(ref s) if s == "/Help"));
        assert!(matches!(parse("/MODEL"), Command::Unknown(ref s) if s == "/MODEL"));
        assert!(matches!(parse("/New"), Command::Unknown(ref s) if s == "/New"));
    }

    #[test]
    fn test_space_after_slash() {
        // "/ help" → split_once gives ("/", "help"), cmd "/" → Unknown
        assert!(matches!(parse("/ help"), Command::Unknown(ref s) if s == "/"));
    }

    #[test]
    fn test_help_extra_args_ignored() {
        assert!(matches!(parse("/help extra args"), Command::Help));
    }

    #[test]
    fn test_models_extra_args_ignored() {
        assert!(matches!(parse("/models foo"), Command::Models));
    }

    #[test]
    fn test_new_extra_args_ignored() {
        assert!(matches!(parse("/new something"), Command::New));
    }

    #[test]
    fn test_list_extra_args_ignored() {
        assert!(matches!(parse("/list all"), Command::List));
    }

    #[test]
    fn test_save_extra_args_ignored() {
        assert!(matches!(parse("/save now"), Command::Save));
    }

    #[test]
    fn test_clear_extra_args_ignored() {
        assert!(matches!(parse("/clear all"), Command::Clear));
    }

    #[test]
    fn test_copy_extra_args_ignored() {
        assert!(matches!(parse("/copy something"), Command::Copy));
    }

    #[test]
    fn test_cp_extra_args_ignored() {
        assert!(matches!(parse("/cp something"), Command::Copy));
    }

    #[test]
    fn test_export_negative_id() {
        assert!(matches!(parse("/export -5"), Command::Export(Some(-5))));
    }

    #[test]
    fn test_delete_zero() {
        assert!(matches!(parse("/delete 0"), Command::Delete(0)));
    }

    #[test]
    fn test_delete_negative_id() {
        assert!(matches!(parse("/delete -1"), Command::Delete(-1)));
    }

    #[test]
    fn test_slash_only() {
        assert!(matches!(parse("/"), Command::Unknown(ref s) if s == "/"));
    }

    #[test]
    fn test_chat_with_unicode() {
        match parse("你好世界") {
            Command::Chat(s) => assert_eq!(s, "你好世界"),
            _ => panic!("expected Chat"),
        }
    }

    #[test]
    fn test_chat_with_emoji() {
        match parse("🎉🦀") {
            Command::Chat(s) => assert_eq!(s, "🎉🦀"),
            _ => panic!("expected Chat"),
        }
    }

    #[test]
    fn test_chat_preserves_internal_whitespace() {
        match parse("hello   world") {
            Command::Chat(s) => assert_eq!(s, "hello   world"),
            _ => panic!("expected Chat"),
        }
    }

    #[test]
    fn test_model_with_colons_and_dots() {
        // Model names like "llama3.2:latest" should be preserved
        match parse("/model llama3.2:latest") {
            Command::Model(Some(name)) => assert_eq!(name, "llama3.2:latest"),
            _ => panic!("expected Model(Some)"),
        }
    }

    #[test]
    fn test_system_multiword() {
        match parse("/system You are a helpful assistant who speaks French.") {
            Command::System(Some(s)) => {
                assert_eq!(s, "You are a helpful assistant who speaks French.");
            }
            _ => panic!("expected System(Some)"),
        }
    }

    #[test]
    fn test_system_with_special_chars() {
        match parse("/system Say \"hello\" & 'goodbye' <user>") {
            Command::System(Some(s)) => {
                assert_eq!(s, "Say \"hello\" & 'goodbye' <user>");
            }
            _ => panic!("expected System(Some)"),
        }
    }

    #[test]
    fn test_chat_with_slash_in_middle() {
        // Text containing / but not starting with / → Chat
        match parse("what is 1/2?") {
            Command::Chat(s) => assert_eq!(s, "what is 1/2?"),
            _ => panic!("expected Chat"),
        }
    }

    #[test]
    fn test_multiple_spaces_between_cmd_and_arg() {
        // /model   name → arg is trimmed
        match parse("/model   gpt4") {
            Command::Model(Some(name)) => assert_eq!(name, "gpt4"),
            _ => panic!("expected Model(Some)"),
        }
    }

    #[test]
    fn test_model_empty_after_space() {
        // "/model " → arg is empty after trim → Model(None)
        assert!(matches!(parse("/model "), Command::Model(None)));
    }

    #[test]
    fn test_system_empty_after_space() {
        // "/system " → arg is empty after trim → System(None)
        assert!(matches!(parse("/system "), Command::System(None)));
    }

    // --- L3 + L4: Property-based and fuzz-style tests ---

    mod prop_tests {
        use super::*;
        use proptest::prelude::*;

        proptest! {
            #[test]
            fn prop_parse_never_panics(input in "\\PC{0,1000}") {
                let _ = parse(&input);
            }

            #[test]
            fn prop_arbitrary_string_never_panics(input in any::<String>()) {
                let _ = parse(&input);
            }

            #[test]
            fn prop_non_slash_is_chat(input in "[^/\\s]\\PC{0,200}") {
                match parse(&input) {
                    Command::Chat(_) => {}
                    _ => panic!("non-slash input should be Chat, got something else for {:?}", input),
                }
            }

            #[test]
            fn prop_whitespace_only_is_empty_chat(input in "\\s{0,50}") {
                match parse(&input) {
                    Command::Chat(s) => prop_assert!(s.is_empty()),
                    _ => prop_assert!(false, "whitespace-only should be empty Chat"),
                }
            }

            #[test]
            fn prop_unknown_slash_commands(cmd_name in "[a-z]{1,20}") {
                let known = [
                    "help", "model", "models", "new", "list", "load",
                    "save", "system", "clear", "export", "delete", "copy", "cp",
                ];
                if !known.contains(&cmd_name.as_str()) {
                    let input = format!("/{}", cmd_name);
                    match parse(&input) {
                        Command::Unknown(_) => {}
                        _ => panic!("unknown command /{} should be Unknown", cmd_name),
                    }
                }
            }

            #[test]
            fn prop_chat_preserves_content(input in "[^/\\s]\\PC{0,500}") {
                if let Command::Chat(s) = parse(&input) {
                    prop_assert_eq!(s, input.trim().to_string());
                }
            }
        }
    }
}
