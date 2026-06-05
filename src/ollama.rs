use ollama_rs::generation::chat::request::ChatMessageRequest;
use ollama_rs::generation::chat::{ChatMessage, ChatMessageResponseStream};
use ollama_rs::Ollama;

/// Stream a chat response from Ollama.
///
/// `messages` should contain the full conversation history including the new
/// user message as the last element. Returns a stream of response chunks
/// where each chunk's `message.content` holds one token of text.
///
/// After the stream completes, the caller should append the assembled
/// assistant response to its own history.
pub async fn chat_stream(
    ollama: &Ollama,
    model: &str,
    messages: Vec<ChatMessage>,
) -> Result<ChatMessageResponseStream, ollama_rs::error::OllamaError> {
    let request = ChatMessageRequest::new(model.to_string(), messages);
    ollama.send_chat_messages_stream(request).await
}
