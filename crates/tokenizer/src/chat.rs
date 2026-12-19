//! Chat prompt rendering for the Qwen4 template with `enable_thinking = false`.
//!
//! This is a fixed renderer, not a Jinja interpreter. It reproduces the output of the GGUF
//! `tokenizer.chat_template` for text-only messages (system, developer, user, assistant, tool)
//! with no tools, no reasoning content and `reasoning_effort` off. Anything else (tool calls,
//! multimodal parts, thinking on) is out of scope.
//!
//! Output for a single user turn:
//! `<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think></think>`

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    /// Rendered as `system`, as the template does.
    Developer,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Message { role, content: content.into() }
    }
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content)
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, content)
    }
}

/// Render the prompt string for `messages` with thinking disabled.
///
/// `add_generation_prompt` appends the assistant header with the empty think block, which is
/// where generation starts.
///
/// Note: the output is a plain string. If message text contains special-token spellings such as
/// `<|im_end|>`, `Tokenizer::encode` will turn them into control tokens (llama.cpp's
/// `parse_special = true` behaviour). The reference template tokenizes message text without
/// special parsing; use `Tokenizer::encode_opts(.., false)` on the message parts if that matters.
pub fn render_prompt(messages: &[Message], add_generation_prompt: bool) -> String {
    let mut s = String::from("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n");
    for m in messages {
        match m.role {
            Role::System | Role::Developer => {
                s.push_str("<|im_start|>system\n");
                s.push_str(&m.content);
                s.push_str("<|im_end|>\n");
            }
            Role::User => {
                s.push_str("<|im_start|>user\n");
                s.push_str(&m.content);
                s.push_str("<|im_end|>\n");
            }
            Role::Assistant => {
                // reasoning is empty with thinking off; content is trimmed by the template
                s.push_str("<|im_start|>assistant\n<think></think>");
                s.push_str(m.content.trim());
                s.push_str("<|im_end|>\n");
            }
            Role::Tool => {
                s.push_str("<|im_start|>tool\n");
                s.push_str(&m.content);
                s.push_str("\n<|im_end|>\n");
            }
        }
    }
    if add_generation_prompt {
        s.push_str("<|im_start|>assistant\n<think></think>");
    }
    s
}

/// Convenience: the prompt for one user message, generation prompt included.
pub fn single_user_prompt(content: &str) -> String {
    render_prompt(&[Message::user(content)], true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_user_turn_matches_template() {
        assert_eq!(
            single_user_prompt("Hi"),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
    }

    #[test]
    fn assistant_turn_is_trimmed_and_closed() {
        let p = render_prompt(&[Message::user("a"), Message::assistant("  b \n"), Message::user("c")], true);
        assert!(p.ends_with("<|im_start|>user\nc<|im_end|>\n<|im_start|>assistant\n<think></think>"));
        assert!(p.contains("<|im_start|>assistant\n<think></think>b<|im_end|>\n"));
    }
}
