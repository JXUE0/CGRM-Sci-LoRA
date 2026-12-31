//! What Lab's turn calls in place of its own client: it answers from a script while there is one, then asks the model with
//! Lab's client, and keeps everything that was said.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

pub use crate::lab_client::{ChatMsg, CompletionResult, EndpointConfig, TokenUsage};

/// What a script says when Lab asks for commands that it doesn't have: they were right as they were.
const NOTHING_MORE: &str = "<cgrm>[]</cgrm>";
/// The final answer of a script. The data get theirs once the results are known.
pub const LATER: &str = "(later)";

/// A reply and its length in tokens, which tells Lab whether it was cut.
#[derive(Clone)]
pub struct Said {
    pub text: String,
    pub tokens: u64,
}

#[derive(Default)]
pub struct Talk {
    /// Replies for the first requests of commands.
    pub script: VecDeque<Said>,
    pub last: Option<Said>,
    pub live: bool,
    pub said: Vec<Said>,
    /// The messages of the last request.
    pub messages: Vec<ChatMsg>,
    /// Every request goes on from the one before, as in the last one.
    pub steady: bool,
}

thread_local! {
    pub static TALK: RefCell<Talk> = RefCell::default();
}

pub fn chat_completion_stream_ex<F: FnMut(&str, bool)>(
    cfg: &EndpointConfig,
    messages: &[ChatMsg],
    max_tokens: u32,
    content_stop: Option<&str>,
    cancel: &Arc<AtomicBool>,
    on_delta: F,
) -> Result<CompletionResult, String> {
    let wants_commands = content_stop.is_some();
    let written = TALK.with_borrow_mut(|talk| {
        let same = |a: &ChatMsg, b: &ChatMsg| a.role == b.role && a.content == b.content;
        talk.steady = talk.steady && talk.messages.len() <= messages.len() && talk.messages.iter().zip(messages).all(|(a, b)| same(a, b));
        talk.messages = messages.to_vec();
        let next = if wants_commands { talk.script.pop_front() } else { talk.last.clone() };
        next.or_else(|| (!talk.live).then(|| Said { text: if wants_commands { NOTHING_MORE } else { LATER }.into(), tokens: 0 }))
    });
    let mut reply = match written {
        Some(said) => CompletionResult {
            content: said.text,
            reasoning: String::new(),
            usage: TokenUsage { completion_tokens: said.tokens, ..Default::default() },
            latency_ms: 0.0,
        },
        None => crate::lab_client::chat_completion_stream_ex(cfg, messages, max_tokens, content_stop, cancel, on_delta)?,
    };
    // Lab stops reading a stream here. A server that sends the whole reply at once can go on.
    if let Some((stop, at)) = content_stop.and_then(|stop| Some((stop, reply.content.find(stop)?))) {
        reply.content.truncate(at + stop.len());
    }
    TALK.with_borrow_mut(|talk| talk.said.push(Said { text: reply.content.clone(), tokens: reply.usage.completion_tokens }));
    Ok(reply)
}
