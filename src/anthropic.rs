use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_core::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::convert::Infallible;
use std::sync::Arc;
use uuid::Uuid;

use crate::backend::{BackendEvent, GenerateRequest};
use crate::protocol::{ChatCompletionRequest, ChatMessage, StopParam};
use crate::server::AppState;
use crate::think_parser::ThinkParser;
use crate::tool_parser::{ToolStreamParser, extract_tool_calls};

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessagesRequest {
    #[serde(default)]
    pub model: String,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub system: Option<Value>,
    #[serde(default = "default_anthropic_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    pub thinking: Option<AnthropicThinkingConfig>,
}

fn default_anthropic_max_tokens() -> usize {
    4096
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: Value,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub input_schema: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicThinkingConfig {
    #[serde(rename = "type")]
    pub kind: String, // "enabled" | "disabled"
    #[serde(default)]
    pub budget_tokens: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicContentBlock {
    Thinking {
        thinking: String,
    },
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
}

/// Convert an Anthropic `/v1/messages` request into our unified `ChatCompletionRequest`
/// so it renders cleanly through Qwen3.8's native `chat_template.jinja`.
pub fn anthropic_to_chat_request(req: &AnthropicMessagesRequest) -> ChatCompletionRequest {
    let mut messages = Vec::new();

    // 1. System prompt (string or array of `{type: "text", text: "..."}`)
    if let Some(sys) = &req.system {
        let sys_text = flatten_anthropic_text(sys);
        if !sys_text.is_empty() {
            messages.push(ChatMessage {
                role: "system".to_string(),
                content: Value::String(sys_text),
                reasoning_content: None,
                tool_calls: None,
            });
        }
    }

    // 2. Conversation turns (handle text, thinking, tool_use, tool_result)
    for m in &req.messages {
        match &m.content {
            Value::String(s) => {
                messages.push(ChatMessage {
                    role: m.role.clone(),
                    content: Value::String(s.clone()),
                    reasoning_content: None,
                    tool_calls: None,
                });
            }
            Value::Array(blocks) => {
                if m.role == "assistant" {
                    let mut text_parts = Vec::new();
                    let mut think_parts = Vec::new();
                    let mut tool_calls = Vec::new();
                    for b in blocks {
                        match b.get("type").and_then(|x| x.as_str()) {
                            Some("text") => {
                                if let Some(t) = b.get("text").and_then(|x| x.as_str()) {
                                    text_parts.push(t.to_string());
                                }
                            }
                            Some("thinking") => {
                                if let Some(t) = b.get("thinking").and_then(|x| x.as_str()) {
                                    think_parts.push(t.to_string());
                                }
                            }
                            Some("tool_use") => {
                                let name = b.get("name").and_then(|x| x.as_str()).unwrap_or("");
                                let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                                let id = b
                                    .get("id")
                                    .and_then(|x| x.as_str())
                                    .unwrap_or("call_0")
                                    .to_string();
                                tool_calls.push(json!({
                                    "id": id,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": input,
                                    }
                                }));
                            }
                            _ => {}
                        }
                    }
                    messages.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: Value::String(text_parts.join("\n")),
                        reasoning_content: if think_parts.is_empty() {
                            None
                        } else {
                            Some(think_parts.join("\n"))
                        },
                        tool_calls: if tool_calls.is_empty() {
                            None
                        } else {
                            Some(Value::Array(tool_calls))
                        },
                    });
                } else {
                    // User turn may contain plain text blocks and/or `tool_result` blocks
                    let mut user_text = Vec::new();
                    let mut tool_results = Vec::new();
                    for b in blocks {
                        match b.get("type").and_then(|x| x.as_str()) {
                            Some("text") => {
                                if let Some(t) = b.get("text").and_then(|x| x.as_str()) {
                                    user_text.push(t.to_string());
                                }
                            }
                            Some("tool_result") => {
                                let content_val = b.get("content").cloned().unwrap_or(Value::Null);
                                tool_results.push(flatten_anthropic_text(&content_val));
                            }
                            _ => {}
                        }
                    }
                    for tr in tool_results {
                        messages.push(ChatMessage {
                            role: "tool".to_string(),
                            content: Value::String(tr),
                            reasoning_content: None,
                            tool_calls: None,
                        });
                    }
                    if !user_text.is_empty() {
                        messages.push(ChatMessage {
                            role: "user".to_string(),
                            content: Value::String(user_text.join("\n")),
                            reasoning_content: None,
                            tool_calls: None,
                        });
                    }
                }
            }
            _ => {
                messages.push(ChatMessage {
                    role: m.role.clone(),
                    content: Value::String(String::new()),
                    reasoning_content: None,
                    tool_calls: None,
                });
            }
        }
    }

    // 3. Tools conversion (Anthropic -> OpenAI/Qwen tool schema)
    let tools = req.tools.as_ref().filter(|t| !t.is_empty()).map(|ts| {
        Value::Array(
            ts.iter()
                .map(|t| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description.clone().unwrap_or_default(),
                            "parameters": t.input_schema.clone().unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                        }
                    })
                })
                .collect(),
        )
    });

    // 4. Thinking / budget mapping
    let (reasoning_effort, reasoning_budget_tokens) = match &req.thinking {
        Some(cfg) if cfg.kind == "disabled" => (Some("none".to_string()), None),
        Some(cfg) => (Some("medium".to_string()), cfg.budget_tokens),
        None => (None, None),
    };

    ChatCompletionRequest {
        model: req.model.clone(),
        messages,
        temperature: req.temperature.unwrap_or(0.6),
        top_p: req.top_p.unwrap_or(0.95),
        top_k: req.top_k,
        min_p: None,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: None,
        max_tokens: Some(req.max_tokens),
        max_completion_tokens: None,
        stream: req.stream,
        stream_options: None,
        stop: req.stop_sequences.clone().map(StopParam::Many),
        seed: None,
        tools,
        reasoning_effort,
        chat_template_kwargs: None,
        reasoning_budget_tokens,
    }
}

fn flatten_anthropic_text(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(arr) => arr
            .iter()
            .filter_map(|item| {
                if let Some(s) = item.as_str() {
                    Some(s.to_string())
                } else if item.get("type").and_then(|t| t.as_str()) == Some("text") {
                    item.get("text").and_then(|t| t.as_str()).map(str::to_string)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

pub async fn anthropic_messages(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Response {
    state.metrics.record_request(true);
    let active_guard = state.metrics.track_active();
    let chat_req = anthropic_to_chat_request(&req);
    let has_tools = chat_req.has_tools();
    let think_tags = state.template.profile().think_tags.clone();

    let rendered = match state.template.render(&chat_req) {
        Ok(r) => r,
        Err(e) => {
            state.metrics.record_error();
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "type": "error",
                    "error": { "type": "invalid_request_error", "message": format!("Template error: {e}") }
                })),
            )
                .into_response();
        }
    };

    let gen_req = GenerateRequest {
        prompt: rendered.prompt,
        max_tokens: chat_req.effective_max_tokens(state.default_max_tokens),
        temperature: chat_req.temperature,
        top_p: chat_req.top_p,
        top_k: chat_req.top_k,
        min_p: chat_req.min_p,
        presence_penalty: chat_req.presence_penalty,
        frequency_penalty: chat_req.frequency_penalty,
        repetition_penalty: chat_req.repetition_penalty,
        stops: chat_req.effective_stops(),
        seed: chat_req.seed,
        starts_in_think: rendered.starts_in_think,
        thinking_budget: chat_req
            .reasoning_budget_tokens
            .or(state.default_thinking_budget),
    };

    let msg_id = format!("msg_{}", &Uuid::new_v4().simple().to_string()[..24]);
    let model = state.backend.model_id().to_string();

    if req.stream {
        let rx = state.backend.generate(gen_req);
        let stream = build_anthropic_sse_stream(
            rx,
            state.metrics.clone(),
            active_guard,
            msg_id,
            model,
            rendered.starts_in_think,
            think_tags,
            has_tools,
        );
        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let _active = active_guard;
        let mut rx = state.backend.generate(gen_req);
        let mut parser = ThinkParser::with_tags(rendered.starts_in_think, think_tags);
        let mut reasoning = String::new();
        let mut content_raw = String::new();

        while let Some(ev) = rx.recv().await {
            match ev {
                BackendEvent::PromptEvaluated { .. } => {}
                BackendEvent::Token { text, .. } => {
                    let d = parser.push(&text);
                    reasoning.push_str(&d.reasoning);
                    content_raw.push_str(&d.content);
                }
                BackendEvent::Finished {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    prompt_ms,
                    gen_ms,
                } => {
                    let tail = parser.finish();
                    reasoning.push_str(&tail.reasoning);
                    content_raw.push_str(&tail.content);

                    state
                        .metrics
                        .record_completion(prompt_tokens, completion_tokens, prompt_ms, gen_ms);

                    let mut blocks = Vec::new();
                    if !reasoning.is_empty() {
                        blocks.push(AnthropicContentBlock::Thinking {
                            thinking: reasoning,
                        });
                    }

                    let (clean_text, tool_calls) = if has_tools {
                        extract_tool_calls(&content_raw, "toolu_")
                    } else {
                        (content_raw, Vec::new())
                    };

                    if !clean_text.is_empty() {
                        blocks.push(AnthropicContentBlock::Text { text: clean_text });
                    }
                    let has_emitted_tools = !tool_calls.is_empty();
                    for tc in tool_calls {
                        blocks.push(AnthropicContentBlock::ToolUse {
                            id: tc.id,
                            name: tc.name,
                            input: tc.arguments,
                        });
                    }
                    if blocks.is_empty() {
                        blocks.push(AnthropicContentBlock::Text {
                            text: String::new(),
                        });
                    }

                    let stop_reason = if has_emitted_tools {
                        "tool_use"
                    } else if finish_reason == "length" {
                        "max_tokens"
                    } else {
                        "end_turn"
                    };

                    return Json(json!({
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": blocks,
                        "stop_reason": stop_reason,
                        "stop_sequence": Value::Null,
                        "usage": {
                            "input_tokens": prompt_tokens,
                            "output_tokens": completion_tokens,
                        }
                    }))
                    .into_response();
                }
                BackendEvent::Error(msg) => {
                    state.metrics.record_error();
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({
                            "type": "error",
                            "error": { "type": "api_error", "message": msg }
                        })),
                    )
                        .into_response();
                }
            }
        }

        state.metrics.record_error();
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "type": "error",
                "error": { "type": "api_error", "message": "Backend closed stream unexpectedly" }
            })),
        )
            .into_response()
    }
}

#[allow(clippy::too_many_arguments)]
fn build_anthropic_sse_stream(
    mut rx: tokio::sync::mpsc::Receiver<BackendEvent>,
    metrics: Arc<crate::metrics::ServerMetrics>,
    _active_guard: crate::metrics::ActiveRequestGuard,
    msg_id: String,
    model: String,
    starts_in_think: bool,
    think_tags: Option<(String, String)>,
    has_tools: bool,
) -> impl Stream<Item = Result<Event, Infallible>> {
    async_stream::stream! {
        let _active = _active_guard;
        let mut parser = ThinkParser::with_tags(starts_in_think, think_tags);
        let mut tool_parser = ToolStreamParser::new("toolu_");
        let mut sent_start = false;
        let mut next_block_idx: usize = 0;
        let mut open_block: Option<(usize, &'static str)> = None; // (index, "thinking" | "text")
        let mut emitted_any_tool = false;

        while let Some(ev) = rx.recv().await {
            match ev {
                BackendEvent::PromptEvaluated { prompt_tokens, .. } => {
                    if !sent_start {
                        sent_start = true;
                        let start_ev = json!({
                            "type": "message_start",
                            "message": {
                                "id": msg_id,
                                "type": "message",
                                "role": "assistant",
                                "model": model,
                                "content": [],
                                "stop_reason": Value::Null,
                                "stop_sequence": Value::Null,
                                "usage": { "input_tokens": prompt_tokens, "output_tokens": 0 }
                            }
                        });
                        yield Ok(Event::default().event("message_start").data(start_ev.to_string()));
                    }
                }
                BackendEvent::Token { text, .. } => {
                    if !sent_start {
                        sent_start = true;
                        let start_ev = json!({
                            "type": "message_start",
                            "message": {
                                "id": msg_id,
                                "type": "message",
                                "role": "assistant",
                                "model": model,
                                "content": [],
                                "stop_reason": Value::Null,
                                "stop_sequence": Value::Null,
                                "usage": { "input_tokens": 0, "output_tokens": 0 }
                            }
                        });
                        yield Ok(Event::default().event("message_start").data(start_ev.to_string()));
                    }

                    let d = parser.push(&text);

                    if !d.reasoning.is_empty() {
                        if open_block.map(|(_, k)| k) != Some("thinking") {
                            if let Some((prev_idx, _)) = open_block.take() {
                                yield Ok(Event::default().event("content_block_stop").data(
                                    json!({"type": "content_block_stop", "index": prev_idx}).to_string()
                                ));
                            }
                            let idx = next_block_idx;
                            next_block_idx += 1;
                            open_block = Some((idx, "thinking"));
                            yield Ok(Event::default().event("content_block_start").data(
                                json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": {"type": "thinking", "thinking": ""}
                                }).to_string()
                            ));
                        }
                        let idx = open_block.unwrap().0;
                        yield Ok(Event::default().event("content_block_delta").data(
                            json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "thinking_delta", "thinking": d.reasoning}
                            }).to_string()
                        ));
                    }

                    if !d.content.is_empty() {
                        let (txt, tcs) = if has_tools {
                            let o = tool_parser.push(&d.content);
                            (o.text, o.tool_calls)
                        } else {
                            (d.content, Vec::new())
                        };

                        if !txt.is_empty() {
                            if open_block.map(|(_, k)| k) != Some("text") {
                                if let Some((prev_idx, _)) = open_block.take() {
                                    yield Ok(Event::default().event("content_block_stop").data(
                                        json!({"type": "content_block_stop", "index": prev_idx}).to_string()
                                    ));
                                }
                                let idx = next_block_idx;
                                next_block_idx += 1;
                                open_block = Some((idx, "text"));
                                yield Ok(Event::default().event("content_block_start").data(
                                    json!({
                                        "type": "content_block_start",
                                        "index": idx,
                                        "content_block": {"type": "text", "text": ""}
                                    }).to_string()
                                ));
                            }
                            let idx = open_block.unwrap().0;
                            yield Ok(Event::default().event("content_block_delta").data(
                                json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {"type": "text_delta", "text": txt}
                                }).to_string()
                            ));
                        }

                        for tc in tcs {
                            if let Some((prev_idx, _)) = open_block.take() {
                                yield Ok(Event::default().event("content_block_stop").data(
                                    json!({"type": "content_block_stop", "index": prev_idx}).to_string()
                                ));
                            }
                            emitted_any_tool = true;
                            let idx = next_block_idx;
                            next_block_idx += 1;
                            yield Ok(Event::default().event("content_block_start").data(
                                json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": tc.id,
                                        "name": tc.name,
                                        "input": {}
                                    }
                                }).to_string()
                            ));
                            let partial_json = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into());
                            yield Ok(Event::default().event("content_block_delta").data(
                                json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {"type": "input_json_delta", "partial_json": partial_json}
                                }).to_string()
                            ));
                            yield Ok(Event::default().event("content_block_stop").data(
                                json!({"type": "content_block_stop", "index": idx}).to_string()
                            ));
                        }
                    }
                }
                BackendEvent::Finished {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    prompt_ms,
                    gen_ms,
                } => {
                    metrics.record_completion(prompt_tokens, completion_tokens, prompt_ms, gen_ms);

                    let tail = parser.finish();
                    if !tail.reasoning.is_empty() {
                        if open_block.map(|(_, k)| k) != Some("thinking") {
                            if let Some((prev_idx, _)) = open_block.take() {
                                yield Ok(Event::default().event("content_block_stop").data(
                                    json!({"type": "content_block_stop", "index": prev_idx}).to_string()
                                ));
                            }
                            let idx = next_block_idx;
                            next_block_idx += 1;
                            open_block = Some((idx, "thinking"));
                            yield Ok(Event::default().event("content_block_start").data(
                                json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": {"type": "thinking", "thinking": ""}
                                }).to_string()
                            ));
                        }
                        let idx = open_block.unwrap().0;
                        yield Ok(Event::default().event("content_block_delta").data(
                            json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "thinking_delta", "thinking": tail.reasoning}
                            }).to_string()
                        ));
                    }
                    if !tail.content.is_empty() || has_tools {
                        let tail_out = if has_tools {
                            let mut o = tool_parser.push(&tail.content);
                            let fin = tool_parser.finish();
                            o.text.push_str(&fin.text);
                            o.tool_calls.extend(fin.tool_calls);
                            o
                        } else {
                            crate::tool_parser::ToolStreamOutput {
                                text: tail.content,
                                tool_calls: Vec::new(),
                            }
                        };
                        if !tail_out.text.is_empty() {
                            if open_block.map(|(_, k)| k) != Some("text") {
                                if let Some((prev_idx, _)) = open_block.take() {
                                    yield Ok(Event::default().event("content_block_stop").data(
                                        json!({"type": "content_block_stop", "index": prev_idx}).to_string()
                                    ));
                                }
                                let idx = next_block_idx;
                                next_block_idx += 1;
                                open_block = Some((idx, "text"));
                                yield Ok(Event::default().event("content_block_start").data(
                                    json!({
                                        "type": "content_block_start",
                                        "index": idx,
                                        "content_block": {"type": "text", "text": ""}
                                    }).to_string()
                                ));
                            }
                            let idx = open_block.unwrap().0;
                            yield Ok(Event::default().event("content_block_delta").data(
                                json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {"type": "text_delta", "text": tail_out.text}
                                }).to_string()
                            ));
                        }
                        for tc in tail_out.tool_calls {
                            if let Some((prev_idx, _)) = open_block.take() {
                                yield Ok(Event::default().event("content_block_stop").data(
                                    json!({"type": "content_block_stop", "index": prev_idx}).to_string()
                                ));
                            }
                            emitted_any_tool = true;
                            let idx = next_block_idx;
                            next_block_idx += 1;
                            yield Ok(Event::default().event("content_block_start").data(
                                json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": tc.id,
                                        "name": tc.name,
                                        "input": {}
                                    }
                                }).to_string()
                            ));
                            let partial_json = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into());
                            yield Ok(Event::default().event("content_block_delta").data(
                                json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {"type": "input_json_delta", "partial_json": partial_json}
                                }).to_string()
                            ));
                            yield Ok(Event::default().event("content_block_stop").data(
                                json!({"type": "content_block_stop", "index": idx}).to_string()
                            ));
                        }
                    }

                    if let Some((prev_idx, _)) = open_block.take() {
                        yield Ok(Event::default().event("content_block_stop").data(
                            json!({"type": "content_block_stop", "index": prev_idx}).to_string()
                        ));
                    }

                    let stop_reason = if emitted_any_tool {
                        "tool_use"
                    } else if finish_reason == "length" {
                        "max_tokens"
                    } else {
                        "end_turn"
                    };

                    yield Ok(Event::default().event("message_delta").data(
                        json!({
                            "type": "message_delta",
                            "delta": { "stop_reason": stop_reason, "stop_sequence": Value::Null },
                            "usage": { "output_tokens": completion_tokens }
                        }).to_string()
                    ));
                    yield Ok(Event::default().event("message_stop").data(
                        json!({"type": "message_stop"}).to_string()
                    ));
                    break;
                }
                BackendEvent::Error(msg) => {
                    metrics.record_error();
                    yield Ok(Event::default().event("error").data(
                        json!({"type": "error", "error": {"type": "api_error", "message": msg}}).to_string()
                    ));
                    break;
                }
            }
        }
    }
}
