use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_core::Stream;
use serde_json::json;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tower_http::cors::CorsLayer;
use uuid::Uuid;

use crate::anthropic::anthropic_messages;
use crate::backend::{BackendEvent, GenerateRequest, InferenceBackend};
use crate::metrics::ServerMetrics;
use crate::protocol::{
    AssistantMessage, ChatChoice, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ModelInfo, ModelsResponse, OpenAiToolCall, OpenAiToolCallFunction,
    StreamChoice, StreamDelta, StreamToolCallDelta, Timings, Usage,
};
use crate::template::TemplateEngine;
use crate::think_parser::ThinkParser;
use crate::tool_parser::{ToolStreamOutput, ToolStreamParser, extract_tool_calls};

pub struct AppState {
    pub backend: Arc<dyn InferenceBackend>,
    pub template: Arc<TemplateEngine>,
    pub metrics: Arc<ServerMetrics>,
    pub default_max_tokens: usize,
    pub default_thinking_budget: Option<usize>,
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(anthropic_messages))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn health(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "model": state.backend.model_id(),
        "profile": state.template.profile(),
    }))
}

async fn metrics(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.metrics.snapshot())
}

async fn list_models(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let now = unix_now();
    Json(ModelsResponse {
        object: "list".to_string(),
        data: vec![ModelInfo {
            id: state.backend.model_id().to_string(),
            object: "model".to_string(),
            created: now,
            owned_by: "tokwire".to_string(),
        }],
    })
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    state.metrics.record_request(false);
    let active_guard = state.metrics.track_active();
    let has_tools = req.has_tools();
    let think_tags = state.template.profile().think_tags.clone();

    let rendered = match state.template.render(&req) {
        Ok(r) => r,
        Err(e) => {
            state.metrics.record_error();
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": { "message": format!("Template error: {e}") } })),
            )
                .into_response();
        }
    };

    let gen_req = GenerateRequest {
        prompt: rendered.prompt,
        max_tokens: req.effective_max_tokens(state.default_max_tokens),
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        repetition_penalty: req.repetition_penalty,
        stops: req.effective_stops(),
        seed: req.seed,
        starts_in_think: rendered.starts_in_think,
        thinking_budget: req.reasoning_budget_tokens.or(state.default_thinking_budget),
    };

    let req_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = unix_now();
    let model = state.backend.model_id().to_string();

    if req.stream {
        let include_usage = req.include_usage_in_stream();
        let rx = state.backend.generate(gen_req);
        let stream = build_sse_stream(
            rx,
            state.metrics.clone(),
            active_guard,
            req_id,
            created,
            model,
            rendered.starts_in_think,
            think_tags,
            include_usage,
            has_tools,
        );
        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let _active = active_guard;
        let mut rx = state.backend.generate(gen_req);
        let t0 = Instant::now();
        let mut t_first: Option<Instant> = None;
        let mut parser = ThinkParser::with_tags(rendered.starts_in_think, think_tags);
        let mut reasoning = String::new();
        let mut content_raw = String::new();
        let mut reasoning_tokens = 0usize;

        while let Some(ev) = rx.recv().await {
            match ev {
                BackendEvent::PromptEvaluated { .. } => {}
                BackendEvent::Token { text, tokens } => {
                    if t_first.is_none() {
                        t_first = Some(Instant::now());
                    }
                    let was_in_think = parser.is_in_think();
                    let d = parser.push(&text);
                    if was_in_think && !d.reasoning.is_empty() {
                        reasoning_tokens += tokens;
                    }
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

                    let (clean_content, parsed_tools) = if has_tools {
                        extract_tool_calls(&content_raw, "call_")
                    } else {
                        (content_raw, Vec::new())
                    };

                    let (final_content, final_tool_calls, final_finish_reason) =
                        if !parsed_tools.is_empty() {
                            let oai_tools: Vec<OpenAiToolCall> = parsed_tools
                                .into_iter()
                                .map(|tc| OpenAiToolCall {
                                    id: tc.id,
                                    kind: "function".to_string(),
                                    function: OpenAiToolCallFunction {
                                        name: tc.name,
                                        arguments: serde_json::to_string(&tc.arguments)
                                            .unwrap_or_else(|_| "{}".to_string()),
                                    },
                                })
                                .collect();
                            let c = if clean_content.is_empty() {
                                None
                            } else {
                                Some(clean_content)
                            };
                            (c, Some(oai_tools), "tool_calls".to_string())
                        } else {
                            (Some(clean_content), None, finish_reason)
                        };

                    let ttft_ms = t_first
                        .map(|tf| tf.duration_since(t0).as_secs_f64() * 1000.0)
                        .unwrap_or(prompt_ms);
                    let timings = make_timings(
                        prompt_tokens,
                        prompt_ms,
                        completion_tokens,
                        gen_ms,
                        ttft_ms,
                    );
                    let resp = ChatCompletionResponse {
                        id: req_id,
                        object: "chat.completion".to_string(),
                        created,
                        model,
                        choices: vec![ChatChoice {
                            index: 0,
                            message: AssistantMessage {
                                role: "assistant".to_string(),
                                content: final_content,
                                reasoning_content: if reasoning.is_empty() {
                                    None
                                } else {
                                    Some(reasoning)
                                },
                                tool_calls: final_tool_calls,
                            },
                            finish_reason: final_finish_reason,
                        }],
                        usage: Usage {
                            prompt_tokens,
                            completion_tokens,
                            total_tokens: prompt_tokens + completion_tokens,
                            reasoning_tokens: if reasoning_tokens > 0 {
                                Some(reasoning_tokens)
                            } else {
                                None
                            },
                        },
                        timings: Some(timings),
                    };
                    return Json(resp).into_response();
                }
                BackendEvent::Error(msg) => {
                    state.metrics.record_error();
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({ "error": { "message": msg } })),
                    )
                        .into_response();
                }
            }
        }

        state.metrics.record_error();
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": { "message": "Backend closed stream unexpectedly" } })),
        )
            .into_response()
    }
}

#[allow(clippy::too_many_arguments)]
fn build_sse_stream(
    mut rx: tokio::sync::mpsc::Receiver<BackendEvent>,
    metrics: Arc<ServerMetrics>,
    _active_guard: crate::metrics::ActiveRequestGuard,
    req_id: String,
    created: u64,
    model: String,
    starts_in_think: bool,
    think_tags: Option<(String, String)>,
    include_usage: bool,
    has_tools: bool,
) -> impl Stream<Item = Result<Event, Infallible>> {
    async_stream::stream! {
        let _active = _active_guard;
        let t0 = Instant::now();
        let mut t_first: Option<Instant> = None;
        let mut sent_role = false;
        let mut parser = ThinkParser::with_tags(starts_in_think, think_tags);
        let mut tool_parser = ToolStreamParser::new("call_");
        let mut reasoning_tokens = 0usize;
        let mut next_tool_idx = 0usize;

        while let Some(ev) = rx.recv().await {
            match ev {
                BackendEvent::PromptEvaluated { .. } => {}
                BackendEvent::Token { text, tokens } => {
                    if t_first.is_none() {
                        t_first = Some(Instant::now());
                    }
                    let was_in_think = parser.is_in_think();
                    let d = parser.push(&text);
                    if was_in_think && !d.reasoning.is_empty() {
                        reasoning_tokens += tokens;
                    }

                    let (emit_content, emit_tools) = if !d.content.is_empty() && has_tools {
                        let o = tool_parser.push(&d.content);
                        (o.text, o.tool_calls)
                    } else {
                        (d.content, Vec::new())
                    };

                    if d.reasoning.is_empty() && emit_content.is_empty() && emit_tools.is_empty() {
                        continue;
                    }

                    let tool_deltas = if emit_tools.is_empty() {
                        None
                    } else {
                        let mut v = Vec::with_capacity(emit_tools.len());
                        for tc in emit_tools {
                            let idx = next_tool_idx;
                            next_tool_idx += 1;
                            v.push(StreamToolCallDelta {
                                index: idx,
                                id: tc.id,
                                kind: "function".to_string(),
                                function: OpenAiToolCallFunction {
                                    name: tc.name,
                                    arguments: serde_json::to_string(&tc.arguments)
                                        .unwrap_or_else(|_| "{}".to_string()),
                                },
                            });
                        }
                        Some(v)
                    };

                    let role = if !sent_role {
                        sent_role = true;
                        Some("assistant".to_string())
                    } else {
                        None
                    };
                    let chunk = ChatCompletionChunk {
                        id: req_id.clone(),
                        object: "chat.completion.chunk".to_string(),
                        created,
                        model: model.clone(),
                        choices: vec![StreamChoice {
                            index: 0,
                            delta: StreamDelta {
                                role,
                                content: if emit_content.is_empty() { None } else { Some(emit_content) },
                                reasoning_content: if d.reasoning.is_empty() { None } else { Some(d.reasoning) },
                                tool_calls: tool_deltas,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                        timings: None,
                    };
                    if let Ok(json_str) = serde_json::to_string(&chunk) {
                        yield Ok(Event::default().data(json_str));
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
                    let tail_tools_out = if has_tools {
                        let mut o = tool_parser.push(&tail.content);
                        let fin = tool_parser.finish();
                        o.text.push_str(&fin.text);
                        o.tool_calls.extend(fin.tool_calls);
                        o
                    } else {
                        ToolStreamOutput {
                            text: tail.content,
                            tool_calls: Vec::new(),
                        }
                    };

                    if !tail.reasoning.is_empty()
                        || !tail_tools_out.text.is_empty()
                        || !tail_tools_out.tool_calls.is_empty()
                    {
                        let tool_deltas = if tail_tools_out.tool_calls.is_empty() {
                            None
                        } else {
                            let mut v = Vec::with_capacity(tail_tools_out.tool_calls.len());
                            for tc in tail_tools_out.tool_calls {
                                let idx = next_tool_idx;
                                next_tool_idx += 1;
                                v.push(StreamToolCallDelta {
                                    index: idx,
                                    id: tc.id,
                                    kind: "function".to_string(),
                                    function: OpenAiToolCallFunction {
                                        name: tc.name,
                                        arguments: serde_json::to_string(&tc.arguments)
                                            .unwrap_or_else(|_| "{}".to_string()),
                                    },
                                });
                            }
                            Some(v)
                        };

                        let chunk = ChatCompletionChunk {
                            id: req_id.clone(),
                            object: "chat.completion.chunk".to_string(),
                            created,
                            model: model.clone(),
                            choices: vec![StreamChoice {
                                index: 0,
                                delta: StreamDelta {
                                    role: if !sent_role { Some("assistant".to_string()) } else { None },
                                    content: if tail_tools_out.text.is_empty() {
                                        None
                                    } else {
                                        Some(tail_tools_out.text)
                                    },
                                    reasoning_content: if tail.reasoning.is_empty() {
                                        None
                                    } else {
                                        Some(tail.reasoning)
                                    },
                                    tool_calls: tool_deltas,
                                },
                                finish_reason: None,
                            }],
                            usage: None,
                            timings: None,
                        };
                        if let Ok(json_str) = serde_json::to_string(&chunk) {
                            yield Ok(Event::default().data(json_str));
                        }
                    }

                    let ttft_ms = t_first
                        .map(|tf| tf.duration_since(t0).as_secs_f64() * 1000.0)
                        .unwrap_or(prompt_ms);
                    let timings = make_timings(
                        prompt_tokens,
                        prompt_ms,
                        completion_tokens,
                        gen_ms,
                        ttft_ms,
                    );
                    let usage = if include_usage {
                        Some(Usage {
                            prompt_tokens,
                            completion_tokens,
                            total_tokens: prompt_tokens + completion_tokens,
                            reasoning_tokens: if reasoning_tokens > 0 { Some(reasoning_tokens) } else { None },
                        })
                    } else {
                        None
                    };

                    let final_reason = if next_tool_idx > 0 {
                        "tool_calls".to_string()
                    } else {
                        finish_reason
                    };

                    let final_chunk = ChatCompletionChunk {
                        id: req_id.clone(),
                        object: "chat.completion.chunk".to_string(),
                        created,
                        model: model.clone(),
                        choices: vec![StreamChoice {
                            index: 0,
                            delta: StreamDelta::default(),
                            finish_reason: Some(final_reason),
                        }],
                        usage,
                        timings: Some(timings),
                    };
                    if let Ok(json_str) = serde_json::to_string(&final_chunk) {
                        yield Ok(Event::default().data(json_str));
                    }
                    yield Ok(Event::default().data("[DONE]"));
                    break;
                }
                BackendEvent::Error(msg) => {
                    metrics.record_error();
                    let err = json!({ "error": { "message": msg } });
                    yield Ok(Event::default().data(err.to_string()));
                    yield Ok(Event::default().data("[DONE]"));
                    break;
                }
            }
        }
    }
}

fn make_timings(
    prompt_tokens: usize,
    prompt_ms: f64,
    completion_tokens: usize,
    gen_ms: f64,
    ttft_ms: f64,
) -> Timings {
    let prompt_s = (prompt_ms / 1000.0).max(1e-6);
    let gen_s = (gen_ms / 1000.0).max(1e-6);
    Timings {
        prompt_n: prompt_tokens,
        prompt_ms,
        prompt_per_second: prompt_tokens as f64 / prompt_s,
        predicted_n: completion_tokens,
        predicted_ms: gen_ms,
        predicted_per_second: completion_tokens as f64 / gen_s,
        ttft_ms,
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
