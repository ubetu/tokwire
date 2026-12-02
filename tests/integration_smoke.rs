use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use tokwire::backend::{
    BinaryWorkerBackend, InferenceBackend, MockBackend, MockConfig, SubprocessBackend,
};
use tokwire::metrics::ServerMetrics;
use tokwire::server::{AppState, build_router};
use tokwire::template::TemplateEngine;
use tokwire::tokenizer::NativeTokenizer;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use tower::ServiceExt;

fn build_mock_router(cfg: MockConfig) -> axum::Router {
    let real_tpl = PathBuf::from(r"C:\llms\exllamav3\Qwen3.8-27B-EXL3-3.5bpw\chat_template.jinja");
    let template = if real_tpl.exists() {
        Arc::new(TemplateEngine::from_file(&real_tpl, "medium".into()).unwrap())
    } else {
        Arc::new(TemplateEngine::default_qwen38("medium".into()).unwrap())
    };
    let state = Arc::new(AppState {
        backend: Arc::new(MockBackend::new(cfg)),
        template,
        metrics: Arc::new(ServerMetrics::new()),
        default_max_tokens: 512,
        default_thinking_budget: None,
    });
    build_router(state)
}

async fn send_req(
    router: &axum::Router,
    method: Method,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, String) {
    let bytes = match body {
        Some(v) => serde_json::to_vec(&v).unwrap(),
        None => Vec::new(),
    };
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(bytes))
        .unwrap();
    let resp = router.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let collected = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&collected).to_string())
}

struct ParsedOpenAiSse {
    reasoning: String,
    content: String,
    tool_calls: Vec<Value>,
    finish_reason: Option<String>,
    completion_tokens: usize,
    done: bool,
}

fn parse_sse(raw: &str) -> ParsedOpenAiSse {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut finish_reason = None;
    let mut completion_tokens = 0usize;
    let mut done = false;
    for line in raw.lines() {
        if let Some(payload) = line.strip_prefix("data:") {
            let payload = payload.trim();
            if payload == "[DONE]" {
                done = true;
                continue;
            }
            let v: Value = serde_json::from_str(payload).unwrap();
            if let Some(d) = v.pointer("/choices/0/delta") {
                if let Some(r) = d.get("reasoning_content").and_then(|x| x.as_str()) {
                    reasoning.push_str(r);
                }
                if let Some(c) = d.get("content").and_then(|x| x.as_str()) {
                    content.push_str(c);
                }
                if let Some(tcs) = d.get("tool_calls").and_then(|x| x.as_array()) {
                    tool_calls.extend(tcs.iter().cloned());
                }
            }
            if let Some(fr) = v.pointer("/choices/0/finish_reason").and_then(|x| x.as_str()) {
                finish_reason = Some(fr.to_string());
            }
            if let Some(ct) = v.pointer("/usage/completion_tokens").and_then(|x| x.as_u64()) {
                completion_tokens = ct as usize;
            }
        }
    }
    ParsedOpenAiSse {
        reasoning,
        content,
        tool_calls,
        finish_reason,
        completion_tokens,
        done,
    }
}

#[tokio::test]
async fn smoke_health_and_models() {
    let app = build_mock_router(MockConfig::default());
    let (st, body) = send_req(&app, Method::GET, "/health", None).await;
    assert_eq!(st, StatusCode::OK);
    assert!(body.contains("\"status\":\"ok\""));

    let (st, body) = send_req(&app, Method::GET, "/v1/models", None).await;
    assert_eq!(st, StatusCode::OK);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["data"][0]["id"], "mock-qwen3.8-27b");
}

#[tokio::test]
async fn smoke_non_stream_reasoning_split_and_timings() {
    let app = build_mock_router(MockConfig {
        think_tokens: 12,
        answer_tokens: 15,
        ..MockConfig::default()
    });

    let (st, body) = send_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "mock-qwen3.8-27b",
            "messages": [{"role": "user", "content": "Test math"}],
            "reasoning_effort": "medium",
            "stream": false
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let r = v["choices"][0]["message"]["reasoning_content"].as_str().unwrap();
    let c = v["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(r.contains("analyze"));
    assert!(c.contains("verified"));
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert!(v["timings"]["predicted_per_second"].as_f64().unwrap() > 0.0);
}

#[tokio::test]
async fn smoke_sse_stream_and_thinking_budget_and_effort_none() {
    let app = build_mock_router(MockConfig {
        think_tokens: 50,
        answer_tokens: 20,
        ..MockConfig::default()
    });

    let (st, raw_capped) = send_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "mock-qwen3.8-27b",
            "messages": [{"role": "user", "content": "Think short"}],
            "reasoning_effort": "medium",
            "reasoning_budget_tokens": 5,
            "stream": true
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let s = parse_sse(&raw_capped);
    assert!(s.done);
    assert!(!s.reasoning.is_empty());
    assert!(!s.content.is_empty());
    assert!(s.completion_tokens <= 27, "Expected capped completion <= 27, got {}", s.completion_tokens);

    let (st, raw_none) = send_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "mock-qwen3.8-27b",
            "messages": [{"role": "user", "content": "No thinking"}],
            "reasoning_effort": "none",
            "stream": true
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let s = parse_sse(&raw_none);
    assert!(s.done);
    assert!(s.reasoning.is_empty());
    assert!(!s.content.is_empty());
}

#[tokio::test]
async fn smoke_max_tokens_truncates_with_length_reason() {
    let app = build_mock_router(MockConfig {
        think_tokens: 30,
        answer_tokens: 30,
        ..MockConfig::default()
    });

    let (st, body) = send_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "mock-qwen3.8-27b",
            "messages": [{"role": "user", "content": "Cut me off"}],
            "max_tokens": 5,
            "stream": false
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 5);
}

#[tokio::test]
async fn smoke_openai_tool_calls_non_stream_and_sse() {
    let app = build_mock_router(MockConfig {
        think_tokens: 6,
        answer_tokens: 10,
        ..MockConfig::default()
    });

    let tools = json!([{
        "type": "function",
        "function": {
            "name": "run_check",
            "description": "Run verification",
            "parameters": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "mode": {"type": "string"}
                }
            }
        }
    }]);

    // Non-streaming tool_calls
    let (st, body) = send_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "mock-qwen3.8-27b",
            "messages": [{"role": "user", "content": "Run check"}],
            "tools": tools,
            "stream": false
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(v["choices"][0]["message"]["content"], "Let me run the tool.");
    let tcs = v["choices"][0]["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(tcs.len(), 1);
    assert_eq!(tcs[0]["function"]["name"], "run_check");
    let parsed_args: Value =
        serde_json::from_str(tcs[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(parsed_args, json!({"n": 42, "mode": "fast"}));

    // Streaming SSE tool_calls (with split `<tool_` / `call>` tags)
    let (st, raw_sse) = send_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "mock-qwen3.8-27b",
            "messages": [{"role": "user", "content": "Run check streaming"}],
            "tools": tools,
            "stream": true
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let s = parse_sse(&raw_sse);
    assert!(s.done);
    assert_eq!(s.finish_reason.as_deref(), Some("tool_calls"));
    assert!(s.content.contains("Let me run the tool."));
    assert!(!s.content.contains("<tool_call>"));
    assert_eq!(s.tool_calls.len(), 1);
    assert_eq!(s.tool_calls[0]["function"]["name"], "run_check");
    let sse_args: Value =
        serde_json::from_str(s.tool_calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(sse_args, json!({"n": 42, "mode": "fast"}));
}

#[tokio::test]
async fn smoke_anthropic_messages_non_stream_thinking_and_tool_use() {
    let app = build_mock_router(MockConfig {
        think_tokens: 10,
        answer_tokens: 12,
        ..MockConfig::default()
    });

    let (st, body) = send_req(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": "mock-qwen3.8-27b",
            "system": "You are a helpful coding assistant.",
            "max_tokens": 512,
            "thinking": {"type": "enabled", "budget_tokens": 6},
            "tools": [{
                "name": "run_check",
                "description": "Run check",
                "input_schema": {"type": "object", "properties": {"n": {"type": "integer"}}}
            }],
            "messages": [{"role": "user", "content": "Check n=42"}]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["type"], "message");
    assert_eq!(v["role"], "assistant");
    assert_eq!(v["stop_reason"], "tool_use");
    let blocks = v["content"].as_array().unwrap();
    assert_eq!(blocks[0]["type"], "thinking");
    assert!(!blocks[0]["thinking"].as_str().unwrap().is_empty());
    assert_eq!(blocks[1]["type"], "text");
    assert_eq!(blocks[1]["text"], "Let me run the tool.");
    assert_eq!(blocks[2]["type"], "tool_use");
    assert_eq!(blocks[2]["name"], "run_check");
    assert_eq!(blocks[2]["input"], json!({"n": 42, "mode": "fast"}));
    assert!(blocks[2]["id"].as_str().unwrap().starts_with("toolu_"));
}

#[tokio::test]
async fn smoke_anthropic_messages_sse_and_multi_turn_tool_result() {
    let app = build_mock_router(MockConfig {
        think_tokens: 6,
        answer_tokens: 8,
        ..MockConfig::default()
    });

    // Turn 1: SSE stream producing thinking + text + tool_use
    let (st, raw_sse) = send_req(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": "mock-qwen3.8-27b",
            "max_tokens": 256,
            "stream": true,
            "thinking": {"type": "enabled", "budget_tokens": 6},
            "tools": [{
                "name": "run_check",
                "description": "Run check",
                "input_schema": {"type": "object"}
            }],
            "messages": [{"role": "user", "content": "Check please"}]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(raw_sse.contains("event: message_start"));
    assert!(raw_sse.contains("thinking_delta"));
    assert!(raw_sse.contains("text_delta"));
    assert!(raw_sse.contains("input_json_delta"));
    assert!(raw_sse.contains("\"stop_reason\":\"tool_use\""));
    assert!(raw_sse.contains("event: message_stop"));

    // Turn 2: multi-turn with assistant tool_use + user tool_result + thinking disabled
    let (st, body) = send_req(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": "mock-qwen3.8-27b",
            "max_tokens": 256,
            "stream": false,
            "thinking": {"type": "disabled"},
            "tools": [{
                "name": "run_check",
                "description": "Run check",
                "input_schema": {"type": "object"}
            }],
            "messages": [
                {"role": "user", "content": "Check please"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Running check."},
                        {"type": "tool_use", "id": "toolu_abc", "name": "run_check", "input": {"n": 42}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_abc", "content": "OK: passed"}
                    ]
                }
            ]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "body={body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["stop_reason"], "end_turn");
    let blocks = v["content"].as_array().unwrap();
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0]["type"], "text");
    assert!(blocks[0]["text"].as_str().unwrap().contains("verified"));
}

#[tokio::test]
async fn smoke_metrics_endpoint_tracks_openai_and_anthropic() {
    let app = build_mock_router(MockConfig {
        think_tokens: 4,
        answer_tokens: 6,
        ..MockConfig::default()
    });

    let _ = send_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "mock-qwen3.8-27b",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": false
        })),
    )
    .await;

    let _ = send_req(
        &app,
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": "mock-qwen3.8-27b",
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "Hi Anthropic"}]
        })),
    )
    .await;

    let (st, body) = send_req(&app, Method::GET, "/metrics", None).await;
    assert_eq!(st, StatusCode::OK);
    let m: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(m["requests_total"], 2);
    assert_eq!(m["requests_openai"], 1);
    assert_eq!(m["requests_anthropic"], 1);
    assert_eq!(m["requests_errors"], 0);
    assert!(m["prompt_tokens_total"].as_u64().unwrap() > 0);
    assert!(m["completion_tokens_total"].as_u64().unwrap() >= 20);
}

#[tokio::test]
async fn smoke_subprocess_ndjson_protocol_with_python_mock_worker() {
    let script = r#"
import json, sys
print(json.dumps({"type": "ready", "model_id": "py-mock-ipc"}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    print(json.dumps({"type": "prompt", "prompt_tokens": 10, "prompt_ms": 1.0}), flush=True)
    for tok in ["think ", "done</think>\n\n", "hello ", "ipc!"]:
        print(json.dumps({"type": "token", "text": tok, "tokens": 1}), flush=True)
    print(json.dumps({"type": "done", "finish_reason": "stop", "prompt_tokens": 10, "completion_tokens": 4, "prompt_ms": 1.0, "gen_ms": 2.0}), flush=True)
"#;
    let backend = SubprocessBackend::spawn(
        "python",
        &["-u".to_string(), "-c".to_string(), script.to_string()],
        "fallback".into(),
    )
    .await
    .unwrap();
    assert_eq!(backend.model_id(), "py-mock-ipc");

    let state = Arc::new(AppState {
        backend: Arc::new(backend),
        template: Arc::new(TemplateEngine::default_qwen38("medium".into()).unwrap()),
        metrics: Arc::new(ServerMetrics::new()),
        default_max_tokens: 64,
        default_thinking_budget: None,
    });
    let app = build_router(state);

    let (st, raw) = send_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "py-mock-ipc",
            "messages": [{"role": "user", "content": "ping"}],
            "stream": true
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let s = parse_sse(&raw);
    assert!(s.done);
    assert_eq!(s.reasoning, "think done");
    assert_eq!(s.content, "hello ipc!");
}

#[tokio::test]
async fn smoke_binary_ipc_batched_mtp_and_native_tokenizer_and_stop() {
    let tok = Arc::new(
        NativeTokenizer::from_vocab_for_test(&[
            ("think ", false),    // 0
            ("hard", false),      // 1
            ("</think>", false),  // 2
            ("\n\n", false),      // 3
            ("Hello ", false),    // 4
            ("Rust!", false),     // 5
            (" STOP", false),     // 6
            ("_NOW", false),      // 7
            (" ignored", false),  // 8
            ("<|im_end|>", true), // 9
        ])
        .unwrap(),
    );

    let script = r#"
import os, struct, sys
if os.name == "nt":
    import msvcrt
    msvcrt.setmode(sys.stdin.buffer.fileno(), os.O_BINARY)
    msvcrt.setmode(sys.stdout.buffer.fileno(), os.O_BINARY)
out = sys.stdout.buffer
inp = sys.stdin.buffer
def rd(n):
    b = bytearray()
    while len(b) < n:
        c = inp.read(n - len(b))
        if not c: return None
        b.extend(c)
    return bytes(b)
# READY
mid = b"bin-mock-mtp"
out.write(struct.pack("<BI", 0x10, len(mid)) + mid); out.flush()
HDR = struct.Struct("<IBIIIQffiffffIII")
while True:
    t = rd(1)
    if not t: break
    if t[0] == 0x03:
        rd(4)
        continue
    if t[0] != 0x01: break
    vals = HDR.unpack(rd(HDR.size))
    req_id = vals[0]
    n_in, n_st, n_cn = vals[-3], vals[-2], vals[-1]
    rd(n_in * 4); rd(n_st * 4); rd(n_cn * 4)
    # PROMPT
    out.write(struct.pack("<BIId", 0x11, req_id, max(1, n_in), 0.5)); out.flush()
    # Batched MTP round 1: [0, 1, 2, 3] ("think hard</think>\n\n")
    out.write(struct.pack("<BIH4I", 0x12, req_id, 4, 0, 1, 2, 3)); out.flush()
    # Batched MTP round 2: [4, 5, 6, 7, 8] ("Hello Rust! STOP_NOW ignored")
    out.write(struct.pack("<BIH5I", 0x12, req_id, 5, 4, 5, 6, 7, 8)); out.flush()
    # DONE
    out.write(struct.pack("<BIBIIdd", 0x13, req_id, 0, max(1, n_in), 9, 0.5, 1.5)); out.flush()
"#;
    let backend = BinaryWorkerBackend::spawn(
        "python",
        &["-u".to_string(), "-c".to_string(), script.to_string()],
        tok,
        "fallback".into(),
    )
    .await
    .unwrap();
    assert_eq!(backend.model_id(), "bin-mock-mtp");

    let state = Arc::new(AppState {
        backend: Arc::new(backend),
        template: Arc::new(TemplateEngine::default_qwen38("medium".into()).unwrap()),
        metrics: Arc::new(ServerMetrics::new()),
        default_max_tokens: 64,
        default_thinking_budget: None,
    });
    let app = build_router(state);

    let (st, raw) = send_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "bin-mock-mtp",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": ["STOP_NOW"],
            "stream": true
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let s = parse_sse(&raw);
    assert!(s.done);
    assert_eq!(s.reasoning, "think hard");
    assert_eq!(s.content, "Hello Rust! ");
    assert_eq!(s.finish_reason.as_deref(), Some("stop"));
}

#[tokio::test]
async fn smoke_concurrent_multi_agent_batching_and_independent_cancel() {
    let tok = Arc::new(
        NativeTokenizer::from_vocab_for_test(&[
            ("A1", false),        // 0
            ("A2", false),        // 1
            ("A3", false),        // 2
            ("A4", false),        // 3
            ("-ok", false),       // 4
            (" CUT", false),      // 5
            ("TAIL", false),      // 6
            ("</think>", false),  // 7
            ("\n", false),        // 8
            ("<|im_end|>", true), // 9
        ])
        .unwrap(),
    );

    // Mock continuous-batching worker: collects 4 concurrent requests and steps them round-robin!
    let script = r#"
import os, queue, struct, sys, threading, time
if os.name == "nt":
    import msvcrt
    msvcrt.setmode(sys.stdin.buffer.fileno(), os.O_BINARY)
    msvcrt.setmode(sys.stdout.buffer.fileno(), os.O_BINARY)
out = sys.stdout.buffer
inp = sys.stdin.buffer
def rd(n):
    b = bytearray()
    while len(b) < n:
        c = inp.read(n - len(b))
        if not c: return None
        b.extend(c)
    return bytes(b)

mid = b"multi-agent-batch"
out.write(struct.pack("<BI", 0x10, len(mid)) + mid); out.flush()

HDR = struct.Struct("<IBIIIQffiffffIII")
q = queue.Queue()
def reader():
    while True:
        t = rd(1)
        if not t:
            q.put(("eof", 0, 0))
            return
        if t[0] == 0x03:
            (rid,) = struct.unpack("<I", rd(4))
            q.put(("cancel", rid, 0))
        elif t[0] == 0x01:
            vals = HDR.unpack(rd(HDR.size))
            rid, seed = vals[0], vals[5]
            n_in, n_st, n_cn = vals[-3], vals[-2], vals[-1]
            rd(n_in * 4); rd(n_st * 4); rd(n_cn * 4)
            q.put(("req", rid, seed))
        else:
            q.put(("eof", 0, 0))
            return

threading.Thread(target=reader, daemon=True).start()

# Wait briefly for all 4 concurrent agent requests to arrive together
active = {}
t_wait = time.time()
while len(active) < 4 and time.time() - t_wait < 3.0:
    try:
        kind, rid, seed = q.get(timeout=0.05)
        if kind == "req":
            # seed selects which agent token (0..3) this job produces
            tok_id = int(seed) % 4
            seq = [7, 8, tok_id, 5, 6] if tok_id == 1 else [7, 8, tok_id, 4]
            active[rid] = {"seq": seq, "pos": 0}
            out.write(struct.pack("<BIId", 0x11, rid, 8, 0.2)); out.flush()
    except queue.Empty:
        pass

# Step all active jobs interleaved (continuous batching!)
while active:
    while True:
        try:
            kind, rid, _ = q.get_nowait()
            if kind == "cancel" and rid in active:
                st = active.pop(rid)
                out.write(struct.pack("<BIBIIdd", 0x13, rid, 0, 8, st["pos"], 0.2, 1.0)); out.flush()
        except queue.Empty:
            break
    for rid in list(active.keys()):
        st = active[rid]
        tok = st["seq"][st["pos"]]
        st["pos"] += 1
        out.write(struct.pack("<BIH1I", 0x12, rid, 1, tok)); out.flush()
        if st["pos"] >= len(st["seq"]):
            active.pop(rid)
            out.write(struct.pack("<BIBIIdd", 0x13, rid, 0, 8, st["pos"], 0.2, 1.0)); out.flush()
    time.sleep(0.01)
"#;

    let backend = BinaryWorkerBackend::spawn(
        "python",
        &["-u".to_string(), "-c".to_string(), script.to_string()],
        tok,
        "fallback".into(),
    )
    .await
    .unwrap();

    let metrics = Arc::new(ServerMetrics::new());
    let state = Arc::new(AppState {
        backend: Arc::new(backend),
        template: Arc::new(TemplateEngine::default_qwen38("medium".into()).unwrap()),
        metrics: metrics.clone(),
        default_max_tokens: 32,
        default_thinking_budget: None,
    });
    let app = build_router(state);

    // Fire 4 concurrent agent requests in parallel
    let futs = (0u64..4).map(|idx| {
        let router = app.clone();
        async move {
            let mut body = json!({
                "model": "multi-agent-batch",
                "messages": [{"role": "user", "content": format!("agent {idx}")}],
                "seed": idx,
                "stream": true
            });
            if idx == 1 {
                body["stop"] = json!(["CUT"]);
            }
            let (st, raw) = send_req(&router, Method::POST, "/v1/chat/completions", Some(body)).await;
            (idx, st, parse_sse(&raw))
        }
    });

    let results = futures_join_4(futs).await;
    for (idx, st, s) in results {
        assert_eq!(st, StatusCode::OK);
        assert!(s.done);
        match idx {
            0 => assert_eq!(s.content, "A1-ok"),
            1 => assert_eq!(s.content, "A2 "), // cancelled cleanly on "CUT" without disrupting A1/A3/A4!
            2 => assert_eq!(s.content, "A3-ok"),
            3 => assert_eq!(s.content, "A4-ok"),
            _ => unreachable!(),
        }
    }

    let snap = metrics.snapshot();
    assert_eq!(snap.requests_total, 4);
    assert_eq!(snap.active_requests, 0);
    assert!(snap.peak_active_requests >= 2, "Expected concurrent peak >= 2, got {}", snap.peak_active_requests);
}

async fn futures_join_4<F, T>(mut iter: impl Iterator<Item = F>) -> Vec<T>
where
    F: std::future::Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    let handles: Vec<_> = iter.by_ref().map(tokio::spawn).collect();
    let mut out = Vec::with_capacity(handles.len());
    for h in handles {
        out.push(h.await.unwrap());
    }
    out
}
