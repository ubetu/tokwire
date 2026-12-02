use anyhow::{Context, Result};
use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper::{Method, Request};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use tokio::net::{TcpListener, TcpStream};

use crate::backend::{MockBackend, MockConfig};
use crate::metrics::ServerMetrics;
use crate::server::{AppState, build_router};
use crate::template::TemplateEngine;

pub async fn http_json(addr: SocketAddr, method: Method, path: &str, body: Option<Value>) -> Result<(u16, String)> {
    let stream = TcpStream::connect(addr).await?;
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await?;
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let bytes = match body {
        Some(v) => Bytes::from(serde_json::to_vec(&v)?),
        None => Bytes::new(),
    };
    let req = Request::builder()
        .method(method)
        .uri(path)
        .header("host", addr.to_string())
        .header("content-type", "application/json")
        .body(Full::new(bytes))?;

    let resp = sender.send_request(req).await?;
    let status = resp.status().as_u16();
    let collected = resp.into_body().collect().await?.to_bytes();
    Ok((status, String::from_utf8_lossy(&collected).to_string()))
}

pub async fn http_sse_stream_bench(addr: SocketAddr, body: Value) -> Result<SseBenchMetrics> {
    let t0 = Instant::now();
    let stream = TcpStream::connect(addr).await?;
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await?;
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header("host", addr.to_string())
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(serde_json::to_vec(&body)?)))?;

    let mut resp = sender.send_request(req).await?;
    let status = resp.status().as_u16();
    anyhow::ensure!(status == 200, "Expected HTTP 200, got {}", status);

    let mut t_first: Option<Instant> = None;
    let mut buf = String::new();
    let mut events = 0usize;
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut done = false;
    let mut usage_tokens = 0usize;

    while let Some(frame) = resp.body_mut().frame().await {
        let frame = frame?;
        if let Some(data) = frame.data_ref() {
            buf.push_str(&String::from_utf8_lossy(data));
            while let Some(idx) = buf.find("\n\n") {
                let raw_event = buf[..idx].to_string();
                buf.drain(..idx + 2);
                for line in raw_event.lines() {
                    if let Some(payload) = line.strip_prefix("data:") {
                        let payload = payload.trim();
                        if payload == "[DONE]" {
                            done = true;
                            continue;
                        }
                        if t_first.is_none() {
                            t_first = Some(Instant::now());
                        }
                        events += 1;
                        let v: Value = serde_json::from_str(payload)
                            .with_context(|| format!("Bad SSE JSON: {payload}"))?;
                        if let Some(d) = v.pointer("/choices/0/delta") {
                            if let Some(r) = d.get("reasoning_content").and_then(|x| x.as_str()) {
                                reasoning.push_str(r);
                            }
                            if let Some(c) = d.get("content").and_then(|x| x.as_str()) {
                                content.push_str(c);
                            }
                        }
                        if let Some(ct) = v.pointer("/usage/completion_tokens").and_then(|x| x.as_u64()) {
                            usage_tokens = ct as usize;
                        }
                    }
                }
            }
        }
    }

    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = t_first
        .map(|tf| tf.duration_since(t0).as_secs_f64() * 1000.0)
        .unwrap_or(total_ms);

    anyhow::ensure!(done, "SSE stream did not terminate with [DONE]");

    Ok(SseBenchMetrics {
        ttft_ms,
        total_ms,
        sse_events: events,
        completion_tokens: usage_tokens,
        reasoning,
        content,
    })
}

#[derive(Debug, Clone)]
pub struct SseBenchMetrics {
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub sse_events: usize,
    pub completion_tokens: usize,
    pub reasoning: String,
    pub content: String,
}

/// Runs an end-to-end no-model smoke verification + server overhead benchmark
/// over real loopback TCP HTTP/1.1 + SSE.
pub async fn run_smoke_suite(
    template_path: Option<&Path>,
    requests: usize,
    tokens_per_req: usize,
) -> Result<()> {
    let template = match template_path {
        Some(p) if p.exists() => {
            println!("Template : {}", p.display());
            Arc::new(TemplateEngine::from_file(p, "medium".into())?)
        }
        _ => {
            println!("Template : built-in Qwen3.8 fallback");
            Arc::new(TemplateEngine::default_qwen38("medium".into())?)
        }
    };

    let mock_cfg = MockConfig {
        model_id: "smoke-mock-qwen3.8-27b".to_string(),
        think_tokens: tokens_per_req / 2,
        answer_tokens: tokens_per_req - (tokens_per_req / 2),
        prefill_delay_us: 0,
        token_delay_us: 0,
    };
    let state = Arc::new(AppState {
        backend: Arc::new(MockBackend::new(mock_cfg)),
        template,
        metrics: Arc::new(ServerMetrics::new()),
        default_max_tokens: 4096,
        default_thinking_budget: None,
    });

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let router = build_router(state);
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    println!("Server   : http://{addr} (in-process real TCP loopback)\n");

    // 1. Smoke: /health & /v1/models
    let (st, health_body) = http_json(addr, Method::GET, "/health", None).await?;
    anyhow::ensure!(st == 200 && health_body.contains("ok"), "Health failed: {st} {health_body}");
    let (st, models_body) = http_json(addr, Method::GET, "/v1/models", None).await?;
    anyhow::ensure!(st == 200 && models_body.contains("smoke-mock-qwen3.8-27b"), "Models failed");
    println!("[PASS] GET /health & GET /v1/models");

    // 2. Smoke: non-streaming with reasoning_effort=medium & thinking_budget=8
    let (st, body) = http_json(
        addr,
        Method::POST,
        "/v1/chat/completions",
        Some(json!({
            "model": "smoke-mock-qwen3.8-27b",
            "messages": [{"role": "user", "content": "Prove P != NP"}],
            "reasoning_effort": "medium",
            "reasoning_budget_tokens": 8,
            "stream": false
        })),
    )
    .await?;
    anyhow::ensure!(st == 200, "Non-stream chat failed: {st} {body}");
    let v: Value = serde_json::from_str(&body)?;
    let r_text = v.pointer("/choices/0/message/reasoning_content").and_then(|x| x.as_str()).unwrap_or("");
    let c_text = v.pointer("/choices/0/message/content").and_then(|x| x.as_str()).unwrap_or("");
    anyhow::ensure!(!r_text.is_empty() && !c_text.is_empty(), "Missing reasoning or content");
    anyhow::ensure!(v.pointer("/timings/predicted_per_second").is_some(), "Missing timings");
    println!("[PASS] POST /v1/chat/completions (non-stream, reasoning_effort=medium, thinking_budget=8)");

    // 3. Smoke: reasoning_effort=none disables thinking
    let m_none = http_sse_stream_bench(
        addr,
        json!({
            "model": "smoke-mock-qwen3.8-27b",
            "messages": [{"role": "user", "content": "Quick answer"}],
            "reasoning_effort": "none",
            "stream": true
        }),
    )
    .await?;
    anyhow::ensure!(m_none.reasoning.is_empty() && !m_none.content.is_empty(), "Expected empty reasoning for effort=none");
    println!("[PASS] POST /v1/chat/completions (SSE, reasoning_effort=none -> 0 reasoning)");

    // 4. Smoke: SSE streaming with split </think> tag
    let m_sse = http_sse_stream_bench(
        addr,
        json!({
            "model": "smoke-mock-qwen3.8-27b",
            "messages": [{"role": "user", "content": "Stream test"}],
            "reasoning_effort": "low",
            "stream": true
        }),
    )
    .await?;
    anyhow::ensure!(!m_sse.reasoning.is_empty() && !m_sse.content.is_empty(), "SSE think split failed");
    println!("[PASS] POST /v1/chat/completions (SSE, reasoning_effort=low, split </think> parsed cleanly)");

    // 4b. Smoke: Anthropic /v1/messages (thinking + tool_use)
    let (st, anth_body) = http_json(
        addr,
        Method::POST,
        "/v1/messages",
        Some(json!({
            "model": "smoke-mock-qwen3.8-27b",
            "max_tokens": 256,
            "thinking": {"type": "enabled", "budget_tokens": 12},
            "tools": [{
                "name": "run_check",
                "description": "Run a check",
                "input_schema": {"type": "object", "properties": {"n": {"type": "integer"}}}
            }],
            "messages": [{"role": "user", "content": "Run check with 42"}]
        })),
    )
    .await?;
    anyhow::ensure!(st == 200, "Anthropic /v1/messages failed: {st} {anth_body}");
    let av: Value = serde_json::from_str(&anth_body)?;
    anyhow::ensure!(av["stop_reason"] == "tool_use", "Expected stop_reason=tool_use, got {}", av["stop_reason"]);
    println!("[PASS] POST /v1/messages (Anthropic API: thinking + Qwen XML tool_use)");

    // 4c. Smoke: GET /metrics
    let (st, metrics_body) = http_json(addr, Method::GET, "/metrics", None).await?;
    anyhow::ensure!(st == 200, "Metrics failed: {st} {metrics_body}");
    let mv: Value = serde_json::from_str(&metrics_body)?;
    anyhow::ensure!(mv["requests_total"].as_u64().unwrap_or(0) >= 4, "Metrics counter not incrementing");
    println!("[PASS] GET /metrics (live atomic counters & throughput)");

    // 5. Overhead & Throughput Micro-benchmark (0us mock delay -> measures pure Rust server cost)
    let mut ttfts = Vec::with_capacity(requests);
    let mut total_tokens = 0usize;
    let bench_start = Instant::now();
    for _ in 0..requests {
        let m = http_sse_stream_bench(
            addr,
            json!({
                "model": "smoke-mock-qwen3.8-27b",
                "messages": [{"role": "user", "content": "Benchmark pure Rust server + Jinja + SSE + ThinkParser overhead."}],
                "reasoning_effort": "medium",
                "stream": true,
                "max_tokens": tokens_per_req + 16
            }),
        )
        .await?;
        ttfts.push(m.ttft_ms);
        total_tokens += m.completion_tokens;
    }
    let bench_s = bench_start.elapsed().as_secs_f64();
    ttfts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = ttfts[ttfts.len() / 2];
    let p95 = ttfts[((ttfts.len() * 95) / 100).min(ttfts.len() - 1)];
    let avg_tok_s = total_tokens as f64 / bench_s;
    let us_per_tok = (bench_s * 1_000_000.0) / (total_tokens.max(1) as f64);

    println!("\n=== Pure Rust Server Overhead Benchmark (no model, real TCP + HTTP/1.1 + SSE + Jinja + ThinkParser) ===");
    println!("Requests           : {}", requests);
    println!("Total tokens       : {}", total_tokens);
    println!("Wall time          : {:.3} s", bench_s);
    println!("Throughput         : {:.0} tok/s ({:.1} req/s)", avg_tok_s, requests as f64 / bench_s);
    println!("Server overhead    : {:.2} us/token", us_per_tok);
    println!("TTFT p50 / p95     : {:.3} ms / {:.3} ms", p50, p95);

    server_handle.abort();
    Ok(())
}
