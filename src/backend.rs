use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex, mpsc};

use crate::ipc::{
    BinGenRequest, BinWorkerEvent, read_bin_event, write_bin_cancel, write_bin_request,
};
use crate::tokenizer::{NativeTokenizer, StopSequenceMatcher};

#[derive(Debug, Clone, Serialize)]
pub struct GenerateRequest {
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: Option<f32>,
    pub stops: Vec<String>,
    pub seed: Option<u64>,
    pub starts_in_think: bool,
    pub thinking_budget: Option<usize>,
}

#[derive(Debug, Clone)]
pub enum BackendEvent {
    PromptEvaluated {
        prompt_tokens: usize,
        prompt_ms: f64,
    },
    Token {
        text: String,
        tokens: usize,
    },
    Finished {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        prompt_ms: f64,
        gen_ms: f64,
    },
    Error(String),
}

pub trait InferenceBackend: Send + Sync {
    fn model_id(&self) -> &str;
    fn generate(&self, req: GenerateRequest) -> mpsc::Receiver<BackendEvent>;
}

// ============================================================================
// MockBackend: Zero-model backend for smoke tests & pure server overhead bench
// ============================================================================

#[derive(Debug, Clone)]
pub struct MockConfig {
    pub model_id: String,
    pub think_tokens: usize,
    pub answer_tokens: usize,
    pub prefill_delay_us: u64,
    pub token_delay_us: u64,
}

impl Default for MockConfig {
    fn default() -> Self {
        Self {
            model_id: "mock-qwen3.8-27b".to_string(),
            think_tokens: 24,
            answer_tokens: 40,
            prefill_delay_us: 0,
            token_delay_us: 0,
        }
    }
}

pub struct MockBackend {
    cfg: MockConfig,
}

impl MockBackend {
    pub fn new(cfg: MockConfig) -> Self {
        Self { cfg }
    }
}

impl InferenceBackend for MockBackend {
    fn model_id(&self) -> &str {
        &self.cfg.model_id
    }

    fn generate(&self, req: GenerateRequest) -> mpsc::Receiver<BackendEvent> {
        let (tx, rx) = mpsc::channel(256);
        let cfg = self.cfg.clone();

        tokio::spawn(async move {
            let t0 = Instant::now();
            // Approximate prompt token count (~4 chars/token)
            let prompt_tokens = (req.prompt.len() / 4).max(1);
            if cfg.prefill_delay_us > 0 {
                tokio::time::sleep(Duration::from_micros(cfg.prefill_delay_us)).await;
            }
            let prompt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if tx
                .send(BackendEvent::PromptEvaluated {
                    prompt_tokens,
                    prompt_ms,
                })
                .await
                .is_err()
            {
                return;
            }

            let t_gen = Instant::now();
            let mut emitted = 0usize;
            let mut finish_reason = "stop".to_string();

            let think_vocab = [
                "Let ", "us ", "analyze ", "the ", "problem ", "step ", "by ", "step. ",
                "Checking ", "bounds ", "and ", "invariants ", "carefully. ",
            ];
            let ans_vocab = [
                "The ", "verified ", "result ", "is ", "42. ", "All ", "checks ", "passed ",
                "cleanly ", "with ", "zero ", "overhead. ",
            ];

            if req.starts_in_think {
                let target_think = match req.thinking_budget {
                    Some(b) => cfg.think_tokens.min(b),
                    None => cfg.think_tokens,
                };
                for i in 0..target_think {
                    if emitted >= req.max_tokens {
                        finish_reason = "length".to_string();
                        break;
                    }
                    if cfg.token_delay_us > 0 {
                        tokio::time::sleep(Duration::from_micros(cfg.token_delay_us)).await;
                    }
                    let tok = think_vocab[i % think_vocab.len()].to_string();
                    emitted += 1;
                    if tx
                        .send(BackendEvent::Token {
                            text: tok,
                            tokens: 1,
                        })
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
                if emitted < req.max_tokens {
                    // Emit split closing tag to continuously exercise ThinkParser even in smoke mode
                    for part in ["</th", "ink>\n\n"] {
                        if tx
                            .send(BackendEvent::Token {
                                text: part.to_string(),
                                tokens: if part.starts_with("</") { 1 } else { 0 },
                            })
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    emitted += 1;
                }
            }

            let should_emit_tool = (req.prompt.contains("<tools>")
                || req.prompt.contains("TRIGGER_TOOL_CALL"))
                && !req.prompt.contains("<tool_response>");

            if finish_reason == "stop" {
                if should_emit_tool {
                    let tool_chunks = [
                        "Let me run the tool.\n",
                        "<tool_",
                        "call>\n<function=run_check>\n",
                        "<parameter=n>\n42\n</parameter>\n",
                        "<parameter=mode>\nfast\n</parameter>\n",
                        "</function>\n</tool_",
                        "call>",
                    ];
                    for ch in tool_chunks {
                        if emitted >= req.max_tokens {
                            finish_reason = "length".to_string();
                            break;
                        }
                        if cfg.token_delay_us > 0 {
                            tokio::time::sleep(Duration::from_micros(cfg.token_delay_us)).await;
                        }
                        emitted += 1;
                        if tx
                            .send(BackendEvent::Token {
                                text: ch.to_string(),
                                tokens: 1,
                            })
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                } else {
                    for i in 0..cfg.answer_tokens {
                        if emitted >= req.max_tokens {
                            finish_reason = "length".to_string();
                            break;
                        }
                        if cfg.token_delay_us > 0 {
                            tokio::time::sleep(Duration::from_micros(cfg.token_delay_us)).await;
                        }
                        let tok = ans_vocab[i % ans_vocab.len()].to_string();
                        emitted += 1;
                        if tx
                            .send(BackendEvent::Token {
                                text: tok,
                                tokens: 1,
                            })
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                }
            }

            let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
            let _ = tx
                .send(BackendEvent::Finished {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens: emitted,
                    prompt_ms,
                    gen_ms,
                })
                .await;
        });

        rx
    }
}

// ============================================================================
// SubprocessBackend: Thin NDJSON bridge to direct exl3_worker.py (no TabbyAPI!)
// ============================================================================

struct WorkerProcess {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

pub struct SubprocessBackend {
    model_id: String,
    worker: Arc<Mutex<WorkerProcess>>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WorkerLine {
    Ready {
        model_id: Option<String>,
    },
    Prompt {
        prompt_tokens: usize,
        prompt_ms: f64,
    },
    Token {
        text: String,
        #[serde(default = "one")]
        tokens: usize,
    },
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        prompt_ms: f64,
        gen_ms: f64,
    },
    Error {
        message: String,
    },
}

fn one() -> usize {
    1
}

impl SubprocessBackend {
    pub async fn spawn(program: &str, args: &[String], fallback_model_id: String) -> Result<Self> {
        let mut cmd = Command::new(program);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed to spawn worker: {} {:?}", program, args))?;
        let stdin = child.stdin.take().context("Worker stdin unavailable")?;
        let stdout = child.stdout.take().context("Worker stdout unavailable")?;
        let mut reader = BufReader::new(stdout);

        // Wait for initial `{"type":"ready", ...}` handshake from worker
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .await
            .context("Failed waiting for worker ready handshake")?;
        if n == 0 {
            anyhow::bail!("Worker exited before sending ready handshake");
        }
        let parsed: WorkerLine = serde_json::from_str(line.trim())
            .with_context(|| format!("Unexpected worker handshake line: {}", line.trim()))?;
        let model_id = match parsed {
            WorkerLine::Ready { model_id } => model_id.unwrap_or(fallback_model_id),
            WorkerLine::Error { message } => anyhow::bail!("Worker startup error: {}", message),
            other => anyhow::bail!("Expected ready event, got {:?}", other),
        };

        Ok(Self {
            model_id,
            worker: Arc::new(Mutex::new(WorkerProcess {
                _child: child,
                stdin,
                stdout: reader,
            })),
        })
    }
}

impl InferenceBackend for SubprocessBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate(&self, req: GenerateRequest) -> mpsc::Receiver<BackendEvent> {
        let (tx, rx) = mpsc::channel(256);
        let worker = Arc::clone(&self.worker);

        tokio::spawn(async move {
            let mut guard = worker.lock().await;
            let mut payload = match serde_json::to_string(&req) {
                Ok(s) => s,
                Err(e) => {
                    let _ = tx.send(BackendEvent::Error(e.to_string())).await;
                    return;
                }
            };
            payload.push('\n');
            if let Err(e) = guard.stdin.write_all(payload.as_bytes()).await {
                let _ = tx.send(BackendEvent::Error(format!("Worker write failed: {e}"))).await;
                return;
            }
            if let Err(e) = guard.stdin.flush().await {
                let _ = tx.send(BackendEvent::Error(format!("Worker flush failed: {e}"))).await;
                return;
            }

            let mut line = String::new();
            loop {
                line.clear();
                match guard.stdout.read_line(&mut line).await {
                    Ok(0) => {
                        let _ = tx
                            .send(BackendEvent::Error("Worker EOF mid-generation".into()))
                            .await;
                        break;
                    }
                    Ok(_) => {
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        match serde_json::from_str::<WorkerLine>(trimmed) {
                            Ok(WorkerLine::Prompt {
                                prompt_tokens,
                                prompt_ms,
                            }) => {
                                let _ = tx
                                    .send(BackendEvent::PromptEvaluated {
                                        prompt_tokens,
                                        prompt_ms,
                                    })
                                    .await;
                            }
                            Ok(WorkerLine::Token { text, tokens }) => {
                                if tx.send(BackendEvent::Token { text, tokens }).await.is_err() {
                                    break;
                                }
                            }
                            Ok(WorkerLine::Done {
                                finish_reason,
                                prompt_tokens,
                                completion_tokens,
                                prompt_ms,
                                gen_ms,
                            }) => {
                                let _ = tx
                                    .send(BackendEvent::Finished {
                                        finish_reason,
                                        prompt_tokens,
                                        completion_tokens,
                                        prompt_ms,
                                        gen_ms,
                                    })
                                    .await;
                                break;
                            }
                            Ok(WorkerLine::Error { message }) => {
                                let _ = tx.send(BackendEvent::Error(message)).await;
                                break;
                            }
                            Ok(WorkerLine::Ready { .. }) => {}
                            Err(e) => {
                                let _ = tx
                                    .send(BackendEvent::Error(format!(
                                        "Malformed worker JSON: {e} ({trimmed})"
                                    )))
                                    .await;
                                break;
                            }
                        }
                    }
                    Err(e) => {
                        let _ = tx
                            .send(BackendEvent::Error(format!("Worker read failed: {e}")))
                            .await;
                        break;
                    }
                }
            }
        });

        rx
    }
}

// ============================================================================
// BinaryWorkerBackend: Concurrent multi-agent binary u32 IPC + Rust tokenizer
// ============================================================================

enum WorkerCmd {
    Request(BinGenRequest),
    Cancel(u32),
}

struct ActiveStream {
    tx: mpsc::Sender<BackendEvent>,
    pending_utf8: Vec<u8>,
    stop_matcher: StopSequenceMatcher,
    cancelled: bool,
}

pub struct BinaryWorkerBackend {
    model_id: String,
    tokenizer: Arc<NativeTokenizer>,
    next_req_id: AtomicU32,
    cmd_tx: mpsc::Sender<WorkerCmd>,
    active: Arc<Mutex<HashMap<u32, ActiveStream>>>,
    _child_guard: Arc<Mutex<Child>>,
}

impl BinaryWorkerBackend {
    pub async fn spawn(
        program: &str,
        args: &[String],
        tokenizer: Arc<NativeTokenizer>,
        fallback_model_id: String,
    ) -> Result<Self> {
        let mut cmd = Command::new(program);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed to spawn binary worker: {} {:?}", program, args))?;
        let mut stdin = child.stdin.take().context("Binary worker stdin unavailable")?;
        let stdout = child.stdout.take().context("Binary worker stdout unavailable")?;
        let mut reader = BufReader::with_capacity(64 * 1024, stdout);

        let handshake = read_bin_event(&mut reader)
            .await
            .context("Failed reading binary worker ready handshake")?;
        let model_id = match handshake {
            Some(BinWorkerEvent::Ready { model_id }) => {
                if model_id.is_empty() {
                    fallback_model_id
                } else {
                    model_id
                }
            }
            Some(BinWorkerEvent::Error { message, .. }) => {
                anyhow::bail!("Binary worker startup error: {message}");
            }
            other => anyhow::bail!("Unexpected binary worker handshake: {other:?}"),
        };

        let (cmd_tx, mut cmd_rx) = mpsc::channel::<WorkerCmd>(256);
        let active: Arc<Mutex<HashMap<u32, ActiveStream>>> = Arc::new(Mutex::new(HashMap::new()));

        // Dedicated writer task: sends requests & cancels concurrently with stdout streaming
        tokio::spawn(async move {
            while let Some(c) = cmd_rx.recv().await {
                let res = match c {
                    WorkerCmd::Request(req) => write_bin_request(&mut stdin, &req).await,
                    WorkerCmd::Cancel(req_id) => write_bin_cancel(&mut stdin, req_id).await,
                };
                if res.is_err() {
                    break;
                }
            }
        });

        // Dedicated reader task: demultiplexes concurrent GPU batch events by `req_id`
        let active_reader = Arc::clone(&active);
        let tok_reader = Arc::clone(&tokenizer);
        let cmd_tx_reader = cmd_tx.clone();
        tokio::spawn(async move {
            loop {
                match read_bin_event(&mut reader).await {
                    Ok(None) => {
                        let mut map = active_reader.lock().await;
                        for (_, stream) in map.drain() {
                            if !stream.cancelled {
                                let _ = stream
                                    .tx
                                    .try_send(BackendEvent::Error("Binary worker EOF".into()));
                            }
                        }
                        break;
                    }
                    Ok(Some(BinWorkerEvent::Prompt {
                        req_id,
                        prompt_tokens,
                        prompt_ms,
                    })) => {
                        let mut map = active_reader.lock().await;
                        if let Some(st) = map.get_mut(&req_id) {
                            if !st.cancelled
                                && st
                                    .tx
                                    .try_send(BackendEvent::PromptEvaluated {
                                        prompt_tokens,
                                        prompt_ms,
                                    })
                                    .is_err()
                            {
                                st.cancelled = true;
                                let _ = cmd_tx_reader.try_send(WorkerCmd::Cancel(req_id));
                            }
                        }
                    }
                    Ok(Some(BinWorkerEvent::Tokens { req_id, token_ids })) => {
                        if token_ids.is_empty() {
                            continue;
                        }
                        let mut map = active_reader.lock().await;
                        if let Some(st) = map.get_mut(&req_id) {
                            if st.cancelled {
                                continue;
                            }
                            let n_toks = token_ids.len();
                            let decoded =
                                tok_reader.decode_batch_buffered(&mut st.pending_utf8, &token_ids);
                            let (emit_text, hit_stop) = if st.stop_matcher.is_active() {
                                st.stop_matcher.push(&decoded)
                            } else {
                                (decoded, false)
                            };

                            if !emit_text.is_empty()
                                && st
                                    .tx
                                    .try_send(BackendEvent::Token {
                                        text: emit_text,
                                        tokens: n_toks,
                                    })
                                    .is_err()
                            {
                                st.cancelled = true;
                                let _ = cmd_tx_reader.try_send(WorkerCmd::Cancel(req_id));
                                continue;
                            }

                            if hit_stop {
                                st.cancelled = true;
                                let _ = cmd_tx_reader.try_send(WorkerCmd::Cancel(req_id));
                            }
                        }
                    }
                    Ok(Some(BinWorkerEvent::Done {
                        req_id,
                        finish_reason,
                        prompt_tokens,
                        completion_tokens,
                        prompt_ms,
                        gen_ms,
                    })) => {
                        let removed = active_reader.lock().await.remove(&req_id);
                        if let Some(mut st) = removed {
                            if !st.cancelled {
                                let mut rem = NativeTokenizer::finish_buffered(&mut st.pending_utf8);
                                if st.stop_matcher.is_active() {
                                    let (a, hit) = st.stop_matcher.push(&rem);
                                    rem = a;
                                    if !hit {
                                        rem.push_str(&st.stop_matcher.finish());
                                    }
                                }
                                if !rem.is_empty() {
                                    let _ = st
                                        .tx
                                        .send(BackendEvent::Token {
                                            text: rem,
                                            tokens: 0,
                                        })
                                        .await;
                                }
                            }
                            let final_reason = if st.stop_matcher.is_stopped() {
                                "stop".to_string()
                            } else {
                                finish_reason
                            };
                            let _ = st
                                .tx
                                .send(BackendEvent::Finished {
                                    finish_reason: final_reason,
                                    prompt_tokens,
                                    completion_tokens,
                                    prompt_ms,
                                    gen_ms,
                                })
                                .await;
                        }
                    }
                    Ok(Some(BinWorkerEvent::Error { req_id, message })) => {
                        if req_id == 0 {
                            let mut map = active_reader.lock().await;
                            for (_, st) in map.drain() {
                                let _ = st.tx.try_send(BackendEvent::Error(message.clone()));
                            }
                        } else if let Some(st) = active_reader.lock().await.remove(&req_id) {
                            let _ = st.tx.send(BackendEvent::Error(message)).await;
                        }
                    }
                    Ok(Some(BinWorkerEvent::Ready { .. })) => {}
                    Err(e) => {
                        let msg = format!("Binary worker read failed: {e}");
                        let mut map = active_reader.lock().await;
                        for (_, st) in map.drain() {
                            let _ = st.tx.try_send(BackendEvent::Error(msg.clone()));
                        }
                        break;
                    }
                }
            }
        });

        Ok(Self {
            model_id,
            tokenizer,
            next_req_id: AtomicU32::new(1),
            cmd_tx,
            active,
            _child_guard: Arc::new(Mutex::new(child)),
        })
    }
}

impl InferenceBackend for BinaryWorkerBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate(&self, req: GenerateRequest) -> mpsc::Receiver<BackendEvent> {
        let (tx, rx) = mpsc::channel(512);
        let req_id = self.next_req_id.fetch_add(1, Ordering::Relaxed).max(1);
        let tokenizer = Arc::clone(&self.tokenizer);
        let active = Arc::clone(&self.active);
        let cmd_tx = self.cmd_tx.clone();

        tokio::spawn(async move {
            let input_ids = match tokenizer.encode(&req.prompt) {
                Ok(ids) => ids,
                Err(e) => {
                    let _ = tx.send(BackendEvent::Error(format!("Tokenize failed: {e}"))).await;
                    return;
                }
            };
            let (stop_ids, str_stops) = tokenizer.split_stops(&req.stops);

            {
                let mut map = active.lock().await;
                map.insert(
                    req_id,
                    ActiveStream {
                        tx: tx.clone(),
                        pending_utf8: Vec::with_capacity(16),
                        stop_matcher: StopSequenceMatcher::new(str_stops),
                        cancelled: false,
                    },
                );
            }

            let bin_req = BinGenRequest {
                req_id,
                input_ids,
                stop_ids,
                close_think_ids: tokenizer.close_think_ids().to_vec(),
                think_end_id: tokenizer.think_end_id(),
                max_tokens: req.max_tokens.min(u32::MAX as usize) as u32,
                thinking_budget: req.thinking_budget.map(|b| b.min(u32::MAX as usize) as u32),
                seed: req.seed,
                starts_in_think: req.starts_in_think,
                temperature: req.temperature,
                top_p: req.top_p,
                top_k: req.top_k.unwrap_or(0),
                min_p: req.min_p.unwrap_or(0.0),
                presence_penalty: req.presence_penalty,
                frequency_penalty: req.frequency_penalty,
                repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
            };

            if cmd_tx.send(WorkerCmd::Request(bin_req)).await.is_err() {
                active.lock().await.remove(&req_id);
                let _ = tx
                    .send(BackendEvent::Error("Binary worker stdin channel closed".into()))
                    .await;
            }
        });

        rx
    }
}
