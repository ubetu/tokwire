use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde::Deserialize;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

use tokwire::backend::{
    BinaryWorkerBackend, InferenceBackend, MockBackend, MockConfig, SubprocessBackend,
};
use tokwire::bench::run_smoke_suite;
use tokwire::metrics::ServerMetrics;
use tokwire::server::{AppState, build_router};
use tokwire::template::TemplateEngine;
use tokwire::tokenizer::load_model_tokenizer;

#[derive(Debug, Default, Deserialize)]
struct FileConfig {
    host: Option<String>,
    port: Option<u16>,
    backend: Option<String>,
    model_dir: Option<PathBuf>,
    template: Option<PathBuf>,
    default_effort: Option<String>,
    default_thinking_budget: Option<usize>,
    default_max_tokens: Option<usize>,
    python: Option<String>,
    worker: Option<String>,
    ctx_size: Option<usize>,
    cache_mode: Option<String>,
    max_batch_size: Option<usize>,
    cpu_cache_mb: Option<usize>,
    mtp: Option<bool>,
    draft_tokens: Option<usize>,
    draft_confidence: Option<f32>,
    sparse_draft_head: Option<usize>,
    hybrid_draft_tokens: Option<usize>,
    warmup: Option<bool>,
    stop_on_loop: Option<bool>,
    binary_ipc: Option<bool>,
}

#[derive(Parser)]
#[command(
    name = "tokwire",
    about = "Fast cross-platform Rust OpenAI + Anthropic server for ExLlamaV3 (CUDA/ROCm) & MLX (Apple Silicon)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start the OpenAI & Anthropic compatible HTTP/SSE server
    Serve {
        /// Optional JSON config file (CLI flags override file values)
        #[arg(long)]
        config: Option<PathBuf>,
        /// Inference backend: auto | exl3 | mlx | mock (auto picks mlx on macOS, exl3 elsewhere)
        #[arg(long)]
        backend: Option<String>,
        #[arg(long)]
        host: Option<String>,
        #[arg(long)]
        port: Option<u16>,
        /// Path to model folder (loads chat_template.jinja / tokenizer_config.json & tokenizer.json)
        #[arg(long)]
        model_dir: Option<PathBuf>,
        /// Explicit chat_template.jinja path (overrides model_dir)
        #[arg(long)]
        template: Option<PathBuf>,
        /// Default reasoning effort (none | low | medium | high | xhigh)
        #[arg(long)]
        default_effort: Option<String>,
        /// Optional server-side default hard cap on thinking tokens
        #[arg(long)]
        default_thinking_budget: Option<usize>,
        /// Default max_tokens if omitted by client
        #[arg(long)]
        default_max_tokens: Option<usize>,
        /// Run in zero-model mock mode (shorthand for --backend mock)
        #[arg(long)]
        mock: bool,
        /// Simulated per-token delay in microseconds for --mock mode
        #[arg(long, default_value_t = 0)]
        mock_token_delay_us: u64,
        /// Python executable for GPU worker (auto-detected if omitted)
        #[arg(long)]
        python: Option<String>,
        /// Path to worker script (auto-resolved relative to binary/cwd if omitted)
        #[arg(long)]
        worker: Option<String>,
        /// Context size for worker
        #[arg(long)]
        ctx_size: Option<usize>,
        /// KV cache mode for ExLlamaV3 worker (Q4 | Q6 | Q8 | FP16)
        #[arg(long)]
        cache_mode: Option<String>,
        /// Max concurrent sequences in continuous batching (2+ for multi-agent, 1 for fastest warmup)
        #[arg(long)]
        max_batch_size: Option<usize>,
        /// Pinned host RAM KV page cache tier in MiB (ExLlamaV3, 0 to disable)
        #[arg(long)]
        cpu_cache_mb: Option<usize>,
        /// Enable native MTP speculative decoding in ExLlamaV3 worker
        #[arg(long, action = clap::ArgAction::Set)]
        mtp: Option<bool>,
        /// Number of draft tokens for MTP speculative decoding (default: 4)
        #[arg(long)]
        draft_tokens: Option<usize>,
        /// Confidence threshold for dynamic MTP draft length (default: 0.40)
        #[arg(long)]
        draft_confidence: Option<f32>,
        /// Dynamic sparse LM head columns for MTP drafting (0=off, 8192=30x smaller draft head)
        #[arg(long)]
        sparse_draft_head: Option<usize>,
        /// Hybrid suffix-automaton long draft tokens (0=off, e.g. 16 for code editing)
        #[arg(long)]
        hybrid_draft_tokens: Option<usize>,
        /// Run ExLlamaV3 kernel/CUDA graph warmup on startup
        #[arg(long, action = clap::ArgAction::Set)]
        warmup: Option<bool>,
        /// Enable ExLlamaV3 built-in repetition loop detector
        #[arg(long, action = clap::ArgAction::Set)]
        stop_on_loop: Option<bool>,
        /// Use pure-Rust tokenizer + multiplexed binary u32 IPC
        #[arg(long, action = clap::ArgAction::Set)]
        binary_ipc: Option<bool>,
    },
    /// Run no-model smoke tests + pure Rust server speed/overhead benchmark
    Smoke {
        /// Optional path to real chat_template.jinja to test against
        #[arg(long)]
        template: Option<PathBuf>,
        /// Number of SSE requests in the throughput benchmark
        #[arg(long, default_value_t = 50)]
        requests: usize,
        /// Tokens generated per request in the throughput benchmark
        #[arg(long, default_value_t = 256)]
        tokens: usize,
    },
}

fn auto_detect_python() -> String {
    if let Ok(env_py) = std::env::var("TOKWIRE_PYTHON") {
        if !env_py.trim().is_empty() {
            return env_py;
        }
    }
    let candidates: &[&str] = if cfg!(windows) {
        &[
            r".\.venv\Scripts\python.exe",
            r".\venv\Scripts\python.exe",
            r"C:\exllamav3\venv\Scripts\python.exe",
            "python",
        ]
    } else {
        &["./.venv/bin/python3", "./venv/bin/python3", "python3", "python"]
    };
    for c in candidates {
        if (*c == "python" || *c == "python3") || Path::new(c).exists() {
            return (*c).to_string();
        }
    }
    if cfg!(windows) {
        "python".to_string()
    } else {
        "python3".to_string()
    }
}

fn resolve_worker_script(filename: &str) -> String {
    let rel = PathBuf::from("worker").join(filename);
    if rel.exists() {
        return rel.to_string_lossy().to_string();
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            let candidate = ancestor.join("worker").join(filename);
            if candidate.exists() {
                return candidate.to_string_lossy().to_string();
            }
        }
    }
    rel.to_string_lossy().to_string()
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Smoke {
            template,
            requests,
            tokens,
        } => {
            run_smoke_suite(template.as_deref(), requests, tokens).await?;
        }
        Cmd::Serve {
            config,
            backend,
            host,
            port,
            model_dir,
            template,
            default_effort,
            default_thinking_budget,
            default_max_tokens,
            mock,
            mock_token_delay_us,
            python,
            worker,
            ctx_size,
            cache_mode,
            max_batch_size,
            cpu_cache_mb,
            mtp,
            draft_tokens,
            draft_confidence,
            sparse_draft_head,
            hybrid_draft_tokens,
            warmup,
            stop_on_loop,
            binary_ipc,
        } => {
            let file_cfg: FileConfig = if let Some(cfg_path) = config {
                let raw = std::fs::read_to_string(&cfg_path)
                    .with_context(|| format!("Failed to read config {}", cfg_path.display()))?;
                serde_json::from_str(&raw)
                    .with_context(|| format!("Invalid JSON config {}", cfg_path.display()))?
            } else {
                FileConfig::default()
            };

            let host = host.or(file_cfg.host).unwrap_or_else(|| "127.0.0.1".into());
            let port = port.or(file_cfg.port).unwrap_or(5000);
            let model_dir = model_dir.or(file_cfg.model_dir);
            let template = template.or(file_cfg.template);
            let default_effort = default_effort
                .or(file_cfg.default_effort)
                .unwrap_or_else(|| "medium".into());
            let default_thinking_budget =
                default_thinking_budget.or(file_cfg.default_thinking_budget);
            let default_max_tokens = default_max_tokens
                .or(file_cfg.default_max_tokens)
                .unwrap_or(8192);
            let ctx_size = ctx_size.or(file_cfg.ctx_size).unwrap_or(32768);
            let cache_mode = cache_mode
                .or(file_cfg.cache_mode)
                .unwrap_or_else(|| "Q4".into());
            let max_batch_size = max_batch_size.or(file_cfg.max_batch_size).unwrap_or(2);
            let cpu_cache_mb = cpu_cache_mb.or(file_cfg.cpu_cache_mb).unwrap_or(4096);
            let mtp = mtp.or(file_cfg.mtp).unwrap_or(true);
            let draft_tokens = draft_tokens.or(file_cfg.draft_tokens).unwrap_or(4);
            let draft_confidence = draft_confidence.or(file_cfg.draft_confidence).unwrap_or(0.40);
            let sparse_draft_head = sparse_draft_head.or(file_cfg.sparse_draft_head).unwrap_or(8192);
            let hybrid_draft_tokens = hybrid_draft_tokens
                .or(file_cfg.hybrid_draft_tokens)
                .unwrap_or(0);
            let warmup = warmup.or(file_cfg.warmup).unwrap_or(true);
            let stop_on_loop = stop_on_loop.or(file_cfg.stop_on_loop).unwrap_or(true);
            let binary_ipc = binary_ipc.or(file_cfg.binary_ipc).unwrap_or(true);

            let resolved_backend = if mock {
                "mock".to_string()
            } else {
                match backend
                    .or(file_cfg.backend)
                    .unwrap_or_else(|| "auto".into())
                    .to_lowercase()
                    .as_str()
                {
                    "auto" => {
                        if cfg!(target_os = "macos") {
                            "mlx".to_string()
                        } else {
                            "exl3".to_string()
                        }
                    }
                    other => other.to_string(),
                }
            };

            let template_engine = if let Some(p) = template {
                tracing::info!("Loaded chat template from {}", p.display());
                Arc::new(TemplateEngine::from_file(&p, default_effort)?)
            } else if let Some(ref dir) = model_dir {
                let eng = TemplateEngine::from_model_dir(dir, default_effort)?;
                tracing::info!(
                    "Detected model profile: family={}, think_tags={:?}, uses_xhigh={}",
                    eng.profile().family,
                    eng.profile().think_tags,
                    eng.profile().uses_xhigh
                );
                Arc::new(eng)
            } else {
                tracing::info!("Using built-in Qwen3.8 fallback chat template");
                Arc::new(TemplateEngine::default_qwen38(default_effort)?)
            };

            let backend_impl: Arc<dyn InferenceBackend> = match resolved_backend.as_str() {
                "mock" => {
                    let id = model_dir
                        .as_ref()
                        .and_then(|d| d.file_name())
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| "mock-qwen3.8-27b".to_string());
                    Arc::new(MockBackend::new(MockConfig {
                        model_id: id,
                        token_delay_us: mock_token_delay_us,
                        ..MockConfig::default()
                    }))
                }
                "mlx" => {
                    let dir = model_dir.ok_or_else(|| {
                        anyhow::anyhow!("--model-dir is required for --backend mlx")
                    })?;
                    let id = dir
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| "mlx-model".to_string());
                    let py = python.or(file_cfg.python).unwrap_or_else(auto_detect_python);
                    let wk = worker
                        .or(file_cfg.worker)
                        .unwrap_or_else(|| resolve_worker_script("mlx_worker.py"));
                    let tok = load_model_tokenizer(&dir, template_engine.profile().close_think_tag())?
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "tokenizer.json not found in {} (required for MLX binary IPC)",
                                dir.display()
                            )
                        })?;
                    let args = vec![
                        wk,
                        "--model-dir".to_string(),
                        dir.to_string_lossy().to_string(),
                        "--binary".to_string(),
                    ];
                    tracing::info!("Spawning Apple Silicon MLX binary worker ({py})...");
                    Arc::new(BinaryWorkerBackend::spawn(&py, &args, Arc::new(tok), id).await?)
                }
                "exl3" => {
                    let dir = model_dir.ok_or_else(|| {
                        anyhow::anyhow!("--model-dir is required for --backend exl3")
                    })?;
                    let id = dir
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| "exl3-model".to_string());
                    let py = python.or(file_cfg.python).unwrap_or_else(auto_detect_python);
                    let wk = worker
                        .or(file_cfg.worker)
                        .unwrap_or_else(|| resolve_worker_script("exl3_worker.py"));
                    let native_tok = if binary_ipc {
                        load_model_tokenizer(&dir, template_engine.profile().close_think_tag())?
                    } else {
                        None
                    };
                    let mut args = vec![
                        wk,
                        "--model-dir".to_string(),
                        dir.to_string_lossy().to_string(),
                        "--ctx-size".to_string(),
                        ctx_size.to_string(),
                        "--cache-mode".to_string(),
                        cache_mode,
                        "--max-batch-size".to_string(),
                        max_batch_size.to_string(),
                        "--cpu-cache-mb".to_string(),
                        cpu_cache_mb.to_string(),
                        "--draft-tokens".to_string(),
                        draft_tokens.to_string(),
                        "--draft-confidence".to_string(),
                        format!("{draft_confidence:.3}"),
                        "--sparse-draft-head".to_string(),
                        sparse_draft_head.to_string(),
                        "--hybrid-draft-tokens".to_string(),
                        hybrid_draft_tokens.to_string(),
                    ];
                    if mtp {
                        args.push("--mtp".to_string());
                    }
                    if warmup {
                        args.push("--warmup".to_string());
                    }
                    if stop_on_loop {
                        args.push("--stop-on-loop".to_string());
                    }

                    if let Some(tok) = native_tok {
                        args.push("--binary".to_string());
                        tracing::info!(
                            "Loaded native Rust BPE tokenizer (eos={:?}, think_end={:?}); spawning concurrent ExLlamaV3 worker ({py}, batch={max_batch_size})...",
                            tok.eos_ids(),
                            tok.think_end_id(),
                        );
                        Arc::new(BinaryWorkerBackend::spawn(&py, &args, Arc::new(tok), id).await?)
                    } else {
                        tracing::info!("Spawning NDJSON ExLlamaV3 worker ({py})...");
                        Arc::new(SubprocessBackend::spawn(&py, &args, id).await?)
                    }
                }
                other => anyhow::bail!("Unknown backend '{other}' (expected: auto | exl3 | mlx | mock)"),
            };

            let state = Arc::new(AppState {
                backend: backend_impl,
                template: template_engine,
                metrics: Arc::new(ServerMetrics::new()),
                default_max_tokens,
                default_thinking_budget,
            });
            let router = build_router(state);
            let addr: SocketAddr = format!("{host}:{port}").parse()?;
            let listener = TcpListener::bind(addr).await?;
            tracing::info!(
                "tokwire listening on http://{addr} [backend={resolved_backend}] (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, Metrics: /metrics)"
            );
            axum::serve(listener, router)
                .with_graceful_shutdown(shutdown_signal())
                .await?;
        }
    }
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("Received Ctrl+C, shutting down tokwire gracefully...");
}
