# tokwire

High-performance, cross-platform **Rust OpenAI + Anthropic inference server** built for local agentic coding (Claude Code, OpenCode, Cline, Cursor, and multi-agent workflows).

`tokwire` replaces heavy Python API wrappers (`TabbyAPI`, `mlx_lm.server`) with a single pure-Rust host stack (HTTP/SSE, Jinja templates, native BPE tokenizer, streaming `<think>` & `<tool_call>` parsers, stop-sequence matcher, live metrics) talking to thin GPU tensor workers over a **multiplexed binary `u32` IPC protocol**.

---

## Architecture

```text
  Claude Code / OpenCode / OpenAI SDK / Parallel Agents
                         │
            HTTP/1.1 + SSE (Axum / Tokio)
                         ▼
┌──────────────────────────────────────────────────────────┐
│                  tokwire (100% Pure Rust)                │
│  • OpenAI /v1/chat/completions + Anthropic /v1/messages  │
│  • ModelProfile auto-detection (config + chat_template)  │
│  • MiniJinja template engine (reasoning_effort support)  │
│  • Native Rust BPE tokenizer + O(1) UTF-8 stream decoder │
│  • Streaming ThinkParser (<think>, <thought>, plain)     │
│  • Streaming ToolParser (Qwen XML, JSON, Mistral array)  │
│  • StopSequenceMatcher + instant per-request MSG_CANCEL  │
│  • GET /metrics (atomic concurrency & tok/s counters)    │
└────────────────────────┬─────────────────────────────────┘
                         │  Multiplexed Binary u32 IPC
                         │  (req_id-tagged, batched MTP, 0 JSON)
          ┌──────────────┴──────────────┐
          ▼                             ▼
┌──────────────────────┐      ┌──────────────────────────┐
│ worker/exl3_worker.py│      │  worker/mlx_worker.py    │
│ Windows/Linux CUDA   │      │  macOS Apple Silicon     │
│ • ExLlamaV3 v1.6+    │      │  • mlx-lm (Metal)        │
│ • Continuous batching│      │  • Prefix KV cache reuse │
│ • Native MTP +       │      │  • Seamless thinking_    │
│   sparse_draft_head  │      │    budget continuation   │
│ • 4 GB RAM KV tier   │      │                          │
│ • constrain_output_  │      │                          │
│   now() think budget │      │                          │
└──────────────────────┘      └──────────────────────────┘
```

---

## Benchmarks

### 1. Real GPU A/B: `tokwire` vs `TabbyAPI`
Hardware: **NVIDIA RTX 5060 Ti 16 GB** (448 GB/s) · Model: **`Qwen3.8-27B-EXL3-3.5bpw`** (Q4 KV cache, 32K ctx, native MTP).

| Metric | TabbyAPI | `tokwire` | Delta |
| :--- | :---: | :---: | :---: |
| **Cold Prefill (21,591 tokens)** | 799.1 t/s (TTFT 27.36 s) | **986.5 t/s (TTFT 21.93 s)** | **+23.5% prefill / −19.8% TTFT** |
| **Decode (MTP, long context)** | 66.3 t/s | **75.2 t/s** | **+13.4% decode** |
| **256-tok MTP sweep (`sparse_draft_head=8192`)** | 58.6 t/s (`sparse=0`) | **74.3 t/s** | **+26.8% decode** |
| **4-test Coding & Math Suite (wall time)** | 1001.8 s (16.7 min) | **498.4 s (8.3 min)** | **2.01× faster** *(working `effort` + seamless `thinking_budget`)* |

> **Tip on ExLlamaV3 MTP speed:** Keep `presence_penalty = 0` when using MTP. Any non-zero repetition/presence penalty sets `reqs_past_ids = True` inside ExLlamaV3, disabling batched draft verification readbacks (−5 to −8 t/s). `tokwire` enables ExLlamaV3's native `stop_on_loop` and seamless `thinking_budget` instead.

### 2. Pure Rust Server Overhead (Built-in TCP Smoke Benchmark)
`tokwire smoke --requests 100 --tokens 256` (real loopback HTTP/1.1 + SSE + Qwen3.8 Jinja + ThinkParser, zero-delay mock backend):
- **Throughput:** `162,710 tok/s` (`633.1 req/s`)
- **Server overhead:** `6.15 µs/token`
- **TTFT p50 / p95:** `0.432 ms / 0.487 ms`

---

## Features

- **Dual API compatibility:**
  - OpenAI: `POST /v1/chat/completions` (streaming SSE & non-streaming, `reasoning_content`, `tool_calls`, `timings`, `usage`)
  - Anthropic: `POST /v1/messages` (streaming SSE & non-streaming, `thinking` + `text` + `tool_use` + `tool_result` multi-turn, `thinking: {type, budget_tokens}`)
  - Utility: `GET /v1/models`, `GET /health` (includes auto-detected `ModelProfile`), `GET /metrics`
- **Seamless `thinking_budget` continuation:** When thinking hits the token cap, `tokwire` injects `\n</think>\n\n` mid-generation (`job.constrain_output_now` on ExLlamaV3; live KV cache continuation on MLX) so the model immediately writes the final answer with **zero KV-cache recomputation**.
- **Multi-agent continuous batching:** Concurrent requests are multiplexed by `req_id` over one binary IPC channel; ExLlamaV3 batches active jobs and shares prefix KV cache pages across agents.
- **Model auto-detection:** Loads `chat_template.jinja` or embedded `tokenizer_config.json -> chat_template`, detects `<think>`, `<thought>`, `<|thought|>`, or non-reasoning modes, and parses Qwen3.8 XML, `<tool_call>{...}</tool_call>` JSON, and Mistral `[TOOL_CALLS]` arrays.
- **Zero C build dependencies:** Pure Rust (`tokenizers` with `fancy-regex`) — builds out of the box with `cargo build --release` on Windows, macOS, and Linux.

---

## Quick Start

### Prerequisites
- **Rust toolchain** (`cargo` 1.85+)
- **Windows / Linux (NVIDIA / ROCm):** Python 3.11+ environment with `torch` and `exllamav3 >= 1.6.7`
- **macOS (Apple Silicon):** Python 3.11+ environment with `pip install mlx-lm`

### 1. Build
```bash
cargo build --release
```

### 2. Run on Windows (NVIDIA + ExLlamaV3)
```powershell
powershell -ExecutionPolicy Bypass -File .\start-qwen27b.ps1
# Single-user fastest warmup (~4.6s):
powershell -ExecutionPolicy Bypass -File .\start-qwen27b.ps1 -MaxBatchSize 1
# Custom model folder:
.\target\release\tokwire.exe serve --model-dir C:\path\to\exl3-model --port 5000
```

### 3. Run on macOS (Apple Silicon + MLX) or Linux (ExLlamaV3)
```bash
chmod +x ./start.sh
./start.sh ~/models/Your-Model-Folder 5000
```
`--backend auto` automatically selects `mlx` on macOS and `exl3` on Windows/Linux. Override explicitly with `--backend exl3|mlx|mock`.

### 4. Using a Config File
Copy [config.example.json](config.example.json) to `config.json`, edit `model_dir`, and launch:
```bash
./target/release/tokwire serve --config config.json
```
Any CLI flag overrides the value in `config.json`.

---

## Connecting Clients & Coding Agents

### Claude Code (Anthropic Messages API)
```bash
# macOS / Linux
export ANTHROPIC_BASE_URL="http://127.0.0.1:5000"
export ANTHROPIC_API_KEY="local"
claude

# Windows PowerShell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:5000"
$env:ANTHROPIC_API_KEY  = "local"
claude
```

### OpenAI-Compatible Clients (OpenCode, Cursor, Cline, Python SDK)
- Base URL: `http://127.0.0.1:5000/v1`
- API Key: `local` (any non-empty string)
- Optional request parameters:
  - `"reasoning_effort": "none" | "low" | "medium" | "high" | "xhigh"`
  - `"reasoning_budget_tokens": 4000` (aliases: `thinking_budget`, `reasoning_budget`, `thinking_token_budget`)

### Live Metrics
```bash
curl http://127.0.0.1:5000/metrics
```
Returns JSON with `uptime_s`, `requests_total`, `requests_openai`, `requests_anthropic`, `requests_errors`, `active_requests`, `peak_active_requests`, `prompt_tokens_total`, `completion_tokens_total`, `avg_prefill_tok_s`, `avg_decode_tok_s`.

---

## Key CLI Options (`tokwire serve`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--backend` | `auto` | `auto` (`mlx` on macOS, `exl3` on Win/Linux), `exl3`, `mlx`, or `mock` |
| `--model-dir` | — | Path to model directory (must contain weights + `tokenizer.json`) |
| `--config` | — | Optional JSON config file (CLI flags override file) |
| `--host` / `--port` | `127.0.0.1` / `5000` | Bind address |
| `--default-effort` | `medium` | Default `reasoning_effort` (`none`, `low`, `medium`, `high`, `xhigh`) |
| `--default-thinking-budget` | none | Server-side default token cap on thinking before forcing `</think>` |
| `--ctx-size` | `32768` | KV cache context length (rounded up to multiple of 256) |
| `--cache-mode` | `Q4` | ExLlamaV3 KV cache quantization (`Q4`, `Q6`, `Q8`, `FP16`, or `k,v`) |
| `--max-batch-size` | `2` | Max concurrent sequences for continuous batching (`1` = fastest warmup) |
| `--cpu-cache-mb` | `4096` | Pinned host RAM KV page cache tier in MiB (ExLlamaV3) |
| `--mtp` / `--draft-tokens` | `true` / `4` | Native ExLlamaV3 MTP speculative decoding |
| `--sparse-draft-head` | `8192` | Dynamic sparse LM head columns for MTP drafting (`0` to disable) |
| `--hybrid-draft-tokens` | `0` | Optional suffix-automaton long draft tokens (e.g., `16` for code edits) |
| `--warmup` | `true` | Run ExLlamaV3 kernel / CUDA graph warmup on startup |
| `--stop-on-loop` | `true` | Enable ExLlamaV3 repetition loop detector |
| `--python` / `--worker` | auto-detected | Override Python binary (or set `TOKWIRE_PYTHON`) / worker script path |

---

## Testing & Verification

```bash
# Run all 25 unit + integration tests (works offline, no GPU needed)
cargo test --offline

# Verify Python workers syntax
python -W error -m py_compile worker/exl3_worker.py worker/mlx_worker.py

# Run real loopback TCP smoke + overhead benchmark
./target/release/tokwire smoke --requests 100 --tokens 256
```

For AI coding agents contributing to this codebase, see [AGENTS.md](AGENTS.md).

## License

MIT — see [LICENSE](LICENSE).
