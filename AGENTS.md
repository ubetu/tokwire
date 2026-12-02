# AGENTS.md — Developer & AI Agent Guide for `tokwire`

This file documents the internal architecture, invariants, binary wire protocol, and verification workflow for AI coding agents and contributors working on `tokwire`.

---

## 1. Repository Map

| Path | Responsibility |
| :--- | :--- |
| `src/main.rs` | CLI (`serve` / `smoke`), JSON `--config` merge, cross-platform `--backend auto\|exl3\|mlx\|mock`, auto-detection of Python & `worker/*.py`, graceful `Ctrl+C` shutdown. |
| `src/server.rs` | Axum router (`/health`, `/metrics`, `/v1/models`, `/v1/chat/completions`, `/v1/messages`), OpenAI non-stream & SSE streaming handler with `ThinkParser` + `ToolStreamParser` + `ActiveRequestGuard`. |
| `src/anthropic.rs` | Anthropic Messages API (`POST /v1/messages`) non-stream & SSE (`message_start`, `content_block_*`, `message_delta`, `message_stop`), bidirectional translation of `thinking` / `text` / `tool_use` / `tool_result` and `thinking.budget_tokens`. |
| `src/protocol.rs` | OpenAI request/response/SSE structs (`ChatCompletionRequest`, `ChatCompletionResponse`, `ChatCompletionChunk`, `OpenAiToolCall`, `Timings`, `Usage`). |
| `src/template.rs` | `minijinja` + `minijinja-contrib` (`pycompat`) chat template engine. Loads `chat_template.jinja` or embedded `tokenizer_config.json -> chat_template`, normalizes `reasoning_effort`, detects `starts_in_think`. |
| `src/profile.rs` | `ModelProfile::detect` — auto-detects model family, reasoning tag pair (`<think>`, `<thought>`, `<|thought|>`, or `None`), and `xhigh` vs `high` template conventions. |
| `src/tokenizer.rs` | Pure-Rust `NativeTokenizer` (`tokenizers` with `fancy-regex`, zero C deps), O(1) GPT-2 ByteLevel `id -> bytes` LUT, UTF-8 boundary-safe streaming decoder, and `StopSequenceMatcher`. |
| `src/think_parser.rs` | Streaming state machine splitting configurable open/close reasoning tags across arbitrary token/byte boundaries. |
| `src/tool_parser.rs` | Non-streaming (`extract_tool_calls`) and streaming (`ToolStreamParser`) parsers for Qwen3.8 XML (`<tool_call><function=...><parameter=...>`) and JSON (`<tool_call>{...}</tool_call>`, Mistral `[TOOL_CALLS][...]`). |
| `src/ipc.rs` | Little-endian multiplexed binary `u32` IPC framing (`write_bin_request`, `write_bin_cancel`, `write_bin_shutdown`, `read_bin_event`). |
| `src/backend.rs` | `InferenceBackend` trait + 3 implementations: `MockBackend` (zero-model tests/smoke), `BinaryWorkerBackend` (concurrent multiplexed binary IPC), `SubprocessBackend` (legacy NDJSON fallback). |
| `src/metrics.rs` | Lock-free atomic `ServerMetrics` + RAII `ActiveRequestGuard` (`active_requests`, `peak_active_requests`, token & throughput totals). |
| `src/bench.rs` | Real loopback TCP HTTP/1.1 + SSE smoke verification and pure-Rust overhead micro-benchmark (`tokwire smoke`). |
| `worker/exl3_worker.py` | Thin ExLlamaV3 v1.6+ tensor runner (CUDA/ROCm): continuous batching keyed by `identifier=req_id`, MTP + `sparse_draft_head`, RAM KV cache, `job.constrain_output_now(tensor)`. |
| `worker/mlx_worker.py` | Thin Apple Silicon MLX (`mlx-lm`) tensor runner speaking the identical binary `u32` IPC protocol with prefix KV cache reuse and `thinking_budget` continuation. |
| `tests/integration_smoke.rs` | In-memory Axum (`tower::ServiceExt::oneshot`) integration tests covering OpenAI, Anthropic, tools, metrics, NDJSON IPC, binary IPC, and 4-agent concurrent batching + independent cancel. |

---

## 2. Multiplexed Binary IPC Wire Specification (`src/ipc.rs`)

All integers and floats are **little-endian**. On Windows, Python workers **MUST** set binary mode on stdin/stdout (`msvcrt.setmode(fd, os.O_BINARY)`) and redirect `sys.stdout = sys.stderr` before importing any ML library so stray `print()` calls never corrupt the binary stream.

### Rust → Worker Commands
| Opcode | Name | Payload Layout |
| :---: | :--- | :--- |
| `0x01` | `MSG_REQUEST` | `<IBIIIQffiffffIII` = `req_id: u32`, `flags: u8`, `max_tokens: u32`, `thinking_budget: u32`, `think_end_id: u32` (`0xFFFFFFFF` = none), `seed: u64`, `temperature: f32`, `top_p: f32`, `top_k: i32`, `min_p: f32`, `presence_penalty: f32`, `frequency_penalty: f32`, `repetition_penalty: f32`, `n_input: u32`, `n_stops: u32`, `n_constrain: u32`, followed by `u32[n_input]`, `u32[n_stops]`, `u32[n_constrain]`. |
| `0x02` | `MSG_SHUTDOWN` | *(no payload)* |
| `0x03` | `MSG_CANCEL` | `<I` = `req_id: u32` |

`flags` bitmask: `1 << 0` = `HAS_SEED`, `1 << 1` = `STARTS_IN_THINK`, `1 << 2` = `HAS_THINK_BUDGET`.

### Worker → Rust Events
| Opcode | Name | Payload Layout |
| :---: | :--- | :--- |
| `0x10` | `EV_READY` | `<I` (`len`) + `utf8[len]` (`model_id`) — sent once after model load & warmup. |
| `0x11` | `EV_PROMPT` | `<IId` = `req_id: u32`, `prompt_tokens: u32`, `prompt_ms: f64`. |
| `0x12` | `EV_TOKENS` | `<IH` = `req_id: u32`, `count: u16`, followed by `u32[count]` (one batched write per MTP round). |
| `0x13` | `EV_DONE` | `<IBIIdd` = `req_id: u32`, `finish_code: u8` (`0=stop`, `1=length`), `prompt_tokens: u32`, `completion_tokens: u32`, `prompt_ms: f64`, `gen_ms: f64`. |
| `0x14` | `EV_ERROR` | `<II` (`req_id`, `len`) + `utf8[len]` (`req_id == 0` signals fatal global error). |

---

## 3. Critical Engine Invariants (Do Not Break)

1. **Zero C/C++ build dependencies in `Cargo.toml`:** Keep `tokenizers` on `default-features = false, features = ["fancy-regex"]` so `cargo build --release` works on Windows MinGW/MSVC, macOS, and Linux without C toolchains.
2. **Recurrent model rollback (`Qwen3.5` / `Qwen3.8` `GatedDeltaNet`):** In `worker/exl3_worker.py`, BOTH target `Cache` and `draft_cache` **MUST** pass `max_history = max(draft_tokens, hybrid_draft_tokens)` and `max_batch_size`, and `max_num_tokens` must be a multiple of `256` (`PAGE_SIZE`).
3. **`Model.load` reserve units in ExLlamaV3 v1.6+:** `reserve_per_device` is in **GiB** (float, e.g. `96.0 / 1024.0`), NOT bytes or MiB.
4. **No string `stop_conditions` in binary mode:** `worker/exl3_worker.py --binary` passes only integer `stop_ids` to `Job`, avoiding per-token UTF-32 encoding and `partial_strings_match` in Python. Multi-token string stops are matched in Rust (`StopSequenceMatcher`) and cancel the GPU job via `MSG_CANCEL(req_id)`.
5. **Non-zero penalties & MTP speed:** Any `presence_penalty != 0`, `frequency_penalty != 0`, or `repetition_penalty != 1` sets `job.sampler.reqs_past_ids = True` in ExLlamaV3, disabling batched draft verification readbacks. Keep defaults at `0.0` / `1.0`.
6. **Seamless `thinking_budget`:** Never cancel a job just because thinking reached `budget_tokens` — call `job.constrain_output_now(torch.tensor([constrain_ids], dtype=torch.long))` (ExLlamaV3) or inject `constrain_ids` into the live KV cache (MLX) so the model finishes answering from its existing KV state.
7. **`SparseHead` frequency profiles:** ExLlamaV3 persists `sparse_draft_head` counts automatically under `~/.cache/exllamav3/token_stats`; verification always uses the full `lm_head`, so output distributions are unchanged.

---

## 4. Build, Test & Smoke Commands

```bash
# 1. All unit & integration tests (25 tests, no GPU required, works offline)
cargo test --offline

# 2. Strict Python syntax check for both GPU workers
python -W error -m py_compile worker/exl3_worker.py worker/mlx_worker.py

# 3. Release build (must compile with 0 warnings)
cargo build --release --offline

# 4. End-to-end TCP smoke + pure-Rust server overhead benchmark
./target/release/tokwire smoke --requests 100 --tokens 256
```

### Adding a New GPU Backend
To support another inference engine (e.g. `llama.cpp`, `vLLM`, or `mlx-lm BatchGenerator`):
- Either implement a worker script speaking the binary `u32` IPC protocol in Section 2 (reusing `BinaryWorkerBackend` + `NativeTokenizer` + all Rust parsers automatically), OR
- Implement the `InferenceBackend` trait in `src/backend.rs` directly in Rust and register the `--backend <name>` branch in `src/main.rs`.
