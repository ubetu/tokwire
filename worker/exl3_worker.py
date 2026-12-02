#!/usr/bin/env python3
"""
Minimal high-performance ExLlamaV3 v1.6+ tensor runner for tokwire.

Modes:
- `--binary` (default from tokwire): Zero-JSON, zero-UTF-8, zero-tokenizer binary u32 IPC!
  Rust handles 100% of Jinja templating, BPE tokenization, UTF-8 streaming detokenization,
  stop-string matching, `<think>`/`<tool_call>` parsing, and HTTP/SSE serving.
  This shim ONLY runs CUDA kernels (ExLlamaV3 C++ Graphs + MTP + SparseDraftHead + Paged KV).
- Legacy NDJSON mode (without `--binary`): kept for compatibility with custom callers.

GPU Optimizations enabled:
- Native MTP speculative decoding (`component="mtp"`) with recurrent rollback `max_history`.
- Dynamic `sparse_draft_head` (default 8192): shrinks draft `lm_head` 30x on 248k-vocab Qwen3.8
  with zero quality change (verification always uses full head) -> +25%+ decode tok/s!
- Pinned system-RAM second-tier KV cache (`cpu_cache_size`, default 4 GB) for long contexts.
- Pure integer `stop_conditions` in binary mode (skips UTF-32 + `partial_strings_match` in Python).
- Batched MTP token-ID binary writes (1 syscall per GPU round of 1-5 tokens).
- Instant mid-generation cancellation (`MSG_CANCEL = 0x03`) via lightweight stdin reader thread.
- Seamless `thinking_budget` via pure-tensor `job.constrain_output_now(close_think_tensor)`.
"""

import argparse
from array import array
import gc
import json
import os
import queue
import struct
import sys
import threading
import time
import traceback

# Reserve real stdout exclusively for IPC with Rust; route all library prints to stderr.
_RAW_STDOUT_BIN = sys.stdout.buffer
_RAW_STDIN_BIN = sys.stdin.buffer
_IPC_OUT_TXT = sys.stdout
sys.stdout = sys.stderr

# Binary IPC opcodes (must match src/ipc.rs)
MSG_REQUEST = 0x01
MSG_SHUTDOWN = 0x02
MSG_CANCEL = 0x03

EV_READY = 0x10
EV_PROMPT = 0x11
EV_TOKENS = 0x12
EV_DONE = 0x13
EV_ERROR = 0x14

FLAG_HAS_SEED = 1 << 0
FLAG_STARTS_IN_THINK = 1 << 1
FLAG_HAS_THINK_BUDGET = 1 << 2

_REQ_HEADER = struct.Struct("<IBIIIQffiffffIII")
_PROMPT_HDR = struct.Struct("<BIId")
_TOKENS_HDR = struct.Struct("<BIH")
_DONE_STRUCT = struct.Struct("<BIBIIdd")
_CANCEL_STRUCT = struct.Struct("<I")


def set_windows_binary_stdio() -> None:
    if os.name == "nt":
        import msvcrt
        msvcrt.setmode(_RAW_STDIN_BIN.fileno(), os.O_BINARY)
        msvcrt.setmode(_RAW_STDOUT_BIN.fileno(), os.O_BINARY)


def log(msg: str) -> None:
    sys.stderr.write(f"[exl3-worker] {msg}\n")
    sys.stderr.flush()


def emit_json(obj: dict) -> None:
    _IPC_OUT_TXT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _IPC_OUT_TXT.flush()


def bin_write(data: bytes) -> None:
    _RAW_STDOUT_BIN.write(data)
    _RAW_STDOUT_BIN.flush()


def bin_emit_ready(model_id: str) -> None:
    b = model_id.encode("utf-8")
    bin_write(struct.pack("<BI", EV_READY, len(b)) + b)


def bin_emit_prompt(req_id: int, prompt_tokens: int, prompt_ms: float) -> None:
    bin_write(_PROMPT_HDR.pack(EV_PROMPT, req_id, prompt_tokens, prompt_ms))


def bin_emit_tokens(req_id: int, tok_ids: list[int]) -> None:
    n = len(tok_ids)
    if n == 0:
        return
    arr = array("I", tok_ids)
    if sys.byteorder != "little":
        arr.byteswap()
    bin_write(_TOKENS_HDR.pack(EV_TOKENS, req_id, n) + arr.tobytes())


def bin_emit_done(req_id: int, finish_code: int, prompt_tokens: int, completion_tokens: int, prompt_ms: float, gen_ms: float) -> None:
    bin_write(_DONE_STRUCT.pack(EV_DONE, req_id, finish_code, prompt_tokens, completion_tokens, prompt_ms, gen_ms))


def bin_emit_error(req_id: int, msg: str) -> None:
    b = msg.encode("utf-8", errors="replace")
    bin_write(struct.pack("<BII", EV_ERROR, req_id, len(b)) + b)


def read_exact(stream, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def round_up_256(n: int) -> int:
    return ((max(256, n) + 255) // 256) * 256


def build_cache(model, cache_cls, fp16_cls, quant_cls, ctx_size: int, mode: str, max_batch: int, max_history: int):
    import torch

    m = mode.upper().strip()
    common = dict(
        max_num_tokens=ctx_size,
        max_batch_size=max_batch,
        max_history=max_history,
        recurrent_dtype=torch.half,
    )
    if m == "FP16":
        return cache_cls(model, layer_type=fp16_cls, **common)
    if m == "Q8":
        return cache_cls(model, layer_type=quant_cls, k_bits=8, v_bits=8, **common)
    if m == "Q6":
        return cache_cls(model, layer_type=quant_cls, k_bits=6, v_bits=6, **common)
    if "," in m:
        parts = [int(p.strip()) for p in m.split(",", 1)]
        return cache_cls(model, layer_type=quant_cls, k_bits=parts[0], v_bits=parts[1], **common)
    return cache_cls(model, layer_type=quant_cls, k_bits=4, v_bits=4, **common)


def run_binary_loop(gen, Job, ComboSampler, args) -> None:
    import torch

    cmd_queue: queue.Queue = queue.Queue()

    def stdin_reader() -> None:
        try:
            while True:
                tag_b = read_exact(_RAW_STDIN_BIN, 1)
                if tag_b is None:
                    cmd_queue.put(("shutdown", 0, None))
                    return
                tag = tag_b[0]
                if tag == MSG_CANCEL:
                    cid_b = read_exact(_RAW_STDIN_BIN, 4)
                    if cid_b is None:
                        cmd_queue.put(("shutdown", 0, None))
                        return
                    (req_id,) = _CANCEL_STRUCT.unpack(cid_b)
                    cmd_queue.put(("cancel", req_id, None))
                elif tag == MSG_SHUTDOWN:
                    cmd_queue.put(("shutdown", 0, None))
                    return
                elif tag == MSG_REQUEST:
                    hdr_b = read_exact(_RAW_STDIN_BIN, _REQ_HEADER.size)
                    if hdr_b is None:
                        cmd_queue.put(("shutdown", 0, None))
                        return
                    (
                        req_id,
                        flags,
                        max_tokens,
                        thinking_budget,
                        think_end_id,
                        seed,
                        temperature,
                        top_p,
                        top_k,
                        min_p,
                        pres_p,
                        freq_p,
                        rep_p,
                        n_input,
                        n_stops,
                        n_constrain,
                    ) = _REQ_HEADER.unpack(hdr_b)

                    in_b = read_exact(_RAW_STDIN_BIN, n_input * 4)
                    st_b = read_exact(_RAW_STDIN_BIN, n_stops * 4)
                    cn_b = read_exact(_RAW_STDIN_BIN, n_constrain * 4)
                    if in_b is None or st_b is None or cn_b is None:
                        cmd_queue.put(("shutdown", 0, None))
                        return

                    in_arr = array("I")
                    in_arr.frombytes(in_b)
                    st_arr = array("I")
                    st_arr.frombytes(st_b)
                    cn_arr = array("I")
                    cn_arr.frombytes(cn_b)
                    if sys.byteorder != "little":
                        in_arr.byteswap()
                        st_arr.byteswap()
                        cn_arr.byteswap()

                    cmd_queue.put((
                        "req",
                        req_id,
                        {
                            "flags": flags,
                            "max_tokens": max_tokens,
                            "thinking_budget": thinking_budget if (flags & FLAG_HAS_THINK_BUDGET) else None,
                            "think_end_id": None if think_end_id == 0xFFFFFFFF else think_end_id,
                            "seed": seed if (flags & FLAG_HAS_SEED) else None,
                            "starts_in_think": bool(flags & FLAG_STARTS_IN_THINK),
                            "temperature": temperature,
                            "top_p": top_p,
                            "top_k": top_k,
                            "min_p": min_p,
                            "pres_p": pres_p,
                            "freq_p": freq_p,
                            "rep_p": rep_p,
                            "input_ids": in_arr,
                            "stop_ids": list(st_arr),
                            "constrain_ids": list(cn_arr),
                        },
                    ))
                else:
                    cmd_queue.put(("fatal", 0, f"Unknown binary opcode: 0x{tag:02x}"))
                    return
        except Exception as exc:
            cmd_queue.put(("fatal", 0, str(exc)))

    reader_thread = threading.Thread(target=stdin_reader, daemon=True)
    reader_thread.start()

    has_constrain_now = hasattr(Job, "constrain_output_now")
    active: dict[int, dict] = {}
    shutting_down = False

    def handle_cmd(kind: str, req_id: int, payload) -> None:
        nonlocal shutting_down
        if kind == "shutdown":
            shutting_down = True
            for rid, st in list(active.items()):
                try:
                    gen.cancel(st["job"])
                except Exception:
                    pass
                active.pop(rid, None)
            return
        if kind == "fatal":
            bin_emit_error(0, str(payload))
            shutting_down = True
            return
        if kind == "cancel":
            st = active.pop(req_id, None)
            if st is not None:
                try:
                    gen.cancel(st["job"])
                except Exception:
                    pass
                t_end = time.perf_counter()
                prompt_ms = st["prompt_ms"] if st["t_first"] is not None else (t_end - st["t0"]) * 1000.0
                gen_ms = 0.0 if st["t_first"] is None else (t_end - st["t_first"]) * 1000.0
                bin_emit_done(req_id, 0, st["prompt_tokens"], st["completion_tokens"], prompt_ms, gen_ms)
            return
        if kind == "req":
            try:
                t0 = time.perf_counter()
                input_ids = torch.tensor(payload["input_ids"], dtype=torch.long).unsqueeze(0)
                prompt_tokens = int(input_ids.shape[-1])
                sampler = ComboSampler(
                    rep_p=payload["rep_p"],
                    freq_p=payload["freq_p"],
                    pres_p=payload["pres_p"],
                    temperature=payload["temperature"],
                    min_p=payload["min_p"],
                    top_k=payload["top_k"],
                    top_p=payload["top_p"],
                )
                job_kwargs = dict(
                    input_ids=input_ids,
                    max_new_tokens=payload["max_tokens"],
                    sampler=sampler,
                    stop_conditions=payload["stop_ids"],
                    stop_on_loop=bool(args.stop_on_loop),
                    identifier=req_id,
                )
                if payload["seed"] is not None:
                    job_kwargs["seed"] = int(payload["seed"])
                job = Job(**job_kwargs)
                gen.enqueue(job)
                active[req_id] = {
                    "job": job,
                    "t0": t0,
                    "t_first": None,
                    "prompt_tokens": prompt_tokens,
                    "prompt_ms": 0.0,
                    "completion_tokens": 0,
                    "think_tokens": 0,
                    "in_think": payload["starts_in_think"],
                    "think_end_id": payload["think_end_id"],
                    "thinking_budget": payload["thinking_budget"],
                    "constrain_ids": payload["constrain_ids"],
                    "budget_triggered": False,
                    "finish_code": 0,
                }
            except Exception as e:
                traceback.print_exc(file=sys.stderr)
                bin_emit_error(req_id, str(e))

    with torch.inference_mode():
        while not shutting_down:
            # Block with zero CPU usage when idle; drain all queued concurrent requests when active
            if not active:
                kind, rid, payload = cmd_queue.get()
                handle_cmd(kind, rid, payload)
                if shutting_down:
                    break
            while not shutting_down:
                try:
                    kind, rid, payload = cmd_queue.get_nowait()
                    handle_cmd(kind, rid, payload)
                except queue.Empty:
                    break

            if not active or shutting_down:
                continue

            try:
                results = gen.iterate()
            except Exception as e:
                traceback.print_exc(file=sys.stderr)
                for rid in list(active.keys()):
                    bin_emit_error(rid, str(e))
                active.clear()
                continue

            batches: dict[int, list[int]] = {}
            finished_ids: list[int] = []

            for r in results:
                rid = r.get("identifier")
                if rid is None or rid not in active:
                    continue
                st = active[rid]
                tids = r.get("token_ids")
                if tids is not None and tids.numel() > 0:
                    toks = tids.view(-1).tolist()
                    if st["t_first"] is None:
                        st["t_first"] = time.perf_counter()
                        st["prompt_ms"] = (st["t_first"] - st["t0"]) * 1000.0
                        bin_emit_prompt(rid, st["prompt_tokens"], st["prompt_ms"])
                    n_t = len(toks)
                    st["completion_tokens"] += n_t
                    batches.setdefault(rid, []).extend(toks)

                    if st["in_think"]:
                        if st["think_end_id"] is not None and st["think_end_id"] in toks:
                            st["in_think"] = False
                        else:
                            st["think_tokens"] += n_t

                if r.get("eos"):
                    reason = str(r.get("eos_reason", "stop"))
                    st["finish_code"] = 1 if "max_new_tokens" in reason else 0
                    finished_ids.append(rid)

            # Emit batched MTP tokens for every active request that stepped
            for rid, tok_batch in batches.items():
                bin_emit_tokens(rid, tok_batch)

            # Emit DONE for finished jobs
            for rid in finished_ids:
                st = active.pop(rid, None)
                if st is None:
                    continue
                t_end = time.perf_counter()
                prompt_ms = st["prompt_ms"] if st["t_first"] is not None else (t_end - st["t0"]) * 1000.0
                gen_ms = 0.0 if st["t_first"] is None else (t_end - st["t_first"]) * 1000.0
                bin_emit_done(
                    rid,
                    st["finish_code"],
                    st["prompt_tokens"],
                    st["completion_tokens"],
                    prompt_ms,
                    gen_ms,
                )

            # Check per-job seamless thinking_budget
            for rid, st in list(active.items()):
                tb = st["thinking_budget"]
                if (
                    st["in_think"]
                    and not st["budget_triggered"]
                    and tb is not None
                    and tb > 0
                    and st["think_tokens"] >= tb
                ):
                    st["budget_triggered"] = True
                    st["in_think"] = False
                    c_ids = st["constrain_ids"]
                    if has_constrain_now and c_ids:
                        st["job"].constrain_output_now(torch.tensor([c_ids], dtype=torch.long))
                    elif has_constrain_now:
                        st["job"].constrain_output_now("\n</think>\n\n")
                    else:
                        gen.cancel(st["job"])
                        if c_ids:
                            bin_emit_tokens(rid, c_ids)
                        t_end = time.perf_counter()
                        prompt_ms = st["prompt_ms"] if st["t_first"] is not None else (t_end - st["t0"]) * 1000.0
                        gen_ms = 0.0 if st["t_first"] is None else (t_end - st["t_first"]) * 1000.0
                        active.pop(rid, None)
                        bin_emit_done(rid, 0, st["prompt_tokens"], st["completion_tokens"], prompt_ms, gen_ms)


def run_ndjson_loop(gen, tokenizer, Job, ComboSampler, args) -> None:
    has_constrain_now = hasattr(Job, "constrain_output_now")
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
            prompt = req["prompt"]
            max_tokens = int(req.get("max_tokens", 4096))
            temperature = float(req.get("temperature", 0.6))
            top_p = float(req.get("top_p", 0.95))
            top_k = int(req.get("top_k") or 0)
            min_p = float(req.get("min_p") or 0.0)
            presence_penalty = float(req.get("presence_penalty", 0.0))
            frequency_penalty = float(req.get("frequency_penalty", 0.0))
            repetition_penalty = float(req.get("repetition_penalty") or 1.0)
            seed = req.get("seed")
            stops = list(req.get("stops") or [])
            im_end_id = tokenizer.single_id("<|im_end|>")
            stop_conditions = [s for s in [tokenizer.eos_token_id, im_end_id] if s is not None]
            for s in stops:
                sid = tokenizer.single_id(s) if isinstance(s, str) else None
                stop_conditions.append(sid if sid is not None else s)
            starts_in_think = bool(req.get("starts_in_think", False))
            thinking_budget = req.get("thinking_budget")
            if thinking_budget is not None:
                thinking_budget = int(thinking_budget)

            t0 = time.perf_counter()
            input_ids = tokenizer.encode(prompt, add_bos=False, encode_special_tokens=True)
            prompt_tokens = int(input_ids.shape[-1])

            sampler = ComboSampler(
                rep_p=repetition_penalty,
                freq_p=frequency_penalty,
                pres_p=presence_penalty,
                temperature=temperature,
                min_p=min_p,
                top_k=top_k,
                top_p=top_p,
            )

            job_kwargs = dict(
                input_ids=input_ids,
                max_new_tokens=max_tokens,
                sampler=sampler,
                stop_conditions=stop_conditions,
                stop_on_loop=bool(args.stop_on_loop),
            )
            if seed is not None:
                job_kwargs["seed"] = int(seed)

            job = Job(**job_kwargs)
            gen.enqueue(job)

            t_first = None
            prompt_ms = 0.0
            completion_tokens = 0
            think_tokens = 0
            in_think = starts_in_think
            budget_triggered = False
            finish_reason = "stop"
            acc_tail = ""

            while gen.num_remaining_jobs() > 0:
                results = gen.iterate()
                for r in results:
                    text = r.get("text", "")
                    if text:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                            prompt_ms = (t_first - t0) * 1000.0
                            emit_json({
                                "type": "prompt",
                                "prompt_tokens": prompt_tokens,
                                "prompt_ms": prompt_ms,
                            })
                        completion_tokens += 1
                        if in_think:
                            think_tokens += 1
                            acc_tail = (acc_tail + text)[-16:]
                            if "</think>" in acc_tail:
                                in_think = False
                        emit_json({"type": "token", "text": text, "tokens": 1})

                        if (
                            in_think
                            and not budget_triggered
                            and thinking_budget is not None
                            and thinking_budget > 0
                            and think_tokens >= thinking_budget
                        ):
                            budget_triggered = True
                            in_think = False
                            if has_constrain_now:
                                job.constrain_output_now("\n</think>\n\n")
                            else:
                                gen.cancel(job)
                                emit_json({"type": "token", "text": "\n</think>\n\n", "tokens": 1})
                                break

                    if r.get("eos"):
                        reason = str(r.get("eos_reason", "stop"))
                        finish_reason = "length" if "max_new_tokens" in reason else "stop"

            t_end = time.perf_counter()
            if t_first is None:
                prompt_ms = (t_end - t0) * 1000.0
                gen_ms = 0.0
            else:
                gen_ms = (t_end - t_first) * 1000.0

            emit_json({
                "type": "done",
                "finish_reason": finish_reason,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "prompt_ms": prompt_ms,
                "gen_ms": gen_ms,
            })
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            emit_json({"type": "error", "message": str(e)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Direct ExLlamaV3 worker for tokwire")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--ctx-size", type=int, default=32768)
    parser.add_argument("--cache-mode", default="Q4")
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--draft-tokens", type=int, default=4)
    parser.add_argument("--draft-confidence", type=float, default=0.40)
    parser.add_argument("--sparse-draft-head", type=int, default=8192)
    parser.add_argument("--hybrid-draft-tokens", type=int, default=0)
    parser.add_argument("--cpu-cache-mb", type=int, default=4096)
    parser.add_argument("--max-batch-size", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--stop-on-loop", action="store_true")
    parser.add_argument("--binary", action="store_true")
    args = parser.parse_args()

    if args.binary:
        set_windows_binary_stdio()

    try:
        t_init = time.perf_counter()
        import torch
        from exllamav3 import (
            Cache,
            CacheLayer_fp16,
            CacheLayer_quant,
            Config,
            Generator,
            Job,
            Model,
            Tokenizer,
        )
        from exllamav3.generator.sampler import ComboSampler

        ctx_size = round_up_256(args.ctx_size)
        chunk_size = round_up_256(args.chunk_size)
        max_batch = max(1, args.max_batch_size)
        reserve_gib = [96.0 / 1024.0]

        log(
            f"Loading {args.model_dir} (ctx={ctx_size}, cache={args.cache_mode}, "
            f"batch={max_batch}, mtp={args.mtp}, sparse_head={args.sparse_draft_head}, "
            f"cpu_cache={args.cpu_cache_mb}MB, ipc={'binary' if args.binary else 'ndjson'})"
        )
        cfg = Config.from_directory(args.model_dir)
        model = Model.from_config(cfg)
        tokenizer = Tokenizer.from_config(cfg)

        draft_model = None
        draft_cache = None
        draft_tokens = 0
        if args.mtp:
            try:
                draft_model = Model.from_config(cfg, component="mtp")
                draft_tokens = args.draft_tokens or int(draft_model.caps.get("default_draft_size", 4))
                log(f"Detected native MTP component (draft_tokens={draft_tokens}, conf={args.draft_confidence})")
            except Exception as mtp_err:
                log(f"MTP unavailable ({mtp_err}); continuing without MTP")
                draft_model = None
                draft_tokens = 0

        max_history = max(draft_tokens, int(args.hybrid_draft_tokens))
        cache = build_cache(
            model,
            Cache,
            CacheLayer_fp16,
            CacheLayer_quant,
            ctx_size=ctx_size,
            mode=args.cache_mode,
            max_batch=max_batch,
            max_history=max_history,
        )

        if draft_model is not None:
            draft_cache = build_cache(
                draft_model,
                Cache,
                CacheLayer_fp16,
                CacheLayer_quant,
                ctx_size=ctx_size,
                mode="FP16",
                max_batch=max_batch,
                max_history=max_history,
            )
            if not draft_model.caps.get("load_with_target"):
                log("Loading MTP draft model...")
                draft_model.load(reserve_per_device=reserve_gib)

        log("Loading main ExLlamaV3 model...")
        model.load(
            reserve_per_device=reserve_gib,
            max_chunk_size=chunk_size,
            max_batch_size=max_batch,
            draft_model=draft_model,
        )

        if args.warmup:
            try:
                t_w = time.perf_counter()
                max_q_len = max(8, max_history + 1)
                failures = model.warmup(
                    cache=cache,
                    max_chunk_size=chunk_size,
                    max_batch_size=max_batch,
                    max_q_len=max_q_len,
                    progressbar=False,
                    verbose=False,
                )
                log(
                    f"Warmup finished in {time.perf_counter() - t_w:.2f}s"
                    + (f" ({len(failures)} skipped)" if failures else "")
                )
            except Exception as w_err:
                log(f"Warmup skipped: {w_err}")

        gen_kwargs = dict(
            model=model,
            cache=cache,
            tokenizer=tokenizer,
            max_batch_size=max_batch,
            max_chunk_size=chunk_size,
            cpu_cache_size=max(0, int(args.cpu_cache_mb)) * 1024 * 1024,
            hybrid_draft_tokens=max(0, int(args.hybrid_draft_tokens)),
        )
        if draft_model is not None:
            gen_kwargs.update(
                draft_model=draft_model,
                draft_cache=draft_cache,
                num_draft_tokens=draft_tokens,
                dynamic_draft_tokens=True,
                draft_confidence=float(args.draft_confidence),
                sparse_draft_head=max(0, int(args.sparse_draft_head)),
            )

        gen = Generator(**gen_kwargs)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        model_id = os.path.basename(os.path.normpath(args.model_dir))
        log(
            f"Ready: {model_id} loaded in {time.perf_counter() - t_init:.2f}s "
            f"(MTP={'on' if draft_model else 'off'}, sparse_head={args.sparse_draft_head})"
        )
        if args.binary:
            bin_emit_ready(model_id)
        else:
            emit_json({"type": "ready", "model_id": model_id})
    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        if args.binary:
            bin_emit_error(0, f"ExLlamaV3 init failed: {e}")
        else:
            emit_json({"type": "error", "message": f"ExLlamaV3 init failed: {e}"})
        sys.exit(1)

    try:
        if args.binary:
            run_binary_loop(gen, Job, ComboSampler, args)
        else:
            run_ndjson_loop(gen, tokenizer, Job, ComboSampler, args)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            gen.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
