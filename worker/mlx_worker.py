#!/usr/bin/env python3
"""
Minimal Apple Silicon (Metal / MLX) worker for tokwire.
Implements the exact same multiplexed binary u32 IPC protocol as exl3_worker.py
so the same Rust server binary runs identically on macOS (MLX) and Windows/Linux (ExLlamaV3).

Requirements on macOS:
    pip install mlx-lm

Features:
- Zero JSON / zero UTF-8 / zero tokenizer overhead in Python (Rust owns BPE + detokenizer + stop strings).
- Prefix KV prompt cache reuse across multi-turn agent requests.
- Seamless `thinking_budget` continuation (injects `close_think_ids` into the live KV cache without re-prefill).
- Instant per-request cancellation (`MSG_CANCEL`).
"""

import argparse
from array import array
import os
import queue
import struct
import sys
import threading
import time
import traceback

_RAW_STDOUT_BIN = sys.stdout.buffer
_RAW_STDIN_BIN = sys.stdin.buffer
sys.stdout = sys.stderr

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


def log(msg: str) -> None:
    sys.stderr.write(f"[mlx-worker] {msg}\n")
    sys.stderr.flush()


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


def common_prefix_len(a: list[int], b: list[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def main() -> None:
    parser = argparse.ArgumentParser(description="Direct Apple Silicon MLX worker for tokwire")
    parser.add_argument("--model-dir", required=True, help="Local path or HuggingFace MLX repo id")
    parser.add_argument("--kv-bits", type=int, default=0, help="Optional KV cache quantization bits (0=fp16, 4, 8)")
    parser.add_argument("--max-kv-size", type=int, default=0, help="Optional sliding KV cache cap (0=unlimited)")
    parser.add_argument("--binary", action="store_true", help="Binary IPC mode (always enabled)")
    args, _unknown = parser.parse_known_args()

    try:
        t_init = time.perf_counter()
        import mlx.core as mx
        from mlx_lm import load as mlx_load
        from mlx_lm.generate import generate_step
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        log(f"Loading MLX model from {args.model_dir}...")
        model, _tokenizer = mlx_load(args.model_dir)
        model_id = os.path.basename(os.path.normpath(args.model_dir))
        log(f"Ready: {model_id} loaded on Metal in {time.perf_counter() - t_init:.2f}s")
        bin_emit_ready(model_id)
    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        bin_emit_error(0, f"MLX init failed: {e}")
        sys.exit(1)

    cmd_queue: queue.Queue = queue.Queue()
    cancelled_ids: set[int] = set()
    cancel_lock = threading.Lock()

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
                    with cancel_lock:
                        cancelled_ids.add(req_id)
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
                            "max_tokens": max_tokens,
                            "thinking_budget": thinking_budget if (flags & FLAG_HAS_THINK_BUDGET) else None,
                            "think_end_id": None if think_end_id == 0xFFFFFFFF else think_end_id,
                            "seed": seed if (flags & FLAG_HAS_SEED) else None,
                            "starts_in_think": bool(flags & FLAG_STARTS_IN_THINK),
                            "temperature": temperature,
                            "top_p": top_p,
                            "top_k": top_k,
                            "min_p": min_p,
                            "rep_p": rep_p,
                            "input_ids": list(in_arr),
                            "stop_ids": set(st_arr),
                            "constrain_ids": list(cn_arr),
                        },
                    ))
                else:
                    cmd_queue.put(("fatal", 0, f"Unknown binary opcode: 0x{tag:02x}"))
                    return
        except Exception as exc:
            cmd_queue.put(("fatal", 0, str(exc)))

    threading.Thread(target=stdin_reader, daemon=True).start()

    # Reusable prefix KV cache across multi-turn agent calls
    cached_tokens: list[int] = []
    prompt_cache = None

    def is_cancelled(rid: int) -> bool:
        with cancel_lock:
            return rid in cancelled_ids

    while True:
        kind, req_id, payload = cmd_queue.get()
        if kind == "shutdown":
            break
        if kind == "fatal":
            bin_emit_error(0, str(payload))
            break
        if kind != "req":
            continue

        if is_cancelled(req_id):
            bin_emit_done(req_id, 0, len(payload["input_ids"]), 0, 0.0, 0.0)
            continue

        try:
            t0 = time.perf_counter()
            if payload["seed"] is not None:
                mx.random.seed(int(payload["seed"]) & 0xFFFFFFFF)

            full_ids: list[int] = payload["input_ids"]
            prompt_tokens = len(full_ids)
            stop_ids: set[int] = payload["stop_ids"]
            max_tokens: int = int(payload["max_tokens"])

            # Reuse longest matching KV prefix from previous turn when possible
            if prompt_cache is not None and cached_tokens:
                lcp = common_prefix_len(cached_tokens, full_ids)
                # Leave at least 1 token to run through prefill
                lcp = min(lcp, max(0, prompt_tokens - 1))
                to_trim = len(cached_tokens) - lcp
                if to_trim > 0:
                    try:
                        trimmed = trim_prompt_cache(prompt_cache, to_trim)
                        if trimmed != to_trim:
                            prompt_cache = None
                    except Exception:
                        prompt_cache = None
                if prompt_cache is not None:
                    cached_tokens = cached_tokens[:lcp]
                    suffix_ids = full_ids[lcp:]
                else:
                    cached_tokens = []
                    suffix_ids = full_ids
            else:
                suffix_ids = full_ids

            if prompt_cache is None:
                cache_kwargs = {}
                if args.max_kv_size > 0:
                    cache_kwargs["max_kv_size"] = args.max_kv_size
                prompt_cache = make_prompt_cache(model, **cache_kwargs)
                cached_tokens = []
                suffix_ids = full_ids

            sampler = make_sampler(
                temp=float(payload["temperature"]),
                top_p=float(payload["top_p"]),
                min_p=float(payload["min_p"]),
                top_k=int(payload["top_k"]),
            )
            logits_processors = None
            if payload["rep_p"] and abs(float(payload["rep_p"]) - 1.0) > 1e-4:
                logits_processors = make_logits_processors(repetition_penalty=float(payload["rep_p"]))

            step_kwargs = dict(
                sampler=sampler,
                logits_processors=logits_processors,
                prompt_cache=prompt_cache,
            )
            if args.kv_bits in (4, 8):
                step_kwargs["kv_bits"] = args.kv_bits

            t_first = None
            prompt_ms = 0.0
            completion_tokens = 0
            think_tokens = 0
            in_think = payload["starts_in_think"]
            think_end_id = payload["think_end_id"]
            thinking_budget = payload["thinking_budget"]
            constrain_ids = payload["constrain_ids"]
            finish_code = 0

            def run_pass(feed_ids: list[int], budget_cap: int, check_think_budget: bool) -> bool:
                """Returns True if stopped due to hitting thinking_budget (requesting continuation)."""
                nonlocal t_first, prompt_ms, completion_tokens, think_tokens, in_think, finish_code
                arr_in = mx.array(feed_ids, dtype=mx.uint32)
                cached_tokens.extend(feed_ids)
                for tok_val, _logprobs in generate_step(arr_in, model, max_tokens=budget_cap, **step_kwargs):
                    if is_cancelled(req_id):
                        return False
                    tok = int(tok_val)
                    if t_first is None:
                        t_first = time.perf_counter()
                        prompt_ms = (t_first - t0) * 1000.0
                        bin_emit_prompt(req_id, prompt_tokens, prompt_ms)
                    if tok in stop_ids:
                        finish_code = 0
                        return False
                    cached_tokens.append(tok)
                    completion_tokens += 1
                    bin_emit_tokens(req_id, [tok])

                    if in_think:
                        if think_end_id is not None and tok == think_end_id:
                            in_think = False
                        else:
                            think_tokens += 1
                            if (
                                check_think_budget
                                and thinking_budget is not None
                                and thinking_budget > 0
                                and think_tokens >= thinking_budget
                            ):
                                in_think = False
                                return True

                    if completion_tokens >= max_tokens:
                        finish_code = 1
                        return False
                if completion_tokens >= max_tokens:
                    finish_code = 1
                return False

            hit_budget = run_pass(suffix_ids, max_tokens, check_think_budget=True)
            if hit_budget and not is_cancelled(req_id) and completion_tokens < max_tokens and constrain_ids:
                # Seamless MLX continuation: emit `\n</think>\n\n` and continue directly on live KV cache!
                bin_emit_tokens(req_id, constrain_ids)
                completion_tokens += len(constrain_ids)
                remaining = max(0, max_tokens - completion_tokens)
                if remaining > 0:
                    run_pass(constrain_ids, remaining, check_think_budget=False)

            t_end = time.perf_counter()
            if t_first is None:
                prompt_ms = (t_end - t0) * 1000.0
                gen_ms = 0.0
            else:
                gen_ms = (t_end - t_first) * 1000.0

            bin_emit_done(req_id, finish_code, prompt_tokens, completion_tokens, prompt_ms, gen_ms)
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            prompt_cache = None
            cached_tokens = []
            bin_emit_error(req_id, str(e))
        finally:
            with cancel_lock:
                cancelled_ids.discard(req_id)


if __name__ == "__main__":
    main()
