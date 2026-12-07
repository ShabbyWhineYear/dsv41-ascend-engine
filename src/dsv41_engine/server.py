"""Multi-Protocol Streaming API Server for DeepSeek-V4.1-Flash on Ascend 910B (PP=1/2/4/8) + Dynamic NUMA CPU + NVMe.

Supported Protocols (all sharing the Continuous Batching + PP=N Scheduler):
  - OpenAI Chat Completions : POST /v1/chat/completions, GET /v1/models
  - OpenAI Responses API    : POST /v1/responses, GET /v1/responses/{response_id}
  - Anthropic Messages API  : POST /v1/messages, POST /v1/messages/count_tokens
  - Google Gemini API       : POST /v1beta/models/{model}:generateContent | :streamGenerateContent | :countTokens
                              (plus /v1/models/{model}:... aliases & GET /v1beta/models)
  - Ops & Telemetry         : GET /health, GET /metrics, POST /admin/save_tier_plan
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import threading
import time
import uuid
from typing import Any, Iterator, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoTokenizer

from .core import Dsv41Config
from .model import DeepSeekV41HybridModel
from .protocols import (
    CanonicalRequest,
    IncrementalStreamSplitter,
    ParsedCompletion,
    ResponsesHistoryStore,
    anthropic_to_canonical,
    build_openai_response_obj,
    format_anthropic_response,
    format_gemini_response,
    format_openai_chat_response,
    gemini_to_canonical,
    normalize_tools_for_encoding,
    openai_chat_to_canonical,
    openai_responses_to_canonical,
)


app = FastAPI(title="DeepSeek-V4.1-Flash Multi-Protocol Hybrid Engine (OpenAI Chat + Responses + Anthropic + Gemini)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ENGINE: Optional[DeepSeekV41HybridModel] = None
TOKENIZER: Any = None
ENCODE_MESSAGES: Any = None
PARSE_COMPLETION: Any = None
SERVED_MODEL_NAME = "DeepSeek-V4.1-Flash"
GEN_LOCK = threading.Lock()
RESPONSES_STORE = ResponsesHistoryStore(max_items=256)


# ============================================================================
# Shared Prompt Encoding & Unified Canonical Token Stream Runner
# ============================================================================

def _encode_canonical(creq: CanonicalRequest) -> list[int]:
    msgs = normalize_tools_for_encoding(creq.messages, creq.tools)
    if ENCODE_MESSAGES is not None:
        kwargs: dict[str, Any] = {"thinking_mode": creq.thinking_mode}
        if creq.reasoning_effort is not None and creq.thinking_mode == "thinking":
            kwargs["reasoning_effort"] = creq.reasoning_effort
        prompt_str = ENCODE_MESSAGES(msgs, **kwargs)
        return TOKENIZER.encode(prompt_str, add_special_tokens=False)
    return TOKENIZER.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)


def _iter_raw_engine_events(creq: CanonicalRequest, prompt_ids: list[int], eos_id: int) -> Iterator[tuple[dict[str, Any], Optional[threading.Event]]]:
    if ENGINE.scheduler is not None:
        out_q, cancel_ev = ENGINE.scheduler.submit(
            prompt_ids,
            max_new_tokens=creq.max_tokens,
            temperature=creq.temperature,
            top_p=creq.top_p,
            eos_id=eos_id,
            use_dspark=creq.use_dspark,
        )
        try:
            while True:
                ev = out_q.get()
                if ev is None:
                    break
                if "error" in ev:
                    raise RuntimeError(ev["error"])
                yield ev, cancel_ev
        finally:
            cancel_ev.set()
    else:
        with GEN_LOCK:
            for ev in ENGINE.generate_stream(
                prompt_ids,
                max_new_tokens=creq.max_tokens,
                temperature=creq.temperature,
                top_p=creq.top_p,
                eos_id=eos_id,
                use_dspark=creq.use_dspark,
            ):
                yield ev, None


def _run_canonical_stream(creq: CanonicalRequest, prompt_ids: list[int]) -> Iterator[dict[str, Any]]:
    """Shared streaming driver across all 4 protocols:
    Yields:
      - {"type": "prefill", "prompt_tokens": int, "cached_prefix_tokens": int, "kv_cache_source": str, "prefill_ms": float}
      - {"type": "reasoning", "text": str}
      - {"type": "content", "text": str}
      - {"type": "done", "result": ParsedCompletion}
    """
    eos_id = TOKENIZER.eos_token_id if TOKENIZER.eos_token_id is not None else 1
    eos_str = TOKENIZER.eos_token or "<｜end▁of▁sentence｜>"
    splitter = IncrementalStreamSplitter(creq.thinking_mode, creq.stop_sequences)

    acc_ids: list[int] = []
    prev_text = ""
    prefill_ms = 0.0
    cached_prefix = 0
    kv_source = "miss"
    t_dec = 0.0
    avg_acc = 1.0
    hit_eos = False
    reasoning_toks = 0

    for ev, cancel_ev in _iter_raw_engine_events(creq, prompt_ids, eos_id):
        if ev["phase"] == "prefill":
            prefill_ms = ev["prefill_ms"]
            cached_prefix = ev.get("cached_prefix_tokens", 0)
            kv_source = ev.get("kv_cache_source", "miss")
            yield {
                "type": "prefill",
                "prompt_tokens": len(prompt_ids),
                "cached_prefix_tokens": cached_prefix,
                "kv_cache_source": kv_source,
                "prefill_ms": prefill_ms,
            }
        else:
            t_dec = ev.get("decode_tps", t_dec)
            avg_acc = ev.get("avg_accept", avg_acc)

        if ev["token_id"] == eos_id:
            hit_eos = True
            break

        acc_ids.append(ev["token_id"])
        if splitter.state == "thinking":
            reasoning_toks += 1
        cur_text = TOKENIZER.decode(acc_ids, skip_special_tokens=False)
        delta = cur_text[len(prev_text):]
        prev_text = cur_text

        if delta:
            for kind, chunk in splitter.feed(delta):
                yield {"type": kind, "text": chunk}
            if splitter.stopped:
                if cancel_ev is not None:
                    cancel_ev.set()
                break

    tail_events, tool_calls = splitter.finish(parse_fn=PARSE_COMPLETION, eos_str=eos_str)
    for kind, chunk in tail_events:
        yield {"type": kind, "text": chunk}

    if tool_calls:
        finish_reason = "tool_calls"
    elif splitter.matched_stop is not None:
        finish_reason = "stop_sequence"
    elif hit_eos or len(acc_ids) < creq.max_tokens:
        finish_reason = "stop"
    else:
        finish_reason = "length"

    res = ParsedCompletion(
        content=splitter.content_full,
        reasoning_content=splitter.reasoning_full,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        matched_stop=splitter.matched_stop,
        prompt_tokens=len(prompt_ids),
        completion_tokens=len(acc_ids),
        reasoning_tokens=reasoning_toks,
        cached_prefix_tokens=cached_prefix,
        kv_cache_source=kv_source,
        prefill_ms=prefill_ms,
        decode_tps=t_dec,
        avg_accept=avg_acc,
    )
    yield {"type": "done", "result": res}


def _collect_canonical(creq: CanonicalRequest, prompt_ids: list[int]) -> ParsedCompletion:
    result: Optional[ParsedCompletion] = None
    for ev in _run_canonical_stream(creq, prompt_ids):
        if ev["type"] == "done":
            result = ev["result"]
    assert result is not None
    return result


def _validate_and_encode(creq: CanonicalRequest) -> list[int]:
    if ENGINE is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    prompt_ids = _encode_canonical(creq)
    if len(prompt_ids) >= ENGINE.cfg.max_seq_len:
        raise HTTPException(
            status_code=400,
            detail=f"Prompt length {len(prompt_ids)} exceeds max_seq_len={ENGINE.cfg.max_seq_len}",
        )
    return prompt_ids


# ============================================================================
# Health, Metrics & Admin Endpoints
# ============================================================================

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": SERVED_MODEL_NAME,
        "num_npus": ENGINE.num_npus if ENGINE else 0,
        "engram_ready": ENGINE.engram_ready if ENGINE else False,
        "protocols": ["openai-chat", "openai-responses", "anthropic-messages", "google-gemini"],
    }


@app.post("/admin/save_tier_plan")
def admin_save_tier_plan(path: str = "./data/tier_plan.json"):
    if ENGINE is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    if ENGINE.scheduler is not None:
        plan = ENGINE.scheduler.run_exclusive(lambda: ENGINE.save_tier_plan(path))
    else:
        with GEN_LOCK:
            plan = ENGINE.save_tier_plan(path)
    return {"status": "saved", "path": path, "layers": len(plan)}


@app.get("/metrics")
def metrics():
    if ENGINE is None:
        return {"status": "loading"}
    l1_h = sum(c.hits for c in ENGINE.l1_caches)
    l1_m = sum(c.misses for c in ENGINE.l1_caches)
    hbm_per_npu = [round(torch.npu.memory_allocated(d) / 1024**3, 3) for d in ENGINE.devices]
    out = {
        "model": SERVED_MODEL_NAME,
        "num_npus": ENGINE.num_npus,
        "hbm_gib_per_npu": hbm_per_npu,
        "cpu_topology": ENGINE.topology_info,
        "l1_hot_experts": sum(len(c.entries) for c in ENGINE.l1_caches),
        "l1_warm_experts": sum(len(c.warm_entries) for c in ENGINE.l1_caches),
        "l1_experts_loaded": sum(c.total_experts() for c in ENGINE.l1_caches),
        "l1_lru_promotions": sum(c.promotions for c in ENGINE.l1_caches),
        "l2_experts_loaded": len(ENGINE.cpu_eng.ram_map),
        "l3_experts_nvme": len(ENGINE.cpu_eng.cold_map),
        "l1_hit_rate_pct": round(100.0 * l1_h / max(l1_h + l1_m, 1), 2),
        "l1_hits": l1_h,
        "l1_misses": l1_m,
        "l3_cold_ring_hits": ENGINE.cpu_eng.cold_hits,
        "l3_cold_nvme_fetches": ENGINE.cpu_eng.cold_misses,
        "decode_nvme_pf_launched": ENGINE.cpu_eng.decode_pf_launched,
        "decode_nvme_pf_hits": ENGINE.cpu_eng.decode_pf_hits,
        "decoder_replay_mode": ENGINE.decoder_replay_mode,
        "prompt_skip_enabled": ENGINE.enable_prompt_skip,
        "route_prior": ENGINE.route_prior,
        "route_tail_skip": ENGINE.route_tail_skip,
        "aes_cold_threshold": ENGINE.aes_cold_threshold,
        "aes_substitutions": sum(b.ffn.aes_substitutions for b in ENGINE.layers),
        "draft_policy_calls": ENGINE.draft_policy.calls,
        "draft_policy_ema_ms": {k: round(v, 1) for k, v in ENGINE.draft_policy.ema_ms.items()},
        "kv_store_sessions": len(ENGINE.kv_store._index),
        "kv_store_disk_hits": ENGINE.kv_store.disk_hits,
        "kv_store_disk_saves": ENGINE.kv_store.disk_saves,
        "engram_ready": ENGINE.engram_ready,
        "dspark_enabled": ENGINE.enable_dspark,
        "max_seq_len": ENGINE.cfg.max_seq_len,
        "max_batch_slots": ENGINE.cfg.max_batch_slots,
    }
    if ENGINE.scheduler is not None:
        out["scheduler"] = ENGINE.scheduler.stats()
    return out


# ============================================================================
# Protocol 1: OpenAI Chat Completions (/v1/models, /v1/chat/completions)
# ============================================================================

@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{
            "id": SERVED_MODEL_NAME,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "deepseek-ai",
        }],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    creq = openai_chat_to_canonical(body, SERVED_MODEL_NAME)
    prompt_ids = _validate_and_encode(creq)
    req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
    created = int(time.time())

    if not creq.stream:
        res = _collect_canonical(creq, prompt_ids)
        return JSONResponse(format_openai_chat_response(req_id, created, creq.model, res))

    def sse_gen():
        first_chunk = {
            "id": req_id, "object": "chat.completion.chunk", "created": created, "model": creq.model,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"
        final_res: Optional[ParsedCompletion] = None
        for ev in _run_canonical_stream(creq, prompt_ids):
            et = ev["type"]
            if et == "reasoning":
                chunk = {
                    "id": req_id, "object": "chat.completion.chunk", "created": created, "model": creq.model,
                    "choices": [{"index": 0, "delta": {"reasoning_content": ev["text"]}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            elif et == "content":
                chunk = {
                    "id": req_id, "object": "chat.completion.chunk", "created": created, "model": creq.model,
                    "choices": [{"index": 0, "delta": {"content": ev["text"]}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            elif et == "done":
                final_res = ev["result"]
                if final_res.tool_calls:
                    tc_deltas = []
                    for idx, tc in enumerate(final_res.tool_calls):
                        tc_deltas.append({
                            "index": idx,
                            "id": tc["id"],
                            "type": "function",
                            "function": tc["function"],
                        })
                    tc_chunk = {
                        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": creq.model,
                        "choices": [{"index": 0, "delta": {"tool_calls": tc_deltas}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(tc_chunk, ensure_ascii=False)}\n\n"

        fin = "stop"
        if final_res is not None:
            fin = "tool_calls" if final_res.tool_calls else ("length" if final_res.finish_reason == "length" else "stop")
        done_chunk = {
            "id": req_id, "object": "chat.completion.chunk", "created": created, "model": creq.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": fin}],
        }
        yield f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\n"
        if creq.include_usage_stream and final_res is not None:
            u_chunk = {
                "id": req_id, "object": "chat.completion.chunk", "created": created, "model": creq.model,
                "choices": [],
                "usage": {
                    "prompt_tokens": final_res.prompt_tokens,
                    "completion_tokens": final_res.completion_tokens,
                    "total_tokens": final_res.prompt_tokens + final_res.completion_tokens,
                },
            }
            yield f"data: {json.dumps(u_chunk, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse_gen(), media_type="text/event-stream")


# ============================================================================
# Protocol 2: OpenAI Responses API (POST /v1/responses, GET /v1/responses/{id})
# ============================================================================

@app.get("/v1/responses/{response_id}")
def get_response(response_id: str):
    rec = RESPONSES_STORE.get(response_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Response '{response_id}' not found")
    return JSONResponse(rec["response"])


@app.post("/v1/responses")
async def create_response(request: Request):
    body = await request.json()
    creq, base_msgs = openai_responses_to_canonical(body, SERVED_MODEL_NAME, RESPONSES_STORE)
    prompt_ids = _validate_and_encode(creq)
    resp_id = f"resp_{uuid.uuid4().hex[:20]}"
    created = int(time.time())

    def _save_history(resp_obj: dict[str, Any], res: ParsedCompletion):
        if not creq.store:
            return
        hist = copy.deepcopy(base_msgs)
        amsg: dict[str, Any] = {"role": "assistant", "content": res.content}
        if res.reasoning_content:
            amsg["reasoning_content"] = res.reasoning_content
        if res.tool_calls:
            amsg["tool_calls"] = res.tool_calls
        hist.append(amsg)
        RESPONSES_STORE.put(resp_id, resp_obj, hist)

    if not creq.stream:
        res = _collect_canonical(creq, prompt_ids)
        status = "incomplete" if res.finish_reason == "length" else "completed"
        resp_obj = build_openai_response_obj(resp_id, created, creq.model, res, status=status)
        _save_history(resp_obj, res)
        return JSONResponse(resp_obj)

    def sse_gen():
        seq = 0

        def _ev(etype: str, payload: dict[str, Any]) -> str:
            nonlocal seq
            data = {"type": etype, "sequence_number": seq, **payload}
            seq += 1
            return f"event: {etype}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        base_resp = {
            "id": resp_id, "object": "response", "created_at": created,
            "status": "in_progress", "error": None, "incomplete_details": None,
            "model": creq.model, "output": [], "output_text": "",
        }
        yield _ev("response.created", {"response": {**base_resp, "status": "in_progress"}})
        yield _ev("response.in_progress", {"response": base_resp})

        out_idx = 0
        rs_open = False
        rs_id = f"rs_{uuid.uuid4().hex[:16]}"
        rs_out_idx = -1
        rs_text = ""

        msg_open = False
        msg_id = f"msg_{uuid.uuid4().hex[:16]}"
        msg_out_idx = -1
        msg_text = ""

        def _close_reasoning():
            nonlocal rs_open
            if rs_open:
                yield _ev("response.reasoning_summary_text.done", {"item_id": rs_id, "output_index": rs_out_idx, "summary_index": 0, "text": rs_text})
                yield _ev("response.reasoning_summary_part.done", {"item_id": rs_id, "output_index": rs_out_idx, "summary_index": 0, "part": {"type": "summary_text", "text": rs_text}})
                yield _ev("response.output_item.done", {"output_index": rs_out_idx, "item": {"id": rs_id, "type": "reasoning", "status": "completed", "summary": [{"type": "summary_text", "text": rs_text}]}})
                rs_open = False

        def _close_message():
            nonlocal msg_open
            if msg_open:
                yield _ev("response.output_text.done", {"item_id": msg_id, "output_index": msg_out_idx, "content_index": 0, "text": msg_text})
                yield _ev("response.content_part.done", {"item_id": msg_id, "output_index": msg_out_idx, "content_index": 0, "part": {"type": "output_text", "text": msg_text, "annotations": []}})
                yield _ev("response.output_item.done", {"output_index": msg_out_idx, "item": {"id": msg_id, "type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": msg_text, "annotations": []}]}})
                msg_open = False

        final_res: Optional[ParsedCompletion] = None
        for ev in _run_canonical_stream(creq, prompt_ids):
            et = ev["type"]
            if et == "reasoning":
                if not rs_open:
                    rs_out_idx = out_idx
                    out_idx += 1
                    rs_open = True
                    yield _ev("response.output_item.added", {"output_index": rs_out_idx, "item": {"id": rs_id, "type": "reasoning", "status": "in_progress", "summary": []}})
                    yield _ev("response.reasoning_summary_part.added", {"item_id": rs_id, "output_index": rs_out_idx, "summary_index": 0, "part": {"type": "summary_text", "text": ""}})
                rs_text += ev["text"]
                yield _ev("response.reasoning_summary_text.delta", {"item_id": rs_id, "output_index": rs_out_idx, "summary_index": 0, "delta": ev["text"]})
            elif et == "content":
                yield from _close_reasoning()
                if not msg_open:
                    msg_out_idx = out_idx
                    out_idx += 1
                    msg_open = True
                    yield _ev("response.output_item.added", {"output_index": msg_out_idx, "item": {"id": msg_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}})
                    yield _ev("response.content_part.added", {"item_id": msg_id, "output_index": msg_out_idx, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}})
                msg_text += ev["text"]
                yield _ev("response.output_text.delta", {"item_id": msg_id, "output_index": msg_out_idx, "content_index": 0, "delta": ev["text"]})
            elif et == "done":
                final_res = ev["result"]
                yield from _close_reasoning()
                yield from _close_message()
                for tc in final_res.tool_calls:
                    fn = tc.get("function") or {}
                    fc_id = f"fc_{uuid.uuid4().hex[:16]}"
                    call_id = tc.get("id") or f"call_{uuid.uuid4().hex[:16]}"
                    fc_idx = out_idx
                    out_idx += 1
                    args_str = fn.get("arguments", "{}")
                    yield _ev("response.output_item.added", {"output_index": fc_idx, "item": {"id": fc_id, "type": "function_call", "status": "in_progress", "call_id": call_id, "name": fn.get("name", ""), "arguments": ""}})
                    yield _ev("response.function_call_arguments.delta", {"item_id": fc_id, "output_index": fc_idx, "delta": args_str})
                    yield _ev("response.function_call_arguments.done", {"item_id": fc_id, "output_index": fc_idx, "arguments": args_str})
                    yield _ev("response.output_item.done", {"output_index": fc_idx, "item": {"id": fc_id, "type": "function_call", "status": "completed", "call_id": call_id, "name": fn.get("name", ""), "arguments": args_str}})

        if final_res is not None:
            status = "incomplete" if final_res.finish_reason == "length" else "completed"
            final_obj = build_openai_response_obj(resp_id, created, creq.model, final_res, status=status)
            _save_history(final_obj, final_res)
            end_ev = "response.incomplete" if status == "incomplete" else "response.completed"
            yield _ev(end_ev, {"response": final_obj})

    return StreamingResponse(sse_gen(), media_type="text/event-stream")


# ============================================================================
# Protocol 3: Anthropic Messages API (POST /v1/messages, /v1/messages/count_tokens)
# ============================================================================

@app.post("/v1/messages/count_tokens")
async def anthropic_count_tokens(request: Request):
    body = await request.json()
    creq = anthropic_to_canonical(body, SERVED_MODEL_NAME)
    prompt_ids = _validate_and_encode(creq)
    return JSONResponse({"input_tokens": len(prompt_ids)})


@app.post("/v1/messages")
async def anthropic_messages(request: Request):
    body = await request.json()
    creq = anthropic_to_canonical(body, SERVED_MODEL_NAME)
    prompt_ids = _validate_and_encode(creq)
    msg_id = f"msg_{uuid.uuid4().hex[:20]}"

    if not creq.stream:
        res = _collect_canonical(creq, prompt_ids)
        return JSONResponse(format_anthropic_response(msg_id, creq.model, res))

    def sse_gen():
        def _ev(etype: str, payload: dict[str, Any]) -> str:
            return f"event: {etype}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        started = False
        blk_idx = 0
        cur_kind: Optional[str] = None  # "thinking" | "text"

        def _ensure_started(cached_toks: int = 0):
            nonlocal started
            if not started:
                started = True
                yield _ev("message_start", {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": creq.model,
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": len(prompt_ids),
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": cached_toks,
                            "output_tokens": 1,
                        },
                    },
                })

        def _close_block():
            nonlocal cur_kind, blk_idx
            if cur_kind == "thinking":
                yield _ev("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "signature_delta", "signature": "dsv41"}})
                yield _ev("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                blk_idx += 1
                cur_kind = None
            elif cur_kind == "text":
                yield _ev("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                blk_idx += 1
                cur_kind = None

        final_res: Optional[ParsedCompletion] = None
        for ev in _run_canonical_stream(creq, prompt_ids):
            et = ev["type"]
            if et == "prefill":
                yield from _ensure_started(ev.get("cached_prefix_tokens", 0))
            elif et == "reasoning":
                yield from _ensure_started()
                if cur_kind != "thinking":
                    yield from _close_block()
                    cur_kind = "thinking"
                    yield _ev("content_block_start", {"type": "content_block_start", "index": blk_idx, "content_block": {"type": "thinking", "thinking": ""}})
                yield _ev("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": ev["text"]}})
            elif et == "content":
                yield from _ensure_started()
                if cur_kind != "text":
                    yield from _close_block()
                    cur_kind = "text"
                    yield _ev("content_block_start", {"type": "content_block_start", "index": blk_idx, "content_block": {"type": "text", "text": ""}})
                yield _ev("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": ev["text"]}})
            elif et == "done":
                yield from _ensure_started()
                final_res = ev["result"]
                yield from _close_block()
                for tc in final_res.tool_calls:
                    fn = tc.get("function") or {}
                    tu_id = tc.get("id") or f"toolu_{uuid.uuid4().hex[:16]}"
                    yield _ev("content_block_start", {"type": "content_block_start", "index": blk_idx, "content_block": {"type": "tool_use", "id": tu_id, "name": fn.get("name", ""), "input": {}}})
                    yield _ev("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "input_json_delta", "partial_json": fn.get("arguments", "{}")}})
                    yield _ev("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                    blk_idx += 1

        stop_reason = "end_turn"
        stop_seq = None
        out_toks = 0
        if final_res is not None:
            out_toks = final_res.completion_tokens
            stop_seq = final_res.matched_stop
            if final_res.tool_calls:
                stop_reason = "tool_use"
            elif final_res.finish_reason == "stop_sequence":
                stop_reason = "stop_sequence"
            elif final_res.finish_reason == "length":
                stop_reason = "max_tokens"
        yield _ev("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": stop_seq},
            "usage": {"output_tokens": out_toks},
        })
        yield _ev("message_stop", {"type": "message_stop"})

    return StreamingResponse(sse_gen(), media_type="text/event-stream")


# ============================================================================
# Protocol 4: Google Gemini API (/v1beta/models/... & /v1/models/...)
# ============================================================================

@app.get("/v1beta/models")
def gemini_list_models():
    return {
        "models": [{
            "name": f"models/{SERVED_MODEL_NAME}",
            "version": "4.1",
            "displayName": SERVED_MODEL_NAME,
            "description": "DeepSeek-V4.1-Flash (763B) Heterogeneous Hybrid Engine on Ascend 910B",
            "inputTokenLimit": ENGINE.cfg.max_seq_len if ENGINE else 131072,
            "outputTokenLimit": 32768,
            "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"],
        }]
    }


async def _handle_gemini_model_action(model_action: str, request: Request):
    if ":" not in model_action:
        # Handle GET/info fallback if someone hits /v1beta/models/{model}
        raise HTTPException(status_code=404, detail=f"Expected ':generateContent', ':streamGenerateContent', or ':countTokens' in '{model_action}'")
    model_name, action = model_action.rsplit(":", 1)
    model_name = model_name.split("/")[-1] or SERVED_MODEL_NAME
    body = await request.json()

    if action == "countTokens":
        creq = gemini_to_canonical(body, model_name, stream=False)
        prompt_ids = _validate_and_encode(creq)
        return JSONResponse({"totalTokens": len(prompt_ids)})

    if action not in ("generateContent", "streamGenerateContent"):
        raise HTTPException(status_code=404, detail=f"Unsupported Gemini action ':{action}'")

    is_stream = (action == "streamGenerateContent")
    creq = gemini_to_canonical(body, model_name, stream=is_stream)
    prompt_ids = _validate_and_encode(creq)
    resp_id = f"gem_{uuid.uuid4().hex[:16]}"

    if not is_stream:
        res = _collect_canonical(creq, prompt_ids)
        return JSONResponse(format_gemini_response(resp_id, model_name, res, include_thoughts=creq.include_thoughts))

    alt = (request.query_params.get("alt") or "").lower()
    use_sse = (alt == "sse")

    def _chunk_objs() -> Iterator[dict[str, Any]]:
        final_res: Optional[ParsedCompletion] = None
        for ev in _run_canonical_stream(creq, prompt_ids):
            et = ev["type"]
            if et == "reasoning" and creq.include_thoughts:
                yield {
                    "candidates": [{"content": {"role": "model", "parts": [{"text": ev["text"], "thought": True}]}, "index": 0}],
                    "modelVersion": model_name,
                    "responseId": resp_id,
                }
            elif et == "content":
                yield {
                    "candidates": [{"content": {"role": "model", "parts": [{"text": ev["text"]}]}, "index": 0}],
                    "modelVersion": model_name,
                    "responseId": resp_id,
                }
            elif et == "done":
                final_res = ev["result"]
                parts: list[dict[str, Any]] = []
                for tc in final_res.tool_calls:
                    fn = tc.get("function") or {}
                    try:
                        args_d = json.loads(fn.get("arguments", "{}"))
                    except Exception:
                        args_d = {}
                    parts.append({"functionCall": {"name": fn.get("name", ""), "args": args_d}})
                fin = "MAX_TOKENS" if final_res.finish_reason == "length" else "STOP"
                usage: dict[str, Any] = {
                    "promptTokenCount": final_res.prompt_tokens,
                    "candidatesTokenCount": final_res.completion_tokens,
                    "totalTokenCount": final_res.prompt_tokens + final_res.completion_tokens,
                }
                if final_res.cached_prefix_tokens > 0:
                    usage["cachedContentTokenCount"] = final_res.cached_prefix_tokens
                if final_res.reasoning_tokens > 0:
                    usage["thoughtsTokenCount"] = final_res.reasoning_tokens
                cand: dict[str, Any] = {"finishReason": fin, "index": 0}
                if parts:
                    cand["content"] = {"role": "model", "parts": parts}
                else:
                    cand["content"] = {"role": "model", "parts": [{"text": ""}]}
                yield {
                    "candidates": [cand],
                    "usageMetadata": usage,
                    "modelVersion": model_name,
                    "responseId": resp_id,
                }

    if use_sse:
        def sse_gen():
            for obj in _chunk_objs():
                yield f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"
        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    def json_array_gen():
        yield "[\n"
        first = True
        for obj in _chunk_objs():
            if not first:
                yield ",\n"
            first = False
            yield json.dumps(obj, ensure_ascii=False)
        yield "\n]"
    return StreamingResponse(json_array_gen(), media_type="application/json")


@app.post("/v1beta/models/{model_action:path}")
async def gemini_v1beta_action(model_action: str, request: Request):
    return await _handle_gemini_model_action(model_action, request)


@app.post("/v1/models/{model_action:path}")
async def gemini_v1_action(model_action: str, request: Request):
    return await _handle_gemini_model_action(model_action, request)


# ============================================================================
# CLI Entrypoint
# ============================================================================

def main():
    global ENGINE, TOKENIZER, ENCODE_MESSAGES, PARSE_COMPLETION, SERVED_MODEL_NAME
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash Ascend 910B Multi-Protocol Inference Server")
    ap.add_argument("--model-dir", required=True, help="Path to unmodified official deepseek-ai/DeepSeek-V4.1-Flash weights")
    ap.add_argument("--served-model-name", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8009)
    ap.add_argument("--num-npus", type=int, default=0, help="0=auto-detect visible Ascend NPUs (supports 1 / 2 / 4 / 8)")
    ap.add_argument("--reserve-cores-per-node", type=int, default=0, help="CPU cores/NUMA node left free for co-located workloads")
    ap.add_argument("--max-cpn", type=int, default=16, help="Max CPU worker threads per logical NUMA strip (1..16)")
    ap.add_argument("--max-seq-len", type=int, default=131072)
    ap.add_argument("--max-batch-slots", type=int, default=5, help="Concurrent live HBM user slots (2-5 enables Continuous Batching)")
    ap.add_argument("--l1-per-layer", type=int, default=0, help="0=auto-plan safely from each NPU's real HBM capacity")
    ap.add_argument("--l1-lru-per-layer", type=int, default=-1, help="-1=auto-plan evictable RHAC W8A16 copies/layer per card")
    ap.add_argument("--l1-lru-last-card", type=int, default=-1, help="Optional override for last card's evictable L1 LRU copies/layer")
    ap.add_argument("--dspark-l1-hot", type=int, default=-1, help="-1=auto-plan DSpark W8A16 experts/MTP layer on last card")
    ap.add_argument("--z8-per-layer", type=int, default=0, help="0=auto-plan safely from /sys NUMA meminfo")
    ap.add_argument("--z4-per-layer", type=int, default=0, help="0=auto-plan across richest NUMA nodes")
    ap.add_argument("--z2-per-layer", type=int, default=0, help="0=auto-plan across top-2 richest NUMA nodes")
    ap.add_argument("--ring-slots", type=int, default=0, help="0=auto-plan dynamic NVMe O_DIRECT ring")
    ap.add_argument("--tier-plan", default="./data/tier_plan.json")
    ap.add_argument("--dspark-tier-plan", default="./data/tier_plan_dspark.json")
    ap.add_argument("--cold-store", default="./data/cold_experts.bin")
    ap.add_argument("--so-path", default=None, help="Optional path to libdsv41_mxfp4.so (auto-detected if omitted)")
    ap.add_argument("--no-dspark", action="store_true")
    ap.add_argument("--no-engram", action="store_true")
    ap.add_argument("--no-prompt-skip", action="store_true")
    ap.add_argument("--decoder-replay-mode", choices=["bounded", "exact", "none"], default="bounded",
                    help="bounded=DeepSeek V4.1 official 128-tok SWA replay; exact=2541->128; none=full 40L")
    ap.add_argument("--kv-cache-dir", default="./data/kv_sessions",
                    help="NVMe persistent multi-session exact prefix KV cache directory (empty to disable)")
    ap.add_argument("--kv-cache-max-gib", type=float, default=16.0, help="Max GiB for persistent multi-session KV cache")
    ap.add_argument("--no-adaptive-draft", action="store_true")
    ap.add_argument("--prefill-tail-prune", type=int, default=0, help="0=100%% lossless; >0 drops tail cold experts with <=N tokens during prefill (keeps >=4/tok)")
    ap.add_argument("--route-prior", type=float, default=0.0, help="0.0=100%% lossless; optional L1-resident routing prior during decode")
    ap.add_argument("--route-tail-skip", type=int, default=0, help="0=100%% lossless; optional skip non-L1 decode misses at rank>=K")
    ap.add_argument("--aes-cold-threshold", type=float, default=0.0, help="0.0=100%% lossless; optional MoE-CORE §3.5 cold-NVMe score-boundary substitution δ")
    args = ap.parse_args()

    enc_dir = os.path.join(args.model_dir, "encoding")
    if os.path.isdir(enc_dir) and enc_dir not in sys.path:
        sys.path.insert(0, enc_dir)
        try:
            from encoding import encode_messages, parse_message_from_completion_text
            ENCODE_MESSAGES = encode_messages
            PARSE_COMPLETION = parse_message_from_completion_text
            print("[SERVER] Loaded official DeepSeek-V4.1 encoding/encoding.py", flush=True)
        except Exception as e:
            print(f"[SERVER] Warning: could not import encoding.py ({e}), falling back to tokenizer chat_template", flush=True)

    SERVED_MODEL_NAME = args.served_model_name
    TOKENIZER = AutoTokenizer.from_pretrained(args.model_dir)
    cfg = Dsv41Config(max_seq_len=args.max_seq_len, max_batch_slots=args.max_batch_slots)
    ENGINE = DeepSeekV41HybridModel(
        model_dir=args.model_dir,
        cfg=cfg,
        so_path=args.so_path,
        cold_store_path=args.cold_store,
        tier_plan_path=args.tier_plan if os.path.exists(args.tier_plan) else None,
        dspark_tier_plan_path=args.dspark_tier_plan if os.path.exists(args.dspark_tier_plan) else None,
        num_npus=args.num_npus,
        reserve_cores_per_node=args.reserve_cores_per_node,
        max_cpn=args.max_cpn,
        l1_per_layer=args.l1_per_layer,
        l1_lru_per_layer=args.l1_lru_per_layer,
        l1_lru_last_card=args.l1_lru_last_card,
        dspark_l1_hot=args.dspark_l1_hot,
        z8_per_layer=args.z8_per_layer,
        z4_per_layer=args.z4_per_layer,
        z2_per_layer=args.z2_per_layer,
        ring_slots=args.ring_slots,
        enable_dspark=not args.no_dspark,
        enable_engram=not args.no_engram,
        use_aclgraph=True,
        prefill_tail_prune_max_cnt=args.prefill_tail_prune,
        enable_prompt_skip=not args.no_prompt_skip,
        decoder_replay_mode=args.decoder_replay_mode,
        route_prior=args.route_prior,
        route_tail_skip=args.route_tail_skip,
        aes_cold_threshold=args.aes_cold_threshold,
        enable_adaptive_draft=not args.no_adaptive_draft,
        kv_cache_dir=args.kv_cache_dir or None,
        kv_cache_max_gib=args.kv_cache_max_gib,
    )
    if args.max_batch_slots >= 2:
        ENGINE.start_scheduler()
        print(
            f"[SERVER] Multi-Protocol (OpenAI Chat + Responses + Anthropic + Gemini) + CB/PP={ENGINE.num_npus} ACTIVE (max_slots={args.max_batch_slots})!",
            flush=True,
        )
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        ENGINE.shutdown()


if __name__ == "__main__":
    main()
