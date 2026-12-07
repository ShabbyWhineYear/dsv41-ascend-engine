"""Unified Multi-Protocol Adapter for DeepSeek-V4.1-Flash Ascend Heterogeneous Engine.

Supports 4 industry-standard API protocols simultaneously over the same Continuous Batching + PP=N Engine:
  1. OpenAI Chat Completions : POST /v1/chat/completions  (streaming + non-streaming + thinking + native DSML tools)
  2. OpenAI Responses API    : POST /v1/responses, GET /v1/responses/{id}  (SSE events + previous_response_id + tools)
  3. Anthropic Messages API  : POST /v1/messages, POST /v1/messages/count_tokens  (Claude Code / SDK SSE + thinking + tools)
  4. Google Gemini API       : POST /v1beta/models/{model}:generateContent, :streamGenerateContent, :countTokens
                               (plus /v1/models/... aliases, ?alt=sse & raw JSON stream, thinkingConfig + functionCalls)
"""
from __future__ import annotations

import copy
import json
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional


THINK_END = "</think>"
DSML_START = "\n\n<｜DSML｜ calls"
DSML_START_ALT = "<｜DSML｜ calls"


# ============================================================================
# Unified Canonical Internal Request & Incremental Streaming Parser
# ============================================================================

@dataclass
class CanonicalRequest:
    messages: list[dict[str, Any]]
    tools: Optional[list[dict[str, Any]]] = None  # OpenAI function tool list
    max_tokens: int = 1024
    temperature: float = 0.0
    top_p: float = 0.95
    stop_sequences: list[str] = field(default_factory=list)
    stream: bool = False
    thinking_mode: str = "chat"           # "chat" | "thinking"
    reasoning_effort: Optional[Any] = None  # "low"|"high"|"max"|int 1..100
    include_thoughts: bool = True
    use_dspark: Optional[bool] = None
    model: str = "DeepSeek-V4.1-Flash"
    include_usage_stream: bool = False
    store: bool = True


@dataclass
class ParsedCompletion:
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"  # "stop" | "length" | "tool_calls" | "stop_sequence"
    matched_stop: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_prefix_tokens: int = 0
    kv_cache_source: str = "miss"
    prefill_ms: float = 0.0
    decode_tps: float = 0.0
    avg_accept: float = 1.0


def map_reasoning_effort(effort: Any) -> Optional[Any]:
    """Normalize OpenAI/Anthropic/Gemini effort levels to DeepSeek-V4.1's 'low'|'high'|'max'|int(1..100)."""
    if effort is None:
        return None
    if isinstance(effort, bool):
        return "high" if effort else None
    if isinstance(effort, int):
        return max(1, min(100, effort))
    s = str(effort).strip().lower()
    if s in ("low", "high", "max"):
        return s
    if s in ("minimal", "none", "off"):
        return 25
    if s in ("medium", "med", "default", "auto"):
        return 65
    try:
        return max(1, min(100, int(s)))
    except ValueError:
        return "high"


def budget_tokens_to_effort(budget_tokens: Optional[int]) -> Any:
    if budget_tokens is None or budget_tokens <= 0:
        return "high"
    if budget_tokens <= 2048:
        return "low"
    if budget_tokens <= 8192:
        return "high"
    return "max"


def normalize_tools_for_encoding(
    messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Attach OpenAI-format tools onto messages[0] (creating a leading system message if needed) for DeepSeek encoding.py."""
    msgs = copy.deepcopy(messages)
    if not msgs:
        msgs = [{"role": "user", "content": ""}]
    # Map OpenAI "developer" role -> "system"
    for m in msgs:
        if m.get("role") == "developer":
            m["role"] = "system"
    if tools:
        if msgs[0].get("role") == "system":
            msgs[0]["tools"] = tools
        else:
            msgs.insert(0, {"role": "system", "content": "", "tools": tools})
    return msgs


def _safe_json_loads(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            v = json.loads(raw)
            return v if isinstance(v, dict) else {"value": v}
        except Exception:
            return {"raw": raw}
    return {}


def _ensure_tool_call_ids(tool_calls: list[dict[str, Any]], prefix: str = "call_") -> list[dict[str, Any]]:
    out = []
    for idx, tc in enumerate(tool_calls):
        item = copy.deepcopy(tc)
        if not item.get("id"):
            item["id"] = f"{prefix}{uuid.uuid4().hex[:16]}"
        if "type" not in item:
            item["type"] = "function"
        fn = item.get("function") or {}
        if not isinstance(fn.get("arguments"), str):
            fn["arguments"] = json.dumps(fn.get("arguments", {}), ensure_ascii=False)
        item["function"] = fn
        out.append(item)
    return out


def parse_full_completion(
    raw_text: str,
    thinking_mode: str,
    parse_fn: Optional[Callable] = None,
    eos_str: str = "<｜end▁of▁sentence｜>",
) -> tuple[str, str, list[dict[str, Any]]]:
    """Parse raw DeepSeek-V4.1 completion text into (reasoning_content, content, openai_tool_calls)."""
    if parse_fn is not None:
        try:
            parsed = parse_fn(raw_text + eos_str, thinking_mode=thinking_mode)
            r_txt = parsed.get("reasoning_content") or ""
            c_txt = parsed.get("content") or ""
            tcs = _ensure_tool_call_ids(parsed.get("tool_calls") or [])
            return r_txt, c_txt, tcs
        except Exception:
            pass

    # Robust fallback parser (handles truncated max_tokens or partial DSML cleanly!)
    reasoning = ""
    rest = raw_text
    if thinking_mode == "thinking":
        idx = rest.find(THINK_END)
        if idx != -1:
            reasoning = rest[:idx]
            rest = rest[idx + len(THINK_END):]
        else:
            return rest, "", []

    # Check DSML tool calls block
    tcs: list[dict[str, Any]] = []
    ds_idx = rest.find(DSML_START)
    if ds_idx == -1:
        ds_idx = rest.find(DSML_START_ALT)
    if ds_idx != -1:
        content = rest[:ds_idx]
        dsml_body = rest[ds_idx:]
        # Parse <｜DSML｜ invoke name="..."> ... <｜DSML｜ parameter name="..." string="...">...</｜DSML｜ parameter>
        inv_pat = re.compile(r'<｜DSML｜ invoke name="(.*?)">\n?(.*?)</｜DSML｜ invoke>', re.DOTALL)
        par_pat = re.compile(r'<｜DSML｜ parameter name="(.*?)" string="(true|false)">(.*?)</｜DSML｜ parameter>', re.DOTALL)
        for name, body in inv_pat.findall(dsml_body):
            args: dict[str, Any] = {}
            for pname, is_str, pval in par_pat.findall(body):
                if is_str == "true":
                    args[pname] = pval
                else:
                    try:
                        args[pname] = json.loads(pval)
                    except Exception:
                        args[pname] = pval
            tcs.append({
                "id": f"call_{uuid.uuid4().hex[:16]}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            })
        return reasoning, content, tcs

    return reasoning, rest, []


def _longest_suffix_prefix_len(buf: str, markers: list[str]) -> int:
    """Return length of longest suffix of `buf` that is a strict prefix of any marker in `markers`."""
    best = 0
    blen = len(buf)
    for m in markers:
        mlen = len(m)
        lim = min(blen, mlen - 1)
        for k in range(lim, best, -1):
            if buf.endswith(m[:k]):
                best = k
                break
    return best


class IncrementalStreamSplitter:
    """Incremental zero-leakage streaming splitter for DeepSeek-V4.1:
      - Separates `reasoning` (<think>...</think>), `content`, and DSML `<｜DSML｜ calls>` tool calls.
      - Handles arbitrary user `stop_sequences` cleanly without leaking stop strings or special tags!
    """
    def __init__(self, thinking_mode: str, stop_sequences: list[str]):
        self.thinking_mode = thinking_mode
        self.state = "thinking" if thinking_mode == "thinking" else "content"
        self.stops = [s for s in stop_sequences if s]
        self.buf = ""
        self.dsml_buf = ""
        self.stopped = False
        self.matched_stop: Optional[str] = None
        self.reasoning_full = ""
        self.content_full = ""

    def feed(self, delta_text: str) -> list[tuple[str, str]]:
        """Feed newly decoded text; returns list of (kind, text) where kind in {'reasoning', 'content'}."""
        if self.stopped or not delta_text:
            return []
        out: list[tuple[str, str]] = []
        self.buf += delta_text

        while self.buf and not self.stopped:
            if self.state == "thinking":
                idx = self.buf.find(THINK_END)
                if idx != -1:
                    chunk = self.buf[:idx]
                    if chunk:
                        self.reasoning_full += chunk
                        out.append(("reasoning", chunk))
                    self.buf = self.buf[idx + len(THINK_END):]
                    self.state = "content"
                    continue
                hold = _longest_suffix_prefix_len(self.buf, [THINK_END])
                emit_n = len(self.buf) - hold
                if emit_n > 0:
                    chunk = self.buf[:emit_n]
                    self.reasoning_full += chunk
                    out.append(("reasoning", chunk))
                    self.buf = self.buf[emit_n:]
                break

            elif self.state == "content":
                markers = [DSML_START, DSML_START_ALT] + self.stops
                # Find earliest complete marker
                best_pos = len(self.buf)
                best_m = None
                for m in markers:
                    p = self.buf.find(m)
                    if p != -1 and p < best_pos:
                        best_pos = p
                        best_m = m
                if best_m is not None:
                    before = self.buf[:best_pos]
                    if before:
                        self.content_full += before
                        out.append(("content", before))
                    if best_m in (DSML_START, DSML_START_ALT):
                        self.dsml_buf = self.buf[best_pos:]
                        self.buf = ""
                        self.state = "dsml"
                    else:
                        self.matched_stop = best_m
                        self.stopped = True
                        self.buf = ""
                    break
                hold = _longest_suffix_prefix_len(self.buf, markers)
                emit_n = len(self.buf) - hold
                if emit_n > 0:
                    chunk = self.buf[:emit_n]
                    self.content_full += chunk
                    out.append(("content", chunk))
                    self.buf = self.buf[emit_n:]
                break

            else:  # "dsml"
                self.dsml_buf += self.buf
                self.buf = ""
                break
        return out

    def finish(self, parse_fn: Optional[Callable] = None, eos_str: str = "<｜end▁of▁sentence｜>") -> tuple[list[tuple[str, str]], list[dict[str, Any]]]:
        """Flush buffered tail & parse any DSML tool calls."""
        tail_events: list[tuple[str, str]] = []
        if self.buf and not self.stopped:
            if self.state == "thinking":
                self.reasoning_full += self.buf
                tail_events.append(("reasoning", self.buf))
            elif self.state == "content":
                self.content_full += self.buf
                tail_events.append(("content", self.buf))
            else:
                self.dsml_buf += self.buf
            self.buf = ""

        tool_calls: list[dict[str, Any]] = []
        if self.dsml_buf:
            raw_for_parse = (
                (self.reasoning_full + THINK_END if self.thinking_mode == "thinking" else "")
                + self.content_full
                + self.dsml_buf
            )
            _, _, tool_calls = parse_full_completion(raw_for_parse, self.thinking_mode, parse_fn=parse_fn, eos_str=eos_str)
        return tail_events, tool_calls


# ============================================================================
# Lightweight In-Memory Store for OpenAI Responses API `previous_response_id`
# ============================================================================

class ResponsesHistoryStore:
    def __init__(self, max_items: int = 256):
        self.max_items = max_items
        self._lock = threading.Lock()
        self._data: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def put(self, resp_id: str, resp_obj: dict[str, Any], history_messages: list[dict[str, Any]]):
        with self._lock:
            self._data[resp_id] = {"response": resp_obj, "messages": copy.deepcopy(history_messages)}
            self._data.move_to_end(resp_id)
            while len(self._data) > self.max_items:
                self._data.popitem(last=False)

    def get(self, resp_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            rec = self._data.get(resp_id)
            if rec is not None:
                self._data.move_to_end(resp_id)
            return rec


# ============================================================================
# Protocol 1: OpenAI Chat Completions Adapter
# ============================================================================

def openai_chat_to_canonical(body: dict[str, Any], default_model: str) -> CanonicalRequest:
    msgs_in = body.get("messages") or []
    msgs: list[dict[str, Any]] = []
    for m in msgs_in:
        role = m.get("role", "user")
        if role == "developer":
            role = "system"
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, str):
                    parts.append(p)
                elif isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text"):
                    parts.append(p.get("text", ""))
            content = "\n".join(parts)
        item: dict[str, Any] = {"role": role, "content": "" if content is None else content}
        if m.get("reasoning_content"):
            item["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            item["tool_calls"] = m["tool_calls"]
        if m.get("tool_call_id"):
            item["tool_call_id"] = m["tool_call_id"]
        msgs.append(item)

    tools = body.get("tools") or None
    if tools:
        tools = [t for t in tools if isinstance(t, dict) and t.get("type") == "function" and "function" in t]

    stop_raw = body.get("stop")
    stops = [stop_raw] if isinstance(stop_raw, str) else ([str(s) for s in stop_raw] if isinstance(stop_raw, list) else [])

    effort = map_reasoning_effort(body.get("reasoning_effort"))
    mode = body.get("thinking_mode")
    if mode is None:
        if body.get("enable_thinking") is True or effort is not None:
            mode = "thinking"
        else:
            mode = "chat"

    max_tok = body.get("max_completion_tokens") or body.get("max_tokens") or 1024
    stream_opts = body.get("stream_options") or {}
    return CanonicalRequest(
        messages=msgs,
        tools=tools or None,
        max_tokens=int(max_tok),
        temperature=0.0 if body.get("temperature") is None else float(body["temperature"]),
        top_p=0.95 if body.get("top_p") is None else float(body["top_p"]),
        stop_sequences=stops,
        stream=bool(body.get("stream", False)),
        thinking_mode=mode,
        reasoning_effort=effort,
        use_dspark=body.get("use_dspark"),
        model=body.get("model") or default_model,
        include_usage_stream=bool(stream_opts.get("include_usage", False)),
    )


def format_openai_chat_response(req_id: str, created: int, model: str, res: ParsedCompletion) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": res.content if (res.content or not res.tool_calls) else None}
    if res.reasoning_content:
        msg["reasoning_content"] = res.reasoning_content
    if res.tool_calls:
        msg["tool_calls"] = res.tool_calls
    fin = "tool_calls" if res.tool_calls else ("length" if res.finish_reason == "length" else "stop")
    return {
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
        "usage": {
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "total_tokens": res.prompt_tokens + res.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": res.cached_prefix_tokens},
            "completion_tokens_details": {"reasoning_tokens": res.reasoning_tokens},
        },
        "perf": {
            "prefill_ms": round(res.prefill_ms, 1),
            "prefill_tps": round(res.prompt_tokens * 1000.0 / max(res.prefill_ms, 1e-3), 1),
            "cached_prefix_tokens": res.cached_prefix_tokens,
            "kv_cache_source": res.kv_cache_source,
            "decode_tps": round(res.decode_tps, 2),
            "dspark_avg_accept": round(res.avg_accept, 2),
        },
    }


# ============================================================================
# Protocol 2: OpenAI Responses API Adapter (POST /v1/responses)
# ============================================================================

def _extract_responses_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and p.get("type") in ("input_text", "output_text", "text", "summary_text"):
                parts.append(p.get("text", ""))
        return "\n".join(parts)
    return ""


def openai_responses_to_canonical(
    body: dict[str, Any], default_model: str, hist_store: ResponsesHistoryStore
) -> tuple[CanonicalRequest, list[dict[str, Any]]]:
    msgs: list[dict[str, Any]] = []
    prev_id = body.get("previous_response_id")
    if prev_id:
        prev_rec = hist_store.get(prev_id)
        if prev_rec is not None:
            msgs.extend(copy.deepcopy(prev_rec["messages"]))

    instructions = body.get("instructions")
    if instructions:
        if msgs and msgs[0].get("role") == "system":
            msgs[0]["content"] = str(instructions)
        else:
            msgs.insert(0, {"role": "system", "content": str(instructions)})

    inp = body.get("input")
    if isinstance(inp, str):
        msgs.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        pending_tcs: list[dict[str, Any]] = []

        def _flush_tcs():
            nonlocal pending_tcs
            if pending_tcs:
                if msgs and msgs[-1].get("role") == "assistant":
                    msgs[-1].setdefault("tool_calls", []).extend(pending_tcs)
                else:
                    msgs.append({"role": "assistant", "content": "", "tool_calls": list(pending_tcs)})
                pending_tcs = []

        for item in inp:
            if isinstance(item, str):
                _flush_tcs()
                msgs.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "function_call":
                args = item.get("arguments", "{}")
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                pending_tcs.append({
                    "id": item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:16]}",
                    "type": "function",
                    "function": {"name": item.get("name", ""), "arguments": args},
                })
            elif itype == "function_call_output":
                _flush_tcs()
                out_v = item.get("output", "")
                if not isinstance(out_v, str):
                    out_v = json.dumps(out_v, ensure_ascii=False)
                msgs.append({"role": "tool", "tool_call_id": item.get("call_id", ""), "content": out_v})
            elif itype == "reasoning":
                # Preserve reasoning summary onto last assistant if applicable
                continue
            else:
                _flush_tcs()
                role = item.get("role", "user")
                if role == "developer":
                    role = "system"
                txt = _extract_responses_text(item.get("content", ""))
                msgs.append({"role": role, "content": txt})
        _flush_tcs()

    # Convert Responses API flat tools ({type: "function", name, description, parameters}) -> OpenAI function tools
    raw_tools = body.get("tools") or []
    tools: list[dict[str, Any]] = []
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function":
            if "function" in t and isinstance(t["function"], dict):
                tools.append(t)
            elif "name" in t:
                tools.append({
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                    },
                })

    reasoning_cfg = body.get("reasoning") or {}
    effort = map_reasoning_effort(reasoning_cfg.get("effort") if isinstance(reasoning_cfg, dict) else body.get("reasoning_effort"))
    mode = body.get("thinking_mode")
    if mode is None:
        mode = "thinking" if (effort is not None or bool(reasoning_cfg)) else "chat"

    stop_raw = body.get("stop")
    stops = [stop_raw] if isinstance(stop_raw, str) else ([str(s) for s in stop_raw] if isinstance(stop_raw, list) else [])

    creq = CanonicalRequest(
        messages=msgs,
        tools=tools or None,
        max_tokens=int(body.get("max_output_tokens") or body.get("max_tokens") or 1024),
        temperature=0.0 if body.get("temperature") is None else float(body["temperature"]),
        top_p=0.95 if body.get("top_p") is None else float(body["top_p"]),
        stop_sequences=stops,
        stream=bool(body.get("stream", False)),
        thinking_mode=mode,
        reasoning_effort=effort,
        use_dspark=body.get("use_dspark"),
        model=body.get("model") or default_model,
        store=bool(body.get("store", True)),
    )
    return creq, msgs


def build_openai_response_obj(
    resp_id: str, created: int, model: str, res: ParsedCompletion, status: str = "completed"
) -> dict[str, Any]:
    output: list[dict[str, Any]] = []
    if res.reasoning_content:
        output.append({
            "id": f"rs_{uuid.uuid4().hex[:16]}",
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": res.reasoning_content}],
        })
    if res.content or not res.tool_calls:
        output.append({
            "id": f"msg_{uuid.uuid4().hex[:16]}",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": res.content, "annotations": []}],
        })
    for tc in res.tool_calls:
        fn = tc.get("function") or {}
        output.append({
            "id": f"fc_{uuid.uuid4().hex[:16]}",
            "type": "function_call",
            "status": "completed",
            "call_id": tc.get("id") or f"call_{uuid.uuid4().hex[:16]}",
            "name": fn.get("name", ""),
            "arguments": fn.get("arguments", "{}"),
        })
    inc = {"reason": "max_output_tokens"} if status == "incomplete" else None
    return {
        "id": resp_id,
        "object": "response",
        "created_at": created,
        "status": status,
        "error": None,
        "incomplete_details": inc,
        "model": model,
        "output": output,
        "output_text": res.content,
        "usage": {
            "input_tokens": res.prompt_tokens,
            "input_tokens_details": {"cached_tokens": res.cached_prefix_tokens},
            "output_tokens": res.completion_tokens,
            "output_tokens_details": {"reasoning_tokens": res.reasoning_tokens},
            "total_tokens": res.prompt_tokens + res.completion_tokens,
        },
        "perf": {
            "prefill_ms": round(res.prefill_ms, 1),
            "prefill_tps": round(res.prompt_tokens * 1000.0 / max(res.prefill_ms, 1e-3), 1),
            "cached_prefix_tokens": res.cached_prefix_tokens,
            "kv_cache_source": res.kv_cache_source,
            "decode_tps": round(res.decode_tps, 2),
            "dspark_avg_accept": round(res.avg_accept, 2),
        },
    }


# ============================================================================
# Protocol 3: Anthropic Messages API Adapter (POST /v1/messages)
# ============================================================================

def anthropic_to_canonical(body: dict[str, Any], default_model: str) -> CanonicalRequest:
    msgs: list[dict[str, Any]] = []
    sys_raw = body.get("system")
    if isinstance(sys_raw, str) and sys_raw:
        msgs.append({"role": "system", "content": sys_raw})
    elif isinstance(sys_raw, list):
        sys_txt = "\n\n".join(
            b.get("text", "") for b in sys_raw if isinstance(b, dict) and b.get("type") == "text"
        )
        if sys_txt:
            msgs.append({"role": "system", "content": sys_txt})

    for m in body.get("messages") or []:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, str):
            msgs.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            msgs.append({"role": role, "content": str(content)})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            think_parts: list[str] = []
            tcs: list[dict[str, Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    text_parts.append(blk.get("text", ""))
                elif btype == "thinking":
                    think_parts.append(blk.get("thinking", ""))
                elif btype == "tool_use":
                    tcs.append({
                        "id": blk.get("id") or f"toolu_{uuid.uuid4().hex[:16]}",
                        "type": "function",
                        "function": {
                            "name": blk.get("name", ""),
                            "arguments": json.dumps(blk.get("input", {}), ensure_ascii=False),
                        },
                    })
            amsg: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts)}
            if think_parts:
                amsg["reasoning_content"] = "\n".join(think_parts)
            if tcs:
                amsg["tool_calls"] = tcs
            msgs.append(amsg)
        else:
            # User turn may contain text blocks AND tool_result blocks!
            text_parts = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    text_parts.append(blk.get("text", ""))
                elif btype == "tool_result":
                    tr_c = blk.get("content", "")
                    if isinstance(tr_c, list):
                        tr_c = "\n".join(
                            sb.get("text", "") for sb in tr_c if isinstance(sb, dict) and sb.get("type") == "text"
                        )
                    elif not isinstance(tr_c, str):
                        tr_c = json.dumps(tr_c, ensure_ascii=False)
                    msgs.append({
                        "role": "tool",
                        "tool_call_id": blk.get("tool_use_id", ""),
                        "content": tr_c,
                    })
            if text_parts:
                msgs.append({"role": "user", "content": "\n".join(text_parts)})

    # Convert Anthropic tools ({name, description, input_schema}) -> OpenAI function tools
    tools: list[dict[str, Any]] = []
    for t in body.get("tools") or []:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        tools.append({
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
            },
        })

    think_cfg = body.get("thinking")
    mode = "chat"
    effort = None
    if isinstance(think_cfg, dict):
        ttype = think_cfg.get("type")
        if ttype == "enabled":
            mode = "thinking"
            effort = budget_tokens_to_effort(think_cfg.get("budget_tokens"))
        elif ttype == "adaptive":
            mode = "thinking"
            effort = "high"
    elif body.get("thinking_mode") == "thinking":
        mode = "thinking"
        effort = map_reasoning_effort(body.get("reasoning_effort"))

    stops = [str(s) for s in (body.get("stop_sequences") or []) if s]
    return CanonicalRequest(
        messages=msgs,
        tools=tools or None,
        max_tokens=int(body.get("max_tokens") or 1024),
        temperature=0.0 if body.get("temperature") is None else float(body["temperature"]),
        top_p=0.95 if body.get("top_p") is None else float(body["top_p"]),
        stop_sequences=stops,
        stream=bool(body.get("stream", False)),
        thinking_mode=mode,
        reasoning_effort=effort,
        use_dspark=body.get("use_dspark"),
        model=body.get("model") or default_model,
    )


def format_anthropic_response(msg_id: str, model: str, res: ParsedCompletion) -> dict[str, Any]:
    blocks: list[dict[str, Any]] = []
    if res.reasoning_content:
        blocks.append({"type": "thinking", "thinking": res.reasoning_content, "signature": "dsv41"})
    if res.content or not res.tool_calls:
        blocks.append({"type": "text", "text": res.content})
    for tc in res.tool_calls:
        fn = tc.get("function") or {}
        blocks.append({
            "type": "tool_use",
            "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:16]}",
            "name": fn.get("name", ""),
            "input": _safe_json_loads(fn.get("arguments", "{}")),
        })
    if res.tool_calls:
        stop_reason = "tool_use"
    elif res.finish_reason == "stop_sequence":
        stop_reason = "stop_sequence"
    elif res.finish_reason == "length":
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": res.matched_stop,
        "usage": {
            "input_tokens": res.prompt_tokens,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": res.cached_prefix_tokens,
            "output_tokens": res.completion_tokens,
        },
    }


# ============================================================================
# Protocol 4: Google Gemini API Adapter (:generateContent / :streamGenerateContent)
# ============================================================================

def _gemini_schema_to_json_schema(schema: Any) -> Any:
    """Recursively normalize Gemini uppercase Schema types ('OBJECT', 'STRING', etc.) to lowercase JSON Schema."""
    if isinstance(schema, list):
        return [_gemini_schema_to_json_schema(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for k, v in schema.items():
        if k == "type" and isinstance(v, str):
            out[k] = v.lower()
        else:
            out[k] = _gemini_schema_to_json_schema(v)
    return out


def gemini_to_canonical(body: dict[str, Any], model_name: str, stream: bool) -> CanonicalRequest:
    msgs: list[dict[str, Any]] = []
    sys_inst = body.get("systemInstruction") or body.get("system_instruction")
    if isinstance(sys_inst, dict):
        sparts = [p.get("text", "") for p in (sys_inst.get("parts") or []) if isinstance(p, dict) and "text" in p]
        if sparts:
            msgs.append({"role": "system", "content": "\n".join(sparts)})
    elif isinstance(sys_inst, str) and sys_inst:
        msgs.append({"role": "system", "content": sys_inst})

    for item in body.get("contents") or []:
        if not isinstance(item, dict):
            continue
        g_role = item.get("role", "user")
        parts = item.get("parts") or []
        if g_role == "model":
            text_parts: list[str] = []
            think_parts: list[str] = []
            tcs: list[dict[str, Any]] = []
            for p in parts:
                if not isinstance(p, dict):
                    continue
                if "text" in p:
                    if p.get("thought"):
                        think_parts.append(p["text"])
                    else:
                        text_parts.append(p["text"])
                elif "functionCall" in p or "function_call" in p:
                    fc = p.get("functionCall") or p.get("function_call") or {}
                    tcs.append({
                        "id": fc.get("id") or f"call_{uuid.uuid4().hex[:16]}",
                        "type": "function",
                        "function": {
                            "name": fc.get("name", ""),
                            "arguments": json.dumps(fc.get("args") or {}, ensure_ascii=False),
                        },
                    })
            amsg: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts)}
            if think_parts:
                amsg["reasoning_content"] = "\n".join(think_parts)
            if tcs:
                amsg["tool_calls"] = tcs
            msgs.append(amsg)
        else:
            text_parts = []
            for p in parts:
                if not isinstance(p, dict):
                    continue
                if "text" in p:
                    text_parts.append(p["text"])
                elif "functionResponse" in p or "function_response" in p:
                    fr = p.get("functionResponse") or p.get("function_response") or {}
                    resp_val = fr.get("response", {})
                    msgs.append({
                        "role": "tool",
                        "tool_call_id": fr.get("id") or fr.get("name") or "",
                        "content": json.dumps(resp_val, ensure_ascii=False) if not isinstance(resp_val, str) else resp_val,
                    })
            if text_parts:
                msgs.append({"role": "user", "content": "\n".join(text_parts)})

    tools: list[dict[str, Any]] = []
    for t in body.get("tools") or []:
        if not isinstance(t, dict):
            continue
        decls = t.get("functionDeclarations") or t.get("function_declarations") or []
        for d in decls:
            if not isinstance(d, dict) or not d.get("name"):
                continue
            tools.append({
                "type": "function",
                "function": {
                    "name": d["name"],
                    "description": d.get("description", ""),
                    "parameters": _gemini_schema_to_json_schema(d.get("parameters") or {"type": "object", "properties": {}}),
                },
            })

    gcfg = body.get("generationConfig") or body.get("generation_config") or {}
    tcfg = gcfg.get("thinkingConfig") or gcfg.get("thinking_config") or {}
    mode = "chat"
    effort = None
    include_thoughts = True
    if isinstance(tcfg, dict) and tcfg:
        include_thoughts = bool(tcfg.get("includeThoughts", tcfg.get("include_thoughts", True)))
        t_budget = tcfg.get("thinkingBudget", tcfg.get("thinking_budget"))
        t_level = tcfg.get("thinkingLevel", tcfg.get("thinking_level"))
        if t_level is not None:
            mode = "thinking"
            effort = map_reasoning_effort(t_level)
        elif t_budget is not None:
            if int(t_budget) > 0:
                mode = "thinking"
                effort = budget_tokens_to_effort(int(t_budget))
            elif int(t_budget) == -1:
                mode = "thinking"
                effort = "high"
            else:
                mode = "chat"
        elif include_thoughts:
            mode = "thinking"
            effort = "high"

    stops = [str(s) for s in (gcfg.get("stopSequences") or gcfg.get("stop_sequences") or []) if s]
    max_tok = gcfg.get("maxOutputTokens") or gcfg.get("max_output_tokens") or 1024
    temp = gcfg.get("temperature")
    top_p = gcfg.get("topP") if "topP" in gcfg else gcfg.get("top_p")
    return CanonicalRequest(
        messages=msgs,
        tools=tools or None,
        max_tokens=int(max_tok),
        temperature=0.0 if temp is None else float(temp),
        top_p=0.95 if top_p is None else float(top_p),
        stop_sequences=stops,
        stream=stream,
        thinking_mode=mode,
        reasoning_effort=effort,
        include_thoughts=include_thoughts,
        use_dspark=body.get("use_dspark"),
        model=model_name,
    )


def format_gemini_response(resp_id: str, model: str, res: ParsedCompletion, include_thoughts: bool = True) -> dict[str, Any]:
    parts: list[dict[str, Any]] = []
    if include_thoughts and res.reasoning_content:
        parts.append({"text": res.reasoning_content, "thought": True})
    if res.content or not res.tool_calls:
        parts.append({"text": res.content})
    for tc in res.tool_calls:
        fn = tc.get("function") or {}
        parts.append({
            "functionCall": {
                "name": fn.get("name", ""),
                "args": _safe_json_loads(fn.get("arguments", "{}")),
            }
        })
    fin = "MAX_TOKENS" if res.finish_reason == "length" else "STOP"
    usage: dict[str, Any] = {
        "promptTokenCount": res.prompt_tokens,
        "candidatesTokenCount": res.completion_tokens,
        "totalTokenCount": res.prompt_tokens + res.completion_tokens,
    }
    if res.cached_prefix_tokens > 0:
        usage["cachedContentTokenCount"] = res.cached_prefix_tokens
    if res.reasoning_tokens > 0:
        usage["thoughtsTokenCount"] = res.reasoning_tokens
    return {
        "candidates": [{
            "content": {"role": "model", "parts": parts},
            "finishReason": fin,
            "index": 0,
        }],
        "usageMetadata": usage,
        "modelVersion": model,
        "responseId": resp_id,
    }
