"""Anthropic Messages API ingress on :8000 (default OFF).

``POST /v1/messages`` and ``POST /v1/messages/count_tokens`` translate into the
existing ``openai_chat_completions`` pipeline (``x_tool_mode="client"``) -- never
straight to llama-server, and the outbound ``src/backends/anthropic.py`` is untouched.
Gate: ``ORCHESTRATOR_ANTHROPIC_INGRESS_ENABLED=1`` (unset/"0" -> 404).
Streaming is synthesized from the completed response (canonical SSE sequence).
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from typing import Any, Callable

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from src.api.dependencies import dep_app_state
from src.api.models.openai import OpenAIChatRequest
from src.api.routes import openai_compat
from src.api.state import AppState
from src.backends.llama_server import chat_reasoning_scope
from src.backends.llama_wire.results import ReasoningEffortRejection

router = APIRouter()

ENABLED_ENV = "ORCHESTRATOR_ANTHROPIC_INGRESS_ENABLED"
_STOP_MAP = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens"}
_EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")

# Audit sink: callable(AuditRecord) -> None. When set, persistence failure fails closed (503).
_audit_persist: Callable[[Any], None] | None = None
_seen_cache_prefixes: set[str] = set()


def ingress_enabled() -> bool:
    return os.environ.get(ENABLED_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def set_audit_sink(persist: Callable[[Any], None] | None) -> None:
    global _audit_persist
    _audit_persist = persist


class _IngressError(Exception):
    def __init__(self, status: int, message: str, etype: str = "invalid_request_error"):
        self.status, self.message, self.etype = status, message, etype


def _err(status: int, message: str, etype: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(status_code=status, content={"type": "error", "error": {"type": etype, "message": message}})


def _disabled() -> JSONResponse:
    return _err(404, f"Anthropic Messages ingress is disabled (set {ENABLED_ENV}=1 to enable)", "not_found_error")


def _blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [b if isinstance(b, dict) else {"type": "text", "text": str(b)} for b in content]
    raise _IngressError(400, "content must be a string or list of blocks")


def _text_of(blocks: list[dict[str, Any]]) -> str:
    return "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")


def _image_part(block: dict[str, Any]) -> dict[str, Any]:
    src = block.get("source") or {}
    if src.get("type") == "base64":
        url = f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
    elif src.get("type") == "url":
        url = str(src.get("url", ""))
    else:
        raise _IngressError(400, "image source must be base64 or url")
    return {"type": "image_url", "image_url": {"url": url}}


def _cache_prefix_tokens(body: dict[str, Any]) -> tuple[int, str | None]:
    """Estimated tokens up to the last cache_control breakpoint, plus a prefix hash."""
    parts: list[str] = []
    last = -1
    system = body.get("system")
    if isinstance(system, list):
        for b in system:
            parts.append(json.dumps(b.get("text", ""), sort_keys=True))
            if b.get("cache_control"):
                last = len(parts)
    elif isinstance(system, str):
        parts.append(system)
    for m in body.get("messages") or []:
        c = m.get("content")
        if isinstance(c, list):
            for b in c:
                parts.append(json.dumps(b, sort_keys=True))
                if isinstance(b, dict) and b.get("cache_control"):
                    last = len(parts)
    if last < 0:
        return 0, None
    prefix = "\x1f".join(parts[:last])
    return _est(prefix), hashlib.sha256(prefix.encode()).hexdigest()


def _est(text: str) -> int:
    return (len(text) + 3) // 4 if text else 0


def count_tokens_estimate(body: dict[str, Any]) -> int:
    total = 0
    system = body.get("system")
    if isinstance(system, str):
        total += _est(system)
    elif isinstance(system, list):
        total += sum(_est(str(b.get("text", ""))) for b in system if isinstance(b, dict))
    for m in body.get("messages") or []:
        total += 4 + _est(json.dumps(m.get("content"), sort_keys=True) if isinstance(m.get("content"), list) else str(m.get("content") or ""))
    for t in body.get("tools") or []:
        total += _est(json.dumps(t, sort_keys=True))
    return total


def _translate_messages(body: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    system = body.get("system")
    if system:
        out.append({"role": "system", "content": system if isinstance(system, str) else _text_of(_blocks(system))})
    for m in body.get("messages") or []:
        role = m.get("role")
        if role not in ("user", "assistant"):
            raise _IngressError(400, f"unsupported message role {role!r}")
        blocks = _blocks(m.get("content"))
        if role == "assistant":
            calls = [
                {"id": b.get("id"), "type": "function",
                 "function": {"name": b.get("name"), "arguments": json.dumps(b.get("input") or {})}}
                for b in blocks if b.get("type") == "tool_use"
            ]
            text = _text_of(blocks)
            out.append({"role": "assistant", "content": text or None, "tool_calls": calls or None}
                       if calls else {"role": "assistant", "content": text})
            continue
        pending: list[dict[str, Any]] = []
        for b in blocks:
            t = b.get("type")
            if t == "tool_result":
                inner = b.get("content")
                text = inner if isinstance(inner, str) else _text_of(_blocks(inner or []))
                if b.get("is_error") is True:
                    text = f"[tool_error is_error=true] {text}"
                out.append({"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": text})
            elif t == "text":
                pending.append({"type": "text", "text": b.get("text", "")})
            elif t == "image":
                pending.append(_image_part(b))
        if pending:
            out.append({"role": "user", "content": pending if any(p["type"] != "text" for p in pending)
                        else "".join(p["text"] for p in pending)})
    return out


def _translate_tools(body: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, Any, bool | None, str | None]:
    tools = [
        {"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                          "parameters": t.get("input_schema") or {"type": "object", "properties": {}}}}
        for t in body.get("tools") or []
    ] or None
    tc = body.get("tool_choice")
    choice: Any = None
    ptc: bool | None = None
    strict: str | None = None
    if isinstance(tc, dict):
        kind = tc.get("type")
        if tc.get("disable_parallel_tool_use"):
            ptc = False
        if kind == "auto":
            choice = "auto"
        elif kind == "any":
            choice = "required"
        elif kind == "none":
            choice = "none"
        elif kind == "tool":
            strict = tc.get("name")
            if not strict:
                raise _IngressError(400, "tool_choice type=tool requires a name")
            choice = {"type": "function", "function": {"name": strict}}
        else:
            raise _IngressError(400, f"unsupported tool_choice type {kind!r}")
    return tools, choice, ptc, strict


def _apply_stop(text: str, stops: list[str]) -> tuple[str, str | None]:
    cut, hit = len(text), None
    for s in stops:
        i = text.find(s) if s else -1
        if 0 <= i < cut:
            cut, hit = i, s
    return text[:cut], hit


def _build_response(body: dict[str, Any], oai: Any, strict: str | None) -> dict[str, Any]:
    msg = oai.choices[0].message
    finish = oai.choices[0].finish_reason or "stop"
    content: list[dict[str, Any]] = []
    if msg.reasoning_content:
        content.append({"type": "thinking", "thinking": msg.reasoning_content, "signature": ""})
    text = msg.content if isinstance(msg.content, str) else _text_of(_blocks(msg.content or []))
    stop_reason = _STOP_MAP.get(finish, "end_turn")
    stop_sequence = None
    stops = [s for s in body.get("stop_sequences") or [] if s]
    if stops and text:
        text, stop_sequence = _apply_stop(text, stops)
        if stop_sequence:
            stop_reason = "stop_sequence"
    if text:
        content.append({"type": "text", "text": text})
    for c in msg.tool_calls or []:
        fn = c.get("function") or {}
        raw = fn.get("arguments")
        try:
            args = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw if isinstance(raw, dict) else None)
        except ValueError:
            args = None
        if not isinstance(args, dict):
            if strict:
                raise _IngressError(502, f"backend returned malformed tool arguments for {fn.get('name')!r}", "api_error")
            raise _IngressError(502, f"backend returned non-object tool arguments for {fn.get('name')!r}", "api_error")
        content.append({"type": "tool_use", "id": c.get("id") or f"toolu_{uuid.uuid4().hex[:24]}",
                        "name": fn.get("name"), "input": args})
        stop_reason = "tool_use"
    if strict:
        names = [b["name"] for b in content if b["type"] == "tool_use"]
        if not names or any(n != strict for n in names):
            raise _IngressError(422, f"strict tool_choice requires tool {strict!r}; backend returned {names or 'no tool_use'}", "api_error")
    u = oai.usage
    prompt = int(getattr(u, "prompt_tokens", 0) or 0)
    out_tokens = int(getattr(u, "completion_tokens", 0) or 0)
    details = getattr(u, "prompt_tokens_details", None) or {}
    cache_read = int(details.get("cached_tokens", 0) or 0)
    cache_create = 0
    ptoks, phash = _cache_prefix_tokens(body)
    if phash:
        if cache_read == 0:
            if phash in _seen_cache_prefixes:
                cache_read = min(ptoks, prompt)
            else:
                _seen_cache_prefixes.add(phash)
                cache_create = min(ptoks, prompt)
    usage = {"input_tokens": max(prompt - cache_read - cache_create, 0), "output_tokens": out_tokens,
             "cache_creation_input_tokens": cache_create, "cache_read_input_tokens": cache_read}
    return {"id": f"msg_{uuid.uuid4().hex[:24]}", "type": "message", "role": "assistant",
            "model": body.get("model", "orchestrator"), "content": content,
            "stop_reason": stop_reason, "stop_sequence": stop_sequence, "usage": usage}


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _stream_events(resp: dict[str, Any]):
    start = dict(resp, content=[], stop_reason=None, stop_sequence=None,
                 usage=dict(resp["usage"], output_tokens=0))
    yield _sse("message_start", {"type": "message_start", "message": start})
    for i, b in enumerate(resp["content"]):
        t = b["type"]
        if t == "text":
            yield _sse("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
            yield _sse("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": b["text"]}})
        elif t == "thinking":
            yield _sse("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "thinking", "thinking": "", "signature": ""}})
            yield _sse("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "thinking_delta", "thinking": b["thinking"]}})
        else:
            yield _sse("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "tool_use", "id": b["id"], "name": b["name"], "input": {}}})
            yield _sse("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": json.dumps(b["input"])}})
        yield _sse("content_block_stop", {"type": "content_block_stop", "index": i})
    yield _sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": resp["stop_reason"], "stop_sequence": resp["stop_sequence"]},
                                 "usage": {"output_tokens": resp["usage"]["output_tokens"]}})
    yield _sse("message_stop", {"type": "message_stop"})


def _thinking_options(body: dict[str, Any]) -> tuple[str | None, bool | None]:
    output_config = body.get("output_config")
    effort = None
    if output_config is not None:
        if not isinstance(output_config, dict):
            raise _IngressError(400, "output_config must be an object")
        if "effort" in output_config:
            effort = output_config["effort"]
            if effort not in _EFFORT_LEVELS:
                supported = ", ".join(_EFFORT_LEVELS)
                raise _IngressError(400, f"output_config.effort must be one of {supported}")

    thinking = body.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        effort = "none"

    template_kwargs = body.get("chat_template_kwargs")
    source = body
    if isinstance(template_kwargs, dict) and "enable_thinking" in template_kwargs:
        source = template_kwargs
    enable_thinking = source.get("enable_thinking")
    if "enable_thinking" in source and not isinstance(enable_thinking, bool):
        raise _IngressError(400, "enable_thinking must be a boolean")
    return effort, enable_thinking


def _build_request(body: dict[str, Any]) -> tuple[OpenAIChatRequest, str | None]:
    if not body.get("model") or not isinstance(body.get("messages"), list) or not body.get("max_tokens"):
        raise _IngressError(400, "model, messages and max_tokens are required")
    tools, choice, ptc, strict = _translate_tools(body)
    meta = body.get("metadata") or {}
    sid = body.get("x_session_id") or meta.get("x_session_id") or meta.get("session_id")
    if not sid:
        seed = json.dumps([body.get("system"), (body.get("messages") or [None])[0]], sort_keys=True, default=str)
        sid = "anthropic-" + hashlib.sha256(seed.encode()).hexdigest()[:32]
    kw: dict[str, Any] = {
        "model": body["model"], "messages": _translate_messages(body), "max_tokens": body["max_tokens"],
        "stream": False, "x_tool_mode": "client", "x_session_id": str(sid)[:128],
    }
    if body.get("temperature") is not None:
        kw["temperature"] = body["temperature"]
    if tools:
        kw["tools"] = tools
    if choice is not None:
        kw["tool_choice"] = choice
    if ptc is not None:
        kw["parallel_tool_calls"] = ptc
    for k in ("x_verbosity", "x_lora_mode"):
        if body.get(k) is not None:
            kw[k] = body[k]
    if body.get("x_lora_scale") is not None:
        kw["x_lora_mode"] = body["x_lora_scale"]
    return OpenAIChatRequest(**kw), strict


def _audit(sid: str, body: dict[str, Any], resp: dict[str, Any]) -> None:
    if _audit_persist is None:
        return
    from src.reviewer.t3code_evidence_boundary import AuditRecord

    payload = json.dumps({"request": body, "response": resp}, sort_keys=True, default=str).encode()
    _audit_persist(AuditRecord(sid, resp["id"], "provider_turn", payload))


@router.post("/messages", response_model=None)
async def anthropic_messages(http_request: Request, state: AppState = Depends(dep_app_state)):
    if not ingress_enabled():
        return _disabled()
    try:
        body = await http_request.json()
        if not isinstance(body, dict):
            raise _IngressError(400, "body must be a JSON object")
        effort, enable_thinking = _thinking_options(body)
        req, strict = _build_request(body)
    except (_IngressError, ValueError) as exc:
        if isinstance(exc, _IngressError):
            return _err(exc.status, exc.message)
        return _err(400, f"invalid request: {exc}")
    try:
        with chat_reasoning_scope(reasoning_effort=effort, enable_thinking=enable_thinking):
            result = await openai_compat.openai_chat_completions(req, http_request, state)
    except ReasoningEffortRejection as exc:
        return _err(400, str(exc))
    except HTTPException as exc:
        if isinstance(exc.__cause__, ReasoningEffortRejection):
            return _err(400, str(exc.__cause__))
        raise
    if isinstance(result, JSONResponse) or not hasattr(result, "choices"):
        return result
    try:
        resp = _build_response(body, result, strict)
        _audit(req.x_session_id or "", body, resp)
    except _IngressError as exc:
        return _err(exc.status, exc.message, exc.etype)
    except Exception as exc:  # audit persistence failure -> fail closed
        return _err(503, f"audit persistence failed: {exc}", "api_error")
    if body.get("stream"):
        return StreamingResponse(_stream_events(resp), media_type="text/event-stream")
    return JSONResponse(resp)


@router.post("/messages/count_tokens", response_model=None)
async def anthropic_count_tokens(http_request: Request):
    if not ingress_enabled():
        return _disabled()
    try:
        body = await http_request.json()
    except ValueError:
        return _err(400, "invalid JSON")
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        return _err(400, "messages are required")
    return JSONResponse({"input_tokens": count_tokens_estimate(body)})
