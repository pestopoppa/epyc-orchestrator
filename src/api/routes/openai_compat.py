"""OpenAI-compatible endpoints for the orchestrator API.

These endpoints allow tools like Aider, LM Studio, and other OpenAI-compatible
clients to use our orchestrator backend for inference.
"""

from __future__ import annotations

import asyncio
from contextlib import aclosing, nullcontext
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from base64 import b64decode
from binascii import Error as Base64Error
from dataclasses import dataclass
from typing import Any, AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from src.api.dependencies import dep_app_state, dep_session_store
from src.env_parsing import env_bool
from src.security.control_tokens import neutralise_control_tokens
from src.api.models import (
    OpenAIChatRequest,
    OpenAIChatResponse,
    OpenAIChoice,
    OpenAIMessage,
    OpenAIModelInfo,
    OpenAIModelsResponse,
    OpenAIUsage,
)
from src.api.routes.chat_pipeline.routing_decision import (
    normalize_ingress_role,
    task_type_for_role,
)
from src.api.routes.chat_utils import watch_disconnect
from src.api.routes.v1_escalation import (
    STAGE_DIRECT,
    STAGE_REPL,
    V1EscalationPlan,
    escalate_answer,
    escalation_response_surface,
    plan_v1_escalation,
    record_escalation,
)
from src.proactive_delegation.escalation_override import normalize_escalation_override
from src.api.routes.v1_subagent_link import (
    SubagentLink,
    get_registry,
    log_subagent_link,
    resolve_subagent_link,
)
from src.api.state import AppState
from src.autopilot_core.measurement_guards import inband_error_text
from src.prompt_builders import (
    build_root_lm_prompt,
    extract_code_from_response,
    auto_wrap_final,
    rescue_bare_name_final,
)
from src.registry.stack_priors import (
    live_stack_role_records,
    stack_prior_primary_port,
    stack_prior_serving,
)
from src.repl_environment import REPLEnvironment
from src.repl_environment.child_lane import closes_lanes
from src.exceptions import AdmissionDenied, AdmissionDeniedText, ContextOverflowError
from src.scheduling.contention_gate import ContentionDenied
from src.roles import Role
from src.tool_policy import tool_context_for

logger = logging.getLogger(__name__)

router = APIRouter()

# B2 context compression on /v1 is FAIL-OPEN by policy: any compressor failure
# falls back to the unfolded history so a request never dies on a telemetry-grade
# optimisation. Fail-open conceals its own corruption, so the fallback must be
# VISIBLE: it is counted here (same in-process convention as
# ``TOOL_CALL_JSON_REPAIR_COUNTS`` in ``src/prompt_builders/code_utils.py`` --
# there is no prometheus_client in src/) and logged with the exception type as a
# structured ``context_compression_fallback exc_type=...`` WARNING. Changing the
# fail-open itself is a policy decision nobody has taken; this only makes it seen.
_compression_fallback_lock = threading.Lock()
CONTEXT_COMPRESSION_FALLBACK_COUNTS: dict[str, int] = {"total": 0}


async def _iter_thread_call_chunks(
    call,
    *,
    cancel_event: threading.Event,
    maxsize: int = 16,
):
    """Bridge a sync inference callback to an async consumer with backpressure."""
    loop = asyncio.get_running_loop()
    loop_thread_id = threading.get_ident()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    stopped = threading.Event()
    cond = threading.Condition()
    in_flight = 0

    def enqueue(item: tuple[str, Any]) -> bool:
        nonlocal in_flight
        if threading.get_ident() == loop_thread_id:
            if stopped.is_set() or loop.is_closed():
                return False
            with cond:
                in_flight += 1
            queue.put_nowait(item)
            return True

        with cond:
            while in_flight >= maxsize and not stopped.is_set():
                cond.wait(timeout=0.05)
            if stopped.is_set() or loop.is_closed():
                return False
            in_flight += 1
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:
            with cond:
                in_flight = max(0, in_flight - 1)
                cond.notify_all()
            return False
        return True

    def on_chunk(content: str) -> None:
        if not isinstance(content, str):
            raise TypeError("inference emitted a non-text chunk")
        if content:
            if not enqueue(("chunk", content)):
                cancel_event.set()

    def worker() -> None:
        try:
            value = call(on_chunk)
        except Exception as exc:
            enqueue(("error", exc))
        else:
            enqueue(("result", value))

    task = asyncio.create_task(asyncio.to_thread(worker))
    try:
        while True:
            kind, value = await queue.get()
            with cond:
                in_flight = max(0, in_flight - 1)
                cond.notify()
            yield kind, value
            if kind != "chunk":
                return
    finally:
        with cond:
            stopped.set()
            cond.notify_all()
        cancel_event.set()
        await _drain_thread_task(task, cancel_event)


async def _drain_thread_task(task: asyncio.Task, cancel_event: threading.Event) -> None:
    """Keep caller-owned state until the synchronous worker truly exits."""
    drain = asyncio.ensure_future(asyncio.gather(task, return_exceptions=True))
    interrupted = False
    while not drain.done():
        try:
            await asyncio.shield(drain)
        except asyncio.CancelledError:
            interrupted = True
            cancel_event.set()
    if interrupted:
        raise asyncio.CancelledError


class _LeadingReasoningChunkFilter:
    """Avoid exposing a leading inline <think> block while forwarding content."""

    OPEN = "<think>"
    CLOSE = "</think>"
    MAX_PREFIX_WHITESPACE = 4096

    def __init__(self) -> None:
        self._phase = "prefix"
        self._buffer = ""

    def feed(self, chunk: str) -> str:
        if self._phase == "content":
            return chunk
        self._buffer += chunk
        if self._phase == "prefix":
            candidate = self._buffer.lstrip()
            if len(self._buffer) - len(candidate) > self.MAX_PREFIX_WHITESPACE:
                raise ValueError("leading reasoning prefix exceeds buffer limit")
            if self.OPEN.startswith(candidate):
                if candidate == self.OPEN:
                    self._buffer = self._buffer[self._buffer.find(self.OPEN) + len(self.OPEN):]
                    self._phase = "reasoning"
                return ""
            if candidate.startswith(self.OPEN):
                self._buffer = candidate[len(self.OPEN):]
                self._phase = "reasoning"
            else:
                self._phase = "content"
                output, self._buffer = self._buffer, ""
                return output
        if self._phase == "reasoning":
            end = self._buffer.find(self.CLOSE)
            if end < 0:
                # Keep only a possible split closing-tag suffix; reasoning text
                # itself can be discarded without retaining an unbounded trace.
                keep = 0
                for size in range(1, min(len(self.CLOSE), len(self._buffer) + 1)):
                    if self._buffer.endswith(self.CLOSE[:size]):
                        keep = size
                self._buffer = self._buffer[-keep:] if keep else ""
                return ""
            output = self._buffer[end + len(self.CLOSE):].lstrip()
            self._buffer = ""
            self._phase = "content"
            return output
        return ""


def _record_compression_fallback(exc: BaseException, message_count: int) -> None:
    exc_type = type(exc).__name__
    with _compression_fallback_lock:
        CONTEXT_COMPRESSION_FALLBACK_COUNTS["total"] += 1
        CONTEXT_COMPRESSION_FALLBACK_COUNTS[exc_type] = (
            CONTEXT_COMPRESSION_FALLBACK_COUNTS.get(exc_type, 0) + 1
        )
    logger.warning(
        "context_compression_fallback exc_type=%s messages=%d detail=%s "
        "(fail-open: serving unfolded history)",
        exc_type, message_count, exc,
    )


_APPEND_ONLY_FOLD_CHARS = 120000  # history_append_only: B2 fold runs only above this many content chars


def _compressed_history_dicts(history_messages: list[OpenAIMessage]) -> list[dict[str, Any]]:
    """Return history dicts, B2-compressed when the flag is on and the history is long.

    Fail-open on compressor error (see ``_record_compression_fallback``): the
    unfolded history is returned, and the fallback is counted and logged.
    """
    from src.features import features as _feat

    unfolded = [_history_message_dict(m) for m in history_messages]
    if not (_feat().context_compression and len(history_messages) > 8):
        return unfolded
    if _feat().history_append_only:
        # Prefix-cache layout (b): the fold re-renders already-sent turns on every request, so it only runs once
        # the history passes a hard size (then it is one deliberate rewrite, not a per-request one).
        if sum(len(str(m.get("content") or "")) for m in unfolded) <= _APPEND_ONLY_FOLD_CHARS:
            return unfolded
    try:
        from src.context_compression import ContextCompressor

        # Fresh copy for the compressor: a compressor that mutates its input
        # before raising must not corrupt the unfolded history we fall back to.
        result = ContextCompressor().compress([_history_message_dict(m) for m in history_messages])
        if result.tool_outputs_summarized > 0 or result.tool_pairs_fixed > 0:
            logger.info(
                "B2 context compression: %d outputs summarized, %d pairs fixed",
                result.tool_outputs_summarized, result.tool_pairs_fixed,
            )
        return result.messages
    except Exception as exc:  # fail-open by policy; made visible, not swallowed
        _record_compression_fallback(exc, len(history_messages))
        return unfolded


def _repl_memrl_kwargs(state: AppState) -> dict[str, Any]:
    """MemRL components for a /v1 REPL, matching the /chat REPL sites.

    Without these a /v1 REPL had no retriever or router, so ``recall()`` fell
    into a broken legacy fallback for every /v1 client (the /chat paths in
    ``chat.py`` and ``chat_pipeline/`` always pass both).
    ``ensure_memrl_initialized`` is idempotent and returns False when the
    ``memrl`` flag is off; then both values are None and the REPL tools
    report their explicit fallback/unavailable results.
    """
    from src.api.services.memrl import ensure_memrl_initialized

    ensure_memrl_initialized(state)
    hybrid_router = state.hybrid_router
    return {
        "retriever": hybrid_router.retriever if hybrid_router is not None else None,
        "hybrid_router": hybrid_router,
    }


def _raise_admission_denied_text(value: str) -> None:
    # Preserve the typed cause before parsing, stripping or executing model text.
    # A model string with the same spelling cannot manufacture backpressure.
    if isinstance(value, AdmissionDeniedText):
        raise value.error


def _sse_error_event(
    *,
    chat_id: str,
    created: int,
    model: str,
    message: str,
    error_type: str,
    status_code: int,
) -> str:
    """Terminal SSE event for a backend failure (HS-OD-2).

    A stream cannot retract its 200 — headers are on the wire before the
    generator runs — so the only honest signal left is the event body. Emitting
    the failure as an ``error`` object rather than as assistant ``content`` is
    what lets a client tell "the model said this" from "the backend broke":
    previously both arrived as content and the stream still closed with
    ``finish_reason: "stop"``, so every downstream harness scored an outage as a
    low-quality generation.

    Mirrors the app-level envelope in ``src/api/__init__.py`` (``error`` /
    ``detail``) and the OpenAI streaming-error convention (``error.message`` /
    ``error.type``), so both kinds of client can key off it.
    """
    if status_code == 503:
        message = f"503 service unavailable: {message}"
    return "data: " + json.dumps(
        {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "error": {
                "message": message,
                "type": error_type,
                "code": status_code,
            },
            "detail": message,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "error"}],
        }
    ) + "\n\n"


@dataclass(frozen=True)
class _OpenAIContentParts:
    text: str
    image_base64: str | None = None


def _parse_image_data_url(url: str) -> str:
    header, sep, payload = url.partition(",")
    header_l = header.lower()
    if sep != "," or not header_l.startswith("data:image/") or ";base64" not in header_l:
        raise ValueError(
            "OpenAI image_url content must use a data:image/...;base64 URL"
        )
    payload = payload.strip()
    try:
        b64decode(payload, validate=True)
    except (Base64Error, ValueError) as exc:
        raise ValueError("OpenAI image_url content contains invalid base64") from exc
    return payload


def _extract_openai_content(content: str | list | None, *, parse_images: bool) -> _OpenAIContentParts:
    """Extract text and, when requested, one data-URL image from OpenAI content."""
    if content is None:
        return _OpenAIContentParts(text="")
    if isinstance(content, str):
        return _OpenAIContentParts(text=content)
    if not isinstance(content, list):
        return _OpenAIContentParts(text="")

    text_parts: list[str] = []
    image_base64: str | None = None
    for part in content:
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        if part_type == "text":
            text = part.get("text", "")
            if isinstance(text, str):
                text_parts.append(text)
            continue
        if part_type != "image_url" or not parse_images:
            continue

        raw_image_url = part.get("image_url")
        if isinstance(raw_image_url, dict):
            url = raw_image_url.get("url")
        else:
            url = raw_image_url
        if not isinstance(url, str) or not url:
            raise ValueError("OpenAI image_url content must include image_url.url")
        if image_base64 is not None:
            raise ValueError("Only one OpenAI image_url part is supported per request")
        image_base64 = _parse_image_data_url(url)

    return _OpenAIContentParts(text=" ".join(text_parts), image_base64=image_base64)


def _extract_text(content: str | list | None) -> str:
    """Extract text from OpenAI content field (string or multipart array)."""
    return _extract_openai_content(content, parse_images=False).text


def _history_message_dict(message: OpenAIMessage) -> dict[str, Any]:
    data: dict[str, Any] = {
        "role": message.role,
        "content": _extract_text(message.content) or "",
    }
    if message.tool_calls:
        data["tool_calls"] = message.tool_calls
    if message.tool_call_id:
        data["tool_call_id"] = message.tool_call_id
    if message.name:
        data["name"] = message.name
    return data


def _tool_function(tool: dict[str, Any]) -> dict[str, Any] | None:
    if tool.get("type") == "function":
        func = tool.get("function")
        return func if isinstance(func, dict) else None
    if "name" in tool:
        return tool
    return None


def _tool_choice_name(tool_choice: str | dict[str, Any] | None) -> str | None:
    if isinstance(tool_choice, str):
        return tool_choice
    if not isinstance(tool_choice, dict):
        return None
    func = tool_choice.get("function")
    if isinstance(func, dict) and isinstance(func.get("name"), str):
        return func["name"]
    if isinstance(tool_choice.get("name"), str):
        return tool_choice["name"]
    return None


def _format_tool_call(tool_call: dict[str, Any]) -> str:
    func = tool_call.get("function") if isinstance(tool_call, dict) else None
    func = func if isinstance(func, dict) else {}
    name = func.get("name") or tool_call.get("name") or "unknown_tool"
    args = func.get("arguments")
    if isinstance(args, (dict, list)):
        args_text = json.dumps(args, sort_keys=True)
    elif isinstance(args, str) and args:
        args_text = args
    else:
        args_text = "{}"
    call_id = tool_call.get("id")
    prefix = f"{call_id}: " if call_id else ""
    return f"{prefix}{name}({args_text})"


def _format_native_tools_for_repl(
    tools: list[dict[str, Any]] | None,
    tool_choice: str | dict[str, Any] | None,
) -> str | None:
    if not tools:
        return None
    choice = _tool_choice_name(tool_choice)
    if choice == "none":
        return None

    lines = [
        "OpenAI native tools were supplied by the caller.",
        "Use the existing REPL bridge to execute function tools as Python code:",
        '  result = CALL("tool_name", arg=value)',
        "Do not invent tool results; call the tool before FINAL when the answer depends on it.",
    ]
    if choice and choice not in {"auto", "none"}:
        lines.append(f"Tool choice policy: {choice}.")
    lines.append("Available function tools:")

    added = 0
    for tool in tools:
        func = _tool_function(tool)
        if not func:
            continue
        name = func.get("name")
        if not isinstance(name, str) or not name:
            continue
        desc = func.get("description")
        params = func.get("parameters")
        suffix = f" - {desc}" if isinstance(desc, str) and desc else ""
        lines.append(f"- {name}{suffix}")
        if isinstance(params, dict) and params:
            lines.append(f"  parameters: {json.dumps(params, sort_keys=True)}")
        added += 1

    if added == 0:
        return None
    return "\n".join(lines)


def _context_parts_from_history(
    history_messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    tool_choice: str | dict[str, Any] | None,
) -> list[str]:
    context_parts: list[str] = []
    for msg in history_messages:
        role = str(msg.get("role", "user"))
        content = str(msg.get("content", ""))
        tool_calls = msg.get("tool_calls")
        if role == "tool":
            label = msg.get("name") or msg.get("tool_call_id") or "tool"
            if content:
                context_parts.append(f"Tool result {label}: {content}")
            continue
        role_label = role.capitalize()
        if content:
            context_parts.append(f"{role_label}: {content}")
        if isinstance(tool_calls, list) and tool_calls:
            calls = "; ".join(
                _format_tool_call(tc) for tc in tool_calls if isinstance(tc, dict)
            )
            if calls:
                context_parts.append(f"{role_label} tool_calls: {calls}")

    native_tools = _format_native_tools_for_repl(tools, tool_choice)
    if native_tools:
        context_parts.append(native_tools)
    return context_parts


def _executed_tool_metadata(repl: Any | None) -> dict[str, Any]:
    """Return request-local internal REPL tool telemetry for OpenAI metadata."""
    if repl is None:
        return {"tools_used": 0, "tools_called": []}

    invocations = list(getattr(repl, "_invoked_tools", None) or [])
    tools_called: list[str] = []
    for invocation in invocations:
        name = getattr(invocation, "tool_name", None) or getattr(invocation, "name", None)
        if isinstance(name, str) and name:
            tools_called.append(name)

    try:
        repl_count = int(getattr(repl, "_tool_invocations", 0) or 0)
    except (TypeError, ValueError):
        repl_count = 0
    return {
        "tools_used": max(repl_count, len(tools_called)),
        "tools_called": tools_called,
    }


def _apply_openai_tool_contract_metadata(
    meta: dict[str, Any],
    *,
    request_tools: list[dict[str, Any]] | None,
    repl: Any | None,
) -> dict[str, Any]:
    tool_meta = _executed_tool_metadata(repl)
    if request_tools is not None:
        meta["native_tool_contract"] = "internal_repl_execution"
        meta["response_tool_calls"] = "not_emitted"
    if request_tools is not None or tool_meta["tools_used"]:
        meta.update(tool_meta)
    return meta


async def _observe_v1_turn_self_check(
    *,
    enabled: bool,
    prompt: str,
    response_text: str,
    role: Any,
    client_mode: bool,
    disable_repl: bool,
    finish_reason: str | None,
    tool_calls_count: int,
    state: AppState,
) -> dict[str, Any] | None:
    """HS-TD-2: observe-only per-turn self-check before /v1 response handback."""
    if not enabled:
        return None
    from src.typed_decisions.self_check import SelfCheckInput, run_turn_self_check_async

    sc = await run_turn_self_check_async(
        SelfCheckInput(
            prompt=prompt,
            response_text=response_text or "",
            role=_role_name(role),
            turn=1,
            mode=("client_tool" if client_mode else "direct" if disable_repl else "repl"),
            finish_reason=finish_reason,
            tool_calls_count=tool_calls_count,
        ),
        checker=getattr(state, "self_check_checker", None),
        force_enable=True,
    )
    return sc.to_dict() if sc is not None else None


# ── HS-4 P0.2: typed request keys ────────────────────────────────────────────
_REQUEST_KEY_FIELDS = (
    "x_session_id",
    "x_client_class",
    "x_user_id",
    "x_memory",
    "x_tool_mode",
    "x_escalation",
    "x_escalation_override",
    "x_force_escalation",
    "x_suppress_escalation",
)


def _request_keys(request: OpenAIChatRequest) -> dict[str, str]:
    """The typed HS-4 keys the caller actually sent (validated by the model).

    A role override the caller sent (x_force_role, x_force_model, x_orchestrator_role)
    is echoed too, verbatim and only when set, so the inference tap records the pin a
    call carried. Without it a harness verify cannot tell a pinned call from an
    unpinned one (HS-19a S4-no-force-pin read request_keys that never held the key).
    A request without an override keeps exactly the keys it had before.
    """
    keys = {
        name: value
        for name in _REQUEST_KEY_FIELDS
        if (value := getattr(request, name, None)) is not None
    }
    for name in _ROLE_OVERRIDE_FIELDS:
        value = getattr(request, name, None)
        if value:
            keys[name] = value
    return keys


def _apply_request_key_metadata(meta: dict[str, Any], request_keys: dict[str, Any]) -> dict[str, Any]:
    """Echo the typed keys. Absent keys leave ``meta`` untouched (golden-pinned)."""
    if request_keys:
        meta["request_keys"] = dict(request_keys)
        if request_keys.get("x_memory") == "on":
            # Recorded, not acted on, until HS-4 P2 (same class as x_max_escalation).
            meta["memory_injection"] = "not_implemented"
    return meta


_OPENCODE_USER_AGENT_MARKER = "opencode"


def _session_guard_trigger(request: OpenAIChatRequest, user_agent: str) -> str | None:
    """Why this request must carry x_session_id, or None if it need not.

    Only agentic-shell requests are guarded: OpenCode (identified by its
    user-agent) and anything using the client-executed tool mode. Other /v1
    clients (Aider, eval harnesses, SDK scripts) are never affected.
    """
    if request.x_tool_mode == "client":
        return "x_tool_mode=client"
    if _OPENCODE_USER_AGENT_MARKER in user_agent.lower():
        return "an OpenCode user-agent"
    return None


def _enforce_client_session_guard(
    request: OpenAIChatRequest,
    http_request: Request,
    subagent_link: SubagentLink | None = None,
) -> None:
    """HS-4 P0.2 guard (flag ``v1_client_session_guard``).

    OpenCode only LOGS a plugin that fails to load, and ``OPENCODE_PURE``
    skips plugins entirely; the session-stamping plugin is what sends
    ``x_session_id``. Refusing here turns a silently missing plugin into a
    visible 422 instead of an unkeyed session.

    HS-16 (only when ``subagent_link`` is given, i.e. flag ``v1_subagent_link``
    is on): a header-resolved session id satisfies the guard for every trigger
    EXCEPT an OpenCode user-agent. A header gives identity, not
    ``x_tool_mode``, so a plugin-less OpenCode turn keeps its 422 rather than
    silently falling into REPL-bridge mode.
    """
    if request.x_session_id is not None:
        return
    from src.features import features as _features

    if not getattr(_features(), "v1_client_session_guard", False):
        return
    user_agent = http_request.headers.get("user-agent", "")
    trigger = _session_guard_trigger(request, user_agent)
    if trigger is None:
        return
    if (
        subagent_link is not None
        and subagent_link.session_id is not None
        and _OPENCODE_USER_AGENT_MARKER not in user_agent.lower()
    ):
        return
    raise HTTPException(
        status_code=422,
        detail=(
            f"x_session_id is required for requests with {trigger} "
            "(is the epyc-orchestrator session plugin loaded?). "
            "Disable with ORCHESTRATOR_V1_CLIENT_SESSION_GUARD=0."
        ),
    )


def _resolve_subagent_link(
    request: OpenAIChatRequest, http_request: Request, *, observe: bool = True
) -> SubagentLink | None:
    """HS-19a stage 1 (flag ``v1_subagent_link``): resolve the parent link.

    Returns None with the flag off, so the route is byte-identical to before.
    Raises 422 for malformed or spoofed ids (see ``v1_subagent_link``).
    """
    from src.features import features as _features

    if not getattr(_features(), "v1_subagent_link", False):
        return None
    return resolve_subagent_link(
        body_session_id=request.x_session_id,
        body_parent_session_id=request.x_parent_session_id,
        body_agent_name=request.x_agent_name,
        headers=http_request.headers,
        observe=observe,
    )


# ── CS-15: opt-in /v1 session-keyed conversation store ───────────────────────
_V1_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@+/=-]*$")


def _v1_session_store_enabled() -> bool:
    """Gate /v1 x_session_id persistence behind ORCHESTRATOR_V1_SESSION_STORE (default OFF)."""
    return env_bool("ORCHESTRATOR_V1_SESSION_STORE", False)


def _v1_session_retention_policy() -> tuple[int | None, float | None]:
    """Read optional /v1 conversation retention overrides from environment."""
    max_turns: int | None = None
    raw_turns = os.environ.get("ORCHESTRATOR_V1_SESSION_MAX_TURNS")
    if raw_turns is not None and raw_turns.strip():
        try:
            parsed_turns = int(raw_turns.strip())
            if parsed_turns > 0:
                max_turns = parsed_turns
        except ValueError:
            logger.warning("Invalid ORCHESTRATOR_V1_SESSION_MAX_TURNS=%r", raw_turns)

    max_age_days: float | None = None
    raw_age = os.environ.get("ORCHESTRATOR_V1_SESSION_MAX_AGE_DAYS")
    if raw_age is not None and raw_age.strip():
        try:
            parsed_age = float(raw_age.strip())
            if math.isfinite(parsed_age) and parsed_age >= 0.0:
                max_age_days = parsed_age
        except ValueError:
            logger.warning("Invalid ORCHESTRATOR_V1_SESSION_MAX_AGE_DAYS=%r", raw_age)

    return max_turns, max_age_days


def _resolve_v1_session_store_id(
    request: OpenAIChatRequest, http_request: Request
) -> str | None:
    """Resolve and validate x_session_id (body or X-Session-Id header) when opt-in store is ON."""
    body_sid = request.x_session_id
    header_sid = http_request.headers.get("x-session-id")
    if header_sid is not None:
        if (
            not header_sid.strip()
            or len(header_sid) > 128
            or not _V1_SESSION_ID_RE.match(header_sid)
        ):
            raise HTTPException(status_code=422, detail="invalid x-session-id header")
    if body_sid is not None and header_sid is not None and body_sid != header_sid:
        raise HTTPException(
            status_code=400, detail="x_session_id does not match x-session-id header"
        )
    return body_sid or header_sid


def _resolve_v1_session_store(state: AppState, http_request: Request) -> Any:
    """Lazily obtain SQLiteSessionStore, honoring FastAPI dependency overrides."""
    app_obj = http_request.scope.get("app")
    if app_obj is not None:
        override = getattr(app_obj, "dependency_overrides", {}).get(dep_session_store)
        if override is not None:
            return override()
    if getattr(state, "session_store", None) is not None:
        return state.session_store
    return dep_session_store()


# ── HS-4 P0.1: client-executed tool mode ─────────────────────────────────────
_CLIENT_FINISH_REASONS = frozenset({"stop", "length", "content_filter"})


def _client_mode_messages(messages: list[OpenAIMessage]) -> list[dict[str, Any]]:
    """Structured history for the backend: roles, tool_calls and tool results kept.

    Multipart text is flattened to a string; image parts are refused (the
    client-mode backend path is text-only for now).
    """
    out: list[dict[str, Any]] = []
    for message in messages:
        content = message.content
        if isinstance(content, list):
            if any(
                isinstance(part, dict) and part.get("type") not in (None, "text")
                for part in content
            ):
                raise ValueError(
                    "x_tool_mode='client' supports text content only; "
                    "remove image parts or use the default tool mode"
                )
            content = _extract_text(content)
        data: dict[str, Any] = {"role": message.role, "content": content}
        if message.tool_calls:
            data["tool_calls"] = message.tool_calls
        if message.tool_call_id:
            data["tool_call_id"] = message.tool_call_id
        if message.name:
            data["name"] = message.name
        # INF-86: an assistant turn the client replays WITH its split-off reasoning
        # must reach the template with it. Dropping it re-renders the turn as an
        # empty <think></think> block and diverges from the tokens llama-server
        # cached when it generated the turn (hybrid-SSM prefix reuse then
        # re-prefills from that turn's start).
        if (
            message.role == "assistant"
            and isinstance(message.reasoning_content, str)
            and message.reasoning_content
        ):
            data["reasoning_content"] = message.reasoning_content
        out.append(data)
    return out


def _normalise_client_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI response shape: id, type=function, function{name, arguments:str}.

    A backend tool call without a function name is a backend failure, not a
    droppable item: skipping it could turn a tool turn into an empty "stop".
    It raises, which the route maps to 502 / a terminal SSE error event.
    """
    normalised: list[dict[str, Any]] = []
    for position, call in enumerate(tool_calls):
        func = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = func.get("name")
        if not isinstance(name, str) or not name:
            raise RuntimeError(
                f"backend returned tool call #{position} without a function name: "
                f"{json.dumps(call, default=str)[:200]}"
            )
        args = func.get("arguments")
        if isinstance(args, (dict, list)):
            args = json.dumps(args)
        elif not isinstance(args, str):
            args = "{}"
        call_id = call.get("id")
        normalised.append(
            {
                "id": call_id if isinstance(call_id, str) and call_id else f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        )
    return normalised


def _clear_request_trace_keys(primitives: Any, request_keys: dict[str, Any]) -> None:
    """Release matching request-owned keys; retain unrelated or rebound trace fields."""
    setter = getattr(primitives, "set_request_trace_keys", None)
    getter = getattr(primitives, "get_request_trace_keys", None)
    if not callable(setter) or not callable(getter):
        return
    current = getter()
    if not isinstance(current, dict):
        return
    remaining = {
        key: value for key, value in current.items()
        if key not in request_keys or value != request_keys[key]
    }
    if remaining != current:
        setter(remaining)


def _run_client_tool_completion(
    primitives: Any,
    request: OpenAIChatRequest,
    messages: list[dict[str, Any]],
    *,
    role: str | Role,
    sampling_kwargs: dict[str, Any],
    on_chunk=None,
) -> tuple[str, list[dict[str, Any]], str, OpenAIUsage]:
    """One backend chat-completions call.

    Returns (content, tool_calls, finish_reason, usage); ``usage`` carries the
    backend's own token counts (see ``_client_usage``).

    Routing: ``role`` is the SAME resolved role the default mode would use
    (x_force_role > x_force_model > x_orchestrator_role > model alias). No REPL and
    no escalation HERE: with flag ``v1_escalation`` the route applies /chat's
    post-answer hooks to the returned answer (``v1_escalation.escalate_answer``).

    Output size: ``llm_call``'s ``output_cap`` (8192-char truncation) does NOT
    apply in client mode; ``max_tokens`` is the only bound.
    """
    # codemode-ab CM-1: per-request tool selection on the DIRECT native path (flag ORCHESTRATOR_TOOL_SELECTOR, default off).
    from src.prompt_builders.tool_selector import select_native_tools_ex

    send_tools, pctx = select_native_tools_ex(request.tools, messages, request.tool_choice, scope=str(role))

    def _call(msgs: list[dict[str, Any]], tools: Any) -> dict[str, Any]:
        return primitives.chat_completion_call(
            msgs,
            role=role,
            tools=tools,
            tool_choice=request.tool_choice,
            n_tokens=request.max_tokens,
            on_chunk=on_chunk,
            **sampling_kwargs,
        )

    result = _call(messages, send_tools)
    tool_calls = _normalise_client_tool_calls(list(result.get("tool_calls") or []))
    content = str(result.get("content") or "")
    usage_total = result.get("usage")
    if pctx is not None:
        # Hardened picker only: server-executed list_tools/search_tools/describe_tool, one re-pick for a hallucinated tool name,
        # and the called_not_selected log. All of it is skipped (pctx is None) when the picker is off or failed open.
        from src.prompt_builders import tool_picker as _tp

        msgs = list(messages)
        repicked = False
        for _step in range(3):
            server = [c for c in tool_calls if c["function"]["name"] in _tp.SERVER_TOOLS]
            if server and len(server) < len(tool_calls):  # mixed: the client's calls win, server calls are dropped
                tool_calls = [c for c in tool_calls if c not in server]
                break
            if server:  # only server tools: execute them here and let the model continue
                msgs.append({"role": "assistant", "content": content or None, "tool_calls": tool_calls})
                for c in server:
                    try:
                        a = json.loads(c["function"]["arguments"] or "{}")
                    except ValueError:
                        a = {}
                    msgs.append({"role": "tool", "tool_call_id": c["id"],
                                 "content": _tp.execute_server_tool(c["function"]["name"], a if isinstance(a, dict) else {}, pctx)})
            else:
                allowed = {_tp_name(t) for t in pctx.original}
                unknown = [c["function"]["name"] for c in tool_calls if c["function"]["name"] not in allowed]
                if not unknown or repicked:
                    break
                repicked = True  # tool-not-found: re-pick ONCE server-side with the failed name, add to the frozen set, retry
                _tp.frozen_add(pctx.key, pctx.repick(" ".join(unknown)))
            send_tools = _tp.rebuild_tools(pctx)
            result = _call(msgs, send_tools)
            tool_calls = _normalise_client_tool_calls(list(result.get("tool_calls") or []))
            content = str(result.get("content") or "")
            usage_total = _sum_usage(usage_total, result.get("usage"))
        tool_calls = [c for c in tool_calls if c["function"]["name"] not in _tp.SERVER_TOOLS]  # the client cannot run these
        _tp.record_outcome(pctx, [c["function"]["name"] for c in tool_calls])
    if tool_calls:
        finish_reason = "tool_calls"
    else:
        finish_reason = str(result.get("finish_reason") or "stop")
        if finish_reason not in _CLIENT_FINISH_REASONS:
            finish_reason = "stop"
    return content, tool_calls, finish_reason, _client_usage(usage_total)


def _tp_name(tool: Any) -> str | None:
    fn = tool.get("function") if isinstance(tool, dict) else None
    return fn.get("name") if isinstance(fn, dict) else None


def _sum_usage(a: Any, b: Any) -> Any:
    """Sum the integer token counts of two backend usage dicts (picker re-calls); anything else keeps ``b``."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return b
    out = dict(b)
    for k in ("prompt_tokens", "completion_tokens", "cached_tokens"):
        x, y = a.get(k), b.get(k)
        if isinstance(x, int) and isinstance(y, int):
            out[k] = x + y
    return out


def _token_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _client_usage(backend_usage: Any) -> OpenAIUsage:
    """HS-4 P0.4: OpenAI ``usage`` from the backend's OWN counts.

    ``prompt_tokens`` / ``completion_tokens`` / ``cached_tokens`` are what
    llama-server reported for this call (the same numbers the inference tap
    records as ``server_terminal``). Missing usage is explicitly unknown.
    """
    usage = backend_usage if isinstance(backend_usage, dict) else {}
    prompt_tokens = _token_count(usage.get("prompt_tokens"))
    completion_tokens = _token_count(usage.get("completion_tokens"))
    cached_tokens = _token_count(usage.get("cached_tokens"))
    complete = prompt_tokens is not None and completion_tokens is not None
    return OpenAIUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens if complete else None,
        usage_status="reported" if complete else "unknown",
        usage_provenance=["server_reported"] if prompt_tokens is not None or completion_tokens is not None else [],
        prompt_tokens_details=(
            {"cached_tokens": cached_tokens} if cached_tokens is not None else None
        ),
    )


def _default_usage(
    prompt: str, total_tokens: int, response_text: str, primitives: Any
) -> OpenAIUsage:
    """Complete request usage from per-call records, including nested calls.

    The route's synthetic response (no primitives) is the only fallback that
    can estimate. An unmetered real/vision path stays explicitly unknown.
    """
    getter = getattr(primitives, "get_request_usage", None)
    if callable(getter):
        summary = getter()
        if isinstance(summary, dict):
            return OpenAIUsage(**summary)
    if primitives is not None:
        return OpenAIUsage()
    prompt_tokens = len(prompt) // 4
    completion_tokens = len(response_text) // 4
    return OpenAIUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        usage_status="estimated", usage_provenance=["estimated"],
    )


def _stream_include_usage(request: OpenAIChatRequest) -> bool:
    options = request.stream_options
    return isinstance(options, dict) and options.get("include_usage") is True


def _apply_client_tool_contract_metadata(
    meta: dict[str, Any], tool_calls: list[dict[str, Any]]
) -> dict[str, Any]:
    meta["native_tool_contract"] = "client_execution"
    meta["response_tool_calls"] = "emitted" if tool_calls else "none"
    meta["tool_calls_emitted"] = [call["function"]["name"] for call in tool_calls]
    return meta


def _combined_prompt_with_context(prompt: str, context: str | None) -> str:
    if context:
        return f"{context}\n\nUser: {prompt}"
    return prompt


def _direct_call_prompt(prompt: str, role: str | Role, registry: Any) -> str:
    """The x_disable_repl direct call's prompt: /chat's direct-stage contract.

    A role whose backend speaks ``/completion`` gets NO server-side chat
    template, so the orchestrator must wrap the turn itself (as /chat's
    direct stage does, chat.py); a ``/v1/chat/completions`` role is templated
    by llama-server --jinja and must stay bare. The caller passes
    ``skip_suffix=True`` with this prompt: the registry's
    ``system_prompt_suffix`` appended AFTER the user's text reads as a
    continuation (a raw completion echoes it) or as a second user request.
    Before this, the direct call sent the bare question + suffix to
    ``/completion`` for every thinking-on role (the :8083 27B's
    architect_critic / coder_escalation / ingest_long_context).
    """
    from src.chat_completions_roles import chat_completions_roles

    role_name = _role_name(role)
    if role_name in chat_completions_roles():
        return prompt
    from src.api.routes.chat_utils import apply_chat_template_for_role

    return apply_chat_template_for_role(role_name, prompt, registry=registry)


_LEADING_THINK_RE = re.compile(r"\A\s*<think>(.*?)</think>\s*", re.DOTALL)


def _split_leading_reasoning(text: str) -> tuple[str | None, str]:
    """Split a leading, CLOSED ``<think>...</think>`` block off a direct answer.

    The ``/completion`` lane does no reasoning parsing (llama-server fills
    ``reasoning_content`` only on /v1/chat/completions), so a thinking-on
    role's reasoning arrives inline. Returns ``(reasoning, answer)``; an
    unclosed or non-leading block is left in the answer untouched.
    """
    match = _LEADING_THINK_RE.match(text or "")
    if match is None:
        return None, text
    return match.group(1).strip(), text[match.end():]


def _last_call_reasoning(primitives: Any) -> str | None:
    """RI-23: the server-split ``reasoning_content`` of the primitives' last call, or None.

    Present only when ``thinking_roles_chat_lane`` is on and the call ran on the
    /v1/chat/completions lane (the primitives layer records it in the inference meta only
    then), so flag-off responses are unchanged. Read immediately after the call, in the
    same context, before anything else can make another call.
    """
    getter = getattr(primitives, "get_last_inference_meta", None)
    if not callable(getter):
        return None
    try:
        meta = getter()
    except Exception:
        return None
    if not isinstance(meta, dict):
        return None
    reasoning = meta.get("reasoning_content")
    return reasoning if isinstance(reasoning, str) and reasoning.strip() else None


def _sampling_kwargs(request: OpenAIChatRequest) -> dict[str, Any]:
    """Return only caller-explicit sampling controls for downstream inference."""
    explicit_fields = getattr(request, "model_fields_set", set())
    kwargs: dict[str, Any] = {}
    if "temperature" in explicit_fields:
        kwargs["temperature"] = request.temperature
    if request.seed is not None:
        kwargs["seed"] = request.seed
    if request.top_p is not None:
        kwargs["top_p"] = request.top_p
    if request.top_k is not None:
        kwargs["top_k"] = request.top_k
    return kwargs


def _unsupported_vision_sampling_field(request: OpenAIChatRequest) -> str | None:
    """Return the first explicit sampling control the vision path cannot honor."""
    explicit_fields = getattr(request, "model_fields_set", set())
    for field in ("temperature", "top_p", "top_k", "seed", "max_tokens"):
        if field not in explicit_fields:
            continue
        # Explicit null on optional controls has no effect and is not forwarded.
        if getattr(request, field) is None:
            continue
        return field
    return None


def _sampling_metadata(sampling_kwargs: dict[str, Any]) -> dict[str, Any]:
    if not sampling_kwargs:
        return {}
    return {"sampling": dict(sorted(sampling_kwargs.items()))}


_REPL_PER_CALL_CEILING = 1024
_REPL_SAFETY_MAX_TURNS = 5


def _explicit_repl_max_tokens_enabled() -> bool:
    """Return True when HS-OD-4 explicit cumulative REPL token-budget contract is on."""
    from src.features import features as _features

    return bool(getattr(_features(), "explicit_repl_max_tokens_contract", False))


def _read_known_completion_tokens(primitives: Any) -> int | None:
    """Return confirmed cumulative completion tokens for this request, or None if unknown.

    Per HS-OD-4 Option A, absent, partial, pending, censored, or ``unknown`` usage
    never collapses to zero so unknown accounting cannot authorize extra turns or
    falsely report budget exhaustion.
    """
    getter = getattr(primitives, "get_request_usage", None)
    if not callable(getter):
        return None
    summary = getter()
    if not isinstance(summary, dict):
        return None
    if summary.get("usage_status") == "unknown":
        return None
    calls = summary.get("calls")
    if isinstance(calls, list):
        if not calls:
            return None
        for call in calls:
            if not isinstance(call, dict):
                return None
            if call.get("pending") or call.get("censored"):
                return None
            if _token_count(call.get("completion_tokens")) is None:
                return None
    return _token_count(summary.get("completion_tokens"))


@dataclass
class _ReplBudgetState:
    """Per-request model-generation token budget tracker for default text REPL mode."""

    total_budget: int
    explicit_contract: bool
    max_turns: int
    initial_n_tokens: int
    per_turn_n_tokens: list[int]
    turns_executed: int = 0
    consumed_tokens: int | None = None
    remaining_tokens: int | None = None
    status: str = "legacy"

    @classmethod
    def for_request(
        cls, request: OpenAIChatRequest, *, explicit_contract: bool
    ) -> "_ReplBudgetState":
        if not explicit_contract:
            max_turns = request.max_tokens // 500 if request.max_tokens else 3
            max_turns = min(max(max_turns, 1), 5)
            return cls(
                total_budget=int(request.max_tokens),
                explicit_contract=False,
                max_turns=max_turns,
                initial_n_tokens=_REPL_PER_CALL_CEILING,
                per_turn_n_tokens=[],
                status="legacy",
            )
        total_budget = int(request.max_tokens)
        initial_n_tokens = min(total_budget, _REPL_PER_CALL_CEILING)
        return cls(
            total_budget=total_budget,
            explicit_contract=True,
            max_turns=_REPL_SAFETY_MAX_TURNS,
            initial_n_tokens=initial_n_tokens,
            per_turn_n_tokens=[],
            remaining_tokens=total_budget,
            status="within_budget",
        )

    def next_call_n_tokens(self, primitives: Any) -> tuple[int | None, str | None]:
        """Return ``(n_tokens, stop_reason)`` for the next outer REPL generation call."""
        if not self.explicit_contract:
            self.per_turn_n_tokens.append(_REPL_PER_CALL_CEILING)
            return _REPL_PER_CALL_CEILING, None

        if self.turns_executed == 0:
            known = _read_known_completion_tokens(primitives)
            if known is not None:
                self.consumed_tokens = known
                remaining = self.total_budget - known
                self.remaining_tokens = max(0, remaining)
                if remaining <= 0:
                    self.status = "exhausted"
                    return None, "length"
                n_tokens = min(remaining, _REPL_PER_CALL_CEILING)
            else:
                n_tokens = self.initial_n_tokens
            self.per_turn_n_tokens.append(n_tokens)
            return n_tokens, None

        known = _read_known_completion_tokens(primitives)
        if known is None:
            self.remaining_tokens = None
            self.status = "unknown_usage"
            return None, "unknown_usage"

        self.consumed_tokens = known
        remaining = self.total_budget - known
        self.remaining_tokens = max(0, remaining)
        if remaining <= 0:
            self.status = "exhausted"
            return None, "length"
        n_tokens = min(remaining, _REPL_PER_CALL_CEILING)
        self.per_turn_n_tokens.append(n_tokens)
        return n_tokens, None

    def settle_after_turn(self, primitives: Any, *, is_final: bool) -> str:
        """Update post-turn accounting and return the resulting ``finish_reason``."""
        self.turns_executed += 1
        if not self.explicit_contract:
            return "stop"

        known = _read_known_completion_tokens(primitives)
        if known is not None:
            self.consumed_tokens = known
            self.remaining_tokens = max(0, self.total_budget - known)
        else:
            self.remaining_tokens = None

        if is_final:
            self.status = "answered"
            return "stop"
        if known is None:
            self.status = "unknown_usage"
            return "stop"
        if self.remaining_tokens == 0:
            self.status = "exhausted"
            return "length"
        if self.turns_executed >= self.max_turns:
            self.status = "max_turns_reached"
        else:
            self.status = "within_budget"
        return "stop"


def _repl_token_contract_metadata(
    request: OpenAIChatRequest,
    *,
    budget_state: _ReplBudgetState | None = None,
) -> dict[str, Any]:
    """Report outer-turn token limits (legacy turn-count vs explicit HS-OD-4 budget)."""
    explicit = "max_tokens" in request.model_fields_set
    if budget_state is not None and budget_state.explicit_contract:
        effective_n_tokens = budget_state.initial_n_tokens
        semantics = "cumulative_generation_budget"
        return {
            "max_tokens_semantics": semantics,
            "effective_n_tokens": effective_n_tokens,
            "max_turns": budget_state.max_turns,
            "token_budget": {
                "requested": request.max_tokens if explicit else None,
                "effective_value": request.max_tokens,
                "effective_source": "request" if explicit else "schema_default",
                "interpretation": semantics,
                "max_tokens_semantics": semantics,
                "effective_n_tokens": effective_n_tokens,
                "max_turns": budget_state.max_turns,
                "per_outer_generation_limit": _REPL_PER_CALL_CEILING,
                "total_generation_limit": request.max_tokens,
                "turns_executed": budget_state.turns_executed,
                "per_turn_n_tokens": list(budget_state.per_turn_n_tokens),
                "consumed_tokens": budget_state.consumed_tokens,
                "remaining_tokens": budget_state.remaining_tokens,
                "budget_status": budget_state.status,
            },
        }
    return {"token_budget": {
        "requested": request.max_tokens if explicit else None,
        "effective_value": request.max_tokens,
        "effective_source": "request" if explicit else "schema_default",
        "interpretation": "turn_count_input",
        "max_turns": min(max(request.max_tokens // 500, 1), 5),
        "per_outer_generation_limit": 1024,
        "total_generation_limit": None,
    }}


def _role_name(role: str | Role) -> str:
    return role.value if isinstance(role, Role) else str(role)


def _plan_escalation(
    request: OpenAIChatRequest,
    role: object,
    *,
    flag_on: bool,
    image_input: bool,
    request_keys: dict[str, Any],
    max_escalation: str | None = None,
) -> V1EscalationPlan | None:
    """TE-1 / HG-5: None unless escalation or H3 override/safety context was sent."""
    override_requested = normalize_escalation_override(
        getattr(request, "x_escalation_override", None),
        force_escalation=getattr(request, "x_force_escalation", None),
        suppress_escalation=getattr(request, "x_suppress_escalation", None),
        legacy_x_escalation=request.x_escalation,
    )
    explicit_override_sent = any(
        getattr(request, name, None) is not None
        for name in ("x_escalation_override", "x_force_escalation", "x_suppress_escalation")
    )
    plan = plan_v1_escalation(
        flag_on=flag_on,
        requested=request.x_escalation,
        role=role,
        role_override=any(getattr(request, name, None) for name in _ROLE_OVERRIDE_FIELDS),
        image_input=image_input,
        override_requested=override_requested,
        action_context=getattr(request, "x_action_context", None),
        verifier_disagreement=getattr(request, "x_verifier_disagreement", None),
        explicit_override_sent=explicit_override_sent,
    )
    if plan is not None:
        plan.base_trace_keys = dict(request_keys)
        if max_escalation is not None and plan.enabled and plan.mandatory_escalation_reason is None:
            from src.api.routes.v1_routing_parity import escalation_target_exceeds_max_escalation

            if escalation_target_exceeds_max_escalation(plan.quality_escalation_role, max_escalation):
                plan.enabled = False
                plan.disabled_reason = f"max_escalation_cap:{max_escalation}"
                if plan.override_requested == "force":
                    plan.override_applied = False
                    plan.override_refused_reason = plan.disabled_reason
    return plan


def _escalated_client_usage(
    usage: OpenAIUsage | None, plan: V1EscalationPlan | None
) -> OpenAIUsage | None:
    """Client-mode usage plus the escalation calls' own server counts (TE-1).

    The default path already sums every call of the request; client mode reports
    the one backend call, so an escalated answer adds its calls here.
    """
    if usage is None or plan is None or not plan.fired:
        return usage
    if usage.prompt_tokens is None or usage.completion_tokens is None:
        return OpenAIUsage()
    extra_prompt, extra_completion = plan.usage_delta()
    prompt_tokens = usage.prompt_tokens + extra_prompt
    completion_tokens = usage.completion_tokens + extra_completion
    return OpenAIUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=usage.prompt_tokens_details,
    )


def _escalation_stage(
    *,
    client_mode: bool,
    client_tool_calls: list[dict[str, Any]],
    image_input: bool,
    disable_repl: bool,
    repl_final_answered: bool,
) -> str | None:
    """Which /chat post-answer stage a finished /v1 answer maps to (TE-1).

    Client mode and x_disable_repl are one direct completion -> /chat's direct
    stage; a FINAL answer of the REPL bridge -> /chat's REPL stage. A tool-call
    turn, image input and an unfinished REPL loop are not answers: no stage.
    """
    if client_mode:
        return None if client_tool_calls else STAGE_DIRECT
    if image_input:
        return None
    if disable_repl:
        return STAGE_DIRECT
    return STAGE_REPL if repl_final_answered else None


async def _escalate_v1_answer(
    plan: V1EscalationPlan | None,
    stage: str | None,
    *,
    answer: str,
    question: str,
    direct_prompt: str,
    primitives: Any,
    state: AppState,
    chat_id: str,
) -> str:
    """Run /chat's post-answer hooks off the event loop; no-op when not enabled."""
    if plan is not None and plan.strict_capture is not None:
        plan.strict_capture["stage"] = stage
    if plan is not None and plan.enabled and plan.force:
        if not answer.strip() or answer.lstrip().startswith("[ERROR"):
            plan.enabled = False
            plan.disabled_reason = "force_requires_completed_direct_answer"
            plan.override_refused_reason = plan.override_refused_reason or plan.disabled_reason
        elif stage is None:
            plan.enabled = False
            plan.disabled_reason = "force_requires_completed_direct_answer"
            plan.override_refused_reason = plan.override_refused_reason or plan.disabled_reason
        elif stage != STAGE_DIRECT:
            plan.enabled = False
            plan.disabled_reason = "force_requires_direct_stage"
            plan.override_refused_reason = plan.override_refused_reason or plan.disabled_reason
    if plan is None or not plan.enabled or stage is None or primitives is None:
        return answer
    return await asyncio.to_thread(
        escalate_answer,
        plan,
        stage=stage,
        answer=answer,
        question=question,
        direct_prompt=direct_prompt,
        primitives=primitives,
        state=state,
        task_id=chat_id,
    )


async def _run_openai_vision_completion(
    *,
    prompt: str,
    context: str | None,
    image_base64: str,
    role: str | Role,
    primitives: Any,
    state: AppState,
    task_id: str,
) -> str:
    from src.api.models import ChatRequest
    from src.api.routes.chat_vision import _handle_vision_request

    role_id = _role_name(role)
    force_server = role_id if role_id in {"worker_vision", "vision_escalation"} else None
    vision_prompt = _combined_prompt_with_context(prompt or "Describe the image.", context)
    vision_request = ChatRequest(
        prompt=vision_prompt,
        mock_mode=False,
        real_mode=True,
        role=role_id,
        image_base64=image_base64,
    )
    return await _handle_vision_request(
        vision_request,
        primitives,
        state,
        task_id=task_id,
        force_server=force_server,
    )


COMPATIBILITY_MODEL_ALIASES = ("orchestrator", "architect", "worker")

# `model` values an OpenAI client sends that mean "let the orchestrator route":
# they resolve to the frontdoor. This is the `model`-field path only (HS-OD-7
# leaves it alone); the explicit override fields take ROLES, not model names.
FRONTDOOR_MODEL_ALIASES = ("orchestrator", "gpt-4", "gpt-3.5-turbo", "claude-3")

# HS-OD-7: the compatibility aliases /v1/models advertises are legal override
# values, so they must resolve to the role they stand for. `worker` shares
# `worker_general`'s server URL byte-for-byte; the other two resolved to NO
# backend before this map existed (they died at `server_urls.get(role, "")`).
_COMPATIBILITY_ALIAS_ROLES: dict[str, Role] = {
    "orchestrator": Role.FRONTDOOR,
    "architect": Role.ARCHITECT_GENERAL,
    "worker": Role.WORKER_GENERAL,
}

# The explicit role-override fields, highest precedence first (HS-OD-3).
# `x_force_model` is the deprecated alias of `x_force_role`; the request model
# already refused the two-different-values case with a 422.
_ROLE_OVERRIDE_FIELDS = ("x_force_role", "x_force_model", "x_orchestrator_role")


def _canonical_role_name(role: str) -> str:
    canonical = normalize_ingress_role(role)
    if isinstance(canonical, Role):
        return canonical.value
    return str(canonical)


def _servable_role_names() -> set[str]:
    """Role names a request may be routed to.

    The union of what ``/v1/models`` lists (live stack truth, canonicalised)
    and the role->server map the backend lookup itself consults
    (``server_urls.get(role, "")`` in ``llm_primitives/inference.py``). A
    value outside this set would have died at that lookup; a value inside it
    resolves exactly as before.
    """
    from src.config import get_config

    names = set(available_roles())
    try:
        names.update(get_config().server_urls.as_dict())
    except Exception as exc:  # degraded config: /v1/models truth still applies
        logger.debug("Could not load server_urls for role validation: %s", exc)
    return names


def normalize_override_role(value: str) -> object:
    """Normalise an explicit role-override value (never the ``model`` field).

    Ingress aliases (``worker_coder`` -> ``worker_general``) and legacy Role
    aliases (``coder`` -> ``coder_escalation``) go through
    ``normalize_ingress_role`` exactly as before; the ``/v1/models``
    compatibility aliases resolve to the role they advertise.
    """
    role = normalize_ingress_role(value)
    if isinstance(role, str):
        return _COMPATIBILITY_ALIAS_ROLES.get(role, role)
    return role


def _resolve_role_override(request: OpenAIChatRequest) -> object | None:
    """Return the normalised, validated role override, or None if none was set.

    Precedence: x_force_role > x_force_model (deprecated alias) >
    x_orchestrator_role. Every override is validated AFTER normalisation
    against ``_servable_role_names()``; an unknown value is refused with a 422
    naming the field and pointing at ``/v1/models`` (HS-OD-7) instead of
    reaching the backend lookup as a silent miss.
    """
    if request.x_force_model:
        logger.warning(
            "x_force_model is deprecated on /v1/chat/completions; send the role as "
            "x_force_role instead (HS-OD-3). value=%r",
            request.x_force_model,
        )
    for field in _ROLE_OVERRIDE_FIELDS:
        value = getattr(request, field)
        if not value:
            continue
        role = normalize_override_role(value)
        role_name = role.value if isinstance(role, Role) else str(role)
        if role_name not in _servable_role_names():
            raise HTTPException(
                status_code=422,
                detail=(
                    f"{field}={value!r} does not name a servable role; legal values are "
                    "the ids listed by GET /v1/models (HS-OD-7)"
                ),
            )
        return role
    return None


def _degraded_available_roles() -> list[str]:
    """Return degraded concrete roles when generated stack priors are absent.

    Concrete live roles intentionally do not fall back to stack_manifest
    constants here; those are launch inputs, not the /v1/models truth source.
    ``available_roles()`` still exposes compatibility aliases in degraded mode.
    """
    return []


def _ordered_live_role_ids(records: dict[str, dict]) -> list[str]:
    return [
        role
        for role, _record in sorted(
            records.items(),
            key=lambda item: (
                0 if item[0] == "frontdoor" else 1,
                stack_prior_primary_port(stack_prior_serving(item[1])) or 1_000_000,
                item[0],
            ),
        )
    ]


def _live_stack_role_ids() -> list[str]:
    """Read deployed role IDs from the generated stack-priors contract."""
    try:
        records = live_stack_role_records()
    except Exception as exc:
        logger.debug("Could not load stack priors for OpenAI models list: %s", exc)
        return []

    return _ordered_live_role_ids(records)


def available_roles() -> list[str]:
    """Return OpenAI-compatible model IDs from live stack truth plus aliases."""
    role_ids = [_canonical_role_name(role) for role in (_live_stack_role_ids() or _degraded_available_roles())]
    return list(dict.fromkeys([*COMPATIBILITY_MODEL_ALIASES, *role_ids]))


def _model_info(role: str) -> OpenAIModelInfo:
    """Model entry carrying the role's live per-request context length.

    Clients (opencode) size compaction from this instead of a hand-edited
    config limit that silently diverges from the server's -c/-np/--kv-unified.
    """
    context_length = None
    try:
        from src.backends.context_limits import get_context_limit_resolver

        limit = get_context_limit_resolver().limit_for_role(role)
        if limit is not None:
            context_length = int(limit.per_request_n_ctx)
    except Exception:
        logger.debug("context_length lookup failed for %s", role, exc_info=True)
    return OpenAIModelInfo(id=role, context_length=context_length, max_model_len=context_length)


@router.get("/models", response_model=OpenAIModelsResponse, response_model_exclude_none=True)
async def list_models() -> OpenAIModelsResponse:
    """List available models (roles) in OpenAI format, with context_length."""
    roles = available_roles()
    infos = await asyncio.to_thread(lambda: [_model_info(role) for role in roles])
    return OpenAIModelsResponse(data=infos)


async def _execute_repl_turn(repl: REPLEnvironment, code: str) -> Any:
    """Execute one /v1 REPL turn, rescuing an unquoted one-word ``FINAL(OK)``.

    This loop never feeds ``last_error`` back into the next root prompt, so a
    ``FINAL(OK)`` NameError replayed identically every turn and the request
    returned ``""`` with ``finish_reason=stop`` (bare "OK"/"yes"/"Done" replies
    were dropped while "hello" — emitted quoted — survived). See
    :func:`rescue_bare_name_final` for the exact, narrow trigger.
    Runs off the event loop (A1-01) under the graph's wait_for timeout: the REPL's
    SIGALRM timeout only works on the main thread.
    """
    from src.graph.helpers import _execute_repl_with_timeout

    result = await _execute_repl_with_timeout(repl, code)
    if not result.is_final:
        rescued = rescue_bare_name_final(code, result.error)
        if rescued is not None:
            logger.info("Bare-name FINAL rescue: %r -> %r", code.strip(), rescued)
            result = await _execute_repl_with_timeout(repl, rescued)
    return result


def _llm_call_with_reasoning(primitives: Any, *args: Any, **kwargs: Any) -> tuple[str, str | None]:
    """``llm_call`` plus its RI-23 reasoning, read in the call's own (worker-thread) context (A1-01)."""
    text = primitives.llm_call(*args, **kwargs)
    return text, _last_call_reasoning(primitives)


@router.post("/chat/completions", response_model=None)
@closes_lanes
async def openai_chat_completions(
    request: OpenAIChatRequest,
    http_request: Request,
    state: AppState = Depends(dep_app_state),
):
    """OpenAI-compatible chat completions endpoint.

    Supports both streaming and non-streaming modes.
    The 'model' field maps to orchestrator roles:
    - orchestrator: Auto-routing via frontdoor
    - frontdoor: Direct to frontdoor
    - coder: Direct to coder specialist
    - etc.

    For Aider integration:
    - Configure ~/.aider.conf.yml with openai-api-base: http://localhost:8000/v1
    - Aider will use this endpoint for all LLM calls
    """

    # HS-16 lifecycle control packet. It is intentionally handled before prompt
    # parsing, role resolution, scheduling, or inference. The feature flag keeps
    # the release behavior opt-in alongside the observed session registry.
    if request.x_session_final:
        # Resolve identity and precedence without touching the live tree: a final
        # packet may refer to an unknown or already-expired session.
        subagent_link = _resolve_subagent_link(request, http_request, observe=False)
        if subagent_link is not None:
            if subagent_link.session_id is None:
                raise HTTPException(status_code=422, detail="x_session_final requires a session id")
            get_registry().end(
                subagent_link.session_id,
                event=request.x_session_end_event or "final",
            )
        return OpenAIChatResponse(
            model=request.model,
            choices=[OpenAIChoice(message=OpenAIMessage(role="assistant", content=""), finish_reason="stop")],
            usage=OpenAIUsage(),
        )

    # TOC-WRITER-HOOKS-1: shell-compaction control packet (OpenCode ``session.compacted``).
    # Like x_session_final it is answered before prompt parsing and never reaches inference.
    if request.x_session_compacted:
        session_id = request.x_session_id or http_request.headers.get("x-session-id")
        if not session_id or len(session_id) > 128:
            raise HTTPException(status_code=422, detail="x_session_compacted requires a session id")
        from src.graph import trajectory_artifact

        trajectory_artifact.note_shell_compaction_session(session_id)
        return OpenAIChatResponse(
            model=request.model,
            choices=[OpenAIChoice(message=OpenAIMessage(role="assistant", content=""), finish_reason="stop")],
            usage=OpenAIUsage(),
        )

    # Extract the last user message as the prompt
    user_messages = [m for m in request.messages if m.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="No user message provided")

    try:
        prompt_parts = _extract_openai_content(user_messages[-1].content, parse_images=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    prompt = prompt_parts.text

    if (
        request.x_disable_repl
        and request.x_tool_mode != "client"
        and _format_native_tools_for_repl(request.tools, request.tool_choice)
    ):
        raise HTTPException(
            status_code=422,
            detail=(
                "tools cannot be used with x_disable_repl=true because no tool executor is "
                "available"
            ),
        )

    if prompt_parts.image_base64:
        unsupported_sampling_field = _unsupported_vision_sampling_field(request)
        if unsupported_sampling_field is not None:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"'{unsupported_sampling_field}' is not supported for image (vision) "
                    "requests"
                ),
            )

    # Build conversation context from message history
    # B2: Apply context compression on structured messages before flattening.
    # Runs once here, so BOTH the streaming and non-streaming branches below
    # share the same (visible) fail-open fallback.
    history_messages = list(request.messages[:-1])
    history_messages_dicts = _compressed_history_dicts(history_messages)

    context_parts = _context_parts_from_history(
        history_messages_dicts,
        request.tools,
        request.tool_choice,
    )
    context = "\n\n".join(context_parts) if context_parts else None

    # Escalation cap and REPL disable flags — pass through to metadata
    max_escalation = request.x_max_escalation
    disable_repl = request.x_disable_repl
    sampling_kwargs = _sampling_kwargs(request)

    # HS-4 P0.2 typed keys; HS-4 P0.1 client-executed tool mode.
    request_keys: dict[str, Any] = _request_keys(request)
    client_mode = request.x_tool_mode == "client"
    # HS-19a stage 1: record-only parent link (None while the flag is off).
    subagent_link = _resolve_subagent_link(request, http_request)
    if subagent_link is not None:
        request_keys = subagent_link.request_keys(request_keys)
    _enforce_client_session_guard(request, http_request, subagent_link)
    client_messages: list[dict[str, Any]] = []
    if client_mode:
        if prompt_parts.image_base64:
            raise HTTPException(
                status_code=400,
                detail="x_tool_mode='client' does not support image input yet",
            )
        try:
            client_messages = _client_mode_messages(request.messages)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    chat_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    created = int(time.time())
    # A1-M1: set on client disconnect or stream close; read by every model call below.
    cancel_event = threading.Event()

    # Determine if we should use real inference
    # Real mode requires: registry loaded AND mock_mode disabled via env
    from src.features import features
    from src.config import get_config

    f = features()
    use_real_mode = (
        state.registry is not None and not f.mock_mode  # Respect mock_mode feature flag
    )
    parity_on = bool(getattr(f, "v1_chat_routing_parity", False))
    parity_decision = None

    # Map model to role — x_force_role > x_force_model (deprecated alias) >
    # x_orchestrator_role > model field. Overrides are validated (422) in
    # _resolve_role_override; the `model` field keeps its own alias handling.
    role = _resolve_role_override(request)
    if parity_on and request.x_max_escalation is not None:
        from src.api.routes.v1_routing_parity import validate_max_escalation

        validate_max_escalation(request.x_max_escalation)

    if role is None:
        if parity_on and request.model == "orchestrator":
            from src.api.routes.v1_routing_parity import resolve_v1_chat_parity_route
            from src.backends.prompt_layout import normalize_source

            history_only_parts = _context_parts_from_history(
                history_messages_dicts,
                None,
                None,
            )
            history_context = "\n\n".join(history_only_parts)
            has_repl_tools = bool(
                _format_native_tools_for_repl(request.tools, request.tool_choice)
            )
            parity_decision = await resolve_v1_chat_parity_route(
                request=request,
                prompt=prompt,
                history_context=history_context,
                image_base64=prompt_parts.image_base64,
                use_real_mode=use_real_mode,
                client_mode=client_mode,
                has_repl_tools=has_repl_tools,
                chat_id=chat_id,
                state=state,
                x_request_source=normalize_source(
                    http_request.headers.get("x-request-source")
                ),
            )
            role = parity_decision.role
            disable_repl = parity_decision.disable_repl
        elif request.model in FRONTDOOR_MODEL_ALIASES:
            role = Role.FRONTDOOR
        else:
            role = normalize_ingress_role(request.model)

    # Parked role (GPU lent to AutoKernel, src/runtime/gpu_window.py): an explicit
    # 503 role_parked (app-level handler) before any work, and a preempt request
    # so this real request starts the drain. Not parked = one cached stat.
    from src.runtime import gpu_window

    gpu_window.refuse_if_parked(
        _role_name(role),
        request_id=http_request.headers.get("x-request-id"),
        caller={"source": "v1_chat_completions", "role": _role_name(role)},
    )

    if subagent_link is not None:
        log_subagent_link(
            getattr(state, "progress_logger", None),
            subagent_link,
            chat_id=chat_id,
            user_id=request.x_user_id,
        )
    # HS-TD-1: Pre-dispatch closed-set risk/intent classification (non-gating, default off).
    predispatch_telemetry: dict[str, Any] | None = None
    if bool(getattr(f, "predispatch_risk_classifier", False)):
        from src.typed_decisions.predispatch_classifier import (
            classify_predispatch,
            record_predispatch_telemetry,
        )

        _pd_result = classify_predispatch(
            prompt=prompt,
            context=context or "",
            tools=request.tools,
            tool_mode=request.x_tool_mode,
            disable_repl=disable_repl,
            tool_choice=request.tool_choice,
        )
        predispatch_telemetry = _pd_result.telemetry()
        record_predispatch_telemetry(
            _pd_result,
            route="/v1/chat/completions",
            session_id=str(request.x_session_id or http_request.headers.get("x-session-id") or ""),
            turn_id=chat_id,
            progress_logger=getattr(state, "progress_logger", None),
        )

    # HS-OD-9: Pre-dispatch dynamic queue-state backpressure (default off).
    dynamic_bp_enabled = bool(getattr(f, "dynamic_queue_backpressure", False))
    bp_telemetry: dict[str, Any] | None = None
    resolved_role_name = _role_name(role)
    resolved_backend_url = ""
    if dynamic_bp_enabled and use_real_mode:
        from src.scheduling.queue_backpressure import (
            DEFAULT_CONTENTION_FALLBACK_S,
            evaluate_predispatch_backpressure,
            hold_in_queue_if_budget_fits,
            record_backpressure_bounce,
        )

        try:
            _urls = get_config().server_urls.as_dict()
            _candidate_url = _urls.get(resolved_role_name, "")
            if isinstance(_candidate_url, str) and "," not in _candidate_url:
                resolved_backend_url = _candidate_url
        except Exception:
            resolved_backend_url = ""

        wait_budget_s: float | None = None
        raw_budget_ms = http_request.headers.get("x-wait-budget-ms")
        if raw_budget_ms is not None:
            try:
                parsed_ms = float(raw_budget_ms)
                if math.isfinite(parsed_ms) and parsed_ms >= 0.0:
                    wait_budget_s = parsed_ms / 1000.0
            except ValueError:
                wait_budget_s = None
        if wait_budget_s is None:
            raw_env_budget = os.environ.get("ORCHESTRATOR_V1_BACKPRESSURE_HOLD_BUDGET_S", "").strip()
            if raw_env_budget:
                try:
                    parsed_s = float(raw_env_budget)
                    if math.isfinite(parsed_s) and parsed_s >= 0.0:
                        wait_budget_s = parsed_s
                except ValueError:
                    wait_budget_s = None

        bp_decision = evaluate_predispatch_backpressure(
            admission=getattr(state, "admission", None),
            role=resolved_role_name,
            backend_url=resolved_backend_url,
            fallback_delay_s=DEFAULT_CONTENTION_FALLBACK_S,
            wait_budget_s=wait_budget_s,
        )
        if bp_decision.should_hold:
            admitted, bp_decision, _waited_s = await hold_in_queue_if_budget_fits(
                bp_decision,
                wait_budget_s=wait_budget_s,
                recheck=lambda: evaluate_predispatch_backpressure(
                    admission=getattr(state, "admission", None),
                    role=resolved_role_name,
                    backend_url=resolved_backend_url,
                    fallback_delay_s=DEFAULT_CONTENTION_FALLBACK_S,
                    wait_budget_s=0.0,
                ),
            )
            if not admitted:
                record_backpressure_bounce(
                    bp_decision,
                    route="/v1/chat/completions",
                    error_kind="predispatch_backpressure",
                    role=resolved_role_name,
                    task_id=chat_id,
                    progress_logger=getattr(state, "progress_logger", None),
                )
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": {
                            "message": f"503 service unavailable: queue saturated for {resolved_role_name}",
                            "type": "admission_denied",
                            "code": 503,
                        },
                        "detail": f"Queue saturated for {resolved_role_name}",
                        "retry_after_s": bp_decision.retry_after_s,
                        "retry_after_ms": bp_decision.retry_after_ms,
                        "retry_after_basis": bp_decision.retry_after_basis,
                        "backpressure": bp_decision.telemetry(),
                    },
                    headers=bp_decision.headers(),
                )
        elif bp_decision.should_bounce:
            record_backpressure_bounce(
                bp_decision,
                route="/v1/chat/completions",
                error_kind="predispatch_backpressure",
                role=resolved_role_name,
                task_id=chat_id,
                progress_logger=getattr(state, "progress_logger", None),
            )
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "message": f"503 service unavailable: queue saturated for {resolved_role_name}",
                        "type": "admission_denied",
                        "code": 503,
                    },
                    "detail": f"Queue saturated for {resolved_role_name}",
                    "retry_after_s": bp_decision.retry_after_s,
                    "retry_after_ms": bp_decision.retry_after_ms,
                    "retry_after_basis": bp_decision.retry_after_basis,
                    "backpressure": bp_decision.telemetry(),
                },
                headers=bp_decision.headers(),
            )
        bp_telemetry = bp_decision.telemetry()
    # TE-1: None (nothing changes) unless flag v1_escalation is on or x_escalation was sent.
    escalation_plan = _plan_escalation(
        request,
        role,
        flag_on=bool(getattr(f, "v1_escalation", False)),
        image_input=bool(prompt_parts.image_base64),
        request_keys=request_keys,
        max_escalation=max_escalation if parity_on else None,
    )

    # Build real primitives with server_urls (matching /chat endpoint pattern)
    primitives = None
    if use_real_mode:
        try:
            from src.llm_primitives import LLMPrimitives

            server_urls = get_config().server_urls.as_dict()
            primitives = LLMPrimitives(
                mock_mode=False,
                server_urls=server_urls,
                registry=state.registry,
                health_tracker=state.health_tracker,
                admission_controller=getattr(state, "admission", None),
                backend_pool=getattr(state, "backend_pool", None),
            )
        except Exception as e:
            logger.warning("Failed to create LLMPrimitives: %s", e)
            primitives = None
        if primitives is not None:
            # The instance is per request, so its instance-level request hooks reach
            # every mode, including the streaming body's own task (A1-M1).
            primitives._request_cancel_check = cancel_event.is_set
            primitives._request_task_id = chat_id
        if primitives is not None and request_keys:
            primitives.set_request_trace_keys(request_keys)
        if primitives is not None:
            primitives.bind_request_usage(chat_id)

    # CS-15: opt-in /v1 session-keyed conversation store (ORCHESTRATOR_V1_SESSION_STORE=1).
    # Default OFF: zero store lookups, zero SQLite writes, 100% byte-identical parity.
    v1_store: Any = None
    v1_session_id: str | None = None
    v1_lease_guard: Any = None
    v1_fencing_token: int | None = None
    v1_lease_released = False
    v1_lease_release_task: asyncio.Task[Any] | None = None
    v1_ret_turns: int | None = None
    v1_ret_age: float | None = None

    async def _release_v1_lease() -> None:
        nonlocal v1_lease_released, v1_lease_release_task
        if v1_lease_guard is None or v1_lease_released:
            return
        if v1_lease_release_task is None:
            v1_lease_release_task = asyncio.create_task(
                v1_lease_guard.__aexit__(None, None, None)
            )
        interrupted = False
        while not v1_lease_release_task.done():
            try:
                await asyncio.shield(v1_lease_release_task)
            except asyncio.CancelledError:
                interrupted = True
        v1_lease_released = True
        if interrupted:
            raise asyncio.CancelledError

    def _persist_v1_assistant_turn(text: str, *, finish: str) -> None:
        if v1_store is None or v1_session_id is None:
            return
        v1_store.append_conversation_turn(
            v1_session_id,
            "assistant",
            text,
            turn_id=chat_id,
            metadata={
                "route": "/v1/chat/completions",
                "model": request.model,
                "role": _role_name(role),
                "finish_reason": finish,
            },
            fencing_token=v1_fencing_token,
            auto_create_session=True,
            max_turns_per_session=v1_ret_turns,
            max_age_days=v1_ret_age,
        )

    if _v1_session_store_enabled():
        v1_session_id = _resolve_v1_session_store_id(request, http_request)
        if v1_session_id is not None:
            v1_store = _resolve_v1_session_store(state, http_request)
            v1_ret_turns, v1_ret_age = _v1_session_retention_policy()
            leases_mgr = getattr(v1_store, "leases", None)
            if leases_mgr is not None:
                from src.session.lease import HeldSessionLease

                v1_lease_guard = HeldSessionLease(
                    leases_mgr, v1_session_id, wait_s=0.0, label="v1-chat"
                )
                await v1_lease_guard.__aenter__()
                if v1_lease_guard.error or v1_lease_guard.lease is None:
                    v1_lease_released = True
                    if v1_lease_guard.error and v1_lease_guard.error.startswith(
                        "held_by_other_owner:"
                    ):
                        raise HTTPException(status_code=409, detail="session is already in use")
                    raise HTTPException(status_code=503, detail="session lease is unavailable")
                v1_fencing_token = v1_lease_guard.token
            try:
                v1_store.ensure_session(v1_session_id, project="v1")
                if not history_messages:
                    prior_summary = v1_store.get_conversation_summary(v1_session_id)
                    prior_turns = v1_store.get_conversation_turns(v1_session_id, limit=200)
                    prior_tail = [
                        msg
                        for msg in prior_turns
                        if prior_summary is None or msg.id > prior_summary.through_message_id
                    ]
                    if prior_summary is not None or prior_tail:
                        recalled_parts: list[str] = []
                        if prior_summary is not None and prior_summary.summary:
                            recalled_parts.append(
                                "Conversation summary:\n"
                                + neutralise_control_tokens(prior_summary.summary)
                            )
                        for msg in prior_tail:
                            recalled_parts.append(
                                f"{msg.role.capitalize()}: "
                                + neutralise_control_tokens(msg.text)
                            )
                        context_parts = recalled_parts + context_parts
                        context = "\n\n".join(context_parts) if context_parts else None
                        if client_mode:
                            recalled_client_msgs: list[dict[str, Any]] = []
                            if prior_summary is not None and prior_summary.summary:
                                recalled_client_msgs.append(
                                    {
                                        "role": "system",
                                        "content": (
                                            "Conversation summary:\n"
                                            + neutralise_control_tokens(prior_summary.summary)
                                        ),
                                    }
                                )
                            for msg in prior_tail:
                                recalled_client_msgs.append(
                                    {"role": msg.role, "content": msg.text}
                                )
                            client_messages = recalled_client_msgs + client_messages
                v1_store.append_conversation_turn(
                    v1_session_id,
                    "user",
                    prompt,
                    turn_id=chat_id,
                    metadata={
                        "route": "/v1/chat/completions",
                        "model": request.model,
                        "role": _role_name(role),
                    },
                    fencing_token=v1_fencing_token,
                    auto_create_session=True,
                    max_turns_per_session=v1_ret_turns,
                    max_age_days=v1_ret_age,
                )
            except BaseException:
                await _release_v1_lease()
                raise

    if request.stream:
        # Streaming mode with real orchestration
        @closes_lanes
        async def generate_stream() -> AsyncGenerator[str, None]:
            start_time = time.perf_counter()
            total_tokens = 0
            response_text = ""
            response_reasoning: str | None = None
            finish_reason = "stop"
            client_tool_calls: list[dict[str, Any]] = []
            client_usage: OpenAIUsage | None = None
            first_chunk = True
            streamed_content: list[str] = []
            reasoning_filter = _LeadingReasoningChunkFilter()
            can_stream_model_text = (
                use_real_mode and not prompt_parts.image_base64
                and (client_mode or disable_repl)
                and not (escalation_plan is not None and escalation_plan.enabled)
            )

            def content_delta(content: str) -> str:
                nonlocal first_chunk
                chunk = {
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": request.model,
                    "choices": [{
                        "index": 0,
                        "delta": ({"role": "assistant", "content": content}
                                  if first_chunk else {"content": content}),
                        "finish_reason": None,
                    }],
                }
                first_chunk = False
                if request.x_show_routing:
                    chunk["x_role"] = role
                return f"data: {json.dumps(chunk)}\n\n"

            async def stream_call(call):
                call_cancel_event = threading.Event()

                def invoke(sink):
                    chunk_ctx = (
                        primitives.chunk_sink(sink)
                        if callable(getattr(primitives, "chunk_sink", None))
                        else nullcontext()
                    )
                    with primitives.request_context(
                        cancel_check=lambda: cancel_event.is_set() or call_cancel_event.is_set(),
                        session_id=request.x_session_id or v1_session_id,
                    ), chunk_ctx:
                        return call(sink)

                async with aclosing(_iter_thread_call_chunks(
                    invoke, cancel_event=call_cancel_event
                )) as chunks:
                    async for kind, value in chunks:
                        if kind == "chunk":
                            safe_content = reasoning_filter.feed(value)
                            if safe_content:
                                streamed_content.append(safe_content)
                                yield "event", content_delta(safe_content)
                        else:
                            yield kind, value

            if not use_real_mode:
                # Mock mode fallback
                mock_response = f"[MOCK] Processed via {role}: {prompt[:100]}..."
                for i, char in enumerate(mock_response):
                    chunk = {
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": request.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": char}
                                if i > 0
                                else {"role": "assistant", "content": char},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                response_text = mock_response
            else:
                # Real orchestration with streaming
                repl_for_metadata: REPLEnvironment | None = None
                repl_budget_state: _ReplBudgetState | None = None
                if primitives is None:
                    # Mirrors the 503 the non-streaming path raises for the same
                    # condition. This previously streamed the message as assistant
                    # content and then closed with finish_reason "stop", so a
                    # misconfigured server was indistinguishable from a model that
                    # had answered "LLM primitives not initialized".
                    yield _sse_error_event(
                        chat_id=chat_id,
                        created=created,
                        model=request.model,
                        message="LLM primitives not initialized — check server_urls config",
                        error_type="primitives_unavailable",
                        status_code=503,
                    )
                    yield "data: [DONE]\n\n"
                    return

                if primitives:
                    # Build combined context
                    combined_context = _combined_prompt_with_context(prompt, context)
                    repl_final_answered = False

                    if client_mode:
                        # Structured tool-call fields are assembled as whole
                        # calls; text content uses real backend chunks when the
                        # selected backend supports the streaming lane.
                        try:
                            if can_stream_model_text:
                                async with aclosing(stream_call(
                                    lambda sink: _run_client_tool_completion(
                                        primitives, request, client_messages,
                                        role=role, sampling_kwargs=sampling_kwargs,
                                        on_chunk=sink,
                                    )
                                )) as chunks:
                                    async for kind, value in chunks:
                                        if kind == "event":
                                            yield value
                                        elif kind == "result":
                                            (response_text, client_tool_calls, finish_reason,
                                             client_usage) = value
                                        else:
                                            raise value
                            else:
                                response_text, client_tool_calls, finish_reason, client_usage = (
                                    await asyncio.to_thread(
                                        _run_client_tool_completion,
                                        primitives, request, client_messages,
                                        role=role, sampling_kwargs=sampling_kwargs,
                                    )
                                )
                            _raise_admission_denied_text(response_text)
                            if can_stream_model_text:
                                split_reasoning, split_answer = _split_leading_reasoning(
                                    response_text
                                )
                                if split_reasoning is not None:
                                    response_reasoning = split_reasoning
                                    response_text = split_answer
                        except (AdmissionDenied, ContentionDenied) as e:
                            yield _sse_error_event(
                                chat_id=chat_id, created=created, model=request.model,
                                message=str(e), error_type=("admission_denied" if isinstance(e, AdmissionDenied)
                                                        else "contention_denied"),
                                status_code=503,
                            )
                            yield "data: [DONE]\n\n"
                            return
                        except ContextOverflowError as e:
                            yield _sse_error_event(
                                chat_id=chat_id, created=created, model=request.model,
                                message=str(e), error_type="context_overflow",
                                status_code=503 if e.retryable else 413,
                            )
                            yield "data: [DONE]\n\n"
                            return
                        except Exception as e:
                            logger.exception(
                                "Streaming client-tool call failed for role %s (chat %s)",
                                role, chat_id,
                            )
                            yield _sse_error_event(
                                chat_id=chat_id, created=created, model=request.model,
                                message=f"Backend failed: {e}",
                                error_type="backend_error", status_code=502,
                            )
                            yield "data: [DONE]\n\n"
                            return
                        total_tokens = primitives.total_tokens_generated
                    elif prompt_parts.image_base64:
                        try:
                            response_text = await _run_openai_vision_completion(
                                prompt=prompt,
                                context=context,
                                image_base64=prompt_parts.image_base64,
                                role=role,
                                primitives=primitives,
                                state=state,
                                task_id=chat_id,
                            )
                            _raise_admission_denied_text(response_text)
                        except (AdmissionDenied, ContentionDenied) as e:
                            yield _sse_error_event(
                                chat_id=chat_id, created=created, model=request.model,
                                message=str(e), error_type=("admission_denied" if isinstance(e, AdmissionDenied)
                                                        else "contention_denied"),
                                status_code=503,
                            )
                            yield "data: [DONE]\n\n"
                            return
                        except ContextOverflowError as e:
                            yield _sse_error_event(
                                chat_id=chat_id, created=created, model=request.model,
                                message=str(e), error_type="context_overflow",
                                status_code=503 if e.retryable else 413,
                            )
                            yield "data: [DONE]\n\n"
                            return
                        except Exception as e:
                            logger.exception(
                                "Streaming vision request failed for role %s (chat %s)",
                                role, chat_id,
                            )
                            yield _sse_error_event(
                                chat_id=chat_id, created=created, model=request.model,
                                message=f"Vision request failed: {e}",
                                error_type="backend_error", status_code=502,
                            )
                            yield "data: [DONE]\n\n"
                            return
                        total_tokens = primitives.total_tokens_generated
                    elif disable_repl:
                        # Direct LLM call — no REPL, no code execution.
                        # /chat's direct-stage prompt contract (_direct_call_prompt).
                        try:
                            direct_prompt = _direct_call_prompt(
                                combined_context, role, getattr(state, "registry", None),
                            )
                            call_reasoning: str | None = None
                            if can_stream_model_text:
                                def _direct_stream_call(sink):
                                    nonlocal call_reasoning
                                    text = primitives.llm_call(
                                        direct_prompt, role=role,
                                        n_tokens=request.max_tokens,
                                        skip_suffix=True, on_chunk=sink,
                                        **sampling_kwargs,
                                    )
                                    call_reasoning = _last_call_reasoning(primitives)
                                    return text

                                async with aclosing(stream_call(_direct_stream_call)) as chunks:
                                    async for kind, value in chunks:
                                        if kind == "event":
                                            yield value
                                        elif kind == "result":
                                            response_text = value
                                        else:
                                            raise value
                            else:
                                response_text, call_reasoning = await asyncio.to_thread(
                                    _llm_call_with_reasoning,
                                    primitives,
                                    direct_prompt,
                                    role=role,
                                    n_tokens=request.max_tokens,
                                    skip_suffix=True,
                                    **sampling_kwargs,
                                )
                            _raise_admission_denied_text(response_text)
                        except (AdmissionDenied, ContentionDenied) as e:
                            yield _sse_error_event(
                                chat_id=chat_id, created=created, model=request.model,
                                message=str(e), error_type=("admission_denied" if isinstance(e, AdmissionDenied)
                                                        else "contention_denied"),
                                status_code=503,
                            )
                            yield "data: [DONE]\n\n"
                            return
                        except ContextOverflowError as e:
                            yield _sse_error_event(
                                chat_id=chat_id, created=created, model=request.model,
                                message=str(e), error_type="context_overflow",
                                status_code=503 if e.retryable else 413,
                            )
                            yield "data: [DONE]\n\n"
                            return
                        except Exception as e:
                            logger.exception(
                                "Streaming direct call failed for role %s (chat %s)",
                                role, chat_id,
                            )
                            yield _sse_error_event(
                                chat_id=chat_id, created=created, model=request.model,
                                message=f"Direct call failed: {e}",
                                error_type="backend_error", status_code=502,
                            )
                            yield "data: [DONE]\n\n"
                            return
                        # In-band guard: llm_call returns "[ERROR: ...]" rather
                        # than raising on backend failure. Emit the terminal
                        # error event instead of streaming it as content.
                        inband_error = inband_error_text(response_text)
                        if inband_error is not None:
                            logger.warning(
                                "Streaming backend in-band failure for role %s (chat %s): %s",
                                role, chat_id, inband_error,
                            )
                            yield _sse_error_event(
                                chat_id=chat_id, created=created, model=request.model,
                                message=f"Backend failed: {inband_error}",
                                error_type="backend_error", status_code=502,
                            )
                            yield "data: [DONE]\n\n"
                            return
                        response_reasoning, response_text = _split_leading_reasoning(
                            response_text
                        )
                        if response_reasoning is None:
                            # RI-23: chat lane — the server already split it off.
                            response_reasoning = call_reasoning or _last_call_reasoning(primitives)
                        total_tokens = primitives.total_tokens_generated
                    else:
                        # Create REPL environment
                        repl = REPLEnvironment(
                            context=combined_context,
                            llm_primitives=primitives,
                            tool_registry=state.tool_registry,
                            script_registry=state.script_registry,
                            role=role,
                            tool_context=tool_context_for(task_type_for_role(role)),
                            **_repl_memrl_kwargs(state),
                        )
                        repl_for_metadata = repl
                        repl_budget_state = _ReplBudgetState.for_request(
                            request,
                            explicit_contract=_explicit_repl_max_tokens_enabled(),
                        )

                        # Run orchestration loop (simplified for streaming)
                        max_turns = repl_budget_state.max_turns

                        for turn in range(max_turns):
                            call_n_tokens, stop_reason = repl_budget_state.next_call_n_tokens(
                                primitives
                            )
                            if call_n_tokens is None:
                                if stop_reason == "length":
                                    finish_reason = "length"
                                break

                            repl_state = repl.get_state()
                            root_prompt = build_root_lm_prompt(
                                state=repl_state,
                                original_prompt=prompt,
                                last_output="",
                                last_error="",
                                turn=turn,
                            )

                            try:
                                code, turn_reasoning = await asyncio.to_thread(
                                    _llm_call_with_reasoning,
                                    primitives,
                                    root_prompt,
                                    role=role,
                                    n_tokens=call_n_tokens,
                                    **sampling_kwargs,
                                )
                                _raise_admission_denied_text(code)
                                # In-band guard: "[ERROR: ...]" at start-of-answer
                                # is a backend failure, not a generation — do not
                                # extract/auto-wrap/execute it as the answer.
                                inband_error = inband_error_text(code)
                                if inband_error is not None:
                                    logger.warning(
                                        "Streaming backend in-band failure for role %s (chat %s): %s",
                                        role, chat_id, inband_error,
                                    )
                                    yield _sse_error_event(
                                        chat_id=chat_id, created=created, model=request.model,
                                        message=f"Backend failed: {inband_error}",
                                        error_type="backend_error", status_code=502,
                                    )
                                    yield "data: [DONE]\n\n"
                                    return
                                code = extract_code_from_response(code)
                                code = auto_wrap_final(code)
                            except (AdmissionDenied, ContentionDenied) as e:
                                yield _sse_error_event(
                                    chat_id=chat_id, created=created, model=request.model,
                                    message=str(e), error_type=("admission_denied" if isinstance(e, AdmissionDenied)
                                                        else "contention_denied"),
                                    status_code=503,
                                )
                                yield "data: [DONE]\n\n"
                                return
                            except ContextOverflowError as e:
                                yield _sse_error_event(
                                    chat_id=chat_id, created=created, model=request.model,
                                    message=str(e), error_type="context_overflow",
                                    status_code=503 if e.retryable else 413,
                                )
                                yield "data: [DONE]\n\n"
                                return
                            except Exception as e:
                                # Was: code = FINAL("Error during generation: ...").
                                # That fed the backend failure back through the REPL
                                # as though the model had ANSWERED with it, so it
                                # left as ordinary assistant content.
                                logger.exception(
                                    "Streaming generation failed for role %s (chat %s)",
                                    role, chat_id,
                                )
                                yield _sse_error_event(
                                    chat_id=chat_id, created=created, model=request.model,
                                    message=f"Error during generation: {e}",
                                    error_type="backend_error", status_code=502,
                                )
                                yield "data: [DONE]\n\n"
                                return

                            # Execute in REPL
                            result = await _execute_repl_turn(repl, code)
                            turn_finish = repl_budget_state.settle_after_turn(
                                primitives, is_final=bool(result.is_final)
                            )

                            if result.is_final:
                                response_text = result.final_answer or ""
                                # RI-23: the reasoning of the turn that answered.
                                response_reasoning = turn_reasoning
                                repl_final_answered = True
                                finish_reason = "stop"
                                break
                            elif result.output:
                                response_text = result.output

                            if turn_finish == "length":
                                finish_reason = "length"
                                break
                        else:
                            # Max turns reached
                            response_text = response_text or f"[Completed {max_turns} turns]"

                        total_tokens = primitives.total_tokens_generated

                    # TE-1: /chat's post-answer escalation hooks (flag v1_escalation).
                    if escalation_plan is not None and escalation_plan.enabled:
                        escalated_text = await _escalate_v1_answer(
                            escalation_plan,
                            _escalation_stage(
                                client_mode=client_mode,
                                client_tool_calls=client_tool_calls,
                                image_input=bool(prompt_parts.image_base64),
                                disable_repl=disable_repl,
                                repl_final_answered=repl_final_answered,
                            ),
                            answer=response_text,
                            question=prompt,
                            direct_prompt=combined_context,
                            primitives=primitives,
                            state=state,
                            chat_id=chat_id,
                        )
                        if escalated_text != response_text:
                            response_text = escalated_text
                            response_reasoning = None  # belonged to the replaced answer
                            finish_reason = "stop"
                        total_tokens = primitives.total_tokens_generated
                        client_usage = _escalated_client_usage(client_usage, escalation_plan)

                    first_chunk = not streamed_content
                    if response_reasoning:
                        # The direct call's split-off <think> block, as one
                        # reasoning_content delta ahead of the content deltas.
                        chunk = {
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": request.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": ({"role": "assistant",
                                               "reasoning_content": response_reasoning}
                                              if first_chunk
                                              else {"reasoning_content": response_reasoning}),
                                    "finish_reason": None,
                                }
                            ],
                        }
                        first_chunk = False
                        if request.x_show_routing:
                            chunk["x_role"] = role
                        yield f"data: {json.dumps(chunk)}\n\n"

                    if streamed_content:
                        observed = "".join(streamed_content)
                        if not response_text.startswith(observed):
                            yield _sse_error_event(
                                chat_id=chat_id, created=created, model=request.model,
                                message="streamed text differs from the completed response",
                                error_type="stream_integrity_error", status_code=502,
                            )
                            yield "data: [DONE]\n\n"
                            return
                        remainder = response_text[len(observed):]
                        if remainder:
                            yield content_delta(remainder)
                    elif response_text:
                        # A route, cache hit, or legacy backend without a chunk
                        # source emits one completed delta; never simulate tokens
                        # by replaying characters.
                        yield content_delta(response_text)

                    # HS-4 P0.1: one delta per tool call, complete arguments.
                    for tc_index, tool_call in enumerate(client_tool_calls):
                        delta: dict[str, Any] = {
                            "tool_calls": [{"index": tc_index, **tool_call}],
                        }
                        if first_chunk:
                            delta = {"role": "assistant", "content": None, **delta}
                        chunk = {
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": request.model,
                            "choices": [
                                {"index": 0, "delta": delta, "finish_reason": None}
                            ],
                        }
                        first_chunk = False
                        if request.x_show_routing:
                            chunk["x_role"] = role
                        yield f"data: {json.dumps(chunk)}\n\n"

            escalation_receipt = record_escalation(
                escalation_plan, chat_id=chat_id, request_keys=request_keys, primitives=primitives,
            )
            escalation_surface = escalation_response_surface(escalation_plan, chat_id=chat_id)
            _persist_v1_assistant_turn(response_text, finish=finish_reason)
            stream_self_check = await _observe_v1_turn_self_check(
                enabled=bool(getattr(f, "per_turn_self_check_noul", False)),
                prompt=prompt,
                response_text=response_text or "",
                role=role,
                client_mode=client_mode,
                disable_repl=disable_repl,
                finish_reason=finish_reason,
                tool_calls_count=len(client_tool_calls),
                state=state,
            )
            # Final chunk with finish_reason
            final_chunk = {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": request.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": finish_reason,
                    }
                ],
            }
            if escalation_surface is not None:
                final_chunk["x_escalation"] = escalation_surface
            if request.x_show_routing:
                meta = {
                    "role": role,
                    "elapsed_seconds": time.perf_counter() - start_time,
                    "tokens": total_tokens,
                }
                if max_escalation:
                    meta["max_escalation"] = max_escalation
                if disable_repl:
                    meta["repl_disabled"] = True
                meta.update(_sampling_metadata(sampling_kwargs))
                if locals().get("repl_for_metadata") is not None:
                    meta.update(
                        _repl_token_contract_metadata(
                            request,
                            budget_state=locals().get("repl_budget_state"),
                        )
                    )
                if client_mode and use_real_mode:
                    _apply_client_tool_contract_metadata(meta, client_tool_calls)
                else:
                    _apply_openai_tool_contract_metadata(
                        meta,
                        request_tools=request.tools,
                        repl=locals().get("repl_for_metadata"),
                    )
                if escalation_receipt is not None:
                    meta["escalation"] = escalation_receipt
                if bp_telemetry is not None:
                    meta["backpressure"] = bp_telemetry
                if predispatch_telemetry is not None:
                    meta["predispatch_classification"] = predispatch_telemetry
                if stream_self_check is not None:
                    meta["self_check"] = stream_self_check
                if parity_decision is not None:
                    meta.update(parity_decision.metadata())
                _apply_request_key_metadata(meta, request_keys)
                final_chunk["x_orchestrator_metadata"] = meta
            yield f"data: {json.dumps(final_chunk)}\n\n"
            # stream_options.include_usage (OpenAI spec; @ai-sdk/openai-compatible
            # sends it by default from OpenCode): one extra chunk, empty choices,
            # carrying usage — after the finish_reason chunk, before [DONE].
            if _stream_include_usage(request):
                stream_usage = _default_usage(prompt, total_tokens, response_text, primitives)
                usage_chunk = {
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": request.model,
                    "choices": [],
                    "usage": stream_usage.model_dump(),
                }
                yield f"data: {json.dumps(usage_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        stream = generate_stream()
        # The first generation is consumed before StreamingResponse is returned,
        # so Starlette's response disconnect handling cannot observe it yet.
        watcher = asyncio.create_task(watch_disconnect(http_request, cancel_event))

        async def _cleanup_stream_resources(target_stream: Any) -> None:
            cancel_event.set()
            watcher.cancel()
            try:
                await asyncio.gather(watcher, return_exceptions=True)
            finally:
                try:
                    await target_stream.aclose()
                finally:
                    try:
                        _clear_request_trace_keys(primitives, request_keys)
                    finally:
                        await _release_v1_lease()

        try:
            first = await anext(stream, None)
        except BaseException:
            await _cleanup_stream_resources(stream)
            raise
        if first is not None and first.startswith("data: "):
            event = json.loads(first[6:])
            error = event.get("error", {})
            if error.get("code") == 503 and error.get("type") in {
                "admission_denied", "contention_denied", "context_overflow"
            }:
                await _cleanup_stream_resources(stream)
                if dynamic_bp_enabled:
                    from src.scheduling.queue_backpressure import (
                        DEFAULT_CONTENTION_FALLBACK_S,
                        record_backpressure_bounce,
                        resolve_backpressure_decision,
                    )

                    bounce_decision = resolve_backpressure_decision(
                        admission=getattr(state, "admission", None),
                        role=resolved_role_name,
                        backend_url=resolved_backend_url,
                        fallback_delay_s=DEFAULT_CONTENTION_FALLBACK_S,
                        for_bounce=True,
                    )
                    record_backpressure_bounce(
                        bounce_decision,
                        route="/v1/chat/completions",
                        error_kind=str(error.get("type") or "admission_denied"),
                        role=resolved_role_name,
                        task_id=chat_id,
                        progress_logger=getattr(state, "progress_logger", None),
                    )
                    return JSONResponse(
                        status_code=503,
                        content={
                            "error": error,
                            "detail": error["message"],
                            "retry_after_s": bounce_decision.retry_after_s,
                            "retry_after_ms": bounce_decision.retry_after_ms,
                            "retry_after_basis": bounce_decision.retry_after_basis,
                            "backpressure": bounce_decision.telemetry(),
                        },
                        headers=bounce_decision.headers(),
                    )
                return JSONResponse(
                    status_code=503,
                    content={"error": error, "detail": error["message"]},
                    headers={"Retry-After": "5", "retry-after-ms": "5000"},
                )

        async def replay_stream():
            try:
                if first is not None:
                    yield first
                async for event in stream:
                    yield event
            finally:
                await _cleanup_stream_resources(stream)

        replay = replay_stream()

        async def _cleanup_replay() -> None:
            await _cleanup_stream_resources(replay)

        return StreamingResponse(
            replay,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
            background=BackgroundTask(_cleanup_replay),
        )
    else:
        # Non-streaming mode with real orchestration
        start_time = time.perf_counter()
        total_tokens = 0
        finish_reason = "stop"
        client_tool_calls: list[dict[str, Any]] = []
        client_usage: OpenAIUsage | None = None
        response_reasoning: str | None = None

        try:
            if not use_real_mode:
                # Mock mode fallback
                response_text = f"[MOCK] Processed via {role}: {prompt[:100]}..."
                repl_for_metadata = None
                repl_budget_state = None
            else:
                # Real orchestration
                repl_for_metadata = None
                repl_budget_state = None
                watcher = asyncio.create_task(watch_disconnect(http_request, cancel_event))
                try:
                    if primitives is None:
                        raise HTTPException(
                            status_code=503,
                            detail="LLM primitives not initialized — check server_urls config",
                        )

                    combined_context = _combined_prompt_with_context(prompt, context)
                    repl_final_answered = False

                    if client_mode:
                        response_text, client_tool_calls, finish_reason, client_usage = (
                            await asyncio.to_thread(
                                _run_client_tool_completion,
                                primitives, request, client_messages,
                                role=role, sampling_kwargs=sampling_kwargs,
                            )
                        )
                    elif prompt_parts.image_base64:
                        response_text = await _run_openai_vision_completion(
                            prompt=prompt,
                            context=context,
                            image_base64=prompt_parts.image_base64,
                            role=role,
                            primitives=primitives,
                            state=state,
                            task_id=chat_id,
                        )
                    elif disable_repl:
                        # Direct LLM call — no REPL, no code execution.
                        # /chat's direct-stage prompt contract (_direct_call_prompt).
                        response_text, call_reasoning = await asyncio.to_thread(
                            _llm_call_with_reasoning,
                            primitives,
                            _direct_call_prompt(
                                combined_context, role, getattr(state, "registry", None),
                            ),
                            role=role,
                            n_tokens=request.max_tokens,
                            skip_suffix=True,
                            **sampling_kwargs,
                        )
                        # llm_call does not raise on backend failure — it returns an
                        # in-band "[ERROR: ...]" at start-of-answer (LLMPrimitives
                        # fail-open contract). Without this, that string reached the
                        # client as assistant content with HTTP 200 (HS-OD-2).
                        _raise_admission_denied_text(response_text)
                        inband_error = inband_error_text(response_text)
                        if inband_error is not None:
                            raise HTTPException(
                                status_code=502,
                                detail=f"Backend failed: {inband_error}",
                            )
                        response_reasoning, response_text = _split_leading_reasoning(
                            response_text
                        )
                        if response_reasoning is None:
                            # RI-23: chat lane — the server already split it off.
                            response_reasoning = call_reasoning or _last_call_reasoning(primitives)
                    else:
                        repl = REPLEnvironment(
                            context=combined_context,
                            llm_primitives=primitives,
                            tool_registry=state.tool_registry,
                            script_registry=state.script_registry,
                            role=role,
                            tool_context=tool_context_for(task_type_for_role(role)),
                            **_repl_memrl_kwargs(state),
                        )
                        repl_for_metadata = repl
                        repl_budget_state = _ReplBudgetState.for_request(
                            request,
                            explicit_contract=_explicit_repl_max_tokens_enabled(),
                        )

                        max_turns = repl_budget_state.max_turns

                        response_text = ""
                        for turn in range(max_turns):
                            call_n_tokens, stop_reason = repl_budget_state.next_call_n_tokens(
                                primitives
                            )
                            if call_n_tokens is None:
                                if stop_reason == "length":
                                    finish_reason = "length"
                                break

                            repl_state = repl.get_state()
                            root_prompt = build_root_lm_prompt(
                                state=repl_state,
                                original_prompt=prompt,
                                last_output="",
                                last_error="",
                                turn=turn,
                            )

                            code, turn_reasoning = await asyncio.to_thread(
                                _llm_call_with_reasoning,
                                primitives,
                                root_prompt,
                                role=role,
                                n_tokens=call_n_tokens,
                                **sampling_kwargs,
                            )
                            _raise_admission_denied_text(code)
                            # Same in-band guard as the direct path: an "[ERROR: ...]"
                            # generation is a backend failure, not code to auto-wrap
                            # and execute as the model's final answer.
                            inband_error = inband_error_text(code)
                            if inband_error is not None:
                                raise HTTPException(
                                    status_code=502,
                                    detail=f"Backend failed: {inband_error}",
                                )
                            code = extract_code_from_response(code)
                            code = auto_wrap_final(code)

                            result = await _execute_repl_turn(repl, code)
                            turn_finish = repl_budget_state.settle_after_turn(
                                primitives, is_final=bool(result.is_final)
                            )

                            if result.is_final:
                                response_text = result.final_answer or ""
                                # RI-23: the reasoning of the turn that answered.
                                response_reasoning = turn_reasoning
                                repl_final_answered = True
                                finish_reason = "stop"
                                break
                            elif result.output:
                                response_text = result.output

                            if turn_finish == "length":
                                finish_reason = "length"
                                break

                    # TE-1: /chat's post-answer escalation hooks (flag v1_escalation).
                    if escalation_plan is not None and escalation_plan.enabled:
                        escalated_text = await _escalate_v1_answer(
                            escalation_plan,
                            _escalation_stage(
                                client_mode=client_mode,
                                client_tool_calls=client_tool_calls,
                                image_input=bool(prompt_parts.image_base64),
                                disable_repl=disable_repl,
                                repl_final_answered=repl_final_answered,
                            ),
                            answer=response_text,
                            question=prompt,
                            direct_prompt=combined_context,
                            primitives=primitives,
                            state=state,
                            chat_id=chat_id,
                        )
                        if escalated_text != response_text:
                            response_text = escalated_text
                            response_reasoning = None  # belonged to the replaced answer
                            finish_reason = "stop"
                        client_usage = _escalated_client_usage(client_usage, escalation_plan)

                    total_tokens = primitives.total_tokens_generated

                except HTTPException:
                    # Already carries its own status — including the 503 raised a few
                    # lines above for uninitialised primitives, which the old blanket
                    # `except Exception` swallowed into a 200.
                    raise
                except AdmissionDenied as e:
                    if dynamic_bp_enabled:
                        from src.scheduling.queue_backpressure import (
                            DEFAULT_CONTENTION_FALLBACK_S,
                            record_backpressure_bounce,
                            resolve_backpressure_decision,
                        )

                        bounce_decision = resolve_backpressure_decision(
                            admission=getattr(state, "admission", None),
                            role=resolved_role_name,
                            backend_url=resolved_backend_url,
                            fallback_delay_s=DEFAULT_CONTENTION_FALLBACK_S,
                            for_bounce=True,
                        )
                        record_backpressure_bounce(
                            bounce_decision,
                            route="/v1/chat/completions",
                            error_kind="admission_denied",
                            role=resolved_role_name,
                            task_id=chat_id,
                            progress_logger=getattr(state, "progress_logger", None),
                        )
                        raise HTTPException(
                            status_code=503,
                            detail=str(e),
                            headers=bounce_decision.headers(),
                        ) from e
                    raise HTTPException(
                        status_code=503, detail=str(e),
                        headers={"Retry-After": "5", "retry-after-ms": "5000"},
                    ) from e
                except ContextOverflowError:
                    # Dedicated app-level handler: 413 (too large for the role) or
                    # 503 + Retry-After (shared KV pool stayed exhausted).
                    raise
                except ContentionDenied:
                    # Has a dedicated app-level handler (503 + Retry-After +
                    # failure_provenance). Swallowing it here turned a documented
                    # back-pressure signal into a model answer, so callers retried
                    # nothing and the denial never showed up in error metrics.
                    raise
                except Exception as e:
                    # HS-OD-2: a backend failure is an upstream failure, not a
                    # completion. 502 rather than 500 — this route is a gateway in
                    # front of the llama.cpp fleet, and the fault is the upstream's.
                    logger.exception("Backend failed for role %s (chat %s)", role, chat_id)
                    raise HTTPException(
                        status_code=502, detail=f"Backend failed: {e}"
                    ) from e
                finally:
                    cancel_event.set()
                    watcher.cancel()
                    try:
                        await asyncio.gather(watcher, return_exceptions=True)
                    finally:
                        _clear_request_trace_keys(primitives, request_keys)

            _persist_v1_assistant_turn(response_text or "", finish=finish_reason)
        finally:
            await _release_v1_lease()

        elapsed = time.perf_counter() - start_time
        escalation_receipt = record_escalation(
            escalation_plan, chat_id=chat_id, request_keys=request_keys, primitives=primitives,
        )
        escalation_surface = escalation_response_surface(escalation_plan, chat_id=chat_id)
        nonstream_self_check = await _observe_v1_turn_self_check(
            enabled=bool(getattr(f, "per_turn_self_check_noul", False)),
            prompt=prompt,
            response_text=response_text or "",
            role=role,
            client_mode=client_mode,
            disable_repl=disable_repl,
            finish_reason=finish_reason,
            tool_calls_count=len(client_tool_calls),
            state=state,
        )

        if client_tool_calls:
            response_message = OpenAIMessage(
                role="assistant",
                content=response_text or None,
                tool_calls=client_tool_calls,
            )
        else:
            response_message = OpenAIMessage(
                role="assistant",
                content=response_text,
                reasoning_content=response_reasoning,
            )

        if request.x_show_routing:
            response_meta = {
                "role": role,
                "elapsed_seconds": elapsed,
                **({"max_escalation": max_escalation} if max_escalation else {}),
                **({"repl_disabled": True} if disable_repl else {}),
                **_sampling_metadata(sampling_kwargs),
            }
            if repl_for_metadata is not None:
                response_meta.update(
                    _repl_token_contract_metadata(
                        request,
                        budget_state=repl_budget_state,
                    )
                )
            if client_mode and use_real_mode:
                _apply_client_tool_contract_metadata(response_meta, client_tool_calls)
            else:
                _apply_openai_tool_contract_metadata(
                    response_meta,
                    request_tools=request.tools,
                    repl=repl_for_metadata,
                )
            if escalation_receipt is not None:
                response_meta["escalation"] = escalation_receipt
            if bp_telemetry is not None:
                response_meta["backpressure"] = bp_telemetry
            if predispatch_telemetry is not None:
                response_meta["predispatch_classification"] = predispatch_telemetry
            if nonstream_self_check is not None:
                response_meta["self_check"] = nonstream_self_check
            if parity_decision is not None:
                response_meta.update(parity_decision.metadata())
            _apply_request_key_metadata(response_meta, request_keys)
        else:
            response_meta = None

        return OpenAIChatResponse(
            id=chat_id,
            created=created,
            model=request.model,
            choices=[
                OpenAIChoice(
                    index=0,
                    message=response_message,
                    finish_reason=finish_reason,
                )
            ],
            usage=_default_usage(prompt, total_tokens, response_text, primitives),
            x_orchestrator_metadata=response_meta,
            x_escalation=escalation_surface,
        )


@router.get("/models/{model_id}", response_model=OpenAIModelInfo, response_model_exclude_none=True)
async def get_model(model_id: str) -> OpenAIModelInfo:
    """Get info for a specific model."""
    if model_id not in available_roles():
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")

    return await asyncio.to_thread(_model_info, model_id)
