"""First-party, session-backed voice turn transport.

This route is deliberately a text-stream boundary. Speech formatting and PCM
delivery remain injected voice-controller responsibilities.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import threading
import time
import uuid
from contextlib import aclosing, nullcontext
from typing import Any, Literal

import anyio
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from src.api.dependencies import dep_app_state, dep_session_store
from src.api.state import AppState
from src.api.streaming_bridge import drain_thread_task as _drain_thread_task
from src.security.control_tokens import neutralise_control_tokens
from src.session.sqlite_store import SQLiteSessionStore
from src.voice.interax_voice_contract import DuplexVoiceContract

router = APIRouter()
_DUPLEX = DuplexVoiceContract()
__all__ = ["router", "DuplexVoiceContract", "voice_duplex_control", "voice_duplex_telemetry"]
logger = logging.getLogger(__name__)
_WHISPER_NO_SPEECH = frozenset({"[blank_audio]", "(silence)", "[sound]"})


class VoiceTurnRequest(BaseModel):
    session_id: str | None = Field(default=None)
    x_session_id: str | None = Field(default=None)
    user_request: str = Field(min_length=1)
    conversation_context: str | None = None
    response_goal: Literal["spoken", "display"] = "spoken"
    include_display: bool = False
    response_mode: Literal["normal", "verbatim"] = "normal"
    must_preserve: list[str] = Field(default_factory=list)
    language: str | None = None
    max_spoken_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    cancel_token: str | None = Field(default=None, max_length=256)


class VoiceSummaryRefreshRequest(BaseModel):
    session_id: str | None = Field(default=None)
    x_session_id: str | None = Field(default=None)
    max_chars: int = Field(default=1200, ge=32, le=16000)
    keep_recent_turns: int = Field(default=4, ge=0, le=200)


def _resolve_voice_session_id(
    body_session_id: str | None,
    body_x_session_id: str | None,
    header_x_session_id: str | None,
) -> str:
    """Resolve canonical session identity from body ``session_id``/``x_session_id`` and header."""
    provided = [
        value
        for value in (body_session_id, body_x_session_id, header_x_session_id)
        if value is not None
    ]
    if not provided:
        raise HTTPException(status_code=422, detail="session_id or x_session_id is required")
    if any(not value.strip() for value in provided):
        raise HTTPException(status_code=422, detail="session_id must not be blank")
    if len(set(provided)) > 1:
        raise HTTPException(status_code=400, detail="session_id does not match x_session_id")
    return provided[0]


async def _thread_chunks(
    call,
    *,
    cancel_event: threading.Event,
    request: Request,
    deadline_s: float,
    maxsize: int = 16,
):
    """Deliver sync inference chunks to the async response with bounded backpressure."""
    loop = asyncio.get_running_loop()
    loop_thread_id = threading.get_ident()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    stopped = threading.Event()
    cond = threading.Condition()
    in_flight = 0

    def put(item: tuple[str, Any]) -> None:
        nonlocal in_flight
        if threading.get_ident() == loop_thread_id:
            if stopped.is_set() or loop.is_closed():
                raise StopIteration
            with cond:
                in_flight += 1
            queue.put_nowait(item)
            return

        with cond:
            while in_flight >= maxsize and not stopped.is_set():
                cond.wait(timeout=0.05)
            if stopped.is_set() or loop.is_closed():
                raise StopIteration
            in_flight += 1
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError as exc:
            with cond:
                in_flight = max(0, in_flight - 1)
                cond.notify_all()
            raise StopIteration from exc

    def on_chunk(text: str) -> None:
        if not isinstance(text, str):
            raise TypeError("inference emitted a non-text chunk")
        if text:
            if stopped.is_set():
                cancel_event.set()
                return
            try:
                put(("chunk", text))
            except StopIteration:
                cancel_event.set()

    def work() -> None:
        try:
            result = call(on_chunk)
        except Exception as exc:
            try:
                put(("error", exc))
            except StopIteration:
                pass
        else:
            try:
                put(("result", result))
            except StopIteration:
                pass

    if loop.time() >= deadline_s:
        cancel_event.set()
        yield "timeout", None
        return
    task = asyncio.create_task(asyncio.to_thread(work))
    try:
        while True:
            remaining = deadline_s - asyncio.get_running_loop().time()
            if remaining <= 0:
                cancel_event.set()
                yield "timeout", None
                return
            if not queue.empty():
                kind, value = queue.get_nowait()
            else:
                try:
                    kind, value = await asyncio.wait_for(
                        queue.get(), timeout=min(0.1, remaining)
                    )
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        cancel_event.set()
                        raise asyncio.CancelledError
                    continue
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


def _event(turn_id: str, sequence: int, kind: str, **payload: Any) -> str:
    body = {"turn_id": turn_id, "sequence": sequence, **payload}
    return f"event: {kind}\ndata: {json.dumps(body, ensure_ascii=False)}\n\n"


@router.post("/voice/turn")
async def voice_turn(
    body: VoiceTurnRequest,
    request: Request,
    x_session_id: str | None = Header(default=None),
    state: AppState = Depends(dep_app_state),
    store: SQLiteSessionStore = Depends(dep_session_store),
):
    """Run one direct-answer turn and stream backend chunks as SSE events."""
    from src.features import features

    if not features().voice_turn:
        raise HTTPException(status_code=404, detail="voice turns are not enabled")
    from src.api.routes.chat_utils import role_timeout_for
    from src.config import get_config
    from src.voice.routing_config import (
        VoiceRoutingConfigError,
        resolve_voice_cognition_target,
    )

    # Match /chat's role-specific request budget and start it at ingress, so
    # session setup and prompt construction consume (never extend) the budget.
    ingress_ts = time.perf_counter()
    session_id = _resolve_voice_session_id(body.session_id, body.x_session_id, x_session_id)
    user_request = body.user_request
    if user_request.strip().casefold() in _WHISPER_NO_SPEECH:
        user_request = ""
    logger.info("STT transcript chars=%d", len(user_request.strip()))
    if not user_request.strip():
        raise HTTPException(status_code=422, detail="user_request must not be blank")
    if body.response_goal not in {"spoken", "display"}:
        raise HTTPException(status_code=422, detail="response_goal must be spoken or display")
    if body.include_display and body.response_goal != "spoken":
        raise HTTPException(status_code=422, detail="include_display requires response_goal=spoken")
    if body.max_spoken_seconds is not None and (
        not math.isfinite(body.max_spoken_seconds) or body.max_spoken_seconds <= 0
    ):
        raise HTTPException(status_code=422, detail="max_spoken_seconds must be finite and positive")
    if any(not value.strip() for value in body.must_preserve):
        raise HTTPException(status_code=422, detail="must_preserve values must be non-empty strings")
    if body.language is not None and not body.language.strip():
        raise HTTPException(status_code=422, detail="language must not be blank")
    if store.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail="session not found")
    if state.registry is None:
        raise HTTPException(status_code=503, detail="inference service is not ready")

    cfg = get_config()
    try:
        voice_target = resolve_voice_cognition_target(
            config=cfg,
            registry=state.registry,
        )
    except VoiceRoutingConfigError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"voice cognition target is invalid or unconfigured: {exc}",
        ) from exc
    deadline_s = ingress_ts + max(1.0, float(role_timeout_for(voice_target.role)))

    from src.session.lease import HeldSessionLease

    lease_guard = HeldSessionLease(
        store.leases, session_id, wait_s=0.0, label="voice-turn"
    )
    await lease_guard.__aenter__()
    if lease_guard.error or lease_guard.lease is None:
        if lease_guard.error and lease_guard.error.startswith("held_by_other_owner:"):
            raise HTTPException(status_code=409, detail="session is already in use")
        raise HTTPException(status_code=503, detail="session lease is unavailable")

    turn_id = uuid.uuid4().hex
    try:
        summary = store.get_conversation_summary(session_id)
        history = store.get_messages(session_id, limit=200)
        user_message = store.append_message(
            session_id, turn_id, "user", user_request,
            fencing_token=lease_guard.token,
        )
    except Exception:
        await lease_guard.__aexit__(None, None, None)
        raise

    try:
        from src.api.routes.openai_compat import direct_call_prompt as _direct_call_prompt
        from src.llm_primitives import LLMPrimitives

        cfg_urls = dict(cfg.server_urls.as_dict()) if hasattr(cfg, "server_urls") else {}
        cfg_urls[voice_target.role] = voice_target.server_url
        primitives = LLMPrimitives(
            mock_mode=False,
            server_urls=cfg_urls,
            registry=state.registry,
            health_tracker=state.health_tracker,
            admission_controller=getattr(state, "admission", None),
            backend_pool=getattr(state, "backend_pool", None),
        )
    except Exception as exc:
        await lease_guard.__aexit__(None, None, None)
        raise HTTPException(status_code=503, detail="inference service is not ready") from exc

    try:
        previous = [message for message in history
                    if summary is None or message.id > summary.through_message_id]
        context_lines: list[str] = []
        if summary is not None and summary.summary:
            context_lines.append("Conversation summary:\n" + summary.summary)
        for message in previous:
            if message.id == user_message.id:
                continue
            context_lines.append(f"{message.role}: {message.text}")
        if body.conversation_context:
            context_lines.append("Caller context:\n" + body.conversation_context)
        if body.language:
            context_lines.append(f"Answer language: {body.language.strip()}")
        if body.response_goal == "spoken":
            if body.response_mode == "normal":
                context_lines.append(
                    "Voice response profile: give a short, speakable answer in plain natural language. "
                    "Do not use Markdown."
                )
                if body.include_display:
                    context_lines.append(
                        "Put exact code, commands, URLs, or tables in the separate display payload; "
                        "do not speak those artifacts."
                    )
            else:
                context_lines.append(
                    "Voice response profile: keep the answer speakable while preserving the requested "
                    "verbatim wording and formatting exactly. Do not paraphrase or shorten it."
                )
            if body.max_spoken_seconds is not None:
                context_lines.append(
                    f"Treat {body.max_spoken_seconds:g} seconds as an advisory spoken-length budget; "
                    "be concise, but do not omit required facts to meet it."
                )
        else:
            context_lines.append("Give a concise display-oriented answer; do not assume it will be spoken.")
        if body.response_mode == "verbatim":
            context_lines.append(
                "Response mode is verbatim: preserve literal wording and formatting; do not "
                "paraphrase, normalize, or shorten requested content."
            )
        else:
            context_lines.append(
                "Response mode is normal: answer naturally while honoring every protected value."
            )
        if body.must_preserve:
            context_lines.append(
                "Protected values must appear exactly, character for character, in the response: "
                + json.dumps(body.must_preserve, ensure_ascii=False)
            )
        if body.include_display:
            context_lines.append(
                "Return exactly one JSON object with keys spoken_text and display_payload. "
                "spoken_text is the short plain-text answer. display_payload is null when no "
                "exact artifact is needed; otherwise it is an object containing exact code, "
                "commands, URLs, or tables for display. Never put display_payload content in "
                "spoken_text unless it is independently needed to preserve a protected value."
            )
        # CT-12.3c: caller context, protected values and the spoken request are
        # untrusted; neutralise BEFORE _direct_call_prompt adds our template markers.
        context = neutralise_control_tokens("\n\n".join(context_lines))
        prompt = (f"{context}\n\n" if context else "") + neutralise_control_tokens(
            f"User: {user_request}"
        )
        prompt = _direct_call_prompt(prompt, voice_target.role, state.registry)
    except Exception:
        await lease_guard.__aexit__(None, None, None)
        raise
    cancel_event = threading.Event()
    lease_released = False
    lease_release_task: asyncio.Task[Any] | None = None
    buffer_response = (body.response_goal == "display" or body.include_display or body.response_mode == "verbatim"
                       or bool(body.must_preserve))

    async def release_lease() -> None:
        nonlocal lease_released, lease_release_task
        if lease_released:
            return
        if lease_release_task is None:
            lease_release_task = asyncio.create_task(lease_guard.__aexit__(None, None, None))
        interrupted = False
        with anyio.CancelScope(shield=True):
            while not lease_release_task.done():
                try:
                    await asyncio.shield(lease_release_task)
                except asyncio.CancelledError:
                    interrupted = True
        lease_released = True
        if interrupted:
            raise asyncio.CancelledError

    async def response_events():
        sequence = 0
        answer: list[str] = []
        full_answer: Any = None
        from src.api.routes.openai_compat import (
            LeadingReasoningChunkFilter as _LeadingReasoningChunkFilter,
        )
        from src.api.routes.openai_compat import (
            raise_admission_denied_text as _raise_admission_denied_text,
        )
        from src.api.routes.openai_compat import (
            split_leading_reasoning as _split_leading_reasoning,
        )
        from src.autopilot_core.measurement_guards import inband_error_text

        reasoning_filter = _LeadingReasoningChunkFilter()

        def cancel_check() -> bool:
            return cancel_event.is_set()

        def invoke_turn(sink):
            chunk_ctx = (
                primitives.chunk_sink(sink)
                if callable(getattr(primitives, "chunk_sink", None))
                else nullcontext()
            )
            with chunk_ctx:
                return primitives.llm_call(
                    prompt,
                    role=voice_target.role,
                    n_tokens=voice_target.max_tokens,
                    skip_suffix=True,
                    on_chunk=sink,
                    enable_thinking=False,
                )

        try:
            with primitives.request_context(cancel_check=cancel_check, deadline_s=deadline_s,
                                            session_id=session_id):
                async with aclosing(_thread_chunks(
                    invoke_turn,
                    cancel_event=cancel_event,
                    request=request,
                    deadline_s=asyncio.get_running_loop().time() + max(
                        0.0, deadline_s - time.perf_counter()
                    ),
                )) as chunks:
                    async for kind, value in chunks:
                        if kind == "chunk":
                            safe_text = reasoning_filter.feed(value)
                            if safe_text:
                                answer.append(safe_text)
                                if not buffer_response:
                                    sequence += 1
                                    yield _event(turn_id, sequence, "answer.delta", text=safe_text)
                        elif kind == "result":
                            full_answer = value
                        elif kind == "timeout":
                            raise TimeoutError(
                                f"voice turn exceeded the {voice_target.role} request deadline"
                            )
                        else:
                            raise value
            if not isinstance(full_answer, str):
                raise RuntimeError("inference completed without text")
            _raise_admission_denied_text(full_answer)
            inband_error = inband_error_text(full_answer)
            if inband_error is not None:
                lower_error = inband_error.lower()
                if any(
                    marker in lower_error
                    for marker in ("timed out", "read timeout", "lock timeout", "deadline exceeded", "timeouterror")
                ):
                    raise TimeoutError(inband_error)
                raise RuntimeError(f"Backend failed: {inband_error}")
            _, public_answer = _split_leading_reasoning(full_answer)
            streamed = "".join(answer)
            if not public_answer.startswith(streamed):
                raise RuntimeError("streamed answer differs from completed response")
            remainder = public_answer[len(streamed):]
            if remainder:
                answer.append(remainder)
                if not buffer_response:
                    sequence += 1
                    yield _event(turn_id, sequence, "answer.delta", text=remainder)
            complete = "".join(answer)
            if not complete.strip():
                raise RuntimeError("inference completed without a non-empty answer")
            display = None
            if body.include_display:
                try:
                    structured = json.loads(complete)
                except (TypeError, json.JSONDecodeError) as exc:
                    raise RuntimeError("structured voice response was not valid JSON") from exc
                if (not isinstance(structured, dict)
                        or not isinstance(structured.get("spoken_text"), str)
                        or not structured["spoken_text"].strip()
                        or set(structured) != {"spoken_text", "display_payload"}
                        or (structured["display_payload"] is not None
                            and not isinstance(structured["display_payload"], dict))):
                    raise RuntimeError("structured voice response had an invalid shape")
                complete = structured["spoken_text"]
                display = structured["display_payload"]
            missing = [value for value in body.must_preserve if value not in complete]
            if missing:
                raise RuntimeError("response omitted a protected value")
            if body.response_goal == "display":
                display = {"text": complete}
            if buffer_response and body.response_goal == "display":
                sequence += 1
                yield _event(turn_id, sequence, "display", payload=display)
            elif buffer_response:
                sequence += 1
                yield _event(turn_id, sequence, "answer.delta", text=complete)
            if body.include_display and display is not None:
                sequence += 1
                yield _event(turn_id, sequence, "display", payload=display)
            if body.must_preserve:
                sequence += 1
                yield _event(turn_id, sequence, "preserve", values=body.must_preserve)
            store.append_message(
                session_id, turn_id, "assistant", complete,
                spoken_text=complete if body.response_goal == "spoken" else None,
                display=display, fencing_token=lease_guard.token,
            )
            sequence += 1
            yield _event(turn_id, sequence, "done", cancel_token=body.cancel_token)
        except asyncio.CancelledError:
            cancel_event.set()
            raise
        except Exception as exc:
            sequence += 1
            is_timeout = isinstance(exc, TimeoutError)
            yield _event(
                turn_id, sequence, "error",
                code="timeout" if is_timeout else "generation_failed",
                message="request deadline exceeded" if is_timeout else type(exc).__name__,
                retryable=is_timeout,
                cancel_token=body.cancel_token,
            )
        finally:
            cancel_event.set()
            await release_lease()

    if time.perf_counter() >= deadline_s:
        await release_lease()
        raise HTTPException(status_code=504, detail="voice turn exceeded the request deadline")
    events = response_events()

    async def close_and_release() -> None:
        try:
            await events.aclose()
        finally:
            await release_lease()

    return StreamingResponse(
        events, media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        background=BackgroundTask(close_and_release),
    )


@router.post("/voice/summary-refresh")
async def voice_summary_refresh(
    body: VoiceSummaryRefreshRequest,
    x_session_id: str | None = Header(default=None),
    store: SQLiteSessionStore = Depends(dep_session_store),
) -> dict[str, Any]:
    """Return a compact deterministic semantic state for CS-25 context trimming."""
    from src.features import features

    if not features().voice_turn:
        raise HTTPException(status_code=404, detail="voice turns are not enabled")
    session_id = _resolve_voice_session_id(body.session_id, body.x_session_id, x_session_id)
    if store.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail="session not found")

    from src.session.lease import HeldSessionLease

    lease_guard = HeldSessionLease(
        store.leases, session_id, wait_s=0.0, label="voice-summary-refresh"
    )
    await lease_guard.__aenter__()
    if lease_guard.error or lease_guard.lease is None:
        if lease_guard.error and lease_guard.error.startswith("held_by_other_owner:"):
            raise HTTPException(status_code=409, detail="session is already in use")
        raise HTTPException(status_code=503, detail="session lease is unavailable")

    try:
        semantic_state = store.refresh_conversation_summary(
            session_id,
            max_chars=body.max_chars,
            keep_recent_turns=body.keep_recent_turns,
            fencing_token=lease_guard.token,
        )
    finally:
        await lease_guard.__aexit__(None, None, None)

    return semantic_state.to_dict()


class VoiceDuplexControl(BaseModel):
    cancel_task_id: str | None = Field(default=None, max_length=256)
    mutate_task_id: str | None = Field(default=None, max_length=256)
    patch: dict[str, Any] = Field(default_factory=dict)
    expected_revision: int | None = Field(default=None, ge=0)


@router.post("/voice/duplex/control")
async def voice_duplex_control(body: VoiceDuplexControl) -> dict[str, Any]:
    """Mid-flight cancel/mutate of duplex tasks (idempotent cancel, monotonic revision)."""
    try:
        return _DUPLEX.handle_control(body.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/voice/duplex/telemetry")
async def voice_duplex_telemetry() -> dict[str, Any]:
    return _DUPLEX.telemetry()
