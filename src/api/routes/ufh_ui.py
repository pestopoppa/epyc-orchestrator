"""UFH Sprint 1 / Slice 1: LAN Web UI + A2UI SSE bridge on :8000.

Offline-testable: the token source is injectable via ``app.state.ufh_stream_provider``
(callable ``(prompt, ctx) -> iterable | async iterable`` of dict items) and defaults to
a deterministic echo adapter. No live inference server is required.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
import math
import os
import secrets
import stat
import threading
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from src.api.a2ui_preference_capture import (
    A2UIValidationError,
    ActionNonceAuthority,
    NonceError,
    PreferenceRejected,
    SignedActionCallback,
    format_a2ui_sse_event,
)
from src.api.routes.ufh_voice_async import router as voice_async_router
from src.api.state import get_state
from src.api.ufh_feedback_bridge import UfhFeedbackBridge
from src.ufh_controls import (
    UFHControls,
    controls_scope,
    normalize_terseness_scale,
    resolve_thinkingless_lora_application,
    thinkingless_application_probe,
    thinkingless_lora_payload,
)

logger = logging.getLogger(__name__)
router = APIRouter()
router.include_router(voice_async_router)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static" / "ufh"
MAX_FRAME_BYTES = 65536
KNOWN_ROLES = frozenset(
    {"frontdoor", "worker_fast", "coder_escalation", "architect_general", "architect_critic"}
)
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
)
_ASSETS = {
    "/ui": ("index.html", "text/html; charset=utf-8"),
    "/ui/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/ui/styles.css": ("styles.css", "text/css; charset=utf-8"),
}


def _asset(path: str) -> Response:
    name, ctype = _ASSETS[path]
    try:
        body = (STATIC_DIR / name).read_bytes()
    except OSError:
        raise HTTPException(status_code=404, detail="asset not found") from None
    return Response(
        content=body,
        media_type=ctype,
        headers={
            "Content-Security-Policy": CSP,
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )


def _apk_dir() -> Path:
    return Path(os.environ.get("ORCHESTRATOR_UFH_APK_DIR", "/mnt/raid0/llm/artifacts/ufh"))


def _read_apk_metadata(directory: Path) -> Any:
    return json.loads((directory / "latest.json").read_text(encoding="utf-8"))


@router.get("/v1/ufh/apk/latest")
def ufh_apk_latest() -> JSONResponse:
    try:
        return JSONResponse(_read_apk_metadata(_apk_dir()), headers={"Cache-Control": "no-store"})
    except (OSError, ValueError, RecursionError) as exc:
        raise HTTPException(status_code=404, detail="APK metadata unavailable") from exc


@router.get("/v1/ufh/apk/download")
def ufh_apk_download() -> FileResponse:
    directory = _apk_dir()
    apk = directory / "app-debug.apk"
    try:
        metadata = _read_apk_metadata(directory)
    except (OSError, ValueError, RecursionError):
        metadata = None
    digest = metadata.get("sha256") if isinstance(metadata, dict) else None

    try:
        apk_stat = apk.stat()
        if not stat.S_ISREG(apk_stat.st_mode):
            raise HTTPException(status_code=404, detail="APK unavailable")
        if not isinstance(digest, str) or len(digest) != 64 or any(
            char not in "0123456789abcdefABCDEF" for char in digest
        ):
            with apk.open("rb") as artifact:
                digest = hashlib.file_digest(artifact, "sha256").hexdigest()
    except OSError as exc:
        raise HTTPException(status_code=404, detail="APK unavailable") from exc

    return FileResponse(
        apk,
        stat_result=apk_stat,
        filename="ufh-intranet.apk",
        media_type="application/vnd.android.package-archive",
        headers={"Cache-Control": "no-store", "X-APK-SHA256": digest},
    )


@router.get("/ui", include_in_schema=False)
def ui_index() -> Response:
    return _asset("/ui")


@router.get("/ui/app.js", include_in_schema=False)
def ui_app_js() -> Response:
    return _asset("/ui/app.js")


@router.get("/ui/styles.css", include_in_schema=False)
def ui_styles() -> Response:
    return _asset("/ui/styles.css")


# -- state helpers ------------------------------------------------------------------------


class InMemorySessionStore:
    """Minimal injectable session store (list / record / delete)."""

    def __init__(self) -> None:
        self._sessions: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def record(self, session_id: str, prompt: str, reply: str, role: str) -> None:
        with self._lock:
            entry = self._sessions.setdefault(
                session_id, {"session_id": session_id, "title": prompt[:60], "turns": []}
            )
            entry["turns"].append({"prompt": prompt, "reply": reply, "role": role})

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {"session_id": s["session_id"], "title": s["title"], "turns": len(s["turns"])}
                for s in self._sessions.values()
            ]

    def get(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._sessions.get(session_id)

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None


def _state(request: Request) -> Any:
    st = request.app.state
    if getattr(st, "ufh_nonce_authority", None) is None:
        st.ufh_nonce_authority = ActionNonceAuthority(secrets.token_bytes(32))
    if getattr(st, "ufh_feedback_bridge", None) is None:
        st.ufh_feedback_bridge = UfhFeedbackBridge()
    # ONE shared hash chain: browser /action and Android /feedback both land here.
    st.ufh_preference_log = st.ufh_feedback_bridge._log
    if getattr(st, "ufh_session_store", None) is None:
        st.ufh_session_store = InMemorySessionStore()
    if getattr(st, "ufh_active_cancel_tokens", None) is None:
        st.ufh_active_cancel_tokens = {}
    if getattr(st, "ufh_a2ui_drops", None) is None:
        st.ufh_a2ui_drops = 0
    return st


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


def _emit_a2ui(st: Any, frame: dict[str, Any]) -> str | None:
    """Validate+format a frame; drop (and count) on any violation or oversize."""
    try:
        out = format_a2ui_sse_event(frame)
    except (A2UIValidationError, TypeError, ValueError):
        st.ufh_a2ui_drops += 1
        return None
    if len(out.encode()) > MAX_FRAME_BYTES:
        st.ufh_a2ui_drops += 1
        return None
    return out


# -- stream -------------------------------------------------------------------------------


class UFHStreamRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=65536)
    session_id: str = Field(default="default", min_length=1, max_length=128)
    routing_effort: Literal["ultra_fast", "fast", "balanced", "quality"] | None = None
    x_terseness_scale: float | None = None
    x_drafter_scale: float | None = None
    cancel_token: str | None = Field(default=None, max_length=128)

    @field_validator("x_terseness_scale", "x_drafter_scale", mode="before")
    @classmethod
    def _v_scale(cls, value):
        return normalize_terseness_scale(value)


def _default_provider(prompt: str, ctx: dict[str, Any]):
    yield {"role": "frontdoor"}
    for word in prompt.split():
        yield {"token": word + " "}


def _llm_primitives(st: Any) -> Any:
    prims = getattr(st, "llm_primitives", None)
    if prims is not None:
        return prims
    return get_state().llm_primitives


def _backend_base_url(st: Any) -> str | None:
    url = getattr(st, "ufh_backend_base_url", None)
    if url:
        return url
    try:
        prims = _llm_primitives(st)
        urls = getattr(prims, "role_urls", None) or getattr(prims, "server_urls", None) or {}
        return urls.get("frontdoor") or next(iter(urls.values()), None)
    except Exception:  # best-effort probe only
        return None


def _default_orchestrator_stream_provider(request: Request, body: UFHStreamRequest):
    """Resolve the token provider: test seam first, then the real orchestrator backend.

    Raises a structured 503 when neither is available. Never makes a network call itself.
    """
    st = request.app.state
    seam = getattr(st, "ufh_stream_provider", None)
    if seam is not None:
        return seam
    prims = _llm_primitives(st)
    if prims is None:
        raise HTTPException(status_code=503, detail="orchestrator backend not initialized")
    scale = body.x_terseness_scale if body.x_terseness_scale is not None else body.x_drafter_scale
    controls = UFHControls(terseness_scale=scale)

    async def provider(prompt: str, ctx: dict[str, Any]):
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        done = object()
        probe_holder: dict[str, Any] = ctx.setdefault("probe", {})

        def work() -> None:
            try:
                with controls_scope(controls), thinkingless_application_probe() as probe:
                    prims.llm_call(
                        prompt,
                        role="frontdoor",
                        enable_thinking=False,
                        on_chunk=lambda c: loop.call_soon_threadsafe(queue.put_nowait, c),
                    )
                    probe_holder.update(probe)
            except Exception as exc:  # surface as a trace, never crash the stream
                logger.warning("ufh backend call failed: %s", exc)
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, done)

        threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True).start()
        yield {"role": "frontdoor"}
        while True:
            item = await queue.get()
            if item is done:
                return
            if isinstance(item, Exception):
                yield {"trace": f"backend error: {type(item).__name__}"}
                continue
            if isinstance(item, str):
                yield {"token": item}

    return provider


async def _iterate(source: Any):
    if hasattr(source, "__aiter__"):
        async for item in source:
            yield item
    else:
        for item in source:
            yield item


@router.post("/v1/ufh/stream")
async def ufh_stream(body: UFHStreamRequest, request: Request) -> StreamingResponse:
    st = _state(request)
    terse = body.x_terseness_scale if body.x_terseness_scale is not None else 0.0
    drafter = body.x_drafter_scale if body.x_drafter_scale is not None else 0.0
    provider = _default_orchestrator_stream_provider(request, body)
    # Active ONLY when a scale > 0 meets a LoRA-capable backend port (not just scale > 0).
    base_url = _backend_base_url(st)
    lora_active = resolve_thinkingless_lora_application(
        max(terse, drafter), base_url
    )
    cb = st.ufh_nonce_authority.issue(body.session_id, "feedback", "feedback")
    ctx: dict[str, Any] = {
        "session_id": body.session_id,
        "routing_effort": body.routing_effort,
        "x_terseness_scale": body.x_terseness_scale,
        "x_drafter_scale": body.x_drafter_scale,
        "lora": thinkingless_lora_payload(terse) or thinkingless_lora_payload(drafter),
        "backend_base_url": base_url,
    }
    token = body.cancel_token
    if token:
        st.ufh_active_cancel_tokens[token] = False

    async def gen():
        role = "unknown"
        reply: list[str] = []
        cancelled = False
        try:
            yield _sse(
                "meta",
                {
                    "routing_effort": body.routing_effort,
                    "x_terseness_scale": terse,
                    "x_drafter_scale": drafter,
                    "thinkingless_lora_active": lora_active,
                    "role": role,
                    "action_nonce": {
                        "nonce": cb.nonce,
                        "session_id": cb.session_id,
                        "action_id": cb.action_id,
                        "component_id": cb.component_id,
                        "expires_at": cb.expires_at,
                        "signature": cb.signature,
                    },
                },
            )
            async for item in _iterate(provider(body.prompt, ctx)):
                if token and st.ufh_active_cancel_tokens.get(token):
                    cancelled = True
                    break
                if not isinstance(item, dict):
                    continue
                if "role" in item:
                    r = item["role"]
                    role = r if isinstance(r, str) and r in KNOWN_ROLES else "unknown"
                    frame = _emit_a2ui(
                        st,
                        {
                            "component": "status_badge",
                            "component_id": "role-badge",
                            "props": {"label": role, "role": role},
                        },
                    )
                    if frame:
                        yield frame
                if "token" in item and isinstance(item["token"], str):
                    reply.append(item["token"])
                    yield _sse("token", {"text": item["token"]})
                if "trace" in item and isinstance(item["trace"], str):
                    frame = _emit_a2ui(
                        st,
                        {
                            "component": "card",
                            "component_id": f"trace-{len(reply)}",
                            "props": {"title": "Trace", "collapsed": True},
                            "children": [
                                {
                                    "component": "markdown_text",
                                    "component_id": f"trace-text-{len(reply)}",
                                    "props": {"text": item["trace"]},
                                }
                            ],
                        },
                    )
                    if frame:
                        yield frame
                if "a2ui" in item and isinstance(item["a2ui"], dict):
                    frame = _emit_a2ui(st, item["a2ui"])
                    if frame:
                        yield frame
            if cancelled or (token and st.ufh_active_cancel_tokens.get(token)):
                yield _sse("cancelled", {"cancel_token": token})
            else:
                st.ufh_session_store.record(body.session_id, body.prompt, "".join(reply), role)
                applied = bool(ctx.get("probe", {}).get("thinkingless_lora_applied", lora_active))
                yield _sse(
                    "done",
                    {
                        "role": role,
                        "dropped_frames": st.ufh_a2ui_drops,
                        "thinkingless_lora_applied": applied,
                    },
                )
        finally:
            if token:
                st.ufh_active_cancel_tokens.pop(token, None)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


class UFHCancelRequest(BaseModel):
    cancel_token: str = Field(min_length=1, max_length=128)


@router.post("/v1/ufh/cancel")
def ufh_cancel(body: UFHCancelRequest, request: Request) -> dict[str, Any]:
    st = _state(request)
    active = body.cancel_token in st.ufh_active_cancel_tokens
    if active:
        st.ufh_active_cancel_tokens[body.cancel_token] = True
    return {"cancelled": active, "cancel_token": body.cancel_token}


# -- action -------------------------------------------------------------------------------


class UFHActionRequest(BaseModel):
    decision: Literal["accept", "reject", "revise"]
    nonce: str
    session_id: str
    action_id: str
    component_id: str
    expires_at: float
    signature: str
    proposal_id: str | None = None

    @field_validator("expires_at")
    @classmethod
    def _finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("expires_at must be finite")
        return v


@router.post("/v1/ufh/action")
def ufh_action(body: UFHActionRequest, request: Request) -> dict[str, Any]:
    st = _state(request)
    cb = SignedActionCallback(
        body.nonce, body.session_id, body.action_id, body.component_id,
        body.expires_at, body.signature,
    )
    try:
        st.ufh_nonce_authority.verify_and_consume(
            cb, body.session_id, body.action_id, body.component_id
        )
    except NonceError as exc:
        raise HTTPException(status_code=403, detail=f"action rejected: {exc}") from None
    try:
        ev = st.ufh_feedback_bridge.capture(
            signal=body.decision,
            turn_id=body.proposal_id or body.session_id,
            role_path="ui",
            actor="human",
            session_id=body.session_id,
        )
    except (PreferenceRejected, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return {"ok": True, "decision": ev.signal, "event_hash": ev.chain_hash}


# -- sessions -----------------------------------------------------------------------------


@router.get("/v1/ufh/sessions")
def ufh_sessions(request: Request) -> dict[str, Any]:
    return {"sessions": _state(request).ufh_session_store.list()}


@router.get("/v1/ufh/sessions/{session_id}")
def ufh_session_get(session_id: str, request: Request) -> dict[str, Any]:
    entry = _state(request).ufh_session_store.get(session_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="session not found")
    return entry


@router.delete("/v1/ufh/sessions/{session_id}")
def ufh_session_delete(session_id: str, request: Request) -> dict[str, Any]:
    deleted = _state(request).ufh_session_store.delete(session_id)
    return {"deleted": bool(deleted), "session_id": session_id}
