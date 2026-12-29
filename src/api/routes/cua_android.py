"""Android CUA planning, confirmation, and screenshot eligibility endpoints."""

import asyncio
import time

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from src.cua.android_cua_duplex import (
    AndroidCuaDuplexCloseRequest,
    AndroidCuaDuplexCloseResponse,
    AndroidCuaDuplexDeltaRequest,
    AndroidCuaDuplexDeltaResponse,
    AndroidCuaDuplexInterruptRequest,
    AndroidCuaDuplexInterruptResponse,
    AndroidCuaDuplexSessionRequest,
    AndroidCuaDuplexSessionResponse,
    android_cua_duplex_controller,
    format_cua_sse_event,
    is_lan_or_tailscale_host,
)

from src.cua.android_cua_planner import (
    AndroidCuaConfirmRequest,
    AndroidCuaConfirmResponse,
    AndroidCuaPlanRequest,
    AndroidCuaPlanResponse,
    AndroidCuaScreenshotFallbackRequest,
    AndroidCuaScreenshotFallbackResponse,
    android_cua_confirmation_service,
    evaluate_screenshot_fallback,
    plan_android_cua_action,
)

router = APIRouter(prefix="/cua/android")


@router.post("/plan")
def plan_android(req: AndroidCuaPlanRequest) -> AndroidCuaPlanResponse:
    return plan_android_cua_action(req)


@router.post("/confirm")
def confirm_android(req: AndroidCuaConfirmRequest) -> AndroidCuaConfirmResponse:
    return android_cua_confirmation_service.confirm_android_cua_action(req)


@router.post("/screenshot-fallback")
def screenshot_fallback(
    req: AndroidCuaScreenshotFallbackRequest,
) -> AndroidCuaScreenshotFallbackResponse:
    return evaluate_screenshot_fallback(req)


def _duplex_peer_allowed(request: Request) -> bool:
    server = request.scope.get("server")
    return (
        request.client is not None
        and is_lan_or_tailscale_host(request.client.host)
        and server is not None
        and is_lan_or_tailscale_host(server[0])
    )


def _require_duplex_peer(request: Request) -> None:
    if not _duplex_peer_allowed(request):
        raise HTTPException(status_code=403, detail="duplex_host_not_allowed")


@router.post("/duplex/session")
def open_duplex_session(
    req: AndroidCuaDuplexSessionRequest, request: Request
) -> AndroidCuaDuplexSessionResponse:
    if req.opt_in_enabled and not _duplex_peer_allowed(request):
        return AndroidCuaDuplexSessionResponse(ok=False, reason="duplex_host_not_allowed")
    return android_cua_duplex_controller.open_session(req)


@router.post("/duplex/delta")
def duplex_delta(
    req: AndroidCuaDuplexDeltaRequest, request: Request
) -> AndroidCuaDuplexDeltaResponse:
    _require_duplex_peer(request)
    return android_cua_duplex_controller.process_delta(req)


@router.post("/duplex/interrupt")
def duplex_interrupt(
    req: AndroidCuaDuplexInterruptRequest, request: Request
) -> AndroidCuaDuplexInterruptResponse:
    _require_duplex_peer(request)
    return android_cua_duplex_controller.interrupt(req)


@router.get("/duplex/events/{session_id}")
async def duplex_events(
    session_id: str, request: Request, once: bool = False, after_seq: int = Query(0, ge=0)
) -> StreamingResponse:
    _require_duplex_peer(request)

    async def stream():
        cursor = after_seq
        keepalive_at = time.monotonic() + 15
        while True:
            for event in android_cua_duplex_controller.drain_events(session_id, cursor):
                cursor = event.seq
                yield format_cua_sse_event(event)
            if once or android_cua_duplex_controller.stream_finished(session_id, cursor):
                return
            if await request.is_disconnected():
                return
            if time.monotonic() >= keepalive_at:
                yield ": keepalive\n\n"
                keepalive_at = time.monotonic() + 15
            await asyncio.sleep(0.1)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/duplex/close")
def close_duplex_session(
    req: AndroidCuaDuplexCloseRequest, request: Request
) -> AndroidCuaDuplexCloseResponse:
    _require_duplex_peer(request)
    return android_cua_duplex_controller.close_session(req.session_id)
