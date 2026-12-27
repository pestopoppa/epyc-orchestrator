"""/chat/stream legacy path: force_mode='direct' must bypass the REPL loop."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.api.models.requests import ChatRequest
from src.api.routes import chat as chat_mod


async def _collect(resp) -> str:
    out = []
    async for chunk in resp.body_iterator:
        out.append(chunk.decode() if isinstance(chunk, bytes) else str(chunk))
    return "".join(out)


def _state():
    return SimpleNamespace(progress_logger=MagicMock(), registry=None, health_tracker=None)


def _patches(prims):
    return (
        patch.object(chat_mod, "features", return_value=SimpleNamespace(unified_streaming=False)),
        patch.object(chat_mod, "ensure_memrl_initialized", lambda s: None),
        patch.object(chat_mod, "LLMPrimitives", return_value=prims),
        patch.object(chat_mod, "score_completed_task", lambda *a, **k: None),
    )


@pytest.mark.asyncio
async def test_direct_mode_bypasses_repl():
    prims = MagicMock()
    prims.llm_call.return_value = "Hello there. How can I help?"
    prims.request_context = None
    req = ChatRequest(prompt="hi", real_mode=True, mock_mode=False, force_mode="direct")
    repl = MagicMock(side_effect=AssertionError("REPL must not run"))
    p = _patches(prims)
    with p[0], p[1], p[2], p[3], patch(
        "src.api.routes.chat_pipeline.stream_adapter._stream_repl", repl
    ):
        resp = await chat_mod.chat_stream(req, state=_state(), http_request=None)
        body = await _collect(resp)
    repl.assert_not_called()
    prims.llm_call.assert_called_once()
    assert "turn_start" in body and "Hello there." in body and "turn_end" in body
    assert body.rstrip().endswith("[DONE]")
    assert body.count("\"type\": \"turn_start\"") == 1


@pytest.mark.asyncio
async def test_repl_mode_still_uses_repl():
    prims = MagicMock()
    prims.request_context = None
    called = {}

    async def fake_repl(*a, **k):
        called["yes"] = True
        yield {"event": "token", "data": json.dumps({"type": "token", "content": "r"})}
        yield done_marker()

    def done_marker():
        return chat_mod.done_event()

    req = ChatRequest(prompt="hi", real_mode=True, mock_mode=False, force_mode="repl")
    p = _patches(prims)
    with p[0], p[1], p[2], p[3], patch(
        "src.api.routes.chat_pipeline.stream_adapter._stream_repl", fake_repl
    ):
        resp = await chat_mod.chat_stream(req, state=_state(), http_request=None)
        await _collect(resp)
    assert called.get("yes")
    prims.llm_call.assert_not_called()


@pytest.mark.asyncio
async def test_mock_mode_keeps_mock_path():
    req = ChatRequest(prompt="hi", mock_mode=True, real_mode=False, force_mode="direct")
    p = _patches(MagicMock())
    with p[0], p[1], p[2] as ctor, p[3]:
        resp = await chat_mod.chat_stream(req, state=_state(), http_request=None)
        body = await _collect(resp)
    ctor.assert_not_called()
    assert "[DONE]" in body
