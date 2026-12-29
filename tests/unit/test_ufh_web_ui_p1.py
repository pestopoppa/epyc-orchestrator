"""UFH Sprint 1 Slice 1: Web UI + A2UI SSE bridge gates G1.1..G1.4 (offline)."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api.a2ui_preference_capture import (
    A2UI_ALLOWED_COMPONENTS,
    A2UIValidationError,
    format_a2ui_sse_event,
)
from src.api.models.requests import ChatRequest
from src.api.routes.ufh_ui import CSP, _default_provider, router
from src.ufh_controls import normalize_terseness_scale, thinkingless_lora_payload

STATIC = Path(__file__).resolve().parents[2] / "src" / "api" / "static" / "ufh"


def make_client(provider=None):
    app = FastAPI()
    app.include_router(router)
    # Explicit offline test seam (no orchestrator backend in unit tests).
    app.state.ufh_stream_provider = provider if provider is not None else _default_provider
    app.state.ufh_backend_base_url = "http://127.0.0.1:8070"
    return app, TestClient(app)


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        name, data = "message", None
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        events.append((name, data))
    return events


def stream(client, **kw):
    body = {"prompt": "hello brave world", "session_id": "s1", **kw}
    r = client.post("/v1/ufh/stream", json=body)
    assert r.status_code == 200, r.text
    return parse_sse(r.text)


# -- G1.1 ---------------------------------------------------------------------------------


def test_allowlist_matches_js():
    js = (STATIC / "app.js").read_text()
    for comp in A2UI_ALLOWED_COMPONENTS:
        assert f'"{comp}"' in js
    assert len(A2UI_ALLOWED_COMPONENTS) == 8


@pytest.mark.parametrize(
    "frame",
    [
        {"component": "iframe", "component_id": "x"},
        {"component": "card", "component_id": "x", "props": {"t": "<script>alert(1)</script>"}},
        {"component": "card", "component_id": "x", "props": {"t": "javascript:alert(1)"}},
        {"component": "markdown_text", "component_id": "x", "props": {"t": "<b onclick=x()>"}},
    ],
)
def test_g11_invalid_frames_rejected(frame):
    with pytest.raises(A2UIValidationError):
        format_a2ui_sse_event(frame)


def test_g11_bridge_drops_bad_and_oversize_frames():
    def provider(prompt, ctx):
        yield {"a2ui": {"component": "bogus", "component_id": "a"}}
        yield {"a2ui": {"component": "card", "component_id": "b", "props": {"t": "<script>"}}}
        yield {"a2ui": {"component": "markdown_text", "component_id": "c",
                        "props": {"text": "x" * 70000}}}
        yield {"a2ui": {"component": "markdown_text", "component_id": "d", "props": {"text": "ok"}}}
        yield {"token": "t"}

    app, c = make_client(provider)
    ev = stream(c)
    a2ui = [d for n, d in ev if n == "a2ui"]
    assert [f["component_id"] for f in a2ui] == ["d"]
    assert app.state.ufh_a2ui_drops == 3
    assert ev[-1][1]["dropped_frames"] == 3


# -- G1.2 ---------------------------------------------------------------------------------


def action_body(nonce, decision="accept"):
    return {"decision": decision, **nonce}


def test_g12_nonce_single_use_and_replay():
    _, c = make_client()
    nonce = stream(c)[0][1]["action_nonce"]
    assert c.post("/v1/ufh/action", json=action_body(nonce)).status_code == 200
    assert c.post("/v1/ufh/action", json=action_body(nonce)).status_code in (400, 403)


def test_g12_expired_and_tampered_nonce():
    app, c = make_client()
    nonce = stream(c)[0][1]["action_nonce"]
    tampered = {**nonce, "action_id": "other"}
    assert c.post("/v1/ufh/action", json=action_body(tampered)).status_code == 403
    auth = app.state.ufh_nonce_authority
    auth._clock = lambda: time.time() + 10_000
    assert c.post("/v1/ufh/action", json=action_body(nonce)).status_code == 403


# -- G1.3 ---------------------------------------------------------------------------------


def test_g13_static_files_clean():
    for name in ("index.html", "app.js", "styles.css"):
        txt = (STATIC / name).read_text()
        assert not re.search(r"https?://|//cdn|@import\s+url", txt), name
        assert "javascript:" not in txt.replace("javascript\\s*:", ""), name
        assert "innerHTML" not in txt
    html = (STATIC / "index.html").read_text()
    assert not re.search(r"<script(?![^>]*\bsrc=)", html)
    assert not re.search(r"<script[^>]*>\s*[^<\s]", html)
    assert not re.search(r"\sstyle\s*=", html)
    assert not re.search(r"\son[a-z]+\s*=", html)
    assert not re.search(r"<style", html)


def test_g13_csp_header():
    _, c = make_client()
    for path in ("/ui", "/ui/app.js", "/ui/styles.css"):
        r = c.get(path)
        assert r.status_code == 200
        assert r.headers["content-security-policy"] == CSP
        assert "default-src 'self'" in r.headers["content-security-policy"]


# -- G1.4 ---------------------------------------------------------------------------------


def test_apk_missing_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_UFH_APK_DIR", str(tmp_path))
    _, client = make_client()

    assert client.get("/v1/ufh/apk/latest").status_code == 404
    assert client.get("/v1/ufh/apk/download").status_code == 404


@pytest.mark.parametrize("valid_metadata", [True, False])
def test_apk_latest_and_download(tmp_path, monkeypatch, valid_metadata):
    monkeypatch.setenv("ORCHESTRATOR_UFH_APK_DIR", str(tmp_path))
    _, client = make_client()
    apk = b"PK\x03\x04\x00\xff"
    digest = hashlib.sha256(apk).hexdigest()
    metadata = {"version": "1.0", "sha256": digest}
    (tmp_path / "latest.json").write_text(
        json.dumps(metadata) if valid_metadata else "{",
        encoding="utf-8",
    )
    (tmp_path / "app-debug.apk").write_bytes(apk)

    latest = client.get("/v1/ufh/apk/latest")
    if valid_metadata:
        assert latest.status_code == 200
        assert latest.json() == metadata
        assert latest.headers["cache-control"] == "no-store"
    else:
        assert latest.status_code == 404

    with client.stream("GET", "/v1/ufh/apk/download") as download:
        assert download.status_code == 200
        assert download.headers["content-type"] == "application/vnd.android.package-archive"
        assert download.headers["content-disposition"] == 'attachment; filename="ufh-intranet.apk"'
        assert download.headers["cache-control"] == "no-store"
        assert download.headers["x-apk-sha256"] == digest
        assert b"".join(download.iter_bytes()) == apk


def test_g14_routes_mounted_in_api_router():
    from src.api.routes import create_api_router

    paths = {getattr(r, "path", "") for r in create_api_router().routes}
    for p in ("/ui", "/ui/app.js", "/ui/styles.css", "/v1/ufh/stream", "/v1/ufh/action",
              "/v1/ufh/cancel", "/v1/ufh/sessions"):
        assert p in paths


# -- streaming / roles / traces -----------------------------------------------------------


def test_streaming_incremental_and_meta():
    _, c = make_client()
    ev = stream(c, routing_effort="quality")
    assert ev[0][0] == "meta"
    assert ev[0][1]["routing_effort"] == "quality"
    assert ev[0][1]["x_terseness_scale"] == 0.0
    assert ev[0][1]["thinkingless_lora_active"] is False
    toks = [d["text"] for n, d in ev if n == "token"]
    assert toks == ["hello ", "brave ", "world "]


def test_role_badge_and_unknown_fallback():
    def provider(prompt, ctx):
        yield {"role": "architect_critic"}
        yield {"role": "mystery"}

    _, c = make_client(provider)
    badges = [d for n, d in stream(c) if n == "a2ui"]
    assert [b["props"]["role"] for b in badges] == ["architect_critic", "unknown"]


def test_trace_collapsed_by_default():
    def provider(prompt, ctx):
        yield {"trace": "thinking..."}

    _, c = make_client(provider)
    card = next(d for n, d in stream(c) if n == "a2ui")
    assert card["component"] == "card" and card["props"]["collapsed"] is True
    assert "innerHTML" not in (STATIC / "app.js").read_text()


@pytest.mark.parametrize("effort", ["ultra_fast", "fast", "balanced", "quality"])
def test_effort_echoed(effort):
    _, c = make_client()
    assert stream(c, routing_effort=effort)[0][1]["routing_effort"] == effort


def test_invalid_effort_422():
    _, c = make_client()
    r = c.post("/v1/ufh/stream", json={"prompt": "x", "routing_effort": "turbo"})
    assert r.status_code == 422


# -- cancel / sessions --------------------------------------------------------------------


def test_cancel_stops_stream():
    holder = {}

    def provider(prompt, ctx):
        yield {"token": "a"}
        holder["client"].post("/v1/ufh/cancel", json={"cancel_token": "tok"})
        yield {"token": "b"}

    app, c = make_client(provider)
    holder["client"] = c
    # Cancel is issued mid-stream via the provider; the next item must not be emitted.
    ev = stream(c, cancel_token="tok")
    names = [n for n, _ in ev]
    assert "cancelled" in names and "done" not in names
    assert [d["text"] for n, d in ev if n == "token"] == ["a"]
    assert c.post("/v1/ufh/cancel", json={"cancel_token": "tok"}).json()["cancelled"] is False


def test_retry_runs_again_and_sessions_reload_delete():
    _, c = make_client()
    stream(c)
    stream(c)  # retry
    sessions = c.get("/v1/ufh/sessions").json()["sessions"]
    assert sessions[0]["session_id"] == "s1" and sessions[0]["turns"] == 2
    assert len(c.get("/v1/ufh/sessions/s1").json()["turns"]) == 2
    assert c.delete("/v1/ufh/sessions/s1").json()["deleted"] is True
    assert c.get("/v1/ufh/sessions").json()["sessions"] == []
    assert c.get("/v1/ufh/sessions/s1").status_code == 404


# -- terseness ----------------------------------------------------------------------------


def test_terseness_payload():
    assert thinkingless_lora_payload(None) is None
    assert thinkingless_lora_payload(0.0) is None
    assert thinkingless_lora_payload(0.5) == "thinkingless_lora.gguf:0.5"
    assert thinkingless_lora_payload(2.0) == "thinkingless_lora.gguf:2.0"


@pytest.mark.parametrize("bad", [-0.1, 2.5, float("nan"), float("inf"), True, "x"])
def test_terseness_invalid(bad):
    with pytest.raises(ValueError):
        normalize_terseness_scale(bad)


def test_chat_request_terseness_validation():
    assert ChatRequest(prompt="hi").x_terseness_scale is None
    assert ChatRequest(prompt="hi", x_terseness_scale=0.5).x_terseness_scale == 0.5
    assert ChatRequest(prompt="hi", x_drafter_scale=2.0).x_drafter_scale == 2.0
    for bad in (-0.1, 2.5, float("nan"), True):
        with pytest.raises(ValidationError):
            ChatRequest(prompt="hi", x_terseness_scale=bad)


def test_stream_terseness_opt_in_and_invalid():
    _, c = make_client()
    m = stream(c, x_terseness_scale=0.5)[0][1]
    assert m["x_terseness_scale"] == 0.5 and m["thinkingless_lora_active"] is True
    assert stream(c, x_terseness_scale=0.0)[0][1]["thinkingless_lora_active"] is False
    assert stream(c, x_drafter_scale=1.0)[0][1]["thinkingless_lora_active"] is True
    for bad in (-0.1, 2.5, True):
        r = c.post("/v1/ufh/stream", json={"prompt": "x", "x_terseness_scale": bad})
        assert r.status_code == 422


# -- Package 2A glue ------------------------------------------------------------------------


def test_lora_active_requires_lora_port_and_scale(monkeypatch):
    from src.ufh_controls import resolve_thinkingless_lora_application as r

    monkeypatch.delenv("ORCHESTRATOR_UFH_LORA_PORTS", raising=False)
    assert r(0.5, "http://h:8070") is True
    assert r(0.0, "http://h:8070") is False and r(None, "http://h:8070") is False
    assert r(0.5, "http://h:8080") is False and r(0.5, None) is False
    app, c = make_client()
    assert stream(c, x_terseness_scale=0.5)[0][1]["thinkingless_lora_active"] is True
    assert stream(c, x_terseness_scale=0.0)[0][1]["thinkingless_lora_active"] is False
    app.state.ufh_backend_base_url = "http://127.0.0.1:8080"
    assert stream(c, x_terseness_scale=0.5)[0][1]["thinkingless_lora_active"] is False


def test_apply_lora_payload_terseness_and_byte_identical(monkeypatch):
    from src.ufh_controls import UFHControls, apply_lora_to_payload, controls_scope

    monkeypatch.delenv("ORCHESTRATOR_UFH_DEFAULT_LORA_MODE", raising=False)
    assert apply_lora_to_payload({"a": 1}, "http://h:8070") == {"a": 1}
    with controls_scope(UFHControls(terseness_scale=0.0)):
        assert apply_lora_to_payload({"a": 1}, "http://h:8070") == {"a": 1}
    with controls_scope(UFHControls(terseness_scale=0.5)):
        assert apply_lora_to_payload({"a": 1}, "http://h:8080") == {"a": 1}
        assert apply_lora_to_payload({"a": 1}, "http://h:8070")["lora"][0]["scale"] == 0.5


def test_stream_503_without_backend_or_seam():
    app = FastAPI()
    app.include_router(router)
    r = TestClient(app).post("/v1/ufh/stream", json={"prompt": "hi"})
    assert r.status_code == 503
    assert r.json() == {"detail": "orchestrator backend not initialized"}


def test_stream_uses_live_app_state_when_starlette_state_has_no_backend(monkeypatch):
    from src.api import state

    class Prims:
        server_urls = {"frontdoor": "http://h:8070"}

        def llm_call(self, prompt, role, on_chunk, *, enable_thinking):
            assert role == "frontdoor"
            assert enable_thinking is False
            on_chunk(prompt.upper())

    monkeypatch.delenv("ORCHESTRATOR_UFH_LORA_PORTS", raising=False)
    monkeypatch.setattr(state, "_state", state.AppState(llm_primitives=Prims()))
    app = FastAPI()
    app.include_router(router)
    assert not hasattr(app.state, "llm_primitives")

    response = TestClient(app).post(
        "/v1/ufh/stream", json={"prompt": "hello", "x_terseness_scale": 0.5}
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert events[0][1]["thinkingless_lora_active"] is True
    assert ("token", {"text": "HELLO"}) in events
    assert events[-1][0] == "done"


def test_served_js_reports_stream_http_errors_in_status():
    _, client = make_client()
    response = client.get("/ui/app.js")
    assert response.status_code == 200
    send = response.text.split("async function send(", 1)[1].split("async function cancel(", 1)[0]
    error = send.split("if (!resp.ok)", 1)[1].split("var reader", 1)[0]
    assert "await resp.text()" in error
    assert "JSON.parse(detail)" in error
    assert "payload?.detail" in error
    assert re.search(r'\$\("status"\)\.textContent = .*resp\.status.*detail', error)
    assert "return;" in error
    assert "finally {" in send
    assert "state.controller = null;" in send
    assert "state.cancel = null;" in send


def test_stream_delegates_to_llm_primitives_and_reports_actual_lora():
    from src.ufh_controls import apply_lora_to_payload

    class Prims:
        def llm_call(self, prompt, role="worker", on_chunk=None, **kw):
            apply_lora_to_payload({}, "http://h:8070")
            for t in ("a ", "b "):
                on_chunk(t)
            return "a b "

    app = FastAPI()
    app.include_router(router)
    app.state.llm_primitives = Prims()
    app.state.ufh_backend_base_url = "http://h:8070"
    ev = stream(TestClient(app), x_terseness_scale=0.5)
    assert [d["text"] for n, d in ev if n == "token"] == ["a ", "b "]
    assert ev[0][1]["thinkingless_lora_active"] is True
    assert ev[-1][1]["thinkingless_lora_applied"] is True


def test_browser_action_and_android_feedback_share_one_chain():
    from src.api.routes.ufh_feedback_drawer import router as fb_router

    app, c = make_client()
    app.include_router(fb_router)
    nonce = stream(c)[0][1]["action_nonce"]
    assert c.post("/v1/ufh/action", json=action_body(nonce)).status_code == 200
    r = c.post("/v1/ufh/feedback", json={"signal": "reject", "turn_id": "t2"})
    assert r.status_code == 200
    bridge = app.state.ufh_feedback_bridge
    assert len(bridge._log) == 2 and bridge.verify_chain() == (True, None)
    assert app.state.ufh_preference_log is bridge._log
    assert c.get("/v1/ufh/feedback/verify").json()["valid"] is True
