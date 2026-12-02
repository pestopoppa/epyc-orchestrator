"""HS-19d.P0 zero-inference preflight tests (mocked backend, synthetic GGUF headers)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.api.routes.v1_parallel_tools_preflight import (
    audit_tap_tool_call_retention,
    extract_multi_tool_calls,
    probe_gguf_parallel_tool_calls_support,
)
from src.api.state import get_state, reset_state
from src.features import reset_features

REAL_MODEL = Path("/mnt/raid0/llm/models/Qwen3.6-35B-A3B-MTP-Q8_0.gguf")

CALLS = [
    {
        "id": "call_a",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Rome"}'},
    },
    {
        "id": "call_b",
        "type": "function",
        "function": {"name": "get_time", "arguments": '{"tz": "CET"}'},
    },
]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "false")
    reset_features()
    reset_state()
    get_state()
    primitives = MagicMock()
    primitives.total_tokens_generated = 7
    primitives.chat_completion_call.return_value = {
        "content": "",
        "tool_calls": CALLS,
        "usage": None,
    }
    import src.llm_primitives as llm_primitives_module

    monkeypatch.setattr(llm_primitives_module, "LLMPrimitives", lambda **_k: primitives)
    with TestClient(app, raise_server_exceptions=False) as c:
        state = get_state()
        if state.registry is None:
            state.registry = MagicMock()
        yield c
    reset_features()


def _body(**kw):
    body = {
        "model": "frontdoor",
        "messages": [{"role": "user", "content": "weather and time in Rome?"}],
        "tools": [
            {"type": "function", "function": {"name": n, "parameters": {"type": "object"}}}
            for n in ("get_weather", "get_time")
        ],
        "parallel_tool_calls": True,
        "x_tool_mode": "client",
        "x_session_id": "hs19d-p0",
    }
    body.update(kw)
    return body


def _sse_chunks(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            out.append(json.loads(line[6:]))
    return out


def test_endpoint_non_streaming_keeps_multi_tool_calls(client):
    r = client.post("/v1/chat/completions", json=_body())
    assert r.status_code == 200, r.text
    rep = extract_multi_tool_calls(r.json())
    assert rep["ok"], rep
    assert [(c["id"], c["name"], c["arguments"]) for c in rep["calls"]] == [
        (c["id"], c["function"]["name"], c["function"]["arguments"]) for c in CALLS
    ]
    assert r.json()["choices"][0]["finish_reason"] == "tool_calls"


def test_endpoint_streaming_keeps_multi_tool_calls(client):
    r = client.post("/v1/chat/completions", json=_body(stream=True))
    assert r.status_code == 200, r.text
    rep = extract_multi_tool_calls(_sse_chunks(r.text))
    assert rep["ok"], rep
    assert rep["mode"] == "stream"
    assert [c["index"] for c in rep["calls"]] == [0, 1]
    assert [(c["id"], c["name"], c["arguments"]) for c in rep["calls"]] == [
        (c["id"], c["function"]["name"], c["function"]["arguments"]) for c in CALLS
    ]


def test_extract_flags_single_or_truncated():
    payload = {"choices": [{"message": {"tool_calls": [CALLS[0]]}}]}
    assert not extract_multi_tool_calls(payload)["ok"]
    bad = json.loads(json.dumps(CALLS))
    bad[1]["function"]["arguments"] = '{"tz": "CE'
    rep = extract_multi_tool_calls({"choices": [{"message": {"tool_calls": bad}}]})
    assert not rep["ok"] and any("not valid JSON" in i for i in rep["issues"])


def _kv_str(key: str, val: str) -> bytes:
    k = key.encode()
    v = val.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", 8) + struct.pack("<Q", len(v)) + v


def _kv_u32(key: str, val: int) -> bytes:
    k = key.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", 4) + struct.pack("<I", val)


def _kv_str_array(key: str, vals: list[str]) -> bytes:
    k = key.encode()
    body = b"".join(struct.pack("<Q", len(s.encode())) + s.encode() for s in vals)
    return (
        struct.pack("<Q", len(k))
        + k
        + struct.pack("<I", 9)
        + struct.pack("<IQ", 8, len(vals))
        + body
    )


def _gguf(tmp_path: Path, name: str, template: str | None) -> Path:
    kvs = [
        _kv_str("general.architecture", "qwen"),
        _kv_str_array("tokenizer.ggml.tokens", ["a", "b"]),
    ]
    if template is not None:
        kvs.append(_kv_str("tokenizer.chat_template", template))
    kvs.append(_kv_u32("general.alignment", 32))
    p = tmp_path / name
    p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))
    return p


def test_probe_parallel_capable_template(tmp_path):
    tpl = "{% for tool_call in message.tool_calls %}<tool_call>{{ tool_call.function.name }}</tool_call>{% endfor %}"
    rep = probe_gguf_parallel_tool_calls_support(_gguf(tmp_path, "p.gguf", tpl))
    assert rep["has_chat_template"] and rep["supports_parallel_tool_calls"]
    assert rep["matched_markers"] and len(rep["template_sha256"]) == 64


def test_probe_single_call_and_missing_template(tmp_path):
    single = probe_gguf_parallel_tool_calls_support(
        _gguf(tmp_path, "s.gguf", "{{ message.tool_calls[0].function.name }}")
    )
    assert single["has_chat_template"] and not single["supports_parallel_tool_calls"]
    none = probe_gguf_parallel_tool_calls_support(_gguf(tmp_path, "n.gguf", None))
    assert not none["has_chat_template"] and none["template_sha256"] is None


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="real model not on disk")
def test_probe_real_model_header():
    rep = probe_gguf_parallel_tool_calls_support(REAL_MODEL)
    assert rep["has_chat_template"]
    assert isinstance(rep["supports_parallel_tool_calls"], bool)


def test_tap_audit_retained_and_task_parts():
    rec = {"parts": [{"type": "task"}, {"type": "task"}, {"type": "text"}], "tool_calls": CALLS}
    rep = audit_tap_tool_call_retention([rec])
    assert rep["task_parts"] == 2 and rep["retained_tool_calls"] == 2
    assert rep["join_ready"] and not rep["problems"]


def test_tap_audit_detects_dropped_and_truncated():
    cut = json.loads(json.dumps(CALLS))
    cut[0]["function"]["arguments"] = '{"city": "Ro'
    del cut[1]["function"]["arguments"]
    rep = audit_tap_tool_call_retention([{"parts": [{"type": "task"}] * 2, "tool_calls": cut}])
    assert rep["dropped_tool_calls"] == 2 and not rep["join_ready"]
    assert (
        audit_tap_tool_call_retention([{"parts": [{"type": "task"}], "content": "x"}])["join_ready"]
        is False
    )


# --- parallel_tool_calls forwarding (model -> route -> primitives payload) ---


def test_request_model_parallel_tool_calls_field():
    from src.api.models.openai import OpenAIChatRequest

    msgs = [{"role": "user", "content": "hi"}]
    assert OpenAIChatRequest(messages=msgs).parallel_tool_calls is None
    assert OpenAIChatRequest(messages=msgs, parallel_tool_calls=True).parallel_tool_calls is True
    assert OpenAIChatRequest(messages=msgs, parallel_tool_calls=False).parallel_tool_calls is False


def _forwarded_kwargs(client, **kw):
    body = _body(**kw)
    if body.get("parallel_tool_calls", 0) is None:
        del body["parallel_tool_calls"]
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    import src.llm_primitives as m

    return m.LLMPrimitives().chat_completion_call.call_args.kwargs


@pytest.mark.parametrize("val", [True, False])
def test_route_forwards_parallel_tool_calls(client, val):
    assert _forwarded_kwargs(client, parallel_tool_calls=val)["parallel_tool_calls"] is val


def test_route_omits_parallel_tool_calls_when_unset(client):
    assert "parallel_tool_calls" not in _forwarded_kwargs(client, parallel_tool_calls=None)


@pytest.mark.parametrize("val", [True, False, None])
def test_primitives_payload_parallel_tool_calls(val):
    from src.llm_primitives import LLMPrimitives

    p = LLMPrimitives(mock_mode=False)
    p.mock_mode = False
    seen = {}

    def fake_real_call(*_a, **_k):
        seen.update(p._chat_payload_ctx.get())
        return "ok"

    p._real_call = fake_real_call
    p.chat_completion_call(
        [{"role": "user", "content": "x"}], role="frontdoor", parallel_tool_calls=val
    )
    if val is None:
        assert "parallel_tool_calls" not in seen
    else:
        assert seen["parallel_tool_calls"] is val


# --- tap emission wiring (inference.py -> TapWriter) ---


class _DuckStub:
    """Duck-typed tap: write_response(text) without a tool_calls kwarg."""

    def __init__(self):
        self.seen = []

    def write_chunk(self, c):
        pass

    def write_response(self, text):
        self.seen.append(text)

    def set_metadata(self, **kw):
        self.seen.append(kw)


def _drive_tap(tmp_path, *, text, calls, streamed, chunks=()):
    from types import SimpleNamespace

    from src.llm_primitives.inference import _tap_record_tool_calls
    from src.runtime.inference_tap import TapWriter

    p = tmp_path / "tap.log"
    tap = TapWriter(str(p))
    for c in chunks:
        tap.write_chunk(c)
    result = SimpleNamespace(output=text, tool_calls=calls)
    request = SimpleNamespace(chat_payload={"messages": []})
    _tap_record_tool_calls(tap, result, request, streamed=streamed)
    tap.close()
    return p.read_text(), tap


def _audit(out):
    from src.runtime.inference_tap import parse_tap_tool_calls

    got = parse_tap_tool_calls(out)
    return got, audit_tap_tool_call_retention([{"tool_calls": got}])


def test_tap_nonstream_empty_text_two_parallel_calls(tmp_path):
    out, tap = _drive_tap(tmp_path, text="", calls=CALLS, streamed=False)
    got, rep = _audit(out)
    assert got == CALLS and rep["join_ready"] and rep["retained_tool_calls"] == 2
    assert not rep["problems"]
    assert tap._metadata["client_tool_calls"] == ["get_weather", "get_time"]


def test_tap_stream_prose_plus_two_calls(tmp_path):
    out, tap = _drive_tap(
        tmp_path, text="Let me check.", calls=CALLS, streamed=True, chunks=("Let me ", "check.")
    )
    assert "Let me check." in out and "TOOL_CALLS_JSON: " in out
    got, rep = _audit(out)
    assert got == CALLS and rep["join_ready"] and rep["retained_tool_calls"] == 2
    assert tap._metadata["client_tool_calls"] == ["get_weather", "get_time"]


@pytest.mark.parametrize("empty", [None, []])
@pytest.mark.parametrize("streamed", [False, True])
def test_tap_no_tool_turn_unchanged_and_duck_stub(tmp_path, empty, streamed):
    from types import SimpleNamespace

    from src.llm_primitives.inference import _tap_record_tool_calls

    chunks = ("plain",) if streamed else ()
    out, _ = _drive_tap(tmp_path, text="plain", calls=empty, streamed=streamed, chunks=chunks)
    assert "TOOL_CALLS_JSON" not in out and "plain" in out

    stub = _DuckStub()
    result = SimpleNamespace(output="plain", tool_calls=empty)
    _tap_record_tool_calls(stub, result, SimpleNamespace(chat_payload={}), streamed=streamed)
    meta = {"client_tool_calls": []}
    assert stub.seen == ([meta] if streamed else ["plain", meta])
