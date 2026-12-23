"""Anthropic Messages ingress (default OFF) -> openai_chat_completions translation."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.dependencies import dep_app_state
from src.api.models.openai import OpenAIChatResponse, OpenAIChoice, OpenAIMessage, OpenAIUsage
from src.api.routes import anthropic_compat as ac
from src.api.routes import openai_compat


class Fake:
    def __init__(self):
        self.reqs = []
        self.message = OpenAIMessage(role="assistant", content="hello")
        self.finish = "stop"
        self.usage = OpenAIUsage(prompt_tokens=100, completion_tokens=5)

    async def __call__(self, req, http_request, state):
        self.reqs.append(req)
        return OpenAIChatResponse(
            choices=[OpenAIChoice(message=self.message, finish_reason=self.finish)], usage=self.usage
        )


def _call(name, args, cid="call_1"):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


@pytest.fixture
def env(monkeypatch):
    fake = Fake()
    monkeypatch.setattr(openai_compat, "openai_chat_completions", fake)
    monkeypatch.setenv(ac.ENABLED_ENV, "1")
    monkeypatch.setattr(ac, "_seen_cache_prefixes", set())
    ac.set_audit_sink(None)
    app = FastAPI()
    app.include_router(ac.router, prefix="/v1")
    app.dependency_overrides[dep_app_state] = lambda: object()
    yield TestClient(app), fake
    ac.set_audit_sink(None)


def body(**kw):
    b = {"model": "frontdoor", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}
    b.update(kw)
    return b


def test_default_off(monkeypatch):
    monkeypatch.delenv(ac.ENABLED_ENV, raising=False)
    app = FastAPI()
    app.include_router(ac.router, prefix="/v1")
    c = TestClient(app)
    assert c.post("/v1/messages", json=body()).status_code == 404
    assert c.post("/v1/messages/count_tokens", json=body()).status_code == 404
    monkeypatch.setenv(ac.ENABLED_ENV, "0")
    assert c.post("/v1/messages", json=body()).status_code == 404


def test_non_streaming_and_translation(env):
    c, fake = env
    r = c.post("/v1/messages", json=body(system=[{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
                                         temperature=0.3, metadata={"session_id": "s1"},
                                         x_verbosity="terse"))
    j = r.json()
    assert r.status_code == 200 and j["type"] == "message" and j["role"] == "assistant"
    assert j["content"] == [{"type": "text", "text": "hello"}] and j["stop_reason"] == "end_turn"
    q = fake.reqs[0]
    assert q.x_tool_mode == "client" and q.x_session_id == "s1" and q.x_verbosity == "terse"
    assert q.messages[0].role == "system" and q.temperature == 0.3
    assert j["usage"]["cache_creation_input_tokens"] >= 0


def test_stable_session_id(env):
    c, fake = env
    c.post("/v1/messages", json=body())
    c.post("/v1/messages", json=body())
    assert fake.reqs[0].x_session_id == fake.reqs[1].x_session_id


def test_streaming_golden(env):
    c, fake = env
    fake.message = OpenAIMessage(role="assistant", content="hey", reasoning_content="thought")
    r = c.post("/v1/messages", json=body(stream=True))
    events = [ln[7:] for ln in r.text.splitlines() if ln.startswith("event: ")]
    assert events == ["message_start", "content_block_start", "content_block_delta", "content_block_stop",
                      "content_block_start", "content_block_delta", "content_block_stop",
                      "message_delta", "message_stop"]
    assert '"thinking_delta"' in r.text and '"text_delta"' in r.text


def test_streaming_tool_use_input_json_delta(env):
    c, fake = env
    fake.message = OpenAIMessage(role="assistant", content="", tool_calls=[_call("bash", '{"cmd":"ls"}')])
    fake.finish = "tool_calls"
    r = c.post("/v1/messages", json=body(stream=True, tools=[{"name": "bash", "input_schema": {"type": "object"}}]))
    assert "input_json_delta" in r.text and '"stop_reason": "tool_use"' in r.text


def test_tool_roundtrip_is_error_and_parallel(env):
    c, fake = env
    fake.message = OpenAIMessage(role="assistant", content="", tool_calls=[
        _call("a", '{"x":1}', "c1"), _call("b", '{"y":2}', "c2")])
    fake.finish = "tool_calls"
    msgs = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "a", "input": {"k": 1}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "is_error": True,
                                      "content": [{"type": "text", "text": "boom"}]}]},
    ]
    tools = [{"name": "a", "input_schema": {"type": "object"}}, {"name": "b", "input_schema": {"type": "object"}}]
    j = c.post("/v1/messages", json=body(messages=msgs, tools=tools,
                                         tool_choice={"type": "any", "disable_parallel_tool_use": False})).json()
    uses = [b for b in j["content"] if b["type"] == "tool_use"]
    assert [u["input"] for u in uses] == [{"x": 1}, {"y": 2}] and j["stop_reason"] == "tool_use"
    q = fake.reqs[0]
    tool_msg = [m for m in q.messages if m.role == "tool"][0]
    assert tool_msg.tool_call_id == "t1" and "is_error=true" in tool_msg.content and "boom" in tool_msg.content
    assert q.tool_choice == "required"
    assert json.loads(q.messages[1].tool_calls[0]["function"]["arguments"]) == {"k": 1}


def test_strict_tool_choice(env):
    c, fake = env
    tools = [{"name": "a", "input_schema": {"type": "object"}}]
    tc = {"type": "tool", "name": "a"}
    fake.finish = "tool_calls"
    fake.message = OpenAIMessage(role="assistant", content="", tool_calls=[_call("a", '{"ok":true}')])
    r = c.post("/v1/messages", json=body(tools=tools, tool_choice=tc))
    assert r.status_code == 200 and fake.reqs[0].tool_choice == {"type": "function", "function": {"name": "a"}}
    fake.message = OpenAIMessage(role="assistant", content="", tool_calls=[_call("zzz", "{}")])
    assert c.post("/v1/messages", json=body(tools=tools, tool_choice=tc)).status_code == 422
    fake.message = OpenAIMessage(role="assistant", content="", tool_calls=[_call("a", "{not json")])
    assert c.post("/v1/messages", json=body(tools=tools, tool_choice=tc)).status_code == 502
    fake.message = OpenAIMessage(role="assistant", content="plain")
    assert c.post("/v1/messages", json=body(tools=tools, tool_choice=tc)).status_code == 422


def test_thinking_block(env):
    c, fake = env
    fake.message = OpenAIMessage(role="assistant", content="ans", reasoning_content="why")
    j = c.post("/v1/messages", json=body(thinking={"type": "enabled", "budget_tokens": 1024})).json()
    assert j["content"][0]["type"] == "thinking" and j["content"][0]["thinking"] == "why"
    assert j["content"][1]["text"] == "ans"


def test_image_routed_as_image_url(env):
    c, fake = env
    content = [{"type": "text", "text": "see"},
               {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]
    c.post("/v1/messages", json=body(messages=[{"role": "user", "content": content}]))
    parts = fake.reqs[0].messages[0].content
    assert parts[1] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


def test_cache_control_accounting(env):
    c, fake = env
    sysb = [{"type": "text", "text": "x" * 200, "cache_control": {"type": "ephemeral"}}]
    u1 = c.post("/v1/messages", json=body(system=sysb)).json()["usage"]
    u2 = c.post("/v1/messages", json=body(system=sysb)).json()["usage"]
    assert u1["cache_creation_input_tokens"] > 0 and u1["cache_read_input_tokens"] == 0
    assert u2["cache_read_input_tokens"] == u1["cache_creation_input_tokens"] and u2["cache_creation_input_tokens"] == 0


def test_stop_sequences(env):
    c, fake = env
    fake.message = OpenAIMessage(role="assistant", content="abcSTOPdef")
    j = c.post("/v1/messages", json=body(stop_sequences=["STOP"])).json()
    assert j["content"][0]["text"] == "abc" and j["stop_reason"] == "stop_sequence" and j["stop_sequence"] == "STOP"


def test_audit_capture_and_fail_closed(env):
    c, fake = env
    got = []
    ac.set_audit_sink(got.append)
    j = c.post("/v1/messages", json=body()).json()
    assert got and got[0].kind == "provider_turn" and got[0].event_id == j["id"]

    def boom(_r):
        raise OSError("disk")

    ac.set_audit_sink(boom)
    assert c.post("/v1/messages", json=body()).status_code == 503


def test_count_tokens(env):
    c, _ = env
    a = c.post("/v1/messages/count_tokens", json=body()).json()["input_tokens"]
    b = c.post("/v1/messages/count_tokens", json=body(system="s" * 400, tools=[{"name": "t", "input_schema": {}}])).json()["input_tokens"]
    assert a > 0 and b > a + 90
    assert a == c.post("/v1/messages/count_tokens", json=body()).json()["input_tokens"]


def test_bad_request(env):
    c, _ = env
    assert c.post("/v1/messages", json={"model": "m"}).status_code == 400


def test_anthropic_sdk_roundtrip(env):
    anthropic = pytest.importorskip("anthropic")
    import httpx

    c, _ = env
    transport = httpx.MockTransport(lambda req: httpx.Response(
        200, content=c.post("/v1/messages", content=req.content).content,
        headers={"content-type": "application/json"}))
    client = anthropic.Anthropic(api_key="k", base_url="http://x", http_client=httpx.Client(transport=transport))
    m = client.messages.create(model="frontdoor", max_tokens=16, messages=[{"role": "user", "content": "hi"}])
    assert m.content[0].text == "hello"
