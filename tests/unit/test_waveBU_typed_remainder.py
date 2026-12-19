"""Typed generation preserves legacy parsers and unsupported-server compatibility."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from orchestration.repl_memory.distillation.teachers import (
    LocalLlamaTeacher,
    TEACHER_DISTILL_SCHEMA,
    parse_skills_from_response,
)
from src.api.routes.chat_pipeline import edit_stage as E
from src.api.routes.chat_pipeline import scout_stage as S
from src.edit_transaction import parse_edit_response


@pytest.mark.parametrize("enabled,reject", [(True, False), (True, True), (False, False)])
def test_teacher_wire_and_fallback(monkeypatch, enabled, reject):
    monkeypatch.setenv("ORCHESTRATOR_TEACHER_TYPED_SCHEMA", "1" if enabled else "0")
    calls = []

    def handler(request):
        payload = json.loads(request.content)
        calls.append(payload)
        if reject and len(calls) == 1:
            return httpx.Response(400, json={"error": "unsupported response_format"})
        return httpx.Response(200, json={"choices": [{"message": {
            "content": '<think>ignore</think>\n```json\n[{"title":"keep"}]\n```'}}]})

    async def run():
        teacher = LocalLlamaTeacher()
        teacher._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            return await teacher.distill("extract")
        finally:
            await teacher.close()

    assert parse_skills_from_response(asyncio.run(run())) == [{"title": "keep"}]
    assert ("response_format" in calls[0]) is enabled
    if enabled:
        assert calls[0]["response_format"]["json_schema"] == {
            "name": "distillation_skills", "strict": True, "schema": TEACHER_DISTILL_SCHEMA}
    assert len(calls) == (2 if reject else 1)
    if reject:
        assert "response_format" not in calls[-1]
        assert calls[0]["messages"] == calls[-1]["messages"]


def test_edit_json_and_legacy():
    text = json.dumps({"files": [{"path": "a.py", "content": "x = 1\n"}], "deletes": ["old.py"]})
    assert parse_edit_response(E._edit_blocks(text)) == ({"a.py": "x = 1\n"}, ["old.py"])
    for legacy in ("<<<FILE: a>>>\nx\n<<<END>>>", "broken", "[]", '{"files":null}'):
        assert E._edit_blocks(legacy) == legacy


def test_edit_old_signature_retry():
    calls = []

    def call(prompt, **kwargs):
        calls.append(kwargs)
        if "json_schema" in kwargs:
            raise TypeError("unexpected keyword argument 'json_schema'")
        return "legacy"

    proxy = E._EditPrimitives(SimpleNamespace(llm_call=call, attribute=42))
    assert proxy.llm_call("edit", json_schema=E.EDIT_OPERATIONS_SCHEMA, role="coder") == "legacy"
    assert proxy.attribute == 42
    assert calls[-1] == {"role": "coder"}


@pytest.mark.parametrize("enabled,reject", [(True, False), (True, True), (False, False)])
def test_scout_wire_and_retry(monkeypatch, enabled, reject):
    monkeypatch.setenv("ORCHESTRATOR_SCOUT_TYPED_GBNF", "1" if enabled else "0")
    calls = []

    def handler(request):
        payload = json.loads(request.content)
        calls.append(payload)
        if reject and len(calls) == 1:
            return httpx.Response(400, text="unsupported json_schema")
        chunk = {"choices": [{"delta": {"content": "SUMMARY\nfound"}, "finish_reason": "stop"}]}
        return httpx.Response(200, text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        transport = S.ChatCompletionsTransport("http://local", client=client)
        reply = transport.complete([], max_tokens=50, should_stop=lambda: False, timeout_s=2)
    assert S.parse_reply(reply.text) == ("found", [])
    assert ("json_schema" in calls[0]) is enabled
    if enabled:
        assert calls[0]["json_schema"] == S.SCOUT_DECISION_SCHEMA
    assert len(calls) == (2 if reject else 1)
    if reject:
        assert "json_schema" not in calls[-1]


def test_scout_typed_turns_and_legacy(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_SCOUT_TYPED_GBNF", "1")
    assert S.parse_reply(json.dumps({"action": "continue", "summary": "", "next_step": "READ a.py 1 4"})) == (
        None, [("READ", ["a.py", "1", "4"])])
    assert S.parse_reply(json.dumps({"action": "summary", "summary": "a.py:1 found", "next_step": ""})) == (
        "a.py:1 found", [])
    assert S.parse_reply("SUMMARY\nlegacy") == ("legacy", [])
    assert S.parse_reply("{malformed") == (None, [])
    assert S.parse_reply("[]") == (None, [])
    monkeypatch.delenv("ORCHESTRATOR_SCOUT_TYPED_GBNF")
    assert S.parse_reply("SUMMARY\ndefault") == ("default", [])


@pytest.mark.parametrize("enabled", [True, False])
def test_edit_stage_schema_reaches_model(monkeypatch, tmp_path, enabled):
    from src.api.models import ChatRequest, ChatResponse
    from src import edit_transaction as transaction
    from src.repl_environment import task_root
    import src.chat_completions_roles as roles

    if enabled:
        monkeypatch.delenv("ORCHESTRATOR_EDIT_STAGE_TYPED_SCHEMA", raising=False)
    else:
        monkeypatch.setenv("ORCHESTRATOR_EDIT_STAGE_TYPED_SCHEMA", "0")
    monkeypatch.setattr(transaction, "edit_transaction_enabled", lambda: True)
    monkeypatch.setattr(task_root, "task_root_active", lambda: True)
    monkeypatch.setattr(task_root, "get_task_root", lambda: tmp_path)
    monkeypatch.setattr(task_root, "request_scope", lambda: None)
    monkeypatch.setattr(roles, "chat_completions_roles", lambda: {"coder"})
    monkeypatch.setattr(E, "features", lambda: SimpleNamespace(review_before_commit_consult=False))
    seen = []

    def model(prompt, **kwargs):
        seen.append(kwargs)
        return json.dumps({"files": [{"path": "a.txt", "content": "hello"}], "deletes": []}) if enabled else (
            "<<<FILE: a.txt>>>\nhello\n<<<END>>>")

    def direct(request, routing, primitives, state, start, role):
        answer = primitives.llm_call(request.prompt, json_schema=request.output_schema)
        return ChatResponse.model_construct(answer=answer, delegation_diagnostics={})

    primitives = SimpleNamespace(llm_call=model, get_last_inference_meta=lambda: {})
    result = asyncio.run(E._execute_edit(
        ChatRequest(prompt="write a.txt"), SimpleNamespace(), primitives, SimpleNamespace(),
        0, "coder", 100, execute_direct_fn=direct))
    assert result.mode == "edit"
    assert (tmp_path / "a.txt").read_text() == "hello"
    assert seen[0]["json_schema"] == (E.EDIT_OPERATIONS_SCHEMA if enabled else None)
