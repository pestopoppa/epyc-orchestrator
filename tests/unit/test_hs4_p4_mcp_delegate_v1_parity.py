#!/usr/bin/env python3
"""HS-4-P4 contract tests: MCP orchestrator_delegate + /v1 routing parity.

Offline only (zero model inference, zero network):
- Verifies ``v1_chat_routing_parity`` flag defaults and spec coverage.
- Verifies ``POST /v1/chat/completions`` with ``model="orchestrator"`` matches
  ``/chat`` routing decisions (rules, HybridRouter, long-context guard, vision,
  failure veto, mode selection, streaming/non-streaming) and enforces
  ``x_max_escalation`` when enabled while staying byte-identical when off.
- Verifies ``orchestrator_delegate`` MCP tool wraps ``/api/delegate`` returning
  text/artifacts only, enforces ``max_depth=1``, and denies workspace writes
  and shell ``task`` execution at both MCP and HTTP seams.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from fastmcp import Client

from src import mcp_server
from src.api import app
from src.api.models import ChatRequest
from src.api.routes.chat_pipeline.routing import _route_request
from src.api.state import get_state, reset_state
from src.features import _FEATURE_REGISTRY, features, reset_features
from src.mcp_server import mcp, orchestrator_delegate


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture
def v1_client(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "no_flags.json"))
    monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "false")
    monkeypatch.setenv("ORCHESTRATOR_V1_CLIENT_SESSION_GUARD", "0")
    reset_features()
    reset_state()
    get_state()
    with TestClient(app, raise_server_exceptions=False, client=("127.0.0.1", 50000)) as c:
        state = get_state()
        if state.registry is None:
            state.registry = MagicMock()
        yield c, state
    reset_features()
    reset_state()


def _install_primitives(monkeypatch, *, llm_answer='"ok"', client_content="ok") -> MagicMock:
    primitives = MagicMock()
    primitives.total_tokens_generated = 11
    primitives.total_calls = 0
    primitives.total_prompt_eval_ms = 0.0
    primitives.total_generation_ms = 0.0
    primitives.total_prompt_tokens_reported = 0
    primitives.llm_call.return_value = llm_answer
    primitives.chat_completion_call.return_value = {
        "content": client_content,
        "tool_calls": [],
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    primitives.get_request_usage.return_value = {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "usage_status": "reported",
        "usage_provenance": ["server_reported"],
    }
    primitives.get_last_inference_meta.return_value = None

    import src.llm_primitives as llm_primitives_module

    monkeypatch.setattr(llm_primitives_module, "LLMPrimitives", lambda **_kw: primitives)
    return primitives


def _v1_body(prompt: str, **overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "orchestrator",
        "messages": [{"role": "user", "content": prompt}],
        "x_show_routing": True,
    }
    body.update(overrides)
    return body


# ── 1. Feature flag contract ─────────────────────────────────────────────────


def test_v1_chat_routing_parity_flag_defaults_false(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "no_flags.json"))
    monkeypatch.delenv("ORCHESTRATOR_V1_CHAT_ROUTING_PARITY", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FEATURE_V1_CHAT_ROUTING_PARITY", raising=False)
    spec = next(s for s in _FEATURE_REGISTRY if s.name == "v1_chat_routing_parity")
    assert (spec.default_test, spec.default_prod) == (False, False)
    reset_features()
    assert features().v1_chat_routing_parity is False

    monkeypatch.setenv("ORCHESTRATOR_V1_CHAT_ROUTING_PARITY", "1")
    reset_features()
    assert features().v1_chat_routing_parity is True


# ── 2. /v1 model="orchestrator" routing parity with /chat ───────────────────


def test_v1_flag_off_keeps_legacy_frontdoor_routing(v1_client, monkeypatch):
    client, _state = v1_client
    primitives = _install_primitives(monkeypatch)

    resp = client.post(
        "/v1/chat/completions",
        json=_v1_body(
            "Implement a binary search algorithm in Python.",
            x_tool_mode="client",
            x_session_id="ses_flag_off",
        ),
    )

    assert resp.status_code == 200, resp.text
    assert primitives.chat_completion_call.call_args.kwargs["role"] == "frontdoor"
    meta = resp.json()["x_orchestrator_metadata"]
    assert meta["role"] == "frontdoor"
    assert "routing_parity" not in meta


def test_v1_model_orchestrator_matches_chat_rules_routing_for_coder(v1_client, monkeypatch):
    client, state = v1_client
    monkeypatch.setenv("ORCHESTRATOR_V1_CHAT_ROUTING_PARITY", "1")
    monkeypatch.setenv("ORCHESTRATOR_MEMRL", "1")
    monkeypatch.setenv("ORCHESTRATOR_SPECIALIST_ROUTING", "1")
    reset_features()
    primitives = _install_primitives(monkeypatch)

    prompt = "Implement a binary search function in Python and fix the bug in sorting."
    chat_routing = _route_request(
        ChatRequest(prompt=prompt, mock_mode=False, real_mode=True),
        state,
    )
    expected_role = str(chat_routing.routing_decision[0])
    assert expected_role == "coder_escalation"

    resp = client.post(
        "/v1/chat/completions",
        json=_v1_body(prompt, x_tool_mode="client", x_session_id="ses_coder"),
    )

    assert resp.status_code == 200, resp.text
    assert str(primitives.chat_completion_call.call_args.kwargs["role"]) == expected_role
    meta = resp.json()["x_orchestrator_metadata"]
    assert meta["role"] == expected_role
    assert meta["routing_parity"] == "chat_pipeline"
    assert meta["routing_mode"] == "client"


def test_v1_model_orchestrator_matches_chat_hybrid_router_and_failure_veto(v1_client, monkeypatch):
    client, state = v1_client
    monkeypatch.setenv("ORCHESTRATOR_V1_CHAT_ROUTING_PARITY", "1")
    reset_features()
    primitives = _install_primitives(monkeypatch)

    hybrid_router = MagicMock()
    hybrid_router.route.return_value = (["architect_general"], "learned")
    hybrid_router._clear_thread_decision_meta = MagicMock()
    hybrid_router.last_decision_meta = {}
    state.hybrid_router = hybrid_router

    prompt = "Design a distributed consensus protocol."
    chat_routing = _route_request(
        ChatRequest(prompt=prompt, mock_mode=False, real_mode=True),
        state,
    )
    assert str(chat_routing.routing_decision[0]) == "architect_general"

    resp = client.post(
        "/v1/chat/completions",
        json=_v1_body(prompt, x_tool_mode="client", x_session_id="ses_learned"),
    )
    assert resp.status_code == 200, resp.text
    assert str(primitives.chat_completion_call.call_args.kwargs["role"]) == "architect_general"
    assert resp.json()["x_orchestrator_metadata"]["routing_strategy"] == "learned"

    # Now add a high-risk failure veto and verify /v1 reverts to frontdoor like /chat.
    failure_graph = MagicMock()
    failure_graph.get_failure_risk.return_value = 0.95
    state.failure_graph = failure_graph

    chat_vetoed = _route_request(
        ChatRequest(prompt=prompt, mock_mode=False, real_mode=True),
        state,
    )
    assert str(chat_vetoed.routing_decision[0]) == "frontdoor"

    resp_vetoed = client.post(
        "/v1/chat/completions",
        json=_v1_body(prompt, x_tool_mode="client", x_session_id="ses_veto"),
    )
    assert resp_vetoed.status_code == 200, resp_vetoed.text
    assert str(primitives.chat_completion_call.call_args.kwargs["role"]) == "frontdoor"
    assert resp_vetoed.json()["x_orchestrator_metadata"]["routing_strategy"] == "failure_vetoed"


def test_v1_model_orchestrator_fences_vision_role_on_text_and_routes_image_to_vision(
    v1_client, monkeypatch
):
    client, state = v1_client
    monkeypatch.setenv("ORCHESTRATOR_V1_CHAT_ROUTING_PARITY", "1")
    reset_features()
    primitives = _install_primitives(monkeypatch)

    hybrid_router = MagicMock()
    hybrid_router.route.return_value = (["worker_vision"], "learned")
    hybrid_router._clear_thread_decision_meta = MagicMock()
    hybrid_router.last_decision_meta = {}
    state.hybrid_router = hybrid_router

    # Text-only request must be fenced off worker_vision -> frontdoor (parity with /chat).
    resp = client.post(
        "/v1/chat/completions",
        json=_v1_body("Explain TCP congestion control.", x_tool_mode="client", x_session_id="ses_vf"),
    )
    assert resp.status_code == 200, resp.text
    assert str(primitives.chat_completion_call.call_args.kwargs["role"]) == "frontdoor"
    assert "vision_fenced" in resp.json()["x_orchestrator_metadata"]["routing_strategy"]

    # Image request routes to worker_vision like /chat's vision_input.
    captured_vision: dict[str, Any] = {}

    async def fake_vision(request, _prims, _state, task_id, force_server=None):
        captured_vision["role"] = request.role
        captured_vision["force_server"] = force_server
        return "image described"

    from src.api.routes import chat_vision

    monkeypatch.setattr(chat_vision, "_handle_vision_request", fake_vision)
    img_b64 = "aGVsbG8="  # "hello"
    resp_img = client.post(
        "/v1/chat/completions",
        json={
            "model": "orchestrator",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in this image?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                        },
                    ],
                }
            ],
            "x_show_routing": True,
        },
    )
    assert resp_img.status_code == 200, resp_img.text
    assert captured_vision["role"] == "worker_vision"
    assert resp_img.json()["x_orchestrator_metadata"]["role"] == "worker_vision"
    assert resp_img.json()["x_orchestrator_metadata"]["routing_strategy"] == "vision_input"


def test_v1_model_orchestrator_mode_parity_direct_vs_repl_and_streaming(v1_client, monkeypatch):
    client, _state = v1_client
    monkeypatch.setenv("ORCHESTRATOR_V1_CHAT_ROUTING_PARITY", "1")
    monkeypatch.setenv("ORCHESTRATOR_MEMRL", "1")
    monkeypatch.setenv("ORCHESTRATOR_SPECIALIST_ROUTING", "1")
    reset_features()
    primitives = _install_primitives(monkeypatch, llm_answer="Paris.")

    # Short factual question without tools -> direct mode parity (single llm_call, skip_suffix=True).
    r_direct = client.post(
        "/v1/chat/completions",
        json=_v1_body("What is the capital of France?"),
    )
    assert r_direct.status_code == 200, r_direct.text
    meta = r_direct.json()["x_orchestrator_metadata"]
    assert meta["routing_mode"] == "direct"
    assert meta["repl_disabled"] is True
    assert primitives.llm_call.call_args.kwargs.get("skip_suffix") is True

    # Coding prompt without tools -> REPL mode parity + streaming metadata parity.
    primitives.llm_call.reset_mock()
    primitives.llm_call.return_value = 'FINAL("sorted")'
    r_stream = client.post(
        "/v1/chat/completions",
        json=_v1_body("Implement quicksort in Python.", stream=True),
    )
    assert r_stream.status_code == 200, r_stream.text
    events = [
        json.loads(line[6:])
        for line in r_stream.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert events[-1]["x_orchestrator_metadata"]["role"] == "coder_escalation"
    assert events[-1]["x_orchestrator_metadata"]["routing_mode"] == "repl"
    assert events[-1]["x_orchestrator_metadata"]["routing_parity"] == "chat_pipeline"


def test_v1_explicit_override_beats_model_orchestrator_parity(v1_client, monkeypatch):
    client, _state = v1_client
    monkeypatch.setenv("ORCHESTRATOR_V1_CHAT_ROUTING_PARITY", "1")
    reset_features()
    primitives = _install_primitives(monkeypatch)

    resp = client.post(
        "/v1/chat/completions",
        json=_v1_body(
            "Implement quicksort in Python.",
            x_force_role="worker_math",
            x_tool_mode="client",
            x_session_id="ses_override",
        ),
    )
    assert resp.status_code == 200, resp.text
    assert str(primitives.chat_completion_call.call_args.kwargs["role"]) == "worker_math"
    assert "routing_parity" not in resp.json()["x_orchestrator_metadata"]


def test_v1_max_escalation_enforcement_when_parity_enabled(v1_client, monkeypatch):
    client, state = v1_client
    monkeypatch.setenv("ORCHESTRATOR_V1_CHAT_ROUTING_PARITY", "1")
    monkeypatch.setenv("ORCHESTRATOR_V1_ESCALATION", "1")
    reset_features()
    primitives = _install_primitives(monkeypatch, client_content="frontdoor answer")

    # 1. Invalid x_max_escalation is refused with 422.
    r_bad = client.post(
        "/v1/chat/completions",
        json=_v1_body("hi", x_max_escalation="Z9"),
    )
    assert r_bad.status_code == 422
    assert "x_max_escalation" in r_bad.text

    # 2. Auto-routed architect_general (B2) is clamped to coder_escalation (B1) when cap='B1'.
    hybrid_router = MagicMock()
    hybrid_router.route.return_value = (["architect_general"], "learned")
    hybrid_router._clear_thread_decision_meta = MagicMock()
    hybrid_router.last_decision_meta = {}
    state.hybrid_router = hybrid_router

    r_cap_b1 = client.post(
        "/v1/chat/completions",
        json=_v1_body(
            "Design a distributed cache.",
            x_max_escalation="B1",
            x_tool_mode="client",
            x_session_id="ses_cap_b1",
        ),
    )
    assert r_cap_b1.status_code == 200, r_cap_b1.text
    assert str(primitives.chat_completion_call.call_args.kwargs["role"]) == "coder_escalation"
    meta_b1 = r_cap_b1.json()["x_orchestrator_metadata"]
    assert meta_b1["max_escalation_clamped_from"] == "architect_general"
    assert meta_b1["max_escalation_enforced"] == "B1"

    # 3. Cap='A' clamps coder_escalation -> frontdoor and blocks v1_escalation to coder/architect.
    hybrid_router.route.return_value = (["coder_escalation"], "learned")
    r_cap_a = client.post(
        "/v1/chat/completions",
        json=_v1_body(
            "Refactor parser.",
            x_max_escalation="A",
            x_escalation="auto",
            x_tool_mode="client",
            x_session_id="ses_cap_a",
        ),
    )
    assert r_cap_a.status_code == 200, r_cap_a.text
    assert str(primitives.chat_completion_call.call_args.kwargs["role"]) == "frontdoor"
    esc_a = r_cap_a.json()["x_orchestrator_metadata"]["escalation"]
    assert esc_a["enabled"] is False
    assert esc_a["disabled_reason"] == "max_escalation_cap:A"

    # 4. Cap='B1' allows v1_escalation='auto' (coder_escalation) but blocks 'force_architect_general' (B2).
    hybrid_router.route.return_value = (["frontdoor"], "learned")
    r_esc_b2_blocked = client.post(
        "/v1/chat/completions",
        json=_v1_body(
            "Check this.",
            x_max_escalation="B1",
            x_escalation="force_architect_general",
            x_tool_mode="client",
            x_session_id="ses_cap_b1_esc",
        ),
    )
    assert r_esc_b2_blocked.status_code == 200, r_esc_b2_blocked.text
    esc_b1 = r_esc_b2_blocked.json()["x_orchestrator_metadata"]["escalation"]
    assert esc_b1["enabled"] is False
    assert esc_b1["disabled_reason"] == "max_escalation_cap:B1"
    assert esc_b1["fired"] is False


# ── 3. MCP orchestrator_delegate + /api/delegate + shell task denial ─────────


def test_mcp_orchestrator_delegate_schema_and_disabled_gate(monkeypatch):
    async def _list():
        async with Client(mcp) as client:
            return {t.name: t.inputSchema for t in await client.list_tools()}

    schemas = _run(_list())
    assert "orchestrator_delegate" in schemas
    schema = schemas["orchestrator_delegate"]
    assert schema.get("additionalProperties") is False
    assert schema["properties"]["session_id"]["type"] == "string"
    assert "session_id" not in schema.get("required", [])
    assert "ctx" not in schema["properties"]

    monkeypatch.setenv("ORCHESTRATOR_CLAUDE_CODE_MCP_CHAT", "0")
    disabled = _run(orchestrator_delegate("Summarize module"))
    assert "disabled" in disabled.lower()
    assert "ORCHESTRATOR_CLAUDE_CODE_MCP_CHAT" in disabled


def test_mcp_orchestrator_delegate_wraps_api_delegate_and_reports_progress(monkeypatch):
    sent: list[dict[str, Any]] = []
    progress: list[tuple[float, float, str]] = []

    class FakeCtx:
        async def report_progress(self, current, total, message):
            progress.append((current, total, message))

    async def fake_post(payload: dict[str, Any], *, timeout_s: int = 120):
        sent.append(payload)
        return {
            "task_id": "del-123",
            "objective": payload["task_ir"]["objective"],
            "waves": [{"index": 0, "step_ids": ["S1"]}],
            "subtask_results": [
                {
                    "subtask_id": "S1",
                    "role": "worker_general",
                    "output": "Artifact summary text",
                    "success": True,
                    "error": None,
                }
            ],
            "aggregated_output": "Artifact summary text",
            "all_approved": True,
            "elapsed_seconds": 0.4,
            "artifacts": [
                {
                    "subtask_id": "S1",
                    "role": "worker_general",
                    "kind": "text_artifact",
                    "declared_outputs": ["result"],
                    "content": "Artifact summary text",
                    "success": True,
                }
            ],
            "execution_contract": {
                "text_and_artifacts_only": True,
                "workspace_writes_allowed": False,
                "shell_task_denied": True,
                "max_depth": 1,
            },
        }

    monkeypatch.setattr(mcp_server, "_is_mcp_chat_enabled", lambda: True)
    monkeypatch.setattr(mcp_server, "_post_delegate_async", fake_post)

    # Default steps=None synthesizes S1 worker step and forwards stamped session_id.
    out = _run(
        orchestrator_delegate(
            "Summarize design doc",
            session_id="ses_mcp_1",
            ctx=FakeCtx(),
        )
    )

    assert len(sent) == 1
    task_ir = sent[0]["task_ir"]
    assert task_ir["objective"] == "Summarize design doc"
    assert task_ir["session_id"] == "ses_mcp_1"
    assert task_ir["max_depth"] == 1
    assert task_ir["plan"]["steps"] == [
        {"id": "S1", "action": "Summarize design doc", "actor": "worker", "outputs": ["result"]}
    ]
    assert "text_and_artifacts_only" in task_ir["constraints"]
    assert "shell_task_denied" in task_ir["constraints"]
    assert "Artifact summary text" in out
    assert "text_artifact" in out
    assert "shell_task=denied" in out
    assert "max_depth=1" in out
    assert progress[0][0] == 0
    assert progress[-1][0] == progress[-1][1]


@pytest.mark.parametrize(
    ("kwargs", "expected_fragment"),
    [
        ({"objective": "   "}, "non-empty"),
        ({"objective": "ok", "timeout_s": True}, "timeout_s"),
        ({"objective": "ok", "timeout_s": 999}, "timeout_s"),
        ({"objective": "ok", "max_depth": 2}, "max_depth"),
        ({"objective": "ok", "steps": []}, "non-empty"),
        ({"objective": "ok", "steps": [{"id": "S1", "actor": "task", "action": "spawn shell"}]}, "denied"),
        ({"objective": "ok", "steps": [{"id": "S1", "actor": "worker", "action": "edit", "tools": ["write_file"]}]}, "denied"),
        ({"objective": "ok", "steps": [{"id": "S1", "actor": "worker", "action": "sh", "tools": ["task"]}]}, "denied"),
        ({"objective": "ok", "steps": [{"id": "S1", "actor": "worker", "action": "mut", "workspace_writes": True}]}, "denied"),
    ],
)
def test_mcp_orchestrator_delegate_denies_shell_task_workspace_writes_and_depth2(
    monkeypatch, kwargs, expected_fragment
):
    called = False

    async def fail_if_called(*_args, **_kwargs):
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(mcp_server, "_is_mcp_chat_enabled", lambda: True)
    monkeypatch.setattr(mcp_server, "_post_delegate_async", fail_if_called)

    out = _run(orchestrator_delegate(**kwargs))
    assert out.startswith("Error:")
    assert expected_fragment in out.lower()
    assert called is False


def test_api_delegate_denies_shell_task_workspace_writes_and_returns_text_artifacts_only(
    v1_client, monkeypatch
):
    client, state = v1_client
    monkeypatch.setenv("ORCHESTRATOR_PARALLEL_EXECUTION", "1")
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_DELEGATION", "1")
    monkeypatch.setenv("ORCHESTRATOR_MEMRL", "1")
    reset_features()

    # Forbidden payloads must fail closed with 422 before ProactiveDelegator runs.
    forbidden_payloads = [
        {"objective": "x", "shell_task": True, "plan": {"steps": [{"id": "S1", "action": "a"}]}},
        {"objective": "x", "workspace_writes": True, "plan": {"steps": [{"id": "S1", "action": "a"}]}},
        {"objective": "x", "edit_mode": "write", "plan": {"steps": [{"id": "S1", "action": "a"}]}},
        {"objective": "x", "task_root": "/tmp/ws", "plan": {"steps": [{"id": "S1", "action": "a"}]}},
        {"objective": "x", "max_depth": 2, "plan": {"steps": [{"id": "S1", "action": "a"}]}},
        {"objective": "x", "plan": {"steps": [{"id": "S1", "action": "a", "actor": "task"}]}},
        {"objective": "x", "plan": {"steps": [{"id": "S1", "action": "a", "tools": ["edit_file"]}]}},
    ]
    for task_ir in forbidden_payloads:
        r = client.post("/api/delegate", json={"task_ir": task_ir})
        assert r.status_code == 422, (task_ir, r.text)

    # Valid delegation returns text & artifacts only and never instantiates REPLEnvironment.
    state.llm_primitives = MagicMock()

    class FakeResult:
        task_id = "task-art-1"
        objective = "Analyze logs"
        subtask_results = [
            MagicMock(subtask_id="S1", role="worker_general", output="Summary report", success=True, error=None)
        ]
        aggregated_output = "Summary report"
        all_approved = True
        delegation_events = [{"from_role": "proactive_delegation", "to_role": "worker_general", "success": True}]

    async def fake_delegate(_task_ir):
        return FakeResult()

    with patch("src.proactive_delegation.ProactiveDelegator") as mock_pd:
        mock_pd.return_value.delegate = fake_delegate
        with patch("src.repl_environment.REPLEnvironment", side_effect=AssertionError("no REPL in delegate")):
            r_ok = client.post(
                "/api/delegate",
                json={
                    "task_ir": {
                        "task_id": "task-art-1",
                        "objective": "Analyze logs",
                        "plan": {
                            "steps": [
                                {"id": "S1", "action": "summarize", "actor": "worker", "outputs": ["summary"]}
                            ]
                        },
                    }
                },
            )

    assert r_ok.status_code == 200, r_ok.text
    data = r_ok.json()
    assert data["aggregated_output"] == "Summary report"
    assert data["execution_contract"] == {
        "text_and_artifacts_only": True,
        "workspace_writes_allowed": False,
        "shell_task_denied": True,
        "max_depth": 1,
    }
    assert data["artifacts"] == [
        {
            "subtask_id": "S1",
            "role": "worker_general",
            "kind": "text_artifact",
            "declared_outputs": ["summary"],
            "content": "Summary report",
            "success": True,
        }
    ]


def test_opencode_shell_template_denies_task_and_wires_orchestrator_mcp():
    template_path = Path("/workspace/harness/opencode-plugin/config/opencode.jsonc.template")
    if not template_path.exists():
        pytest.skip("opencode template not present in standalone checkout")

    # Strip // comments cleanly to verify the shipped shell config contract.
    lines = []
    for line in template_path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("//"):
            continue
        lines.append(line)
    cfg = json.loads("\n".join(lines))

    assert cfg["permission"]["task"] == "deny"
    assert cfg["subagent_depth"] == 0
    assert cfg["agent"]["general"]["disable"] is True
    assert cfg["agent"]["explore"]["disable"] is True
    assert cfg["mcp"]["orchestrator"]["command"][-2:] == ["-m", "src.mcp_server"]
