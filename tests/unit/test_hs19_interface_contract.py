"""HS-19 wire tests without model servers."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api.hs19_interface_contract import Stage25ResultPointer
from src.api.routes import openai_compat as v1
from src.features import Features, get_features, reset_features

TURN = {"messages": [{"role": "user", "content": "hello"}]}
ENDPOINT = "/v1/chat/completions"


@pytest.fixture
def flags(monkeypatch):
    reset_features()
    flags = Features(hs19_interface_contract=True, mock_mode=True, v1_chat_routing_parity=True)
    monkeypatch.setattr("src.features.features", lambda: flags)
    yield flags
    reset_features()


@pytest.fixture
def gateway(monkeypatch, flags):
    app = FastAPI()
    app.include_router(v1.router, prefix="/v1")
    app.dependency_overrides[v1.dep_app_state] = lambda: SimpleNamespace(registry=None)

    async def finish(**kwargs):
        return {"role": str(kwargs["role"]), "model": kwargs["request"].model}

    monkeypatch.setattr(v1, "_run_v1_non_streaming", finish)
    monkeypatch.setattr(v1, "_build_v1_primitives", Mock())
    monkeypatch.setattr("src.runtime.gpu_window.refuse_if_parked", Mock())
    bp = AsyncMock(return_value=(None, "", None))
    monkeypatch.setattr(v1, "_evaluate_v1_backpressure", bp)
    monkeypatch.setattr(v1, "_servable_role_names", lambda: {"frontdoor", "worker_general"})
    with TestClient(app) as client:
        yield client, bp


def test_defaults_off(monkeypatch):
    for suffix in ("HS19_INTERFACE_CONTRACT", "HS19_EVAL_PINS"):
        for prefix in ("ORCHESTRATOR_", "ORCHESTRATOR_FEATURE_"):
            monkeypatch.delenv(prefix + suffix, raising=False)
    for production in (False, True):
        flags = get_features(production=production)
        assert not flags.hs19_interface_contract
        assert not flags.hs19_eval_pins


def test_flag_off_leaves_legacy_wire_bytes_unchanged(gateway, flags):
    client, bp = gateway
    flags.hs19_interface_contract = False
    body = {**TURN, "model": "worker_general", "x_force_role": "frontdoor"}
    baseline = client.post(ENDPOINT, json=body)
    extension = client.post(ENDPOINT, json={**body, "x_hs19_shared_repl": {"namespace": "parent"}})
    assert baseline.status_code == extension.status_code == 200
    assert baseline.content == extension.content == b'{"role":"frontdoor","model":"worker_general"}'
    assert not bp.call_args.kwargs["server_owned_budget"]
    assert not bp.call_args.kwargs["dynamic_bp_enabled"]


@pytest.mark.parametrize("model", ["orchestrator", "epyc-orchestrator/orchestrator"])
def test_logical_model_routes_to_frontdoor(gateway, model):
    client, bp = gateway
    response = client.post(ENDPOINT, json={**TURN, "model": model})
    assert response.status_code == 200
    assert response.json() == {"role": "frontdoor", "model": "orchestrator"}
    assert bp.call_args.kwargs["server_owned_budget"]
    assert bp.call_args.kwargs["dynamic_bp_enabled"]


@pytest.mark.parametrize("model", ["worker_general", "frontdoor", "gpt-4"])
def test_model_cannot_pin_or_select_legacy_alias(gateway, model):
    client, bp = gateway
    response = client.post(ENDPOINT, json={**TURN, "model": model})
    assert response.status_code == 422
    assert "model='orchestrator'" in response.json()["detail"]
    bp.assert_not_awaited()


@pytest.mark.parametrize("key", ["x_force_role", "x_force_model", "x_orchestrator_role"])
@pytest.mark.parametrize(
    ("enabled", "header", "status"),
    [(False, "1", 403), (True, None, 403), (True, "true", 403), (True, "1", 200)],
)
def test_role_pins_require_eval_flag_and_header(gateway, flags, key, enabled, header, status):
    client, bp = gateway
    flags.hs19_eval_pins = enabled
    headers = {"X-Orchestrator-Eval": header} if header else {}
    response = client.post(ENDPOINT, json={**TURN, key: "worker_general"}, headers=headers)
    assert response.status_code == status
    if status == 200:
        assert response.json()["role"] == "worker_general"
    else:
        assert key in response.json()["detail"]
        bp.assert_not_awaited()


@pytest.mark.parametrize("selection", ["architect_general", "force_architect_general"])
def test_explicit_escalation_target_is_also_a_role_pin(gateway, selection):
    client, bp = gateway
    response = client.post(ENDPOINT, json={**TURN, "x_escalation": selection})
    assert response.status_code == 403
    assert "x_escalation" in response.json()["detail"]
    bp.assert_not_awaited()


def test_automatic_escalation_still_allows_server_role_selection(gateway):
    client, _ = gateway
    response = client.post(ENDPOINT, json={**TURN, "x_escalation": "auto"})
    assert response.status_code == 200


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("x_context_pointer", {"ref": "parent", "gist": "answer", "size": 6}),
        ("x_result_pointer", True),
        ("x_shared_repl", {"namespace": "parent"}),
        ("x_scouts", True),
        ("x_dispatch", True),
        ("x_hs19_scheduled_dispatch", None),
    ],
)
def test_frozen_extensions_refused_before_control_packets(gateway, key, value):
    client, bp = gateway
    response = client.post(ENDPOINT, json={**TURN, "x_session_final": True, key: value})
    assert response.status_code == 422
    assert "HS-19b/c/d" in response.json()["detail"]
    assert key in response.json()["detail"]
    bp.assert_not_awaited()


def test_pointer_descriptor_is_read_only_and_cannot_hold_repl_state():
    fields = {"ref": "opaque", "gist": "answer", "size": 6}
    pointer = Stage25ResultPointer(**fields)
    assert pointer.model_dump() == fields
    with pytest.raises(ValidationError, match="frozen"):
        pointer.ref = "other"
    with pytest.raises(ValidationError, match="Extra inputs"):
        Stage25ResultPointer(**fields, globals={"secret": 1})
    with pytest.raises(ValidationError, match="greater than or equal"):
        Stage25ResultPointer(ref="opaque", gist="", size=-1)


@pytest.mark.asyncio
async def test_mcp_planning_uses_isolated_chat_payload(monkeypatch, flags):
    from src import mcp_server

    monkeypatch.setenv("ORCHESTRATOR_CLAUDE_CODE_MCP_CHAT", "1")
    post = AsyncMock(return_value={"answer": "done"})
    monkeypatch.setattr(mcp_server, "_post_json_async", post)

    for _ in range(2):
        assert await mcp_server.orchestrator_chat("plan", session_id="shared") == "done"
    for call in post.await_args_list:
        endpoint, payload = call.args
        assert endpoint == "/chat"
        assert not {"session_id", "force_role", "force_mode"} & payload.keys()

    for pin in ({"force_role": "worker_general"}, {"force_mode": "repl"}):
        result = await mcp_server.orchestrator_chat("plan", **pin)
        assert result.startswith("Error:")
    assert post.await_count == 2

    flags.hs19_interface_contract = False
    assert (
        await mcp_server.orchestrator_chat(
            "plan", session_id="shared", force_role="worker_general", force_mode="repl"
        )
        == "done"
    )
    payload = post.await_args.args[1]
    assert (payload["session_id"], payload["force_role"], payload["force_mode"]) == (
        "shared",
        "worker_general",
        "repl",
    )


@pytest.mark.asyncio
async def test_stage_two_dispatch_frozen_even_with_legacy_flags(monkeypatch, flags):
    from src.api.routes.chat_pipeline import proactive_stage

    flags.dispatch_plan = flags.dispatch_gate_shadow = True
    flags.parallel_execution = False
    dispatch = AsyncMock(return_value=None)
    monkeypatch.setattr(proactive_stage, "features", lambda: flags)
    monkeypatch.setattr(proactive_stage, "_execute_dispatch", dispatch)
    request = SimpleNamespace(real_mode=True)
    assert await proactive_stage._execute_proactive(request, None, None, None, 0) is None
    dispatch.assert_not_awaited()
    flags.hs19_interface_contract = False
    assert await proactive_stage._execute_proactive(request, None, None, None, 0) is None
    dispatch.assert_awaited_once()


@pytest.mark.asyncio
async def test_backpressure_uses_server_budget_and_existing_estimator(monkeypatch):
    from src.scheduling import queue_backpressure

    decision = SimpleNamespace(should_hold=False, should_bounce=False, telemetry=lambda: {})
    evaluate = Mock(return_value=decision)
    monkeypatch.setattr(queue_backpressure, "evaluate_predispatch_backpressure", evaluate)
    monkeypatch.setenv("ORCHESTRATOR_V1_BACKPRESSURE_HOLD_BUDGET_S", "2")
    admission = object()
    for server_owned, expected in [(False, 99.0), (True, 2.0)]:
        await v1._evaluate_v1_backpressure(
            dynamic_bp_enabled=True,
            use_real_mode=True,
            resolved_role_name="frontdoor",
            http_request=SimpleNamespace(headers={"x-wait-budget-ms": "99000"}),
            state=SimpleNamespace(admission=admission),
            chat_id="test",
            server_owned_budget=server_owned,
        )
        assert evaluate.call_args.kwargs["wait_budget_s"] == expected
        assert evaluate.call_args.kwargs["admission"] is admission


@pytest.mark.asyncio
async def test_v1_allocates_distinct_repls_for_same_session(monkeypatch, flags):
    monkeypatch.setattr(v1, "_repl_memrl_kwargs", lambda state: {})
    state = SimpleNamespace(tool_registry=None, script_registry=None)
    primitives = Mock(total_tokens_generated=0)
    primitives.llm_call.return_value = 'FINAL("done")'
    request = v1.OpenAIChatRequest(**TURN, x_session_id="shared")

    async def run():
        return await v1._run_v1_repl_loop(
            request=request,
            prompt="hello",
            combined_context="",
            role=v1.Role.FRONTDOOR,
            primitives=primitives,
            state=state,
            sampling_kwargs={},
            fallback_on_max_turns=False,
        )

    parent = await run()
    child = await run()
    assert parent.repl is not child.repl
    assert parent.response_text == child.response_text == "done"
