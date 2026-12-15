"""Bounded tool execution and opt-in Pandora routing regressions."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import routing_decision as rd


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_PANDORA_VOI_ROUTING", raising=False)
    monkeypatch.setattr(
        rd,
        "features",
        lambda: SimpleNamespace(
            decision_model_pre_routing=False,
            binding_routing=False,
            skillbank=False,
        ),
    )
    monkeypatch.setattr(rd, "LONG_CONTEXT_CONFIG", {"enabled": False})


def tool_request(**kwargs):
    return ChatRequest(
        prompt=(
            "Return executable Python only. No comments, no prose. Use exactly these two lines:\n"
            'value = TOOL("lookup_weather", city="Oslo")\nFINAL(value)\n'
            "Any other output is discarded and scored incorrect."
        ),
        real_mode=True,
        **kwargs,
    )


@pytest.mark.parametrize("force_mode", [None, "repl"])
@pytest.mark.parametrize("learned", [False, True])
def test_direct_tool_frontdoor(force_mode, learned):
    router = Mock() if learned else None
    state = SimpleNamespace(hybrid_router=router)
    classifier = Mock(return_value=("coder_escalation", "rules"))
    route = rd.select_initial_route(
        tool_request(force_mode=force_mode), state, {}, False, {}, classifier
    )
    assert route[:2] == (["frontdoor"], "bounded_direct_tool")
    classifier.assert_not_called()
    if learned:
        router.route.assert_not_called()


@pytest.mark.parametrize(
    "prompt",
    [
        "Implement multiple functions for a recursive graph algorithm with complexity analysis.",
        'Implement an algorithm after running:\nx = TOOL("fetch")\nFINAL(x)',
        'x = TOOL("fetch")\nfor item in x:\n    optimize(item)\nFINAL(x)',
    ],
)
def test_complex_code_retains_escalation(prompt):
    state = SimpleNamespace(hybrid_router=None)
    classify = Mock(return_value=("coder_escalation", "rules"))
    route = rd.select_initial_route(
        ChatRequest(prompt=prompt, force_mode="repl"), state, {}, False, {}, classify
    )
    assert route[0] == ["coder_escalation"]
    classify.assert_called_once()


def test_forced_role_preserved():
    route = rd.select_initial_route(
        tool_request(force_role="coder_escalation"), SimpleNamespace(), {}, False, {}
    )
    assert str(route[0][0]) == "coder_escalation"


def test_pair_logging_and_fail_soft(tmp_path, monkeypatch):
    path = tmp_path / "pairs.jsonl"
    monkeypatch.setenv("ORCHESTRATOR_PANDORA_FG_LOG", str(path))
    f, g = {"frontdoor": 0.6, "coder_escalation": 0.4}, {"frontdoor": 0.3, "coder_escalation": 0.7}
    meta = {}
    rd.paired_fg(meta, f, g, 12.5)
    row = json.loads(path.read_text())
    assert row["f_scores"] == f and row["g_scores"] == g
    assert row["route_f"] == "frontdoor" and row["route_g"] == "coder_escalation"
    assert row["sidecar_latency_ms"] == 12.5
    monkeypatch.setenv("ORCHESTRATOR_PANDORA_FG_LOG", str(tmp_path))
    rd.paired_fg(meta, f, g, 10)
    assert meta["pandora_fg"]["g_scores"] == g


@pytest.mark.parametrize(
    "cost, f, inspected",
    [
        ("10", {"frontdoor": 0.99, "coder_escalation": 0.01}, False),
        ("0.001", {"frontdoor": 0.51, "coder_escalation": 0.49}, True),
    ],
)
def test_voi_lazy_inspection(monkeypatch, cost, f, inspected):
    monkeypatch.setenv("ORCHESTRATOR_PANDORA_VOI_ROUTING", "1")
    monkeypatch.setenv("ORCHESTRATOR_PANDORA_VOI_COST_G", cost)
    assert rd.pandora_enabled()
    inspect = Mock(return_value={"frontdoor": 0.2, "coder_escalation": 0.8})
    meta = {}
    rd.pandora_route(f, inspect, meta)
    assert meta["pandora_voi_decision"]["inspected"] is inspected
    assert inspect.call_count == int(inspected)
    assert isinstance(meta["pandora_voi_decision"]["voi_margin"], float)


def test_default_off_parity(monkeypatch):
    from src.typed_decisions import predispatch_classifier

    monkeypatch.setattr(rd, "features", lambda: SimpleNamespace(decision_model_pre_routing=True))
    gate = Mock(
        return_value={
            "decision_model_used": True,
            "decision_model_gate": {"role": "coder_escalation"},
        }
    )
    monkeypatch.setattr(predispatch_classifier, "run_pre_routing_gate", gate)
    request = ChatRequest(prompt="Implement a recursive optimizer")
    args = (
        request,
        SimpleNamespace(hybrid_router=None),
        {},
        False,
        {"frontdoor": 0.9, "coder_escalation": 0.1},
    )
    assert not rd.pandora_enabled()
    before = rd.select_initial_route(*args)
    monkeypatch.setenv("ORCHESTRATOR_PANDORA_VOI_ROUTING", "0")
    assert rd.select_initial_route(*args) == before
    assert before[0] == ["coder_escalation"]
    assert gate.call_count == 2


@pytest.mark.parametrize(
    "cost, expected, calls", [("10", "frontdoor", 0), ("0.001", "coder_escalation", 1)]
)
def test_enabled_gate_controls_actual_sidecar(monkeypatch, tmp_path, cost, expected, calls):
    from src.typed_decisions import predispatch_classifier

    monkeypatch.setenv("ORCHESTRATOR_PANDORA_VOI_ROUTING", "1")
    monkeypatch.setenv("ORCHESTRATOR_PANDORA_VOI_COST_G", cost)
    monkeypatch.setenv("ORCHESTRATOR_PANDORA_FG_LOG", str(tmp_path / "gate.jsonl"))
    gate = Mock(
        return_value={
            "decision_model_used": True,
            "decision_model_elapsed_ms": 4.0,
            "decision_model_gate": {
                "role": "coder_escalation",
                "catalogues": [{"confidence": 0.9}],
            },
        }
    )
    monkeypatch.setattr(predispatch_classifier, "run_pre_routing_gate", gate)
    meta = {}
    result = rd.select_initial_route(
        ChatRequest(prompt="Implement a recursive optimizer"),
        SimpleNamespace(hybrid_router=None),
        {},
        False,
        {"frontdoor": 0.51, "coder_escalation": 0.49},
        decision_model_telemetry=meta,
    )
    assert result[0] == [expected]
    assert gate.call_count == calls
    assert meta["pandora_voi_decision"]["inspected"] == bool(calls)
    if calls:
        assert meta["pandora_fg"]["sidecar_latency_ms"] == 4.0


def test_shadow_pairs_actual_probabilities(monkeypatch, tmp_path):
    from src.api.routes.chat_pipeline import routing
    from src.typed_decisions import shadow
    from src.typed_decisions.types import Decision, DecisionResult, QuestionKind

    monkeypatch.setattr(
        routing, "features", lambda: SimpleNamespace(typed_decisions_cpu_sidecar=False)
    )
    monkeypatch.setenv("ORCHESTRATOR_PANDORA_FG_LOG", str(tmp_path / "paired.jsonl"))
    monkeypatch.setenv("ORCHESTRATOR_TYPED_DECISIONS_SHADOW_LOG", str(tmp_path / "shadow.jsonl"))
    g = {"frontdoor": 0.2, "coder_escalation": 0.8}
    decision = Decision("role", QuestionKind.CHOICE, "coder_escalation", g, 0.8, "json")
    run = Mock(return_value=DecisionResult((decision,), (), "", "json", 1, "hash"))
    monkeypatch.setattr(shadow, "_run", run)
    result = SimpleNamespace(
        routing_decision=["frontdoor"],
        routing_strategy="rules",
        task_id="test",
        routing_metadata={},
    )
    routing._paired_route_shadow(
        None, result, tool_request(), {"frontdoor": 0.7, "coder_escalation": 0.3}
    )
    run.assert_called_once()
    assert result.routing_metadata["pandora_fg"]["g_scores"] == g
    assert json.loads((tmp_path / "shadow.jsonl").read_text())["incumbent"]["task_id"] == "test"


def test_cheap_scores_preserve_q_units():
    router = SimpleNamespace(
        last_decision_meta={
            "action_topk": ["frontdoor:repl", "coder_escalation:repl"],
            "q_topk": [2.4, -1.3],
        }
    )
    assert rd.cheap_routing_scores(router, {}) == {"frontdoor": 2.4, "coder_escalation": -1.3}


def test_bounded_direct_tool_preserves_skillbank_without_calling_route(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from src.api.models import ChatRequest
    from src.api.routes.chat_pipeline import routing_decision as rd

    req = ChatRequest(
        prompt=(
            "Return executable Python only. No comments, no prose. Use exactly these two lines:\n"
            "secret = TOOL(\"get_eval_secret\", name=\"alpha\")\n"
            "FINAL(secret)"
        ),
        force_mode="repl",
        real_mode=True,
    )
    fake_skill = SimpleNamespace(skill=SimpleNamespace(id="sk_tool_1"))
    fake_router = SimpleNamespace(
        route=MagicMock(),
        embedder=SimpleNamespace(embed_task_ir=lambda ir, side="query": [0.1, 0.2]),
        skill_retriever=SimpleNamespace(
            retrieve_for_task=lambda emb, tt: [fake_skill],
            format_for_prompt=lambda res: "## Skills\n- use TOOL directly",
        ),
        last_decision_meta={},
    )
    state = SimpleNamespace(hybrid_router=fake_router)
    monkeypatch.setattr(rd, "features", lambda: SimpleNamespace(skillbank=True, decision_model_pre_routing=False, pandora_voi_routing=False))
    route, strategy, sk_ctx, sk_ids = rd.select_initial_route(
        req, state, {"objective": req.prompt}, False, {"frontdoor": 0.5, "coder_escalation": 0.4}
    )
    assert route == ["frontdoor"]
    assert strategy == "bounded_direct_tool"
    assert sk_ctx == "## Skills\n- use TOOL directly"
    assert sk_ids == ["sk_tool_1"]
    fake_router.route.assert_not_called()


def test_cheap_routing_scores_preserves_fallback_competitors():
    from types import SimpleNamespace
    from src.api.routes.chat_pipeline.routing_decision import cheap_routing_scores

    router = SimpleNamespace(
        last_decision_meta={"action_topk": ["frontdoor:repl"], "q_topk": [0.92]}
    )
    scores = cheap_routing_scores(router, {"frontdoor": 0.4, "architect_general": 0.35})
    assert scores["frontdoor"] == 0.92
    assert scores["architect_general"] == 0.35
    assert len(scores) == 2
