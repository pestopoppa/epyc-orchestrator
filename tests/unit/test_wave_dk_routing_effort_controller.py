"""Wave DK: unified routing effort controller."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.dependencies import dep_features
from src.api.models.requests import ChatRequest
from src.api.routes.chat_pipeline import routing_decision as rd
from src.api.routes.config import router
from src.autopilot_core.action_identity import action_config_identity, config_fingerprint
from src.features import Features
from src.routing import effort_controller as ec
from src.typed_decisions import transition_gates as tg


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_ROUTING_EFFORT", raising=False)
    ec.set_runtime_routing_effort(None)
    yield
    ec.set_runtime_routing_effort(None)


def test_precedence_and_invalid(monkeypatch):
    assert ec.resolve_routing_effort() == "quality"
    monkeypatch.setenv("ORCHESTRATOR_ROUTING_EFFORT", "balanced")
    assert ec.resolve_routing_effort() == "balanced"
    ec.set_runtime_routing_effort(" FAST ")
    assert ec.resolve_routing_effort() == "fast"
    assert ec.resolve_routing_effort("max") == "max"
    assert ec.resolve_routing_effort("bogus") == "fast"
    with pytest.raises(ValueError):
        ec.set_runtime_routing_effort("bogus")
    assert ec.set_runtime_routing_effort("") is None
    monkeypatch.setenv("ORCHESTRATOR_ROUTING_EFFORT", "junk")
    assert ec.resolve_routing_effort() == "quality"


def test_profiles():
    _u, f, b, q, m = (ec.resolve_effort_profile(x) for x in ec.VALID_ROUTING_EFFORTS)
    assert not f.allow_architect_pre_route and not f.allow_architect_delegation
    assert b.architect_pre_route_min_prob == 0.55 and not b.allow_architect_delegation
    assert (q.post_frontdoor_threshold_delta, q.ds41f_effort_scale) == (0.0, 1.0)
    assert q.allow_architect_delegation and q.architect_pre_route_min_prob == 0.0
    assert m.post_frontdoor_arch_threshold_delta == -0.14
    assert ChatRequest(prompt="x", routing_effort="fast").routing_effort == "fast"


def test_scale_reasoning_effort():
    assert ec.scale_reasoning_effort(20, 1.0) == 20
    assert ec.scale_reasoning_effort(20, 0.75) == 15
    assert ec.scale_reasoning_effort(20, 0.50) == 10
    assert ec.scale_reasoning_effort(20, 1.25) == 25
    assert ec.scale_reasoning_effort(4, 0.5) == 5


def _app():
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[dep_features] = lambda: Features(memrl=False)

    class MW:
        def __init__(self, a):
            self.a = a

        async def __call__(self, scope, receive, send):
            if scope["type"] == "http":
                scope["client"] = ("127.0.0.1", 0)
            await self.a(scope, receive, send)

    return MW(app)


def test_post_config_routing_effort():
    with patch("src.api.routes.config.set_features"):
        c = TestClient(_app())
        r = c.post("/config", json={"routing_effort": "balanced"})
        assert r.status_code == 200 and r.json()["routing_effort"] == "balanced"
        assert c.post("/config", json={"routing_effort": "nope"}).status_code == 422
        assert ec.get_runtime_routing_effort() == "balanced"
        r = c.post("/config", json={"routing_effort": None})
        assert r.json()["routing_effort"] == "quality"


def _threshold(fn, effort, base_attr, **kw):
    seen = {}

    def fake(**k):
        seen.update(k)
        return None

    with (
        patch.object(tg, "_run_gate", fake),
        patch.object(tg, "post_frontdoor_gate_mode", return_value="shadow"),
        patch.object(tg, "post_specialist_gate_mode", return_value="shadow"),
    ):
        fn(request_text="q", candidate_answer="a", routing_effort=effort, **kw)
    return seen["threshold"]


@pytest.mark.parametrize(
    "effort,pf,ps",
    [("quality", 0.62, 0.78), ("balanced", 0.78, 0.88), ("fast", 0.90, 0.98), ("max", 0.55, 0.70)],
)
def test_gate_thresholds(effort, pf, ps, monkeypatch):
    monkeypatch.setattr(tg, "post_frontdoor_threshold", lambda: 0.62)
    monkeypatch.setattr(tg, "post_specialist_threshold", lambda: 0.78)
    assert _threshold(tg.evaluate_post_frontdoor_gate, effort, "") == pytest.approx(pf)
    assert _threshold(tg.evaluate_post_specialist_gate, effort, "") == pytest.approx(ps)


def _meta(p):
    return {"decision_model_gate": {"catalogues": [{"probabilities": {"architect_consult": p}}]}}


def test_architect_prob_extraction_and_promotion_block():
    assert rd._architect_consult_prob(_meta(0.4)) == 0.4
    cal = {
        "decision_model_gate": {
            "catalogues": [
                {"probabilities": {"architect_consult": 0.4}},
                {"route_tier_probs_cal": {"architect_consult": 0.9}},
            ]
        }
    }
    assert rd._architect_consult_prob(cal) == 0.9
    assert rd._architect_consult_prob({}) is None
    with patch.object(rd, "_full_request_semantic_floor", return_value=("architect_general", "floor")):
        live = {"frontdoor", "architect_general"}
        assert rd._promote_frontdoor_specialist_route("p", "", live) == ("architect_general", "floor")
        assert rd._promote_frontdoor_specialist_route("p", "", live, False) is None


@pytest.mark.parametrize(
    "effort,p_arch,prompt,expected_role,expect_demoted",
    [
        ("quality", 0.40, "Explain the stability criterion.", "architect_general", False),
        ("balanced", 0.40, "Explain the stability criterion.", "frontdoor", True),
        ("balanced", 0.40, "Implement a binary search tree in Python.", "coder_escalation", True),
        ("balanced", 0.70, "Explain the stability criterion.", "architect_general", False),
        ("fast", 0.95, "Explain the stability criterion.", "frontdoor", True),
        ("max", 0.30, "Explain the stability criterion.", "architect_general", False),
    ],
)
def test_select_initial_route_effort_demotion_e2e(
    effort, p_arch, prompt, expected_role, expect_demoted, monkeypatch
):
    from types import SimpleNamespace

    from src.api.models.requests import ChatRequest

    fake_meta = {
        "decision_model_used": True,
        "decision_model_elapsed_ms": 12.0,
        "decision_model_gate": {
            "role": "architect_general",
            "catalogues": [{"route_tier_probs_cal": {"architect_consult": p_arch}}],
        },
    }
    monkeypatch.setattr(
        rd, "features", lambda: SimpleNamespace(decision_model_pre_routing=True)
    )
    monkeypatch.setattr(rd, "pandora_enabled", lambda: False)
    monkeypatch.setattr(
        "src.typed_decisions.predispatch_classifier.run_pre_routing_gate",
        lambda *args, **kwargs: fake_meta,
    )
    monkeypatch.setattr(
        "src.registry.stack_priors.live_stack_role_ids",
        lambda: ["frontdoor", "coder_escalation", "architect_general"],
    )
    monkeypatch.setattr(rd, "_refine_architect_pre_route", lambda *args, **kwargs: None)
    telemetry = {}
    req = ChatRequest(prompt=prompt, real_mode=False, routing_effort=effort)
    state = SimpleNamespace(hybrid_router=None)
    roles, strategy, _, _ = rd.select_initial_route(
        req, state, {}, False, {}, decision_model_telemetry=telemetry
    )
    assert roles == [expected_role]
    assert telemetry["routing_effort"] == effort
    assert (f":effort_{effort}_demoted" in strategy) is expect_demoted


def test_delegation_gate_wiring():
    assert not ec.resolve_effort_profile("balanced").allow_architect_delegation
    assert ec.resolve_effort_profile("quality").allow_architect_delegation
    import inspect

    from src.api.routes import chat

    src = inspect.getsource(chat)
    assert "_arch_deleg_ok" in src and "forced_mode is None" in src


def test_deep_eval_routing_effort_identities():
    action = {"type": "deep_eval", "tier": 3}
    assert action_config_identity(action) is None
    assert action_config_identity({**action, "routing_effort": "turbo"}) is None
    identities = set()
    for effort in ec.VALID_ROUTING_EFFORTS:
        variant = {**action, "routing_effort": effort}
        base = config_fingerprint(variant)
        assert action_config_identity(variant) == base
        assert action_config_identity(variant, "infra") == f"{base}@infra"
        identities.add(base)
    assert len(identities) == len(ec.VALID_ROUTING_EFFORTS) == 5
    assert config_fingerprint(action) not in identities


@pytest.mark.parametrize("eval_raises", [False, True])
def test_deep_eval_posts_and_resets_routing_effort(monkeypatch, eval_raises):
    import actions
    from controller_io import autopilot_action_schema

    events = []
    result = SimpleNamespace(details={})

    def post(url, *, json, headers, timeout):
        assert url == "http://localhost:8000/config"
        assert headers["X-Orchestrator-Token"] == "test-token"
        assert timeout == 10.0
        events.append(json["routing_effort"])
        return httpx.Response(200, request=httpx.Request("POST", url))

    def evaluate(**kwargs):
        events.append(("evaluate", kwargs))
        if eval_raises:
            raise RuntimeError("eval failed")
        return result

    monkeypatch.setenv("ORCHESTRATOR_CONFIG_TOKEN", "test-token")
    monkeypatch.setattr(httpx, "post", post)
    ctx = SimpleNamespace(
        state={}, tower=SimpleNamespace(url="http://localhost:8000/", evaluate=evaluate)
    )
    action = {"type": "deep_eval", "tier": 3, "routing_effort": "balanced"}
    assert actions.validate_single_variable(action) is None
    deep_eval = next(
        branch
        for branch in autopilot_action_schema()["oneOf"]
        if branch["properties"]["type"]["const"] == "deep_eval"
    )
    assert "routing_effort" in deep_eval["properties"]
    if eval_raises:
        with pytest.raises(RuntimeError, match="eval failed"):
            actions._action_deep_eval(action, ctx)
    else:
        assert actions._action_deep_eval(action, ctx) == (result, "seeder")
        assert result.details == {"routing_effort": "balanced"}
    assert events == ["balanced", ("evaluate", {"tier": 3}), None]


def test_deep_eval_invalid_routing_effort():
    import actions

    action = {"type": "deep_eval", "tier": 3, "routing_effort": "turbo"}
    assert actions._action_deep_eval(action, None) == (
        actions.SkipOutcome("invalid", "invalid routing_effort: 'turbo'", "deep_eval"),
        "seeder",
    )


@pytest.mark.parametrize(
    "override,env_eff,expected",
    [
        (" Quality ", "fast", "quality"),
        (" MAX ", "fast", "max"),
        ("", " Balanced ", "balanced"),
        ("turbo", "fast", "fast"),
        ("", "quality", None),
        ("", "turbo", None),
    ],
)
def test_stamp_deep_eval_routing_effort(monkeypatch, override, env_eff, expected):
    from autopilot import _stamp_deep_eval_routing_effort

    monkeypatch.setenv("AUTOPILOT_DEEP_EVAL_ROUTING_EFFORT", override)
    monkeypatch.setenv("ORCHESTRATOR_ROUTING_EFFORT", env_eff)
    action = {"type": "deep_eval", "tier": 3}
    stamped = _stamp_deep_eval_routing_effort(action)
    assert stamped == (action if expected is None else {**action, "routing_effort": expected})
    assert "routing_effort" not in action
    explicit = {**action, "routing_effort": "balanced"}
    assert _stamp_deep_eval_routing_effort(explicit) is explicit


def _q(tmp_path, entries):
    import json

    p = tmp_path / "q.json"
    p.write_text(json.dumps(entries))
    return p


def test_operator_probe_queue_absent_and_empty(tmp_path):
    from src.autopilot_core.operator_probe_queue import pop_operator_probe_action as pop

    assert pop({}, queue_path=tmp_path / "missing.json") is None
    assert pop({}, queue_path=_q(tmp_path, [])) is None


def test_operator_probe_queue_blocked_does_not_pop(tmp_path):
    import json

    from src.autopilot_core.operator_probe_queue import pop_operator_probe_action as pop

    p = _q(tmp_path, [{"type": "deep_eval", "tier": 1}])
    assert pop({}, pending_multitier={"status": "pending"}, queue_path=p) is None
    assert pop({"multitier_rollback_pending": True}, queue_path=p) is None
    assert len(json.loads(p.read_text())) == 1


def test_operator_probe_queue_fifo_sanitize_and_identity(tmp_path):
    import json

    from src.autopilot_core.operator_probe_queue import pop_operator_probe_action as pop

    p = _q(
        tmp_path,
        [
            {"type": "seed_batch", "tier": 1},
            {"type": "deep_eval", "tier": True},
            {"type": "deep_eval", "tier": 2, "routing_effort": "turbo"},
            {"type": "deep_eval", "tier": 4, "split": "holdout", "routing_effort": " Quality ", "x": 1},
            {"type": "deep_eval", "tier": 3, "routing_effort": "balanced", "description": "d"},
            {"type": "deep_eval", "tier": 3, "routing_effort": "fast"},
        ],
    )
    a, rat = pop({}, queue_path=p)
    assert a == {"type": "deep_eval", "tier": 4, "split": "dev", "routing_effort": "quality"}
    assert rat["operator_probe_queue"] is True
    b, _ = pop({}, queue_path=p)
    assert b == {"type": "deep_eval", "tier": 3, "routing_effort": "balanced"}
    c, _ = pop({}, queue_path=p)
    assert json.loads(p.read_text()) == []
    assert pop({}, queue_path=p) is None
    assert len({action_config_identity(x) for x in (a, b, c)}) == 3
