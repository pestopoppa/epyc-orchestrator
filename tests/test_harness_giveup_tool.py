import pytest
import yaml

from src.features import Features, FeatureSpec  # noqa: F401
from src.repl_environment.give_up_tool import execute_give_up
from src.repl_environment.routing import _RoutingMixin
from src.typed_decisions.give_up_schema import (
    GIVEUP_REASONS,
    GIVEUP_TOOL_SCHEMA,
    GiveUpArtifact,
    build_give_up_questions,
    explicit_giveup_enabled,
)


def test_default_off(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_EXPLICIT_GIVEUP_TOOL", raising=False)
    assert explicit_giveup_enabled() is False
    assert Features().explicit_giveup_tool is False
    monkeypatch.setenv("ORCHESTRATOR_EXPLICIT_GIVEUP_TOOL", "1")
    assert explicit_giveup_enabled() is True


def test_artifact_validation():
    a = GiveUpArtifact("tool_failure", "x", ("a",), 0.5)
    d = a.to_dict()
    assert d["target_role"] == "architect_critic" and d["schema_version"] == "give_up.v1"
    with pytest.raises(ValueError):
        GiveUpArtifact("nope", "", (), 0.5)
    with pytest.raises(ValueError):
        GiveUpArtifact("tool_failure", "", (), 1.5)


def test_schema_and_questions():
    assert GIVEUP_TOOL_SCHEMA["function"]["name"] == "give_up"
    qs = build_give_up_questions()
    assert qs[0].options == GIVEUP_REASONS and qs[1].options == ("escalate", "return_partial")


def test_execute_give_up_routes():
    arts, calls = {}, []
    out = execute_give_up(
        "loop_stall", "ev", attempted_steps=["s1"], confidence=0.2,
        artifacts=arts, escalate_fn=lambda **k: calls.append(k),
    )
    assert out["status"] == "escalated" and out["target_role"] == "architect_critic"
    assert arts["_give_up"]["attempted_steps"] == ["s1"]
    assert calls[0]["target_role"] == "architect_critic"


def test_mixin_gated(monkeypatch):
    class R(_RoutingMixin):
        artifacts: dict = {}

        def _escalate(self, reason, target_role=None):
            self.artifacts["esc"] = target_role
            return "ok"

    r = R()
    r.artifacts = {}
    monkeypatch.setenv("ORCHESTRATOR_EXPLICIT_GIVEUP_TOOL", "0")
    assert "disabled" in r._give_up("tool_failure")
    assert r.artifacts == {}
    monkeypatch.setenv("ORCHESTRATOR_EXPLICIT_GIVEUP_TOOL", "1")
    r._give_up("tool_failure", "p", ["a"], 0.1)
    assert r.artifacts["esc"] == "architect_critic"
    assert r.artifacts["_give_up"]["partial_evidence"] == "p"


def test_spec_sync():
    spec = yaml.safe_load(open("orchestration/runtime_flags.spec.yaml"))
    assert spec["flags"]["explicit_giveup_tool"] == "baseline"


def test_repl_binding_gated(monkeypatch):
    from src.repl_environment.environment import REPLEnvironment

    monkeypatch.delenv("ORCHESTRATOR_EXPLICIT_GIVEUP_TOOL", raising=False)
    assert "give_up" not in REPLEnvironment(context="x")._globals
    monkeypatch.setenv("ORCHESTRATOR_EXPLICIT_GIVEUP_TOOL", "1")
    repl = REPLEnvironment(context="x")
    assert "give_up" in repl._globals
    repl._globals["give_up"]("tool_failure", "ev", ["s"], 0.3)
    assert repl.artifacts["_give_up"]["partial_evidence"] == "ev"
