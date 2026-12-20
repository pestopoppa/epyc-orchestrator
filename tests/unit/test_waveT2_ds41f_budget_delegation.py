"""Wave T.2: compact DS41F effort and bounded delegation reasoning."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.routes import chat_delegation as delegation
from src.api.routes.chat_delegation_config import _architect_thinking_controls
from src.backends import repl_thinking_budget as rtb
from src.registry_loader import chat_template_kwargs_for_role


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for suffix in (
        "EFFORT",
        "SYNTHESIS_EFFORT",
        "INVESTIGATION_BUDGET_TOKENS",
        "SYNTHESIS_BUDGET_TOKENS",
    ):
        monkeypatch.delenv(f"ORCHESTRATOR_DS41F_ARCHITECT_{suffix}", raising=False)
    # Wave AS flipped the default to thinking=on; these tests pin the opt-out path.
    monkeypatch.setenv("ORCHESTRATOR_DS41F_ARCHITECT_THINKING", "0")


@pytest.mark.parametrize("value", [None, "medium", "junk", "none", 0, 101, True, 2.5])
def test_invalid_effort_uses_integer_default(value):
    assert rtb.DS41F_DEFAULT_EFFORT == 20
    assert rtb.ds41f_reasoning_effort(value) == 20


@pytest.mark.parametrize("value", ["low", "high", "max", 1, 20, 100])
def test_valid_effort_is_preserved(value):
    assert rtb.ds41f_reasoning_effort(value) == value


def test_registry_integer_effort():
    kwargs = chat_template_kwargs_for_role("architect_general")
    assert kwargs["enable_thinking"] is True
    assert type(kwargs["reasoning_effort"]) is int
    assert kwargs["reasoning_effort"] == 20


@pytest.mark.parametrize("setting,expected", [("34", 34), ("0", 1), ("101", 100), ("junk", 20)])
def test_effort_env_override(monkeypatch, setting, expected):
    monkeypatch.setenv("ORCHESTRATOR_DS41F_ARCHITECT_EFFORT", setting)
    assert rtb.ds41f_reasoning_effort("medium") == expected
    assert rtb.ds41f_reasoning_effort("low") == "low"
    assert _architect_thinking_controls("architect_general", 2048)["reasoning_effort"] == expected


@pytest.mark.parametrize("synthesis,effort,cap", [(False, 20, 2048), (True, 20, 1280)])
@pytest.mark.parametrize("max_tokens", [512, 1024, 1280, 1536, 4096])
def test_phase_budget_headroom(synthesis, effort, cap, max_tokens):
    controls = _architect_thinking_controls("architect_general", max_tokens, synthesis=synthesis)
    assert controls == {
        "enable_thinking": False,
        "reasoning_effort": effort,
        "reasoning_budget_tokens": min(
            cap, max(256, max_tokens - 768) if max_tokens >= 1536 else max(256, max_tokens // 2)
        ),
    }


@pytest.mark.parametrize("synthesis,prefix", [(False, "INVESTIGATION"), (True, "SYNTHESIS")])
def test_phase_env_overrides(monkeypatch, synthesis, prefix):
    effort_suffix = "SYNTHESIS_EFFORT" if synthesis else "EFFORT"
    monkeypatch.setenv(f"ORCHESTRATOR_DS41F_ARCHITECT_{effort_suffix}", "31")
    monkeypatch.setenv(f"ORCHESTRATOR_DS41F_ARCHITECT_{prefix}_BUDGET_TOKENS", "900")
    controls = _architect_thinking_controls("architect_general", 4096, synthesis=synthesis)
    assert controls["reasoning_effort"] == 31
    assert controls["reasoning_budget_tokens"] == 900
    assert (
        _architect_thinking_controls("architect_general", 1024, synthesis=synthesis)[
            "reasoning_budget_tokens"
        ]
        == 512
    )


@pytest.fixture
def primitives(monkeypatch):
    prim = MagicMock()
    prim.total_tokens_generated = 0
    prim.get_request_deadline_s.return_value = None
    prim._early_stop_check = None
    repl = MagicMock()
    repl._tool_invocations = 0
    monkeypatch.setattr(delegation, "REPLEnvironment", MagicMock(return_value=repl))
    return prim


@pytest.mark.parametrize("synthesis,effort", [(False, 20), (True, 20)])
def test_decision_controls_reach_call(primitives, synthesis, effort):
    seen = []

    def generate(*args, **kwargs):
        seen.append((rtb.current_thinking_controls(), kwargs["n_tokens"]))
        return "D|42"

    primitives.llm_call.side_effect = generate
    result = delegation._run_architect_decision(
        "Verify",
        "Calculate 6 * 7",
        primitives,
        "architect_general",
        None,
        synthesis=synthesis,
    )
    assert result[0] == "D|42"
    controls, n_tokens = seen[0]
    assert controls == _architect_thinking_controls(
        "architect_general", n_tokens, synthesis=synthesis
    )
    assert controls["reasoning_effort"] == effort
    assert rtb.current_thinking_controls() == {}


@pytest.mark.parametrize("forced", [False, True])
def test_delegation_selects_synthesis_controls(primitives, monkeypatch, forced):
    monkeypatch.setattr("src.runtime.cpu_region_lock.get_role_queue_depth", lambda role: {})
    cache = MagicMock()
    cache.get.return_value = None
    monkeypatch.setattr("src.delegation_cache.get_delegation_cache", lambda: cache)
    monkeypatch.setattr(
        delegation,
        "_run_specialist_loop",
        lambda *a, **k: ("Evidence", 0, [], [], False, False, {}, []),
    )
    monkeypatch.setattr(
        delegation, "_compress_report_for_loop", lambda report, *a, **k: (report, None)
    )
    seen = []

    def generate(*args, **kwargs):
        seen.append(rtb.current_thinking_controls())
        return "I|brief:verify evidence|to:worker_general" if len(seen) == 1 else "D|42"

    primitives.llm_call.side_effect = generate
    answer, _ = delegation._architect_delegated_answer(
        "Explain the evidence",
        "",
        primitives,
        SimpleNamespace(tool_registry=None),
        max_loops=0 if forced else 2,
    )
    assert "42" in answer
    assert [controls["reasoning_effort"] for controls in seen] == [20, 20]
    assert all(controls["enable_thinking"] is False for controls in seen)
    assert seen[0]["reasoning_budget_tokens"] <= 2048
    assert seen[1]["reasoning_budget_tokens"] <= 1280
    assert rtb.current_thinking_controls() == {}


@pytest.mark.parametrize("role", ["architect_general", "architect_critic"])
def test_caller_controls_preserved(primitives, role):
    explicit = {"enable_thinking": False, "reasoning_effort": "high", "reasoning_budget_tokens": 0}

    def generate(*args, **kwargs):
        assert rtb.current_thinking_controls() == explicit
        return "D|42"

    primitives.llm_call.side_effect = generate
    with rtb.thinking_controls_scope(**explicit):
        delegation._run_architect_decision("Verify", "Question", primitives, role, None)
        assert rtb.current_thinking_controls() == explicit
    assert rtb.current_thinking_controls() == {}


def test_critic_gets_no_ds41f_defaults(primitives):
    def generate(*args, **kwargs):
        assert rtb.current_thinking_controls() == {}
        return "D|42"

    primitives.llm_call.side_effect = generate
    delegation._run_architect_decision("Verify", "Question", primitives, "architect_critic", None)
