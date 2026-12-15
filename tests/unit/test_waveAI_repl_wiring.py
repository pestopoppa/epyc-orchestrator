"""Default-off live REPL wiring and delegation sweep regressions."""

from types import SimpleNamespace
from unittest.mock import Mock, MagicMock

import pytest

from src.graph.helpers import _corvus_prompt_kwargs
from src.graph.nodes import _verify_repl_candidate
from src.api.routes import chat_delegation as delegation
from src.backends.repl_thinking_budget import current_thinking_controls

SOLUTION = """def solve():
    n = int(input())
    total = 0
    for i in range(n):
        total += i
    print(total)

if __name__ == "__main__":
    solve()"""


@pytest.fixture
def specialist(monkeypatch):
    repl = MagicMock()
    repl._tool_invocations = 0
    repl.execute.return_value = SimpleNamespace(
        is_final=False, output="", error="blocked", final_answer=None
    )
    monkeypatch.setattr(delegation, "REPLEnvironment", MagicMock(return_value=repl))
    monkeypatch.setattr(delegation, "_delegation_specialist_turn_token_cap", lambda **kw: 4096)
    monkeypatch.delenv("ORCHESTRATOR_CODER_DELEGATION_THINKING", raising=False)
    prim = MagicMock()
    prim.llm_call.return_value = SOLUTION
    return prim, repl


def run_specialist(prim, brief="short"):
    return delegation._run_specialist_loop(
        "Write a Python solution for stdin", "", brief, "coder_escalation", "repl", prim, None
    )


def test_corvus_off(monkeypatch):
    monkeypatch.setattr(
        "src.prompt_builders.corvus_file_registry.is_corvus_file_registry_enabled",
        lambda: False,
    )
    state = SimpleNamespace()
    deps = Mock()
    assert _corvus_prompt_kwargs(state, deps) == {}
    assert vars(state) == {}
    assert deps.mock_calls == []


def test_corvus_on(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_CORVUS_FILE_REGISTRY", "1")
    monkeypatch.setenv("ORCHESTRATOR_CORVUS_MAX_FILES", "1")
    (tmp_path / "a").write_text("before")
    (tmp_path / "b").write_text("other")
    state = SimpleNamespace(last_code='peek("a")', metrics={})
    deps = SimpleNamespace(repl=SimpleNamespace(work_dir=tmp_path))
    reg = _corvus_prompt_kwargs(state, deps)["corvus_registry"]
    try:
        assert "before" in reg.render()
        (tmp_path / "a").write_text("after")
        state.last_code = 'read_file("b"); open("../outside"); peek("missing")'
        assert _corvus_prompt_kwargs(state, deps)["corvus_registry"] is reg
        assert "after" in reg.render()
        assert len(reg.refresh()) == 1
        assert state.corvus_registered_files == 1
        assert state.metrics["corvus_tokens_saved_est"] == 0
    finally:
        reg.close()


def test_verify_off(monkeypatch):
    monkeypatch.setattr(
        "src.api.routes.chat_pipeline.verify_monitor.is_verify_monitor_enabled",
        lambda: False,
    )
    state = SimpleNamespace()
    assert _verify_repl_candidate(state, "```python\nx = (\n```", "x = (") is None
    assert vars(state) == {}


@pytest.mark.parametrize(
    "candidate",
    [
        "```python\nx = (\n```",
        'TOOL {"name":"shell","arguments":{"command":"rm file"}}\n',
        '```json\n{"broken":}\n```',
    ],
)
def test_verify_on(monkeypatch, candidate):
    monkeypatch.setenv("ORCHESTRATOR_INTERWHEN_VERIFY_MONITOR", "1")
    monkeypatch.setenv("ORCHESTRATOR_VERIFY_MONITOR_MAX_INTERVENTIONS", "1")
    state = SimpleNamespace()
    assert "Correct the" in _verify_repl_candidate(state, candidate, candidate)
    assert state.verify_monitor_interventions == 1
    assert "limit reached" in _verify_repl_candidate(state, candidate, candidate)
    assert state.verify_monitor_interventions == 1
    assert _verify_repl_candidate(state, None, None) is None


@pytest.mark.parametrize("value", [None, "0", "512", "1536"])
def test_coder_budget(specialist, monkeypatch, value):
    monkeypatch.delenv("ORCHESTRATOR_DELEGATION_CODER_REASONING_BUDGET", raising=False)
    if value is not None:
        monkeypatch.setenv("ORCHESTRATOR_DELEGATION_CODER_REASONING_BUDGET", value)
    prim, _ = specialist
    seen = []
    prim.llm_call.side_effect = lambda *a, **k: seen.append(current_thinking_controls()) or SOLUTION
    run_specialist(prim)
    expected = (
        {"enable_thinking": False}
        if value == "0"
        else {
            "enable_thinking": True,
            "reasoning_budget_tokens": int(value or 768),
        }
    )
    assert seen == [expected]


@pytest.mark.parametrize(
    "value,expected", [(None, 1024), ("512", 512), ("1536", 1536), ("bad", 1024), ("1", 1024)]
)
def test_synthesis_floor(monkeypatch, value, expected):
    monkeypatch.delenv("ORCHESTRATOR_DELEGATION_SYNTH_MIN_TOKENS", raising=False)
    if value is not None:
        monkeypatch.setenv("ORCHESTRATOR_DELEGATION_SYNTH_MIN_TOKENS", value)
    assert delegation._delegation_synth_min_tokens() == expected


@pytest.mark.parametrize("value,expected", [(None, 1024), ("512", 512), ("1536", 1536)])
def test_synthesis_override_reaches_model(specialist, monkeypatch, value, expected):
    from contextlib import nullcontext

    monkeypatch.delenv("ORCHESTRATOR_DELEGATION_SYNTH_MIN_TOKENS", raising=False)
    if value is not None:
        monkeypatch.setenv("ORCHESTRATOR_DELEGATION_SYNTH_MIN_TOKENS", value)
    monkeypatch.setenv("ORCHESTRATOR_DS41F_ARCHITECT_THINKING", "0")
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_ARCHITECT_DECISION_N_TOKENS", "128")
    prim, _ = specialist
    prim.get_request_deadline_s.return_value = None
    prim.request_context.side_effect = lambda **kwargs: nullcontext()
    prim.llm_call.return_value = "D|42"
    delegation._run_architect_decision(
        "Verify", "Question", prim, "architect_general", None, synthesis=True
    )
    assert prim.llm_call.call_args.kwargs["n_tokens"] == expected


def test_corvus_boundary_without_capacity_mask(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_CORVUS_FILE_REGISTRY", "1")
    monkeypatch.setenv("ORCHESTRATOR_CORVUS_MAX_FILES", "12")
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "secret"
    outside.write_text("secret")
    (root / "escape").symlink_to(outside)
    state = SimpleNamespace(last_code=f'open({str(outside)!r}); peek("escape")')
    reg = _corvus_prompt_kwargs(state, SimpleNamespace(repl=SimpleNamespace(work_dir=root)))[
        "corvus_registry"
    ]
    try:
        assert reg.refresh() == ()
        assert state.corvus_registered_files == 0
    finally:
        reg.close()
