"""Wave O.2: reachable computation, verified synthesis, and bounded sub-calls."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.routes import chat_delegation as delegation
from src.api.routes.chat_delegation_config import DelegationConfig


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(value=100.0)
    monkeypatch.setattr(delegation.time, "perf_counter", lambda: now.value)
    return now


@pytest.fixture
def primitives():
    prim = MagicMock()
    prim.total_tokens_generated = 0
    prim.deadline = None
    prim.contexts = []
    prim.get_request_deadline_s.side_effect = lambda: prim.deadline
    prim.get_request_priority.return_value = "interactive"
    prim.get_request_workload_class.return_value = "chat"
    prim._early_stop_check = None

    @contextmanager
    def context(**kwargs):
        old = prim.deadline
        prim.contexts.append(kwargs)
        prim.deadline = kwargs["deadline_s"]
        try:
            yield
        finally:
            prim.deadline = old

    prim.request_context.side_effect = context
    return prim


@pytest.fixture
def repl(monkeypatch):
    env = MagicMock()
    env._tool_invocations = 0
    env.execute.return_value = SimpleNamespace(
        is_final=False, output="42", error=None, final_answer=None
    )
    monkeypatch.setattr(delegation, "REPLEnvironment", MagicMock(return_value=env))
    return env


def decide(primitives):
    return delegation._run_architect_decision(
        "Compute and verify", "What is 6 * 7?", primitives, "architect_general", None
    )


@pytest.mark.parametrize("language", ["python", "py", ""])
def test_turn_zero_python_executes_before_rescue(primitives, repl, language):
    primitives.llm_call.side_effect = [f"```{language}\nprint(6 * 7)\n```", "D|42"]
    answer, turns, _, failure = decide(primitives)
    repl.execute.assert_called_once_with("print(6 * 7)")
    assert (answer, turns, failure) == ("D|42", 2, None)
    assert "42" in primitives.llm_call.call_args.args[0]
    assert (
        "Computation result" in primitives.llm_call.call_args.args[0]
        or "computation result" in primitives.llm_call.call_args.args[0]
    )
    assert all(call.kwargs["n_tokens"] >= 1024 for call in primitives.llm_call.call_args_list)


def test_turn_zero_runs_real_repl(primitives, monkeypatch):
    original_execute = delegation.REPLEnvironment.execute
    executed = []

    def record_execute(env, code):
        result = original_execute(env, code)
        executed.append(result)
        return result

    monkeypatch.setattr(delegation.REPLEnvironment, "execute", record_execute)
    primitives.llm_call.side_effect = ["```python\nprint(6 * 7)\n```", "D|42"]
    assert decide(primitives)[0] == "D|42"
    assert len(executed) == 1
    assert executed[0].output.strip() == "42"
    assert not executed[0].error


@pytest.mark.parametrize(
    "response",
    [
        "D|42",
        "I|brief:verify arithmetic|to:worker_math",
        '```json\n{"mode": "direct", "answer": "42"}\n```',
        "```python\nprint(\n```",
        "```python\n# no calculation\n```",
        "The answer is 42.",
    ],
)
def test_noncomputation_keeps_directive_and_rescue_behavior(primitives, repl, response):
    primitives.llm_call.return_value = response
    assert decide(primitives)[0]
    repl.execute.assert_not_called()
    assert primitives.llm_call.call_count == 1


def test_computation_final_answer_and_error_feedback(primitives, repl):
    repl.execute.return_value = SimpleNamespace(is_final=True, final_answer="42")
    primitives.llm_call.return_value = "```python\nFINAL(6 * 7)\n```"
    assert decide(primitives)[0] == "42"
    repl.execute.assert_called_once()

    repl.execute.return_value = SimpleNamespace(
        is_final=False, output="", error="ZeroDivisionError", final_answer=None
    )
    primitives.llm_call.side_effect = ["```python\nprint(1 / 0)\n```", "D|undefined"]
    assert decide(primitives)[0] == "D|undefined"
    assert "ZeroDivisionError" in primitives.llm_call.call_args.args[0]


def test_partial_mcq_does_not_stop_verification(primitives, repl):
    def previous(text):
        return False

    primitives._early_stop_check = previous

    def generate(*args, **kwargs):
        stop = primitives._early_stop_check
        for partial in ["D|A", "D|Although", "D|A\nChecking alternatives..."]:
            assert not stop(partial)
        assert not stop("<think>D|A")
        assert not stop("I|brief:check|to:worker_ma")
        assert stop("I|brief:check|to:worker_math\n")
        return "D|A, verified by calculation"

    primitives.llm_call.side_effect = generate
    assert decide(primitives)[0].startswith("D|A")
    assert primitives._early_stop_check is previous


def test_decision_expired_deadline_avoids_inference(primitives, repl, clock):
    primitives.deadline = clock.value - 1
    assert decide(primitives)[3] == "timeout"
    primitives.llm_call.assert_not_called()


@pytest.fixture
def specialist(monkeypatch):
    cache = MagicMock()
    cache.get.return_value = None
    monkeypatch.setattr("src.delegation_cache.get_delegation_cache", lambda: cache)
    run = MagicMock(return_value=("The answer is 41", 0, [], [], False, False, {}, []))
    monkeypatch.setattr(delegation, "_run_specialist_loop", run)
    monkeypatch.setattr(
        delegation, "_compress_report_for_loop", lambda report, *a, **k: (report, None)
    )
    return run


def delegated(primitives, question="Explain the evidence", max_loops=0):
    return delegation._architect_delegated_answer(
        question, "", primitives, SimpleNamespace(tool_registry=None), max_loops=max_loops
    )


@pytest.mark.parametrize(
    "question,minimum",
    [
        ("Explain the evidence", 512),
        ("Implement a Python function", 1024),
        ("Calculate 6 * 7", 1024),
        ("What is 6 * 7?", 1024),
    ],
)
def test_forced_synthesis_task_caps(primitives, specialist, monkeypatch, clock, question, minimum):
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_FORCED_SYNTHESIS_N_TOKENS", "128")
    monkeypatch.setattr(
        delegation,
        "_run_architect_decision",
        MagicMock(return_value=("I|brief:investigate|to:worker_general", 1, 0, None)),
    )
    primitives.llm_call.return_value = "Verified answer"
    assert delegated(primitives, question)[0] == "Verified answer"
    assert primitives.llm_call.call_args.kwargs["n_tokens"] >= minimum
    assert primitives.contexts[0]["deadline_s"] > clock.value + 85
    assert primitives.deadline is None


def test_synthesis_cap_is_configurable(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_FORCED_SYNTHESIS_N_TOKENS", "2048")
    assert DelegationConfig.from_env().forced_synthesis_n_tokens == 2048


def test_nested_deadlines_clamp_to_outer_and_restore_metadata(primitives, clock):
    primitives.deadline = 170.0
    with delegation._delegation_deadline_context(primitives, 280.0):
        assert primitives.deadline == 170.0
        with delegation._delegation_deadline_context(primitives, 145.0):
            assert primitives.deadline == 145.0
        assert primitives.deadline == 170.0
    assert primitives.deadline == 170.0
    assert primitives.contexts[0]["cancel_check"] is primitives.get_request_cancel_check()
    assert primitives.contexts[0]["session_id"] is primitives.get_request_session_id()
    assert primitives.contexts[0]["request_id"] is primitives.get_request_id()
    assert primitives.contexts[0]["workload_class"] == "chat"


def test_every_phase_sees_remaining_parent_deadline(primitives, specialist, monkeypatch, clock):
    primitives.deadline = 250.0  # Shorter than the default outer budget.
    observations = []

    def decision(*args, **kwargs):
        observations.append(primitives.deadline)
        clock.value += 70.0  # A valid CPU DS41F reasoning pass.
        return "I|brief:check result|to:worker_general", 1, 0, None

    def investigate(*args, **kwargs):
        observations.append(primitives.deadline)
        assert kwargs["time_budget_s"] <= 80.0
        clock.value += 20.0
        return "41", 0, [], [], True, False, {}, []

    def synthesis(*args, **kwargs):
        observations.append(primitives.deadline)
        assert "Independently verify" in args[0]
        return "42"

    monkeypatch.setattr(delegation, "_run_architect_decision", decision)
    specialist.side_effect = investigate
    primitives.llm_call.side_effect = synthesis
    answer, _ = delegated(primitives, max_loops=1)
    assert answer == "42"
    assert observations == [250.0, 215.0, 250.0]
    assert primitives.deadline == 250.0


def test_expired_outer_deadline_prevents_forced_synthesis(
    primitives, specialist, monkeypatch, clock
):
    primitives.deadline = 110.0

    def decision(*args, **kwargs):
        clock.value = 111.0
        return "I|brief:check result|to:worker_general", 1, 0, None

    monkeypatch.setattr(delegation, "_run_architect_decision", decision)
    _, stats = delegated(primitives, max_loops=1)
    assert stats["break_reason"] == "wall_clock_budget"
    primitives.llm_call.assert_not_called()
    specialist.assert_not_called()


def test_approval_placeholder_forces_verified_synthesis(primitives, specialist, monkeypatch, clock):
    decisions = MagicMock(
        side_effect=[
            ("I|brief:check result|to:worker_general", 1, 0, None),
            ("D|Approved", 1, 0, None),
        ]
    )
    monkeypatch.setattr(delegation, "_run_architect_decision", decisions)
    primitives.llm_call.return_value = "Corrected answer: 42"
    answer, stats = delegated(primitives, max_loops=2)
    assert answer == "Corrected answer: 42"
    assert stats["break_reason"] == "unverified_approval"
    assert "Do not respond with Approved" in primitives.llm_call.call_args.args[0]


@pytest.mark.parametrize("setting", ["128", "2048"])
def test_decision_override_preserves_thinking_headroom(primitives, repl, monkeypatch, setting):
    monkeypatch.setenv("ORCHESTRATOR_DS41F_ARCHITECT_THINKING", "0")  # Wave AS opt-out path
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_ARCHITECT_DECISION_N_TOKENS", setting)
    primitives.llm_call.return_value = "D|42"
    assert decide(primitives)[0] == "D|42"
    assert primitives.llm_call.call_args.kwargs["n_tokens"] == max(1536, int(setting))


def test_deadline_rechecked_between_computation_turns(primitives, repl, clock):
    primitives.deadline = 110.0

    def execute(code):
        clock.value = 111.0
        return SimpleNamespace(is_final=False, output="42", error=None)

    repl.execute.side_effect = execute
    primitives.llm_call.return_value = "```python\nprint(6 * 7)\n```"
    assert decide(primitives)[3] == "timeout"
    assert primitives.llm_call.call_count == 1


def test_imports_and_arbitrary_statements_preserve_fenced_computation(primitives, repl):
    primitives.llm_call.side_effect = [
        "```python\nimport math\nvalues = [1, 2, 3]\nprint(math.factorial(values[-1]))\n```",
        "D|6",
    ]
    assert decide(primitives)[0] == "D|6"
    code = repl.execute.call_args.args[0]
    assert "values = [1, 2, 3]" in code
    assert "print(math.factorial(values[-1]))" in code
