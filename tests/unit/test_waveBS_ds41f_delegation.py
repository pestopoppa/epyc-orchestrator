"""Wave BS-1: DS41F delegation leak guards and report head+tail trimming."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.routes import chat_delegation as delegation
from src.api.routes import chat_delegation_config as dcfg
from src.api.routes import chat_delegation_decision as decision
from src.api.routes import chat_delegation_reports as reports

DSML_PY = (
    "<｜DSML｜function_calls>\n"
    '<｜DSML｜invoke name="python">\n'
    '<｜DSML｜parameter name="code" string="true">solution = 6 * 7\nprint(solution)'
    "</｜DSML｜parameter>\n"
    "</｜DSML｜invoke>\n"
    "</｜DSML｜function_calls>"
)
DSML_NO_CODE = (
    '<｜DSML｜function_calls>\n<｜DSML｜invoke name="web_search">\n'
    '<｜DSML｜parameter name="query">x</｜DSML｜parameter>\n'
    "</｜DSML｜invoke>\n</｜DSML｜function_calls>"
)


@pytest.fixture
def runtime(monkeypatch):
    prim = MagicMock()
    prim.get_request_deadline_s.return_value = None
    prim.request_context.side_effect = lambda **kwargs: nullcontext()
    prim._early_stop_check = None
    repl = MagicMock()
    repl._tool_invocations = 0
    repl.execute.return_value = SimpleNamespace(is_final=False, output="42", error="")
    monkeypatch.setattr(delegation, "REPLEnvironment", MagicMock(return_value=repl))
    return prim, repl


def _run(prim, role="architect_general", synthesis=False):
    return delegation._run_architect_decision(
        "Decide", "Question", prim, role, None, synthesis=synthesis
    )


# ── Fix 1: empty D| ─────────────────────────────────────────────────────


@pytest.mark.parametrize("bare", ["D|", "D|   ", "Reasoning first.\nD|\n"])
def test_extract_rejects_bare_direct(bare):
    assert decision._extract_toon_decision(bare) is None


@pytest.mark.parametrize("bare", ["D|", "D|   "])
def test_bare_direct_retries_then_answers(runtime, bare):
    prim, _ = runtime
    prim.llm_call.side_effect = [bare, "D|42"]
    result = _run(prim)
    assert result[0] == "D|42"
    assert prim.llm_call.call_count == 2
    assert "D|<final answer>" in prim.llm_call.call_args_list[1].args[0]


def test_bare_direct_twice_fails_instead_of_empty_answer(runtime):
    prim, _ = runtime
    prim.llm_call.return_value = "D|"
    response, _, _, reason, detail = _run(prim, synthesis=True)
    assert response is None
    assert reason == "unparseable_output" and "empty" in detail


# ── Fix 2: DSML tool-markup leak ────────────────────────────────────────


def test_dsml_python_is_extracted_and_executed(runtime):
    prim, repl = runtime
    prim.llm_call.return_value = DSML_PY
    result = _run(prim, synthesis=True)
    assert result[0] == "D|42"
    code = repl.execute.call_args.args[0]
    assert "solution = 6 * 7" in code and "DSML" not in code


def test_dsml_without_code_never_returned(runtime):
    prim, repl = runtime
    prim.llm_call.side_effect = [DSML_NO_CODE, "D|7"]
    result = _run(prim, synthesis=True)
    assert result[0] == "D|7"
    repl.execute.assert_not_called()


def test_dsml_repeated_fails_cleanly(runtime):
    prim, _ = runtime
    prim.llm_call.return_value = DSML_NO_CODE
    response, *_rest = _run(prim, synthesis=True)
    assert response is None
    assert "DSML" not in str(_rest)


def test_dsml_helpers():
    assert decision._has_dsml_markup(DSML_PY)
    assert decision._extract_dsml_python(DSML_PY).startswith("solution = 6 * 7")
    assert decision._extract_dsml_python(DSML_NO_CODE) == ""
    assert decision._strip_dsml_markup("Answer below. " + DSML_NO_CODE) == "Answer below."


# ── Fix 3: line-anchored D| extraction ──────────────────────────────────


def test_mid_prose_direct_mention_not_extracted():
    text = "We could return the value D|as single integer, but first verify it."
    assert decision._extract_toon_decision(text) is None


def test_line_anchored_direct_still_extracted():
    assert decision._extract_toon_decision("Work done.\n  D|1234. Checked.") == "D|1234"


# ── Fix 4: architect brief leak ─────────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    [
        "brief: compute the sum of primes below 100\nto: coder_escalation",
        "D|I|brief:check it|to:coder_escalation",
        "Now make your decision (D|answer or I|brief:...|to:role):",
    ],
)
def test_brief_detector(text):
    assert decision._looks_like_architect_brief(text)


@pytest.mark.parametrize("text", ["42", "The capital is Paris.", "x = 5", "B"])
def test_brief_detector_ignores_answers(text):
    assert not decision._looks_like_architect_brief(text)
    assert decision._architect_output_leak(text) is None


def test_brief_prose_not_wrapped_as_direct(runtime):
    prim, _ = runtime
    prim.llm_call.side_effect = [
        "brief: compute the sum of primes below 100\nto: coder_escalation",
        "D|1060",
    ]
    assert _run(prim)[0] == "D|1060"


def test_brief_direct_answer_errors_in_loop(monkeypatch):
    monkeypatch.setattr(
        delegation,
        "_run_architect_decision",
        lambda *a, **k: ("D|brief: compute it\nto: coder_escalation", 1, 0, None),
    )
    monkeypatch.setattr(
        delegation,
        "resolve_architect_decision",
        lambda *a, **k: {
            "mode": "direct",
            "answer": "brief: compute it\nto: coder_escalation",
            "brief": "",
            "delegate_to": "",
            "delegate_mode": "react",
        },
    )
    monkeypatch.setattr(delegation, "_truncated_proof_handoff_enabled", lambda: False)
    prim = MagicMock()
    prim.get_request_deadline_s.return_value = None
    prim.request_context.side_effect = lambda **kwargs: nullcontext()
    cache = MagicMock()
    cache.get.return_value = None
    monkeypatch.setattr("src.delegation_cache.get_delegation_cache", lambda: cache)
    answer, stats = delegation._architect_delegated_answer(
        "Question", "", prim, MagicMock(), max_loops=0
    )
    assert "to: coder_escalation" not in str(answer)
    assert stats.get("failure_detail")


# ── Fix 5: head+tail trimming ───────────────────────────────────────────


def test_trim_block_keeps_head_and_tail():
    body = "HEAD " + ("filler " * 500) + "FINAL ANSWER: 9973"
    out = reports._trim_block(body, 300)
    assert out.startswith("HEAD")
    assert out.endswith("FINAL ANSWER: 9973")
    assert "...[truncated]..." in out
    assert len(out) <= 300


def test_trim_block_short_passthrough():
    assert reports._trim_block("  short  ", 100) == "short"
    assert reports._trim_block("abc", 0) == ""


def test_summary_carries_report_tail(monkeypatch):
    prim = MagicMock()
    prim.llm_call.return_value = "- bullet summary"
    report = "Intro\n" + ("work line\n" * 600) + "Result: 31337"
    out = reports._maybe_summarize_specialist_report(report, "q", prim, force=True)
    assert "- bullet summary" in out and out.rstrip().endswith("Result: 31337")


def test_compress_report_handle_text_keeps_tail(monkeypatch, tmp_path):
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_REPORT_DIR", str(tmp_path))
    prim = MagicMock()
    prim.llm_call.return_value = "compact summary"
    report = "Intro\n" + ("detail line\n" * 400) + "ANSWER=271828"
    text, handle = reports._compress_report_for_loop(report, "q", prim, "coder_escalation")
    assert handle is not None
    assert "ANSWER=271828" in text


# ── Fix 6: unclosed think / unexecuted code ─────────────────────────────


def test_unclosed_think_retries_with_nudge(runtime):
    prim, _ = runtime
    prim.llm_call.side_effect = ["<think>long monologue never closed", "D|5"]
    assert _run(prim, synthesis=True)[0] == "D|5"
    assert "D|<final answer>" in prim.llm_call.call_args_list[1].args[0]


def test_unclosed_think_twice_never_leaks(runtime):
    prim, _ = runtime
    prim.llm_call.return_value = "<think>monologue solution = 1"
    response, *_ = _run(prim, synthesis=True)
    assert response is None


def test_comment_only_code_forces_answer(runtime):
    prim, repl = runtime
    prim.llm_call.side_effect = ["```python\n# think about it\n# more\n```", "D|8"]
    assert _run(prim, synthesis=True)[0] == "D|8"
    repl.execute.assert_not_called()


def test_raw_unexecuted_code_detector():
    assert decision._looks_like_unexecuted_code("solution = compute(10)")
    assert decision._looks_like_unexecuted_code("import math\nprint(math.pi)")
    assert not decision._looks_like_unexecuted_code("x = 5")
    assert not decision._looks_like_unexecuted_code("The answer is 4.")


# ── Fix 7: Phase-A turn cap & deadline ──────────────────────────────────


def test_phase_a_turn_cap_default_and_env(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_ARCHITECT_PHASE_A_MAX_TURNS", raising=False)
    assert dcfg._delegation_config().architect_phase_a_max_turns == 2
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_PHASE_A_MAX_TURNS", "3")
    assert dcfg._delegation_config().architect_phase_a_max_turns == 3


def test_ds41f_phase_a_runs_two_turns(runtime, monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_ARCHITECT_PHASE_A_MAX_TURNS", raising=False)
    prim, repl = runtime
    prim.llm_call.return_value = "```python\nprint(42)\n```"
    result = _run(prim, role=sorted(delegation.DS41F_ROLES)[0])
    assert result == ("D|42", 2, 0, None)
    assert prim.llm_call.call_count == 2


def test_phase_a_call_wrapped_in_bounded_deadline(monkeypatch):
    seen = []
    monkeypatch.setattr(
        delegation,
        "_delegation_deadline_context",
        lambda prim, deadline: seen.append(deadline) or nullcontext(),
    )
    monkeypatch.setattr(
        delegation, "_run_architect_decision", lambda *a, **k: ("D|42", 1, 0, None)
    )
    prim = MagicMock()
    prim.get_request_deadline_s.return_value = None
    cache = MagicMock()
    cache.get.return_value = None
    monkeypatch.setattr("src.delegation_cache.get_delegation_cache", lambda: cache)
    before = delegation.time.perf_counter()
    answer, _ = delegation._architect_delegated_answer(
        "Question", "", prim, MagicMock(), max_loops=0
    )
    total = delegation._delegation_config().total_max_seconds
    assert seen, "Phase-A was not wrapped in a deadline context"
    phase_a = min(seen)
    budget = max(total * dcfg.PHASE_A_BUDGET_FRACTION, dcfg.PHASE_A_CPU_MIN_SECONDS)
    assert phase_a <= delegation.time.perf_counter() + budget
    assert phase_a >= before + budget - 1.0
