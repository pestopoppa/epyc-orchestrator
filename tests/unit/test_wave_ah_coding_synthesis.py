"""Wave AH: stop-stripped solutions and bounded DS41F synthesis."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.routes import chat_delegation as delegation
from src.prompt_builders import review

SOLUTION = """def solve():
    n = int(input())
    total = 0
    for i in range(n):
        total += i
    print(total)

if __name__ == "__main__":
    solve()"""
STRIPPED = f"```python\n{SOLUTION}"


@pytest.mark.parametrize("intro", ["Here is the verified solution:", "", "A solution:"])
def test_multiline_direct_code_preserved(intro):
    answer = f"{intro}\n```python\n# Answer: B\n{SOLUTION}\n```".strip()
    response = f"D|{answer}"
    assert delegation._extract_toon_decision(response) == response
    assert (
        delegation._parse_architect_decision("Preamble\n" + response, strict=True)["answer"]
        == answer
    )


def test_architect_returns_direct_code_without_execution(runtime):
    prim, repl = runtime
    response = f"D|Here is the verified solution:\n```python\n{SOLUTION}\n```"
    prim.llm_call.return_value = response
    result = delegation._run_architect_decision(
        "Verify", "Question", prim, "architect_general", None
    )
    assert result[0] == response
    repl.execute.assert_not_called()


def test_coder_split_prompt_and_forwarding(runtime):
    system, user = delegation._build_compact_specialist_prompt(
        "coder_escalation",
        "Write Python using stdin",
        "Use a loop",
        1,
        "output",
        "error",
        is_coding=True,
        separate_system=True,
    )
    assert "expert competitive programmer" in system
    assert 'CALL("run_python_code"' not in system + user
    assert all(value in user for value in ("Write Python", "Use a loop", "output", "error"))
    prim, _ = runtime
    prim.llm_call.return_value = STRIPPED
    delegation._run_specialist_loop(
        "Write a Python solution for USACO using stdin",
        "",
        "Use a loop",
        "coder_escalation",
        "repl",
        prim,
        None,
    )
    assert prim.llm_call.call_args.kwargs["system_prompt"] == system
    assert 'CALL("run_python_code"' not in prim.llm_call.call_args.args[0]


@pytest.mark.parametrize(
    "text,metadata,repair",
    [
        (STRIPPED, {"completion_reason": "stop"}, True),
        (STRIPPED, {"finish_reason": "length"}, False),
        (STRIPPED, {"completion_reason": "length"}, False),
        (STRIPPED + "\n[... truncated at 8192 chars]", {}, False),
        ("```python\nprint(", {"completion_reason": "stop"}, False),
        ("```python\n# comment only", {}, False),
        ("```python\n", {}, False),
        ("", {}, False),
        (STRIPPED + "\n```", {}, False),
        ("```cpp\n#include <iostream>\nint main() { return 0; }", {}, True),
        ("```cpp\n#include <iostream>\nint main() {", {}, False),
        ("Prior:\n```python\nprint(1)\n```\nSolution:\n" + STRIPPED, {}, True),
    ],
)
def test_repair_only_complete_code(text, metadata, repair):
    result = delegation._repair_stop_stripped_fence(text, metadata)
    assert result == (text.rstrip() + "\n```" if repair else text)
    if repair:
        assert not delegation._specialist_output_incomplete(result, metadata)
    elif text and text != STRIPPED + "\n```":
        assert delegation._specialist_output_incomplete(result, metadata)


@pytest.fixture
def runtime(monkeypatch):
    cfg = replace(
        delegation._delegation_config(),
        specialist_max_turns_repl=1,
        specialist_corpus_context=False,
        compact_specialist_prompt=True,
    )
    monkeypatch.setattr(delegation, "_delegation_config", lambda: cfg)
    prim = MagicMock()
    prim.total_tokens_generated = 0
    prim.get_request_deadline_s.return_value = None
    prim.request_context.side_effect = lambda **kwargs: nullcontext()
    prim._last_inference_meta = {"completion_reason": "stop"}
    prim._early_stop_check = None
    repl = MagicMock()
    repl._tool_invocations = 0
    repl.execute.return_value = SimpleNamespace(is_final=False, output="42", error="")
    monkeypatch.setattr(delegation, "REPLEnvironment", MagicMock(return_value=repl))
    cache = MagicMock()
    cache.get.return_value = None
    monkeypatch.setattr("src.delegation_cache.get_delegation_cache", lambda: cache)
    monkeypatch.setattr(
        delegation, "_compress_report_for_loop", lambda report, *a, **k: (report, None)
    )
    return prim, repl


def test_stop_stripped_specialist_fast_returns_without_synthesis(runtime, monkeypatch):
    prim, repl = runtime
    prim.llm_call.side_effect = ["I|brief:implement|to:coder_escalation|mode:repl", STRIPPED]
    actual_specialist = delegation._run_specialist_loop
    results = []

    def specialist(*args, **kwargs):
        result = actual_specialist(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(delegation, "_run_specialist_loop", specialist)
    answer, stats = delegation._architect_delegated_answer(
        "Write a Python solution for USACO using stdin",
        "",
        prim,
        SimpleNamespace(tool_registry=None),
        max_loops=1,
    )
    assert results[0].report_rescued is True
    assert answer == STRIPPED + "\n```"
    assert stats["loops"] == 1
    assert prim.llm_call.call_count == 2
    assert [call.kwargs["role"] for call in prim.llm_call.call_args_list] == [
        "architect_general",
        "coder_escalation",
    ]
    assert prim.llm_call.call_args.kwargs["stop_sequences"] == ["\n```\n"]
    repl.execute.assert_not_called()


@pytest.mark.parametrize("untrusted", [False, True])
@pytest.mark.parametrize("report", ["UNIQUE_REPORT", "[ERROR: UNIQUE_REPORT]"])
def test_synthesis_split_has_clean_system(monkeypatch, untrusted, report):
    monkeypatch.setattr(
        "src.prompt_builders.untrusted_data.delegation_untrusted_data_field", lambda: untrusted
    )
    system, user = review.build_architect_synthesis_prompt(
        "UNIQUE_QUESTION", report, 1, 3, separate_system=True
    )
    for stub in (
        "Question:",
        "Specialist Report:",
        "Decision:",
        "UNIQUE_QUESTION",
        "UNIQUE_REPORT",
    ):
        assert stub not in system
    assert "D|" in system
    assert ("The specialist FAILED" in system) == report.startswith("[ERROR")
    assert "UNIQUE_QUESTION" in user and report in user
    assert user.endswith("\n\nDecision:")
    assert ("<<<UNTRUSTED_DATA" in user) is untrusted
    assert isinstance(review.build_architect_synthesis_prompt("q", report, 1, 3), str)


@pytest.mark.parametrize("role", sorted(delegation.DS41F_ROLES) + ["architect_critic"])
@pytest.mark.parametrize("synthesis", [False, True])
def test_synthesis_mini_repl_turn_cap(runtime, role, synthesis):
    prim, repl = runtime
    prim.llm_call.return_value = "```python\nprint(42)\n```"
    result = delegation._run_architect_decision(
        "Verify", "Question", prim, role, None, synthesis=synthesis
    )
    # WAVE-BS-1: DS41F Phase-A defaults to 2 turns.
    expected = (1 if synthesis else 2) if role in delegation.DS41F_ROLES else 4
    assert result == ("D|42", expected, 0, None)
    assert prim.llm_call.call_count == repl.execute.call_count == expected


@pytest.mark.parametrize("synthesis, floor", [(False, 1536), (True, 1024)])
def test_non_thinking_architect_floor(runtime, monkeypatch, synthesis, floor):
    prim, _ = runtime
    monkeypatch.setenv("ORCHESTRATOR_DS41F_ARCHITECT_THINKING", "0")
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_ARCHITECT_DECISION_N_TOKENS", "128")
    prim.llm_call.return_value = "D|42"
    delegation._run_architect_decision(
        "Verify", "Question", prim, "architect_general", None, synthesis=synthesis
    )
    assert prim.llm_call.call_args.kwargs["n_tokens"] == floor


@pytest.mark.parametrize(
    "narrow_transport,legacy_builder", [(False, False), (True, False), (False, True)]
)
def test_loop_one_synthesis_split_and_legacy_compatibility(
    runtime, monkeypatch, narrow_transport, legacy_builder
):
    prim, _ = runtime
    calls = []
    responses = iter(["I|brief:check|to:coder_escalation|mode:repl", "D|42"])

    def generate(prompt, role, skip_suffix, n_tokens, **kwargs):
        calls.append((prompt, kwargs))
        return next(responses)

    def narrow(prompt, role, skip_suffix, n_tokens):
        return generate(prompt, role, skip_suffix, n_tokens)

    prim.llm_call = narrow if narrow_transport else generate
    if legacy_builder:
        monkeypatch.setattr(
            "src.prompt_builders.build_architect_synthesis_prompt",
            lambda question, report, loop, max_loops: f"Legacy: {question}\n{report}",
        )
    monkeypatch.setattr(
        delegation,
        "_run_specialist_loop",
        lambda *a, **k: ("Partial evidence", 0, [], [], False, False, {}, []),
    )
    answer, _ = delegation._architect_delegated_answer(
        "UNIQUE_QUESTION", "", prim, SimpleNamespace(tool_registry=None), max_loops=1
    )
    assert answer == "42"
    assert len(calls) == 2
    user, kwargs = calls[1]
    assert "UNIQUE_QUESTION" in user and "Partial evidence" in user
    if narrow_transport or legacy_builder:
        assert kwargs == {}
    else:
        assert "D|" in kwargs["system_prompt"]
        assert "UNIQUE_QUESTION" not in kwargs["system_prompt"]
        assert "Specialist Report:" not in kwargs["system_prompt"]
