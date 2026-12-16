"""Wave Y architect delegation regression coverage."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import jsonschema
import pytest

from src.api.routes import chat_delegation as delegation
from src.api.routes.chat_delegation_config import _delegation_specialist_turn_token_cap
from src.api.routes.chat_delegation_decision import (
    _apply_decision_guards,
    _decision_repair_schema,
    _parse_architect_decision,
)


def test_repair_schema_only_requires_mode():
    schema = _decision_repair_schema()
    assert schema["required"] == ["mode"]
    jsonschema.validate({"mode": "investigate", "brief": "check"}, schema)
    jsonschema.validate({"mode": "direct", "answer": "42"}, schema)


@pytest.mark.parametrize("echo", ["formula", "answer or I|"])
def test_placeholder_and_thinking_not_accepted(echo):
    assert _parse_architect_decision(f"<think>reasoning</think>D|{echo}", strict=True) is None
    decision = {"mode": "direct", "answer": echo}
    guarded = _apply_decision_guards(
        decision, "Write a Python function", 0, MagicMock(), "architect_general"
    )
    assert guarded["mode"] == "investigate"
    assert echo.lower() not in guarded["brief"].lower()


def test_long_symbolic_answer_is_accepted():
    equation = "x = " + " + ".join(f"a_{i}*b_{i}" for i in range(12))
    assert _parse_architect_decision("D|" + equation, strict=True)["answer"] == equation


def test_decision_floor_and_coding_cap(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_DS41F_ARCHITECT_THINKING", "0")  # Wave AS opt-out path
    monkeypatch.setenv("ORCHESTRATOR_DELEGATION_ARCHITECT_DECISION_N_TOKENS", "128")
    monkeypatch.delenv("ORCHESTRATOR_DELEGATION_SPECIALIST_TURN_N_TOKENS_CODE", raising=False)
    primitives = MagicMock()
    primitives.llm_call.return_value = "D|42"
    delegation._run_architect_decision("Compute", "6 * 7", primitives, "architect_general", None)
    assert primitives.llm_call.call_args.kwargs["n_tokens"] == 1536
    assert (
        _delegation_specialist_turn_token_cap(
            "repl", "Write a Python function", "", "coder_escalation"
        )
        == 4096
    )


def test_truncated_specialist_report_goes_to_synthesis(monkeypatch):
    primitives = MagicMock()
    primitives.total_tokens_generated = 0
    primitives.get_request_deadline_s.return_value = None
    primitives.llm_call.return_value = "Synthesized answer"
    monkeypatch.setattr(
        delegation,
        "_run_architect_decision",
        MagicMock(return_value=("I|brief:check|to:worker_general", 1, 0, None)),
    )
    monkeypatch.setattr(
        delegation,
        "_run_specialist_loop",
        MagicMock(
            return_value=("Partial report", 0, [], [], True, False, {"finish_reason": "length"}, [])
        ),
    )
    monkeypatch.setattr(
        delegation, "_compress_report_for_loop", lambda report, *a, **k: (report, None)
    )
    cache = MagicMock()
    cache.get.return_value = None
    monkeypatch.setattr("src.delegation_cache.get_delegation_cache", lambda: cache)
    answer, stats = delegation._architect_delegated_answer(
        "Explain", "", primitives, SimpleNamespace(tool_registry=None), max_loops=1
    )
    assert answer == "Synthesized answer"
    assert stats["break_reason"] != "specialist_report"


def test_architect_prompt_delegates_immediately():
    prompt = (
        Path(__file__).resolve().parents[2] / "orchestration/prompts/architect_investigate.md"
    ).read_text()
    assert "immediately delegate" in prompt.lower()
    assert ":8074" not in prompt
