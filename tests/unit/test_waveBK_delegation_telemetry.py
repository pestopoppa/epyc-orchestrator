"""Wave BK-3: Phase-A raw in-band error warning + python_executions telemetry."""

import logging
from unittest.mock import MagicMock

import src.api.routes.chat_delegation as delegation
from src.api.routes.chat_pipeline.delegation_stage import _delegation_diagnostics


def _setup(monkeypatch, responses):
    repl = MagicMock()
    repl._tool_invocations = 0
    res = MagicMock(is_final=False, final_answer=None, output="out", error=None)
    repl.execute.return_value = res
    monkeypatch.setattr(delegation, "REPLEnvironment", lambda **kw: repl)
    prim = MagicMock()
    prim.get_request_deadline_s.return_value = None
    prim.llm_call.side_effect = list(responses)
    return repl, prim


def _run(prim, tele):
    return delegation._run_architect_decision(
        "prompt", "question", prim, "architect_general", None, telemetry=tele
    )


def test_inband_error_warns_bounded_and_preserves_detail(monkeypatch, caplog):
    raw = "[ERROR: secret-token\n" + "x" * 500 + "]"
    _, prim = _setup(monkeypatch, [raw])
    tele: dict = {}
    with caplog.at_level(logging.WARNING, logger=delegation.log.name):
        result = _run(prim, tele)
    assert result[0] is None
    assert result[4] == "InBandError; in_band_error"
    recs = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert recs
    msg = recs[-1].getMessage()
    assert "phase=A" in msg and "turn=1" in msg and "architect_general" in msg
    assert "[ERROR: secret-token\\nxxx" in msg
    assert "\n" not in msg
    assert "x" * 300 not in msg  # preview truncated at 300 chars total
    assert "secret" not in delegation._delegation_error(result[3], result[4], 1.0)
    assert tele["python_executions"] == 0


def test_python_executions_only_on_execute(monkeypatch):
    code = "```python\nx = 1 + 1\nprint(x)\n```"
    repl, prim = _setup(monkeypatch, [code, code, "D|42"])
    tele: dict = {}
    result = _run(prim, tele)
    assert repl.execute.call_count == 2
    assert tele["python_executions"] == 2
    assert result[2] == 0  # tools_used channel untouched


def test_prose_only_turn_zero_executions(monkeypatch):
    repl, prim = _setup(monkeypatch, ["D|plain answer"])
    tele: dict = {}
    _run(prim, tele)
    repl.execute.assert_not_called()
    assert tele["python_executions"] == 0


def test_python_executions_preserved_on_early_failure_and_diag(monkeypatch):
    code = "```python\nx = 1 + 1\nprint(x)\n```"
    repl, prim = _setup(monkeypatch, [code, "[ERROR: boom]"])
    tele: dict = {}
    result = _run(prim, tele)
    assert result[0] is None
    assert tele["python_executions"] == 1
    assert repl.execute.call_count == 1
    diag = _delegation_diagnostics("a", [], [], {"python_executions": 1, "tools_used": 0})
    assert diag["python_executions"] == 1
    assert "python_executions" not in _delegation_diagnostics("a", [], [], {})
