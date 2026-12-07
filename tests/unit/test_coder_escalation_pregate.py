"""EV-21 acceptance: the three pre-gate paths through LangGraph ``coder_escalation_node``."""

from __future__ import annotations

import asyncio
import json
import logging
from unittest.mock import AsyncMock, patch

import pytest

from src.features import Features, reset_features, set_features
from src.graph.langgraph.nodes import coder_escalation_node
from src.graph.langgraph.state import task_state_to_lg
from src.graph.state import TaskDeps, TaskState
from src.roles import Role
from src.verification.patch_pre_gate import evaluate_patch_pre_gate

_BASE = {"mod.py": "x = 1\n"}
_HEADER = "--- a/mod.py\n+++ b/mod.py\n@@ -1 +1 @@\n-x = 1\n"
_CLEAN = _HEADER + "+x = 2\n"
_BROKEN = _HEADER + "+x = (\n"


@pytest.fixture(autouse=True)
def _features_reset():
    reset_features()
    yield
    reset_features()


def _run(flag: bool, diff: str):
    set_features(Features(patch_pre_gate_dispatch=flag))
    state = TaskState(
        task_id="ev21",
        current_role=Role.CODER_ESCALATION,
        artifacts={"candidate_patch": diff, "patch_base_tree": _BASE},
    )
    turn = AsyncMock(return_value=("done", None, True, {}))
    with (
        patch("src.graph.langgraph.nodes._execute_turn", turn),
        patch(
            "src.verification.patch_pre_gate.evaluate_patch_pre_gate",
            wraps=evaluate_patch_pre_gate,
        ) as gate,
    ):
        out = asyncio.run(
            coder_escalation_node(task_state_to_lg(state), {"configurable": {"deps": TaskDeps()}})
        )
    return out, turn, gate


def test_flag_off_never_consults_gate():
    _, turn, gate = _run(False, _BROKEN)
    gate.assert_not_called()
    turn.assert_awaited_once()


def test_flag_on_broken_patch_skips_turn_and_logs(caplog):
    with caplog.at_level(logging.WARNING, logger="src.graph.decision_gates"):
        out, turn, _ = _run(True, _BROKEN)
    turn.assert_not_awaited()
    assert out["_result"]["success"] is False
    payload = json.loads(out["_result"]["answer"])
    assert payload["event"] == "patch_pre_gate_skip"
    assert payload["verdict"] == "fail"
    assert payload["reason"]
    assert [r for r in caplog.records if getattr(r, "skipped_inference", False)]


def test_flag_on_clean_patch_runs_turn():
    out, turn, gate = _run(True, _CLEAN)
    gate.assert_called_once()
    turn.assert_awaited_once()
    assert out["_result"]["success"] is True
