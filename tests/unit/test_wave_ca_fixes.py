"""Wave CA: proactive coder_escalation guard, delegation repair tail, legacy blacklist TTL."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, "scripts/autopilot")


async def _run(role, force_role=None):
    from src.api.routes.chat_pipeline import proactive_stage as ps
    from src.proactive_delegation import TaskComplexity

    req = MagicMock()
    req.real_mode = True
    req.prompt = "Implement a function"
    req.context = ""
    req.force_role = force_role
    req.allow_delegation = None
    req.task_root = None
    req.context_bundle = None
    routing = MagicMock()
    routing.routing_decision = [role]
    with patch.object(ps, "features") as feat, patch.object(ps, "log") as lg, patch(
        "src.proactive_delegation.classify_task_complexity",
        return_value=(TaskComplexity.COMPLEX, MagicMock()),
    ):
        feat.return_value = MagicMock(parallel_execution=True)
        try:
            res = await ps._execute_proactive(req, routing, MagicMock(), MagicMock(), 0.0)
        except Exception:
            res = None
        reached = any("Proactive delegation: COMPLEX" in str(c) for c in lg.info.call_args_list)
    return res, reached


@pytest.mark.asyncio
async def test_ca1_coder_escalation_skipped():
    res, reached = await _run("coder_escalation")
    assert res is None and not reached


@pytest.mark.asyncio
async def test_ca1_force_role_and_frontdoor_eligible():
    _, reached = await _run("coder_escalation", "proactive_delegation")
    assert reached
    _, reached = await _run("frontdoor")
    assert reached


def test_ca2_repair_tail_source():
    import inspect

    from src.api.routes import chat_delegation as cd

    src = inspect.getsource(cd)
    assert "ORCHESTRATOR_DELEGATION_REPAIR_TAIL_S" in src
    assert "request_deadline - repair_tail_s" in src
    assert "> 60.0" in src


def _legacy(key, days_ago, reason="Auto-blacklisted: 3 consecutive failures ending at trial 1583"):
    ts = (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()
    return {"pattern": {"type": "numeric_trial", "surface": "memrl_retrieval",
                        "params": {"memrl_retrieval.semantic_k": 15}},
            "reason": reason, key: ts}


@pytest.mark.parametrize("key", ["added", "recorded_at", "timestamp"])
def test_ca3_legacy_auto_blacklist_expires(key):
    from state_store import _is_expired_blacklist_entry, check_blacklist

    old, fresh = _legacy(key, 45), _legacy(key, 1)
    assert _is_expired_blacklist_entry(old)
    assert not _is_expired_blacklist_entry(fresh)
    action = dict(old["pattern"])
    assert check_blacklist(action, [old]) is None
    assert check_blacklist(action, [fresh]) is not None


def test_ca3_blacklisted_numeric_trial_replaced_without_pressure():
    import autopilot as ap

    action = {"type": "numeric_trial", "surface": "memrl_retrieval",
              "params": {"memrl_retrieval.semantic_k": 15}}
    entry = _legacy("added", 1)
    repl = {"type": "numeric_trial", "surface": "other", "params": {"x": 1}}
    with patch.object(ap, "_first_unblacklisted_numeric_trial_action",
                      return_value=(repl, None)):
        out, rat = ap._replace_blacklisted_w8_candidate_action(
            action, [entry], {}, trial_counter=1, w8_replay_pressure_text="")
    assert out == repl and rat["w8_blacklisted_candidate_replaced"]
