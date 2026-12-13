import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))

from src.proactive_delegation.delegator import DEFAULT_MAX_CONCURRENT_STEPS
from src.repl_environment.routing import parallel_worker_cap


def test_default_concurrency_is_four():
    assert DEFAULT_MAX_CONCURRENT_STEPS == 4


def test_single_role_cap_backward_compatible():
    items = list("abcdefgh")
    assert parallel_worker_cap(items, "coder") == 4
    assert parallel_worker_cap(items, "coder", ["coder"] * 8) == 4
    assert parallel_worker_cap(["a", "b"], "coder") == 2


def test_multi_island_cap():
    items = list("abcdefghij")
    roles = ["frontdoor", "coder_escalation", "architect_general"] * 3 + ["frontdoor"]
    assert parallel_worker_cap(items, "x", roles) == 9
    assert parallel_worker_cap(list("abcdef"), "x", ["a", "b"] * 3) == 6


def test_dead_surfaces_suppressed_and_menu_order():
    import actions

    assert {"kv_compaction", "spec_decode_role_restart"} <= actions.DEAD_NUMERIC_SURFACES
    out = actions.high_roi_numeric_surfaces({"kv_compaction", "monitor", "escalation", "memrl_retrieval"})
    assert "kv_compaction" not in out
    assert out[:2] == ["escalation", "memrl_retrieval"]


def test_tournament_default_and_env(monkeypatch):
    import planner_coordinator as pc

    monkeypatch.delenv("AUTOPILOT_PLANNER_TOURNAMENT_N", raising=False)
    assert pc.tournament_draft_count() == 1
    monkeypatch.setenv("AUTOPILOT_PLANNER_TOURNAMENT_N", "3")
    assert pc.tournament_draft_count() == 3
    monkeypatch.setenv("AUTOPILOT_PLANNER_TOURNAMENT_N", "99")
    assert pc.tournament_draft_count() == 3
