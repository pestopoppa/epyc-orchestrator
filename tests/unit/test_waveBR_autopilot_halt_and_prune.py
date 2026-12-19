from __future__ import annotations

from scripts.autopilot import era_prune, state_ownership as so


def _clear(tmp_path, state):
    return so.clear_halt_latch(tmp_path / "autopilot_state.json", state)


def test_clear_on_deficiency(tmp_path):
    st = {"_dispatch_deficiency": "planner_deterministic_guard",
          "consecutive_planner_deterministic_blocks": 4, "last_invalid_action": "x",
          "last_invalid_status": "planner_deterministic_guard"}
    _clear(tmp_path, st)
    assert st["consecutive_planner_deterministic_blocks"] == 0
    assert st["last_invalid_action"] is None


def test_clear_on_pause_owner_and_status(tmp_path):
    st = {"pause_owner": "autopilot_halt", "last_invalid_status": "planner_deterministic_guard",
          "consecutive_planner_deterministic_blocks": 4}
    _clear(tmp_path, st)
    assert st["consecutive_planner_deterministic_blocks"] == 0


def test_unrelated_streak_kept(tmp_path):
    st = {"_dispatch_deficiency": "other", "consecutive_planner_deterministic_blocks": 3,
          "last_invalid_status": "planner_deterministic_guard"}
    _clear(tmp_path, st)
    assert st["consecutive_planner_deterministic_blocks"] == 3


def test_prune_noop_on_empty_ref():
    st = {"critic_rejected_signatures": {"a": 1}}
    assert era_prune.prune_stale_code_ref_rejections(st, None) is False
    assert era_prune.prune_stale_code_ref_rejections(st, "  ") is False
    assert st == {"critic_rejected_signatures": {"a": 1}}


def test_prune_stamp_idempotent_and_change():
    st = {"critic_rejected_signatures": {"a": 1}, "invalid_signature_counts": {"b": 2}, "keep": 7}
    assert era_prune.prune_stale_code_ref_rejections(st, "r1") is True
    assert st["critic_rejected_signatures"] == {} and st["invalid_signature_counts"] == {}
    assert st["invalid_signature_code_ref"] == "r1" and st["keep"] == 7
    assert era_prune.prune_stale_code_ref_rejections(st, "r1") is False
    st["invalid_signature_counts"] = {"c": 1}
    assert era_prune.prune_stale_code_ref_rejections(st, "r2") is True
    assert st["invalid_signature_counts"] == {} and st["invalid_signature_code_ref"] == "r2"
