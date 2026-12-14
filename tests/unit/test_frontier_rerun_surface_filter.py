"""frontier_rerun must not pick suppressed or restart-class numeric surfaces."""

import sys
from pathlib import Path

_AP = str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot")
if _AP not in sys.path:
    sys.path.insert(0, _AP)

import autopilot  # noqa: E402


def test_frontier_rerun_skips_suppressed_and_restart(monkeypatch):
    surfaces = ("pdf_lighton", "kv_compaction", "spec_decode_role_restart", "good_a", "good_b")
    monkeypatch.setattr(autopilot, "_configured_numeric_surfaces", lambda: surfaces)
    monkeypatch.setattr(
        autopilot.controller_io, "suppressed_numeric_surfaces",
        lambda: {"pdf_lighton", "kv_compaction"},
    )
    monkeypatch.setattr(
        autopilot, "_is_restart_class_numeric_surface",
        lambda s: s == "spec_decode_role_restart",
    )
    assert autopilot._dispatchable_numeric_surfaces() == ("good_a", "good_b")
    for tc in range(6):
        a, _ = autopilot._first_unblacklisted_numeric_trial_action([], trial_counter=tc)
        assert a["surface"] in {"good_a", "good_b"}


def test_all_ineligible_returns_none(monkeypatch):
    monkeypatch.setattr(autopilot, "_configured_numeric_surfaces", lambda: ("x_restart",))
    monkeypatch.setattr(autopilot, "_is_restart_class_numeric_surface", lambda s: True)
    a, reason = autopilot._first_unblacklisted_numeric_trial_action([], trial_counter=0)
    assert a is None and reason
