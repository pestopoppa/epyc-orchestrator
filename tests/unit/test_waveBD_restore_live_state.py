"""Checkpoint restores respect the daemon's in-memory state ownership."""

import os
import importlib

import pytest

from scripts.autopilot.species import structural_lab as sl


@pytest.mark.parametrize(
    ("holder", "restore_state", "skipped"),
    [
        ("self", None, True),
        ("none", None, False),
        ("other", None, False),
        ("none", False, True),
        ("self", True, False),
    ],
)
def test_restore_state_ownership(tmp_path, monkeypatch, holder, restore_state, skipped):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    live = tmp_path / "live"
    live.mkdir()
    for name in ("autopilot_state.json", "skills.db"):
        (checkpoint / name).write_text("checkpoint")
        (live / name).write_text("live")
    monkeypatch.setattr(sl, "CHECKPOINT_FILES", {name: live / name for name in (
        "autopilot_state.json", "skills.db"
    )})
    monkeypatch.setattr(sl, "AP22_MEMORY", tmp_path / "memory.md")
    monkeypatch.setattr(sl, "STRATEGY_STORE_DIR", tmp_path / "strategies")
    pids = {"self": {os.getpid()}, "none": set(), "other": {os.getpid() + 1}}
    try:
        ownership = importlib.import_module("state_ownership")
    except ImportError:
        ownership = importlib.import_module("scripts.autopilot.state_ownership")
    monkeypatch.setattr(ownership, "daemon_lock_holder_pids", lambda path: pids[holder])

    result = sl.StructuralLab().restore_checkpoint(checkpoint, restore_state=restore_state)

    assert result["status"] == "ok"
    assert (live / "skills.db").read_text() == "checkpoint"
    assert (live / "autopilot_state.json").read_text() == ("live" if skipped else "checkpoint")
    assert ("autopilot_state.json" in result["restored"]) is not skipped
    assert result.get("skipped_live_state", []) == (["autopilot_state.json"] if skipped else [])
