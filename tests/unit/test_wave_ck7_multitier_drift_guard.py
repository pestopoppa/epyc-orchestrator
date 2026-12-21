"""Preflight checks for multi-tier baseline instrument drift."""

import eval_tower
import pytest

from scripts.autopilot import autopilot


@pytest.fixture
def state():
    return {
        autopilot.MULTITIER_BASELINE_STATE_KEY: {
            "policy_version": autopilot.MULTITIER_POLICY_VERSION,
            "tiers": {
                "2": {"core_id": "core-two", "dataset_content_sha256": "a" * 64},
                "3": {"core_id": "core-three", "dataset_content_sha256": "b" * 64},
            },
        }
    }


def test_stale_baselines_block_and_record_alarm(state):
    ledger = {
        "core-two": {"dataset_content_sha256": "c" * 64},
        "core-three": {"dataset_content_sha256": "d" * 64},
    }
    ready, reason = autopilot._multitier_required_baselines_ready(state, ledger=ledger)
    assert not ready
    assert "instrument drift" in reason
    assert "T2 core-two" in reason and "T3 core-three" in reason
    assert "a" * 12 in reason and "c" * 12 in reason
    alarm = state["multitier_instrument_drift_alarm"]
    assert alarm["action"] == "run scripts/autopilot/ratify_multitier_from_journal.py"
    assert alarm["drifts"] == [
        {"tier": 2, "core_id": "core-two", "bundle_sha": "a" * 64, "live_sha": "c" * 64},
        {"tier": 3, "core_id": "core-three", "bundle_sha": "b" * 64, "live_sha": "d" * 64},
    ]


def test_matching_baselines_clear_alarm(state):
    state["multitier_instrument_drift_alarm"] = {"old": True}
    ledger = {
        "core-two": {"dataset_content_sha256": "a" * 64},
        "core-three": {"dataset_content_sha256": "b" * 64},
    }
    assert autopilot._multitier_required_baselines_ready(state, ledger=ledger) == (True, "ready")
    assert "multitier_instrument_drift_alarm" not in state


def test_missing_or_unreadable_ledger_fails_open(state, monkeypatch):
    assert autopilot._multitier_required_baselines_ready(state, ledger={}) == (True, "ready")

    def unreadable():
        raise OSError("unavailable")

    monkeypatch.setattr(eval_tower, "_read_instrument_ledger", unreadable)
    assert autopilot._multitier_required_baselines_ready(state) == (True, "ready")


@pytest.mark.parametrize("tier", ["2", "3"])
def test_missing_baseline_takes_precedence(state, tier):
    del state[autopilot.MULTITIER_BASELINE_STATE_KEY]["tiers"][tier]
    ready, reason = autopilot._multitier_required_baselines_ready(state, ledger={})
    assert not ready
    assert f"missing matched incumbent baseline(s): T{tier}" == reason
