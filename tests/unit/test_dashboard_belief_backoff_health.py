"""Belief-degraded backoff escalates phase health (dashboard current_code_health)."""
import json


from scripts.autopilot.phase_status import build_phase_health_report


def _report(tmp_path, now=10_000.0, **fields):
    payload = {
        "phase": "belief_degraded_backoff",
        "phase_started_at": now - 10,
        "updated_at": now,
        "pid": None,
        "refusal_reason": "ledger stale",
    }
    payload.update(fields)
    p = tmp_path / "phase.json"
    p.write_text(json.dumps(payload))
    return build_phase_health_report(path=p, journal_dir=None, now=now, source_paths=[])


def test_below_thresholds_stays_ok(tmp_path):
    r = _report(tmp_path, belief_degraded_consecutive=2)
    assert not any("belief_degraded_backoff" in b for b in r["blockers"])
    assert r["health_escalated"] is False


def test_three_turns_escalates(tmp_path):
    r = _report(tmp_path, belief_degraded_consecutive=3)
    assert r["ok"] is False and r["health_escalated"] is True
    assert any("belief_degraded_backoff: ledger stale (3 consecutive" in b for b in r["blockers"])


def test_elapsed_over_600s_escalates(tmp_path):
    r = _report(tmp_path, phase_started_at=10_000.0 - 601, belief_degraded_consecutive=1)
    assert r["health_escalated"] is True and r["ok"] is False


def test_exactly_600s_not_escalated(tmp_path):
    r = _report(tmp_path, phase_started_at=10_000.0 - 600, belief_degraded_consecutive=1)
    assert r["health_escalated"] is False


def test_other_phase_clears(tmp_path):
    r = _report(tmp_path, phase="trial", belief_degraded_consecutive=9)
    assert not any("belief_degraded_backoff" in b for b in r["blockers"])
    assert r["health_escalated"] is False
