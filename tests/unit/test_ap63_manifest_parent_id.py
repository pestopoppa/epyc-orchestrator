"""AP-63: manifest sha stamping, explicit parent_id default, OP-41 contract."""
from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "autopilot"))

import autopilot  # noqa: E402
import dgm_provenance  # noqa: E402
import start_authority_daemon as sad  # noqa: E402
from experiment_journal import JournalEntry, resolve_parent_id  # noqa: E402


def _entry(**kw) -> JournalEntry:
    base = dict(
        trial_id=5, timestamp="2026-12-25T00:00:00+00:00", species="s",
        action_type="a", tier=1, quality=1.0, speed=1.0, cost=0.1,
        reliability=1.0, pareto_status="frontier",
    )
    base.update(kw)
    return JournalEntry(**base)


def test_manifest_sha_deterministic_and_roundtrip():
    a = _entry(run_manifest={"b": 1, "a": [2]})
    b = _entry(run_manifest={"a": [2], "b": 1})
    assert len(a.run_manifest_sha256) == 64
    assert a.run_manifest_sha256 == b.run_manifest_sha256
    assert _entry().run_manifest_sha256 == ""
    assert _entry(run_manifest_sha256="x", run_manifest={"a": 1}).run_manifest_sha256 == "x"
    rt = JournalEntry.from_row(asdict(a))
    assert rt.run_manifest_sha256 == a.run_manifest_sha256


def test_explicit_parent_default_on_and_opt_out(monkeypatch):
    monkeypatch.delenv("AUTOPILOT_EXPLICIT_PARENT_ID", raising=False)
    monkeypatch.setattr("src.flag_env.flag_env", lambda: {}, raising=False)
    assert autopilot._explicit_parent_id_enabled() is True
    for v in ("0", "false", "off", "no"):
        monkeypatch.setattr("src.flag_env.flag_env", lambda v=v: {"AUTOPILOT_EXPLICIT_PARENT_ID": v})
        assert autopilot._explicit_parent_id_enabled() is False


def test_explicit_parent_precedence():
    assert resolve_parent_id(_entry(parent_id=2, parent_trial=3)) == 2
    assert resolve_parent_id(_entry(parent_trial=3)) == 3
    pid, rule = dgm_provenance.resolve_journal_row_parent({"parent_id": 2, "parent_trial": 3})
    assert (pid, rule) == (2, "explicit_parent_id")


def test_op41_lane_arbiter_contract():
    c = sad.LANE_ARBITER_CONTRACT
    assert c["policy"] == "op41_external_sequence"
    assert c["broker_daemon_allowed"] is False
    assert "host_reboot" in c["requires"]
    assert sad.authority_env({}).get("AUTOPILOT_EXPLICIT_PARENT_ID") == "1"
