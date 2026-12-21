"""Wave CP: first-class Tier-4 tracking on the Pareto/hypervolume dashboard backend."""
import asyncio
import json
import math

import src.api.routes.dashboard as dash
from src.api.routes import dashboard_autopilot as da
from src.autopilot_core.frontier_hygiene import is_rotating_tier
from src.autopilot_core.journal_reconstruction import (
    _reference_point_for_policy,
    objectives_from_journal_row,
)
from src.autopilot_core.pareto_math import hypervolume
from src.autopilot_core.tier_specs import (
    DEFAULT_REFERENCE_POINT,
    PILOT_TIER_SPECS,
    RATE_4D_OBJECTIVE_POLICY,
    TIER_SPECS,
    spec_for,
)

ENV = "ORCHESTRATOR_T4_SEALED_BASELINE_PATH"


def _baseline_doc():
    return {
        "meta": {"ts_end": 1797889135.3, "code_ref": "abc123"},
        "result": {
            "tier": 4, "quality": 0.87, "speed": 62.5, "cost": 0.5,
            "reliability": 0.98, "auroc": 0.93, "n_questions": 178,
            "details": {
                "correct": 51, "total": 178, "eval_wall_s": 5392.87,
                "task_rate_qph": 118.8, "scored_task_rate_qph": 116.8, "goodput_qph": 34.0,
                "t4_policy": {
                    "version": "t4-live-work-v1",
                    "split_breakdown": {
                        "dev": {"n": 118, "pass_rate": 0.28},
                        "holdout": {"n": 60, "pass_rate": 0.3},
                    },
                },
            },
        },
    }


def _row(tid, q, s, ts, tier=4):
    return {
        "trial_id": tid, "tier": tier, "quality": q, "speed": s, "cost": 0.5,
        "reliability": 1.0, "timestamp": ts, "n_questions": 10, "eval_wall_s": 100.0,
        "config_snapshot": {"type": "seed_batch", "n_questions": 10},
    }


def test_t4_spec_matches_t3_contract():
    assert 4 in TIER_SPECS and 5 in PILOT_TIER_SPECS and 5 not in TIER_SPECS
    s, t3 = spec_for(4), TIER_SPECS[3]
    assert s.tier == 4 and s.label == "T4"
    assert s.axes == t3.axes and s.reference_point == t3.reference_point == DEFAULT_REFERENCE_POINT
    assert s.objectives_from is t3.objectives_from
    assert s.objectives_from_row is t3.objectives_from_row


def test_t4_is_fixed_pool():
    assert is_rotating_tier(4) is False


def test_archive_and_reconstruction_admit_t4():
    from pareto_archive import ParetoEntry, ParetoArchive  # noqa: F401
    from src.autopilot_core.journal_reconstruction import reconstruct_archive_from_journal_rows as rec

    rows = [_row(1, 0.8, 50.0, "2026-12-01T00:00:00+00:00"), _row(2, 0.9, 40.0, "2026-12-02T00:00:00+00:00")]
    out = rec(rows, None, objective_policy=RATE_4D_OBJECTIVE_POLICY)
    assert out["frontiers_by_tier"].get("4") or out["frontiers_by_tier"].get(4)
    hv = out["hv_history_by_tier"].get("4") or out["hv_history_by_tier"].get(4)
    assert hv


def test_loader_parses_fixture_and_matches_pareto_math(tmp_path, monkeypatch):
    p = tmp_path / "t4x_baseline_1.json"
    p.write_text(json.dumps(_baseline_doc()))
    monkeypatch.setenv(ENV, str(p))
    b = da._load_t4_sealed_baseline()
    assert b["tier"] == 4 and b["n_questions"] == 178 and b["code_sha"] == "abc123"
    assert b["dev_n"] == 118 and b["holdout_pass_rate"] == 0.3 and b["artifact_path"] == str(p)
    objs = objectives_from_journal_row(
        {"tier": 4, "quality": 0.87, "speed": 62.5, "cost": 0.5, "reliability": 0.98,
         "n_questions": 178, "eval_wall_s": 5392.87},
        objective_policy=RATE_4D_OBJECTIVE_POLICY,
    )
    expect = hypervolume([objs], ref=_reference_point_for_policy(RATE_4D_OBJECTIVE_POLICY))
    assert math.isfinite(b["hypervolume"]) and b["hypervolume"] > 0
    assert b["hypervolume"] == expect


def test_loader_fails_open(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, str(tmp_path / "missing.json"))
    assert da._load_t4_sealed_baseline() is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    monkeypatch.setenv(ENV, str(bad))
    assert da._load_t4_sealed_baseline() is None
    for v in ("off", "none"):
        monkeypatch.setenv(ENV, v)
        assert da._load_t4_sealed_baseline() is None


def test_build_pareto_response_surfaces_t4(tmp_path, monkeypatch):
    p = tmp_path / "t4_baseline_x.json"
    p.write_text(json.dumps(_baseline_doc()))
    monkeypatch.setenv(ENV, str(p))
    j = tmp_path / "journal.jsonl"
    j.write_text("\n".join(json.dumps(r) for r in [
        _row(1, 0.8, 50.0, "2026-12-01T00:00:00+00:00"),
        _row(2, 0.9, 40.0, "2026-12-02T00:00:00+00:00"),
    ]))
    monkeypatch.setattr(dash, "_AUTOPILOT_JOURNAL_PATH", j)
    s = tmp_path / "state.json"
    s.write_text(json.dumps({"trial_counter": 99}))
    monkeypatch.setattr(dash, "_AUTOPILOT_STATE_PATH", s)
    body = json.loads(asyncio.run(dash.pareto(max_dominated=50, scope="all_eras")).body)
    assert body["t4_sealed_baseline"]["tier"] == 4
    assert body["frontiers_by_tier"]["4"]
    assert body["hv_history_by_tier"]["4"]
    # sealed baseline is never injected into live frontiers
    assert all(e.get("trial_id") in (1, 2) for e in body["frontiers_by_tier"]["4"])
