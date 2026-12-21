"""Wave CK.7C: ratify_multitier_from_journal."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "autopilot"))
import ratify_multitier_from_journal as rat  # noqa: E402
from src.autopilot_core.multitier_decision import evaluate_tier_validation  # noqa: E402

MINS = {1: 3, 2: 4, 3: 3}
SHA = {2: "sha-t2", 3: "sha-t3"}


def _row(trial, tier, n):
    return {
        "trial_id": trial,
        "tier": tier,
        "quality": 2.0,
        "reliability": 1.0,
        "eval_details": {
            "question_results": [{"qid": f"q{i}", "correct": i % 2 == 0} for i in range(n)],
            "details": {
                "core_id": f"core{tier}",
                "dataset_content_sha256": SHA.get(tier, "sha-t1"),
                "test_profile": "prof",
                "eval_execution_instrument_id": "exec1",
                "eval_scoring_schedule_id": "sched1",
            },
        },
    }


@pytest.fixture()
def env(tmp_path):
    j = tmp_path / "j.jsonl"
    j.write_text("\n".join(json.dumps(_row(t, tier, 5)) for t, tier in ((11, 1), (12, 2), (13, 3))))
    led = tmp_path / "ledger.json"
    led.write_text(json.dumps({f"core{t}": {"dataset_content_sha256": SHA[t]} for t in (2, 3)}))
    st = tmp_path / "state.json"
    st.write_text(json.dumps({
        "multitier_instrument_drift_alarm": {"x": 1},
        "multitier_last_rejected": {"blocked_reason": "T2 candidate and incumbent instrument identities differ"},
        "multitier_rollback_pending": {"blocked_reason": "instrument_mismatch"},
        "multitier_pending_validation": {"blocked_reason": "other"},
        "keep": 1,
    }))
    return dict(
        operator_ratified_by="op", reason="r", t1_trial=11, t2_trial=12, t3_trial=13,
        journal_path=j, state_path=st, ledger_path=led, artifacts_dir=tmp_path / "art",
        tag="t", min_counts=MINS,
    )


def test_dry_run_writes_nothing(env):
    s = rat.ratify_from_journal(**env, dry_run=True)
    assert s["dry_run"] and not env["artifacts_dir"].exists()
    assert "multitier_baseline_bundle" not in json.loads(env["state_path"].read_text())


def test_real_write_and_state(env):
    s = rat.ratify_from_journal(**env)
    state = json.loads(env["state_path"].read_text())
    b = state["multitier_baseline_bundle"]
    assert b["schema_version"] == "epyc.multitier_baseline_bundle.v1"
    assert b["status"] == "operator_ratified"
    for t in ("1", "2", "3"):
        p = Path(b["artifacts"][t]["path"])
        assert hashlib.sha256(p.read_bytes()).hexdigest() == b["artifacts"][t]["sha256"]
        base = b["tiers"][t]
        v = evaluate_tier_validation([base], base, tier=int(t))
        assert v.instrument_match is True and v.overlap_ratio == 1.0
    assert s["artifacts"] == b["artifacts"]
    assert state["keep"] == 1
    # stale alarms cleared
    assert "multitier_instrument_drift_alarm" not in state
    assert "multitier_last_rejected" not in state
    assert "multitier_rollback_pending" not in state
    assert "multitier_pending_validation" in state


def test_immutable(env):
    rat.ratify_from_journal(**env)
    with pytest.raises(FileExistsError):
        rat.ratify_from_journal(**env)


def test_ledger_mismatch(env):
    env["ledger_path"].write_text(json.dumps({"core2": {"dataset_content_sha256": "bad"}}))
    with pytest.raises(ValueError, match="ledger"):
        rat.ratify_from_journal(**env)
    rat.ratify_from_journal(**env, allow_ledger_mismatch=True)


def test_missing_trial_and_wrong_tier(env):
    with pytest.raises(ValueError):
        rat.ratify_from_journal(**{**env, "t3_trial": 99})
    with pytest.raises(ValueError):
        rat.ratify_from_journal(**{**env, "t1_trial": 12})


def test_cli_requires_ratifier_and_reason(env):
    base = ["--t1-trial", "1", "--t2-trial", "2", "--t3-trial", "3"]
    assert rat.main(["--reason", "r", *base]) == 2
    assert rat.main(["--operator-ratified-by", "op", "--reason", " ", *base]) == 2
