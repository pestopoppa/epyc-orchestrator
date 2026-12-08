"""T4.1 offline scaffold-eligibility replay CLI."""

import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "replay_scaffold_eligibility", ROOT / "scripts/autopilot/replay_scaffold_eligibility.py"
)
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)


def _journal(tmp_path, rows):
    path = tmp_path / "journal.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _trial(items, trial_id=1, **extra):
    return {"trial_id": trial_id, "eval_details": {"question_results": items}, **extra}


def _pair(nothink, own, tokens):
    return {
        "suite": "math",
        "nothink_correct": nothink,
        "ownthink_correct": own,
        "ownthink_tokens": tokens,
    }


def test_paired_overreasoning_failures_are_eligible(tmp_path):
    items = [_pair(False, True, 2000)] * 4 + [_pair(True, True, 100)] * 2
    report = cli.replay([_journal(tmp_path, [_trial(items)])])
    (c,) = report["classes"]
    assert c["verdict"] == "ELIGIBLE"
    assert (c["n_trials"], c["n_paired_nothink_vs_think"], c["n_accuracy_delta_pairs"]) == (1, 6, 6)
    assert c["accuracy_delta_ownthink_minus_nothink"] == 0.6667
    assert report["total_paired_support"] == 6


def test_saturated_is_ineligible_and_corrupted_trials_are_dropped(tmp_path):
    rows = [
        _trial([_pair(True, True, 2000)] * 6),
        _trial([_pair(False, True, 2000)] * 50, 2),
        {"type": "supersession", "target_trial_ids": [2],
         "fields": {"bug_corrupted_by": "eval_abandoned_requests"}},
    ]
    report = cli.replay([_journal(tmp_path, rows)])
    (c,) = report["classes"]
    assert (c["verdict"], c["n_paired_nothink_vs_think"]) == ("INELIGIBLE", 6)
    assert report["excluded_trials_by_stamp"] == {"eval_abandoned_requests": 1}


def test_historical_unpaired_schema(tmp_path):
    items = [
        {"suite": "math", "correct": False, "latency_ms": 100, "tokens_generated": 3000},
        {"suite": "math", "correct": False, "latency_ms": 1, "error": "timeout"},
    ]
    row = _trial(items)
    row["eval_details"]["per_suite_quality"] = {"math": 0.0, "coder": 3.0}
    path = _journal(tmp_path, [row])
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    out = tmp_path / "out"
    assert cli.main(["--journal", str(path), "--out-dir", str(out), "--stem", "r"]) == 0
    first = (out / "r.json").read_bytes()
    cli.main(["--journal", str(path), "--out-dir", str(out), "--stem", "r"])
    assert (out / "r.json").read_bytes() == first
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    report = json.loads(first)
    assert report["journals"][0]["sha256"] == before
    assert report["total_paired_support"] == 0
    math = {c["task_class"]: c for c in report["classes"]}["math"]
    assert (math["n_question_results"], math["n_question_errors"]) == (1, 1)
    assert math["verdict"] == "INSUFFICIENT_PAIRED_SUPPORT"
    assert math["accuracy_delta_ownthink_minus_nothink"] is None
    assert "support=0" in (out / "r.md").read_text()


def test_checked_in_reports():
    base = ROOT / "orchestration/reports" / cli.STEM
    report = json.loads(base.with_suffix(".json").read_text())
    assert report["schema"] == cli.SCHEMA
    assert len(report["journals"]) == 2
    assert all(len(s["sha256"]) == 64 and s["line_count"] > 0 for s in report["journals"])
    assert report["classes"]
    for c in report["classes"]:
        assert c["verdict"] in cli.VERDICTS.values()
        if not c["n_paired_nothink_vs_think"]:
            assert c["verdict"] == "INSUFFICIENT_PAIRED_SUPPORT"
    assert report["total_paired_support"] == sum(
        c["n_paired_nothink_vs_think"] for c in report["classes"]
    )
    assert "## Eligibility table" in base.with_suffix(".md").read_text()
