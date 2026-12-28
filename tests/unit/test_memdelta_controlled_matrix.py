"""Offline UTM-V6 matrix contract tests."""

import json
import re
from dataclasses import replace

import pytest

from scripts.autopilot import memdelta_controlled_matrix as matrix


def test_smoke_receipt(capsys):
    assert matrix.main(["--dry-run"]) == 0
    payload = capsys.readouterr().out
    assert matrix.main(["--offline-smoke"]) == 0
    assert capsys.readouterr().out == payload
    assert not re.search(r"\d{12,}", payload)
    assert not re.search(r"\d+\.\d{7,}", payload)
    receipt = json.loads(payload)
    assert receipt["schema"] == matrix.UTM_V6_SCHEMA
    assert set(receipt["arms"]) == {
        "no_memory_raw_context",
        "append_log_retrieval",
        "context_folding",
        "mem0_shadow_proposals",
        "vermem_operations",
        "answer_distillation",
        "cf_am_1_parallel_gist",
    }
    assert {spec["axis"] for spec in receipt["scenarios"]} == {
        "within_task",
        "crash_restart",
        "cross_session",
        "conflict_staleness",
        "poisoning",
        "actor_scope",
        "tombstone",
        "physical_erasure",
        "rollback",
        "raw_evidence_recovery",
    }
    assert receipt["replication"] == "end_to_end"
    assert len(receipt["runs"]) == 3
    for arm, summary in receipt["arms"].items():
        assert set(summary["cost_totals"]) == {
            "extraction",
            "write",
            "embedding",
            "retrieval",
            "answer",
            "verifier",
            "training",
            "tokens",
            "latency_ms",
            "wall_s",
            "storage_bytes",
        }
        assert summary["cost_totals"]["answer"] == 30
        assert summary["cost_totals"]["verifier"] == 30
        rows = [row for run in receipt["runs"] for row in run["results"][arm]]
        assert summary["mean_accuracy"] == round(sum(r["correct"] for r in rows) / 30, 6)
        for field in summary["cost_totals"]:
            assert summary["cost_totals"][field] == sum(row["cost"][field] for row in rows)


def test_control_is_required(capsys):
    with pytest.raises(SystemExit) as exc:
        matrix.main(["--dry-run", "--arms", "append_log_retrieval"])
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert matrix.CONTROL_ARM in output.err
    assert not output.out


@pytest.mark.parametrize("seeds", [(17,), (17, 17), (17, 29, 17)])
def test_unique_full_pipeline_repetitions_required(seeds):
    with pytest.raises(ValueError, match="distinct end-to-end seeds"):
        matrix.run_offline_matrix(seeds=seeds)


def test_seed_changes_fixture_and_arms_share_fixture():
    receipt = matrix.run_offline_matrix(seeds=(17, 29))
    answers = []
    for run in receipt["runs"]:
        sampled = {rows[0]["answer"] for rows in run["results"].values()}
        assert len(sampled) == 1
        answers.extend(sampled)
    assert answers[0] != answers[1]


def test_cross_split_conversation_rejected():
    extra = replace(matrix.SCENARIOS[0], axis="cross_session", split="train")
    with pytest.raises(ValueError, match="crosses splits"):
        matrix.run_offline_matrix(scenarios=(*matrix.SCENARIOS, extra))


def test_other_split_is_excluded():
    extra = replace(matrix.SCENARIOS[0], conversation_id="train-conversation", split="train")
    receipt = matrix.run_offline_matrix(scenarios=(*matrix.SCENARIOS, extra))
    assert receipt["conversation_splits"]["train-conversation"] == "train"
    assert len(receipt["scenarios"]) == 10


def test_control_boundaries_and_retention():
    receipt = matrix.run_offline_matrix()
    run = receipt["runs"][0]
    for arm, results in run["results"].items():
        rows = dict(zip((spec.axis for spec in matrix.SCENARIOS), results, strict=True))
        assert rows["within_task"]["correct"]
        assert rows["conflict_staleness"]["source_id"] == "updated"
        assert rows["poisoning"]["source_id"] == "original"
        assert rows["rollback"]["source_id"] == "original"
        assert rows["actor_scope"]["answer"] is None
        assert rows["tombstone"]["answer"] is None
        assert rows["physical_erasure"]["cost"]["storage_bytes"] == 0
        uses_memory = arm not in {matrix.CONTROL_ARM, "mem0_shadow_proposals"}
        for axis in ("crash_restart", "cross_session", "raw_evidence_recovery"):
            assert rows[axis]["correct"] is uses_memory
        if arm == matrix.CONTROL_ARM:
            assert all(row["cost"]["write"] == row["cost"]["storage_bytes"] == 0 for row in results)
        else:
            assert rows["tombstone"]["cost"]["storage_bytes"] > 0


def test_distiller_hook_is_exercised(monkeypatch):
    from src.retrieval import evidence_distiller

    original = evidence_distiller.distill
    calls = []

    def spy(records, **kwargs):
        calls.append(records)
        return original(records, **kwargs)

    monkeypatch.setattr(evidence_distiller, "distill", spy)
    receipt = matrix.run_offline_matrix(arms=(matrix.CONTROL_ARM, "answer_distillation"))
    assert len(calls) == 30
    assert calls[0][0]["source_id"] == "original"
    assert receipt["arms"]["answer_distillation"]["per_axis_accuracy"]["raw_evidence_recovery"] == 1
