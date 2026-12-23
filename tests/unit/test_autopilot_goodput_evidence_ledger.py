import hashlib
import json

import pytest

from scripts.analysis.autopilot_goodput_evidence_ledger import build_ledger, main
from scripts.benchmark.harness_failure_code_tagger import VALIDATOR_VERSION, build_receipt


def _trial(trial_id, start, end, questions, **fields):
    return {
        "trial_id": trial_id,
        "timestamp": end,
        "tier": 1,
        "quality": 1.5,
        "reliability": 1.0,
        "n_questions": len(questions),
        "eval_wall_s": end - start,
        "eval_details": {"question_results": questions},
        **fields,
    }


def test_replay_join_preserves_wall_clock_and_quality_denominators():
    rows = [
        _trial(
            1,
            100,
            120,
            [
                {"correct": True},
                {"correct": True, "disposition": "infra_failed"},
                {"correct": True, "disposition": "scoring_failed"},
                {"correct": True, "disposition": "task_failed"},
                {"correct": True, "partition": "audit"},
            ],
        ),
        _trial(2, 120, 140, [], disposition="candidate_crash", quality=None),
        _trial(3, 140, 160, [{"correct": True}], disposition="infra_failed", quality=None),
        _trial(4, 170, 190, [{"correct": True}], bug_corrupted_by="invalidated"),
    ]
    report = build_ledger(
        rows,
        [
            {"crashed_at": 130, "recovered_at": 155},
            {"crashed_at": 150, "recovered_at": 160},
            {"crashed_at": 195},
        ],
        window_start=100,
        window_end=200,
    )
    assert report["downtime_intervals"] == [(130, 160), (195, 200)]
    assert report["availability"] == 0.65
    assert report["productive_uptime_seconds"] == 20
    assert report["uncredited_attempt_seconds"] == 60
    assert report["wall_goodput_tasks_per_hour"] == 36
    assert report["conditional_quality"] == {"correct": 1, "measured": 3, "fraction_correct": 1 / 3}
    admitted, crash, infra, invalidated = report["attempts"]
    assert admitted["replayed_objectives"][1] == 900
    assert crash["downtime_overlap_s"] == 10
    assert infra["downtime_overlap_s"] == 20
    assert invalidated["replayed_objectives"] is None


def test_open_outage_and_empty_archive():
    report = build_ledger([], [{"crashed_at": 5}], window_start=10, window_end=20)
    assert report["availability"] == 0
    assert report["wall_goodput_tasks_per_hour"] == 0
    assert report["conditional_quality"]["fraction_correct"] is None
    with pytest.raises(ValueError, match="recovery precedes crash"):
        build_ledger([], [{"crashed_at": 10, "recovered_at": 9}], window_start=10, window_end=20)


def test_cli_reads_existing_journal_without_writing(tmp_path, monkeypatch, capsys):
    journal = tmp_path / "journal.jsonl"
    journal.write_text(json.dumps(_trial(1, 100, 120, [{"correct": True}])) + "\n")
    outages = tmp_path / "outages.jsonl"
    outages.write_text('{"crashed_at": 120, "recovered_at": 130}\n')
    monkeypatch.setattr(
        "sys.argv",
        [
            "ledger",
            "--journal",
            str(journal),
            "--outages",
            str(outages),
            "--window-start",
            "1970-01-01T00:01:40Z",
            "--window-end",
            "1970-01-01T00:02:10Z",
        ],
    )
    main()
    assert json.loads(capsys.readouterr().out)["solved_tasks"] == 1
    assert set(tmp_path.iterdir()) == {journal, outages}


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("missing", "missing"),
        ("empty", "empty"),
        ("partial", "partial"),
        ("recoverable", "recoverable"),
        ("hash_mismatch", "hash_mismatch"),
        ("identity_mismatch", "identity_mismatch"),
        ("size_mismatch", "size_mismatch"),
        ("unverified", "unverified"),
        ("complete", "complete"),
    ],
)
def test_receipt_artifact_matrix(tmp_path, case, expected):
    def artifact(kind, field):
        path = tmp_path / f"{kind}.jsonl"
        role_case = case if kind == "score" else "complete"
        row = {
            "trial_id": 2 if role_case == "identity_mismatch" else 1,
            field: [{"value": 1}],
            "complete": role_case != "recoverable",
        }
        if role_case == "partial":
            del row[field]
        payload = json.dumps(row).encode()
        if role_case == "recoverable":
            payload += b'\n{"trial_id":'
        if role_case == "empty":
            payload = b""
        if role_case != "missing":
            path.write_bytes(payload)
        return {
            "path": path.name,
            "sha256": (
                None
                if role_case == "unverified"
                else hashlib.sha256(
                    payload + (b"x" if role_case == "hash_mismatch" else b"")
                ).hexdigest()
            ),
            "size_bytes": len(payload) + (role_case == "size_mismatch"),
        }

    receipt = build_receipt(
        [],
        trial_artifacts=[
            {
                "trial_id": 1,
                "artifacts": {
                    "score": artifact("score", "scores"),
                    "meter": artifact("meter", "measurements"),
                    "trajectory": artifact("trajectory", "events"),
                },
            },
            {"trial_id": 2},
        ],
        artifact_root=tmp_path,
    )
    row, absent = receipt["artifact_completeness"]
    assert absent["trial_id"] == 2
    assert all(absent[kind]["status"] == "missing" for kind in ("score", "meter", "trajectory"))
    assert [row[kind]["status"] for kind in ("score", "meter", "trajectory")] == [
        expected,
        "complete",
        "complete",
    ]
    score = row["score"]
    assert score["validator_version"] == VALIDATOR_VERSION
    if case == "missing":
        assert score["sha256"] is score["size_bytes"] is None
    else:
        raw = (tmp_path / score["path"]).read_bytes()
        assert score["sha256"] == hashlib.sha256(raw).hexdigest()
        assert score["size_bytes"] == len(raw)
