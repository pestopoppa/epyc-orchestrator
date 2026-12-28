"""Frozen synthetic probes for append-only memory and local evaluation."""

import json
from datetime import datetime, timezone

import pytest

from scripts.benchmark.memory_ext_bench import (
    PACK2_SOURCES,
    consolidation_ab,
    halumem_candidate,
    longmemeval_candidate,
    longmemeval_v2_candidate,
    main,
    memoryagentbench_parity,
    score_halumem,
    score_longmemeval,
)
from src.trace.review_ledger import (
    DecisionEnvelopeRow,
    get_decision_envelope,
    iter_decision_envelopes,
    record_decision_envelope,
)
from src.trace.store import ensure_schema
from src.trace.validity_filter import derive_validity_intervals, filter_records_as_of


def test_intervals_and_ranked_recall():
    rows = (
        {"id": "a", "timestamp": 1},
        {"id": "b", "timestamp": 2, "supersedes": "a"},
        {"id": "c", "timestamp": 8, "valid_from": 3, "supersedes": "b"},
        {"id": "rare", "timestamp": 1},
    )
    intervals = derive_validity_intervals(rows)
    assert [
        (i.valid_from.timestamp(), i.valid_to.timestamp() if i.valid_to else None)
        for i in intervals
    ] == [(1, 2), (2, 3), (3, None), (1, None)]
    for cutoff, gold in [(1, {"a", "rare"}), (2, {"b", "rare"}), (3, {"c", "rare"})]:
        ranked = filter_records_as_of(rows, cutoff, enabled=True)
        assert len({row["id"] for row in ranked[:2]} & gold) / len(gold) == 1
        assert ranked[-1] is rows[-1]
    assert filter_records_as_of(rows, 0, enabled=True) == []


def test_cycles_and_backwards_lineages_fail_closed():
    records = [
        {"id": "a", "supersedes": "b", "timestamp": 1},
        {"id": "b", "supersedes": "a", "timestamp": 1},
        {"id": "c", "supersedes": "b", "timestamp": 2},
        {"id": "self", "supersedes": "self", "timestamp": 1},
        {"id": "future", "timestamp": 3},
        {"id": "backwards", "supersedes": "future", "timestamp": 2},
        {"id": "bad-date", "timestamp": "invalid"},
        {"id": "valid", "timestamp": "1970-01-01T01:00:01+01:00", "supersedes": "missing"},
    ]
    assert derive_validity_intervals(records)[:-1] == [None] * 7
    cutoff = datetime.fromtimestamp(2, timezone.utc)
    assert filter_records_as_of(records, cutoff, enabled=True) == records[-1:]


def test_forks_close_at_first_successor():
    rows = [
        {"id": "later", "supersedes": "root", "timestamp": 3},
        {"id": "root", "timestamp": 1},
        {"id": "first", "supersedes": "root", "timestamp": 2},
    ]
    assert derive_validity_intervals(rows)[1].valid_to.timestamp() == 2
    assert filter_records_as_of(rows, 2, enabled=True) == [rows[2]]


def test_sqlite_as_of_preserves_audit_and_legacy_bytes(monkeypatch, tmp_path):
    monkeypatch.delenv("ORCHESTRATOR_MEM_VALIDITY_FILTER", raising=False)
    conn = ensure_schema(tmp_path / "trace.sqlite")
    for event_id, task, day, parent in [
        ("a", "task", 1, None),
        ("b", "task", 2, "a"),
        ("c", "other", 3, "b"),
        ("outlier", "task", 1, None),
        ("outlier", "task", 2, None),
    ]:
        ts = f"2026-01-0{day}T00:00:00Z"
        row = DecisionEnvelopeRow(
            decision_event_id=event_id,
            created_ts_utc=ts,
            task_id=task,
            supersedes=parent,
            idempotency_key=f"{event_id}-{day}",
        )
        assert record_decision_envelope(conn, row) == (1, 0)
    audit_before = conn.serialize()
    legacy = json.dumps(list(iter_decision_envelopes(conn)))
    legacy_get = json.dumps(get_decision_envelope(conn, "a"))
    assert json.dumps(list(iter_decision_envelopes(conn, as_of_ts="invalid"))) == legacy
    assert json.dumps(get_decision_envelope(conn, "a", as_of_ts="invalid")) == legacy_get

    monkeypatch.setenv("ORCHESTRATOR_MEM_VALIDITY_FILTER", "1")
    assert json.dumps(list(iter_decision_envelopes(conn))) == legacy
    assert (
        json.dumps(list(iter_decision_envelopes(conn, as_of_ts="invalid", validity_filter=False)))
        == legacy
    )
    for day, expected in [
        (1, ["a", "outlier"]),
        (2, ["b", "outlier", "outlier"]),
        (3, ["outlier", "outlier"]),
    ]:
        cutoff = f"2026-01-0{day}"
        scoped = iter_decision_envelopes(conn, as_of_ts=cutoff, task_id="task")
        assert [row["decision_event_id"] for row in scoped] == expected
        assert get_decision_envelope(conn, "outlier", as_of_ts=cutoff)["idempotency_key"] == (
            f"outlier-{min(day, 2)}"
        )
    assert get_decision_envelope(conn, "a", as_of_ts="2026-01-02") is None
    assert get_decision_envelope(conn, "c", as_of_ts="2026-01-03") == get_decision_envelope(
        conn, "c"
    )
    assert conn.serialize() == audit_before
    conn.close()


def test_idle_window_ab_and_outlier_retention():
    observations = (
        ("rare lantern", "indigo brass", 1),
        ("common valve", "open", 2),
        ("common valve", "shut", 3),
        ("common valve", "shut", 4),
    )
    awake = consolidation_ab(observations, idle_seconds=4, min_idle_seconds=5, k=1)
    retained = consolidation_ab(observations, idle_seconds=5, min_idle_seconds=5, k=1)
    pressured = consolidation_ab(
        observations, idle_seconds=6, min_idle_seconds=5, k=1, byte_budget=8
    )
    assert awake["after"] is None
    assert retained["outlier_probes"] == 1
    assert retained["before"] == retained["after"] == awake["before"]
    assert retained["outlier_retention"] == 1
    assert pressured["outlier_retention"] == 0
    assert pressured["after"]["recall_at_k"] == pytest.approx(0.5)


def test_pack2_parity_receipt_and_tamper_detection(tmp_path):
    def row(n, baseline, delta):
        ratio = delta / baseline
        return {
            "n_paired": n,
            "baseline": {"n": n, "quality": baseline, "degenerate_rate": 0.0},
            "deltamem": {"n": n, "quality": delta, "degenerate_rate": 0.0},
            "ratio": ratio,
            "within_tol": 1.048 <= ratio <= 1.572,
        }

    artifact = tmp_path / "gate.json"
    output = tmp_path / "receipt.json"
    data = {
        "schema": "wave6.pack2.gate2.v3",
        "per_source": {
            f"{split}/{source}": row(2, 0.5, 0.625) if index == 0 else row(6, 0.5, 0.75)
            for split, names in PACK2_SOURCES.items()
            for index, source in enumerate(names)
        },
        "per_split": {
            split: row(8, 0.5, 0.71875) if len(names) == 2 else row(2, 0.5, 0.625)
            for split, names in PACK2_SOURCES.items()
        },
        "splits_paired": 4,
        "mean_ratio": 1.390625,
        "paper_ratio": 1.31,
        "within_20pct_of_paper": True,
        "untrusted_extra": "fixture-user@example.invalid",
    }
    artifact.write_text(json.dumps(data))
    assert main(["parity", "--artifact", str(artifact), "--output", str(output)]) == 0
    result = json.loads(output.read_text())
    assert result["parity"] is True
    assert (result["sources_paired"], result["splits_paired"], result["n_paired"]) == (7, 4, 26)
    assert result["mean_ratio"] == pytest.approx(1.390625)
    assert "fixture-user" not in output.read_text()

    data["per_split"]["Conflict_Resolution"]["baseline"]["quality"] = 0.4
    artifact.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="aggregate mismatch"):
        memoryagentbench_parity(artifact)


LME_HISTORY = {
    "question": "Which glaze is current?",
    "answer": ["Blue", "Blue glaze"],
    "question_date": "2026/01/03 (Sat) 10:00",
    "haystack_session_ids": ["new", "old", "future"],
    "haystack_dates": ["2026-01-02", "2026-01-01", "2026-01-04"],
    "haystack_sessions": [
        [{"role": "user", "content": "The glaze is blue", "has_answer": True}],
        [{"role": "user", "content": "The glaze was green", "has_answer": True}],
        [{"role": "user", "content": "The glaze will be red"}],
    ],
    "answer_session_ids": ["new", "old"],
}
SPLITS = ("temporal-reasoning", "knowledge-update", "multi-session", "abstention")


def test_longmemeval_local_splits():
    items = [dict(LME_HISTORY, question_id=split, question_type=split) for split in SPLITS]
    items[-1] = dict(items[-1], question_id="glaze_abs", question_type="knowledge-update")
    candidate = longmemeval_candidate(items[0])
    assert [row["id"] for row in candidate["sessions"]] == ["old", "new"]
    assert "has_answer" not in json.dumps(candidate)
    assert "answer_session_ids" not in candidate
    hit = {
        "hypothesis": "blue!",
        "retrieved_session_ids": ["new", "new", "old"],
        "retrieved_turn_ids": [["new", 0], ["old", 0]],
    }
    result = score_longmemeval(
        items,
        {SPLITS[0]: hit, SPLITS[1]: {"hypothesis": "green"}, "glaze_abs": {"abstain": True}},
        k=2,
    )["by_split"]
    assert set(result) == set(SPLITS)
    assert result[SPLITS[0]] == {
        "n": 1,
        "accuracy": 1,
        "missing": 0,
        "session_recall_at_k": 0.5,
        "turn_recall_at_k": 1,
    }
    assert result[SPLITS[1]]["accuracy"] == 0
    assert result[SPLITS[2]]["missing"] == 1
    assert result["abstention"]["accuracy"] == 1
    assert result["abstention"]["session_recall_at_k"] is None


def test_longmemeval_v2_trajectory_splits():
    items = [
        {
            "question_id": split,
            "question_type": split,
            "question": "Which kiln is active?",
            "answer": "north",
            "screenshot": "fixtures/kiln.png",
            "answer_trajectory_ids": ["run"],
        }
        for split in SPLITS
    ]
    trajectories = {
        "run": [
            {"type": "text", "text": "Kiln north is active", "gold": True},
            {"type": "image", "path": "fixtures/kiln.png"},
        ],
        "unused": [{"type": "text", "text": "Unused"}],
    }
    candidate = longmemeval_v2_candidate(items[0], ["run"], trajectories)
    assert candidate["screenshot"] == "fixtures/kiln.png"
    assert candidate["trajectories"] == [
        {
            "id": "run",
            "items": [
                {"type": "text", "text": "Kiln north is active"},
                {"type": "image", "path": "fixtures/kiln.png"},
            ],
        }
    ]
    assert "answer" not in candidate
    scores = score_longmemeval(
        items,
        {split: {"hypothesis": "North", "retrieved_trajectory_ids": ["run"]} for split in SPLITS},
        version=2,
    )["by_split"]
    assert all(scores[split]["trajectory_recall_at_k"] == 1 for split in SPLITS[:-1])
    assert scores["abstention"]["accuracy"] == 0


def test_halumem_operation_level_scoring():
    def point(content, source="primary", **fields):
        return {"memory_content": content, "memory_source": source, **fields}

    user = {
        "uuid": "synthetic",
        "sessions": [
            {
                "start_time": "2026-01-01",
                "dialogue": [{"role": "user", "content": "The wheel is maple."}],
                "extracted_memories": ["wheel maple", "peg birch", "red planet", "studio upstairs"],
                "memory_points": [
                    point(
                        "wheel maple",
                        importance=1,
                        is_update="True",
                        original_memories=["wheel oak"],
                        memories_from_system=["wheel maple"],
                    ),
                    point(
                        "peg birch",
                        importance=0.5,
                        is_update=True,
                        original_memories=["peg oak"],
                        memories_from_system=["peg birch", "peg oak"],
                    ),
                    point("glaze blue", importance=0.5, is_update="True"),
                    point("red planet", "interference"),
                    point("green planet", "interference"),
                    point("studio upstairs", "secondary"),
                ],
                "questions": [
                    {
                        "question": "Wheel material?",
                        "answer": "maple",
                        "question_type": "Dynamic Update",
                        "system_response": "Maple.",
                    },
                    {
                        "question": "Peg material?",
                        "answer": "birch",
                        "question_type": "Dynamic Update",
                        "system_response": "oak",
                    },
                    {
                        "question": "Glaze color?",
                        "answer": "blue",
                        "question_type": "Basic Fact Recall",
                    },
                ],
            }
        ],
    }
    candidate = halumem_candidate(user)
    assert candidate[0]["questions"] == ["Wheel material?", "Peg material?", "Glaze color?"]
    assert set(candidate[0]) == {"dialogue", "questions"}
    result = score_halumem([user])
    extraction = result["extraction"]
    assert extraction["recall"] == pytest.approx(2 / 3)
    assert extraction["importance_weighted_recall"] == pytest.approx(0.75)
    assert extraction["target_precision"] == pytest.approx(0.5)
    assert extraction["accuracy"] == pytest.approx(0.75)
    assert extraction["false_memory_resistance"] == pytest.approx(0.5)
    assert extraction["f1"] == pytest.approx(4 / 7)
    assert result["update"]["empty_retrieval"] == 1
    for operation in ("update", "qa"):
        assert result[operation]["n"] == 3
        assert all(
            result[operation][label] == pytest.approx(1 / 3)
            for label in ("correct", "omission", "hallucination")
        )
    assert result["qa"]["by_type"]["Dynamic Update"]["n"] == 2
    assert score_halumem([])["extraction"]["f1"] is None
