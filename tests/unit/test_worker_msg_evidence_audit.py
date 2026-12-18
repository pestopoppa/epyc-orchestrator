import json

import pytest

from src.proactive_delegation.worker_msg_evidence_audit import (
    audit_trace,
    build_receipt,
    estimate_causal_cmr,
    fixture_traces,
    scan_saved,
    summarize,
)


def test_fixture_evidence_and_equal_budget():
    rows = [audit_trace(t) for t in fixture_traces()]
    assert [r["sourced_facts"] for r in rows] == [1, 0]
    assert [r["unsupported_final_guesses"] for r in rows] == [0, 1]
    group = summarize(rows)[0]
    assert group["message_tokens"] == 2
    assert group["downstream_quality"] == {"correct": 1, "incorrect": 1, "unknown": 0}


def test_evidence_matching_and_missing_support():
    trace = fixture_traces()[0]
    trace["claims"] = ["tests   PASSED", "invented fact", "citation only"]
    trace["evidence"] = ["Citation only: reference"]
    row = audit_trace(trace)
    assert row["claim_supported"] == [True, False, True]


def test_brief_and_result_validation():
    trace = fixture_traces()[0]
    trace["brief"]["where"] = []
    with pytest.raises(ValueError):
        audit_trace(trace)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("message_tokens", -1),
        ("message_tokens", True),
        ("tokenizer", ""),
        ("claims", [""]),
        ("evidence", "citation"),
        ("downstream_quality", None),
    ],
)
def test_rejects_bad_annotations(field, value):
    trace = fixture_traces()[0]
    trace[field] = value
    with pytest.raises(ValueError):
        audit_trace(trace)


def test_no_cross_tokenizer_or_budget_grouping():
    rows = [audit_trace(t) for t in fixture_traces()]
    rows[1]["tokenizer"] = "another tokenizer"
    assert len(summarize(rows)) == 2
    rows[1]["tokenizer"] = rows[0]["tokenizer"]
    rows[1]["message_tokens"] = 3
    assert len(summarize(rows)) == 2


def test_scan_counts_and_receipt(tmp_path):
    trace = fixture_traces()[0]
    path = tmp_path / "trace.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"other": 1}),
                "bad json",
                json.dumps({"schema": "worker_message_audit.v1"}),
                json.dumps({"schema": "worker_message_audit.v1", **trace}),
            ]
        )
    )
    rows, stats = scan_saved([path, tmp_path / "missing"])
    assert len(rows) == 1
    assert (stats["records_scanned"], stats["invalid_json"], stats["invalid_audit_records"]) == (
        4,
        1,
        1,
    )
    assert len(stats["read_errors"]) == 1
    receipt = build_receipt([path])
    assert receipt["saved_trace_scan"]["eligible_records"] == 1
    assert receipt["causal_cmr_estimated"] is False
    assert receipt["training_performed"] is False


def test_cmr_refused():
    with pytest.raises(ValueError, match="Refusing causal CMR"):
        estimate_causal_cmr([1, 2, 3])
