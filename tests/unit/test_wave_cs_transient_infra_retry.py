import json
import time
from collections import Counter

import pytest

import eval_tower as et


def row(qid, error=None, **kwargs):
    return et.QuestionResult(
        question_id=str(qid),
        suite="unit",
        prompt="p",
        expected="a",
        error=error,
        disposition=et.DISPOSITION_INFRA_FAILED if error else et.DISPOSITION_SCORED,
        elapsed_s=0.02,
        **kwargs,
    )


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("failure", ["admission_queue_timeout", "DeadlineExhausted; phase=A"])
def test_tail_recovery(monkeypatch, tmp_path, workers, failure):
    monkeypatch.setenv("AUTOPILOT_EVAL_ARTIFACT_ROOT", str(tmp_path))
    monkeypatch.setenv("AUTOPILOT_EVAL_CONCURRENCY", str(workers))
    tower = et.EvalTower()
    tower.set_trial_context(42)
    calls = []

    def generate(q, client):
        calls.append(q["id"])
        time.sleep(0.02)
        result = row(q["id"], failure if q["id"] == "0" and calls.count("0") == 1 else None)
        return result

    monkeypatch.setattr(tower, "_eval_question", generate)
    monkeypatch.setattr(
        tower,
        "_generate_question",
        lambda q, c: et._GenOutcome(gen_ended_at_s=time.time(), final_result=generate(q, c)),
    )
    results = tower._eval_batch([{"id": str(i)} for i in range(3)], object(), label="unit")
    assert calls.count("0") == 2
    assert calls.index("0", 1) > calls.index("2")
    assert results[0].retry_count == 1 and results[0].transient_infra_retried
    assert results[0].elapsed_s == pytest.approx(0.04)
    assert results[0].eval_wall_s >= 0.04
    paths = list(tmp_path.rglob("*.jsonl"))
    rows = [json.loads(line) for line in paths[0].read_text().splitlines()]
    question_rows = [r for r in rows if r["row_type"] == "question_result"]
    assert len(question_rows) == 3
    assert results.sidecar_persistence["result_rows_fsync_returned_n"] == 3
    assert next(r for r in question_rows if r["result"]["question_id"] == "0")["result"][
        "transient_infra_retried"
    ]
    details = tower._aggregate(results, tier=1).details
    assert details["transient_infra_retried_n"] == details["transient_infra_recovered_n"] == 1


@pytest.mark.parametrize(
    "result",
    [
        row("x", tokens_generated=12),
        row("x", "client_transport_timeout admission_queue_timeout"),
        row("x", "read_timeout admission_queue_timeout"),
        row("x", "candidate_crash admission_queue_timeout"),
        row("x", "admission_queue_timeout", exogenous_unrecovered=True),
        row("x", "HTTP 400 admission_queue_timeout"),
    ],
)
def test_negative_cases(result):
    assert et._transient_infra_retry_reason(result) is None
    assert result.retry_count == 0


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("limit,expected", [(1, 3), (0, 0)])
def test_cap_and_double_failure(monkeypatch, tmp_path, workers, limit, expected):
    monkeypatch.setenv("AUTOPILOT_EVAL_ARTIFACT_ROOT", str(tmp_path))
    monkeypatch.setenv("AUTOPILOT_EVAL_CONCURRENCY", str(workers))
    monkeypatch.setenv("AUTOPILOT_TRANSIENT_INFRA_MAX_RETRIES", str(limit))
    tower = et.EvalTower()
    calls = Counter()

    def generate(q, client):
        calls[q["id"]] += 1
        return row(q["id"], "admission_queue_timeout")

    monkeypatch.setattr(tower, "_eval_question", generate)
    monkeypatch.setattr(
        tower,
        "_generate_question",
        lambda q, c: et._GenOutcome(gen_ended_at_s=time.time(), final_result=generate(q, c)),
    )
    results = tower._eval_batch([{"id": str(i)} for i in range(5)], object())
    assert sum(c - 1 for c in calls.values()) == expected
    assert sum(r.transient_infra_retried for r in results) == expected
    assert all(r.disposition == et.DISPOSITION_INFRA_FAILED for r in results)
    assert all(r.retry_count == int(r.transient_infra_retried) for r in results)
    details = tower._aggregate(results, tier=1).details
    assert details["transient_infra_recovered_n"] == 0


def test_numeric_latency_does_not_false_match_http_4xx_or_5xx():
    """Elapsed seconds like 400.2s must NOT trip the HTTP 4xx exclusion, and 503s must NOT spoof HTTP 503."""
    q_res = et.QuestionResult(
        question_id="q_num_400",
        suite="s",
        prompt="p",
        expected="a",
        error="admission_queue_timeout: waited 400.2s in queue",
        disposition=et.DISPOSITION_INFRA_FAILED,
        infra_reason="admission_queue_timeout",
    )
    assert et._transient_infra_retry_reason(q_res) == "admission_queue_timeout"

    q_non_http_503 = et.QuestionResult(
        question_id="q_num_503",
        suite="s",
        prompt="p",
        expected="a",
        error="unexpected runtime failure after 503s",
        disposition=et.DISPOSITION_INFRA_FAILED,
        infra_reason="generation_exception",
    )
    assert et._transient_infra_retry_reason(q_non_http_503) is None

    q_real_503 = et.QuestionResult(
        question_id="q_http_503",
        suite="s",
        prompt="p",
        expected="a",
        error="HTTP 503 Service Unavailable",
        disposition=et.DISPOSITION_INFRA_FAILED,
    )
    assert et._transient_infra_retry_reason(q_real_503) == "http_503"
