"""Wave BG-3: rollback fast-check + chunk futility helper."""
from __future__ import annotations

from types import SimpleNamespace

from scripts.autopilot.eval_tower import check_chunk_futility


def _r(qid, correct, **kw):
    return SimpleNamespace(
        qid=qid, question_id=qid, correct=correct, error=kw.get("error"),
        eval_partition=kw.get("part", "core"), suite=kw.get("suite", "math"),
        disposition="scored",
    )


def _chunk(n_b, n_c, n_same):
    rs, base = [], {}
    i = 0
    for _ in range(n_b):
        rs.append(_r(f"q{i}", True))
        base[f"q{i}"] = False
        i += 1
    for _ in range(n_c):
        rs.append(_r(f"q{i}", False))
        base[f"q{i}"] = True
        i += 1
    for _ in range(n_same):
        rs.append(_r(f"q{i}", True))
        base[f"q{i}"] = True
        i += 1
    return rs, base


def test_stops_on_negative_z():
    rs, base = _chunk(2, 20, 100)
    out = check_chunk_futility(rs, base)
    assert out["stop"] and out["z"] < -1.5 and out["n_paired"] == 122


def test_never_stops_on_positive_z():
    rs, base = _chunk(20, 2, 100)
    out = check_chunk_futility(rs, base)
    assert not out["stop"] and out["z"] > 0


def test_min_guards_and_skips():
    rs, base = _chunk(1, 12, 20)
    assert not check_chunk_futility(rs, base)["stop"]  # n_paired < 100
    rs, base = _chunk(0, 5, 120)
    assert not check_chunk_futility(rs, base)["stop"]  # discordant < 10
    rs = [_r("a", False, error="x"), _r("b", False, part="tool_sentinel"), _r("c", False, suite="sentinel_x")]
    out = check_chunk_futility(rs, {"a": True, "b": True, "c": True})
    assert out["n_paired"] == 0 and out["z"] is None


def test_rollback_fast_check_flag(monkeypatch):
    from scripts.autopilot import actions

    src = open(actions.__file__).read()
    assert "AUTOPILOT_ROLLBACK_FAST_CHECK" in src and "eval_t0()" in src


# --- Wave BH.2: chunked-T2 wall + sidecar merge -------------------------------
def _run_chunked_t2(monkeypatch, *, head_correct, degraded_tail=False):
    from scripts.autopilot import eval_tower as et

    monkeypatch.setenv("AUTOPILOT_T2_FUTILITY_LOOK", "100")
    monkeypatch.setenv("AUTOPILOT_T2_CHUNK_FUTILITY", "1")
    monkeypatch.setenv("AUTOPILOT_TOOL_SENTINELS", "0")
    tower = et.EvalTower()
    tower._pool = {
        "math": [
            {"id": f"q{i}", "suite": "math", "tier": 1, "prompt": f"p{i}", "expected": "1"}
            for i in range(400)
        ]
    }
    calls = []

    def fake_batch(self, questions, client, **_kw):  # noqa: ANN001, ARG001
        n = len(calls)
        calls.append(len(questions))
        wall = 100.0 if n == 0 else 300.0
        rows = [
            et.QuestionResult(
                question_id=q["id"], suite="math", prompt=q["prompt"], expected="1",
                correct=head_correct if n == 0 else True, route_used="", tokens_generated=100,
                elapsed_s=1.0, eval_concurrency=2, eval_wall_s=wall,
                eval_partition=q.get("eval_partition", "core"),
            )
            for q in questions
        ]
        st = {"requested_n": len(rows), "result_rows_fsync_returned_n": len(rows),
              "archive_complete": not (n == 1 and degraded_tail),
              "archive_status": "incomplete" if (n == 1 and degraded_tail) else "complete",
              "failure_reasons": [{"operation": "x"}] if (n == 1 and degraded_tail) else []}
        return et._EvalBatchResults(rows, sidecar_persistence=st)

    monkeypatch.setattr(et.EvalTower, "_eval_batch", fake_batch)
    ids = [f"q{i}" for i in range(400)]
    base = {i: True for i in ids}
    return tower.eval_t2(n=200, seed=1, baseline_outcomes=base), calls


def test_chunked_t2_continue_sums_wall_and_merges_sidecar(monkeypatch):
    res, calls = _run_chunked_t2(monkeypatch, head_correct=True, degraded_tail=True)
    assert len(calls) == 2
    meta = res.details["t2_futility_check"]
    assert (meta["head_wall_s"], meta["tail_wall_s"], meta["combined_wall_s"]) == (100.0, 300.0, 400.0)
    assert res.eval_wall_s == 400.0
    d = res.details
    assert d["task_rate_qph"] == 200 / (400.0 / 3600.0)
    assert d["goodput_qph"] == 200 / (400.0 / 3600.0)
    assert d["aggregate_tps"] == 200 * 100 / 400.0
    side = res.details["question_sidecar_persistence"]
    assert side["requested_n"] == 200
    assert side["result_rows_fsync_returned_n"] == 200
    assert side["archive_complete"] is False
    assert side["archive_status"] == "incomplete"
    assert side["chunks"] == 2
    assert len(side["failure_reasons"]) == 1


def test_chunked_t2_early_stop_wall_is_head(monkeypatch):
    res, calls = _run_chunked_t2(monkeypatch, head_correct=False)
    assert len(calls) == 1
    assert res.details["t2_futility_check"]["head_wall_s"] == 100.0
    assert res.eval_wall_s == 100.0


def test_merge_sidecar_missing_chunk_fails_closed():
    from scripts.autopilot import eval_tower as et

    merged = et._merge_question_sidecar_statuses(
        [{"archive_complete": True, "archive_status": "complete", "requested_n": 100}, None]
    )
    assert merged is not None
    assert merged["archive_complete"] is False
    assert merged["archive_status"] == "incomplete"
    assert merged["chunks"] == 2
