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
