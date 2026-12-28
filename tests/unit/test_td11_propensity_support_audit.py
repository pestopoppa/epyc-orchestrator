"""Deterministic tests for the TD-11 propensity/support audit."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "analysis"))
import td11_propensity_support_audit as m  # noqa: E402


def _rows(spec):
    out = []
    for a, succ, fail, ctx in spec:
        out += [(a, 1.0, ctx)] * succ + [(a, 0.0, ctx)] * fail
    return out


def test_saturated_vs_mixed():
    sat = m.audit(_rows([("a", 40, 0, "c1"), ("b", 40, 0, "c2")]))
    mix = m.audit(_rows([("a", 20, 20, "c1"), ("b", 20, 20, "c1")]))
    assert sat["saturation"]["saturated_fraction"] == 1.0
    assert sat["eligible_actions"] == []
    assert mix["saturation"]["saturated_fraction"] == 0.0
    assert mix["eligible_actions"] == ["a", "b"]


def test_support_masking():
    r = m.audit(_rows([("big", 50, 50, "c"), ("tiny", 2, 1, "c")]), min_support=30)
    assert r["actions"]["tiny"]["mask_reasons"] == ["insufficient_support", "propensity_below_epsilon"] or "insufficient_support" in r["actions"]["tiny"]["mask_reasons"]
    assert "tiny" in r["propensity"]["positivity_violations"]
    assert r["eligible_actions"] == ["big"]


def test_ess():
    assert m.ess([1, 1, 1, 1]) == 4.0
    assert m.ess([]) == 0.0
    assert m.ess([1, 3]) == pytest.approx(16 / 10)


def test_read_only_db(tmp_path):
    db = tmp_path / "e.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE memories(action TEXT, action_type TEXT, outcome TEXT, context TEXT)")
    con.executemany("INSERT INTO memories VALUES(?,?,?,?)", [("a", "routing", "success", "x"), ("a", "routing", "failure", "x"), ("z", "other", "success", "x")])
    con.commit()
    con.close()
    before = db.read_bytes()
    assert len(m.load_rows(db)) == 2
    assert db.read_bytes() == before
    with pytest.raises(sqlite3.OperationalError):
        sqlite3.connect(f"file:{db}?mode=ro", uri=True).execute("DELETE FROM memories")


def test_receipt_schema(tmp_path):
    db = tmp_path / "e.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE memories(action TEXT, action_type TEXT, outcome TEXT, context TEXT)")
    con.executemany("INSERT INTO memories VALUES(?,'routing',?,?)", [("a", "success" if i % 3 else "failure", f"c{i % 4}") for i in range(90)])
    con.commit()
    con.close()
    out = tmp_path / "r.json"
    assert m.main(["--db", str(db), "--out", str(out)]) == 0
    text = out.read_text()
    rec = json.loads(text)
    for k in ("schema", "n_rows", "saturation", "propensity", "eligible_actions", "masked_actions", "actions"):
        assert k in rec
    assert rec["schema"] == m.SCHEMA
    assert not re.search(r"\d{12,19}", text)
    assert not re.search(r"\d\.\d{7,}", text)
