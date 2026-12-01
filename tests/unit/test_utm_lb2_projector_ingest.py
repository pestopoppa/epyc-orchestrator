"""UTM-LB2.2: projector event ingest into a private trace DB."""

from __future__ import annotations

import json
import sqlite3

import pytest

from src.trace import cli
from src.trace.ingest_projector import (
    PrivateDbRequired,
    ingest_projector_file,
)
from src.trace.ingest_projector import _LIVE_DB_PATH as DEFAULT_DB_PATH
from src.trace.store import EventSource

L1 = '{"ts": "2026-12-01T00:00:00+00:00", "event": "Projected", "session_id": "s1", "status": "ok", "summary": "hi", "extra": {"b": 1, "a": [1, 2]}}'
L2 = '{"ts_utc": "2026-12-01T00:00:01+00:00", "category": "step", "trial_id": 7}'


def _rows(db):
    conn = sqlite3.connect(str(db))
    try:
        return conn.execute(
            "SELECT source, source_line, category, session_id, trial_id, detail_json "
            "FROM event ORDER BY source_line"
        ).fetchall()
    finally:
        conn.close()


def test_ingest_valid_and_exact_detail_roundtrip(tmp_path):
    f = tmp_path / "proj.jsonl"
    f.write_text(L1 + "\n\n" + L2 + "\n")
    db = tmp_path / "priv.sqlite"
    r = ingest_projector_file(f, db)
    assert (r.ingested, r.deduped, r.skipped) == (2, 0, 0)
    rows = _rows(db)
    assert [x[1] for x in rows] == [1, 3]  # physical line numbers
    assert all(x[0] == EventSource.DEV_HARNESS == "dev_harness" for x in rows)
    assert rows[0][2:5] == ("projected", "s1", None)
    assert rows[1][4] == 7
    assert rows[0][5] == L1
    assert json.loads(rows[0][5])["extra"] == {"b": 1, "a": [1, 2]}


def test_idempotent_and_appended(tmp_path):
    f = tmp_path / "proj.jsonl"
    f.write_text(L1 + "\n")
    db = tmp_path / "p.sqlite"
    assert ingest_projector_file(f, db).ingested == 1
    again = ingest_projector_file(f, db)
    assert (again.ingested, again.deduped) == (0, 1)
    with f.open("a") as fh:
        fh.write(L2 + "\n")
    third = ingest_projector_file(f, db)
    assert (third.ingested, third.deduped) == (1, 1)
    assert len(_rows(db)) == 2


def test_malformed_lines_skipped(tmp_path):
    f = tmp_path / "proj.jsonl"
    f.write_text("{not json\n[1,2]\n" + L1 + '\n"str"\n')
    db = tmp_path / "p.sqlite"
    r = ingest_projector_file(f, db)
    assert (r.ingested, r.deduped, r.skipped) == (1, 0, 3)
    assert _rows(db)[0][1] == 3


@pytest.mark.parametrize("bad", [None, ""])
def test_refuses_missing_db_path(tmp_path, bad):
    f = tmp_path / "proj.jsonl"
    f.write_text(L1 + "\n")
    with pytest.raises(PrivateDbRequired):
        ingest_projector_file(f, bad)


def test_refuses_live_db_path(tmp_path):
    f = tmp_path / "proj.jsonl"
    f.write_text(L1 + "\n")
    with pytest.raises(PrivateDbRequired):
        ingest_projector_file(f, DEFAULT_DB_PATH)
    with pytest.raises(PrivateDbRequired):
        ingest_projector_file(f, DEFAULT_DB_PATH.parent / "other.sqlite")


def test_cli_requires_db_path_and_works(tmp_path, capsys):
    f = tmp_path / "proj.jsonl"
    f.write_text(L1 + "\n")
    with pytest.raises(SystemExit):
        cli.main(["ingest-projector", str(f)])
    db = tmp_path / "p.sqlite"
    assert cli.main(["ingest-projector", "--db-path", str(db), str(f)]) == 0
    assert "ingested=1 deduped=0 skipped=0" in capsys.readouterr().out
    assert cli.main(["ingest-projector", "--db-path", str(DEFAULT_DB_PATH), str(f)]) == 2


def test_missing_file_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest_projector_file(tmp_path / "nope.jsonl", tmp_path / "p.sqlite")
