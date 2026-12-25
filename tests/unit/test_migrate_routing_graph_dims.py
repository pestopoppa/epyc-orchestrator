"""Tests for scripts/migration/migrate_routing_graph_dims.py (REPL-EMB-R4)."""

from __future__ import annotations

import builtins
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from orchestration.repl_memory.routing_graph import BipartiteRoutingGraph
from tests.support.fake_kuzu import install_fake_kuzu

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/migration/migrate_routing_graph_dims.py"
_spec = importlib.util.spec_from_file_location("migrate_routing_graph_dims", _SCRIPT)
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)


@pytest.fixture
def fake_kuzu(monkeypatch):
    return install_fake_kuzu(monkeypatch)


def _make_db(tmp_path: Path, dim: int) -> Path:
    db = tmp_path / "routing_graph"
    db.mkdir()
    (db / "data.bin").write_bytes(b"x" * 10)
    BipartiteRoutingGraph(path=db, embedding_dim=dim).close()
    return db


def _tables(reg, db):
    return dict(reg.dbs[str(db)]["node_tables"])


def _run(capsys, *argv):
    rc = cli.main(list(argv))
    return rc, capsys.readouterr()


def test_dry_run_reports_plan_without_mutation(tmp_path, fake_kuzu, capsys):
    db = _make_db(tmp_path, 1024)
    before = _tables(fake_kuzu, db)
    rc, out = _run(capsys, "--db-path", str(db), "--dry-run", "--json")
    r = json.loads(out.out)
    assert rc == 0 and r["status"] == "mismatch_plan" and r["before_dim"] == 1024
    assert r["dry_run"] is True and r["recreated"] is False and r["backup_path"] is None
    assert r["repopulate_command"]
    assert _tables(fake_kuzu, db) == before
    assert [p.name for p in tmp_path.iterdir()] == ["routing_graph"]


def test_missing_confirm_drop_fails_closed(tmp_path, fake_kuzu, capsys):
    db = _make_db(tmp_path, 1024)
    before = _tables(fake_kuzu, db)
    rc, out = _run(capsys, "--db-path", str(db), "--json")
    assert rc != 0
    assert json.loads(out.out)["recreated"] is False
    assert _tables(fake_kuzu, db) == before
    assert [p.name for p in tmp_path.iterdir()] == ["routing_graph"]


def test_confirm_drop_backs_up_then_migrates(tmp_path, fake_kuzu, capsys):
    db = _make_db(tmp_path, 1024)
    rc, out = _run(capsys, "--db-path", str(db), "--confirm-drop", "--json")
    r = json.loads(out.out)
    assert rc == 0 and r["status"] == "migrated" and r["recreated"] is True
    assert r["before_dim"] == 1024 and r["target_dim"] == 256
    backup = Path(r["backup_path"])
    assert backup.name.startswith("routing_graph.bak-")
    assert (backup / "data.bin").read_bytes() == b"x" * 10
    assert set(_tables(fake_kuzu, db).values()) == {"DOUBLE[256]"}


def test_explicit_backup_dir(tmp_path, fake_kuzu, capsys):
    db = _make_db(tmp_path, 1024)
    dest = tmp_path / "mybak"
    rc, out = _run(capsys, "--db-path", str(db), "--confirm-drop", "--backup-dir", str(dest), "--json")
    assert rc == 0 and json.loads(out.out)["backup_path"] == str(dest) and dest.is_dir()


def test_already_256_is_noop(tmp_path, fake_kuzu, capsys):
    db = _make_db(tmp_path, 256)
    rc, out = _run(capsys, "--db-path", str(db), "--confirm-drop", "--json")
    r = json.loads(out.out)
    assert rc == 0 and r["status"] == "up_to_date" and r["recreated"] is False
    assert r["backup_path"] is None
    assert [p.name for p in tmp_path.iterdir()] == ["routing_graph"]


def test_repopulation_accepts_256_after_migration(tmp_path, fake_kuzu, capsys):
    db = _make_db(tmp_path, 1024)
    assert cli.main(["--db-path", str(db), "--confirm-drop", "--json"]) == 0
    capsys.readouterr()
    g = BipartiteRoutingGraph(path=db, embedding_dim=256)  # no mismatch raised
    try:
        # same call shape as train_graph_router.populate_llm_roles
        g.add_llm_role(
            role_id="frontdoor", description="d", embedding=np.zeros(256),
            port=8080, tps=10.0, tier="HOT", gb=1.0,
        )
        assert g.inspect_embedding_dims() == {"TaskType": 256, "QueryCluster": 256, "LLMRole": 256}
    finally:
        g.close()


def test_missing_kuzu_graceful(tmp_path, monkeypatch, capsys):
    monkeypatch.delitem(sys.modules, "kuzu", raising=False)
    real = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "kuzu":
            raise ImportError("no kuzu")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    rc = cli.main(["--db-path", str(tmp_path / "x"), "--json"])
    assert rc != 0
    assert "kuzu is not installed" in capsys.readouterr().err
