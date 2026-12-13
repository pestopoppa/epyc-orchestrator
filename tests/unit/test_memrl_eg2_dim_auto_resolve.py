"""Stores auto-resolve embedding dim: explicit > embedding_model.json > env > 1024."""
import json

import pytest

from orchestration.repl_memory.episodic_store import EpisodicStore
from orchestration.repl_memory.skill_bank import SkillBank
from orchestration.repl_memory.strategy_store import StrategyStore
from src.embedding_dims import resolve_store_embedding_dim
from src.session.sqlite_store import SQLiteSessionStore


def _mark(d, dim=256):
    d.mkdir(parents=True, exist_ok=True)
    (d / "embedding_model.json").write_text(json.dumps({"dim": dim}))


def _make(kind, d, **kw):
    if kind == "episodic":
        return EpisodicStore(db_path=d, use_faiss=True, **kw)
    if kind == "skill":
        return SkillBank(db_path=d / "skills.db", faiss_path=d, **kw)
    if kind == "session":
        return SQLiteSessionStore(db_path=d / "s.db", embeddings_path=d / "e.npy", **kw)
    return StrategyStore(path=d, create=True, embedder=object(), **kw)


KINDS = ["episodic", "skill", "session", "strategy"]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("EPYC_EMBEDDING_TRUNCATE_DIM", raising=False)


@pytest.mark.parametrize("kind", KINDS)
def test_marker(kind, tmp_path):
    _mark(tmp_path)
    assert _make(kind, tmp_path).embedding_dim == 256


@pytest.mark.parametrize("kind", KINDS)
def test_env(kind, tmp_path, monkeypatch):
    monkeypatch.setenv("EPYC_EMBEDDING_TRUNCATE_DIM", "256")
    assert _make(kind, tmp_path).embedding_dim == 256


@pytest.mark.parametrize("kind", KINDS)
def test_default_1024(kind, tmp_path):
    assert _make(kind, tmp_path).embedding_dim == 1024


@pytest.mark.parametrize("kind", ["skill", "session", "strategy"])
def test_explicit_preserved(kind, tmp_path):
    assert _make(kind, tmp_path, embedding_dim=512).embedding_dim == 512


def test_helper_edges(tmp_path):
    assert resolve_store_embedding_dim(None) == 1024
    assert resolve_store_embedding_dim(tmp_path, 7) == 7
    (tmp_path / "embedding_model.json").write_text('{"dim": true}')
    assert resolve_store_embedding_dim(tmp_path) == 1024


def test_memrl_service_inits_cleanly(tmp_path, monkeypatch):
    _mark(tmp_path)
    store = EpisodicStore(db_path=tmp_path, use_faiss=True)
    bank = SkillBank(db_path=tmp_path / "skills.db", faiss_path=tmp_path)
    assert store.embedding_dim == bank.embedding_dim == 256
    import src.api.services.memrl as m
    import inspect
    src = inspect.getsource(m)
    assert "LEGACY_EMBEDDING_DIM" not in src
