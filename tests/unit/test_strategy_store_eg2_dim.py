"""StrategyStore embedding_dim resolution (EG2 dim=256 support)."""

import json

import pytest

from orchestration.repl_memory.strategy_store import StrategyStore


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("EPYC_EMBEDDING_TRUNCATE_DIM", raising=False)


def _dim(path, **kw):
    return StrategyStore(path, embedder=object(), create=True, **kw).embedding_dim


def test_explicit_dim_honored(tmp_path, monkeypatch):
    monkeypatch.setenv("EPYC_EMBEDDING_TRUNCATE_DIM", "256")
    assert _dim(tmp_path, embedding_dim=512) == 512


def test_env_truncate_dim(tmp_path, monkeypatch):
    monkeypatch.setenv("EPYC_EMBEDDING_TRUNCATE_DIM", "256")
    assert _dim(tmp_path) == 256


def test_marker_file_dim(tmp_path):
    (tmp_path / "embedding_model.json").write_text(json.dumps({"dim": 256}))
    assert _dim(tmp_path) == 256


def test_default_legacy(tmp_path):
    assert _dim(tmp_path) == 1024
