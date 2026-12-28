"""StrategyStore embedding_dim resolution (EG2 dim=256 support)."""

import json

import numpy as np
import pytest

from orchestration.repl_memory.embedder import TaskEmbedder
from orchestration.repl_memory.strategy_store import StrategyStore
from scripts.autopilot import seed_operator_strategies as seeds
from src.embedding_dims import StoreDimensionMismatch


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("EPYC_EMBEDDING_TRUNCATE_DIM", raising=False)


def _dim(path, **kw):
    store = StrategyStore(path, embedder=object(), create=True, **kw)
    try:
        return store.embedding_dim
    finally:
        store.close()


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


@pytest.fixture
def migrated_store(tmp_path):
    (tmp_path / "embedding_model.json").write_text(json.dumps({"dim": 256}))
    store = StrategyStore(tmp_path, embedder=object(), create=True)
    store.close()
    return tmp_path


@pytest.mark.parametrize("env_dim", [None, "256"])
def test_seed_existing_eg2_store(migrated_store, monkeypatch, env_dim):
    if env_dim is not None:
        monkeypatch.setenv("EPYC_EMBEDDING_TRUNCATE_DIM", env_dim)

    def embed_text(self, text, *, side):
        assert side == "document"
        assert self.config.truncate_dim == 256
        dim = self.config.embedding_dim
        return np.full(dim, 1 / np.sqrt(dim), dtype=np.float32)

    monkeypatch.setattr(TaskEmbedder, "embed_text", embed_text)
    monkeypatch.setattr(seeds, "_agent_log", lambda *_args: None)
    rows = seeds.load_seed_rows(seeds.SCRIPT_DIR / "operator_seed_strategies.yaml")
    report = seeds.seed_rows(
        rows=rows[:1],
        strategy_path=migrated_store,
        source_trial_id=1,
        campaign="eg2-regression",
        apply=True,
    )
    assert report["inserted_ids"] == [rows[0].entry_id]

    store = StrategyStore(migrated_store, create=False)
    try:
        assert store.embedding_dim == 256
        assert store.count() == 1
    finally:
        store.close()


@pytest.mark.parametrize("env_dim", [None, "256"])
def test_explicit_mismatch_rejected(migrated_store, monkeypatch, env_dim):
    if env_dim is not None:
        monkeypatch.setenv("EPYC_EMBEDDING_TRUNCATE_DIM", env_dim)

    with pytest.raises(StoreDimensionMismatch, match=r"dim=256.*dim=1024"):
        StrategyStore(migrated_store, embedding_dim=1024, embedder=object(), create=False)
