"""Checkpoint restore protects embedding provenance and strategy symlinks."""

import json
import sys

import pytest

from scripts.autopilot.species import structural_lab as sl


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    files = {
        name: sessions / name
        for name in ("episodic.db", "embeddings.faiss", "id_map.npy", "embedding_model.json")
    }
    monkeypatch.setattr(sl, "CHECKPOINT_FILES", files)
    monkeypatch.setattr(sl, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(sl, "PROMPTS_DIR", tmp_path / "prompts")
    monkeypatch.setattr(sl, "CLASSIFIER_CONFIG", tmp_path / "classifier.yaml")
    monkeypatch.setattr(sl, "AP22_MEMORY", tmp_path / "memory.md")
    monkeypatch.setattr(sl, "STRATEGY_STORE_DIR", tmp_path / "strategies")
    lab = sl.StructuralLab()
    monkeypatch.setattr(lab, "_get_memory_count", lambda: 0)
    return lab, sessions


def test_restore_reports_dangling_production_best_target(isolated):
    lab, _ = isolated
    sl.CHECKPOINT_DIR.mkdir()
    (sl.CHECKPOINT_DIR / "production_best").symlink_to("missing-checkpoint")

    assert lab.restore_checkpoint() == {
        "status": "error",
        "error": "No production_best checkpoint (dangling symlink -> missing-checkpoint)",
    }


@pytest.mark.parametrize("marker", ['{"dim": 1024}', None, "{invalid"])
def test_incompatible_restore_leaves_all_files_untouched(isolated, tmp_path, monkeypatch, marker):
    lab, sessions = isolated
    (sessions / "embedding_model.json").write_text('{"dim": 256}')
    for name in ("episodic.db", "embeddings.faiss", "id_map.npy"):
        (sessions / name).write_text("live")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for name in ("episodic.db", "embeddings.faiss", "id_map.npy"):
        (checkpoint / name).write_text("old")
    if marker is not None:
        (checkpoint / "embedding_model.json").write_text(marker)
    monkeypatch.setitem(sys.modules, "faiss", None)
    (tmp_path / "memory.md").write_text("preserve")
    before = {p.name: p.read_bytes() for p in sessions.iterdir()}

    result = lab.restore_checkpoint(checkpoint)

    assert result["status"] == "error"
    assert "dimension" in result["error"].lower()
    assert {p.name: p.read_bytes() for p in sessions.iterdir()} == before
    assert (tmp_path / "memory.md").read_text() == "preserve"


def test_restore_preserves_strategy_symlink(isolated, tmp_path):
    lab, _ = isolated
    target = tmp_path / "canonical"
    target.mkdir()
    (target / "stale").write_text("old")
    (tmp_path / "strategies").symlink_to(target, target_is_directory=True)
    checkpoint = tmp_path / "checkpoint"
    (checkpoint / "strategy_store").mkdir(parents=True)
    (checkpoint / "strategy_store" / "new").write_text("updated")

    assert lab.restore_checkpoint(checkpoint)["status"] == "ok"
    assert (tmp_path / "strategies").is_symlink()
    assert sorted(p.name for p in target.iterdir()) == ["new"]
    assert (target / "new").read_text() == "updated"


def test_checkpoint_copies_embedding_marker(isolated):
    lab, sessions = isolated
    marker = {"embedding_dim": 256}
    (sessions / "embedding_model.json").write_text(json.dumps(marker))
    checkpoint = lab.checkpoint_state()
    assert json.loads((checkpoint / "embedding_model.json").read_text()) == marker


def test_matching_embedding_dimension_restores(isolated, tmp_path):
    lab, sessions = isolated
    (sessions / "embedding_model.json").write_text('{"dim": 256}')
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "embedding_model.json").write_text('{"embedding_dim": 256}')
    (checkpoint / "episodic.db").write_text("restored")
    assert lab.restore_checkpoint(checkpoint)["status"] == "ok"
    assert (sessions / "episodic.db").read_text() == "restored"
