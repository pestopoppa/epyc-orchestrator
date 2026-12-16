"""Wave AV-1: git-HEAD-aware stale-checkpoint protection."""

import json

import pytest

from scripts.autopilot.species import structural_lab as sl

CUR = "c" * 40


@pytest.fixture
def env(tmp_path, monkeypatch):
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    monkeypatch.setattr(sl, "CHECKPOINT_FILES", {"autopilot_state.json": sessions / "autopilot_state.json"})
    monkeypatch.setattr(sl, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(sl, "PROMPTS_DIR", tmp_path / "prompts")
    monkeypatch.setattr(sl, "CLASSIFIER_CONFIG", tmp_path / "classifier.yaml")
    monkeypatch.setattr(sl, "AP22_MEMORY", tmp_path / "memory.md")
    monkeypatch.setattr(sl, "STRATEGY_STORE_DIR", tmp_path / "strategies")
    monkeypatch.setattr(sl, "_current_git_head_sha", lambda: CUR)
    lab = sl.StructuralLab()
    monkeypatch.setattr(lab, "_get_memory_count", lambda: 0)

    def make_cp(sha):
        cp = tmp_path / "cp"
        (cp / "prompts").mkdir(parents=True)
        (cp / "prompts" / "a.md").write_text("old")
        (cp / "classifier_config.yaml").write_text("old")
        (cp / "autopilot_state.json").write_text("cp_state")
        (cp / "memory.md").write_text("cp_mem")
        (cp / sl.STRATEGY_STORE_CHECKPOINT).mkdir()
        (cp / sl.STRATEGY_STORE_CHECKPOINT / "s").write_text("cp_strat")
        meta = {"timestamp": "x"}
        if sha is not None:
            meta["git_head_sha"] = sha
        (cp / "checkpoint_meta.json").write_text(json.dumps(meta))
        (tmp_path / "prompts").mkdir(exist_ok=True)
        (tmp_path / "prompts" / "a.md").write_text("new")
        (tmp_path / "classifier.yaml").write_text("new")
        sessions.joinpath("autopilot_state.json").write_text("live")
        return cp

    return lab, tmp_path, make_cp


def test_checkpoint_state_records_sha(env):
    lab, _, _ = env
    cp = lab.checkpoint_state()
    assert json.loads((cp / "checkpoint_meta.json").read_text())["git_head_sha"] == CUR


@pytest.mark.parametrize("sha", ["a" * 40, "", None])
def test_stale_skips_git_files_but_restores_runtime(env, sha):
    lab, tmp, make_cp = env
    res = lab.restore_checkpoint(make_cp(sha))
    assert res["status"] == "ok"
    assert (tmp / "prompts" / "a.md").read_text() == "new"
    assert (tmp / "classifier.yaml").read_text() == "new"
    assert sorted(res["skipped_git_files"]) == [
        "classifier_config.yaml:skipped_stale_git", "prompts/:skipped_stale_git"]
    assert (tmp / "sessions" / "autopilot_state.json").read_text() == "cp_state"
    assert (tmp / "memory.md").read_text() == "cp_mem"
    assert (tmp / "strategies" / "s").read_text() == "cp_strat"


@pytest.mark.parametrize("mode", ["same", "allow", "nogit"])
def test_restores_git_files(env, monkeypatch, mode):
    lab, tmp, make_cp = env
    kw = {}
    sha = CUR
    if mode == "allow":
        sha, kw = "a" * 40, {"allow_stale_git_files": True}
    if mode == "nogit":
        sha = "a" * 40
        monkeypatch.setattr(sl, "_current_git_head_sha", lambda: "")
    res = lab.restore_checkpoint(make_cp(sha), **kw)
    assert "skipped_git_files" not in res
    assert (tmp / "prompts" / "a.md").read_text() == "old"
    assert (tmp / "classifier.yaml").read_text() == "old"
