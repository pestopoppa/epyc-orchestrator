"""Rollback must leave restored tracked files committed (#2063 -> #2067 -> #2075)."""

import json
import subprocess

import pytest

from scripts.autopilot.species import structural_lab as sl

FM = "orchestration/prompts/frontdoor.md"


def g(root, *a):
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                          capture_output=True, text=True, check=True).stdout


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "orchestration/prompts").mkdir(parents=True)
    (root / FM).write_text("human\n")
    (root / "other.txt").write_text("o\n")
    g(root, "init", "-q")
    g(root, "add", "-A")
    g(root, "commit", "-qm", "human base")
    base = g(root, "rev-parse", "HEAD").strip()
    monkeypatch.setattr(sl, "ORCH_ROOT", root)
    monkeypatch.setattr(sl, "PROMPTS_DIR", root / "orchestration/prompts")
    monkeypatch.setattr(sl, "CLASSIFIER_CONFIG", root / "orchestration/classifier_config.yaml")
    monkeypatch.setattr(sl, "CHECKPOINT_FILES", {})
    monkeypatch.setattr(sl, "AP22_MEMORY", tmp_path / "mem.md")
    monkeypatch.setattr(sl, "STRATEGY_STORE_DIR", tmp_path / "strat")
    monkeypatch.setattr(sl, "_current_git_head_sha", lambda: g(root, "rev-parse", "HEAD").strip())
    cp = tmp_path / "cp"
    (cp / "prompts").mkdir(parents=True)
    (cp / "prompts/frontdoor.md").write_text("human\n")
    (cp / "checkpoint_meta.json").write_text(json.dumps({"git_head_sha": base}))
    (root / FM).write_text("mutated\n")
    g(root, "commit", "-qam", "autopilot: targeted_fix frontdoor")
    return sl.StructuralLab(), root, cp, base


def test_rollback_reconciles(repo):
    lab, root, cp, base = repo
    (root / "other.txt").write_text("dirty\n")
    res = lab.restore_checkpoint(cp)
    assert res["git_reconciled"] == [FM]
    assert g(root, "status", "--porcelain", "--", FM) == ""
    assert g(root, "log", "-1", "--format=%s").startswith("autopilot: rollback")
    assert (root / FM).read_text() == "human\n"
    assert g(root, "status", "--porcelain").strip() == "M other.txt"
    assert sl._inspect_leading_autopilot_commits(root)[0] == base


def test_staged_unrelated_untouched(repo):
    lab, root, cp, _ = repo
    (root / "other.txt").write_text("staged\n")
    g(root, "add", "other.txt")
    lab.restore_checkpoint(cp)
    assert g(root, "status", "--porcelain").strip() == "M  other.txt"
    assert "other.txt" not in g(root, "show", "--name-only", "--format=", "HEAD")


def test_stale_branch_reverts_and_reconciles(repo):
    lab, root, cp, _ = repo
    (cp / "checkpoint_meta.json").write_text(json.dumps({"git_head_sha": "f" * 40}))
    res = lab.restore_checkpoint(cp)
    assert res["git_reconciled"] == [FM]
    assert g(root, "status", "--porcelain").strip() == ""
    assert (root / FM).read_text() == "human\n"


def test_non_git(tmp_path, repo, monkeypatch):
    lab, root, cp, _ = repo
    monkeypatch.setattr(sl, "_current_git_head_sha", lambda: "")
    res = lab.restore_checkpoint(cp)
    assert res["status"] == "ok" and "git_reconciled" not in res
