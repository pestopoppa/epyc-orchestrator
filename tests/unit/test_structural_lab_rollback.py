"""Rollback must not trap dominated autopilot prompt commits."""

import json
import subprocess

import pytest

from scripts.autopilot.species import structural_lab as sl


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def _commit(repo, msg, files):
    for rel, text in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def env(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    monkeypatch.setattr(sl, "ORCH_ROOT", repo)
    monkeypatch.setattr(sl, "CHECKPOINT_FILES", {})
    monkeypatch.setattr(sl, "CHECKPOINT_DIR", tmp_path / "cps")
    monkeypatch.setattr(sl, "PROMPTS_DIR", repo / "orchestration" / "prompts")
    monkeypatch.setattr(sl, "CLASSIFIER_CONFIG", repo / "orchestration" / "classifier_config.yaml")
    monkeypatch.setattr(sl, "AP22_MEMORY", tmp_path / "mem.md")
    monkeypatch.setattr(sl, "STRATEGY_STORE_DIR", tmp_path / "strat")
    lab = sl.StructuralLab()
    monkeypatch.setattr(lab, "_get_memory_count", lambda: 0)
    return lab, repo, tmp_path


def _checkpoint(tmp, sha):
    cp = tmp / "cp"
    (cp / "prompts").mkdir(parents=True)
    (cp / "prompts" / "frontdoor.md").write_text("CP frontdoor")
    (cp / "prompts" / "other.md").write_text("CP other")
    if sha is not None:
        (cp / "checkpoint_meta.json").write_text(json.dumps({"git_head_sha": sha}))
    return cp


P = "orchestration/prompts/"


def test_stale_human_commit_stays_protected(env):
    lab, repo, tmp = env
    base = _commit(repo, "human: init", {P + "frontdoor.md": "base"})
    _commit(repo, "human: edit", {P + "frontdoor.md": "human edit"})
    res = lab.restore_checkpoint(_checkpoint(tmp, base))
    assert "prompts/:skipped_stale_git" in str(res)
    assert (repo / P / "frontdoor.md").read_text() == "human edit"


def test_case_a_checkpoint_at_human_base_restores(env):
    lab, repo, tmp = env
    base = _commit(repo, "human: init", {P + "frontdoor.md": "base", P + "other.md": "o"})
    _commit(repo, "autopilot: compress on frontdoor.md", {P + "frontdoor.md": "mutated"})
    lab.restore_checkpoint(_checkpoint(tmp, base))
    assert (repo / P / "frontdoor.md").read_text() == "CP frontdoor"


@pytest.mark.parametrize("legacy", [True, False])
def test_case_b_reverts_only_touched(env, legacy):
    lab, repo, tmp = env
    old = _commit(repo, "human: init", {P + "frontdoor.md": "base", P + "other.md": "o"})
    _commit(repo, "human: edit other", {P + "other.md": "human other"})
    _commit(repo, "autopilot: compress on frontdoor.md", {P + "frontdoor.md": "mutated"})
    lab.restore_checkpoint(_checkpoint(tmp, None if legacy else old))
    assert (repo / P / "frontdoor.md").read_text() == "base"
    assert (repo / P / "other.md").read_text() == "human other"


def test_non_prompt_autopilot_commit_not_prompt_only(env):
    _, repo, _ = env
    base = _commit(repo, "human: init", {P + "frontdoor.md": "base"})
    _commit(repo, "autopilot: tweak", {"src/foo.py": "x = 1"})
    head = _git(repo, "rev-parse", "HEAD")
    assert sl._inspect_leading_autopilot_commits(repo) == (head, set())
    _commit(repo, "autopilot: compress on frontdoor.md", {P + "frontdoor.md": "m"})
    got_base, touched = sl._inspect_leading_autopilot_commits(repo)
    assert touched == {P + "frontdoor.md"}
    assert got_base == head != base
