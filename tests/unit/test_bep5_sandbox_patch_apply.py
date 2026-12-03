"""Unit tests for BEP-5 sandbox-before-disk apply with granular accept/reject."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from src.autopilot_core import sandbox_patch_apply as spa
from src.autopilot_core.sandbox_patch_apply import (
    Decision,
    FileChange,
    PatchApplyError,
    ScopeViolationError,
    StalePatchError,
    VerificationResult,
    default_file_verifier,
    sha256_bytes,
    stage_patch,
)

SCOPE = ["pkg/*.py", "pkg/*.json", "docs/*.md"]


def _h(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "docs").mkdir()
    (root / ".git").mkdir()
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (root / "pkg" / "a.py").write_text("x = 1\ny = 2\nz = 3\nw = 4\nv = 5\n")
    (root / "pkg" / "b.py").write_text("from pkg.a import x\n")
    (root / "pkg" / "cfg.json").write_text('{"k": 1}\n')
    (root / "docs" / "notes.md").write_text("hello\n")
    (root / "outside.py").write_text("SECRET = 1\n")
    return root


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _chg(repo: Path, rel: str, new: str | None) -> FileChange:
    p = repo / rel
    return FileChange(rel, new, _h(p) if p.exists() else None)


# ---------------------------------------------------------------- staging / sandbox


def test_stage_does_not_touch_disk_and_sandbox_is_copy(repo: Path) -> None:
    before = _snapshot(repo)
    with stage_patch(repo, [_chg(repo, "pkg/a.py", "x = 10\ny = 2\nz = 3\nw = 4\nv = 5\n")], SCOPE) as sp:
        assert sp.sandbox_root.is_dir()
        assert (sp.sandbox_root / "pkg" / "a.py").read_text() == (repo / "pkg/a.py").read_text()
        assert not (sp.sandbox_root / ".git").exists()
        sp.accept_all()
        sp.materialize()
        assert (sp.sandbox_root / "pkg" / "a.py").read_text().startswith("x = 10")
        assert _snapshot(repo) == before
        sandbox = sp.sandbox_root
    assert not sandbox.exists()


def test_diff_is_reviewable(repo: Path) -> None:
    with stage_patch(repo, [_chg(repo, "pkg/a.py", "x = 10\ny = 2\nz = 3\nw = 4\nv = 5\n")], SCOPE) as sp:
        d = sp.diff()
        assert "--- a/pkg/a.py" in d and "+++ b/pkg/a.py" in d
        assert "-x = 1\n" in d and "+x = 10\n" in d
        assert sp.diff(resolved=True) == ""  # nothing accepted yet
        assert "@@ pkg/a.py#0 replace" in sp.hunks()[0].render()


def test_creation_and_deletion_diffs(repo: Path) -> None:
    with stage_patch(
        repo,
        [_chg(repo, "pkg/new.py", "n = 1\n"), _chg(repo, "docs/notes.md", None)],
        SCOPE,
    ) as sp:
        d = sp.diff()
        assert "--- /dev/null" in d and "+++ /dev/null" in d


def test_empty_changes_and_empty_scope_rejected(repo: Path) -> None:
    with pytest.raises(PatchApplyError):
        stage_patch(repo, [], SCOPE)
    with pytest.raises(ScopeViolationError):
        stage_patch(repo, [_chg(repo, "pkg/a.py", "x=1\n")], [])


def test_missing_repo_root(tmp_path: Path) -> None:
    with pytest.raises(PatchApplyError):
        stage_patch(tmp_path / "nope", [FileChange("a.py", "", None)], ["*"])


# ---------------------------------------------------------------- scope enforcement


@pytest.mark.parametrize(
    "path",
    ["outside.py", "/etc/passwd", "../evil.py", "pkg/../outside.py", ".git/HEAD", "", "pkg/a.txt", "C:/x.py"],
)
def test_scope_violations(repo: Path, path: str) -> None:
    with pytest.raises(ScopeViolationError):
        stage_patch(repo, [FileChange(path, "x\n", None)], SCOPE + ["*"] if path == ".git/HEAD" else SCOPE)


def test_git_forbidden_even_with_wildcard_scope(repo: Path) -> None:
    with pytest.raises(ScopeViolationError):
        stage_patch(repo, [FileChange(".git/config", "x\n", None)], ["*", ".git/*"])


def test_symlink_escape_rejected(repo: Path, tmp_path: Path) -> None:
    ext = tmp_path / "external"
    ext.mkdir()
    (ext / "t.py").write_text("a = 1\n")
    (repo / "pkg" / "link").symlink_to(ext)
    with pytest.raises(ScopeViolationError):
        stage_patch(repo, [FileChange("pkg/link/t.py", "a = 2\n", _h(ext / "t.py"))], ["pkg/*"])
    assert (ext / "t.py").read_text() == "a = 1\n"


def test_dot_segments_normalized(repo: Path) -> None:
    with stage_patch(repo, [FileChange("./pkg/./a.py", "q = 1\n", _h(repo / "pkg/a.py"))], SCOPE) as sp:
        assert sp.paths == ["pkg/a.py"]


def test_duplicate_change_rejected(repo: Path) -> None:
    c = _chg(repo, "pkg/a.py", "q = 1\n")
    with pytest.raises(PatchApplyError, match="duplicate"):
        stage_patch(repo, [c, FileChange("./pkg/a.py", "r = 1\n", c.base_sha256)], SCOPE)


def test_directory_target_rejected(repo: Path) -> None:
    (repo / "pkg" / "d.py").mkdir()
    with pytest.raises(ScopeViolationError):
        stage_patch(repo, [FileChange("pkg/d.py", "x\n", "0" * 64)], SCOPE)


# ---------------------------------------------------------------- base-hash preconditions


def test_stale_base_rejected_at_stage(repo: Path) -> None:
    with pytest.raises(StalePatchError):
        stage_patch(repo, [FileChange("pkg/a.py", "x\n", "0" * 64)], SCOPE)


def test_creation_over_existing_rejected(repo: Path) -> None:
    with pytest.raises(StalePatchError):
        stage_patch(repo, [FileChange("pkg/a.py", "x\n", None)], SCOPE)


def test_expected_base_but_missing(repo: Path) -> None:
    with pytest.raises(StalePatchError):
        stage_patch(repo, [FileChange("pkg/zz.py", "x\n", "0" * 64)], SCOPE)


def test_delete_nonexistent_rejected(repo: Path) -> None:
    with pytest.raises(PatchApplyError):
        stage_patch(repo, [FileChange("pkg/zz.py", None, None)], SCOPE)


def test_non_utf8_rejected(repo: Path) -> None:
    (repo / "pkg" / "bin.py").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(PatchApplyError, match="UTF-8"):
        stage_patch(repo, [_chg(repo, "pkg/bin.py", "x\n")], SCOPE)


def test_toctou_stale_at_commit_no_write(repo: Path) -> None:
    with stage_patch(repo, [_chg(repo, "pkg/a.py", "x = 99\n")], SCOPE) as sp:
        sp.accept_all()
        (repo / "pkg" / "a.py").write_text("concurrent = 1\n")
        rep = sp.commit()
    assert not rep.committed
    assert "stale" in rep.error
    assert (repo / "pkg" / "a.py").read_text() == "concurrent = 1\n"


# ---------------------------------------------------------------- granular decisions


def test_undecided_is_rejected(repo: Path) -> None:
    before = _snapshot(repo)
    with stage_patch(repo, [_chg(repo, "pkg/a.py", "x = 10\n")], SCOPE) as sp:
        rep = sp.commit()
    assert not rep.committed and rep.error == "no accepted changes"
    assert "undecided" in rep.rejected["pkg/a.py"]
    assert _snapshot(repo) == before


def test_per_file_accept_reject(repo: Path) -> None:
    changes = [
        _chg(repo, "pkg/a.py", "x = 10\ny = 2\nz = 3\nw = 4\nv = 5\n"),
        _chg(repo, "docs/notes.md", "changed\n"),
    ]
    with stage_patch(repo, changes, SCOPE) as sp:
        sp.accept_file("pkg/a.py")
        sp.reject_file("docs/notes.md", "not wanted")
        rep = sp.commit()
    assert rep.committed and rep.written == ["pkg/a.py"]
    assert rep.rejected == {"docs/notes.md": "not wanted"}
    assert (repo / "pkg/a.py").read_text().startswith("x = 10\n")
    assert (repo / "docs/notes.md").read_text() == "hello\n"


def test_per_hunk_accept_reject(repo: Path) -> None:
    new = "x = 10\ny = 2\nz = 3\nw = 40\nv = 5\nu = 6\n"
    with stage_patch(repo, [_chg(repo, "pkg/a.py", new)], SCOPE) as sp:
        hs = sp.hunks("pkg/a.py")
        assert [h.tag for h in hs] == ["replace", "replace", "insert"]
        sp.accept_hunk(hs[0].hunk_id)
        sp.reject_hunk(hs[1].hunk_id)
        sp.accept_hunk(hs[2].hunk_id)
        assert sp.decisions()["pkg/a.py"] is Decision.ACCEPTED
        assert "+x = 10" in sp.diff(resolved=True) and "w = 40" not in sp.diff(resolved=True)
        rep = sp.commit()
    assert rep.committed
    assert (repo / "pkg/a.py").read_text() == "x = 10\ny = 2\nz = 3\nw = 4\nv = 5\nu = 6\n"


def test_pending_hunk_in_accepted_file_stays_base(repo: Path) -> None:
    new = "x = 10\ny = 2\nz = 3\nw = 40\nv = 5\n"
    with stage_patch(repo, [_chg(repo, "pkg/a.py", new)], SCOPE) as sp:
        sp.accept_hunk("pkg/a.py#1")
        rep = sp.commit()
    assert rep.committed
    assert (repo / "pkg/a.py").read_text() == "x = 1\ny = 2\nz = 3\nw = 40\nv = 5\n"


def test_all_hunks_rejected_marks_file_rejected(repo: Path) -> None:
    with stage_patch(repo, [_chg(repo, "pkg/a.py", "x = 10\ny = 2\nz = 3\nw = 4\nv = 5\n")], SCOPE) as sp:
        sp.reject_hunk("pkg/a.py#0")
        assert sp.decisions()["pkg/a.py"] is Decision.REJECTED
        assert not sp.commit().committed


def test_hunk_on_creation_and_unknown_hunk(repo: Path) -> None:
    with stage_patch(repo, [_chg(repo, "pkg/new.py", "n = 1\n"), _chg(repo, "pkg/a.py", "q = 1\n")], SCOPE) as sp:
        with pytest.raises(PatchApplyError, match="creation"):
            sp.accept_hunk("pkg/new.py#0")
        with pytest.raises(KeyError):
            sp.accept_hunk("pkg/a.py#99")
        with pytest.raises(KeyError):
            sp.accept_file("pkg/zzz.py")


def test_create_and_delete_commit(repo: Path) -> None:
    changes = [_chg(repo, "pkg/new.py", "n = 1\n"), _chg(repo, "docs/notes.md", None)]
    with stage_patch(repo, changes, SCOPE) as sp:
        sp.accept_all()
        rep = sp.commit()
    assert rep.committed and rep.written == ["pkg/new.py"] and rep.deleted == ["docs/notes.md"]
    assert (repo / "pkg/new.py").read_text() == "n = 1\n"
    assert not (repo / "docs/notes.md").exists()


def test_create_in_new_subdir(repo: Path) -> None:
    with stage_patch(repo, [FileChange("pkg/sub/m.py", "m = 1\n", None)], ["pkg/**"]) as sp:
        sp.accept_all()
        assert sp.commit().committed
    assert (repo / "pkg/sub/m.py").read_text() == "m = 1\n"


def test_no_mutation_after_commit(repo: Path) -> None:
    with stage_patch(repo, [_chg(repo, "pkg/a.py", "q = 1\n")], SCOPE) as sp:
        sp.accept_all()
        assert sp.commit().committed
        with pytest.raises(PatchApplyError, match="already committed"):
            sp.reject_file("pkg/a.py")
        with pytest.raises(PatchApplyError):
            sp.commit()


def test_file_mode_preserved(repo: Path) -> None:
    p = repo / "pkg/a.py"
    os.chmod(p, 0o750)
    with stage_patch(repo, [_chg(repo, "pkg/a.py", "q = 1\n")], SCOPE) as sp:
        sp.accept_all()
        assert sp.commit().committed
    assert stat.S_IMODE(p.stat().st_mode) == 0o750


# ---------------------------------------------------------------- verification


def test_default_file_verifier() -> None:
    assert default_file_verifier("a.py", "x = 1\n").ok
    assert not default_file_verifier("a.py", "def (:\n").ok
    assert not default_file_verifier("c.json", "{bad").ok
    assert default_file_verifier("n.md", "{bad").ok


def test_per_file_failure_rejects_only_that_file(repo: Path) -> None:
    changes = [_chg(repo, "pkg/a.py", "def broken(:\n"), _chg(repo, "pkg/cfg.json", '{"k": 2}\n')]
    with stage_patch(repo, changes, SCOPE) as sp:
        sp.accept_all()
        rep = sp.commit()
    assert rep.committed and rep.written == ["pkg/cfg.json"]
    assert "per-file verify failed" in rep.rejected["pkg/a.py"]
    assert not rep.file_verification["pkg/a.py"].ok
    assert (repo / "pkg/a.py").read_text().startswith("x = 1")


def test_per_file_failure_fail_fast_aborts_all(repo: Path) -> None:
    before = _snapshot(repo)
    changes = [_chg(repo, "pkg/a.py", "def broken(:\n"), _chg(repo, "pkg/cfg.json", '{"k": 2}\n')]
    with stage_patch(repo, changes, SCOPE) as sp:
        sp.accept_all()
        rep = sp.commit(fail_fast=True)
    assert not rep.committed and "per-file verification failed" in rep.error
    assert _snapshot(repo) == before


def test_whole_repo_verification_catches_cross_file_error(repo: Path) -> None:
    """Each file passes in isolation, but the combination breaks an import."""
    before = _snapshot(repo)

    def import_check(root: Path) -> VerificationResult:
        a = (root / "pkg/a.py").read_text()
        b = (root / "pkg/b.py").read_text()
        names = {ln.split("=")[0].strip() for ln in a.splitlines() if "=" in ln}
        needed = b.split("import", 1)[1].strip()
        return VerificationResult(needed in names, f"b.py needs {needed}")

    with stage_patch(repo, [_chg(repo, "pkg/a.py", "renamed = 1\n")], SCOPE) as sp:
        sp.accept_all()
        rep = sp.commit(repo_verifier=import_check)
    assert rep.file_verification["pkg/a.py"].ok
    assert not rep.committed and "whole-repo verification failed" in rep.error
    assert _snapshot(repo) == before


def test_whole_repo_runs_on_final_accepted_set(repo: Path) -> None:
    seen: list[str] = []

    def rv(root: Path) -> VerificationResult:
        seen.append((root / "pkg/a.py").read_text())
        seen.append((root / "docs/notes.md").read_text())
        return VerificationResult(True)

    changes = [_chg(repo, "pkg/a.py", "q = 1\n"), _chg(repo, "docs/notes.md", "nope\n")]
    with stage_patch(repo, changes, SCOPE) as sp:
        sp.accept_file("pkg/a.py")
        sp.reject_file("docs/notes.md")
        assert sp.commit(repo_verifier=rv).committed
    assert seen == ["q = 1\n", "hello\n"]


def test_default_repo_verifier_detects_broken_sibling(repo: Path) -> None:
    (repo / "pkg/broken.py").write_text("def (:\n")
    with stage_patch(repo, [_chg(repo, "pkg/a.py", "q = 1\n")], SCOPE) as sp:
        sp.accept_all()
        rep = sp.commit(file_verifier=None)
    assert not rep.committed and "broken.py" in rep.error


def test_repo_verifier_mandatory(repo: Path) -> None:
    with stage_patch(repo, [_chg(repo, "pkg/a.py", "q = 1\n")], SCOPE) as sp:
        sp.accept_all()
        with pytest.raises(PatchApplyError, match="mandatory"):
            sp.commit(repo_verifier=None)  # type: ignore[arg-type]


# ---------------------------------------------------------------- atomic rollback


def test_rollback_on_midway_write_failure(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = _snapshot(repo)
    changes = [
        _chg(repo, "pkg/a.py", "q = 1\n"),
        _chg(repo, "pkg/new.py", "n = 1\n"),
        _chg(repo, "docs/notes.md", None),
        _chg(repo, "pkg/cfg.json", '{"k": 3}\n'),
    ]
    real_replace = os.replace
    calls = {"n": 0}

    def flaky(src: str, dst: str) -> None:
        if str(dst).endswith("cfg.json") and not calls["n"]:
            calls["n"] += 1
            raise OSError("disk full")
        real_replace(src, dst)

    monkeypatch.setattr(spa.os, "replace", flaky)
    with stage_patch(repo, changes, SCOPE) as sp:
        sp.accept_all()
        rep = sp.commit()
    assert not rep.committed and rep.rolled_back and not rep.rollback_errors
    assert "disk full" in rep.error and rep.written == [] and rep.deleted == []
    assert _snapshot(repo) == before
    assert not list(repo.rglob("*.bep5tmp"))


def test_rollback_reraises_base_exception(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = _snapshot(repo)
    real_replace = os.replace
    state = {"armed": True}

    def boom(src: str, dst: str) -> None:
        if state["armed"] and str(dst).endswith("cfg.json"):
            state["armed"] = False
            raise KeyboardInterrupt
        real_replace(src, dst)

    monkeypatch.setattr(spa.os, "replace", boom)
    changes = [_chg(repo, "pkg/a.py", "q = 1\n"), _chg(repo, "pkg/cfg.json", "{}\n")]
    with stage_patch(repo, changes, SCOPE) as sp:
        sp.accept_all()
        with pytest.raises(KeyboardInterrupt):
            sp.commit()
    assert _snapshot(repo) == before


def test_sandbox_parent_and_ignore(repo: Path, tmp_path: Path) -> None:
    parent = tmp_path / "sbx"
    parent.mkdir()
    (repo / "pkg" / "big.bin").write_bytes(b"\0" * 10)
    with stage_patch(
        repo, [_chg(repo, "pkg/a.py", "q = 1\n")], SCOPE, sandbox_parent=parent, sandbox_ignore=(".git", "*.bin")
    ) as sp:
        assert parent in sp.sandbox_root.parents
        assert not (sp.sandbox_root / "pkg/big.bin").exists()
