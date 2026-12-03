"""BEP-5: sandbox-before-disk apply path with granular accept/reject.

Generalizes the Meta-Harness Tier-2 discipline (commit-before / ast-validate on a
4-file allowlist) into a general apply pipeline for multi-file candidate mutations:

    stage in sandbox -> reviewable diff -> accept/reject per file or hunk
    -> per-file verify -> whole-repo verify (always) -> atomic commit to disk

Safety properties (all enforced, none optional):

* **Base-hash preconditions.** Every :class:`FileChange` declares the SHA-256 of the
  live file it was computed against (``None`` = file must not exist). Stale patches
  are rejected at stage time AND re-checked immediately before the disk write
  (TOCTOU guard).
* **Declared scope.** Every path must match one of the declared ``scope`` globs, be
  repo-relative, contain no ``..``/absolute components, not traverse a symlink, and
  never touch ``.git``.
* **Sandbox before disk.** Accepted content is materialized and verified inside a
  temporary copy of the repo; the live tree is untouched until every gate passes.
* **Whole-repo verification always runs** after per-file verification, because
  cross-file errors are invisible to isolated per-file checks. A whole-repo failure
  aborts the entire commit (no partial writes).
* **Atomic rollback.** Files are written via temp-file + ``os.replace``; if any write
  fails, every already-written file is restored from an in-memory backup (created
  files are removed, deleted files are recreated, modes preserved).
* **Undecided = rejected.** Nothing reaches disk without an explicit accept.

Standard library only; no subprocess, no network, no live AutoPilot interaction.
"""

from __future__ import annotations

import ast
import difflib
import fnmatch
import hashlib
import json
import os
import shutil
import stat
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable, Sequence

__all__ = [
    "ApplyReport",
    "Decision",
    "FileChange",
    "FileVerifier",
    "Hunk",
    "PatchApplyError",
    "RepoVerifier",
    "SandboxPatch",
    "ScopeViolationError",
    "StalePatchError",
    "VerificationResult",
    "default_file_verifier",
    "default_repo_verifier",
    "sha256_bytes",
    "stage_patch",
]

DEFAULT_SANDBOX_IGNORE: tuple[str, ...] = (
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "*.pyc",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    "node_modules",
)


class PatchApplyError(RuntimeError):
    """Base error for the BEP-5 apply path."""


class ScopeViolationError(PatchApplyError):
    """A change targets a path outside the declared scope or escapes the repo."""


class StalePatchError(PatchApplyError):
    """The live file no longer matches the change's declared base hash."""


class Decision(str, Enum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    detail: str = ""


FileVerifier = Callable[[str, str], VerificationResult]
"""``(repo_relative_path, content) -> VerificationResult``."""

RepoVerifier = Callable[[Path], VerificationResult]
"""``(sandbox_root) -> VerificationResult``; runs over the fully materialized sandbox."""


@dataclass(frozen=True)
class FileChange:
    """A candidate whole-file mutation.

    ``new_content=None`` deletes the file. ``base_sha256=None`` asserts the file
    does not currently exist (creation).
    """

    path: str
    new_content: str | None
    base_sha256: str | None


@dataclass
class Hunk:
    hunk_id: str
    path: str
    tag: str  # difflib opcode: replace / delete / insert
    base_start: int
    base_end: int
    new_lines: list[str]
    old_lines: list[str]
    decision: Decision = Decision.PENDING

    def render(self) -> str:
        head = f"@@ {self.hunk_id} {self.tag} base[{self.base_start}:{self.base_end}] @@\n"
        body = "".join(f"-{ln}" if ln.endswith("\n") else f"-{ln}\n" for ln in self.old_lines)
        body += "".join(f"+{ln}" if ln.endswith("\n") else f"+{ln}\n" for ln in self.new_lines)
        return head + body


@dataclass
class _StagedFile:
    change: FileChange
    base_text: str | None
    hunks: list[Hunk]
    decision: Decision = Decision.PENDING
    verify_detail: str = ""

    @property
    def is_delete(self) -> bool:
        return self.change.new_content is None

    def resolved_content(self) -> str | None:
        """Content after applying only the accepted hunks (``None`` = delete)."""
        if self.is_delete:
            return None
        base_lines = (self.base_text or "").splitlines(keepends=True)
        out: list[str] = []
        cursor = 0
        for h in self.hunks:
            out.extend(base_lines[cursor : h.base_start])
            if h.decision is Decision.ACCEPTED:
                out.extend(h.new_lines)
            else:
                out.extend(h.old_lines)
            cursor = h.base_end
        out.extend(base_lines[cursor:])
        return "".join(out)

    def effective_accept(self) -> bool:
        """Whether this file contributes any change to disk."""
        if self.decision is not Decision.ACCEPTED:
            return False
        if self.is_delete:
            return True
        if self.base_text is None:
            # creation: file is written iff accepted (hunks all-or-nothing)
            return True
        return any(h.decision is Decision.ACCEPTED for h in self.hunks)


@dataclass
class ApplyReport:
    committed: bool
    written: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    rejected: dict[str, str] = field(default_factory=dict)
    file_verification: dict[str, VerificationResult] = field(default_factory=dict)
    repo_verification: VerificationResult | None = None
    rolled_back: bool = False
    rollback_errors: list[str] = field(default_factory=list)
    error: str = ""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def default_file_verifier(path: str, content: str) -> VerificationResult:
    """Syntax-level per-file check: ``.py`` via ``ast.parse``, ``.json`` via ``json.loads``."""
    try:
        if path.endswith(".py"):
            ast.parse(content, filename=path)
        elif path.endswith(".json"):
            json.loads(content)
    except (SyntaxError, ValueError) as exc:
        return VerificationResult(False, f"{type(exc).__name__}: {exc}")
    return VerificationResult(True)


def default_repo_verifier(root: Path) -> VerificationResult:
    """Whole-tree check: every ``.py`` file in the sandbox must parse."""
    failures: list[str] = []
    for p in sorted(root.rglob("*.py")):
        if any(part in DEFAULT_SANDBOX_IGNORE for part in p.relative_to(root).parts):
            continue
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except (SyntaxError, UnicodeDecodeError, ValueError) as exc:
            failures.append(f"{p.relative_to(root).as_posix()}: {exc}")
    if failures:
        return VerificationResult(False, "; ".join(failures))
    return VerificationResult(True)


def _normalize_rel(path: str) -> str:
    if not path or "\x00" in path:
        raise ScopeViolationError(f"invalid path: {path!r}")
    p = PurePosixPath(path.replace("\\", "/"))
    if p.is_absolute() or (p.parts and p.parts[0].endswith(":")):
        raise ScopeViolationError(f"absolute path not allowed: {path!r}")
    parts = [x for x in p.parts if x not in ("", ".")]
    if not parts or any(x == ".." for x in parts):
        raise ScopeViolationError(f"path traversal not allowed: {path!r}")
    if parts[0] == ".git":
        raise ScopeViolationError(f"edits inside .git are forbidden: {path!r}")
    return "/".join(parts)


def _check_containment(repo_root: Path, rel: str) -> Path:
    root = repo_root.resolve()
    cur = root
    for part in rel.split("/"):
        cur = cur / part
        if cur.is_symlink():
            raise ScopeViolationError(f"path traverses a symlink: {rel!r}")
    target = (root / rel).resolve()
    if target != root and root not in target.parents:
        raise ScopeViolationError(f"path escapes repo root: {rel!r}")
    return root / rel


def _in_scope(rel: str, scope: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(rel, pat) for pat in scope)


def _read_live(path: Path) -> bytes | None:
    if not path.exists():
        return None
    if not path.is_file():
        raise ScopeViolationError(f"target is not a regular file: {path}")
    return path.read_bytes()


def _compute_hunks(rel: str, base_text: str | None, new_text: str) -> list[Hunk]:
    a = (base_text or "").splitlines(keepends=True)
    b = new_text.splitlines(keepends=True)
    hunks: list[Hunk] = []
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        hunks.append(
            Hunk(
                hunk_id=f"{rel}#{len(hunks)}",
                path=rel,
                tag=tag,
                base_start=i1,
                base_end=i2,
                new_lines=b[j1:j2],
                old_lines=a[i1:i2],
            )
        )
    return hunks


def _atomic_write(dest: Path, data: bytes, mode: int | None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(dest.parent), prefix=f".{dest.name}.", suffix=".bep5tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp, stat.S_IMODE(mode))
        os.replace(tmp, dest)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


class SandboxPatch:
    """A staged multi-file mutation living in a temp-dir sandbox.

    Use as a context manager (or call :meth:`cleanup`) to remove the sandbox.
    """

    def __init__(
        self,
        repo_root: Path | str,
        changes: Iterable[FileChange],
        scope: Sequence[str],
        *,
        sandbox_ignore: Sequence[str] = DEFAULT_SANDBOX_IGNORE,
        sandbox_parent: Path | str | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        if not self.repo_root.is_dir():
            raise PatchApplyError(f"repo root is not a directory: {repo_root}")
        if not scope:
            raise ScopeViolationError("empty scope: refusing to stage any change")
        self.scope = tuple(scope)
        self._files: dict[str, _StagedFile] = {}
        self._committed = False

        changes = list(changes)
        if not changes:
            raise PatchApplyError("no changes to stage")
        for ch in changes:
            rel = _normalize_rel(ch.path)
            if rel in self._files:
                raise PatchApplyError(f"duplicate change for {rel!r}")
            if not _in_scope(rel, self.scope):
                raise ScopeViolationError(f"{rel!r} is outside declared scope {list(self.scope)}")
            live_path = _check_containment(self.repo_root, rel)
            live = _read_live(live_path)
            self._check_base(rel, ch.base_sha256, live)
            if live is None and ch.new_content is None:
                raise PatchApplyError(f"cannot delete non-existent file {rel!r}")
            try:
                base_text = None if live is None else live.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise PatchApplyError(f"{rel!r} is not UTF-8 text") from exc
            norm = FileChange(rel, ch.new_content, ch.base_sha256)
            hunks = [] if ch.new_content is None else _compute_hunks(rel, base_text, ch.new_content)
            self._files[rel] = _StagedFile(norm, base_text, hunks)

        self._tmp = tempfile.mkdtemp(prefix="bep5-sandbox-", dir=None if sandbox_parent is None else str(sandbox_parent))
        self.sandbox_root = Path(self._tmp) / "repo"
        shutil.copytree(
            self.repo_root,
            self.sandbox_root,
            symlinks=True,
            ignore=shutil.ignore_patterns(*sandbox_ignore),
        )

    # ------------------------------------------------------------------ lifecycle
    def __enter__(self) -> SandboxPatch:
        return self

    def __exit__(self, *exc: object) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    # ------------------------------------------------------------------ review
    @property
    def paths(self) -> list[str]:
        return list(self._files)

    def hunks(self, path: str | None = None) -> list[Hunk]:
        if path is not None:
            return list(self._sf(path).hunks)
        return [h for sf in self._files.values() for h in sf.hunks]

    def diff(self, path: str | None = None, *, resolved: bool = False) -> str:
        """Unified diff of the proposal (or, with ``resolved=True``, of accepted-only content)."""
        out: list[str] = []
        for rel in [_normalize_rel(path)] if path else list(self._files):
            sf = self._sf(rel)
            new = sf.resolved_content() if resolved else sf.change.new_content
            if resolved and not sf.effective_accept():
                new = sf.base_text
            a = (sf.base_text or "").splitlines(keepends=True)
            b = (new or "").splitlines(keepends=True)
            fromfile = f"a/{rel}" if sf.base_text is not None else "/dev/null"
            tofile = f"b/{rel}" if new is not None else "/dev/null"
            out.extend(difflib.unified_diff(a, b, fromfile=fromfile, tofile=tofile))
        return "".join(out)

    def decisions(self) -> dict[str, Decision]:
        res: dict[str, Decision] = {}
        for rel, sf in self._files.items():
            res[rel] = sf.decision
            for h in sf.hunks:
                res[h.hunk_id] = h.decision
        return res

    # ------------------------------------------------------------------ decide
    def accept_file(self, path: str) -> None:
        self._set_file(path, Decision.ACCEPTED)

    def reject_file(self, path: str, reason: str = "rejected by reviewer") -> None:
        self._set_file(path, Decision.REJECTED)
        self._sf(path).verify_detail = reason

    def accept_all(self) -> None:
        for rel in self._files:
            self.accept_file(rel)

    def accept_hunk(self, hunk_id: str) -> None:
        self._set_hunk(hunk_id, Decision.ACCEPTED)

    def reject_hunk(self, hunk_id: str) -> None:
        self._set_hunk(hunk_id, Decision.REJECTED)

    def _set_file(self, path: str, d: Decision) -> None:
        self._guard_mutable()
        sf = self._sf(path)
        sf.decision = d
        for h in sf.hunks:
            h.decision = d

    def _set_hunk(self, hunk_id: str, d: Decision) -> None:
        self._guard_mutable()
        rel, _, _ = hunk_id.rpartition("#")
        sf = self._sf(rel)
        if sf.base_text is None:
            raise PatchApplyError(f"{rel!r} is a file creation; decide it per file, not per hunk")
        match = [h for h in sf.hunks if h.hunk_id == hunk_id]
        if not match:
            raise KeyError(f"unknown hunk {hunk_id!r}")
        match[0].decision = d
        # file is accepted iff at least one hunk is accepted; fully-decided rejects -> rejected
        if any(h.decision is Decision.ACCEPTED for h in sf.hunks):
            sf.decision = Decision.ACCEPTED
        elif all(h.decision is Decision.REJECTED for h in sf.hunks):
            sf.decision = Decision.REJECTED

    # ------------------------------------------------------------------ verify + commit
    def materialize(self) -> None:
        """Write accepted-only content into the sandbox (undecided/rejected -> base)."""
        for rel, sf in self._files.items():
            dest = self.sandbox_root / rel
            content = sf.resolved_content() if sf.effective_accept() else sf.base_text
            if content is None:
                if dest.exists():
                    dest.unlink()
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

    def commit(
        self,
        *,
        file_verifier: FileVerifier | None = default_file_verifier,
        repo_verifier: RepoVerifier = default_repo_verifier,
        fail_fast: bool = False,
    ) -> ApplyReport:
        """Verify in the sandbox, then atomically write accepted changes to the live repo.

        Per-file verification failures reject that file (or abort everything when
        ``fail_fast``). Whole-repo verification ALWAYS runs on the final accepted
        set; failure aborts the commit with zero disk writes.
        """
        self._guard_mutable()
        if repo_verifier is None:
            raise PatchApplyError("whole-repo verification is mandatory (BEP-5)")
        report = ApplyReport(committed=False)

        for rel, sf in self._files.items():
            if sf.decision is Decision.PENDING and not any(h.decision is Decision.ACCEPTED for h in sf.hunks):
                sf.decision = Decision.REJECTED
                sf.verify_detail = sf.verify_detail or "undecided (treated as rejected)"

        if file_verifier is not None:
            for rel, sf in self._files.items():
                if not sf.effective_accept():
                    continue
                content = sf.resolved_content()
                if content is None:
                    continue
                res = file_verifier(rel, content)
                report.file_verification[rel] = res
                if not res.ok:
                    if fail_fast:
                        report.error = f"per-file verification failed for {rel}: {res.detail}"
                        self._fill_rejected(report)
                        report.rejected[rel] = f"per-file verify failed: {res.detail}"
                        return report
                    sf.decision = Decision.REJECTED
                    for h in sf.hunks:
                        h.decision = Decision.REJECTED
                    sf.verify_detail = f"per-file verify failed: {res.detail}"

        self._fill_rejected(report)
        to_apply = [rel for rel, sf in self._files.items() if sf.effective_accept()]
        if not to_apply:
            report.error = "no accepted changes"
            return report

        self.materialize()
        report.repo_verification = repo_verifier(self.sandbox_root)
        if not report.repo_verification.ok:
            report.error = f"whole-repo verification failed: {report.repo_verification.detail}"
            return report

        # TOCTOU: re-check base hashes against the live tree right before writing.
        for rel in to_apply:
            sf = self._files[rel]
            live_path = _check_containment(self.repo_root, rel)
            try:
                self._check_base(rel, sf.change.base_sha256, _read_live(live_path))
            except StalePatchError as exc:
                report.error = str(exc)
                return report

        self._write_live(to_apply, report)
        self._committed = report.committed
        return report

    def _write_live(self, to_apply: list[str], report: ApplyReport) -> None:
        backups: list[tuple[Path, bytes | None, int | None]] = []
        try:
            for rel in to_apply:
                sf = self._files[rel]
                dest = self.repo_root / rel
                if dest.exists():
                    st = dest.stat()
                    backups.append((dest, dest.read_bytes(), st.st_mode))
                else:
                    backups.append((dest, None, None))
                content = sf.resolved_content()
                if content is None:
                    dest.unlink()
                    report.deleted.append(rel)
                else:
                    _atomic_write(dest, content.encode("utf-8"), backups[-1][2])
                    report.written.append(rel)
        except BaseException as exc:
            report.error = f"write failed ({type(exc).__name__}: {exc}); rolled back"
            report.rolled_back = True
            report.written.clear()
            report.deleted.clear()
            for dest, data, mode in reversed(backups):
                try:
                    if data is None:
                        if dest.exists():
                            dest.unlink()
                    else:
                        _atomic_write(dest, data, mode)
                except Exception as rb_exc:  # pragma: no cover - best effort
                    report.rollback_errors.append(f"{dest}: {rb_exc}")
            if not isinstance(exc, Exception):
                raise
            return
        report.committed = True

    def _fill_rejected(self, report: ApplyReport) -> None:
        for rel, sf in self._files.items():
            if not sf.effective_accept():
                report.rejected[rel] = sf.verify_detail or "rejected"

    # ------------------------------------------------------------------ helpers
    def _sf(self, path: str) -> _StagedFile:
        rel = _normalize_rel(path)
        try:
            return self._files[rel]
        except KeyError:
            raise KeyError(f"no staged change for {rel!r}") from None

    def _guard_mutable(self) -> None:
        if self._committed:
            raise PatchApplyError("patch already committed")

    @staticmethod
    def _check_base(rel: str, expected: str | None, live: bytes | None) -> None:
        if expected is None:
            if live is not None:
                raise StalePatchError(f"{rel!r} exists but change expects creation")
            return
        if live is None:
            raise StalePatchError(f"{rel!r} missing; expected base {expected[:12]}")
        actual = sha256_bytes(live)
        if actual != expected:
            raise StalePatchError(f"{rel!r} stale: base {expected[:12]} != live {actual[:12]}")


def stage_patch(
    repo_root: Path | str,
    changes: Iterable[FileChange],
    scope: Sequence[str],
    **kwargs: object,
) -> SandboxPatch:
    """Convenience constructor for :class:`SandboxPatch`."""
    return SandboxPatch(repo_root, changes, scope, **kwargs)  # type: ignore[arg-type]
