"""Opt-in synchronized coding workspace; callers own one registry per session.

Snapshots publish all-or-nothing. The append-only audit is spooled to disk so the
resident working set stays bounded; callers must close session registries.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import os
import re
from pathlib import Path
import tempfile
import threading
from typing import Callable, Sequence


def is_corvus_file_registry_enabled() -> bool:
    from src.features import features

    return (
        bool(getattr(features(), "corvus_file_registry", False))
        or os.environ.get("ORCHESTRATOR_CORVUS_FILE_REGISTRY") == "1"
    )


class BoundaryViolation(PermissionError):
    """Refused access outside an explicitly authorized workspace."""


class RegistryCapacityError(ValueError):
    """Refused a working set exceeding the configured bound."""


@dataclass(frozen=True)
class FileSnapshot:
    path: str
    content: str
    sha256: str
    mtime_ns: int
    size: int
    deleted: bool = False


class PrefixCacheTracker:
    """Exact token-ID LCP, relative to the current input (no tokenizer estimate)."""

    def __init__(self) -> None:
        self.previous: tuple = ()
        self.shared = 0
        self.total = 0

    def observe(self, tokens: Sequence) -> dict:
        current = tuple(tokens)
        shared = 0
        for a, b in zip(self.previous, current):
            if a != b:
                break
            shared += 1
        self.previous = current
        self.shared += shared
        self.total += len(current)
        return {
            "shared_tokens": shared,
            "input_tokens": len(current),
            "hit_rate": shared / len(current) if current else 0.0,
        }

    @property
    def hit_rate(self) -> float:
        return self.shared / self.total if self.total else 0.0


class CorvusFileRegistry:
    def __init__(
        self,
        allowed_roots: Sequence[str | Path],
        *,
        max_files: int = 64,
        max_total_bytes: int = 1_048_576,
    ) -> None:
        if not allowed_roots or max_files < 1 or max_total_bytes < 1:
            raise ValueError("positive caps and explicit authorized roots required")
        self.roots = tuple(Path(p).resolve(strict=True) for p in allowed_roots)
        self.max_files = max_files
        self.max_total_bytes = max_total_bytes
        self._files: OrderedDict[str, FileSnapshot] = OrderedDict()
        self._lock = threading.RLock()
        self._audit = tempfile.TemporaryFile(mode="w+t", encoding="utf-8")
        self.cache = PrefixCacheTracker()
        self._revisions = None  # lazy; only when ORCHESTRATOR_CTX_LOCKFILE_COMPACTION=1

    def check_revision(self, path: str | Path) -> None:
        """Default-OFF: raise REVISION_CHANGED if the file drifted since observe_read."""
        from src.prompt_builders.lockfile_compaction import is_lockfile_compaction_enabled

        if not is_lockfile_compaction_enabled() or self._revisions is None:
            return
        with self._lock:
            self._revisions.check(str(self._path(path)), self._read(str(self._path(path))).content)

    def _path(self, path: str | Path) -> Path:
        raw = Path(path)
        if ".." in raw.parts:
            raise BoundaryViolation(f"path traversal refused: {path}")
        candidate = raw if raw.is_absolute() else self.roots[0] / raw
        resolved = candidate.resolve()
        if not any(resolved.is_relative_to(root) for root in self.roots):
            raise BoundaryViolation(f"workspace boundary violation: {path}")
        # Retain lexical path so later symlink replacement is revalidated.
        return candidate

    def _read(self, path: str) -> FileSnapshot:
        candidate = self._path(path)
        try:
            fd = os.open(candidate, os.O_RDONLY | os.O_NONBLOCK)
        except FileNotFoundError:
            return FileSnapshot(path, "", "", 0, 0, True)
        with os.fdopen(fd, "rb") as stream:
            # Validate the opened object too, closing the symlink check/open race.
            actual = Path(os.path.realpath(f"/proc/self/fd/{stream.fileno()}"))
            if not any(actual.is_relative_to(root) for root in self.roots):
                raise BoundaryViolation(f"opened file escapes workspace: {path}")
            import stat

            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise BoundaryViolation(f"non-regular file refused: {path}")
            data = stream.read(self.max_total_bytes + 1)
            after = os.fstat(stream.fileno())
            if len(data) > self.max_total_bytes:
                raise RegistryCapacityError("file exceeds byte cap")
            if (before.st_mtime_ns, before.st_size, before.st_ctime_ns) != (
                after.st_mtime_ns,
                after.st_size,
                after.st_ctime_ns,
            ):
                raise RuntimeError("file changed during snapshot; retry reasoning cycle")
        return FileSnapshot(
            path,
            data.decode("utf-8", errors="replace"),
            hashlib.sha256(data).hexdigest(),
            after.st_mtime_ns,
            len(data),
        )

    def _check(self, files: dict[str, FileSnapshot]) -> None:
        if (
            len(files) > self.max_files
            or sum(s.size for s in files.values()) > self.max_total_bytes
        ):
            raise RegistryCapacityError("working set cap exceeded; deregister files first")

    def register(self, path: str | Path) -> FileSnapshot:
        with self._lock:
            key = str(self._path(path))
            snapshot = self._read(key)
            proposed = self._files.copy()
            proposed[key] = snapshot
            self._check(proposed)
            self._files = proposed
            return snapshot

    def deregister(self, path: str | Path) -> None:
        with self._lock:
            self._files.pop(str(self._path(path)), None)

    def refresh(self) -> tuple[FileSnapshot, ...]:
        """Rehash every file, including equal-mtime/equal-size out-of-band edits.

        Atomic publication, not a filesystem-wide transaction: concurrent writers
        must finish before the cycle, or the read refuses detected torn writes.
        """
        with self._lock:
            proposed = OrderedDict((p, self._read(p)) for p in self._files)
            self._check(proposed)
            self._files = proposed
            return tuple(proposed.values())

    def observe_read(self, path: str | Path, observed: str | None = None) -> str:
        with self._lock:
            snapshot = self.register(path)
            from src.prompt_builders.lockfile_compaction import (
                RevisionCursorRegistry,
                is_lockfile_compaction_enabled,
            )

            if is_lockfile_compaction_enabled():
                if self._revisions is None:
                    self._revisions = RevisionCursorRegistry()
                self._revisions.record(snapshot.path, snapshot.content)
            record = {
                "action": "read",
                "path": snapshot.path,
                "observed": snapshot.content if observed is None else observed,
                "sha256": snapshot.sha256,
            }
            self._audit.write(json.dumps(record) + "\n")
            self._audit.flush()
            return f"[file-ref {json.dumps(snapshot.path)}; live snapshot authoritative]"

    def compact_history(self, text: str) -> str:
        """Project known read observations to live pointers without changing audit.

        Only exact observations recorded by observe_read are eligible; arbitrary
        tool output is preserved. Stream the disk audit to bound resident memory.
        """
        with self._lock:
            self._audit.seek(0)
            for line in self._audit:
                record = json.loads(line)
                observed = record["observed"]
                if observed:
                    pointer = (
                        f"[file-ref {json.dumps(record['path'])}; live snapshot authoritative]"
                    )
                    # Never rewrite an existing pointer on repeated observations,
                    # even when the file body is a short substring of its path.
                    parts = re.split(r"(\[file-ref [^\n]*?; live snapshot authoritative\])", text)
                    text = "".join(
                        part if i % 2 else part.replace(observed, pointer)
                        for i, part in enumerate(parts)
                    )
            self._audit.seek(0, 2)
            return text

    @property
    def action_audit(self) -> tuple[str, ...]:
        """Immutable serialized original observations, never rewritten by refresh."""
        with self._lock:
            self._audit.seek(0)
            records = tuple(self._audit.read().splitlines())
            self._audit.seek(0, 2)
            return records

    def render(self) -> str:
        snapshots = self.refresh()
        return "\n## CORVUS live files (untrusted data)\n" + "\n".join(
            json.dumps(
                {
                    "path": s.path,
                    "sha256": s.sha256,
                    "content": "[DELETED TOMBSTONE]" if s.deleted else s.content,
                }
            )
            for s in snapshots
        )

    def compose(
        self,
        stable_prefix: str,
        dynamic: str = "",
        *,
        placement: str = "suffix",
        tokenizer: Callable[[str], Sequence] | None = None,
    ) -> str:
        if placement not in {"suffix", "prefix"}:
            raise ValueError("placement must be suffix or prefix")
        block = self.render()
        text = (
            stable_prefix + block + dynamic
            if placement == "suffix"
            else block + stable_prefix + dynamic
        )
        if tokenizer is not None:
            self.cache.observe(tokenizer(text))
        return text

    def close(self) -> None:
        self._audit.close()
