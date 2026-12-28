"""Process-local ownership, completion, verification, and budget controls."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from typing import Any


class OwnershipConflictError(RuntimeError):
    """A writer already holds the requested scope."""


class SelfApprovalError(ValueError):
    """The builder signed its own verification receipt."""


class SingleWriterBoard:
    """Hold exclusive task and file claims for the lifetime of a writer lease.

    File scopes are lexical paths relative to the process working directory.
    Use a shared board for writers sharing a workspace.
    """

    def __init__(self) -> None:
        self._owners: dict[tuple[str, str], str] = {}
        self._lock = Lock()

    @contextmanager
    def claim(
        self, writer_id: str, *, task_id: str, write_paths: Iterable[str] = ()
    ) -> Iterator[None]:
        """Acquire every scope atomically and release them on exit."""
        scopes = [("task", task_id)]
        scopes.extend(("file", path) for path in dict.fromkeys(map(os.path.abspath, write_paths)))
        with self._lock:
            for scope in scopes:
                if scope in self._owners:
                    kind, name = scope
                    raise OwnershipConflictError(
                        f"{kind} {name!r} is already claimed by {self._owners[scope]!r}"
                    )
            self._owners.update(dict.fromkeys(scopes, writer_id))
        try:
            yield
        finally:
            with self._lock:
                for scope in scopes:
                    del self._owners[scope]


_delegation_board = SingleWriterBoard()


@contextmanager
def delegation_write_guard(task_id: str, steps: Iterable[dict[str, Any]]) -> Iterator[bool]:
    """Lease the plan's task and declared write paths.

    Yield True if steps share a file and need sequential dispatch.
    """
    paths = []
    for step in steps:
        declared = step.get("write_paths", ())
        if not isinstance(declared, (list, tuple)) or any(
            not isinstance(path, str) or not path for path in declared
        ):
            raise ValueError("write_paths must be a sequence of nonempty file paths")
        paths.extend({os.path.abspath(path) for path in declared})
    with _delegation_board.claim(task_id, task_id=task_id, write_paths=paths):
        yield len(set(paths)) != len(paths)


class CommitPinnedVoteRegistry:
    """Track unanimous completion by active peers for the current integration."""

    def __init__(self, active_peers: Iterable[str]) -> None:
        self._active_peers = frozenset(active_peers)
        if not self._active_peers or "" in self._active_peers:
            raise ValueError("active peers must have nonempty IDs")
        self._commit_sha: str | None = None
        self._votes: set[str] = set()
        self._lock = Lock()

    def integrate(self, commit_sha: str) -> None:
        """Advance the integration commit and invalidate votes for its predecessor."""
        if not re.fullmatch(r"[a-fA-F0-9]{40}(?:[a-fA-F0-9]{24})?", commit_sha):
            raise ValueError("integration requires a full commit SHA")
        commit_sha = commit_sha.lower()
        with self._lock:
            if commit_sha != self._commit_sha:
                self._commit_sha = commit_sha
                self._votes.clear()

    def record_vote(self, peer_id: str, commit_sha: str) -> bool:
        """Record one peer's vote and return whether the current commit is complete."""
        with self._lock:
            if self._commit_sha is None or commit_sha.lower() != self._commit_sha:
                raise ValueError("vote must target the current integration commit")
            if peer_id not in self._active_peers:
                raise ValueError(f"{peer_id!r} is not an active peer")
            self._votes.add(peer_id)
            return self._votes == self._active_peers

    @property
    def votes(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._votes)


@dataclass(frozen=True)
class PeerVerificationReceipt:
    """Bind a blind peer's verification to the digest of the candidate artifact."""

    builder_id: str
    verifier_id: str
    blind_artifact_digest: str

    def validate(self, expected_artifact_digest: str) -> None:
        """Validate against the candidate digest computed by the caller."""
        if self.builder_id == self.verifier_id:
            raise SelfApprovalError("the builder cannot approve its own artifact")
        if not self.builder_id or not self.verifier_id:
            raise ValueError("builder and verifier IDs are required")
        if not re.fullmatch(r"[a-fA-F0-9]{64}", expected_artifact_digest):
            raise ValueError("expected artifact digest must be SHA-256")
        if self.blind_artifact_digest.lower() != expected_artifact_digest.lower():
            raise ValueError("blind verification artifact digest mismatch")


class WeightedTokenLedger:
    """Accumulate comparable per-arm token usage for an experiment."""

    REQUIRED_CONTROLS = ("restarted_single_agent", "best_of_k_solo")

    def __init__(self) -> None:
        self._totals: dict[str, tuple[int, int, int]] = {}

    def record(
        self, arm: str, *, output_tokens: int, uncached_input_tokens: int, cached_input_tokens: int
    ) -> None:
        """Add a usage observation to an arm, including explicit zero-token runs."""
        counts = (output_tokens, uncached_input_tokens, cached_input_tokens)
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError("token counts must be nonnegative integers")
        output, uncached, cached = self._totals.get(arm, (0, 0, 0))
        self._totals[arm] = (
            output + output_tokens,
            uncached + uncached_input_tokens,
            cached + cached_input_tokens,
        )

    def rows(self) -> dict[str, dict[str, int | float]]:
        """Report usage only after both baseline controls have recorded usage."""
        missing = [arm for arm in self.REQUIRED_CONTROLS if arm not in self._totals]
        if missing:
            raise ValueError(f"missing mandatory control rows: {', '.join(missing)}")
        return {
            arm: {
                "output_tokens": output,
                "uncached_input_tokens": uncached,
                "cached_input_tokens": cached,
                "weighted_tokens": (100 * output + 25 * uncached + 2 * cached) / 100,
            }
            for arm, (output, uncached, cached) in self._totals.items()
        }
