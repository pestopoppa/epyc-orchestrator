"""Default-OFF lockfile compaction (ORCHESTRATOR_CTX_LOCKFILE_COMPACTION=1 enables hooks).

- RevisionCursorRegistry: content-hash bound read cursors; drift -> REVISION_CHANGED.
- CorrectionLockfile: append-only; reconciled only at committed round boundaries
  with an LSC hysteretic trim to rho * budget (byte-exact replay prefix kept).
- RawTranscriptArchive: immutable, search results always trust_level="untrusted".
- BudgetLedger: deterministic 70/30 hard_rules / open_questions split.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import threading

RHO = 0.6
HARD_RULES_SHARE = 0.7
REVISION_CHANGED = "REVISION_CHANGED"
AUTHORIZED = frozenset({"operator", "system"})
UNTRUSTED = "untrusted"


def is_lockfile_compaction_enabled() -> bool:
    return os.environ.get("ORCHESTRATOR_CTX_LOCKFILE_COMPACTION", "0") == "1"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class RevisionChanged(RuntimeError):
    code = REVISION_CHANGED

    def __init__(self, path: str, expected: str, actual: str) -> None:
        super().__init__(f"{REVISION_CHANGED}: {path} expected={expected[:12]} actual={actual[:12]}")
        self.path, self.expected, self.actual = path, expected, actual


class RevisionCursorRegistry:
    def __init__(self) -> None:
        self._cursors: dict[str, str] = {}
        self.events: list[dict] = []
        self._lock = threading.Lock()

    def record(self, path: str, content: str | bytes) -> str:
        data = content if isinstance(content, bytes) else content.encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        with self._lock:
            self._cursors[path] = digest
        return digest

    def check(self, path: str, content: str | bytes) -> bool:
        """Raise RevisionChanged if content drifted from the recorded cursor."""
        data = content if isinstance(content, bytes) else content.encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        with self._lock:
            expected = self._cursors.get(path)
            if expected is not None and expected != digest:
                self.events.append({"code": REVISION_CHANGED, "path": path})
                raise RevisionChanged(path, expected, digest)
        return True


@dataclass(frozen=True)
class Correction:
    text: str
    authority: str
    kind: str = "hard_rule"  # hard_rule | open_question


class CorrectionLockfile:
    """Append-only; pending corrections become visible only via commit_round()."""

    def __init__(self, budget_tokens: int = 1000, rho: float = RHO) -> None:
        self.budget = budget_tokens
        self.rho = rho
        self._committed: list[Correction] = []
        self._pending: list[Correction] = []
        self.rejected: list[Correction] = []
        self.compactions = 0

    @staticmethod
    def _cost(c: Correction) -> int:
        return max(1, len(c.text.split()))

    def propose(self, text: str, authority: str, kind: str = "hard_rule") -> bool:
        c = Correction(text, authority, kind)
        if authority not in AUTHORIZED:
            self.rejected.append(c)  # untrusted tool/archive text cannot escalate
            return False
        self._pending.append(c)
        return True

    def used(self) -> int:
        return sum(self._cost(c) for c in self._committed)

    def commit_round(self) -> bool:
        """Round boundary: append pending; hysteretic trim only when budget refilled.

        Returns True when the rendered prefix was rewritten (cache invalidation).
        """
        self._committed.extend(self._pending)
        self._pending = []
        if self.used() <= self.budget:
            return False
        target = int(self.budget * self.rho)
        kept: list[Correction] = []
        total = 0
        for c in reversed(self._committed):  # keep recent tail
            if total + self._cost(c) > target:
                break
            kept.append(c)
            total += self._cost(c)
        self._committed = kept[::-1]
        self.compactions += 1
        return True

    def render(self) -> str:
        """Committed entries only; byte-stable across rounds without compaction."""
        return "".join(f"[{c.kind}:{c.authority}] {c.text}\n" for c in self._committed)

    @property
    def committed(self) -> tuple[Correction, ...]:
        return tuple(self._committed)


class RawTranscriptArchive:
    def __init__(self) -> None:
        self._turns: list[str] = []

    def append(self, text: str) -> int:
        self._turns.append(text)
        return len(self._turns) - 1

    def search(self, query: str, limit: int = 5) -> list[dict]:
        q = query.lower()
        out = [
            {"turn": i, "text": t, "trust_level": UNTRUSTED}
            for i, t in enumerate(self._turns)
            if q in t.lower()
        ]
        return out[:limit]

    def promote_to_hard_rules(self, hit: dict, lockfile: CorrectionLockfile) -> bool:
        return lockfile.propose(hit["text"], hit.get("trust_level", UNTRUSTED))


class BudgetLedger:
    def __init__(self, total: int) -> None:
        self.hard_cap = int(total * HARD_RULES_SHARE)
        self.open_cap = total - self.hard_cap
        self.hard_used = 0
        self.open_used = 0

    def charge(self, kind: str, tokens: int) -> bool:
        if kind == "hard_rule":
            if self.hard_used + tokens > self.hard_cap:
                return False
            self.hard_used += tokens
        elif kind == "open_question":
            if self.open_used + tokens > self.open_cap:
                return False
            self.open_used += tokens
        else:
            return False
        return True


_ACTIVE: CorrectionLockfile | None = None


def set_active_lockfile(lockfile: CorrectionLockfile | None) -> None:
    global _ACTIVE
    _ACTIVE = lockfile


def lockfile_suffix() -> str:
    """Suffix for builder; '' when OFF or nothing committed (byte-identical)."""
    if not is_lockfile_compaction_enabled() or _ACTIVE is None:
        return ""
    body = _ACTIVE.render()
    return f"\n## Correction lockfile\n{body}" if body else ""
