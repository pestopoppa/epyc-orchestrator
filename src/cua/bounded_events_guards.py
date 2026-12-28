"""Bounded execution events, reactive screen guards and staged proposals (clean-room).

Pure Python, offline. Fail-closed exceptions from the CUA harness are always
re-raised after an event is recorded; nothing here relaxes FORBIDDEN_TOOL_NAMES.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from src.cua.linux_sandbox_harness import (
    CaptchaChallengeRefusedError,
    ForbiddenCuaToolError,
    StaleScreenGenerationError,
)

EVENT_TYPES: frozenset[str] = frozenset(
    {
        "completion",
        "predicate_hit",
        "timeout",
        "scope_violation",
        "guard_triggered",
        "stall",
        "rejection",
    }
)
FAIL_CLOSED_ERRORS = (CaptchaChallengeRefusedError, ForbiddenCuaToolError, StaleScreenGenerationError)


@dataclass(frozen=True)
class BoundedEvent:
    type: str
    index: int
    detail: str = ""

    def __post_init__(self) -> None:
        if self.type not in EVENT_TYPES:
            raise ValueError(f"unknown event type {self.type!r}")


def tree_hash(tree: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(tree, sort_keys=True, default=str).encode()).hexdigest()


# ---------------------------------------------------------------- reactive guards
@dataclass(frozen=True)
class GuardEvent:
    guard: str
    detail: str
    escalation: str = "none"


def iter_nodes(tree: Mapping[str, Any]):
    """Iterative walk over a synthetic AT-SPI tree ({role,name,children})."""
    stack = [tree]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(c for c in node.get("children", ()) if isinstance(c, Mapping))


class StuckScreenDetector:
    name = "stuck_screen"

    def __init__(self, threshold: int = 3) -> None:
        self.threshold = threshold
        self._last = ""
        self._count = 0

    def __call__(self, tree: Mapping[str, Any]) -> GuardEvent | None:
        h = tree_hash(tree)
        self._count = self._count + 1 if h == self._last else 1
        self._last = h
        if self._count >= self.threshold:
            return GuardEvent(self.name, f"screen unchanged for {self._count} ticks")
        return None


class UnexpectedDialogDetector:
    name = "unexpected_dialog"
    ROLES = frozenset({"dialog", "alert"})

    def __init__(self, expected_names: Sequence[str] = ()) -> None:
        self.expected = frozenset(expected_names)

    def __call__(self, tree: Mapping[str, Any]) -> GuardEvent | None:
        for node in iter_nodes(tree):
            if node.get("role") in self.ROLES and node.get("name") not in self.expected:
                return GuardEvent(self.name, f"unexpected dialog {node.get('name')!r}")
        return None


class ReactiveGuardRegistry:
    """Pure per-tick guard runner; handlers map a guard hit to an escalation."""

    TICK_BUDGET_MS = 20.0

    def __init__(self) -> None:
        self._guards: list[Callable[[Mapping[str, Any]], GuardEvent | None]] = []
        self._handlers: dict[str, Callable[[GuardEvent], str]] = {}
        self.last_tick_ms = 0.0

    def register(self, guard: Callable[[Mapping[str, Any]], GuardEvent | None]) -> None:
        self._guards.append(guard)

    def on_event(self, guard_name: str, handler: Callable[[GuardEvent], str]) -> None:
        self._handlers[guard_name] = handler

    @classmethod
    def with_builtins(cls, stuck_threshold: int = 3, expected_dialogs: Sequence[str] = ()):
        reg = cls()
        reg.register(StuckScreenDetector(stuck_threshold))
        reg.register(UnexpectedDialogDetector(expected_dialogs))
        return reg

    def tick(self, tree: Mapping[str, Any]) -> list[GuardEvent]:
        start = time.perf_counter()
        out: list[GuardEvent] = []
        for guard in self._guards:
            ev = guard(tree)
            if ev is None:
                continue
            handler = self._handlers.get(ev.guard)
            if handler is not None:
                ev = GuardEvent(ev.guard, ev.detail, handler(ev))
            out.append(ev)
        self.last_tick_ms = (time.perf_counter() - start) * 1000
        return out


# ------------------------------------------------------------------- envelope
@dataclass
class EnvelopeResult:
    completed: bool
    events: list[BoundedEvent] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)
    guard_events: list[GuardEvent] = field(default_factory=list)

    def types(self) -> list[str]:
        return [e.type for e in self.events]


class BoundedExecutionEnvelope:
    """Runs desktop action steps within bounds, emitting typed events."""

    def __init__(
        self,
        run_step: Callable[[Mapping[str, Any]], Mapping[str, Any]],
        *,
        timeout_s: float | None = None,
        allowed_scopes: Sequence[str] | None = None,
        predicate: Callable[[Mapping[str, Any]], bool] | None = None,
        stall_limit: int | None = None,
        guards: ReactiveGuardRegistry | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.run_step = run_step
        self.timeout_s = timeout_s
        self.allowed_scopes = None if allowed_scopes is None else frozenset(allowed_scopes)
        self.predicate = predicate
        self.stall_limit = stall_limit
        self.guards = guards
        self.clock = clock

    def run(self, steps: Sequence[Mapping[str, Any]]) -> EnvelopeResult:
        res = EnvelopeResult(completed=False)
        t0 = self.clock()
        last_fp, same = "", 0

        def emit(kind: str, i: int, detail: str = "") -> None:
            res.events.append(BoundedEvent(kind, i, detail))

        for i, step in enumerate(steps):
            if self.timeout_s is not None and self.clock() - t0 > self.timeout_s:
                emit("timeout", i, "deadline exceeded")
                return res
            scope = step.get("scope")
            if self.allowed_scopes is not None and scope not in self.allowed_scopes:
                emit("scope_violation", i, f"scope {scope!r} not allowed")
                return res
            try:
                out = dict(self.run_step(step))
            except FAIL_CLOSED_ERRORS as exc:
                emit("rejection", i, type(exc).__name__)
                raise
            except Exception as exc:  # noqa: BLE001 - step failure is a rejection
                emit("rejection", i, f"{type(exc).__name__}: {exc}")
                return res
            res.results.append({"index": i, **out})
            if not bool(out.get("verified", out.get("ok", False))):
                emit("rejection", i, "step not verified")
                return res
            if self.guards is not None and isinstance(out.get("tree"), Mapping):
                hits = self.guards.tick(out["tree"])
                res.guard_events.extend(hits)
                if hits:
                    emit("guard_triggered", i, ",".join(h.guard for h in hits))
                    if any(h.escalation == "halt" for h in hits):
                        return res
            if self.predicate is not None and self.predicate(out):
                emit("predicate_hit", i)
                return res
            if self.stall_limit is not None:
                fp = tree_hash(out)
                same = same + 1 if fp == last_fp else 1
                last_fp = fp
                if same >= self.stall_limit:
                    emit("stall", i, f"{same} identical results")
                    return res
        res.completed = True
        emit("completion", len(steps), "all steps verified")
        return res


# ------------------------------------------------------------ staged proposals
class DriftConflictError(RuntimeError):
    """Snapshot changed between stage() and apply()."""


class StagingError(RuntimeError):
    """No staged proposal, or one is already pending."""


@dataclass
class EffectScopeTrace:
    """Declared (not yet applied) effect scopes; recording never mutates the target."""

    declared: tuple[str, ...] = ()
    entries: list[tuple[str, str]] = field(default_factory=list)

    def record(self, scope: str, effect: str) -> None:
        if scope not in self.declared:
            raise PermissionError(f"effect outside declared scope {scope!r}")
        self.entries.append((scope, effect))


class StagedProposalManager:
    """Stage -> apply (only if snapshot unchanged) | discard. Commit runs only in apply()."""

    def __init__(self, commit: Callable[[Any], Any]) -> None:
        self._commit = commit
        self._proposal: Any = None
        self._snapshot = ""
        self._staged = False
        self.trace = EffectScopeTrace()

    @property
    def pending(self) -> bool:
        return self._staged

    def stage(self, proposal: Any, snapshot_hash: str, scopes: Sequence[str] = ()) -> None:
        if self._staged:
            raise StagingError("a proposal is already staged")
        self._proposal, self._snapshot, self._staged = proposal, snapshot_hash, True
        self.trace = EffectScopeTrace(declared=tuple(scopes))

    def apply(self, current_snapshot_hash: str) -> Any:
        if not self._staged:
            raise StagingError("nothing staged")
        if current_snapshot_hash != self._snapshot:
            raise DriftConflictError("snapshot drifted since staging; refusing to apply")
        proposal = self._proposal
        self.discard()
        return self._commit(proposal)

    def discard(self) -> None:
        self._proposal, self._snapshot, self._staged = None, "", False
        self.trace = EffectScopeTrace()
