"""HIL-2 item 21: append-only attempt ledger on the LOOP's ExperimentJournal.

Each opened candidate-vs-incumbent comparison is one attempt. Its alpha is RESERVED when it is
opened, before any observation; an attempt that never closes (crash, interrupt) still consumes
its alpha; a restart resumes the attempt index from the journal. Rows are the journal's own
durable ledger events (flock + fsync + torn-tail repair), so the ledger is outside the mutable
surface: the loop can append to it but has no API to rewrite it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

OPEN = "hil_attempt_open"
CLOSE = "hil_attempt_close"
ATTEMPT_OUTCOMES = frozenset({"keep", "keep_base", "refused", "error"})


class AlphaBudgetExhausted(RuntimeError):
    pass


@dataclass(frozen=True)
class Attempt:
    index: int
    candidate_id: str
    alpha_reserved: float
    outcome: str | None  # None == opened, never closed (interrupted)


class AttemptLedger:
    def __init__(self, journal: Any, *, alpha_budget: float) -> None:
        if not (math.isfinite(alpha_budget) and 0.0 < alpha_budget <= 1.0):
            raise ValueError(f"alpha_budget must be in (0, 1], got {alpha_budget!r}")
        self._journal = journal
        self.alpha_budget = float(alpha_budget)

    def attempts(self) -> list[Attempt]:
        closes = {int(e["attempt_index"]): str(e.get("outcome"))
                  for e in self._journal.ledger_events(CLOSE)}
        return [
            Attempt(int(e["attempt_index"]), str(e.get("candidate_id", "")),
                    float(e["alpha_reserved"]), closes.get(int(e["attempt_index"])))
            for e in self._journal.ledger_events(OPEN)
        ]

    def alpha_spent(self) -> float:
        return float(sum(a.alpha_reserved for a in self.attempts()))

    def next_index(self) -> int:
        return len(self._journal.ledger_events(OPEN))

    def open(self, candidate_id: str, alpha: float, **context: Any) -> int:
        if not (math.isfinite(alpha) and alpha > 0.0):
            raise ValueError(f"alpha must be positive, got {alpha!r}")
        if self.alpha_spent() + alpha > self.alpha_budget + 1e-12:
            raise AlphaBudgetExhausted(
                f"alpha {alpha:g} would exceed budget {self.alpha_budget:g} "
                f"(spent {self.alpha_spent():g})"
            )
        index = self.next_index()
        self._journal.append_ledger_event({
            "type": OPEN, "attempt_index": index, "candidate_id": candidate_id,
            "alpha_reserved": float(alpha), **context,
        })
        return index

    def close(self, index: int, outcome: str, **detail: Any) -> None:
        if outcome not in ATTEMPT_OUTCOMES:
            raise ValueError(f"outcome {outcome!r} not in {sorted(ATTEMPT_OUTCOMES)}")
        opened = {a.index: a for a in self.attempts()}
        if index not in opened:
            raise KeyError(f"attempt {index} was never opened")
        if opened[index].outcome is not None:
            raise ValueError(f"attempt {index} already closed ({opened[index].outcome})")
        self._journal.append_ledger_event({
            "type": CLOSE, "attempt_index": int(index), "outcome": outcome, **detail,
        })


# ---------------------------------------------------------------------------
# NOCA intent-before-action + D-RI-CONTAIN spent-budget persistence (default OFF)
# ---------------------------------------------------------------------------
import os as _os

INTENT = "hil_tool_intent"
DONE = "hil_tool_done"
SNAPSHOT_VERSION = 2
OLDEST_SNAPSHOT_VERSION = 1


def intent_ledger_enabled() -> bool:
    return _os.environ.get("ORCHESTRATOR_INTENT_LEDGER") == "1"


class IntentLedger:
    """Durable intent record BEFORE a side-effecting call; recovery reconciles, never replays."""

    def __init__(self, journal: Any, *, enabled: bool | None = None) -> None:
        self._journal = journal
        self.enabled = intent_ledger_enabled() if enabled is None else enabled

    def record_intent(self, call_id: str, tool: str, args_digest: str) -> None:
        if self.enabled:
            self._journal.append_ledger_event(
                {"type": INTENT, "call_id": call_id, "tool": tool, "args_digest": args_digest})

    def record_done(self, call_id: str) -> None:
        if self.enabled:
            self._journal.append_ledger_event({"type": DONE, "call_id": call_id})

    def uncertain_call_ids(self) -> list[str]:
        done = {str(e["call_id"]) for e in self._journal.ledger_events(DONE)}
        return [str(e["call_id"]) for e in self._journal.ledger_events(INTENT)
                if str(e["call_id"]) not in done]

    def reconcile(self, probe: Any) -> dict[str, str]:
        """``probe(call_id) -> bool`` (effect observed). Never re-executes the call."""
        out: dict[str, str] = {}
        for cid in self.uncertain_call_ids():
            if probe(cid):
                self.record_done(cid)
                out[cid] = "applied"
            else:
                out[cid] = "uncertain"
        return out


def _upgrade_1_to_2(snap: dict[str, Any]) -> dict[str, Any]:
    return {**snap, "version": 2, "refill_grants": list(snap.get("refill_grants", []))}


_UPGRADES = {1: _upgrade_1_to_2}


def upgrade_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    v = int(snap.get("version", 0))
    if v < OLDEST_SNAPSHOT_VERSION or v > SNAPSHOT_VERSION:
        raise ValueError(f"unsupported snapshot version {v}")
    while v < SNAPSHOT_VERSION:
        snap = _UPGRADES[v](snap)
        v = int(snap["version"])
    return snap


class SpentBudget:
    """Spent budget persisted across restarts; refills only via parent-funded grants."""

    def __init__(self, cap: float, spent: float = 0.0) -> None:
        self.cap, self.spent = float(cap), float(spent)
        self.refill_grants: list[dict[str, Any]] = []

    def spend(self, amount: float) -> None:
        if amount < 0 or self.spent + amount > self.cap + 1e-12:
            raise AlphaBudgetExhausted(f"spend {amount:g} exceeds cap {self.cap:g} (spent {self.spent:g})")
        self.spent += amount

    def refill(self, amount: float, *, parent_id: str, parent_remaining: float) -> float:
        """Parent funds the refill out of its own remaining budget; no parent => refused."""
        if not parent_id or amount <= 0 or amount > parent_remaining + 1e-12:
            raise AlphaBudgetExhausted("refill requires a parent grant within parent's remaining budget")
        self.cap += amount
        self.refill_grants.append({"parent_id": parent_id, "amount": float(amount)})
        return parent_remaining - amount

    def snapshot(self) -> dict[str, Any]:
        return {"version": SNAPSHOT_VERSION, "cap": self.cap, "spent": self.spent,
                "refill_grants": list(self.refill_grants)}

    @classmethod
    def restore(cls, snap: dict[str, Any]) -> "SpentBudget":
        snap = upgrade_snapshot(dict(snap))
        b = cls(snap["cap"], snap["spent"])
        b.refill_grants = list(snap["refill_grants"])
        return b
