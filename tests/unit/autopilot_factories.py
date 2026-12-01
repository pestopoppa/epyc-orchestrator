"""Shared autopilot test factories (B5-18).

Import lazily so collecting this module never loads scripts/autopilot twice
under different names; callers pass the classes' defining module implicitly.
"""

from __future__ import annotations

from typing import Any


def make_eval_result(**over: Any):
    """Build a safety_gate.EvalResult with measured defaults."""
    from scripts.autopilot.safety_gate import EvalResult

    fields: dict[str, Any] = {
        "tier": 1,
        "quality": 0.5,
        "speed": 10.0,
        "cost": 0.5,
        "reliability": 1.0,
    }
    fields.update(over)
    return EvalResult(**fields)


def make_journal_entry(**over: Any):
    """Build an experiment_journal.JournalEntry with defaults."""
    from scripts.autopilot.experiment_journal import JournalEntry

    fields: dict[str, Any] = {
        "trial_id": 1,
        "timestamp": "2026-01-01T00:00:00+00:00",
        "species": "seeding",
        "action_type": "prompt_mutation",
        "tier": 1,
        "quality": 0.5,
        "speed": 10.0,
        "cost": 0.5,
        "reliability": 1.0,
        "pareto_status": "candidate",
    }
    fields.update(over)
    return JournalEntry(**fields)


class FakeTower:
    """Eval tower double: returns ``result`` or, with ``forbid=True``, fails if called."""

    def __init__(self, result: Any = None, forbid: bool = False) -> None:
        self.result = result
        self.forbid = forbid
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def eval_tier(self, *args: Any, **kwargs: Any):
        if self.forbid:
            raise AssertionError("must not eval")
        self.calls.append((args, kwargs))
        return self.result if self.result is not None else make_eval_result()

    eval_tier1 = eval_tier2 = eval_tier3 = eval_tier


class FakeJournal:
    """In-memory journal double."""

    def __init__(self, entries: list[Any] | None = None) -> None:
        self.entries: list[Any] = list(entries or [])

    def append(self, entry: Any) -> None:
        self.entries.append(entry)

    record = append

    def entries_with_supersessions(self) -> list[Any]:
        return list(self.entries)
