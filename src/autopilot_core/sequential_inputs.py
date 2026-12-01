"""Pure journal folds behind the sequential gate's inputs (B5-05).

Leaf helpers that ``scripts/autopilot/autopilot.py`` (``_question_outcome_map``,
``_question_outcome_excluded``, ``_parse_journal_timestamp``,
``_seq_trial_is_incumbent_representative``) and ``sequential_replay`` each
re-implemented. They live here so ``src/**`` consumers (sequential replay, the
action gate, the dashboard) can reach them without importing ``scripts.autopilot``.

Every helper is duck-typed: it accepts a journal row ``Mapping`` OR an
``ExperimentJournal`` entry object (attribute access), so the same predicate
serves the live journal and already-loaded row dicts.

Nothing here imports from ``scripts``; ``tests/unit/test_autopilot_core_layering.py``
enforces that for the whole package.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from .measurement_guards import is_quality_admissible

__all__ = [
    "entry_field",
    "parse_journal_timestamp",
    "question_outcome_excluded",
    "question_outcome_map",
    "seq_trial_is_incumbent_representative",
]


def entry_field(entry: Any, name: str, default: Any = None) -> Any:
    """``entry[name]`` for a row mapping, ``getattr(entry, name)`` for a journal entry."""
    if isinstance(entry, Mapping):
        return entry.get(name, default)
    return getattr(entry, name, default)


def question_outcome_map(question_results: Any) -> dict[str, bool]:
    """Normalize compact question result rows into a sequential verdict map.

    CJ-8: rows whose ``disposition`` carries no quality signal (``infra_failed``,
    ``scoring_failed``) are EXCLUDED, so one backend blip cannot move the baseline
    profile every later e-process observation is centred against.
    """
    if not isinstance(question_results, list):
        return {}
    outcomes: dict[str, bool] = {}
    for item in question_results:
        if not isinstance(item, Mapping):
            continue
        qid = str(item.get("qid") or item.get("question_id") or "").strip()
        if not qid or not is_quality_admissible(item.get("disposition")):
            continue
        outcomes[qid] = bool(item.get("correct"))
    return outcomes


def question_outcome_excluded(question_results: Any) -> int:
    """How many rows :func:`question_outcome_map` dropped for a non-quality disposition."""
    if not isinstance(question_results, list):
        return 0
    return sum(
        1
        for item in question_results
        if isinstance(item, Mapping) and not is_quality_admissible(item.get("disposition"))
    )


def parse_journal_timestamp(timestamp: Any) -> float | None:
    """ISO-8601 journal timestamp (``Z`` allowed) to Unix seconds; ``None`` if unparseable.

    Deliberately stricter than ``journal_reconstruction.parse_journal_ts``: a numeric
    value is NOT accepted as epoch seconds (``str(1.5)`` is not ISO), matching the
    sequential gate's era fence, which fails closed on anything it cannot prove.
    """
    if not timestamp:
        return None
    try:
        text = str(timestamp)
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        return datetime.fromisoformat(text).timestamp()
    except (TypeError, ValueError):
        return None


def seq_trial_is_incumbent_representative(entry: Any) -> bool:
    """B4 / SEQ-1 provenance gate for the sequential null (incumbent) profile.

    True when the trial sat on the live Pareto frontier (``pareto_status ==
    "frontier"``) or its config was kept (``keep_revert_decision == "keep"``).
    ``config_diff`` is deliberately not a signal: it is relative to the parent, not
    the incumbent.
    """
    if str(entry_field(entry, "pareto_status", "") or "") == "frontier":
        return True
    return str(entry_field(entry, "keep_revert_decision", "") or "") == "keep"
