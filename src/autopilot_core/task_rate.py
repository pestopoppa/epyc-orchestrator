"""Task-rate replay helpers shared by the dashboard API and the analysis CLI.

Extracted from ``scripts/analysis/task_rate_goodput_replay.py`` (audit A1-09) so
``src/api`` no longer imports underscore-private names from a CLI script.
"""

from __future__ import annotations

from typing import Any

from src.autopilot_core.journal_reconstruction import reconstruct_archive_from_journal_rows
from src.autopilot_core.tier_specs import DEFAULT_FRONTIER_TIER


def as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def row_details(row: dict[str, Any]) -> dict[str, Any]:
    eval_details = row.get("eval_details") or {}
    details = eval_details.get("details") or {}
    return details if isinstance(details, dict) else {}


def tokens_per_solved_task(row: dict[str, Any]) -> float | None:
    details = row_details(row)
    existing = as_float(details.get("tokens_per_solved_task"))
    if existing is not None:
        return existing
    tokens = as_float(details.get("tokens_generated"))
    solved = as_float(details.get("correct"))
    if tokens is None or solved is None or solved <= 0:
        return None
    return tokens / solved


def frontier_for(archive: dict[str, Any]) -> list[dict[str, Any]]:
    frontiers = archive.get("frontiers_by_tier") or {}
    return (
        frontiers.get(str(DEFAULT_FRONTIER_TIER))
        or frontiers.get(DEFAULT_FRONTIER_TIER)
        or archive.get("frontier")
        or []
    )


def replay_archive(
    rows: list[dict[str, Any]],
    state: dict[str, Any],
    *,
    objective_policy: str,
    current_run_only: bool,
) -> dict[str, Any]:
    """Reconstruct the archive; raises ``ValueError`` when no rows reconstruct."""

    def _opt_float(key: str) -> float | None:
        try:
            return float(state.get(key) or 0.0) or None
        except (TypeError, ValueError):
            return None

    try:
        deinflate_factor = float(state.get("pareto_pre_epoch_speed_factor", 0.5))
    except (TypeError, ValueError):
        deinflate_factor = 0.5
    archive = reconstruct_archive_from_journal_rows(
        rows,
        None,
        current_run_only=current_run_only,
        deinflate_before_ts=_opt_float("pareto_epoch_ts"),
        deinflate_factor=deinflate_factor,
        exclude_before_ts=_opt_float("pareto_exclude_before_ts"),
        objective_policy=objective_policy,
    )
    if archive is None:
        raise ValueError("no reconstructable journal rows")
    return archive
