#!/usr/bin/env python3
"""Read journal and outage evidence and print an observe-only JSON report.

Supply a closed observation window and a complete outage feed for the service
being measured. Outage rows contain crashed_at and recovered_at (null if still
down). Availability is time outside recorded outages. Goodput is verified
solves from admitted trials timed entirely within the window per wall-clock
hour, including idle and outage time. Conditional quality uses measured,
decision-eligible outcomes independently of archive admission.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.autopilot.journal_shards import resolve_journal_paths  # noqa: E402
from src.autopilot_core.journal_fields import parse_ts, trial_id_of  # noqa: E402
from src.autopilot_core.journal_reconstruction import (  # noqa: E402
    _trial_window_ts,
    fold_role_restart_boundary_exclusions,
    fold_supersession_events,
)
from src.autopilot_core.measurement_guards import (  # noqa: E402
    CANDIDATE_CRASH,
    DISPOSITION_SCORED,
    DISPOSITION_TASK_FAILED,
    decision_question_outcomes,
    is_quality_admissible,
)
from src.autopilot_core.task_rate import replay_archive, row_details, tokens_per_solved_task  # noqa: E402
from src.autopilot_core.tier_specs import TASK_RATE_OBJECTIVE_POLICY  # noqa: E402

Interval = tuple[float, float]


def _timestamp(value: Any) -> float:
    parsed = parse_ts(value)
    if parsed is None:
        raise ValueError(f"invalid timestamp: {value!r}")
    return parsed


def _union(intervals: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _duration(intervals: list[Interval]) -> float:
    return sum((end - start for start, end in _union(intervals)), 0.0)


def _outage_windows(outages: list[dict], start: float, end: float) -> list[Interval]:
    windows = []
    for outage in outages:
        crash = _timestamp(outage["crashed_at"])
        recovered = outage.get("recovered_at")
        recovery = _timestamp(recovered) if recovered is not None else max(crash, end)
        if recovery < crash:
            raise ValueError("recovery precedes crash")
        if max(crash, start) < min(recovery, end):
            windows.append((max(crash, start), min(recovery, end)))
    return _union(windows)


def _trial_key(row: dict) -> tuple[int | None, float | None]:
    return trial_id_of(row), parse_ts(row.get("timestamp"))


def _outcomes(row: dict, disposition: str) -> tuple[Counter, int, int]:
    eval_details = row.get("eval_details") or {}
    questions = eval_details.get("question_results")
    observed = [question for question in questions or [] if isinstance(question, dict)]
    dispositions = Counter(
        question.get("disposition") or DISPOSITION_SCORED for question in observed
    )
    if not is_quality_admissible(disposition):
        return dispositions, 0, 0
    if disposition == CANDIDATE_CRASH and not observed:
        return dispositions, 0, 1
    kept, _ = decision_question_outcomes(observed, row_details=row_details(row))
    measured = {}
    for index, question in enumerate(kept):
        identity = question.get("qid") or question.get("question_id")
        key = str(identity) if identity else index
        if question.get("disposition") in (CANDIDATE_CRASH, DISPOSITION_TASK_FAILED):
            measured[key] = False
        elif isinstance(question.get("correct"), bool):
            measured[key] = question["correct"]
    return dispositions, sum(measured.values()), len(measured)


def build_ledger(
    rows: list[dict],
    outages: list[dict],
    *,
    window_start: Any,
    window_end: Any,
    state: dict | None = None,
) -> dict:
    start, end = _timestamp(window_start), _timestamp(window_end)
    if end <= start:
        raise ValueError("observation window must have positive duration")
    downtime = _outage_windows(outages, start, end)
    try:
        archive = replay_archive(
            rows, state or {}, objective_policy=TASK_RATE_OBJECTIVE_POLICY, current_run_only=False
        )
    except ValueError as exc:
        if str(exc) != "no reconstructable journal rows":
            raise
        archive = {}
    replayed = {
        _trial_key(entry): entry
        for entry in (*archive.get("all_entries", ()), *archive.get("t0_audit", ()))
    }
    effective, _ = fold_supersession_events(rows)
    effective, _ = fold_role_restart_boundary_exclusions(effective)
    productive = []
    rejected = []
    attempts = []
    dispositions: Counter = Counter()
    seen = set()
    solved = correct = measured = 0
    for row in effective:
        key = _trial_key(row)
        if key[0] is None:
            continue
        if key in seen:
            raise ValueError(f"ambiguous trial identity: {key!r}")
        seen.add(key)
        trial_start, trial_end = _trial_window_ts(row)
        if trial_end is not None and (trial_end <= start or trial_start >= end):
            continue
        timed = trial_start is not None and trial_end is not None and trial_start < trial_end
        complete_in_window = trial_end is not None and start < trial_end <= end
        eval_details = row.get("eval_details") or {}
        disposition = (
            row.get("disposition")
            or eval_details.get("disposition")
            or row_details(row).get("disposition")
            or DISPOSITION_SCORED
        )
        counts, trial_correct, trial_measured = _outcomes(row, disposition)
        if complete_in_window and row.get("bug_corrupted_by") in (None, "", "mad_noise"):
            correct += trial_correct
            measured += trial_measured
        entry = replayed.get(key)
        credited = (
            timed
            and trial_start >= start
            and complete_in_window
            and entry is not None
            and trial_correct > 0
        )
        if credited:
            solved += trial_correct
        if timed:
            interval = (max(start, trial_start), min(end, trial_end))
            (productive if credited else rejected).append(interval)
            overlap = _duration(
                [
                    (max(interval[0], left), min(interval[1], right))
                    for left, right in downtime
                    if max(interval[0], left) < min(interval[1], right)
                ]
            )
        else:
            overlap = None
        dispositions.update(counts)
        attempts.append(
            {
                "trial_id": key[0],
                "journal_timestamp": key[1],
                "interval": [trial_start, trial_end],
                "downtime_overlap_s": overlap,
                "disposition": disposition,
                "question_dispositions": dict(counts),
                "replayed_objectives": entry["objectives"] if entry is not None else None,
                "correct": trial_correct,
                "measured": trial_measured,
                "tokens_per_solved_task": tokens_per_solved_task(row) if credited else None,
                "credited_solves": trial_correct if credited else 0,
            }
        )

    wall = end - start
    down = _duration(downtime)
    # Subtract shared outage seconds from productive time using interval union.
    productive_up = max(0.0, _duration(productive + downtime) - down)
    return {
        "schema": "epyc.autopilot_goodput_evidence_ledger.v1",
        "window": [start, end],
        "wall_seconds": wall,
        "downtime_intervals": downtime,
        "downtime_seconds": down,
        "availability": (wall - down) / wall,
        "productive_uptime_seconds": productive_up,
        "uncredited_attempt_seconds": _duration(rejected),
        "solved_tasks": solved,
        "wall_goodput_tasks_per_hour": solved * 3600 / wall,
        "conditional_quality": {
            "correct": correct,
            "measured": measured,
            "fraction_correct": correct / measured if measured else None,
        },
        "question_dispositions": dict(dispositions),
        "attempts": attempts,
    }


def _read_jsonl(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected an object")
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
                rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--outages", type=Path, required=True, help="Crash/recovery JSONL")
    parser.add_argument("--state", type=Path)
    parser.add_argument("--window-start", required=True, help="ISO timestamp")
    parser.add_argument("--window-end", required=True, help="ISO timestamp")
    args = parser.parse_args()
    report = build_ledger(
        _read_jsonl(resolve_journal_paths(args.journal)),
        _read_jsonl([args.outages]),
        window_start=args.window_start,
        window_end=args.window_end,
        state=json.loads(args.state.read_bytes()) if args.state else None,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
