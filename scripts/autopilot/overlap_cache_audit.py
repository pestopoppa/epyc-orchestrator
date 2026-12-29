"""Offline overlap and cache accounting for paired, normalized delegation traces.

Run with `python -m scripts.autopilot.overlap_cache_audit --fixture` or
`--archive PATH`. Each JSONL row contains a unique trace_id, task_id, model,
token_budget (the same total ceiling for both arms), delegation_completed,
and delegation/solo_best_of_n arrays of trial objects. A trial records its
visits (canonical work-unit IDs, including repeats), tokens (charged inference
tokens), and completed (host-verified boolean). Charge routing, review, and
synthesis overhead to the delegation arm when normalizing an archive.

Optional requests record arm, failure_epoch, status, cached_prompt_tokens and
uncached_prompt_tokens. Unknown counts are null or absent. For prefix-cache
report exports, cache_n is cached and prompt_n is uncached. Epoch labels are
supplied by the archive. The CLI writes a JSON receipt to stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MIN_TRACES = 50
ARMS = ("delegation", "solo_best_of_n")
STATUSES = ("ok", "failed", "invalid", "abstained")


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _count(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer count")
    return value


def _label(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty string label")
    return value


def _boolean(value: Any) -> bool:
    if type(value) is not bool:
        raise ValueError("expected a verified completion boolean")
    return value


@dataclass
class WorkTotals:
    visits: int = 0
    unique: int = 0
    tokens: int = 0
    completed: int = 0
    empty_traces: int = 0

    def add(self, visits: list[str], tokens: int, completed: bool) -> None:
        self.visits += len(visits)
        self.unique += len(set(visits))
        self.tokens += tokens
        self.completed += completed
        self.empty_traces += not visits

    def report(self, traces: int) -> dict[str, Any]:
        return {
            "V": self.visits,
            "U": self.unique,
            "overlap_ratio": _ratio(self.visits - self.unique, self.visits),
            "empty_visit_traces": self.empty_traces,
            "charged_tokens": self.tokens,
            "completed": self.completed,
            "completion_rate": _ratio(self.completed, traces),
        }


@dataclass
class CacheTotals:
    statuses: Counter[str] = field(default_factory=Counter)
    request_hits: int = 0
    request_observed: int = 0
    token_observed: int = 0
    cached_tokens: int = 0
    prompt_tokens: int = 0

    def add(self, status: str, cached: int | None, uncached: int | None) -> None:
        self.statuses[status] += 1
        if cached is not None:
            self.request_observed += 1
            self.request_hits += cached > 0
            if uncached is not None:
                self.token_observed += 1
                self.cached_tokens += cached
                self.prompt_tokens += cached + uncached

    def report(self) -> dict[str, Any]:
        calls = sum(self.statuses.values())
        return {
            "requests": calls,
            "outcomes": {status: self.statuses[status] for status in STATUSES},
            "request_hits": self.request_hits,
            "request_denominator": self.request_observed,
            "request_metrics_missing": calls - self.request_observed,
            "request_hit_ratio": _ratio(self.request_hits, self.request_observed),
            "token_hits": self.cached_tokens,
            "token_denominator": self.prompt_tokens,
            "token_metrics_missing": calls - self.token_observed,
            "token_hit_ratio": _ratio(self.cached_tokens, self.prompt_tokens),
        }


def _trial_group(trials: Any) -> tuple[list[str], int, bool]:
    if not isinstance(trials, list) or len(trials) < 2:
        raise ValueError("each arm requires at least two trials")
    visits = []
    tokens = 0
    completions = []
    for trial in trials:
        if not isinstance(trial["visits"], list):
            raise ValueError("visits must be an array of work-unit IDs")
        visits.extend(_label(visit) for visit in trial["visits"])
        tokens += _count(trial["tokens"])
        completions.append(_boolean(trial["completed"]))
    return visits, tokens, any(completions)


def audit_jsonl(lines: Iterable[bytes], *, source: str) -> dict[str, Any]:
    """Build a reproducible receipt from one pair per archived JSONL row."""
    digest = hashlib.sha256()
    trace_ids: set[str] = set()
    fanouts: Counter[int] = Counter()
    budget_tokens = 0
    work = {arm: WorkTotals() for arm in ARMS}
    cache = {arm: CacheTotals() for arm in ARMS}
    epochs: dict[tuple[str, str], CacheTotals] = {}
    for number, line in enumerate(lines, 1):
        digest.update(line)
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            trace_id = _label(row["trace_id"])
            if trace_id in trace_ids:
                raise ValueError(f"duplicate trace ID {trace_id!r}")
            _label(row["task_id"])
            _label(row["model"])
            ceiling = _count(row["token_budget"])
            groups = {arm: _trial_group(row[arm]) for arm in ARMS}
            fanout = len(row["delegation"])
            if fanout != len(row["solo_best_of_n"]):
                raise ValueError("solo best-of-N trial count must match delegation fan-out")
            if not ceiling or any(tokens > ceiling for _, tokens, _ in groups.values()):
                raise ValueError("both arms must fit the shared positive token budget")
            trace_ids.add(trace_id)
            fanouts[fanout] += 1
            budget_tokens += ceiling
            for arm, (visits, tokens, completed) in groups.items():
                if arm == "delegation":
                    completed = _boolean(row["delegation_completed"])
                work[arm].add(visits, tokens, completed)
            requests = row.get("requests", [])
            if not isinstance(requests, list):
                raise ValueError("requests must be an array")
            for request in requests:
                arm = request["arm"]
                epoch = _label(request["failure_epoch"])
                status = request["status"]
                if arm not in ARMS or status not in STATUSES:
                    raise ValueError("unknown request arm or status")
                cached = request.get("cached_prompt_tokens")
                uncached = request.get("uncached_prompt_tokens")
                cached = None if cached is None else _count(cached)
                uncached = None if uncached is None else _count(uncached)
                cache[arm].add(status, cached, uncached)
                key = (epoch, arm)
                if key not in epochs:
                    epochs[key] = CacheTotals()
                epochs[key].add(status, cached, uncached)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"trace archive line {number}: {exc}") from exc
    traces = len(trace_ids)
    if traces < MIN_TRACES:
        raise ValueError(f"at least {MIN_TRACES} paired traces required; received {traces}")
    arm_reports = {arm: work[arm].report(traces) for arm in ARMS}
    delegated_overlap, solo_overlap = (arm_reports[arm]["overlap_ratio"] for arm in ARMS)
    return {
        "schema": "delegation_overlap_cache_audit.v1",
        "source": source,
        "input_sha256": digest.hexdigest(),
        "paired_traces": traces,
        "fanout_counts": dict(sorted(fanouts.items())),
        "token_budget_per_arm": budget_tokens,
        "work": arm_reports,
        "overlap_delta": (
            None if None in (delegated_overlap, solo_overlap) else delegated_overlap - solo_overlap
        ),
        "completion_delta": (work["delegation"].completed - work["solo_best_of_n"].completed)
        / traces,
        "cache": {
            "external_claim_status": "quarantined",
            "arms": {arm: totals.report() for arm, totals in cache.items()},
            "failure_epochs": [
                {"failure_epoch": epoch, "arm": arm, **totals.report()}
                for (epoch, arm), totals in sorted(epochs.items())
            ],
        },
    }


def fixture_lines() -> Iterator[bytes]:
    """Emit 60 deterministic paired logs with cold, failed, and recovered requests."""
    for index in range(60):
        delegation = [
            {"visits": ["shared", f"work/{worker}"], "tokens": 100, "completed": index % 5 != 0}
            for worker in range(4)
        ]
        solo = [
            {
                "visits": ["shared", "common" if trial < 3 else f"work/{index % 2}"],
                "tokens": 100,
                "completed": trial == index % 5 and index % 6 != 0,
            }
            for trial in range(4)
        ]
        requests = [
            {
                "arm": arm,
                "failure_epoch": epoch,
                "status": status,
                "cached_prompt_tokens": cached,
                "uncached_prompt_tokens": uncached,
            }
            for arm in ARMS
            for epoch, status, cached, uncached in (
                ("01_before", "ok", 0, 100),
                ("02_fault", "failed", None, None),
                ("02_fault", "invalid", None, 25),
                ("03_recovery", "ok", 90 if arm == "delegation" else 60, 10),
                ("03_recovery", "abstained", 5, None),
            )
        ]
        row = {
            "trace_id": f"fixture-{index:03d}",
            "task_id": f"task-{index:03d}",
            "model": "fixture-model",
            "token_budget": 400,
            "delegation_completed": index % 5 != 0,
            "delegation": delegation,
            "solo_best_of_n": solo,
            "requests": requests,
        }
        yield (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()


def audit_archive(path: Path) -> dict[str, Any]:
    with path.open("rb") as archive:
        return audit_jsonl(archive, source="archive")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--fixture", action="store_true")
    args = parser.parse_args(argv)
    try:
        receipt = (
            audit_jsonl(fixture_lines(), source="synthetic_fixture")
            if args.fixture
            else audit_archive(args.archive)
        )
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
