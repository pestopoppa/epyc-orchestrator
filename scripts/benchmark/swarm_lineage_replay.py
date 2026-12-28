#!/usr/bin/env python3
"""Replay at least three campaign journals (one file per campaign).

Each JSONL object or headered TSV row supplies iteration (one-based),
accepted, and breakthrough. Include one row per iteration, with true/false
(or 1/0 in TSV) for both flags. The early half has floor(n/2) iterations.
Output is JSON with cumulative and half-window yields. Pooled yields weight
campaigns by their iteration counts. Positive decay means lower late yield.
"""

from __future__ import annotations

import argparse
import csv
import json
from itertools import accumulate
from pathlib import Path


def _read_campaign(path: Path) -> list[bool]:
    results: dict[int, bool] = {}
    tsv = path.suffix.lower() == ".tsv"
    if not tsv and path.suffix.lower() != ".jsonl":
        raise ValueError(f"{path}: expected a .jsonl or .tsv journal")
    with path.open(encoding="utf-8", newline="") as journal:
        if tsv:
            rows = enumerate(csv.DictReader(journal, delimiter="\t"), start=2)
        else:
            rows = ((line_no, line) for line_no, line in enumerate(journal, 1) if line.strip())
        for line_no, raw in rows:
            try:
                row = raw if tsv else json.loads(raw)
                iteration = int(row["iteration"]) if tsv else row["iteration"]
                if type(iteration) is not int or iteration <= 0 or iteration in results:
                    raise ValueError("iteration must be a unique positive integer")
                accepted, breakthrough = row["accepted"], row["breakthrough"]
                if tsv:
                    flags = {"true": True, "false": False, "1": True, "0": False}
                    accepted, breakthrough = flags[accepted.lower()], flags[breakthrough.lower()]
                if type(accepted) is not bool or type(breakthrough) is not bool:
                    raise ValueError("accepted and breakthrough must be booleans")
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid journal row ({exc})") from exc
            results[iteration] = accepted and breakthrough

    if len(results) < 2 or max(results) != len(results):
        raise ValueError(f"{path}: expected at least two consecutive iterations starting at 1")
    return [results[iteration] for iteration in range(1, len(results) + 1)]


def _split_yields(early_hits: int, early_count: int, late_hits: int, late_count: int) -> dict:
    early_yield = early_hits / early_count
    late_yield = late_hits / late_count
    return {
        "early": {
            "iterations": early_count,
            "accepted_breakthroughs": early_hits,
            "yield": early_yield,
        },
        "late": {
            "iterations": late_count,
            "accepted_breakthroughs": late_hits,
            "yield": late_yield,
        },
        "yield_decay": early_yield - late_yield,
    }


def replay_campaigns(paths: list[Path]) -> dict:
    """Summarize accepted breakthroughs by iteration and across campaign halves."""
    if len(paths) < 3 or len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("provide at least three distinct campaign journals")

    campaigns = []
    early_hits = early_count = late_hits = late_count = 0
    for path in paths:
        accepted = _read_campaign(path)
        split = len(accepted) // 2
        early, late = accepted[:split], accepted[split:]
        campaigns.append(
            {
                "journal": str(path),
                "cumulative": [
                    {
                        "iterations": iteration,
                        "accepted_breakthroughs": hits,
                        "yield": hits / iteration,
                    }
                    for iteration, hits in enumerate(accumulate(accepted), start=1)
                ],
                **_split_yields(sum(early), len(early), sum(late), len(late)),
            }
        )
        early_hits += sum(early)
        early_count += len(early)
        late_hits += sum(late)
        late_count += len(late)
    return {
        "campaigns": campaigns,
        "pooled": _split_yields(early_hits, early_count, late_hits, late_count),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journals", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        report = replay_campaigns(args.journals)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
