#!/usr/bin/env python3
"""UFH14-LB6: one-command ratio check of serving_calls records vs llama POST start log lines.

Counts ``method=infer`` records in serving_calls.jsonl (per pid) and lines matching the
llama POST-start pattern in the given log files; optionally ingests per-worker
``serving_calls.health()`` JSON dumps. Exit 0 only if ratio within tolerance and every
health shows write_failed == build_failed == 0 (fail closed: no records/lines/health
evidence for a failure check never passes silently).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

DEFAULT_PATTERN = r"llama.*\bPOST\b"


def count_records(path: Path) -> tuple[int, Counter]:
    total, by_pid = 0, Counter()
    for line in path.read_text(errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get("method") == "infer":
            total += 1
            by_pid[rec.get("pid")] += 1
    return total, by_pid


def count_log_lines(paths: Iterable[Path], pattern: str) -> int:
    rx = re.compile(pattern)
    return sum(1 for p in paths for ln in p.read_text(errors="replace").splitlines() if rx.search(ln))


def load_healths(paths: Iterable[Path]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p in paths:
        data = json.loads(p.read_text())
        out.extend(data if isinstance(data, list) else [data])
    return out


def check(records: int, log_lines: int, healths: list[dict[str, Any]], *, tolerance: float = 0.05,
          min_events: int = 1) -> tuple[bool, list[str]]:
    problems: list[str] = []
    if log_lines < min_events:
        problems.append(f"log POST lines {log_lines} < {min_events} (zero is not a pass)")
    if records < min_events:
        problems.append(f"infer records {records} < {min_events} (zero is not a pass)")
    if log_lines:
        ratio = records / log_lines
        if abs(ratio - 1.0) > tolerance:
            problems.append(f"ratio records/log={ratio:.4f} outside 1±{tolerance}")
    for h in healths:
        for key in ("write_failed", "build_failed"):
            v = h.get(key)
            if v is None or v != 0:
                problems.append(f"pid {h.get('pid')}: {key}={v!r}")
    return not problems, problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--log", type=Path, nargs="+", required=True)
    ap.add_argument("--health", type=Path, nargs="*", default=[])
    ap.add_argument("--pattern", default=DEFAULT_PATTERN)
    ap.add_argument("--tolerance", type=float, default=0.05)
    a = ap.parse_args(argv)
    try:
        n_rec, by_pid = count_records(a.records)
        n_log = count_log_lines(a.log, a.pattern)
        healths = load_healths(a.health)
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}")
        return 2
    ok, problems = check(n_rec, n_log, healths, tolerance=a.tolerance)
    print(json.dumps({"records": n_rec, "log_lines": n_log, "by_pid": {str(k): v for k, v in by_pid.items()},
                      "health_workers": len(healths), "ok": ok, "problems": problems}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
