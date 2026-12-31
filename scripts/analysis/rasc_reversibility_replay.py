#!/usr/bin/env python3
"""Replay archived JSONL tool calls through the RASC shadow policy, entirely offline.

Accepts step rows (kind=tool_call), progress event rows (event_type=tool_call
with data), and turn/message records containing tool_calls. Turn and message
records may inherit the execution role from their enclosing record.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.routing.rasc_reversibility_gate import (  # noqa: E402
    MUTATING_EFFECTS,
    WORKER_TARGETS,
    classify_tool,
    evaluate_shadow,
)
from src.runtime.paths import llm_root  # noqa: E402
from src.typed_decisions.effect_contracts import load_contracts  # noqa: E402

DEFAULT_MAX_FILES = 8
DEFAULT_MAX_LINES = 50_000


def _role(record: dict, inherited_role: str) -> str:
    for key in ("worker_role", "selected_role", "role"):
        value = record.get(key)
        if isinstance(value, str) and value not in {"assistant", "user", "system", "tool"}:
            return value or inherited_role
    return inherited_role


def _tool_name(call: object) -> str | None:
    if isinstance(call, str):
        return call or None
    if isinstance(call, dict):
        function = call.get("function")
        if isinstance(function, dict):
            return _tool_name(function)
        name = call.get("tool_name") or call.get("tool") or call.get("name")
        if isinstance(name, str) and name:
            return name
    return None


def iter_tool_calls(record: dict, inherited_role: str = "") -> Iterator[tuple[str, str]]:
    role = _role(record, inherited_role)
    payload = record.get("data")
    if not isinstance(payload, dict):
        payload = record
    role = _role(payload, role)

    kind = record.get("kind") or record.get("event_type") or record.get("event")
    if kind == "tool_call":
        name = _tool_name(payload)
        if name:
            yield role, name
        return

    calls = payload.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            name = _tool_name(call)
            if name:
                yield _role(call, role) if isinstance(call, dict) else role, name
        return

    for key in ("turns", "messages", "steps"):
        children = payload.get(key)
        if isinstance(children, list):
            for entry in children:
                if isinstance(entry, dict):
                    yield from iter_tool_calls(entry, role)
            return


def replay_lines(lines: Iterable[str]) -> dict:
    """Return call counts and rates. Both rates are fractions in [0, 1]."""
    contracts = load_contracts()
    total = workers = worker_non_read = escalated = role_missing = malformed = scanned = 0
    mutating: Counter[str] = Counter()
    for line in lines:
        scanned += 1
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            malformed += 1
            continue
        if not isinstance(row, dict):
            malformed += 1
            continue

        for role, name in iter_tool_calls(row):
            total += 1
            role_missing += not role
            effect = classify_tool(name, contracts)
            if effect in MUTATING_EFFECTS:
                mutating[name] += 1
            if role in WORKER_TARGETS:
                workers += 1
                worker_non_read += effect != "read-only"
                _, events = evaluate_shadow(role, (name,), contracts=contracts, enabled=True)
                escalated += len(events)

    return {
        "schema": "rasc_reversibility_replay/v1",
        "shadow_only": True,
        "lines_scanned": scanned,
        "malformed_lines": malformed,
        "total_tool_calls": total,
        "tool_calls_missing_role": role_missing,
        "worker_tool_calls": workers,
        "worker_non_read_or_unclassified_calls": worker_non_read,
        "worker_non_read_or_unclassified_share": worker_non_read / workers if workers else 0.0,
        "would_have_escalated_count": escalated,
        "would_have_escalated_rate": escalated / total if total else 0.0,
        "top_mutating_tools": [
            {"tool_name": name, "count": count}
            for name, count in sorted(mutating.items(), key=lambda item: (-item[1], item[0]))[:10]
        ],
    }


def _archive_lines(paths: Iterable[Path], files_scanned: list[str]) -> Iterator[str]:
    for path in paths:
        with path.open(encoding="utf-8", errors="replace") as stream:
            files_scanned.append(str(path))
            yield from stream


def _positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--log-glob", help="Quoted glob matching JSONL archives")
    source.add_argument("--logs-dir", type=Path, help="Directory containing JSONL archives")
    source.add_argument("--fixture", action="store_true", help="Replay a built-in synthetic trace")
    parser.add_argument("--max-files", type=_positive_int, default=DEFAULT_MAX_FILES)
    parser.add_argument("--max-lines", type=_positive_int, default=DEFAULT_MAX_LINES)
    args = parser.parse_args(argv)

    files_scanned: list[str] = []
    if args.fixture:
        lines = [
            '{"turns":[{"role":"worker_fast","tool_calls":["read_file","write_file"]},'
            '{"role":"frontdoor","tool_calls":["http_post"]}]}'
        ]
        receipt = replay_lines(lines)
    else:
        directory = args.logs_dir or llm_root() / "epyc-orchestrator" / "logs" / "progress"
        pattern = args.log_glob or str(directory / "*.jsonl")
        paths = {Path(path) for path in glob.iglob(pattern, recursive=True) if Path(path).is_file()}
        newest = sorted(paths, key=lambda path: (path.stat().st_mtime_ns, str(path)), reverse=True)
        with_lines = _archive_lines(newest[: args.max_files], files_scanned)
        try:
            receipt = replay_lines(islice(with_lines, args.max_lines))
        finally:
            with_lines.close()
        receipt["files_matched"] = len(newest)
        receipt["scan_limits"] = {"max_files": args.max_files, "max_lines": args.max_lines}

    receipt["source"] = "fixture" if args.fixture else "archive"
    receipt["files_scanned"] = files_scanned
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
