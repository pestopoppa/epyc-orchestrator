#!/usr/bin/env python3
"""Audit retained serving-call telemetry without modifying the inputs."""

import argparse
import gzip
import json
import math
import os
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

LOG_NAME = re.compile(r"serving_calls.*\.jsonl(?:\.\d+)?(?:\.gz)?$")
LONG_DIGITS = re.compile(r"(?<![0-9])[0-9]{12,19}(?![0-9])")
DEBUG_FLAGS = ("slots_debug", "slots_debug_window", "llama_server_slots_debug")


def block(record, key):
    value = record.get(key)
    return value if isinstance(value, dict) else {}


def token_count(*values):
    return next((v for v in values if type(v) is int and v >= 0), None)


def timestamp(value):
    try:
        if type(value) in (float, int):
            return datetime.fromtimestamp(value, UTC)
        if isinstance(value, str):
            parsed = datetime.fromisoformat(value)
            return parsed.replace(tzinfo=parsed.tzinfo or UTC).astimezone(UTC)
    except (ValueError, OverflowError, OSError):
        pass
    return None


def debug_enabled(value):
    return str(value).strip().lower() in {"true", "1", "on", "yes", "slots_debug"}


def project(record):
    """Extract call identity and counters, dropping prompts and other payloads."""
    admission = block(record, "kv_admission")
    result = block(record, "result")
    server = block(record, "server")
    passthrough = block(record, "passthrough")
    role = record.get("role") or record.get("request_role")
    ts = timestamp(record.get("ts_start") or record.get("ts") or record.get("ts_epoch"))
    prompt_tokens = token_count(
        result.get("prompt_tokens"),
        record.get("prompt_tokens"),
        passthrough.get("prompt_tokens_est"),
    )
    keys = [
        (field, record[field])
        for field in ("record_id", "record_sha256", "call_id")
        if isinstance(record.get(field), (str, int)) and record[field]
    ]
    if ts is not None and role and prompt_tokens is not None:
        keys.append(("timestamp_role_prompt", ts, role, prompt_tokens))
    if not keys:
        keys.append(("record", json.dumps(record, sort_keys=True)))

    source = admission.get("cache_credit_source") or record.get("cache_credit_source")
    debug = source == "slots_text" or any(
        str(key).lower() in (*DEBUG_FLAGS, "window", "window_type") and debug_enabled(value)
        for scope in (
            record,
            admission,
            server,
            block(record, "provenance"),
            block(record, "notes"),
        )
        for key, value in scope.items()
    )
    credit = token_count(
        admission.get("cache_credited_tokens"), record.get("cache_credited_tokens")
    )
    credited = (
        record.get("dispatched") is not False
        and not any(
            scope.get(key) is False
            for scope in (record, server, admission)
            for key in ("unified_kv", "kv_unified")
        )
        and (
            admission.get("cache_credited") is True
            or record.get("cache_credited") is True
            or bool(credit)
        )
    )
    url = server.get("base_url") or record.get("server_url") or record.get("url")
    port = server.get("port") or record.get("port")
    if port is None and url:
        try:
            port = urlsplit(url).port
        except ValueError:
            pass
    cached = token_count(
        record.get("cached_prompt_tokens"),
        result.get("cached_prompt_tokens"),
        passthrough.get("cached_prompt_tokens"),
        block(record, "timings").get("cache_n"),
        block(result, "timings").get("cache_n"),
    )
    return keys, {
        "role": role,
        "port": str(port) if port is not None else None,
        "url": url,
        "date": ts.date().isoformat() if ts else None,
        "launch_id": server.get("launch_id"),
        "end": timestamp(record.get("ts_end")),
        "fp_history": source == "fp_history",
        "debug": debug,
        "credited": credited,
        "credit": credit,
        "cached": cached,
    }


def deduplicate(records):
    """Join aliases transitively and retain telemetry available only in one copy."""
    owners = defaultdict(set)
    calls = {}
    duplicates = 0
    for index, record in enumerate(records):
        keys, call = project(record)
        matches = set()
        for key in keys:
            for owner in owners[key]:
                previous = calls[owner][1]
                # Concurrent calls can share a millisecond start, role and prompt size.
                if key[0] == "timestamp_role_prompt" and (
                    call["end"] and previous["end"] and call["end"] != previous["end"]
                ):
                    continue
                matches.add(owner)
        duplicates += len(matches)
        for match in sorted(matches):
            old_keys, old = calls.pop(match)
            keys.extend(old_keys)
            for key in old_keys:
                owners[key].remove(match)
            for field in ("fp_history", "debug", "credited"):
                call[field] |= old[field]
            for field in ("role", "port", "url", "date", "launch_id", "cached", "end"):
                if old[field] is not None:
                    call[field] = old[field]
            if old["credit"] is not None and (
                call["credit"] is None or old["credit"] > call["credit"]
            ):
                call["credit"] = old["credit"]
        unique_keys = set(keys)
        calls[index] = (unique_keys, call)
        for key in unique_keys:
            owners[key].add(index)
    return [call for _, call in calls.values()], duplicates


def summarize(calls):
    credited = [call for call in calls if call["credited"]]
    comparable = [
        call for call in credited if call["cached"] is not None and call["credit"] is not None
    ]
    shortfalls = sorted(
        call["credit"] - call["cached"] for call in comparable if call["cached"] < call["credit"]
    )
    return {
        "total_records": len(calls),
        "fp_history_records": sum(call["fp_history"] for call in calls),
        "cache_credited_calls": len(credited),
        "observable_cached_calls": sum(call["cached"] is not None for call in calls),
        "observable_credited_calls": sum(call["cached"] is not None for call in credited),
        "comparable_credited_calls": len(comparable),
        "unclassifiable_credited_calls": len(credited) - len(comparable),
        "cache_credit_hits": len(comparable) - len(shortfalls),
        "cache_credit_misses": len(shortfalls),
        "miss_rate": round(len(shortfalls) / len(comparable), 6) if comparable else None,
        "miss_rate_all_credited": round(len(shortfalls) / len(credited), 6) if credited else None,
        "shortfall_tokens": {
            name: shortfalls[math.ceil(q * len(shortfalls)) - 1] if shortfalls else None
            for name, q in (("p50", 0.5), ("p90", 0.9), ("max", 1))
        },
    }


def breakdown(calls, *fields):
    groups = defaultdict(list)
    for call in calls:
        groups[tuple(call[field] or "unknown" for field in fields)].append(call)
    return {" | ".join(key): summarize(rows) for key, rows in sorted(groups.items())}


def closure_gate(calls, min_calls=200, miss_threshold=0.05):
    windows = breakdown([call for call in calls if call["port"] == "8083" and call["date"]], "date")
    credited = {day: row for day, row in windows.items() if row["cache_credited_calls"]}
    total = sum(row["cache_credited_calls"] for row in credited.values())
    measured = {day: row for day, row in credited.items() if row["comparable_credited_calls"]}
    high = [
        day
        for day, row in measured.items()
        if row["cache_credit_misses"] / row["cache_credited_calls"] > miss_threshold
    ]
    met = total >= min_calls and len(credited) >= 2
    if not met:
        recommendation = "collect_more_credited_calls"
    elif len(measured) < 2:
        recommendation = "collect_more_cache_telemetry"
    elif len(high) >= 2:
        recommendation = "remove_or_narrow_credit"
    elif any(
        (row["cache_credit_misses"] + row["unclassifiable_credited_calls"])
        / row["cache_credited_calls"]
        > miss_threshold
        for row in credited.values()
        if row["unclassifiable_credited_calls"]
    ):
        recommendation = "collect_more_cache_telemetry"
    else:
        recommendation = "keep_credit"
    return {
        "met": met,
        "port": 8083,
        "min_credited_calls": min_calls,
        "min_windows": 2,
        "miss_threshold": round(miss_threshold, 6),
        "credited_calls": total,
        "credited_windows": len(credited),
        "measurable_windows": len(measured),
        "windows_above_threshold": high,
        "by_utc_date": credited,
        "recommendation": recommendation,
    }


def audit(records, min_calls=200, miss_threshold=0.05):
    calls, duplicates = deduplicate(records)
    debug_launches = {call["launch_id"] for call in calls if call["debug"] and call["launch_id"]}
    eligible = [
        call for call in calls if not call["debug"] and call["launch_id"] not in debug_launches
    ]
    return {
        "duplicate_records": duplicates,
        "slots_debug_excluded": len(calls) - len(eligible),
        "overall": summarize(eligible),
        "by_role": breakdown(eligible, "role"),
        "by_port": breakdown(eligible, "port"),
        "by_port_url": breakdown(eligible, "port", "url"),
        "by_role_port": breakdown(eligible, "role", "port"),
        "by_utc_date": breakdown(eligible, "date"),
        "closure_gate": closure_gate(eligible, min_calls, miss_threshold),
    }


def discover(inputs):
    """Discover active, archived and rotated JSONL files once per realpath and inode."""
    paths, seen_paths, seen_inodes = [], set(), set()
    for entry in inputs:
        if not entry.exists():
            raise FileNotFoundError(entry)
        candidates = [entry]
        if entry.is_dir():
            candidates = []
            seen_dirs = set()
            for root, dirs, files in os.walk(entry, followlinks=True):
                stat = Path(root).stat()
                inode = (stat.st_dev, stat.st_ino)
                if inode in seen_dirs:
                    dirs.clear()
                    continue
                seen_dirs.add(inode)
                dirs.sort()
                candidates.extend(
                    Path(root) / name for name in sorted(files) if LOG_NAME.fullmatch(name)
                )
        for candidate in candidates:
            path = candidate.resolve(strict=True)
            stat = path.stat()
            inode = (stat.st_dev, stat.st_ino)
            if path not in seen_paths and inode not in seen_inodes and path.is_file():
                paths.append(path)
                seen_paths.add(path)
                seen_inodes.add(inode)
    return paths


def read_records(paths, inventory):
    for path in paths:
        counts = {"path": str(path), "records": 0, "invalid_lines": 0}
        inventory.append(counts)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except (ValueError, UnicodeError):
                    record = None
                if isinstance(record, dict):
                    counts["records"] += 1
                    yield record
                else:
                    counts["invalid_lines"] += 1


def receipt_json(report):
    """Zero long digit runs while keeping numeric JSON literals valid."""
    payload = json.dumps(report, indent=2, allow_nan=False)
    tokens = re.compile(r'"(?:\\.|[^"\\])*"|(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?')

    def redact(match):
        value = match.group()
        if value.startswith('"'):
            return LONG_DIGITS.sub(lambda run: "0" * len(run.group()), value)
        return "0" if LONG_DIGITS.search(value) else value

    return tokens.sub(redact, payload) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True, help="Log files or roots")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-calls-gate", type=int, default=200)
    parser.add_argument("--miss-threshold", type=float, default=0.05)
    args = parser.parse_args()
    if args.min_calls_gate < 1 or not 0 <= args.miss_threshold <= 1:
        parser.error("minimum calls must be positive and miss threshold must be in [0, 1]")
    paths = discover(args.inputs)
    if not paths:
        parser.error("no serving-call logs found")
    if LOG_NAME.fullmatch(args.out.name) or any(
        args.out.resolve() == path or (args.out.exists() and args.out.samefile(path))
        for path in paths
    ):
        parser.error("output must be separate from serving-call logs")
    inventory = []
    report = audit(read_records(paths, inventory), args.min_calls_gate, args.miss_threshold)
    args.out.write_text(receipt_json({"inputs": inventory, **report}), encoding="utf-8")


if __name__ == "__main__":
    main()
