#!/usr/bin/env python3
"""Inventory reasoning fields in captured chat request bodies, offline.

Accepts one JSON object, a JSON array, or ordered JSONL. Each record is a
request body or wraps one in a request, body, or payload field. Without a
conversation_id or session_id, records are treated as one ordered history.
Sizes use compact UTF-8 JSON. Field sizes count values (or entire typed
blocks), excluding their enclosing keys and separators. Reports omit contents.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REASONING_FIELDS = frozenset(
    {"thinking", "reasoning", "reasoning_content", "reasoning_details", "redacted_thinking"}
)
REASONING_BLOCKS = REASONING_FIELDS | {
    "reasoning_text",
    "reasoning_summary",
    "reasoning_encrypted",
    "thinking_delta",
}


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode(
        "utf-8", errors="backslashreplace"
    )


def _reasoning_values(message):
    for field in sorted(REASONING_FIELDS & message.keys()):
        if message[field] is not None:
            yield field, message[field]
    for field in ("content", "input", "output"):
        blocks = message.get(field)
        if isinstance(blocks, list):
            for block in blocks:
                if isinstance(block, dict) and block.get("type") in REASONING_BLOCKS:
                    yield f"{field}.{block['type']}", block


def inventory(records):
    """Report reasoning bytes per request and message, including repeated history."""
    seen_by_session = {}
    totals = Counter()
    total_replay = Counter()
    requests = []
    for request_index, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise ValueError(f"request {request_index} must be an object")
        body = next(
            (record[key] for key in ("request", "body", "payload") if key in record),
            record,
        )
        if not isinstance(body, dict):
            raise ValueError(f"request {request_index} body must be an object")
        history = body.get("messages", body.get("input"))
        if not isinstance(history, list):
            raise ValueError(f"request {request_index} requires messages or input history")
        session_id = next(
            (
                source[key]
                for source in (record, body)
                for key in ("conversation_id", "session_id")
                if source.get(key) is not None
            ),
            None,
        )
        seen = seen_by_session.setdefault(_encoded(session_id), set())
        current = set()
        fields = Counter()
        replay = Counter()
        messages = []
        for index, message in enumerate(history):
            if not isinstance(message, dict):
                raise ValueError(f"request {request_index}, message {index} must be an object")
            values = Counter()
            for field, value in _reasoning_values(message):
                values[field] += len(_encoded(value))
            if message.get("type") in REASONING_BLOCKS:
                # Responses-style history can carry standalone reasoning items.
                values = Counter({message["type"]: len(_encoded(message))})
            if not values:
                continue
            identity = (index, _encoded(message))
            current.add(identity)
            fields.update(values)
            replayed = identity in seen
            if replayed:
                replay.update(values)
            messages.append(
                {
                    "index": index,
                    "role": message.get("role"),
                    "by_field_bytes": dict(values),
                    "replayed": replayed,
                }
            )
        seen.update(current)
        totals.update(fields)
        total_replay.update(replay)
        requests.append(
            {
                "request": request_index,
                "request_bytes": len(_encoded(body)),
                "message_count": len(history),
                "reasoning_bytes": sum(fields.values()),
                "replayed_reasoning_bytes": sum(replay.values()),
                "by_field_bytes": dict(fields),
                "messages": messages,
            }
        )
    return {
        "request_count": len(requests),
        "request_bytes": sum(request["request_bytes"] for request in requests),
        "reasoning_bytes": sum(totals.values()),
        "replayed_reasoning_bytes": sum(total_replay.values()),
        "by_field_bytes": dict(totals),
        "replayed_by_field_bytes": dict(total_replay),
        "requests": requests,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", help="JSON or JSONL capture file, or - for stdin")
    args = parser.parse_args()
    try:
        raw = (
            sys.stdin.read()
            if args.history == "-"
            else Path(args.history).read_text(encoding="utf-8")
        )
        try:
            data = json.loads(raw)
            records = data if isinstance(data, list) else [data]
        except json.JSONDecodeError:
            records = [json.loads(line) for line in raw.splitlines() if line.strip()]
        report = inventory(records)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
