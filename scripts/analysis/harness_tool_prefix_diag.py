#!/usr/bin/env python3
"""HARNESS-TOOL-PREFIX-DIAG-1: offline diagnostic for tool_share & containment_hit.

Input: JSONL, one session per line. Accepted shapes per line:
  {"session_id": str, "messages": [...], "tools": [...], "prefix_cache": {...}}
  {"session_id": str, "prompts": [[msg, ...], ...], "tools": [...]}   # explicit turn snapshots
Messages are OpenAI/OpenCode-style dicts (role/content/tool_calls/tool_call_id).

Metrics:
  tool_share       tool definitions + tool-call + tool-result chars (and est. tokens)
                   over total chars across all turn prompts (+ tools defs).
  containment_hit  fraction of consecutive turn pairs where the prior prompt
                   (tools + messages) is an exact prefix of the next prompt.
Optional metadata ``prefix_cache`` / ``kv_reuse`` with ``cached_tokens`` and
``prompt_tokens`` is aggregated as ``reported_cache_ratio``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

CHARS_PER_TOKEN = 4.0


def _dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _is_tool_msg(msg: dict) -> bool:
    return msg.get("role") in ("tool", "function") or bool(
        msg.get("tool_calls") or msg.get("function_call")
    )


def _msg_chars(msg: Any) -> int:
    return len(_dumps(msg))


def _est_tokens(chars: int) -> int:
    return int(round(chars / CHARS_PER_TOKEN))


def _turn_prompts(rec: dict) -> list[list[Any]]:
    """Return list of prompt snapshots (each: [tools_def_item_or_msg, ...])."""
    tools = rec.get("tools") or []
    head: list[Any] = [{"__tools__": t} for t in tools]
    if isinstance(rec.get("prompts"), list):
        return [head + [m for m in p] for p in rec["prompts"] if isinstance(p, list)]
    msgs = rec.get("messages")
    if not isinstance(msgs, list):
        return []
    prompts = []
    for i, m in enumerate(msgs):
        if isinstance(m, dict) and m.get("role") == "assistant":
            prompts.append(head + msgs[:i])
    if msgs and not (isinstance(msgs[-1], dict) and msgs[-1].get("role") == "assistant"):
        prompts.append(head + list(msgs))  # trailing pending turn
    return prompts


def _is_tool_item(m: Any) -> bool:
    return isinstance(m, dict) and ("__tools__" in m or _is_tool_msg(m))


def analyze_session(rec: dict, index: int = 0) -> dict:
    prompts = _turn_prompts(rec)
    total_chars = tool_chars = 0
    for p in prompts:
        for m in p:
            c = _msg_chars(m)
            total_chars += c
            if _is_tool_item(m):
                tool_chars += c
    pairs = hits = 0
    for prev, nxt in zip(prompts, prompts[1:]):
        pairs += 1
        if len(prev) <= len(nxt) and all(_dumps(a) == _dumps(b) for a, b in zip(prev, nxt)):
            hits += 1
    cached = ptoks = 0
    for key in ("prefix_cache", "kv_reuse"):
        meta = rec.get(key)
        if isinstance(meta, dict):
            cached += int(meta.get("cached_tokens", 0) or 0)
            ptoks += int(meta.get("prompt_tokens", 0) or 0)
    return {
        "session_id": str(rec.get("session_id", f"line-{index}")),
        "turns": len(prompts),
        "total_chars": total_chars,
        "tool_chars": tool_chars,
        "total_tokens_est": _est_tokens(total_chars),
        "tool_tokens_est": _est_tokens(tool_chars),
        "tool_share": round(tool_chars / total_chars, 6) if total_chars else 0.0,
        "turn_pairs": pairs,
        "containment_hits": hits,
        "containment_hit": round(hits / pairs, 6) if pairs else None,
        "reported_cache_ratio": round(cached / ptoks, 6) if ptoks else None,
    }


def analyze_lines(lines: Iterable[str]) -> dict:
    sessions: list[dict] = []
    malformed = empty = 0
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            empty += 1
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(rec, dict):
            malformed += 1
            continue
        sessions.append(analyze_session(rec, i))
    tc = sum(s["total_chars"] for s in sessions)
    tl = sum(s["tool_chars"] for s in sessions)
    pairs = sum(s["turn_pairs"] for s in sessions)
    hits = sum(s["containment_hits"] for s in sessions)
    agg = {
        "sessions": len(sessions),
        "total_chars": tc,
        "tool_chars": tl,
        "total_tokens_est": _est_tokens(tc),
        "tool_tokens_est": _est_tokens(tl),
        "tool_share": round(tl / tc, 6) if tc else 0.0,
        "turn_pairs": pairs,
        "containment_hits": hits,
        "containment_hit": round(hits / pairs, 6) if pairs else None,
    }
    return {
        "diag": "HARNESS-TOOL-PREFIX-DIAG-1",
        "malformed_lines": malformed,
        "empty_lines": empty,
        "aggregate": agg,
        "sessions": sessions,
    }


def analyze_file(path: Path) -> dict:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return analyze_lines(fh)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True, help="JSONL trace file")
    ap.add_argument("--output", help="write JSON report here")
    ap.add_argument("--json", action="store_true", help="print JSON report to stdout")
    args = ap.parse_args(argv)
    path = Path(args.input)
    if not path.is_file():
        print(f"error: input not found: {path}", file=sys.stderr)
        return 2
    report = analyze_file(path)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    if args.json or not args.output:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
