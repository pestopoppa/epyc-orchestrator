#!/usr/bin/env python3
"""HARNESS-TOOLWAIT-CONTAINMENT-STUDY-1: offline, read-only trace replay.

Measures how much episode wall time is tool wait, how often READ_ONLY tool
calls are *contained* by an earlier identical/wider read (M5 containment cache),
and how well a Markov-1 top-3 next-read-only-tool predictor would prefetch
(SPORK prefix fork), plus the MI210 decode cost of wrong speculation.

ZERO live inference: only reads ``events.sqlite`` / JSONL files.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

# Known read-only builtins used when a tool is not in the registry.
FALLBACK_READ_ONLY: frozenset[str] = frozenset(
    {
        "read", "read_file", "cat", "peek", "peek_grep", "read_range", "grep",
        "glob", "ls", "list_dir", "search", "code_search", "find", "head",
        "tail", "stat", "web_fetch", "web_search", "fetch_docs", "lookup_model",
        "query_benchmarks", "list_roles", "list_plugins", "server_status",
    }
)
# Known mutating builtins (so they are not mislabelled "unknown").
FALLBACK_MUTATING: frozenset[str] = frozenset(
    {
        "write", "write_file", "edit", "edit_file", "apply_patch", "bash",
        "shell", "exec", "run", "run_shell", "run_python_code", "delete", "rm",
        "mv", "cp", "mkdir", "notebook_edit", "python", "run_python",
    }
)

WAIT_KEYS_MS = ("latency_ms", "duration_ms", "elapsed_ms", "wait_ms", "tool_wait_ms")
WAIT_KEYS_S = ("latency_s", "duration_s", "elapsed_s", "elapsed_seconds")
WALL_KEYS_MS = ("episode_wall_ms", "total_wall_ms", "wall_ms", "total_elapsed_ms")
RESOURCE_KEYS = ("path", "file_path", "target")
START_KEYS = ("start_line", "line_start", "start", "offset", "from_line")
END_KEYS = ("end_line", "line_end", "end", "to_line")
LIMIT_KEYS = ("limit", "n_lines", "num_lines", "lines")
INF = float("inf")


@dataclass
class ToolCall:
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    wait_ms: float = 0.0


@dataclass
class Episode:
    episode_id: str
    calls: list[ToolCall] = field(default_factory=list)
    explicit_wall_ms: float = 0.0
    ts_min: float | None = None
    ts_max: float | None = None

    def finalize_wall_ms(self) -> float:
        span = (
            (self.ts_max - self.ts_min) * 1000.0
            if self.ts_min is not None and self.ts_max is not None
            else 0.0
        )
        wait = sum(c.wait_ms for c in self.calls)
        # Wall can never be less than the tool wait it contains.
        return max(self.explicit_wall_ms, span, wait)


# --------------------------------------------------------------------------
# Allowlist / classification
# --------------------------------------------------------------------------
def resolve_read_only_allowlist(registry: Any = None) -> dict[str, Any]:
    """Return {'read_only': set, 'registered': set, 'registry_read_only': set}."""
    registered: set[str] = set()
    reg_ro: set[str] = set()
    try:
        from src.registry.tool_registry import SideEffect, ToolRegistry, get_registry, load_from_yaml

        if registry is None:
            yaml_path = Path(__file__).resolve().parents[2] / "orchestration/tool_registry.yaml"
            if yaml_path.exists():
                registry = ToolRegistry()
                load_from_yaml(registry, yaml_path)
            else:
                registry = get_registry()
        for tool in registry._tools.values():
            registered.add(tool.name)
            if SideEffect.READ_ONLY in tool.side_effects or SideEffect.READ_ONLY.value in tool.side_effects:
                reg_ro.add(tool.name)
    except Exception:  # registry unavailable -> fallback only
        pass
    return {
        "read_only": set(FALLBACK_READ_ONLY - (registered - reg_ro)) | reg_ro,
        "registered": registered,
        "registry_read_only": reg_ro,
    }


def classify_tool(name: str, allow: dict[str, Any]) -> str:
    """-> 'read_only' | 'mutating' | 'unknown'."""
    if name in allow["read_only"]:
        return "read_only"
    if name in allow["registered"] or name in FALLBACK_MUTATING:
        return "mutating"
    return "unknown"


# --------------------------------------------------------------------------
# Containment
# --------------------------------------------------------------------------
def _norm(v: Any) -> Any:
    if isinstance(v, dict):
        return tuple(sorted((k, _norm(x)) for k, x in v.items()))
    if isinstance(v, (list, tuple)):
        return tuple(_norm(x) for x in v)
    return v


def _num(args: dict[str, Any], keys: Iterable[str]) -> float | None:
    for k in keys:
        v = args.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def resource_range(args: dict[str, Any]) -> tuple[str, float, float] | None:
    """(resource, start, end) with whole-file = (0, inf); None if no resource."""
    res = next((args[k] for k in RESOURCE_KEYS if isinstance(args.get(k), str) and args[k]), None)
    if res is None:
        return None
    start = _num(args, START_KEYS)
    end = _num(args, END_KEYS)
    limit = _num(args, LIMIT_KEYS)
    if start is None and end is None and limit is None:
        return res, 0.0, INF
    s = start if start is not None else 0.0
    if end is None:
        end = s + limit if limit is not None else INF
    return res, s, end


def containment_hits(calls: list[ToolCall], allow: dict[str, Any]) -> tuple[int, int]:
    """Return (ro_calls, hits) for one episode. Non-read-only calls invalidate."""
    seen_exact: set[Any] = set()
    ranges: dict[str, list[tuple[float, float]]] = defaultdict(list)
    ro = hits = 0
    for c in calls:
        if classify_tool(c.tool, allow) != "read_only":
            seen_exact.clear()
            ranges.clear()
            continue
        ro += 1
        key = (c.tool, _norm(c.args))
        rr = resource_range(c.args)
        hit = key in seen_exact
        if not hit and rr is not None:
            res, s, e = rr
            hit = any(ps <= s and pe >= e for ps, pe in ranges[res])
        hits += int(hit)
        seen_exact.add(key)
        if rr is not None:
            ranges[rr[0]].append((rr[1], rr[2]))
    return ro, hits


# --------------------------------------------------------------------------
# Prefetch predictor
# --------------------------------------------------------------------------
def markov_top3_prefetch(episodes: list[Episode], allow: dict[str, Any], k: int = 3) -> dict[str, int]:
    """Causal (online) Markov-1 top-k next-read-only-tool predictor."""
    counts: dict[str, Counter] = defaultdict(Counter)
    transitions = hits = predicted = wasted = 0
    for ep in episodes:
        seq = [c.tool for c in ep.calls if classify_tool(c.tool, allow) == "read_only"]
        for prev, nxt in zip(seq, seq[1:]):
            transitions += 1
            top = [t for t, _ in sorted(counts[prev].items(), key=lambda kv: (-kv[1], kv[0]))[:k]]
            hit = nxt in top
            hits += int(hit)
            if top:
                predicted += 1
                wasted += len(top) - int(hit)
            counts[prev][nxt] += 1
    return {
        "transitions": transitions,
        "hits": hits,
        "predictions_fired": predicted,
        "wasted_prefetches": wasted,
    }


def mi210_cost_projection(
    pf: dict[str, int], decode_tps: float, spec_tokens: int, total_wall_ms: float
) -> dict[str, Any]:
    wasted_tokens = pf["wasted_prefetches"] * spec_tokens
    secs = wasted_tokens / decode_tps if decode_tps > 0 else 0.0
    return {
        "mi210_decode_tps": decode_tps,
        "spec_tokens_per_call": spec_tokens,
        "wasted_prefetches": pf["wasted_prefetches"],
        "extra_decode_tokens": wasted_tokens,
        "extra_decode_token_seconds": secs,
        "extra_decode_pct_of_episode_wall": (
            100.0 * secs * 1000.0 / total_wall_ms if total_wall_ms > 0 else 0.0
        ),
    }


# --------------------------------------------------------------------------
# Verdicts / analysis
# --------------------------------------------------------------------------
def gate_verdicts(share: float, containment: float, total_calls: int, ro_calls: int) -> dict[str, str]:
    if total_calls == 0:
        return {
            "m5_containment_cache_verdict": "STOP_INSUFFICIENT_DATA",
            "spork_prefix_fork_verdict": "STOP_INSUFFICIENT_DATA",
        }
    m5 = "GO" if (share >= 10.0 and containment >= 30.0 and ro_calls > 0) else "NO_GO"
    spork = "GO" if share >= 15.0 else "NO_GO"
    return {"m5_containment_cache_verdict": m5, "spork_prefix_fork_verdict": spork}


def analyze(
    episodes: list[Episode],
    registry: Any = None,
    mi210_decode_tps: float = 90.0,
    spec_tokens_per_call: int = 32,
) -> dict[str, Any]:
    allow = resolve_read_only_allowlist(registry)
    total_calls = ro_calls = mut = unk = 0
    wall = wait = 0.0
    with_tools = 0
    hit_total = ro_total = 0
    for ep in episodes:
        wall += ep.finalize_wall_ms()
        if ep.calls:
            with_tools += 1
        for c in ep.calls:
            total_calls += 1
            wait += c.wait_ms
            kind = classify_tool(c.tool, allow)
            ro_calls += kind == "read_only"
            mut += kind == "mutating"
            unk += kind == "unknown"
        n, h = containment_hits(ep.calls, allow)
        ro_total += n
        hit_total += h
    share = 100.0 * wait / wall if wall > 0 else 0.0
    containment = 100.0 * hit_total / ro_total if ro_total else 0.0
    pf = markov_top3_prefetch(episodes, allow)
    pf_rate = 100.0 * pf["hits"] / pf["transitions"] if pf["transitions"] else 0.0
    return {
        "read_only_allowlist": sorted(allow["read_only"]),
        "denominator": {
            "total_episodes": len(episodes),
            "episodes_with_tools": with_tools,
            "total_tool_calls": total_calls,
            "read_only_tool_calls": ro_calls,
            "mutating_tool_calls": mut,
            "unknown_tool_calls": unk,
            "total_episode_wall_ms": wall,
            "total_tool_wait_ms": wait,
        },
        "metrics": {
            "tool_wait_share_pct": share,
            "containment_hit_rate_pct": containment,
            "containment_hits": hit_total,
            "top3_prefetch_hit_rate_pct": pf_rate,
            "prefetch": pf,
        },
        "mi210_decode_bw_cost_projection": mi210_cost_projection(
            pf, mi210_decode_tps, spec_tokens_per_call, wall
        ),
        "gate_verdicts": gate_verdicts(share, containment, total_calls, ro_calls),
    }


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _ts(v: Any) -> float | None:
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def _first(d: dict[str, Any], keys: Iterable[str]) -> Any:
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    return None


def _wait_ms(d: dict[str, Any]) -> float:
    v = _first(d, WAIT_KEYS_MS)
    if isinstance(v, (int, float)):
        return float(v)
    v = _first(d, WAIT_KEYS_S)
    return float(v) * 1000.0 if isinstance(v, (int, float)) else 0.0


def ingest_record(
    eps: dict[str, Episode], rec: dict[str, Any], episode_hint: str | None = None, ts: Any = None
) -> None:
    """Fold one trace record (JSONL line, tool audit row, or event row detail) into episodes."""
    data = rec.get("data") if isinstance(rec.get("data"), dict) else {}
    flat = {**{k: v for k, v in rec.items() if k != "data"}, **data}
    eid = episode_hint or _first(
        flat, ("session_id", "task_id", "episode_id", "trial_id", "request_id")
    )
    if eid is None:
        return
    ep = eps.setdefault(str(eid), Episode(str(eid)))
    t = _ts(ts if ts is not None else _first(flat, ("timestamp", "ts_utc", "ts")))
    if t is not None:
        ep.ts_min = t if ep.ts_min is None else min(ep.ts_min, t)
        ep.ts_max = t if ep.ts_max is None else max(ep.ts_max, t)
    kind = str(_first(flat, ("event_type", "kind", "category")) or "")
    name = _first(flat, ("tool", "tool_name"))
    if name is None and "tool" in kind:
        name = flat.get("name")
    is_tool_row = bool(name) and ("tool" in kind or (not kind and ("duration_s" in flat or "outcome" in flat)))
    if is_tool_row:
        args = _first(flat, ("args", "arguments", "tool_args", "params"))
        if not isinstance(args, dict):
            args = {}
            if isinstance(flat.get("text"), str):
                args["text"] = flat["text"]
            if isinstance(flat.get("cwd"), str):
                args["cwd"] = flat["cwd"]
        ep.calls.append(ToolCall(str(name), args, _wait_ms(flat)))
        return
    w = _first(flat, WALL_KEYS_MS)
    if isinstance(w, (int, float)):
        ep.explicit_wall_ms = max(ep.explicit_wall_ms, float(w))


def load_jsonl(paths: Iterable[Path], eps: dict[str, Episode] | None = None) -> dict[str, Episode]:
    eps = {} if eps is None else eps
    for p in paths:
        if not p.exists():
            continue
        with open(p, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    tid = rec.get("task_id") or rec.get("session_id") or rec.get("request_id")
                    ingest_record(eps, rec, episode_hint=f"{p.name}:{tid}" if tid else None)
    return eps


def load_sqlite(db: Path, eps: dict[str, Episode] | None = None) -> dict[str, Episode]:
    eps = {} if eps is None else eps
    if not db.exists() or db.stat().st_size == 0:
        return eps
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        for ts, sess, trial, cat, detail in con.execute(
            "SELECT ts_utc, session_id, trial_id, category, detail_json FROM event ORDER BY ts_utc, id"
        ):
            try:
                rec = json.loads(detail) if detail else {}
            except ValueError:
                rec = {}
            if not isinstance(rec, dict):
                rec = {}
            rec.setdefault("category", cat)
            hint = sess or (f"trial:{trial}" if trial is not None else None)
            ingest_record(eps, rec, episode_hint=str(hint) if hint else None, ts=ts)
    except sqlite3.Error:
        pass
    finally:
        con.close()
    return eps


def collect_episodes(
    trace_db: Path | None,
    progress_dir: Path | None,
    jsonl: list[Path] | None = None,
    tool_audit_log: Path | None = None,
) -> list[Episode]:
    eps: dict[str, Episode] = {}
    if trace_db is not None:
        load_sqlite(trace_db, eps)
    files = list(jsonl or [])
    if tool_audit_log is not None and tool_audit_log.exists():
        files.append(tool_audit_log)
    if progress_dir is not None and progress_dir.exists():
        files += sorted(progress_dir.rglob("*.jsonl"))
    load_jsonl(files, eps)
    return list(eps.values())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace-db", type=Path, default=Path("data/trace/events.sqlite"))
    ap.add_argument("--progress-dir", type=Path, default=Path("logs/progress"))
    ap.add_argument("--tool-audit-log", type=Path, default=Path("logs/tool_call_audit.jsonl"))
    ap.add_argument("--jsonl", type=Path, nargs="*", default=[])
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--mi210-decode-tps", type=float, default=90.0)
    ap.add_argument("--spec-tokens-per-call", type=int, default=32)
    a = ap.parse_args(argv)
    report = analyze(
        collect_episodes(a.trace_db, a.progress_dir, a.jsonl, a.tool_audit_log),
        mi210_decode_tps=a.mi210_decode_tps,
        spec_tokens_per_call=a.spec_tokens_per_call,
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
