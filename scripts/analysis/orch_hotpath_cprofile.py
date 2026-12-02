#!/usr/bin/env python3
"""In-memory cProfile of orchestrator pure-Python hot paths (no IO, no servers)."""

from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.runtime.native_hotpath_gate import (  # noqa: E402
    NATIVE_HOTPATH_GO_SHARE_PCT,
    evaluate_profile_share_gate,
)

_LABELS = ("code", "question", "tool_output", "chat")
_PAYLOADS = (
    "def f(x):\n    return x * 2\n" * 20,
    "What is the capital of France and why did it become the capital?",
    "<tool_output>" + "line of output text\n" * 200 + "</tool_output>",
    "Please summarise the following discussion in three bullet points. " * 10,
)
_LOGPROBS = [-0.1, -1.2, -2.5, -3.9, -5.0]


def _trace_lines(n: int = 50) -> list[str]:
    return [
        json.dumps(
            {
                "ts": 1_700_000_000 + i,
                "event": "Turn_Done",
                "session_id": f"s{i % 5}",
                "trial_id": i,
                "role": "frontdoor",
                "status": "ok",
                "summary": "turn complete " * 4,
            }
        )
        for i in range(n)
    ]


def _workload(lines: list[str]) -> None:
    from src.repl_environment.classifier_helpers import classify, score_uncertainty
    from src.trace.ingest_projector import _event_from

    for text in _PAYLOADS:
        classify(text, _LABELS)
    score_uncertainty(_LOGPROBS)
    for i, raw in enumerate(lines, start=1):
        _event_from(json.loads(raw), raw, "<mem>", i)


def run_profile(
    iterations: int = 200, request_wall_ms: float = 250.0, top_n: int = 15
) -> dict[str, Any]:
    iterations = max(1, int(iterations))
    lines = _trace_lines()
    _workload(lines)  # warm imports outside the profile
    prof = cProfile.Profile()
    t0 = time.perf_counter()
    prof.enable()
    for _ in range(iterations):
        _workload(lines)
    prof.disable()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    raw = pstats.Stats(prof).stats  # type: ignore[attr-defined]
    total_tt = sum(v[2] for v in raw.values()) or 1e-12
    rows = [
        (fname, func, nc, tt, ct) for (fname, _ln, func), (_cc, nc, tt, ct, _c) in raw.items()
    ]
    rows.sort(key=lambda r: (r[4], r[3]), reverse=True)
    hotspots = []
    for fname, func, nc, tt, ct in rows[:top_n]:
        per_req_ms = ct * 1000.0 / iterations
        hotspots.append(
            {
                "function": func,
                "file": fname,
                "calls": nc,
                "tottime_ms": round(tt * 1000.0, 4),
                "cumtime_ms": round(ct * 1000.0, 4),
                "share_of_profile_pct": round(100.0 * ct / total_tt, 3),
                "share_of_request_wall_pct": round(100.0 * per_req_ms / request_wall_ms, 4),
            }
        )
    per_req_total = total_tt * 1000.0 / iterations
    gate = evaluate_profile_share_gate(
        [
            {"function": h["function"], "share_pct": h["share_of_request_wall_pct"]}
            for h in hotspots
        ],
        threshold_pct=NATIVE_HOTPATH_GO_SHARE_PCT,
    )
    return {
        "iterations": iterations,
        "request_wall_ms": request_wall_ms,
        "profiled_wall_ms": round(wall_ms, 3),
        "total_python_ms_per_request": round(per_req_total, 5),
        "python_share_of_request_wall_pct": round(100.0 * per_req_total / request_wall_ms, 4),
        "top_hotspots": hotspots,
        "gate_verdict": gate["verdict"],
        "gate": {k: gate[k] for k in ("threshold_pct", "top_share_pct")},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--request-wall-ms", type=float, default=250.0)
    ap.add_argument("--output", default=None)
    args = ap.parse_args(argv)
    out = json.dumps(run_profile(args.iterations, args.request_wall_ms), indent=2)
    if args.output:
        Path(args.output).write_text(out + "\n", encoding="utf-8")
    else:
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
