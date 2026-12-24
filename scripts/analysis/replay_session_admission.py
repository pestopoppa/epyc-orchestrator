#!/usr/bin/env python3
"""Replay session-admission policies on recorded (JSONL) or synthetic burst traces."""

from __future__ import annotations

import argparse
import glob
import json

from src.scheduling.session_admission_gate import (
    compare_policies,
    load_trace_jsonl,
    synthetic_burst_trace,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-glob", default="", help="recorded JSONL trace(s); synthetic if none match")
    ap.add_argument("--pool-tokens", type=int, default=120_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths = sorted(glob.glob(a.trace_glob)) if a.trace_glob else []
    traces = {p: load_trace_jsonl(p) for p in paths} or {"synthetic": synthetic_burst_trace(a.seed)}
    for name, tr in traces.items():
        print(json.dumps({"trace": name, **compare_policies(tr, a.pool_tokens)}, indent=1))


if __name__ == "__main__":
    main()
