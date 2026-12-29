#!/usr/bin/env python3
"""Sweep candidate thresholds over a propensity JSONL log; print IPS/SnIPS/DR JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.routing.propensity_ope import OffPolicyEvaluator, load_records  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log")
    ap.add_argument("--taus", type=float, nargs="+", required=True)
    ap.add_argument("--clip", type=float, default=20.0)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    ev = OffPolicyEvaluator(load_records(a.log), clip=a.clip, n_boot=a.n_boot, seed=a.seed)
    print(json.dumps({"results": [ev.evaluate(t) for t in a.taus]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
