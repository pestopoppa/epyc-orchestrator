#!/usr/bin/env python3
"""Instant-mock orchestrator overhead benchmark; writes a JSON receipt."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.hygiene.hermes_parity_and_redact import run_overhead_benchmark  # noqa: E402

DEFAULT_OUT = "/mnt/raid0/llm/tmp/orch_hermes_overhead_receipt_20270101.json"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    res = run_overhead_benchmark(a.iterations)
    res["receipt"] = "ORCH-HERMES-OVERHEAD-PARITY-AND-REDACT-1"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
