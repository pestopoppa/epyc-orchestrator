#!/usr/bin/env python3
"""Emit Interax fault-injection stress receipt (offline)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.cua.interax_work_facade import run_fault_stress  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20270101)
    p.add_argument("--out", default="/mnt/raid0/llm/tmp/ufh_interax_stress_receipt_20270101.json")
    a = p.parse_args()
    r = run_fault_stress(a.trials, a.seed)
    Path(a.out).write_text(json.dumps(r, indent=2))
    print(json.dumps({k: r[k] for k in ("trials", "passed", "pass_rate")}))
    return 0 if r["passed"] == r["trials"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
