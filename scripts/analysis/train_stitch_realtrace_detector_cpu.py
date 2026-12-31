#!/usr/bin/env python3
"""CPU-only trainer/benchmark -> receipt JSON. Zero GPU, zero network."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.routing import stitch_realtrace_detector as d  # noqa: E402

RECEIPT = "/mnt/raid0/llm/tmp/rtg_stitch_realtrace_receipt_20261231.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=RECEIPT)
    ap.add_argument("--max-tasks", type=int, default=1500)
    ap.add_argument("--hidden-dim", type=int, default=850)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--fixture", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    trajs = [] if a.fixture else d.load_trajectories(max_tasks=a.max_tasks)
    src = "real_progress_logs"
    if len({t["label"] for t in trajs}) < 2 or len(trajs) < 20:
        trajs, src = d.fixture_trajectories(), "fixture"
    res = {}
    for name in ("positional", "gbdt", "seq"):
        r = d.kfold_evaluate(trajs, name, k=a.k, hidden_dim=a.hidden_dim)
        r["inference_ms_single_core"] = d.benchmark_latency_ms(name, trajs[:200], a.hidden_dim)
        res[name] = r
    n_in = 3 * len(d.FEATURES)
    receipt = {"source": src, "n_trajectories": len(trajs),
               "n_failures": sum(t["label"] for t in trajs), "alphas": [0.05, 0.10],
               "seq_params": d.mlp_param_count(n_in, a.hidden_dim),
               "models": res, "cost_cu": 0.0, "wall_s": round(time.time() - t0, 1)}
    Path(a.out).write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt)[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
