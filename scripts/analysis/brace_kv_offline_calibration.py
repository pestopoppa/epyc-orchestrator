#!/usr/bin/env python3
"""Offline BRACE-KV calibration + held-out KV-savings vs tail-loss receipt."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.routing.brace_kv_selector import (  # noqa: E402
    FULL_KEEP, KEEP_GRID, BraceKVSelector, evaluate, extract_features,
)

DATA = Path("/mnt/raid0/llm/views/epyc-inference-research-main/data")
OUT = Path("/mnt/raid0/llm/tmp/brace_kv_calibration_receipt.json")


def synthetic_grid(n: int = 4000, seed: int = 0):
    """Deterministic synthetic GateSight grid: difficulty rises with a feature, keep lowers score."""
    rng = np.random.default_rng(seed)
    prompts, scores = [], []
    for i in range(n):
        hard = rng.random()
        words = int(20 + 400 * rng.random())
        text = " ".join(f"w{int(rng.integers(0, 50 + int(300 * hard)))}" for _ in range(words))
        if hard > 0.6:
            text += " " + "".join(str(int(d)) for d in rng.integers(0, 10, 30)) + "?"
        s = {}
        for k in KEEP_GRID:
            drop = max(0.0, (1 - k) * (40 * hard - 8)) + rng.normal(0, 0.4)
            s[k] = 100.0 - (0.0 if k == FULL_KEEP else max(drop, 0.0))
        prompts.append((text, words))
        scores.append(s)
    return prompts, scores


def load_logs():
    """Real Qwen4 items give only partial grids (keeps 0.5/0.8); returns (prompts, scores, partial)."""
    prompts, scores, partial = [], [], False
    for p in sorted(DATA.glob("s4-colab-gatesight-qwen*/KVC-GATESIGHT-*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        for it in d.get("stage3", {}).get("items", []):
            arms = it.get("arms", {})
            if "full" not in arms or "gatesight_max@0.5" not in arms:
                continue
            s = {FULL_KEEP: 100.0 * float(arms["full"]["strict"])}
            for k in KEEP_GRID[:-1]:
                a = arms.get(f"gatesight_max@{k}")
                if a is not None:
                    s[k] = 100.0 * float(a["strict"])
            if len(s) < len(KEEP_GRID):
                partial = True
            prompts.append((f"{it.get('kind', '')} {it['id']}", it.get("prefix_tokens")))
            scores.append(s)
    return prompts, scores, partial


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--beta", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    prompts, scores, partial = load_logs()
    source = "gatesight_logs"
    if partial or len(prompts) < 30:
        n_real = len(prompts)
        prompts, scores = synthetic_grid(seed=a.seed)
        source = f"synthetic_fixture(real_items_partial={n_real})"
    X = np.stack([extract_features(t, n) for t, n in prompts])
    idx = np.random.default_rng(a.seed).permutation(len(X))
    f, c = len(X) // 2, 3 * len(X) // 4
    parts = [idx[:f], idx[f:c], idx[c:]]
    pick = lambda ix: (X[ix], [scores[i] for i in ix])  # noqa: E731
    sel = BraceKVSelector(alpha=a.alpha, beta=a.beta).fit_certify(*pick(parts[0]), *pick(parts[1]))
    receipt = {
        "source": source, "alpha": a.alpha, "beta": a.beta, "delta": sel.delta,
        "splits": [len(p) for p in parts],
        "heldout": evaluate(sel, *pick(parts[2])),
        "rules": {str(k): {"threshold": r.threshold, "n_released": r.n_released,
                           "ua_upper": r.ua_upper, "tail_upper": r.tail_upper}
                  for k, r in sel.rules.items()},
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt["heldout"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
