#!/usr/bin/env python3
"""Offline TokenArb mid-turn replay CLI -> simulated savings receipt JSON (no GPU, no HTTP)."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.routing.token_arbitrage_replay import (  # noqa: E402
    K_ATTEMPTS, THETAS, Attempt, ReplayParams, Turn, replay,
)

DEFAULT_OUT = "/mnt/raid0/llm/tmp/rtg_tokenarb_midturn_replay_receipt_20261231.json"
SERVERS = ("mi210-0", "mi210-1", "epyc-0")


def _lp(top1: float) -> list[float]:
    rest = (1.0 - top1) / 19
    return [math.log(top1)] + [math.log(rest)] * 19


def synth_turns(n: int, seed: int) -> list[Turn]:
    rng = random.Random(seed)
    turns = []
    for _ in range(n):
        total = rng.randint(150, 600)
        conf_at = rng.randint(70, total - 20)
        lps = [_lp(rng.uniform(0.3, 0.7)) if i < conf_at else _lp(rng.uniform(0.995, 0.9999))
               for i in range(total)]
        atts = []
        for j in range(K_ATTEMPTS):
            r = rng.random()
            ntok = rng.randint(20, 120)
            if r < 0.08:
                toks, term = ["x"] * ntok, False  # degenerate loop
            elif r < 0.15:
                toks, term = ["foo(", "1"] * (ntok // 2), False
            elif r < 0.25:
                toks, term = ["(", "bad"], True  # parser failure
            else:
                toks, term = ["print", "(", "'ok'", ")"], True
            atts.append(Attempt(toks, term, ntok * 0.008 * rng.uniform(0.8, 1.4), SERVERS[j]))
        turns.append(Turn(lps, total, atts))
    return turns


def build_receipt(n: int, seed: int) -> dict:
    turns = synth_turns(n, seed)
    p = ReplayParams()
    return {
        "task": "RTG-TOKENARB-MIDTURN-REPLAY-1",
        "mode": "offline_simulation_synthetic_traces",
        "seed": seed, "turns": n, "k": K_ATTEMPTS, "window": 64,
        "params": vars(p),
        "frontier_only": replay(turns, None, p),
        "thetas": {str(t): replay(turns, t, p) for t in THETAS},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--turns", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261231)
    a = ap.parse_args(argv)
    receipt = build_receipt(a.turns, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(receipt, indent=2, sort_keys=True))
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
