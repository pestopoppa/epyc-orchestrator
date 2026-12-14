#!/usr/bin/env python3
"""AP-PROPOSER-GENWISE-EVAL-1: offline replay of proposer generations vs a fixed reference.

Groups journal rows by proposer era/wave, scores each generation against a fixed
reference score, reports the full series, an A/A noise band and a stop rule.
No live ports are touched.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

ERA_KEYS = ("proposer_era", "wave", "era")


def row_era(row: dict[str, Any]) -> str | None:
    for src in (row, row.get("lineage") or {}, row.get("eval_details") or {}):
        if isinstance(src, dict):
            for k in ERA_KEYS:
                if src.get(k) not in (None, ""):
                    return str(src[k])
    fp = row.get("infra_fingerprint")
    if isinstance(fp, dict) and fp.get("digest"):
        return f"fp:{str(fp['digest'])[:12]}"
    bp = row.get("baseline_pin")
    if isinstance(bp, dict):
        for k in ("autopilot_speed_era", "eval_quality_era"):
            if bp.get(k) not in (None, ""):
                return str(bp[k])
    return None


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and isinstance(r.get("quality"), (int, float)):
            rows.append(r)
    return rows


def noise_band(values: list[float], *, n_boot: int = 200, seed: int = 0, k: float = 2.0) -> dict[str, Any]:
    """A/A within-era noise: bootstrap SE of the mean widened by MAD-based sigma."""
    if len(values) < 2:
        return {"n": len(values), "mad_sigma": 0.0, "boot_se": 0.0, "half_width": 0.0}
    med = statistics.median(values)
    mad_sigma = 1.4826 * statistics.median(abs(v - med) for v in values)
    rng = random.Random(seed)
    means = [statistics.fmean(rng.choices(values, k=len(values))) for _ in range(n_boot)]
    boot_se = statistics.pstdev(means)
    return {"n": len(values), "mad_sigma": mad_sigma, "boot_se": boot_se,
            "half_width": k * max(boot_se, mad_sigma / len(values) ** 0.5)}


def evaluate(rows: list[dict[str, Any]], *, reference: float, max_consecutive: int = 2,
             order: list[str] | None = None, seed: int = 0) -> dict[str, Any]:
    groups: dict[str, list[float]] = {}
    for r in rows:
        era = row_era(r)
        if era is not None:
            groups.setdefault(era, []).append(float(r["quality"]))
    eras = [e for e in (order or list(groups)) if e in groups]
    series, consecutive, max_seen, prev = [], 0, 0, None
    for i, era in enumerate(eras):
        vals = groups[era]
        mean = statistics.fmean(vals)
        band = noise_band(vals, seed=seed)
        delta_ref = mean - reference
        # regression = drop vs previous generation exceeding that generation's noise band
        regressed = prev is not None and (prev - mean) > max(band["half_width"], 0.0)
        consecutive = consecutive + 1 if regressed else 0
        max_seen = max(max_seen, consecutive)
        series.append({"generation": i, "era": era, "n": len(vals), "mean": mean,
                       "delta_vs_reference": delta_ref, "noise_band": band,
                       "within_noise_of_reference": abs(delta_ref) <= band["half_width"],
                       "regressed": regressed, "consecutive_regressions": consecutive})
        prev = mean
    return {"reference": reference, "max_consecutive": max_consecutive, "n_generations": len(series),
            "series": series, "consecutive_regressions": consecutive,
            "max_consecutive_seen": max_seen,
            "stop_triggered": max_seen >= max_consecutive}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--journal", required=True, type=Path)
    ap.add_argument("--reference", required=True, type=float, help="fixed reference config score")
    ap.add_argument("--max-consecutive", type=int, default=2)
    ap.add_argument("--order", default="", help="comma-separated era order (default: first appearance)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    order = [x for x in a.order.split(",") if x] or None
    report = evaluate(load_rows(a.journal), reference=a.reference,
                      max_consecutive=a.max_consecutive, order=order, seed=a.seed)
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
