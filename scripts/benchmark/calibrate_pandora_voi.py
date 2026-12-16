"""Chronological live Pandora residual calibration; legacy coverage stays explicit."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import sys

# Permit direct invocation from the repository's benchmark directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.routing.pandora_voi import Residual, inspect_policy  # noqa: E402

SCHEMA = "epyc.pandora_voi_calibration.v1"


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def calibrate(rows, *, multi_route_only: bool = False):
    if multi_route_only:
        rows = [r for r in rows if len(r.get("f_scores") or {}) > 1]
        if len(rows) < 2:
            raise ValueError("need at least 2 distinct multi-route rows for two periods")
    if len(rows) < 2 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("need distinct row identities and two periods")
    rows = sorted(rows, key=lambda r: (float(r["time"]), str(r["id"])))
    for row in rows:
        f, g = row["f_scores"], row["g_scores"]
        if not f or f.keys() != g.keys():
            raise ValueError("aligned observed vectors required")
        if not all(math.isfinite(float(v)) for scores in (f, g) for v in scores.values()):
            raise ValueError("finite scores required")
        if (
            not math.isfinite(float(row["time"]))
            or not math.isfinite(row["sidecar_latency_ms"])
            or row["sidecar_latency_ms"] < 0
        ):
            raise ValueError("finite time and nonnegative latency required")
    k = max(1, int(len(rows) * 0.6))
    while k < len(rows) and rows[k]["time"] == rows[k - 1]["time"]:
        k += 1
    if k == len(rows):
        raise ValueError("need strictly disjoint chronological periods")
    train, test = rows[:k], rows[k:]
    multi_train = [r for r in train if len(r["f_scores"]) > 1]
    fit_rows = multi_train if multi_train else train
    legacy_only = not multi_train
    samples = defaultdict(list)
    for row in fit_rows:
        for route, value in row["g_scores"].items():
            samples[route].append(value - row["f_scores"][route])
    model = {}
    legacy_raw_mu = {}
    for route, values in samples.items():
        raw_mu = mean(values)
        # Legacy single-route rows only record g[r]=1.0 on wins (winner-only censoring);
        # keep mu=0.0 so selection bias cannot shift relative route scores in inspect_policy().
        mu = 0.0 if legacy_only else raw_mu
        if legacy_only:
            legacy_raw_mu[route] = raw_mu
        sigma = max(0.05, stdev(values) if len(values) > 1 else 0.0)
        model[route] = Residual(
            mu, sigma, len(values), mean(abs(v - raw_mu) > 3 * sigma for v in values)
        )
    eligible = [r for r in test if len(r["f_scores"]) > 1]
    curves = []
    for cost in [0.005, 0.01, 0.025, 0.05, 0.10]:
        saved, disagreements, inspected = [], [], []
        for row in eligible:
            f, g = row["f_scores"], row["g_scores"]
            priors = {r: model.get(r, Residual(0, 0.25, 0, 0)) for r in f}
            decision = inspect_policy(f, priors, cost, g.__getitem__)
            opened = bool(decision.inspected)
            inspected.append(opened)
            saved.append(0.0 if opened else row["sidecar_latency_ms"])
            chosen = decision.route if opened else max(f, key=f.get)
            disagreements.append(chosen != row.get("route_g", max(g, key=g.get)))
        curves.append(
            dict(
                c_g=cost,
                evaluable_n=len(eligible),
                expected_sidecar_latency_saved_ms=mean(saved) if saved else None,
                disagreement_rate=mean(disagreements) if disagreements else None,
                inspection_fraction=mean(inspected) if inspected else None,
            )
        )
    train_ids = [str(r["id"]) for r in train]
    test_ids = [str(r["id"]) for r in test]
    assert set(train_ids).isdisjoint(test_ids)
    latency = [r["sidecar_latency_ms"] for r in test]
    return dict(
        schema=SCHEMA,
        sigma_floor=0.05,
        input_n=len(rows),
        multi_route_only=multi_route_only,
        multi_route_calibration_n=len(multi_train),
        multi_route_validation_n=len(eligible),
        calibration_n=len(train),
        validation_n=len(test),
        calibration_end=train[-1]["time"],
        validation_start=test[0]["time"],
        split_disjoint_verified=True,
        calibration_ids_sha256=hashlib.sha256("\n".join(train_ids).encode()).hexdigest(),
        validation_ids_sha256=hashlib.sha256("\n".join(test_ids).encode()).hexdigest(),
        residuals={r: vars(v) for r, v in model.items()},
        legacy_winner_only_calibration=legacy_only,
        legacy_observed_raw_mu=legacy_raw_mu,
        validation=dict(
            agreement_rate=mean(
                r.get("route_f", max(r["f_scores"], key=r["f_scores"].get))
                == r.get("route_g", max(r["g_scores"], key=r["g_scores"].get))
                for r in test
            ),
            sidecar_latency_ms=dict(
                p50=percentile(latency, 0.5), p95=percentile(latency, 0.95), mean=mean(latency)
            ),
            legacy_single_route_n=sum(len(r["f_scores"]) == 1 for r in test),
            curves=curves,
        ),
        limitations="Legacy single-route rows fit observed residuals only; policy savings and disagreement curves require full multi-route rows. Agreement measures sidecar agreement, not correctness.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-calib", type=Path, required=True)
    parser.add_argument("--output-receipt", type=Path, required=True)
    parser.add_argument("--multi-route-only", action="store_true")
    args = parser.parse_args()
    result = calibrate(
        [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()],
        multi_route_only=args.multi_route_only,
    )
    result["input"] = str(args.input)
    for path in (args.output_calib, args.output_receipt):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("input_n", "calibration_n", "validation_n")}))


if __name__ == "__main__":
    main()
