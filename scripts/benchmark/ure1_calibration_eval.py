#!/usr/bin/env python3
"""URE-1: Offline Calibration & Gate Evaluator (`scripts/benchmark/ure1_calibration_eval.py`).

Evaluates URE-1 uncertainty calibration on frozen synthetic fixtures (``--dry-run``)
or historical routing JSONL logs (``--input <path.jsonl>``), computing:
- 10-bin equal-width Expected Calibration Error (``ECE``, via ``stat_tests``)
- Brier score (raw vs calibrated)
- Abstention / escalation precision vs flat-Q baseline escalation precision
- Flat Q-band slice lift (``q_spread < flat_q_epsilon``)
- Shadow latency overhead vs baseline routing latency (``<= 10%`` ceiling)

Fail-closed ``evaluate_ure1_gate(...)`` returns:
- ``PASS_READY_FOR_SHADOW_OR_ENFORCE`` when all gates pass
- ``FAIL_ECE`` when ECE exceeds target or worsens vs raw, or eval data invalid
- ``FAIL_PRECISION`` when abstention precision does not beat baseline escalation
- ``FAIL_LATENCY`` when shadow latency overhead exceeds ``max_shadow_overhead_pct``
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.llm_primitives.stat_tests import expected_calibration_error  # noqa: E402
from src.routing.uncertainty_escalation import (  # noqa: E402
    CalibrationCertificate,
    CalibrationReport,
    TemperatureCalibrator,
    UncertaintyInputs,
    UncertaintyWeights,
    calibrate_uncertainty,
    evaluate_uncertainty_escalation,
)

PASS_VERDICT = "PASS_READY_FOR_SHADOW_OR_ENFORCE"
FAIL_ECE = "FAIL_ECE"
FAIL_PRECISION = "FAIL_PRECISION"
FAIL_LATENCY = "FAIL_LATENCY"


@dataclass(frozen=True)
class URE1GateConfig:
    """Thresholds and evaluation settings for the URE-1 promotion gate."""

    ece_target: float = 0.06
    min_precision_lift: float = 0.0
    max_shadow_overhead_pct: float = 10.0
    baseline_routing_latency_ms: float = 10.0
    n_bins: int = 10
    method: str = "auto"
    conformal_alpha: float = 0.10
    allow_sharpening: bool = False
    eval_fraction: float = 0.30


@dataclass(frozen=True)
class URE1GateResult:
    """Structured URE-1 offline calibration and gate evaluation output."""

    verdict: str
    passed: bool
    failed_gates: tuple[str, ...]
    method: str
    n_total: int
    n_eval: int
    ece_raw: float
    ece_calibrated: float
    ece_target: float
    brier_raw: float
    brier_calibrated: float
    abstention_precision: float
    baseline_escalation_precision: float
    abstention_precision_lift: float
    flat_q_slice_count: int
    flat_q_baseline_precision: float
    flat_q_ure1_precision: float
    flat_q_precision_lift: float
    mean_shadow_latency_ms: float
    p95_shadow_latency_ms: float
    shadow_latency_overhead_pct: float
    certificate: CalibrationCertificate
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "passed": self.passed,
            "failed_gates": list(self.failed_gates),
            "method": self.method,
            "n_total": self.n_total,
            "n_eval": self.n_eval,
            "ece_raw": round(self.ece_raw, 6),
            "ece_calibrated": round(self.ece_calibrated, 6),
            "ece_target": round(self.ece_target, 6),
            "brier_raw": round(self.brier_raw, 6),
            "brier_calibrated": round(self.brier_calibrated, 6),
            "abstention_precision": round(self.abstention_precision, 6),
            "baseline_escalation_precision": round(self.baseline_escalation_precision, 6),
            "abstention_precision_lift": round(self.abstention_precision_lift, 6),
            "flat_q_slice": {
                "count": self.flat_q_slice_count,
                "baseline_precision": round(self.flat_q_baseline_precision, 6),
                "ure1_precision": round(self.flat_q_ure1_precision, 6),
                "precision_lift": round(self.flat_q_precision_lift, 6),
            },
            "latency": {
                "mean_shadow_latency_ms": round(self.mean_shadow_latency_ms, 6),
                "p95_shadow_latency_ms": round(self.p95_shadow_latency_ms, 6),
                "shadow_latency_overhead_pct": round(self.shadow_latency_overhead_pct, 6),
            },
            "certificate": self.certificate.to_dict(),
            "reasons": list(self.reasons),
        }


def _finite(val: float | None) -> bool:
    return val is not None and not isinstance(val, bool) and math.isfinite(float(val))


def evaluate_ure1_gate(
    report: CalibrationReport | None = None,
    *,
    config: URE1GateConfig | None = None,
    ece_raw: float | None = None,
    ece_calibrated: float | None = None,
    brier_raw: float | None = None,
    brier_calibrated: float | None = None,
    abstention_precision: float | None = None,
    baseline_precision: float | None = None,
    mean_shadow_latency_ms: float | None = None,
    p95_shadow_latency_ms: float | None = None,
    shadow_overhead_pct: float | None = None,
    flat_q_slice_count: int = 0,
    flat_q_baseline_precision: float = 0.0,
    flat_q_ure1_precision: float = 0.0,
    n_total: int | None = None,
    n_eval: int | None = None,
) -> URE1GateResult:
    """Fail-closed URE-1 promotion gate evaluator.

    Verifies:
    1. Calibration ECE <= ``ece_target`` and <= ``ece_raw`` (``FAIL_ECE``).
    2. Abstention precision > baseline escalation precision (``FAIL_PRECISION``).
    3. Shadow latency overhead <= ``max_shadow_overhead_pct`` (``FAIL_LATENCY``).
    """
    cfg = config or URE1GateConfig()
    eff_n_eval = n_eval if n_eval is not None else (report.n_eval if report is not None else 0)
    eff_n_total = (
        n_total
        if n_total is not None
        else (report.n_train + report.n_cal + report.n_eval if report is not None else eff_n_eval)
    )
    eff_method = report.method if report is not None else cfg.method

    eff_ece_raw = ece_raw if ece_raw is not None else (report.raw_ece if report is not None else float("nan"))
    eff_ece_cal = (
        ece_calibrated
        if ece_calibrated is not None
        else (report.calibrated_ece if report is not None else float("nan"))
    )
    eff_brier_raw = (
        brier_raw if brier_raw is not None else (report.raw_brier if report is not None else 0.0)
    )
    eff_brier_cal = (
        brier_calibrated
        if brier_calibrated is not None
        else (report.calibrated_brier if report is not None else 0.0)
    )
    eff_abs_prec = (
        abstention_precision
        if abstention_precision is not None
        else (report.abstention_precision if report is not None else float("nan"))
    )
    eff_base_prec = (
        baseline_precision
        if baseline_precision is not None
        else (report.baseline_escalation_precision if report is not None else float("nan"))
    )
    eff_lat_ms = (
        mean_shadow_latency_ms
        if mean_shadow_latency_ms is not None
        else (report.mean_shadow_latency_us / 1000.0 if report is not None else 0.0)
    )
    eff_p95_ms = (
        p95_shadow_latency_ms
        if p95_shadow_latency_ms is not None
        else (report.p95_shadow_latency_us / 1000.0 if report is not None else eff_lat_ms)
    )
    if shadow_overhead_pct is not None:
        eff_overhead_pct = float(shadow_overhead_pct)
    else:
        denom = max(cfg.baseline_routing_latency_ms, 1e-6)
        eff_overhead_pct = (eff_lat_ms / denom) * 100.0

    failed: list[str] = []
    reasons: list[str] = []

    if (
        eff_n_eval <= 0
        or not _finite(eff_ece_raw)
        or not _finite(eff_ece_cal)
        or eff_ece_cal > cfg.ece_target
        or eff_ece_cal > eff_ece_raw + 1e-12
    ):
        failed.append(FAIL_ECE)
        reasons.append(
            f"ece_gate_failed(cal={eff_ece_cal}, raw={eff_ece_raw}, target={cfg.ece_target}, n_eval={eff_n_eval})"
        )

    if (
        not _finite(eff_abs_prec)
        or not _finite(eff_base_prec)
        or (eff_base_prec < 1.0 and eff_abs_prec <= eff_base_prec)
        or (eff_abs_prec - eff_base_prec) < cfg.min_precision_lift
    ):
        failed.append(FAIL_PRECISION)
        reasons.append(
            f"precision_gate_failed(abstention={eff_abs_prec}, baseline={eff_base_prec}, min_lift={cfg.min_precision_lift})"
        )

    if not _finite(eff_overhead_pct) or eff_overhead_pct > cfg.max_shadow_overhead_pct:
        failed.append(FAIL_LATENCY)
        reasons.append(
            f"latency_gate_failed(overhead_pct={eff_overhead_pct}, max_pct={cfg.max_shadow_overhead_pct})"
        )

    passed = len(failed) == 0
    verdict = PASS_VERDICT if passed else failed[0]
    prec_lift = (
        (eff_abs_prec - eff_base_prec)
        if (_finite(eff_abs_prec) and _finite(eff_base_prec))
        else 0.0
    )
    flat_lift = flat_q_ure1_precision - flat_q_baseline_precision

    cert = CalibrationCertificate(
        passed=passed,
        verdict=verdict,
        ece=eff_ece_cal if _finite(eff_ece_cal) else 1.0,
        ece_target=cfg.ece_target,
        raw_ece=eff_ece_raw if _finite(eff_ece_raw) else 1.0,
        brier=eff_brier_cal if _finite(eff_brier_cal) else 1.0,
        abstention_precision=eff_abs_prec if _finite(eff_abs_prec) else 0.0,
        baseline_precision=eff_base_prec if _finite(eff_base_prec) else 0.0,
        shadow_latency_overhead_pct=eff_overhead_pct if _finite(eff_overhead_pct) else 100.0,
        n_eval=eff_n_eval,
        reason="; ".join(reasons) if reasons else "all_gates_passed",
    )

    return URE1GateResult(
        verdict=verdict,
        passed=passed,
        failed_gates=tuple(failed),
        method=eff_method,
        n_total=eff_n_total,
        n_eval=eff_n_eval,
        ece_raw=eff_ece_raw if _finite(eff_ece_raw) else 1.0,
        ece_calibrated=eff_ece_cal if _finite(eff_ece_cal) else 1.0,
        ece_target=cfg.ece_target,
        brier_raw=eff_brier_raw if _finite(eff_brier_raw) else 1.0,
        brier_calibrated=eff_brier_cal if _finite(eff_brier_cal) else 1.0,
        abstention_precision=eff_abs_prec if _finite(eff_abs_prec) else 0.0,
        baseline_escalation_precision=eff_base_prec if _finite(eff_base_prec) else 0.0,
        abstention_precision_lift=prec_lift,
        flat_q_slice_count=flat_q_slice_count,
        flat_q_baseline_precision=flat_q_baseline_precision,
        flat_q_ure1_precision=flat_q_ure1_precision,
        flat_q_precision_lift=flat_lift,
        mean_shadow_latency_ms=eff_lat_ms,
        p95_shadow_latency_ms=eff_p95_ms,
        shadow_latency_overhead_pct=eff_overhead_pct if _finite(eff_overhead_pct) else 100.0,
        certificate=cert,
        reasons=tuple(reasons),
    )


def build_frozen_ure1_fixture(n: int = 480, seed: int = 20261201) -> list[dict[str, Any]]:
    """Build deterministic frozen synthetic fixture covering DAR-1 flat-Q and clear regimes."""
    rng = random.Random(seed)
    suites = ("suite_alpha", "suite_beta", "suite_gamma", "suite_delta", "suite_epsilon")
    records: list[dict[str, Any]] = []
    for idx in range(n):
        suite = suites[idx % len(suites)]
        bucket = idx % 10
        if bucket in (0, 1, 2):
            # DAR-1 flat-Q midband: point Q looks acceptable (~0.70..0.78), baseline misses,
            # orthogonal disagreement + classifier entropy signal high failure probability.
            base_q = rng.uniform(0.66, 0.78)
            q_values = [
                round(base_q, 6),
                round(base_q - rng.uniform(0.001, 0.006), 6),
                round(base_q - rng.uniform(0.002, 0.010), 6),
            ]
            disagree = 1.0 if rng.random() < 0.80 else 0.40
            clf_probs = [0.36, 0.34, 0.30] if disagree >= 0.5 else [0.55, 0.30, 0.15]
            fail_prob = 0.42 if disagree >= 0.5 else 0.22
            outcome = "failure" if rng.random() < fail_prob else "success"
            rule_act = "coder_escalation" if disagree >= 0.5 else "frontdoor"
            q_act = "frontdoor"
            q_conf = q_values[0]
            base_esc = False
        elif bucket == 3:
            # Noisy low-Q baseline trigger where flat Q is not the driver and failure rate is moderate
            q_values = [round(rng.uniform(0.42, 0.54), 6), 0.30, 0.18]
            clf_probs = [0.76, 0.16, 0.08]
            disagree = 0.0
            outcome = "failure" if rng.random() < 0.18 else "success"
            rule_act = "frontdoor"
            q_act = "frontdoor"
            q_conf = q_values[0]
            base_esc = True
        else:
            # Clear winner: wide Q spread, low entropy, unanimous agreement
            q1 = rng.uniform(0.88, 0.98)
            q_values = [round(q1, 6), round(q1 - rng.uniform(0.32, 0.55), 6), 0.12]
            clf_probs = [0.92, 0.05, 0.03]
            disagree = 0.0
            outcome = "failure" if rng.random() < 0.02 else "success"
            rule_act = "frontdoor"
            q_act = "frontdoor"
            q_conf = q1
            base_esc = False

        records.append(
            {
                "decision_source": "learned",
                "q_values": q_values,
                "q_topk": q_values,
                "q_robust_confidence": round(q_conf, 6),
                "classifier_probs": clf_probs,
                "signal_disagreement": disagree,
                "rule_action": rule_act,
                "q_action": q_act,
                "outcome": outcome,
                "label": 1.0 if outcome == "failure" else 0.0,
                "group": suite,
                "baseline_escalated": base_esc,
            }
        )
    return records


def load_jsonl_records(path: Path | str) -> list[dict[str, Any]]:
    """Load and normalize JSONL historical routing logs for URE-1 evaluation."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"JSONL input file not found: {p}")
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {p}:{line_no}: {exc}") from exc
            if not isinstance(obj, Mapping):
                raise ValueError(f"Expected JSON object at {p}:{line_no}")
            norm = dict(obj)
            if "q_topk" not in norm and "q_values" in norm:
                norm["q_topk"] = norm["q_values"]
            if "q_values" not in norm and "q_topk" in norm:
                norm["q_values"] = norm["q_topk"]
            records.append(norm)
    if not records:
        raise ValueError(f"No records loaded from {p}")
    return records


def _compute_flat_q_slice_stats(
    records: Sequence[Mapping[str, Any]],
    calibrator: Any,
    *,
    flat_q_epsilon: float = UncertaintyWeights().flat_q_epsilon,
) -> tuple[int, float, float]:
    """Evaluate baseline vs URE-1 precision on the DAR-1 flat-Q slice."""
    flat_base_labels: list[float] = []
    flat_ure_labels: list[float] = []
    flat_count = 0
    for rec in records:
        inp = UncertaintyInputs.from_mapping(rec)
        decision = evaluate_uncertainty_escalation(
            inp,
            mode="shadow",
            calibrator=calibrator,
            enabled_override=True,
        )
        is_flat = decision.flat_q_regime
        if not is_flat and inp.q_spread is not None and inp.q_spread < flat_q_epsilon:
            is_flat = True
        if not is_flat:
            continue
        flat_count += 1
        y = (
            float(rec["label"])
            if "label" in rec
            else (1.0 if str(rec.get("outcome", "")).lower() == "failure" else 0.0)
        )
        y_bin = 1.0 if y >= 0.5 else 0.0
        base_flag = bool(rec.get("baseline_escalated", False))
        if base_flag:
            flat_base_labels.append(y_bin)
        if decision.should_escalate:
            flat_ure_labels.append(y_bin)

    base_prec = sum(flat_base_labels) / len(flat_base_labels) if flat_base_labels else 0.0
    ure_prec = sum(flat_ure_labels) / len(flat_ure_labels) if flat_ure_labels else 0.0
    return flat_count, base_prec, ure_prec


def run_calibration_eval(
    records: Sequence[Mapping[str, Any]],
    *,
    config: URE1GateConfig | None = None,
) -> URE1GateResult:
    """Run full URE-1 offline calibration, flat-Q slice lift, latency, and gate check."""
    cfg = config or URE1GateConfig()
    if len(records) < 6:
        return evaluate_ure1_gate(
            None,
            config=cfg,
            n_total=len(records),
            n_eval=0,
        )

    # Score records with evaluate_uncertainty_escalation (flag-enabled shadow)
    # so raw scores and latencies reflect the exact URE-1 path.
    enriched: list[dict[str, Any]] = []
    shadow_latencies_ms: list[float] = []
    for rec in records:
        t0 = time.perf_counter_ns()
        dec = evaluate_uncertainty_escalation(
            UncertaintyInputs.from_mapping(rec),
            mode="shadow",
            enabled_override=True,
        )
        lat_ms = max(dec.latency_ms, (time.perf_counter_ns() - t0) / 1_000_000.0)
        shadow_latencies_ms.append(lat_ms)
        row = dict(rec)
        row["raw_score"] = dec.uncertainty_score
        enriched.append(row)

    report = calibrate_uncertainty(
        enriched,
        method=cfg.method,
        alpha=cfg.conformal_alpha,
        eval_fraction=cfg.eval_fraction,
        allow_sharpening=cfg.allow_sharpening,
    )

    # Recompute 10-bin ECE via canonical stat_tests and check temperature fitting
    probs_raw = [r["raw_score"] for r in enriched]
    labels = [
        1.0
        if (
            float(r["label"]) >= 0.5
            if "label" in r
            else str(r.get("outcome", "")).lower() == "failure"
        )
        else 0.0
        for r in enriched
    ]
    _ = expected_calibration_error(probs_raw, labels, n_bins=cfg.n_bins)
    if cfg.method == "temperature":
        _ = TemperatureCalibrator.fit(
            probs_raw, labels, allow_sharpening=cfg.allow_sharpening, n_bins=cfg.n_bins
        )

    flat_count, flat_base_prec, flat_ure_prec = _compute_flat_q_slice_stats(
        enriched, report.calibrator
    )

    lat_sorted = sorted(shadow_latencies_ms)
    mean_lat_ms = sum(lat_sorted) / len(lat_sorted)
    p95_idx = min(len(lat_sorted) - 1, int(math.floor(0.95 * (len(lat_sorted) - 1))))
    p95_lat_ms = lat_sorted[p95_idx]

    return evaluate_ure1_gate(
        report,
        config=cfg,
        mean_shadow_latency_ms=mean_lat_ms,
        p95_shadow_latency_ms=p95_lat_ms,
        flat_q_slice_count=flat_count,
        flat_q_baseline_precision=flat_base_prec,
        flat_q_ure1_precision=flat_ure_prec,
        n_total=len(records),
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="URE-1 Offline Calibration & Gate Evaluator",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run on deterministic frozen synthetic fixture (default when --input omitted)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional historical routing JSONL file to calibrate & evaluate",
    )
    parser.add_argument(
        "--method",
        choices=("auto", "temperature", "platt", "isotonic"),
        default="auto",
        help="Calibration method (default: auto)",
    )
    parser.add_argument(
        "--target-ece",
        type=float,
        default=0.06,
        help="Maximum allowed calibrated ECE (default: 0.06)",
    )
    parser.add_argument(
        "--baseline-routing-ms",
        type=float,
        default=10.0,
        help="Baseline routing latency in ms for shadow overhead denominator (default: 10.0)",
    )
    parser.add_argument(
        "--max-overhead-pct",
        type=float,
        default=10.0,
        help="Maximum allowed shadow latency overhead percentage (default: 10.0)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON metrics report",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON output cleanly to stdout",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = URE1GateConfig(
        ece_target=args.target_ece,
        max_shadow_overhead_pct=args.max_overhead_pct,
        baseline_routing_latency_ms=args.baseline_routing_ms,
        method=args.method,
    )
    if args.input is not None:
        records = load_jsonl_records(args.input)
        source = str(args.input)
    else:
        records = build_frozen_ure1_fixture()
        source = "frozen_synthetic_fixture"

    result = run_calibration_eval(records, config=cfg)
    payload = {"source": source, **result.to_dict()}

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload, indent=2))
    return 0 if result.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
