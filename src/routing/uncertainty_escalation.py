"""URE-1: Calibrated decision-uncertainty signal for orthogonal escalation.

Computes a composite routing decision-uncertainty estimate orthogonal to the
point Q-value so high-uncertainty decisions can trigger escalation even when
point Q-estimates appear nominal (e.g. DAR-1 near-uniform Q bands).

Signal families:
    (a) Routing classifier entropy, top-2 probability margin, and optional
        MC-dropout predictive variance.
    (b) Q-value dispersion (range spread, IQR, top-2 margin, selection margin,
        and explicit flat-Q-band detection).
    (c) Split-conformal abstention non-conformity score and finite-sample
        p-value against a held-out calibration set.
    (d) Cross-signal disagreement across rule router, classifier, Q-scorer,
        and optional graph/verifier verdicts.

Calibration & gates:
    ``calibrate_uncertainty(...)`` fits temperature scaling (refusing
    sharpening ``T < 1.0`` by default per URE-1 calibration-split policy),
    Platt logistic calibration, or isotonic (PAVA) calibration on held-out
    splits and reports 10-bin ECE, AUROC, Brier score, abstention precision vs
    baseline escalation precision, conformal coverage, and shadow latency in
    microseconds.

Shadow-mode gating:
    Runtime telemetry is strictly gated behind the default-``False`` feature
    flag ``ure_uncertainty_escalation`` (``ORCHESTRATOR_URE_UNCERTAINTY_ESCALATION``).
    When disabled, callers incur zero extra work and routing behaviour is
    byte-identical.
"""

from __future__ import annotations

import bisect
import json
import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.llm_primitives.stat_tests import expected_calibration_error, roc_auc

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URE_SHADOW_PATH = _REPO_ROOT / "data" / "trace" / "uncertainty_escalation_shadow.jsonl"

_CONF_MAP: dict[str, float] = {
    "high": 0.9,
    "medium": 0.6,
    "med": 0.6,
    "low": 0.3,
}

_EPS = 1e-6


def _clip(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if value < lo else (hi if value > hi else value)


def _logit(prob: float) -> float:
    p = _clip(float(prob), _EPS, 1.0 - _EPS)
    return math.log(p / (1.0 - p))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _percentile_sorted(sorted_vals: Sequence[float], q_pct: float) -> float:
    """Linear-interpolation percentile on an ascending sorted sequence."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = (q_pct / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _normalize_role(action: Any) -> str:
    """Strip mode suffix (`:repl`, `:react`, `:direct`) and pick primary role."""
    if not action:
        return ""
    text = str(action).split(",")[0].strip()
    if ":" in text:
        text = text.split(":", 1)[0].strip()
    return text


def _conf_to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        val = float(value)
        return val if math.isfinite(val) else None
    return _CONF_MAP.get(str(value).strip().lower())


def _extract_finite_floats(values: Any) -> list[float]:
    if values is None:
        return []
    out: list[float] = []
    for item in values:
        if item is None or isinstance(item, bool):
            continue
        try:
            val = float(item)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val):
            out.append(val)
    return out


def _extract_probs(probs: Any) -> list[float]:
    if probs is None:
        return []
    raw_iter = probs.values() if isinstance(probs, Mapping) else probs
    vals = [max(0.0, v) for v in _extract_finite_floats(raw_iter)]
    total = sum(vals)
    if total <= 0.0:
        return []
    return [v / total for v in vals]


def _compute_mc_variance(mc_dropout_probs: Any, mc_dropout_variance: Any) -> float | None:
    if mc_dropout_variance is not None and not isinstance(mc_dropout_variance, bool):
        try:
            val = float(mc_dropout_variance)
            if math.isfinite(val) and val >= 0.0:
                return val
        except (TypeError, ValueError):
            pass
    if mc_dropout_probs is None:
        return None
    rows: list[list[float]] = []
    for sample in mc_dropout_probs:
        p = _extract_probs(sample)
        if p:
            rows.append(p)
    if len(rows) < 2:
        return None
    n_classes = min(len(r) for r in rows)
    if n_classes == 0:
        return None
    n_samples = len(rows)
    total_var = 0.0
    for k in range(n_classes):
        col = [r[k] for r in rows]
        mean_k = sum(col) / n_samples
        var_k = sum((v - mean_k) ** 2 for v in col) / (n_samples - 1)
        total_var += var_k
    return total_var / n_classes


def uncertainty_escalation_enabled() -> bool:
    """Return True iff the URE-1 escalation shadow flag is enabled."""
    try:
        from src.features import features

        return bool(features().ure_uncertainty_escalation)
    except Exception:
        return False


def uncertainty_escalation_signal_enabled() -> bool:
    """Return True iff ``features().uncertainty_escalation_signal`` is enabled."""
    try:
        from src.features import features

        return bool(features().uncertainty_escalation_signal)
    except Exception:
        return False


@dataclass(frozen=True)
class UncertaintyInputs:
    """Typed orthogonal uncertainty signals for URE-1 escalation decisions."""

    classifier_probs: Mapping[str, float] | Sequence[float] | None = None
    classifier_entropy: float | None = None
    top2_margin: float | None = None
    classifier_confidence: float | str | None = None
    q_values: Sequence[float] | None = None
    q_spread: float | None = None
    q_top2_gap: float | None = None
    q_robust_confidence: float | None = None
    selection_scores: Sequence[float] | None = None
    conformal_p_value: float | None = None
    conformal_set_size: int | None = None
    mc_dropout_variance: float | None = None
    mc_dropout_probs: Sequence[Sequence[float]] | None = None
    signal_disagreement: float | None = None
    rule_action: str | None = None
    classifier_action: str | None = None
    q_action: str | None = None
    graph_action: str | None = None
    verifier_verdict: str | None = None
    decision_source: str | None = None

    @classmethod
    def from_mapping(cls, meta: Mapping[str, Any] | None) -> "UncertaintyInputs":
        """Construct ``UncertaintyInputs`` from a routing metadata mapping."""
        if not meta:
            return cls()
        return cls(
            classifier_probs=meta.get("classifier_probs"),
            classifier_entropy=meta.get("classifier_entropy"),
            top2_margin=meta.get("top2_margin", meta.get("classifier_top2_margin")),
            classifier_confidence=meta.get("classifier_confidence"),
            q_values=meta.get("q_values", meta.get("q_topk")),
            q_spread=meta.get("q_spread"),
            q_top2_gap=meta.get("q_top2_gap", meta.get("q_top2_margin")),
            q_robust_confidence=meta.get("q_robust_confidence"),
            selection_scores=meta.get("selection_scores", meta.get("selection_score_topk")),
            conformal_p_value=meta.get("conformal_p_value"),
            conformal_set_size=meta.get("conformal_set_size"),
            mc_dropout_variance=meta.get("mc_dropout_variance"),
            mc_dropout_probs=meta.get("mc_dropout_probs"),
            signal_disagreement=meta.get(
                "signal_disagreement", meta.get("cross_signal_disagreement")
            ),
            rule_action=meta.get("rule_action"),
            classifier_action=meta.get("classifier_action"),
            q_action=meta.get("q_action"),
            graph_action=meta.get("graph_action"),
            verifier_verdict=meta.get("verifier_verdict"),
            decision_source=meta.get("decision_source"),
        )


@dataclass(frozen=True)
class CalibrationCertificate:
    """Calibration certificate required before URE-1 may enter ``enforce`` mode."""

    passed: bool
    verdict: str
    ece: float
    ece_target: float
    raw_ece: float = 0.0
    brier: float = 0.0
    abstention_precision: float = 0.0
    baseline_precision: float = 0.0
    shadow_latency_overhead_pct: float = 0.0
    n_eval: int = 0
    reason: str = ""

    def is_valid_for_enforce(self) -> bool:
        """Return True iff certificate passes the ECE and verdict gates."""
        return (
            self.passed is True
            and self.verdict == "PASS_READY_FOR_SHADOW_OR_ENFORCE"
            and math.isfinite(self.ece)
            and math.isfinite(self.ece_target)
            and self.ece <= self.ece_target
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "verdict": self.verdict,
            "ece": round(self.ece, 6) if math.isfinite(self.ece) else None,
            "ece_target": round(self.ece_target, 6) if math.isfinite(self.ece_target) else None,
            "raw_ece": round(self.raw_ece, 6) if math.isfinite(self.raw_ece) else None,
            "brier": round(self.brier, 6) if math.isfinite(self.brier) else None,
            "abstention_precision": round(self.abstention_precision, 6),
            "baseline_precision": round(self.baseline_precision, 6),
            "shadow_latency_overhead_pct": round(self.shadow_latency_overhead_pct, 6),
            "n_eval": self.n_eval,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class TemperatureCalibrator:
    """Deterministic temperature-scaling calibrator refusing sharpening ``T < 1.0``."""

    temperature: float = 1.0
    unconstrained_temperature: float | None = None
    sharpening_refused: bool = False
    allow_sharpening: bool = False
    ece_before: float | None = None
    ece_after: float | None = None
    brier_before: float | None = None
    brier_after: float | None = None
    escalation_threshold: float = 0.50

    @classmethod
    def fit(
        cls,
        scores: Sequence[float],
        labels: Sequence[float],
        *,
        allow_sharpening: bool = False,
        escalation_threshold: float | None = None,
        n_bins: int = 10,
    ) -> "TemperatureCalibrator":
        """Fit temperature T deterministically on held-out calibration pairs."""
        if len(scores) != len(labels) or not scores:
            raise ValueError("scores and labels must be non-empty and of equal length")
        clean_scores: list[float] = []
        clean_labels: list[float] = []
        for s, y in zip(scores, labels):
            sf = float(s)
            yf = float(y)
            if not (math.isfinite(sf) and math.isfinite(yf)):
                raise ValueError("scores and labels must be finite")
            clean_scores.append(_clip(sf))
            clean_labels.append(1.0 if yf >= 0.5 else 0.0)

        t_eff, t_unc, refused = _fit_temperature_scaling(
            clean_scores, clean_labels, allow_sharpening=allow_sharpening
        )
        inv_t = 1.0 / max(t_eff, _EPS)
        cal_probs = [_clip(_sigmoid(_logit(s) * inv_t)) for s in clean_scores]
        ece_before = expected_calibration_error(clean_scores, clean_labels, n_bins=n_bins) or 0.0
        ece_after = expected_calibration_error(cal_probs, clean_labels, n_bins=n_bins) or 0.0
        brier_before = _brier(clean_scores, clean_labels)
        brier_after = _brier(cal_probs, clean_labels)
        if escalation_threshold is None:
            base_rate = sum(clean_labels) / len(clean_labels)
            thresh = _select_abstention_threshold(cal_probs, clean_labels, base_rate)
        else:
            thresh = _clip(float(escalation_threshold))
        return cls(
            temperature=t_eff,
            unconstrained_temperature=t_unc,
            sharpening_refused=refused,
            allow_sharpening=allow_sharpening,
            ece_before=ece_before,
            ece_after=ece_after,
            brier_before=brier_before,
            brier_after=brier_after,
            escalation_threshold=thresh,
        )

    def predict_prob(self, raw_score: float) -> float:
        """Apply temperature scaling; fail closed to ``1.0`` on non-finite input."""
        if isinstance(raw_score, bool):
            return 1.0
        try:
            val = float(raw_score)
        except (TypeError, ValueError):
            return 1.0
        if not math.isfinite(val):
            return 1.0
        score = _clip(val)
        return _clip(_sigmoid(_logit(score) / max(self.temperature, _EPS)))

    def calibrate(self, raw_score: float) -> float:
        """Alias for ``predict_prob``."""
        return self.predict_prob(raw_score)

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": round(self.temperature, 6),
            "unconstrained_temperature": (
                round(self.unconstrained_temperature, 6)
                if self.unconstrained_temperature is not None
                else None
            ),
            "sharpening_refused": self.sharpening_refused,
            "allow_sharpening": self.allow_sharpening,
            "ece_before": round(self.ece_before, 6) if self.ece_before is not None else None,
            "ece_after": round(self.ece_after, 6) if self.ece_after is not None else None,
            "brier_before": (
                round(self.brier_before, 6) if self.brier_before is not None else None
            ),
            "brier_after": round(self.brier_after, 6) if self.brier_after is not None else None,
            "escalation_threshold": round(self.escalation_threshold, 6),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TemperatureCalibrator":
        return cls(
            temperature=float(data.get("temperature", 1.0)),
            unconstrained_temperature=(
                float(data["unconstrained_temperature"])
                if data.get("unconstrained_temperature") is not None
                else None
            ),
            sharpening_refused=bool(data.get("sharpening_refused", False)),
            allow_sharpening=bool(data.get("allow_sharpening", False)),
            ece_before=(
                float(data["ece_before"]) if data.get("ece_before") is not None else None
            ),
            ece_after=float(data["ece_after"]) if data.get("ece_after") is not None else None,
            brier_before=(
                float(data["brier_before"]) if data.get("brier_before") is not None else None
            ),
            brier_after=(
                float(data["brier_after"]) if data.get("brier_after") is not None else None
            ),
            escalation_threshold=float(data.get("escalation_threshold", 0.50)),
        )


@dataclass(frozen=True)
class UncertaintyDecision:
    """Structured URE-1 escalation decision with shadow/enforce mode gating."""

    mode: str  # "off" | "shadow" | "enforce"
    should_escalate: bool
    uncertainty_score: float
    components: dict[str, float]
    latency_ms: float
    calibrated_prob: float = 0.0
    flat_q_regime: bool = False
    conformal_abstain: bool = False
    conformal_p_value: float | None = None
    conformal_set_size: int | None = None
    route_mutated: bool = False
    certificate_passed: bool = False
    fail_closed: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "should_escalate": self.should_escalate,
            "uncertainty_score": round(self.uncertainty_score, 6),
            "calibrated_prob": round(self.calibrated_prob, 6),
            "components": dict(self.components),
            "latency_ms": round(self.latency_ms, 6),
            "flat_q_regime": self.flat_q_regime,
            "conformal_abstain": self.conformal_abstain,
            "conformal_p_value": (
                round(self.conformal_p_value, 6)
                if self.conformal_p_value is not None
                else None
            ),
            "conformal_set_size": self.conformal_set_size,
            "route_mutated": self.route_mutated,
            "certificate_passed": self.certificate_passed,
            "fail_closed": self.fail_closed,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class UncertaintyWeights:
    """Weights and scale parameters for composite uncertainty scoring."""

    flat_q_spread_scale: float = 0.10
    flat_q_epsilon: float = 0.05
    top2_margin_scale: float = 0.10
    classifier_margin_scale: float = 0.35
    mc_variance_scale: float = 0.05

    w_flat_q: float = 0.24
    w_q_top2_margin: float = 0.18
    w_low_q_confidence: float = 0.24
    w_selection_margin: float = 0.10
    w_classifier_entropy: float = 0.20
    w_classifier_top2_margin: float = 0.16
    w_low_classifier_confidence: float = 0.14
    w_mc_variance: float = 0.12
    w_disagreement: float = 0.28
    w_source_prior: float = 0.08


@dataclass(frozen=True)
class UncertaintyEstimate:
    """Structured routing decision-uncertainty output."""

    raw_score: float
    calibrated_prob: float
    conformal_nonconformity: float
    conformal_p_value: float | None
    conformal_abstain: bool
    escalate_recommended: bool
    flat_q_regime: bool
    q_spread: float
    q_iqr: float
    q_top2_margin: float | None
    classifier_entropy: float | None
    classifier_top2_margin: float | None
    mc_variance: float | None
    cross_signal_disagreement: float
    disagreeing_signals: tuple[str, ...]
    n_alternatives: int
    components: dict[str, float] = field(default_factory=dict)
    shadow_latency_us: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_score": round(self.raw_score, 6),
            "calibrated_prob": round(self.calibrated_prob, 6),
            "conformal_nonconformity": round(self.conformal_nonconformity, 6),
            "conformal_p_value": (
                round(self.conformal_p_value, 6) if self.conformal_p_value is not None else None
            ),
            "conformal_abstain": self.conformal_abstain,
            "escalate_recommended": self.escalate_recommended,
            "flat_q_regime": self.flat_q_regime,
            "q_spread": round(self.q_spread, 6),
            "q_iqr": round(self.q_iqr, 6),
            "q_top2_margin": (
                round(self.q_top2_margin, 6) if self.q_top2_margin is not None else None
            ),
            "classifier_entropy": (
                round(self.classifier_entropy, 6)
                if self.classifier_entropy is not None
                else None
            ),
            "classifier_top2_margin": (
                round(self.classifier_top2_margin, 6)
                if self.classifier_top2_margin is not None
                else None
            ),
            "mc_variance": round(self.mc_variance, 6) if self.mc_variance is not None else None,
            "cross_signal_disagreement": round(self.cross_signal_disagreement, 6),
            "disagreeing_signals": list(self.disagreeing_signals),
            "n_alternatives": self.n_alternatives,
            "components": dict(self.components),
            "shadow_latency_us": round(self.shadow_latency_us, 3),
        }


@dataclass(frozen=True)
class UncertaintyCalibrator:
    """Fitted post-hoc probability + split-conformal abstention calibrator."""

    method: str = "identity"
    temperature: float = 1.0
    unconstrained_temperature: float | None = None
    sharpening_refused: bool = False
    platt_coef: float = 1.0
    platt_intercept: float = 0.0
    isotonic_x: tuple[float, ...] = ()
    isotonic_y: tuple[float, ...] = ()
    conformal_quantile: float | None = None
    conformal_alpha: float = 0.10
    conformal_scores_sorted: tuple[float, ...] = ()
    escalation_threshold: float = 0.50

    def predict_prob(self, raw_score: float) -> float:
        score = _clip(float(raw_score))
        if self.method == "identity":
            return score
        if self.method == "temperature":
            return _clip(_sigmoid(_logit(score) / max(self.temperature, _EPS)))
        if self.method == "platt":
            return _clip(_sigmoid(self.platt_coef * _logit(score) + self.platt_intercept))
        if self.method == "isotonic":
            xs = self.isotonic_x
            ys = self.isotonic_y
            if not xs or not ys:
                return score
            if score <= xs[0]:
                return _clip(ys[0])
            if score >= xs[-1]:
                return _clip(ys[-1])
            idx = bisect.bisect_right(xs, score) - 1
            idx = max(0, min(idx, len(xs) - 2))
            x0, x1 = xs[idx], xs[idx + 1]
            y0, y1 = ys[idx], ys[idx + 1]
            if x1 <= x0:
                return _clip(0.5 * (y0 + y1))
            t = (score - x0) / (x1 - x0)
            return _clip(y0 + t * (y1 - y0))
        return score

    def conformal_p_value(self, nonconformity: float) -> float | None:
        if not self.conformal_scores_sorted:
            return None
        s = float(nonconformity)
        n = len(self.conformal_scores_sorted)
        idx = bisect.bisect_left(self.conformal_scores_sorted, s)
        n_ge = n - idx
        return (1.0 + n_ge) / (n + 1.0)

    def should_abstain(self, nonconformity: float) -> bool:
        if self.conformal_quantile is None:
            return False
        return float(nonconformity) > self.conformal_quantile

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "temperature": self.temperature,
            "unconstrained_temperature": self.unconstrained_temperature,
            "sharpening_refused": self.sharpening_refused,
            "platt_coef": self.platt_coef,
            "platt_intercept": self.platt_intercept,
            "isotonic_x": list(self.isotonic_x),
            "isotonic_y": list(self.isotonic_y),
            "conformal_quantile": self.conformal_quantile,
            "conformal_alpha": self.conformal_alpha,
            "conformal_scores_count": len(self.conformal_scores_sorted),
            "escalation_threshold": self.escalation_threshold,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "UncertaintyCalibrator":
        return cls(
            method=str(data.get("method", "identity")),
            temperature=float(data.get("temperature", 1.0)),
            unconstrained_temperature=(
                float(data["unconstrained_temperature"])
                if data.get("unconstrained_temperature") is not None
                else None
            ),
            sharpening_refused=bool(data.get("sharpening_refused", False)),
            platt_coef=float(data.get("platt_coef", 1.0)),
            platt_intercept=float(data.get("platt_intercept", 0.0)),
            isotonic_x=tuple(float(v) for v in data.get("isotonic_x", ())),
            isotonic_y=tuple(float(v) for v in data.get("isotonic_y", ())),
            conformal_quantile=(
                float(data["conformal_quantile"])
                if data.get("conformal_quantile") is not None
                else None
            ),
            conformal_alpha=float(data.get("conformal_alpha", 0.10)),
            conformal_scores_sorted=tuple(
                float(v) for v in data.get("conformal_scores_sorted", ())
            ),
            escalation_threshold=float(data.get("escalation_threshold", 0.50)),
        )


@dataclass(frozen=True)
class CalibrationReport:
    """Offline calibration & gate-evaluation summary."""

    method: str
    n_train: int
    n_cal: int
    n_eval: int
    split_strategy: str
    raw_ece: float
    calibrated_ece: float
    ece_delta: float
    raw_auroc: float | None
    calibrated_auroc: float | None
    raw_brier: float
    calibrated_brier: float
    baseline_escalation_precision: float
    abstention_precision: float
    abstention_precision_lift: float
    abstention_recall: float
    abstention_rate: float
    conformal_alpha: float
    conformal_quantile: float
    conformal_empirical_coverage: float
    conformal_abstention_precision: float
    temperature: float | None
    unconstrained_temperature: float | None
    sharpening_refused: bool
    mean_shadow_latency_us: float
    p95_shadow_latency_us: float
    calibrator: UncertaintyCalibrator

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "n_train": self.n_train,
            "n_cal": self.n_cal,
            "n_eval": self.n_eval,
            "split_strategy": self.split_strategy,
            "raw_ece": round(self.raw_ece, 6),
            "calibrated_ece": round(self.calibrated_ece, 6),
            "ece_delta": round(self.ece_delta, 6),
            "raw_auroc": round(self.raw_auroc, 6) if self.raw_auroc is not None else None,
            "calibrated_auroc": (
                round(self.calibrated_auroc, 6) if self.calibrated_auroc is not None else None
            ),
            "raw_brier": round(self.raw_brier, 6),
            "calibrated_brier": round(self.calibrated_brier, 6),
            "baseline_escalation_precision": round(self.baseline_escalation_precision, 6),
            "abstention_precision": round(self.abstention_precision, 6),
            "abstention_precision_lift": round(self.abstention_precision_lift, 6),
            "abstention_recall": round(self.abstention_recall, 6),
            "abstention_rate": round(self.abstention_rate, 6),
            "conformal_alpha": round(self.conformal_alpha, 6),
            "conformal_quantile": round(self.conformal_quantile, 6),
            "conformal_empirical_coverage": round(self.conformal_empirical_coverage, 6),
            "conformal_abstention_precision": round(self.conformal_abstention_precision, 6),
            "temperature": round(self.temperature, 6) if self.temperature is not None else None,
            "unconstrained_temperature": (
                round(self.unconstrained_temperature, 6)
                if self.unconstrained_temperature is not None
                else None
            ),
            "sharpening_refused": self.sharpening_refused,
            "mean_shadow_latency_us": round(self.mean_shadow_latency_us, 3),
            "p95_shadow_latency_us": round(self.p95_shadow_latency_us, 3),
            "calibrator": self.calibrator.to_dict(),
        }


def compute_uncertainty(
    meta: Mapping[str, Any] | None = None,
    *,
    q_values: Sequence[float] | None = None,
    selection_scores: Sequence[float] | None = None,
    q_robust_confidence: float | None = None,
    classifier_probs: Mapping[str, float] | Sequence[float] | None = None,
    classifier_confidence: float | str | None = None,
    mc_dropout_probs: Sequence[Sequence[float]] | None = None,
    mc_dropout_variance: float | None = None,
    rule_action: str | None = None,
    classifier_action: str | None = None,
    q_action: str | None = None,
    graph_action: str | None = None,
    verifier_verdict: str | None = None,
    decision_source: str | None = None,
    calibrator: UncertaintyCalibrator | None = None,
    weights: UncertaintyWeights | None = None,
) -> UncertaintyEstimate:
    """Compute calibrated orthogonal routing decision-uncertainty.

    Tolerates any subset of signals being missing; never raises on malformed
    optional metadata fields.
    """
    t0 = time.perf_counter_ns()
    w = weights or UncertaintyWeights()
    m = meta or {}

    q_list = _extract_finite_floats(q_values if q_values is not None else m.get("q_topk"))
    sel_list = _extract_finite_floats(
        selection_scores if selection_scores is not None else m.get("selection_score_topk")
    )
    q_conf_raw = (
        q_robust_confidence if q_robust_confidence is not None else m.get("q_robust_confidence")
    )
    q_conf = _conf_to_float(q_conf_raw)
    if q_conf is None and len(q_list) == 1:
        q_conf = q_list[0]

    probs = _extract_probs(
        classifier_probs if classifier_probs is not None else m.get("classifier_probs")
    )
    clf_conf = _conf_to_float(
        classifier_confidence
        if classifier_confidence is not None
        else m.get("classifier_confidence")
    )
    if clf_conf is None and probs:
        clf_conf = max(probs)

    mc_var = _compute_mc_variance(
        mc_dropout_probs if mc_dropout_probs is not None else m.get("mc_dropout_probs"),
        mc_dropout_variance
        if mc_dropout_variance is not None
        else m.get("mc_dropout_variance"),
    )

    source = str(
        decision_source if decision_source is not None else (m.get("decision_source") or "")
    )
    v_verdict = str(
        verifier_verdict if verifier_verdict is not None else (m.get("verifier_verdict") or "")
    ).lower()

    components: dict[str, float] = {}
    weighted_terms: list[tuple[float, float]] = []

    # (b) Q-value dispersion / IQR / spread + flat-Q-band surfacing
    n_alt = len(q_list)
    q_spread = 0.0
    q_iqr = 0.0
    q_top2_margin: float | None = None
    flat_q_regime = False

    if n_alt >= 2:
        q_desc = sorted(q_list, reverse=True)
        q_asc = list(reversed(q_desc))
        q_spread = q_desc[0] - q_desc[-1]
        q_iqr = _percentile_sorted(q_asc, 75.0) - _percentile_sorted(q_asc, 25.0)
        q_top2_margin = q_desc[0] - q_desc[1]

        flat_spread = 1.0 - _clip(q_spread / w.flat_q_spread_scale)
        flat_iqr = 1.0 - _clip(q_iqr / max(0.5 * w.flat_q_spread_scale, _EPS))
        flat_q = 0.65 * flat_spread + 0.35 * flat_iqr
        flat_q_regime = q_spread < w.flat_q_epsilon

        margin_comp = 1.0 - _clip(q_top2_margin / w.top2_margin_scale)
        components["flat_q"] = round(flat_q, 4)
        components["q_top2_margin"] = round(margin_comp, 4)
        # Unanimous ceiling consensus (e.g. all candidates Q >= 0.95): a flat-Q
        # tie at ceiling reflects uniform success rather than DAR-1 ambiguity,
        # so dampen its risk contribution smoothly between 0.95 and 1.0.
        ceiling_scale = (
            1.0
            if q_conf is None or q_conf <= 0.95
            else max(0.05, 1.0 - (q_conf - 0.95) / 0.05 * 0.95)
        )
        weighted_terms.append((flat_q * ceiling_scale, w.w_flat_q))
        weighted_terms.append((margin_comp * ceiling_scale, w.w_q_top2_margin))

    if q_conf is not None:
        low_q = 1.0 - _clip(q_conf)
        components["low_q_confidence"] = round(low_q, 4)
        weighted_terms.append((low_q, w.w_low_q_confidence))

    if len(sel_list) >= 2:
        sel_desc = sorted(sel_list, reverse=True)
        sel_margin = sel_desc[0] - sel_desc[1]
        sel_comp = 1.0 - _clip(sel_margin / w.top2_margin_scale)
        components["selection_margin"] = round(sel_comp, 4)
        weighted_terms.append((sel_comp, w.w_selection_margin))

    # (a) Classifier entropy, top-2 margin, and optional MC-dropout variance
    clf_entropy: float | None = None
    clf_top2_margin: float | None = None
    if len(probs) >= 2:
        k = len(probs)
        entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
        clf_entropy = _clip(entropy / math.log(k))
        probs_desc = sorted(probs, reverse=True)
        clf_top2_margin = probs_desc[0] - probs_desc[1]
        clf_margin_comp = 1.0 - _clip(clf_top2_margin / w.classifier_margin_scale)
        components["classifier_entropy"] = round(clf_entropy, 4)
        components["classifier_top2_margin"] = round(clf_margin_comp, 4)
        weighted_terms.append((clf_entropy, w.w_classifier_entropy))
        weighted_terms.append((clf_margin_comp, w.w_classifier_top2_margin))
    elif clf_conf is not None:
        low_clf = 1.0 - _clip(clf_conf)
        components["low_classifier_confidence"] = round(low_clf, 4)
        weighted_terms.append((low_clf, w.w_low_classifier_confidence))

    if mc_var is not None:
        mc_comp = _clip(mc_var / w.mc_variance_scale)
        components["mc_variance"] = round(mc_comp, 4)
        weighted_terms.append((mc_comp, w.w_mc_variance))

    # (d) Cross-signal disagreement between rule / classifier / Q-scorer / graph
    r_act = _normalize_role(
        rule_action if rule_action is not None else m.get("rule_action")
    )
    c_act = _normalize_role(
        classifier_action if classifier_action is not None else m.get("classifier_action")
    )
    q_act = _normalize_role(
        q_action
        if q_action is not None
        else (
            m.get("q_action")
            or ((m.get("action_topk") or [None])[0] if m.get("action_topk") else None)
            or (
                m.get("chosen_action")
                if source in ("learned", "learned_explore", "action_outcome")
                else None
            )
        )
    )
    g_act = _normalize_role(
        graph_action if graph_action is not None else m.get("graph_action")
    )

    votes = [
        (name, role)
        for name, role in (
            ("rule", r_act),
            ("classifier", c_act),
            ("q_scorer", q_act),
            ("graph", g_act),
        )
        if role
    ]
    disagreement = 0.0
    disagreeing_signals: list[str] = []
    if len(votes) >= 2:
        total_pairs = 0
        diff_pairs = 0
        for i in range(len(votes)):
            for j in range(i + 1, len(votes)):
                total_pairs += 1
                if votes[i][1] != votes[j][1]:
                    diff_pairs += 1
                    disagreeing_signals.append(
                        f"{votes[i][0]}({votes[i][1]})!={votes[j][0]}({votes[j][1]})"
                    )
        disagreement = diff_pairs / total_pairs if total_pairs else 0.0
    if v_verdict == "reject":
        disagreement = max(disagreement, 0.75)
        disagreeing_signals.append("verifier(reject)")

    if len(votes) >= 2 or v_verdict == "reject":
        components["cross_signal_disagreement"] = round(disagreement, 4)
        weighted_terms.append((disagreement, w.w_disagreement))

    # Weak source prior
    src_prior = {
        "rules": 0.60,
        "risk_abstain_escalate": 0.75,
        "learned_explore": 0.50,
        "classifier_verifier_reject": 0.70,
    }.get(source, 0.30)
    components["source_prior"] = src_prior
    weighted_terms.append((src_prior, w.w_source_prior))

    total_w = sum(wt for _, wt in weighted_terms)
    raw_score = (
        _clip(sum(val * wt for val, wt in weighted_terms) / total_w)
        if total_w > 0.0
        else src_prior
    )

    # Flat-Q-band elevation: when Q-values are near-uniform (`q_spread < epsilon`)
    # and NOT saturated at unanimous ceiling (`q_conf < 0.95`), surface the flat-Q
    # uncertainty explicitly even when point Q alone appears acceptable.
    if flat_q_regime and (q_conf is None or q_conf < 0.95):
        raw_score = max(raw_score, 0.62 if (q_conf is None or q_conf < 0.85) else 0.55)

    # (c) Calibration & conformal abstention
    nonconformity = raw_score
    if calibrator is not None:
        calibrated_prob = calibrator.predict_prob(raw_score)
        p_val = calibrator.conformal_p_value(nonconformity)
        conf_abstain = calibrator.should_abstain(nonconformity)
        escalate_rec = conf_abstain or (calibrated_prob >= calibrator.escalation_threshold)
    else:
        calibrated_prob = raw_score
        p_val = None
        conf_abstain = False
        escalate_rec = raw_score >= 0.60

    elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
    return UncertaintyEstimate(
        raw_score=raw_score,
        calibrated_prob=calibrated_prob,
        conformal_nonconformity=nonconformity,
        conformal_p_value=p_val,
        conformal_abstain=conf_abstain,
        escalate_recommended=escalate_rec,
        flat_q_regime=flat_q_regime,
        q_spread=q_spread,
        q_iqr=q_iqr,
        q_top2_margin=q_top2_margin,
        classifier_entropy=clf_entropy,
        classifier_top2_margin=clf_top2_margin,
        mc_variance=mc_var,
        cross_signal_disagreement=disagreement,
        disagreeing_signals=tuple(disagreeing_signals),
        n_alternatives=n_alt,
        components=components,
        shadow_latency_us=elapsed_us,
    )


def assess_routing_uncertainty(
    meta: Mapping[str, Any] | None,
    *,
    calibrator: UncertaintyCalibrator | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience dict wrapper around ``compute_uncertainty`` for shadow hooks."""
    return compute_uncertainty(meta, calibrator=calibrator, **kwargs).to_dict()


def emit_uncertainty_escalation_shadow(
    meta: Mapping[str, Any],
    *,
    request_id: str | None = None,
    calibrator: UncertaintyCalibrator | None = None,
    path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Compute and optionally append one URE-1 shadow telemetry record.

    Never raises; returns the telemetry payload dict (or ``None`` on error).
    """
    try:
        est = compute_uncertainty(meta, calibrator=calibrator).to_dict()
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "decision_source": meta.get("decision_source"),
            "chosen_action": meta.get("chosen_action"),
            **est,
        }
        if path is not None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
        return rec
    except Exception:
        logger.debug("URE-1 uncertainty escalation shadow hook failed", exc_info=True)
        return None


# ── Offline Calibration Engine ──────────────────────────────────────────────


def _fit_temperature_scaling(
    scores: Sequence[float],
    labels: Sequence[float],
    *,
    allow_sharpening: bool = False,
) -> tuple[float, float, bool]:
    """Fit scalar temperature T minimizing NLL on logit(score) / T.

    Returns ``(effective_T, unconstrained_T, sharpening_refused)``.
    Per URE-1 calibration-split policy, ``T < 1.0`` (sharpening) is refused
    unless ``allow_sharpening=True``.
    """
    logits = [_logit(s) for s in scores]

    def _nll(temp: float) -> float:
        inv_t = 1.0 / max(temp, _EPS)
        total = 0.0
        for z, y in zip(logits, labels):
            p = _clip(_sigmoid(z * inv_t), 1e-12, 1.0 - 1e-12)
            total -= y * math.log(p) + (1.0 - y) * math.log(1.0 - p)
        return total / max(len(logits), 1)

    # Coarse grid + golden-section refinement on [0.05, 10.0]
    grid = [0.05 + i * (10.0 - 0.05) / 80.0 for i in range(81)]
    best_idx = min(range(len(grid)), key=lambda i: _nll(grid[i]))
    lo = grid[max(0, best_idx - 1)]
    hi = grid[min(len(grid) - 1, best_idx + 1)]
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = _nll(c), _nll(d)
    for _ in range(36):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = _nll(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = _nll(d)
    t_unconstrained = 0.5 * (lo + hi)
    sharpening_refused = False
    t_effective = t_unconstrained
    if t_unconstrained < 1.0 and not allow_sharpening:
        sharpening_refused = True
        t_effective = 1.0
    return t_effective, t_unconstrained, sharpening_refused


def _fit_platt_scaling(
    scores: Sequence[float],
    labels: Sequence[float],
    *,
    l2_reg: float = 1e-4,
    max_iter: int = 40,
) -> tuple[float, float]:
    """Fit monotone Platt scaling p = sigmoid(a * logit(score) + b)."""
    logits = [_logit(s) for s in scores]
    n = max(len(logits), 1)
    pos = sum(labels)
    neg = len(labels) - pos
    # Platt target smoothing to prevent extreme weights on separable subsets
    t_pos = (pos + 1.0) / (pos + 2.0) if pos > 0 else 0.5
    t_neg = 1.0 / (neg + 2.0) if neg > 0 else 0.5
    targets = [t_pos if y >= 0.5 else t_neg for y in labels]

    a = 1.0
    b = math.log((pos + 1.0) / (neg + 1.0)) if neg >= 0 else 0.0

    for _ in range(max_iter):
        g_a = l2_reg * a
        g_b = l2_reg * b
        h_aa = l2_reg
        h_ab = 0.0
        h_bb = l2_reg
        for z, t in zip(logits, targets):
            p = _sigmoid(a * z + b)
            diff = p - t
            w = max(p * (1.0 - p), 1e-9)
            g_a += diff * z / n
            g_b += diff / n
            h_aa += (w * z * z) / n
            h_ab += (w * z) / n
            h_bb += w / n
        det = h_aa * h_bb - h_ab * h_ab
        if det <= 1e-12:
            break
        step_a = (h_bb * g_a - h_ab * g_b) / det
        step_b = (h_aa * g_b - h_ab * g_a) / det
        a = max(0.0, a - step_a)
        b = b - step_b
        if abs(step_a) < 1e-7 and abs(step_b) < 1e-7:
            break
    return a, b


def _fit_isotonic_pava(
    scores: Sequence[float],
    labels: Sequence[float],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Fit non-decreasing isotonic calibration via Pool Adjacent Violators."""
    pairs = sorted(zip(scores, labels), key=lambda kv: kv[0])
    # Merge identical x values first
    grouped_x: list[float] = []
    grouped_y: list[float] = []
    grouped_w: list[float] = []
    for x, y in pairs:
        if grouped_x and x == grouped_x[-1]:
            w_prev = grouped_w[-1]
            grouped_y[-1] = (grouped_y[-1] * w_prev + y) / (w_prev + 1.0)
            grouped_w[-1] = w_prev + 1.0
        else:
            grouped_x.append(float(x))
            grouped_y.append(float(y))
            grouped_w.append(1.0)

    # PAVA blocks: [sum_y, sum_w, x_min, x_max]
    blocks: list[list[float]] = []
    for x, y, wt in zip(grouped_x, grouped_y, grouped_w):
        blocks.append([y * wt, wt, x, x])
        while len(blocks) >= 2:
            m1 = blocks[-2][0] / blocks[-2][1]
            m2 = blocks[-1][0] / blocks[-1][1]
            if m1 <= m2:
                break
            b2 = blocks.pop()
            b1 = blocks.pop()
            blocks.append([b1[0] + b2[0], b1[1] + b2[1], b1[2], b2[3]])

    xs: list[float] = []
    ys: list[float] = []
    for sum_y, sum_w, x_lo, x_hi in blocks:
        val = _clip(sum_y / sum_w)
        xs.append(x_lo)
        ys.append(val)
        if x_hi > x_lo:
            xs.append(x_hi)
            ys.append(val)
    return tuple(xs), tuple(ys)


def _conformal_quantile_finite_sample(scores: Sequence[float], alpha: float) -> float:
    """Finite-sample split-conformal quantile at level (1 - alpha)."""
    if not scores:
        return 1.0
    ordered = sorted(float(s) for s in scores)
    n = len(ordered)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k <= 0:
        return ordered[0]
    if k > n:
        return 1.0
    return ordered[k - 1]


def _brier(probs: Sequence[float], labels: Sequence[float]) -> float:
    if not probs:
        return 0.0
    return sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(probs)


def _split_indices(
    n: int,
    *,
    split_groups: Sequence[Any] | None,
    eval_fraction: float,
) -> tuple[list[int], list[int], list[int], str]:
    """Deterministic train / conformal-cal / eval split.

    When ``split_groups`` has >= 3 distinct groups, holds out entire groups for
    evaluation (and distinct groups for conformal calibration when possible) so
    calibration parameters never leak across same-suite items.
    """
    if split_groups is not None and len(split_groups) == n:
        unique_groups = list(dict.fromkeys(split_groups))
        if len(unique_groups) >= 3:
            # Assign entire groups greedily to match target split proportions while keeping groups disjoint
            counts = {g: sum(1 for x in split_groups if x == g) for g in unique_groups}
            ordered_groups = sorted(unique_groups, key=lambda g: (-counts[g], str(g)))
            eval_target = max(1, int(round(n * eval_fraction)))
            cal_target = max(1, int(round(n * 0.25)))
            train_groups: set[Any] = {ordered_groups[0]}
            cal_groups: set[Any] = set()
            eval_groups: set[Any] = set()
            train_n = counts[ordered_groups[0]]
            cal_n = 0
            eval_n = 0
            train_target = max(1, n - eval_target - cal_target)
            for g in ordered_groups[1:]:
                # Fill whichever bucket is farthest behind its target fraction
                deficits = [
                    ((eval_target - eval_n) / max(eval_target, 1), "eval"),
                    ((cal_target - cal_n) / max(cal_target, 1), "cal"),
                    ((train_target - train_n) / max(train_target, 1), "train"),
                ]
                _, choice = max(deficits)
                if choice == "eval":
                    eval_groups.add(g)
                    eval_n += counts[g]
                elif choice == "cal":
                    cal_groups.add(g)
                    cal_n += counts[g]
                else:
                    train_groups.add(g)
                    train_n += counts[g]
            train_idx = [i for i, g in enumerate(split_groups) if g in train_groups]
            cal_idx = [i for i, g in enumerate(split_groups) if g in cal_groups]
            eval_idx = [i for i, g in enumerate(split_groups) if g in eval_groups]
            if train_idx and cal_idx and eval_idx:
                return train_idx, cal_idx, eval_idx, "held_out_group"
            if train_idx and eval_idx:
                half = max(1, len(train_idx) // 3)
                return train_idx[half:], train_idx[:half], eval_idx, "held_out_eval_group"

    # Deterministic stride split (train / cal / eval)
    eval_n = max(1, int(round(n * eval_fraction)))
    rem = n - eval_n
    cal_n = max(1, int(round(rem * 0.30)))
    train_n = max(1, rem - cal_n)
    all_idx = list(range(n))
    train_idx = all_idx[:train_n]
    cal_idx = all_idx[train_n : train_n + cal_n]
    eval_idx = all_idx[train_n + cal_n :]
    if not eval_idx:
        eval_idx = cal_idx
    return train_idx, cal_idx, eval_idx, "sequential"


def _select_abstention_threshold(
    probs: Sequence[float],
    labels: Sequence[float],
    baseline_precision: float,
) -> float:
    """Pick probability threshold maximizing F1 subject to positive precision lift."""
    candidates = sorted({round(p, 4) for p in probs})
    if not candidates:
        return 0.50
    total_pos = sum(1 for y in labels if y >= 0.5)
    best_thresh = 0.50
    best_score = -1.0
    for thresh in candidates:
        flagged = [y for p, y in zip(probs, labels) if p >= thresh]
        if len(flagged) < max(3, int(0.02 * len(probs))):
            continue
        tp = sum(1 for y in flagged if y >= 0.5)
        prec = tp / len(flagged)
        rec = tp / max(total_pos, 1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        # Prefer thresholds that improve precision over baseline while retaining recall
        bonus = 0.25 if prec > baseline_precision else 0.0
        obj = f1 + bonus
        if obj > best_score:
            best_score = obj
            best_thresh = float(thresh)
    return best_thresh


def calibrate_uncertainty(
    records: Sequence[Mapping[str, Any]] | None = None,
    *,
    raw_scores: Sequence[float] | None = None,
    labels: Sequence[float] | None = None,
    method: str = "platt",
    alpha: float = 0.10,
    split_groups: Sequence[Any] | None = None,
    baseline_escalated: Sequence[bool] | None = None,
    eval_fraction: float = 0.30,
    allow_sharpening: bool = False,
) -> CalibrationReport:
    """Fit and evaluate offline uncertainty calibration + conformal abstention.

    Accepts either ``records`` (each containing routing signals or ``raw_score``
    plus ``label`` / ``outcome``) OR parallel ``raw_scores`` and ``labels``.
    """
    latencies_us: list[float] = []
    scores_all: list[float] = []
    labels_all: list[float] = []
    groups_all: list[Any] = []
    baseline_all: list[bool] = []

    if records is not None:
        for idx, rec in enumerate(records):
            if "raw_score" in rec:
                t0 = time.perf_counter_ns()
                s = _clip(float(rec["raw_score"]))
                latencies_us.append((time.perf_counter_ns() - t0) / 1000.0)
            else:
                est = compute_uncertainty(rec)
                s = est.raw_score
                latencies_us.append(est.shadow_latency_us)
            scores_all.append(s)

            if "label" in rec:
                y = float(rec["label"])
            elif "outcome" in rec:
                y = 1.0 if str(rec["outcome"]).lower() == "failure" else 0.0
            else:
                raise ValueError(f"Record at index {idx} missing 'label' or 'outcome'")
            labels_all.append(1.0 if y >= 0.5 else 0.0)

            if split_groups is None and "group" in rec:
                groups_all.append(rec["group"])
            if baseline_escalated is None:
                if "baseline_escalated" in rec:
                    baseline_all.append(bool(rec["baseline_escalated"]))
                else:
                    q_conf = _conf_to_float(rec.get("q_robust_confidence"))
                    if q_conf is None:
                        qs = _extract_finite_floats(rec.get("q_topk"))
                        q_conf = qs[0] if qs else None
                    baseline_all.append(q_conf is not None and q_conf < 0.5)
    elif raw_scores is not None and labels is not None:
        if len(raw_scores) != len(labels):
            raise ValueError("raw_scores and labels length mismatch")
        for s, y in zip(raw_scores, labels):
            scores_all.append(_clip(float(s)))
            labels_all.append(1.0 if float(y) >= 0.5 else 0.0)
            latencies_us.append(1.0)
    else:
        raise ValueError("Must provide either records or (raw_scores, labels)")

    n = len(scores_all)
    if n < 6:
        raise ValueError(f"Need at least 6 samples for calibration, got {n}")

    eff_groups = split_groups if split_groups is not None else (groups_all if groups_all else None)
    eff_baseline = (
        list(baseline_escalated)
        if baseline_escalated is not None
        else (baseline_all if len(baseline_all) == n else None)
    )

    train_idx, cal_idx, eval_idx, split_strategy = _split_indices(
        n, split_groups=eff_groups, eval_fraction=eval_fraction
    )

    s_train = [scores_all[i] for i in train_idx]
    y_train = [labels_all[i] for i in train_idx]
    s_cal = [scores_all[i] for i in cal_idx]
    y_cal = [labels_all[i] for i in cal_idx]
    s_eval = [scores_all[i] for i in eval_idx]
    y_eval = [labels_all[i] for i in eval_idx]

    def _fit_one(kind: str) -> UncertaintyCalibrator:
        temp_val: float = 1.0
        unconstrained_temp: float | None = None
        sharp_refused = False
        p_coef = 1.0
        p_int = 0.0
        iso_x: tuple[float, ...] = ()
        iso_y: tuple[float, ...] = ()

        if kind == "temperature":
            temp_val, unconstrained_temp, sharp_refused = _fit_temperature_scaling(
                s_train, y_train, allow_sharpening=allow_sharpening
            )
        elif kind == "platt":
            p_coef, p_int = _fit_platt_scaling(s_train, y_train)
        elif kind == "isotonic":
            iso_x, iso_y = _fit_isotonic_pava(s_train, y_train)
        elif kind != "identity":
            raise ValueError(f"Unsupported calibration method: {kind}")

        # Split-conformal calibration over safe (y == 0) calibration samples
        safe_cal_scores = [s for s, y in zip(s_cal, y_cal) if y < 0.5]
        if not safe_cal_scores:
            safe_cal_scores = list(s_cal)
        q_hat = _conformal_quantile_finite_sample(safe_cal_scores, alpha)
        sorted_cal = tuple(sorted(safe_cal_scores))

        cal = UncertaintyCalibrator(
            method=kind,
            temperature=temp_val,
            unconstrained_temperature=unconstrained_temp,
            sharpening_refused=sharp_refused,
            platt_coef=p_coef,
            platt_intercept=p_int,
            isotonic_x=iso_x,
            isotonic_y=iso_y,
            conformal_quantile=q_hat,
            conformal_alpha=alpha,
            conformal_scores_sorted=sorted_cal,
        )
        # Select escalation threshold on calibration fold (not eval fold)
        cal_probs_cal = [cal.predict_prob(s) for s in s_cal]
        if eff_baseline is not None:
            cal_flagged = [y_cal[j] for j, i in enumerate(cal_idx) if eff_baseline[i]]
            base_prec_cal = (
                sum(cal_flagged) / len(cal_flagged)
                if cal_flagged
                else (sum(y_cal) / max(len(y_cal), 1))
            )
        else:
            base_prec_cal = sum(y_cal) / max(len(y_cal), 1)
        thresh = _select_abstention_threshold(cal_probs_cal, y_cal, base_prec_cal)
        return UncertaintyCalibrator(
            method=kind,
            temperature=temp_val,
            unconstrained_temperature=unconstrained_temp,
            sharpening_refused=sharp_refused,
            platt_coef=p_coef,
            platt_intercept=p_int,
            isotonic_x=iso_x,
            isotonic_y=iso_y,
            conformal_quantile=q_hat,
            conformal_alpha=alpha,
            conformal_scores_sorted=sorted_cal,
            escalation_threshold=thresh,
        )

    if method == "auto":
        candidates = [_fit_one(k) for k in ("temperature", "platt", "isotonic")]

        def _cal_loss(c: UncertaintyCalibrator) -> tuple[float, float]:
            preds = [c.predict_prob(s) for s in s_cal]
            ece_c = expected_calibration_error(preds, y_cal, n_bins=10)
            return (ece_c if ece_c is not None else 1.0, _brier(preds, y_cal))

        calibrator = min(candidates, key=_cal_loss)
    else:
        calibrator = _fit_one(method)

    cal_eval = [calibrator.predict_prob(s) for s in s_eval]

    raw_ece = expected_calibration_error(s_eval, y_eval, n_bins=10) or 0.0
    cal_ece = expected_calibration_error(cal_eval, y_eval, n_bins=10) or 0.0
    raw_auc = roc_auc(s_eval, y_eval)
    cal_auc = roc_auc(cal_eval, y_eval)
    raw_brier = _brier(s_eval, y_eval)
    cal_brier = _brier(cal_eval, y_eval)

    # Baseline escalation precision on eval fold
    base_rate = sum(y_eval) / max(len(y_eval), 1)
    if eff_baseline is not None:
        eval_base = [eff_baseline[i] for i in eval_idx]
        flagged_base = [y for b, y in zip(eval_base, y_eval) if b]
        baseline_prec = (
            sum(flagged_base) / len(flagged_base) if flagged_base else base_rate
        )
    else:
        baseline_prec = base_rate

    # Abstention precision & recall (calibrated threshold OR conformal abstention)
    abstain_flags = [
        (p >= calibrator.escalation_threshold) or calibrator.should_abstain(s)
        for s, p in zip(s_eval, cal_eval)
    ]
    n_abstain = sum(1 for f in abstain_flags if f)
    n_pos_eval = sum(1 for y in y_eval if y >= 0.5)
    tp_abstain = sum(1 for f, y in zip(abstain_flags, y_eval) if f and y >= 0.5)
    abstention_precision = tp_abstain / n_abstain if n_abstain > 0 else baseline_prec
    abstention_recall = tp_abstain / n_pos_eval if n_pos_eval > 0 else 0.0
    abstention_rate = n_abstain / len(y_eval)

    # Conformal coverage on safe (y == 0) eval samples + conformal-only precision
    safe_eval = [s for s, y in zip(s_eval, y_eval) if y < 0.5]
    if safe_eval:
        covered = sum(1 for s in safe_eval if not calibrator.should_abstain(s))
        conf_coverage = covered / len(safe_eval)
    else:
        conf_coverage = 1.0
    conf_flagged = [y for s, y in zip(s_eval, y_eval) if calibrator.should_abstain(s)]
    conf_precision = (
        sum(conf_flagged) / len(conf_flagged) if conf_flagged else abstention_precision
    )

    lat_sorted = sorted(latencies_us)
    mean_lat = sum(lat_sorted) / len(lat_sorted)
    p95_lat = _percentile_sorted(lat_sorted, 95.0)

    return CalibrationReport(
        method=calibrator.method,
        n_train=len(train_idx),
        n_cal=len(cal_idx),
        n_eval=len(eval_idx),
        split_strategy=split_strategy,
        raw_ece=raw_ece,
        calibrated_ece=cal_ece,
        ece_delta=cal_ece - raw_ece,
        raw_auroc=raw_auc,
        calibrated_auroc=cal_auc,
        raw_brier=raw_brier,
        calibrated_brier=cal_brier,
        baseline_escalation_precision=baseline_prec,
        abstention_precision=abstention_precision,
        abstention_precision_lift=abstention_precision - baseline_prec,
        abstention_recall=abstention_recall,
        abstention_rate=abstention_rate,
        conformal_alpha=alpha,
        conformal_quantile=calibrator.conformal_quantile or 1.0,
        conformal_empirical_coverage=conf_coverage,
        conformal_abstention_precision=conf_precision,
        temperature=calibrator.temperature if calibrator.method == "temperature" else None,
        unconstrained_temperature=calibrator.unconstrained_temperature,
        sharpening_refused=calibrator.sharpening_refused,
        mean_shadow_latency_us=mean_lat,
        p95_shadow_latency_us=p95_lat,
        calibrator=calibrator,
    )


def _validate_scalar_float(
    value: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> tuple[bool, float | None, str]:
    if value is None:
        return True, None, ""
    if isinstance(value, bool):
        return False, None, f"invalid_bool:{name}"
    try:
        val = float(value)
    except (TypeError, ValueError):
        return False, None, f"invalid_type:{name}"
    if not math.isfinite(val):
        return False, None, f"non_finite:{name}"
    if lo is not None and val < lo:
        return False, None, f"out_of_range:{name}"
    if hi is not None and val > hi:
        return False, None, f"out_of_range:{name}"
    return True, val, ""


def _extract_strict_floats(values: Any, name: str) -> tuple[bool, list[float] | None, str]:
    if values is None:
        return True, None, ""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        if isinstance(values, Mapping):
            raw_items = list(values.values())
        else:
            return False, None, f"invalid_sequence:{name}"
    else:
        raw_items = list(values)
    out: list[float] = []
    for item in raw_items:
        ok, val, reason = _validate_scalar_float(item, name)
        if not ok or val is None:
            return False, None, reason or f"invalid_element:{name}"
        out.append(val)
    return True, out, ""


def _extract_strict_probs(probs: Any) -> tuple[bool, list[float] | None, str]:
    if probs is None:
        return True, None, ""
    ok, raw, reason = _extract_strict_floats(probs, "classifier_probs")
    if not ok:
        return False, None, reason
    if not raw:
        return True, [], ""
    if any(v < 0.0 for v in raw):
        return False, None, "negative_prob:classifier_probs"
    total = sum(raw)
    if total <= 0.0:
        return False, None, "zero_sum:classifier_probs"
    return True, [v / total for v in raw], ""


def _resolve_mode_and_certificate(
    requested_mode: str,
    certificate: CalibrationCertificate | None,
) -> tuple[str, bool, str]:
    norm_mode = str(requested_mode or "shadow").strip().lower()
    if norm_mode == "off":
        return "off", False, "mode_off"
    if norm_mode not in ("shadow", "enforce"):
        return "shadow", False, f"invalid_mode_downgraded:{norm_mode}"
    cert_ok = certificate is not None and certificate.is_valid_for_enforce()
    if norm_mode == "enforce":
        if cert_ok:
            return "enforce", True, ""
        return "shadow", False, "certificate_missing_or_failed"
    return "shadow", cert_ok, ""


def evaluate_uncertainty_escalation(
    inputs: UncertaintyInputs | Mapping[str, Any] | None,
    *,
    mode: str = "shadow",
    calibrator: UncertaintyCalibrator | TemperatureCalibrator | None = None,
    certificate: CalibrationCertificate | None = None,
    weights: UncertaintyWeights | None = None,
    threshold: float | None = None,
    conformal_alpha: float = 0.10,
    enabled_override: bool | None = None,
) -> UncertaintyDecision:
    """Evaluate URE-1 orthogonal uncertainty with strict flag/certificate gating.

    Invariants:
    - When ``uncertainty_escalation_signal`` is ``False`` (default), returns an
      inert ``mode="off"`` decision with zero routing mutation.
    - When enabled, defaults to ``"shadow"`` mode; ``"enforce"`` is permitted
      ONLY when ``certificate`` is present and passes the ECE/verdict gate,
      otherwise downgrades fail-closed to ``"shadow"``.
    - Missing or non-finite (NaN/Inf) inputs fail closed with
      ``uncertainty_score=1.0`` and ``should_escalate=True``.
    """
    t0 = time.perf_counter_ns()
    is_enabled = (
        uncertainty_escalation_signal_enabled()
        if enabled_override is None
        else bool(enabled_override)
    )
    if not is_enabled:
        return UncertaintyDecision(
            mode="off",
            should_escalate=False,
            uncertainty_score=0.0,
            components={},
            latency_ms=round((time.perf_counter_ns() - t0) / 1_000_000.0, 6),
            calibrated_prob=0.0,
            route_mutated=False,
            certificate_passed=False,
            fail_closed=False,
            reason="flag_off",
        )

    eff_mode, cert_ok, mode_reason = _resolve_mode_and_certificate(mode, certificate)
    if eff_mode == "off":
        return UncertaintyDecision(
            mode="off",
            should_escalate=False,
            uncertainty_score=0.0,
            components={},
            latency_ms=round((time.perf_counter_ns() - t0) / 1_000_000.0, 6),
            calibrated_prob=0.0,
            route_mutated=False,
            certificate_passed=False,
            fail_closed=False,
            reason=mode_reason,
        )

    def _fail_closed(reason: str) -> UncertaintyDecision:
        full_reason = f"{mode_reason};{reason}" if mode_reason else reason
        return UncertaintyDecision(
            mode=eff_mode,
            should_escalate=True,
            uncertainty_score=1.0,
            components={"fail_closed": 1.0},
            latency_ms=round((time.perf_counter_ns() - t0) / 1_000_000.0, 6),
            calibrated_prob=1.0,
            flat_q_regime=False,
            conformal_abstain=True,
            route_mutated=(eff_mode == "enforce"),
            certificate_passed=cert_ok,
            fail_closed=True,
            reason=full_reason,
        )

    if inputs is None:
        return _fail_closed("missing_inputs")
    inp = (
        inputs
        if isinstance(inputs, UncertaintyInputs)
        else UncertaintyInputs.from_mapping(inputs)
    )

    # Strict validation of all provided signals (NaN/Inf/invalid -> fail-closed).
    ok, probs, rsn = _extract_strict_probs(inp.classifier_probs)
    if not ok:
        return _fail_closed(rsn)
    ok, q_list, rsn = _extract_strict_floats(inp.q_values, "q_values")
    if not ok:
        return _fail_closed(rsn)
    ok, sel_list, rsn = _extract_strict_floats(inp.selection_scores, "selection_scores")
    if not ok:
        return _fail_closed(rsn)

    scalar_checks = (
        ("classifier_entropy", inp.classifier_entropy, 0.0, 1.0),
        ("top2_margin", inp.top2_margin, 0.0, 1.0),
        ("q_spread", inp.q_spread, 0.0, None),
        ("q_top2_gap", inp.q_top2_gap, 0.0, None),
        ("q_robust_confidence", inp.q_robust_confidence, None, None),
        ("conformal_p_value", inp.conformal_p_value, 0.0, 1.0),
        ("mc_dropout_variance", inp.mc_dropout_variance, 0.0, None),
        ("signal_disagreement", inp.signal_disagreement, 0.0, 1.0),
    )
    parsed: dict[str, float | None] = {}
    for name, val, lo, hi in scalar_checks:
        ok, fval, rsn = _validate_scalar_float(val, name, lo=lo, hi=hi)
        if not ok:
            return _fail_closed(rsn)
        parsed[name] = fval

    if inp.conformal_set_size is not None:
        if isinstance(inp.conformal_set_size, bool) or not isinstance(
            inp.conformal_set_size, int
        ):
            return _fail_closed("invalid_type:conformal_set_size")
        if inp.conformal_set_size < 0:
            return _fail_closed("out_of_range:conformal_set_size")

    mc_probs_valid: list[list[float]] = []
    if inp.mc_dropout_probs is not None:
        for sample in inp.mc_dropout_probs:
            ok, sp, rsn = _extract_strict_probs(sample)
            if not ok:
                return _fail_closed(rsn.replace("classifier_probs", "mc_dropout_probs"))
            if sp:
                mc_probs_valid.append(sp)

    clf_conf = _conf_to_float(inp.classifier_confidence)
    if inp.classifier_confidence is not None and clf_conf is None:
        return _fail_closed("invalid_or_non_finite:classifier_confidence")

    mc_var = parsed["mc_dropout_variance"]
    if mc_var is None and len(mc_probs_valid) >= 2:
        mc_var = _compute_mc_variance(mc_probs_valid, None)

    votes = [
        (name, role)
        for name, role in (
            ("rule", _normalize_role(inp.rule_action)),
            ("classifier", _normalize_role(inp.classifier_action)),
            ("q_scorer", _normalize_role(inp.q_action)),
            ("graph", _normalize_role(inp.graph_action)),
        )
        if role
    ]
    v_verdict = str(inp.verifier_verdict or "").strip().lower()

    has_q_signal = bool(q_list) or any(
        parsed[k] is not None for k in ("q_spread", "q_top2_gap", "q_robust_confidence")
    )
    has_clf_signal = bool(probs) or any(
        parsed[k] is not None for k in ("classifier_entropy", "top2_margin")
    ) or clf_conf is not None
    has_conf_signal = (
        parsed["conformal_p_value"] is not None or inp.conformal_set_size is not None
    )
    has_mc_signal = mc_var is not None
    has_disagree_signal = (
        parsed["signal_disagreement"] is not None
        or len(votes) >= 2
        or v_verdict == "reject"
    )
    if not (
        has_q_signal
        or has_clf_signal
        or has_conf_signal
        or has_mc_signal
        or has_disagree_signal
    ):
        return _fail_closed("missing_inputs")

    w = weights or UncertaintyWeights()
    components: dict[str, float] = {}
    weighted_terms: list[tuple[float, float]] = []

    q_conf = parsed["q_robust_confidence"]
    if q_conf is None and q_list:
        q_conf = max(q_list) if len(q_list) == 1 else sorted(q_list, reverse=True)[0]

    derived_spread: float | None = None
    derived_iqr: float | None = None
    derived_top2_gap: float | None = None
    if q_list and len(q_list) >= 2:
        q_desc = sorted(q_list, reverse=True)
        q_asc = list(reversed(q_desc))
        derived_spread = q_desc[0] - q_desc[-1]
        derived_iqr = _percentile_sorted(q_asc, 75.0) - _percentile_sorted(q_asc, 25.0)
        derived_top2_gap = q_desc[0] - q_desc[1]

    eff_spread = parsed["q_spread"] if parsed["q_spread"] is not None else derived_spread
    eff_top2_gap = (
        parsed["q_top2_gap"] if parsed["q_top2_gap"] is not None else derived_top2_gap
    )
    eff_iqr = derived_iqr if derived_iqr is not None else eff_spread

    ceiling_scale = (
        1.0
        if q_conf is None or q_conf <= 0.95
        else max(0.05, 1.0 - (q_conf - 0.95) / 0.05 * 0.95)
    )
    flat_q_regime = False
    if eff_spread is not None:
        flat_spread = 1.0 - _clip(eff_spread / w.flat_q_spread_scale)
        flat_iqr = 1.0 - _clip(
            (eff_iqr if eff_iqr is not None else eff_spread)
            / max(0.5 * w.flat_q_spread_scale, _EPS)
        )
        flat_q = 0.65 * flat_spread + 0.35 * flat_iqr
        flat_q_regime = eff_spread < w.flat_q_epsilon
        components["flat_q"] = round(flat_q, 4)
        weighted_terms.append((flat_q * ceiling_scale, w.w_flat_q))

    if eff_top2_gap is not None:
        margin_comp = 1.0 - _clip(eff_top2_gap / w.top2_margin_scale)
        components["q_top2_margin"] = round(margin_comp, 4)
        weighted_terms.append((margin_comp * ceiling_scale, w.w_q_top2_margin))

    if q_conf is not None:
        low_q = 1.0 - _clip(q_conf)
        components["low_q_confidence"] = round(low_q, 4)
        weighted_terms.append((low_q, w.w_low_q_confidence))

    if sel_list and len(sel_list) >= 2:
        sel_desc = sorted(sel_list, reverse=True)
        sel_comp = 1.0 - _clip((sel_desc[0] - sel_desc[1]) / w.top2_margin_scale)
        components["selection_margin"] = round(sel_comp, 4)
        weighted_terms.append((sel_comp, w.w_selection_margin))

    clf_entropy = parsed["classifier_entropy"]
    clf_top2 = parsed["top2_margin"]
    if probs and len(probs) >= 2:
        if clf_entropy is None:
            k = len(probs)
            ent = -sum(p * math.log(p) for p in probs if p > 0.0)
            clf_entropy = _clip(ent / math.log(k))
        if clf_top2 is None:
            p_desc = sorted(probs, reverse=True)
            clf_top2 = p_desc[0] - p_desc[1]
        if clf_conf is None:
            clf_conf = max(probs)

    if clf_entropy is not None:
        components["classifier_entropy"] = round(clf_entropy, 4)
        weighted_terms.append((clf_entropy, w.w_classifier_entropy))
    if clf_top2 is not None:
        clf_margin_comp = 1.0 - _clip(clf_top2 / w.classifier_margin_scale)
        components["classifier_top2_margin"] = round(clf_margin_comp, 4)
        weighted_terms.append((clf_margin_comp, w.w_classifier_top2_margin))
    elif clf_conf is not None and clf_entropy is None:
        low_clf = 1.0 - _clip(clf_conf)
        components["low_classifier_confidence"] = round(low_clf, 4)
        weighted_terms.append((low_clf, w.w_low_classifier_confidence))

    if mc_var is not None:
        mc_comp = _clip(mc_var / w.mc_variance_scale)
        components["mc_variance"] = round(mc_comp, 4)
        weighted_terms.append((mc_comp, w.w_mc_variance))

    p_val = parsed["conformal_p_value"]
    if p_val is not None:
        conf_risk = 1.0 - _clip(p_val)
        components["conformal_risk"] = round(conf_risk, 4)
        weighted_terms.append((conf_risk, 0.20))

    if inp.conformal_set_size is not None:
        set_sz = inp.conformal_set_size
        set_risk = 1.0 if set_sz == 0 else (0.0 if set_sz == 1 else _clip((set_sz - 1) / 3.0))
        components["conformal_set_ambiguity"] = round(set_risk, 4)
        weighted_terms.append((set_risk, 0.14))

    vote_disagreement = 0.0
    if len(votes) >= 2:
        total_pairs = 0
        diff_pairs = 0
        for i in range(len(votes)):
            for j in range(i + 1, len(votes)):
                total_pairs += 1
                if votes[i][1] != votes[j][1]:
                    diff_pairs += 1
        vote_disagreement = diff_pairs / total_pairs if total_pairs else 0.0
    if v_verdict == "reject":
        vote_disagreement = max(vote_disagreement, 0.75)

    explicit_disagreement = parsed["signal_disagreement"]
    if explicit_disagreement is not None or len(votes) >= 2 or v_verdict == "reject":
        eff_disagree = max(
            explicit_disagreement if explicit_disagreement is not None else 0.0,
            vote_disagreement,
        )
        components["cross_signal_disagreement"] = round(eff_disagree, 4)
        weighted_terms.append((eff_disagree, w.w_disagreement))

    if inp.decision_source is not None:
        src_prior = {
            "rules": 0.60,
            "risk_abstain_escalate": 0.75,
            "learned_explore": 0.50,
            "classifier_verifier_reject": 0.70,
        }.get(str(inp.decision_source), 0.30)
        components["source_prior"] = src_prior
        weighted_terms.append((src_prior, w.w_source_prior))

    total_w = sum(wt for _, wt in weighted_terms)
    raw_score = (
        _clip(sum(val * wt for val, wt in weighted_terms) / total_w)
        if total_w > 0.0
        else 1.0
    )

    # DAR-1 flat-Q-band elevation when Q-values are near-uniform and non-ceiling.
    if flat_q_regime and (q_conf is None or q_conf < 0.95):
        raw_score = max(raw_score, 0.62 if (q_conf is None or q_conf < 0.85) else 0.55)

    conf_abstain = False
    if p_val is not None and p_val <= conformal_alpha:
        conf_abstain = True
    if inp.conformal_set_size == 0:
        conf_abstain = True

    if calibrator is not None:
        calibrated_prob = calibrator.predict_prob(raw_score)
        if isinstance(calibrator, UncertaintyCalibrator):
            if p_val is None:
                p_val = calibrator.conformal_p_value(raw_score)
            conf_abstain = conf_abstain or calibrator.should_abstain(raw_score)
        eff_thresh = threshold if threshold is not None else calibrator.escalation_threshold
        should_escalate = conf_abstain or (calibrated_prob >= eff_thresh)
    else:
        calibrated_prob = raw_score
        eff_thresh = threshold if threshold is not None else 0.60
        should_escalate = conf_abstain or (raw_score >= eff_thresh)

    latency_ms = round((time.perf_counter_ns() - t0) / 1_000_000.0, 6)
    return UncertaintyDecision(
        mode=eff_mode,
        should_escalate=bool(should_escalate),
        uncertainty_score=round(_clip(raw_score), 6),
        components=components,
        latency_ms=latency_ms,
        calibrated_prob=round(_clip(calibrated_prob), 6),
        flat_q_regime=flat_q_regime,
        conformal_abstain=conf_abstain,
        conformal_p_value=p_val,
        conformal_set_size=inp.conformal_set_size,
        route_mutated=(eff_mode == "enforce" and bool(should_escalate)),
        certificate_passed=cert_ok,
        fail_closed=False,
        reason=mode_reason,
    )
