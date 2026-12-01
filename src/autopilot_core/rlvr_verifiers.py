"""Typed deterministic RLVR verifiers for EvalTower T0/T1/T2 (W-23 / AP-27).

Formalizes EvalTower T0/T1/T2 ``EvalResult`` and ``QuestionResult`` records as
deterministic verification functions returning bounded scalar + decomposed
``RLVRRewardSignal`` payloads with reproducible SHA-256 input/output digests and
a fail-closed reliability/infra-error mask.

Gated behind the default-off ``autopilot_rlvr_verifiers`` feature flag when
attached to SafetyGate / AutoPilot journal pipelines so flag-off preserves 100%
byte-identical legacy behavior.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from src.autopilot_core.rlvr_tiers import (
    T0_SUCCESS_ACCURACY,
    T0_SUCCESS_RELIABILITY,
    _as_float,
    _calibration_component,
    _calibration_domain_capable,
    _clamp01,
    _confidence_is_real,
    _discrimination_component,
    _finite,
    spec_for_rlvr_tier,
)

RLVR_VERIFIER_SCHEMA_VERSION = "ap27_rlvr_verifier_v1"
AUTOPILOT_RLVR_VERIFIERS_ENV = "AUTOPILOT_RLVR_VERIFIERS"

_INFRA_DISPOSITIONS = frozenset({"infra_failed", "scoring_failed"})


def rlvr_verifiers_enabled() -> bool:
    """Return True when ``autopilot_rlvr_verifiers`` is enabled (default False).

    Checks the runtime overlay (``src.flag_env``) first when explicitly present
    via env/runtime_flags.json, then falls back to ``src.features.features()``.
    Fails closed (False) if the feature registry is unavailable.
    """
    try:
        from src.flag_env import flag_env

        raw = flag_env().get(AUTOPILOT_RLVR_VERIFIERS_ENV)
        if raw is not None:
            return str(raw).strip().lower() in {"1", "true", "yes", "on"}
    except Exception:
        raw = os.environ.get(AUTOPILOT_RLVR_VERIFIERS_ENV)
        if raw is not None:
            return str(raw).strip().lower() in {"1", "true", "yes", "on"}
    try:
        from src.features import features

        return bool(features().autopilot_rlvr_verifiers)
    except Exception:
        return False


@dataclass(frozen=True)
class RLVRVerifierConfig:
    """Deterministic thresholds and weights for EvalTower RLVR verification."""

    reliability_floor: float = 0.8
    max_infra_failures: int = 0
    t0_success_accuracy: float = T0_SUCCESS_ACCURACY
    t0_success_reliability: float = T0_SUCCESS_RELIABILITY
    t1_quality_floor: float = 1.0
    regression_tolerance: float = 0.05
    per_suite_regression_floor: float = 0.1
    regression_penalty_weight: float = 0.50
    baseline_speed_tps: float | None = None


@dataclass(frozen=True)
class RLVRRewardComponents:
    """Decomposed bounded [0, 1] verification components."""

    quality: float
    speed: float
    reliability: float
    infra_mask: float
    regression_penalty: float
    calibration: float = 0.0
    discrimination: float = 0.0
    process_integrity: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "quality": self.quality,
            "speed": self.speed,
            "reliability": self.reliability,
            "infra_mask": self.infra_mask,
            "regression_penalty": self.regression_penalty,
            "calibration": self.calibration,
            "discrimination": self.discrimination,
            "process_integrity": self.process_integrity,
        }


@dataclass(frozen=True)
class RLVRRewardSignal:
    """Deterministic RLVR verification output for an EvalTower result."""

    schema_version: str
    tier: int
    verifier_name: str
    reward_signal: str
    scalar_reward: float
    passed: bool
    fail_closed_masked: bool
    mask_reasons: tuple[str, ...]
    components: RLVRRewardComponents
    blockers: tuple[str, ...]
    question_count: int
    scored_count: int
    infra_failed_count: int
    task_failed_count: int
    scoring_failed_count: int
    input_digest: str
    output_digest: str

    def _body_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "tier": self.tier,
            "verifier_name": self.verifier_name,
            "reward_signal": self.reward_signal,
            "scalar_reward": self.scalar_reward,
            "passed": self.passed,
            "fail_closed_masked": self.fail_closed_masked,
            "mask_reasons": list(self.mask_reasons),
            "components": self.components.as_dict(),
            "blockers": list(self.blockers),
            "question_count": self.question_count,
            "scored_count": self.scored_count,
            "infra_failed_count": self.infra_failed_count,
            "task_failed_count": self.task_failed_count,
            "scoring_failed_count": self.scoring_failed_count,
            "input_digest": self.input_digest,
        }

    def as_dict(self) -> dict[str, Any]:
        payload = self._body_dict()
        payload["output_digest"] = self.output_digest
        return payload


def _attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _canonical_json_value(value: Any) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "__nonfinite__:nan"
        if math.isinf(value):
            return "__nonfinite__:inf" if value > 0 else "__nonfinite__:-inf"
        return round(value, 12)
    if isinstance(value, Mapping):
        return {str(k): _canonical_json_value(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonical_json_value(v) for v in value]
    return str(value)


def _sha256_canonical(payload: Any) -> str:
    encoded = json.dumps(
        _canonical_json_value(payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_question_row(row: Any) -> dict[str, Any]:
    qid = str(_attr_or_key(row, "qid", "") or _attr_or_key(row, "question_id", "") or "").strip()
    suite = str(_attr_or_key(row, "suite", "") or "").strip()
    correct = bool(_attr_or_key(row, "correct", False))
    error = _attr_or_key(row, "error", None)
    error_str = str(error) if error else None
    disposition = str(_attr_or_key(row, "disposition", "") or "").strip()
    if not disposition:
        disposition = "infra_failed" if error_str else "scored"
    partial = bool(_attr_or_key(row, "partial", False))
    degraded = bool(_attr_or_key(row, "degraded", False))
    exogenous_unrecovered = bool(_attr_or_key(row, "exogenous_unrecovered", False))
    tokens_generated = int(_attr_or_key(row, "tokens_generated", 0) or 0)
    elapsed_s = _attr_or_key(row, "elapsed_s", None)
    if elapsed_s is None:
        latency_ms = _attr_or_key(row, "latency_ms", None)
        elapsed_s = (_as_float(latency_ms, 0.0) / 1000.0) if latency_ms is not None else 0.0
    else:
        elapsed_s = _as_float(elapsed_s, 0.0)
    confidence = _attr_or_key(row, "confidence", None)
    confidence_val = _as_float(confidence, math.nan) if confidence is not None else None
    confidence_source = str(_attr_or_key(row, "confidence_source", "") or "")
    return {
        "qid": qid,
        "suite": suite,
        "correct": correct,
        "error": error_str,
        "disposition": disposition,
        "partial": partial,
        "degraded": degraded,
        "exogenous_unrecovered": exogenous_unrecovered,
        "tokens_generated": tokens_generated,
        "elapsed_s": elapsed_s,
        "confidence": confidence_val,
        "confidence_source": confidence_source,
    }


def _extract_question_rows(result: Any, explicit_rows: Sequence[Any] | None) -> list[dict[str, Any]]:
    raw = explicit_rows if explicit_rows is not None else _attr_or_key(result, "question_results", None)
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, Mapping) or hasattr(item, "question_id") or hasattr(item, "qid"):
            out.append(_normalize_question_row(item))
    return out


def _extract_baseline(baseline: Any, tier: int, config: RLVRVerifierConfig) -> dict[str, Any]:
    if baseline is None:
        return {
            "quality": None,
            "speed": config.baseline_speed_tps,
            "per_suite_quality": {},
        }
    by_tier = _attr_or_key(baseline, "baselines_by_tier", None)
    if isinstance(by_tier, Mapping) and tier in by_tier and by_tier[tier] is not None:
        base_q = _as_float(by_tier[tier], math.nan)
    else:
        raw_q = _attr_or_key(baseline, "quality", None)
        base_q = _as_float(raw_q, math.nan) if raw_q is not None else None

    suite_by_tier = _attr_or_key(baseline, "per_suite_quality_by_tier", None)
    if isinstance(suite_by_tier, Mapping) and isinstance(suite_by_tier.get(tier), Mapping):
        raw_suites = suite_by_tier[tier]
    else:
        raw_suites = _attr_or_key(baseline, "per_suite_quality", {})
    suites: dict[str, float] = {}
    if isinstance(raw_suites, Mapping):
        for k, v in raw_suites.items():
            fv = _as_float(v, math.nan)
            if _finite(fv):
                suites[str(k)] = fv

    base_speed = config.baseline_speed_tps
    if base_speed is None:
        for key in ("frontdoor_speed", "speed"):
            raw_s = _attr_or_key(baseline, key, None)
            if raw_s is not None:
                fs = _as_float(raw_s, math.nan)
                if _finite(fs) and fs > 0.0:
                    base_speed = fs
                    break
    return {
        "quality": base_q if (base_q is not None and _finite(base_q)) else None,
        "speed": base_speed,
        "per_suite_quality": suites,
    }


def _verifier_name_for_tier(tier: int) -> str:
    if tier == 0:
        return "t0_binary_sentinel_verifier"
    if tier == 1:
        return "t1_calibrated_continuous_verifier"
    return "t2_process_attributed_verifier"


def _row_counts(
    result: Any,
    rows: list[dict[str, Any]],
) -> tuple[int, int, int, int, bool]:
    infra_failed = int(_attr_or_key(result, "infra_failed_count", 0) or 0)
    task_failed = int(_attr_or_key(result, "task_failed_count", 0) or 0)
    scoring_failed = int(_attr_or_key(result, "scoring_failed_count", 0) or 0)
    exog_unrec = int(_attr_or_key(result, "n_exogenous_unrecovered", 0) or 0)

    row_infra = 0
    row_task = 0
    row_scoring = 0
    row_scored = 0
    row_exog = False
    for row in rows:
        disp = row["disposition"]
        if row["exogenous_unrecovered"]:
            row_exog = True
        if disp == "infra_failed" or (row["error"] and disp != "task_failed" and disp != "scoring_failed"):
            row_infra += 1
        elif disp == "scoring_failed":
            row_scoring += 1
        elif disp == "task_failed":
            row_task += 1
        else:
            row_scored += 1

    infra_failed = max(infra_failed, row_infra)
    task_failed = max(task_failed, row_task)
    scoring_failed = max(scoring_failed, row_scoring)
    scored_count = row_scored if rows else int(_attr_or_key(result, "n_questions", 0) or 0)
    return scored_count, infra_failed, task_failed, scoring_failed, (exog_unrec > 0 or row_exog)


def _process_integrity_from_rows(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    clean = 0
    for row in rows:
        if (
            row["error"]
            or row["partial"]
            or row["degraded"]
            or row["exogenous_unrecovered"]
            or row["disposition"] in _INFRA_DISPOSITIONS
        ):
            continue
        clean += 1
    return round(clean / len(rows), 6)


def _compute_regression_penalty(
    *,
    quality_raw: float,
    per_suite_quality: Mapping[str, Any],
    baseline_info: Mapping[str, Any],
    config: RLVRVerifierConfig,
) -> float:
    overall_pen = 0.0
    base_q = baseline_info.get("quality")
    if base_q is not None and _finite(base_q) and base_q > 0.0 and _finite(quality_raw):
        rel_drop = (base_q - quality_raw) / base_q
        if rel_drop > config.regression_tolerance:
            overall_pen = _clamp01(rel_drop)

    suite_pen = 0.0
    base_suites = baseline_info.get("per_suite_quality") or {}
    if isinstance(per_suite_quality, Mapping) and isinstance(base_suites, Mapping):
        for suite, cand_val in per_suite_quality.items():
            if suite not in base_suites:
                continue
            cand_q = _as_float(cand_val, math.nan)
            base_suite_q = _as_float(base_suites[suite], math.nan)
            if not (_finite(cand_q) and _finite(base_suite_q)):
                continue
            drop = base_suite_q - cand_q
            if drop > config.per_suite_regression_floor:
                suite_pen = max(suite_pen, _clamp01(drop / 3.0))

    return round(_clamp01(max(overall_pen, suite_pen)), 6)


class EvalTowerRLVRVerifier:
    """Formal deterministic RLVR verification interface for EvalTower T0/T1/T2."""

    def __init__(self, config: RLVRVerifierConfig | None = None) -> None:
        self.config = config or RLVRVerifierConfig()

    def verify(
        self,
        result: Any,
        *,
        question_results: Sequence[Any] | None = None,
        baseline: Any = None,
        tier: int | None = None,
    ) -> RLVRRewardSignal:
        """Verify an EvalResult / QuestionResult payload into a bounded RLVRRewardSignal."""
        raw_tier = _attr_or_key(result, "tier", 0) if tier is None else tier
        tier_i = int(raw_tier or 0)
        if tier_i < 0:
            raise ValueError(f"EvalTowerRLVRVerifier tier must be >= 0, got {tier_i}")

        spec = spec_for_rlvr_tier(tier_i)
        verifier_name = _verifier_name_for_tier(tier_i)
        rows = _extract_question_rows(result, question_results)
        scored_count, infra_failed, task_failed, scoring_failed, has_exog = _row_counts(result, rows)
        question_count = len(rows) if rows else int(_attr_or_key(result, "n_questions", 0) or 0)

        quality_raw = _as_float(_attr_or_key(result, "quality", None), math.nan)
        reliability_raw = _as_float(_attr_or_key(result, "reliability", None), math.nan)
        speed_raw = _as_float(_attr_or_key(result, "speed", None), math.nan)
        ece = _as_float(_attr_or_key(result, "ece", None), math.nan)
        auroc = _as_float(_attr_or_key(result, "auroc", None), math.nan)
        quality_measured = bool(_attr_or_key(result, "quality_measured", True))
        per_suite_raw = _attr_or_key(result, "per_suite_quality", {})
        per_suite_quality = dict(per_suite_raw) if isinstance(per_suite_raw, Mapping) else {}
        baseline_info = _extract_baseline(baseline, tier_i, self.config)

        details = _attr_or_key(result, "details", None)
        scoring_method = ""
        if isinstance(details, Mapping):
            scoring_method = str(details.get("scoring_method") or "")
        if not scoring_method:
            scoring_method = str(_attr_or_key(result, "scoring_method", "") or "")
        confidence_is_real = _confidence_is_real(
            result if not isinstance(result, Mapping) else _DictResultAdapter(result)
        )
        domain_capable = _calibration_domain_capable(
            result if not isinstance(result, Mapping) else _DictResultAdapter(result)
        )

        # Build canonical input payload BEFORE deriving signal so input_digest pins exact inputs.
        canonical_input = {
            "schema_version": RLVR_VERIFIER_SCHEMA_VERSION,
            "tier": tier_i,
            "quality": quality_raw,
            "speed": speed_raw,
            "reliability": reliability_raw,
            "quality_measured": quality_measured,
            "ece": ece,
            "auroc": auroc,
            "confidence_is_real": confidence_is_real,
            "scoring_method": scoring_method,
            "infra_failed_count": infra_failed,
            "task_failed_count": task_failed,
            "scoring_failed_count": scoring_failed,
            "exogenous_unrecovered": has_exog,
            "per_suite_quality": per_suite_quality,
            "question_results": rows,
            "baseline": baseline_info,
        }
        input_digest = _sha256_canonical(canonical_input)

        # Fail-closed reliability / infra-error mask.
        mask_reasons: list[str] = []
        if not _finite(quality_raw) or quality_raw < 0.0:
            mask_reasons.append("quality_missing_or_nonfinite")
        if not quality_measured:
            mask_reasons.append("quality_not_measured")
        if not _finite(reliability_raw):
            mask_reasons.append("reliability_missing_or_nonfinite")
        elif reliability_raw < self.config.reliability_floor:
            mask_reasons.append("reliability_below_floor")
        if infra_failed > self.config.max_infra_failures:
            mask_reasons.append("infra_error_present")
        if has_exog:
            mask_reasons.append("exogenous_unrecovered")
        if question_count > 0 and scored_count == 0 and task_failed == 0:
            mask_reasons.append("all_questions_errored")

        fail_closed_masked = bool(mask_reasons)
        infra_mask = 0.0 if fail_closed_masked else 1.0

        accuracy = _clamp01(quality_raw / 3.0) if (_finite(quality_raw) and quality_raw >= 0.0) else 0.0
        reliability = _clamp01(reliability_raw) if _finite(reliability_raw) else 0.0
        base_speed = baseline_info.get("speed")
        if not _finite(speed_raw) or speed_raw <= 0.0:
            speed_score = 0.0
        elif base_speed is not None and _finite(base_speed) and base_speed > 0.0:
            speed_score = _clamp01(speed_raw / base_speed)
        else:
            speed_score = 1.0

        regression_penalty = _compute_regression_penalty(
            quality_raw=quality_raw,
            per_suite_quality=per_suite_quality,
            baseline_info=baseline_info,
            config=self.config,
        )

        blockers: list[str] = list(mask_reasons)
        calibration = 0.0
        discrimination = 0.0
        if tier_i >= 1:
            if not _finite(ece):
                blockers.append("ece_missing")
            if not _finite(auroc) or auroc <= 0.0:
                blockers.append("auroc_missing_or_degenerate")
            if not confidence_is_real:
                blockers.append("confidence_not_real")
            elif not domain_capable:
                blockers.append("calibration_domain_observational")
            else:
                calibration = _calibration_component(ece)
                discrimination = _discrimination_component(auroc)

        process_integrity = _process_integrity_from_rows(rows) if rows else 0.0
        if tier_i >= 2 and not rows:
            blockers.append("question_results_missing")

        # Preserve order, deduplicate blockers cleanly.
        dedup_blockers = tuple(dict.fromkeys(blockers))

        if tier_i == 0:
            passed = (
                not fail_closed_masked
                and accuracy >= self.config.t0_success_accuracy
                and reliability >= self.config.t0_success_reliability
                and regression_penalty == 0.0
            )
            scalar_reward = 1.0 if passed else 0.0
        elif tier_i == 1:
            weighted = (
                0.55 * accuracy
                + 0.15 * speed_score
                + 0.15 * reliability
                + 0.10 * calibration
                + 0.05 * discrimination
            )
            raw_reward = max(0.0, weighted - self.config.regression_penalty_weight * regression_penalty)
            scalar_reward = round(_clamp01(infra_mask * raw_reward), 6)
            passed = (
                not fail_closed_masked
                and _finite(quality_raw)
                and quality_raw >= self.config.t1_quality_floor
                and regression_penalty == 0.0
            )
        else:
            weighted = (
                0.45 * accuracy
                + 0.15 * speed_score
                + 0.15 * reliability
                + 0.10 * calibration
                + 0.05 * discrimination
                + 0.10 * process_integrity
            )
            raw_reward = max(0.0, weighted - self.config.regression_penalty_weight * regression_penalty)
            scalar_reward = round(_clamp01(infra_mask * raw_reward), 6)
            passed = (
                not fail_closed_masked
                and _finite(quality_raw)
                and quality_raw >= self.config.t1_quality_floor
                and regression_penalty == 0.0
                and "question_results_missing" not in dedup_blockers
            )

        components = RLVRRewardComponents(
            quality=round(accuracy, 6),
            speed=round(speed_score, 6),
            reliability=round(reliability, 6),
            infra_mask=infra_mask,
            regression_penalty=regression_penalty,
            calibration=round(calibration, 6),
            discrimination=round(discrimination, 6),
            process_integrity=round(process_integrity, 6),
        )
        prelim = RLVRRewardSignal(
            schema_version=RLVR_VERIFIER_SCHEMA_VERSION,
            tier=tier_i,
            verifier_name=verifier_name,
            reward_signal=spec.reward_signal,
            scalar_reward=scalar_reward,
            passed=passed,
            fail_closed_masked=fail_closed_masked,
            mask_reasons=tuple(mask_reasons),
            components=components,
            blockers=dedup_blockers,
            question_count=question_count,
            scored_count=scored_count,
            infra_failed_count=infra_failed,
            task_failed_count=task_failed,
            scoring_failed_count=scoring_failed,
            input_digest=input_digest,
            output_digest="",
        )
        output_digest = _sha256_canonical(prelim._body_dict())
        return RLVRRewardSignal(
            schema_version=prelim.schema_version,
            tier=prelim.tier,
            verifier_name=prelim.verifier_name,
            reward_signal=prelim.reward_signal,
            scalar_reward=prelim.scalar_reward,
            passed=prelim.passed,
            fail_closed_masked=prelim.fail_closed_masked,
            mask_reasons=prelim.mask_reasons,
            components=prelim.components,
            blockers=prelim.blockers,
            question_count=prelim.question_count,
            scored_count=prelim.scored_count,
            infra_failed_count=prelim.infra_failed_count,
            task_failed_count=prelim.task_failed_count,
            scoring_failed_count=prelim.scoring_failed_count,
            input_digest=prelim.input_digest,
            output_digest=output_digest,
        )

    def verify_t0(
        self,
        result: Any,
        *,
        question_results: Sequence[Any] | None = None,
        baseline: Any = None,
    ) -> RLVRRewardSignal:
        """Run T0 binary sentinel RLVR verification."""
        return self.verify(result, question_results=question_results, baseline=baseline, tier=0)

    def verify_t1(
        self,
        result: Any,
        *,
        question_results: Sequence[Any] | None = None,
        baseline: Any = None,
    ) -> RLVRRewardSignal:
        """Run T1 calibrated continuous RLVR verification."""
        return self.verify(result, question_results=question_results, baseline=baseline, tier=1)

    def verify_t2(
        self,
        result: Any,
        *,
        question_results: Sequence[Any] | None = None,
        baseline: Any = None,
    ) -> RLVRRewardSignal:
        """Run T2 process-attributed RLVR verification."""
        return self.verify(result, question_results=question_results, baseline=baseline, tier=2)

    def verify_batch(
        self,
        results: Sequence[Any],
        *,
        baseline: Any = None,
    ) -> tuple[RLVRRewardSignal, ...]:
        """Deterministically verify a sequence of EvalResult-like objects."""
        return tuple(self.verify(item, baseline=baseline) for item in results)


class _DictResultAdapter:
    """Minimal attribute adapter so Mapping inputs reuse rlvr_tiers helpers cleanly."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        self.details = data.get("details")
        self.scoring_method = data.get("scoring_method", "")


def verify_eval_result(
    result: Any,
    *,
    question_results: Sequence[Any] | None = None,
    baseline: Any = None,
    config: RLVRVerifierConfig | None = None,
) -> RLVRRewardSignal:
    """Verify an EvalResult / QuestionResult payload using EvalTowerRLVRVerifier."""
    return EvalTowerRLVRVerifier(config=config).verify(
        result, question_results=question_results, baseline=baseline
    )


def verify_t0_result(
    result: Any,
    *,
    question_results: Sequence[Any] | None = None,
    baseline: Any = None,
    config: RLVRVerifierConfig | None = None,
) -> RLVRRewardSignal:
    """Convenience T0 verifier entrypoint."""
    return EvalTowerRLVRVerifier(config=config).verify_t0(
        result, question_results=question_results, baseline=baseline
    )


def verify_t1_result(
    result: Any,
    *,
    question_results: Sequence[Any] | None = None,
    baseline: Any = None,
    config: RLVRVerifierConfig | None = None,
) -> RLVRRewardSignal:
    """Convenience T1 verifier entrypoint."""
    return EvalTowerRLVRVerifier(config=config).verify_t1(
        result, question_results=question_results, baseline=baseline
    )


def verify_t2_result(
    result: Any,
    *,
    question_results: Sequence[Any] | None = None,
    baseline: Any = None,
    config: RLVRVerifierConfig | None = None,
) -> RLVRRewardSignal:
    """Convenience T2 verifier entrypoint."""
    return EvalTowerRLVRVerifier(config=config).verify_t2(
        result, question_results=question_results, baseline=baseline
    )
