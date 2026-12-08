"""Rubric parsing and pass-threshold helpers (ARCH-1 split from ``eval_tower``)."""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Mapping
from typing import Any

log = logging.getLogger("autopilot.eval")

# RC-12 (audit 2026-09-08): suites that scored rubric questions without ever
# declaring a pass threshold. Warned once per suite; the defaulted 0.60 is a
# threshold nobody chose and must not be silent.
_RUBRIC_THRESHOLD_WARNED_SUITES: set[str] = set()


def _is_rubric_scored_question(q: dict) -> bool:
    scoring_method = str(q.get("scoring_method", ""))
    if scoring_method == "rubric":
        return True
    suite = str(q.get("suite", ""))
    expected_contains = q.get("expected_contains")
    return suite.startswith("deep_research") and isinstance(expected_contains, list)


def _warn_rubric_threshold_suite(q: dict, undeclared: bool) -> None:
    """Warn once per suite that rubric rows rest on an undeclared threshold.

    RC-12 (audit 2026-09-08): a defaulted threshold is a choice nobody made.
    The warning names the suite and the remediation; a per-question repeat is
    noise, so the first occurrence per suite (per process) is enough.
    """
    suite = str(q.get("suite") or "unknown")
    if suite in _RUBRIC_THRESHOLD_WARNED_SUITES:
        return
    _RUBRIC_THRESHOLD_WARNED_SUITES.add(suite)
    if undeclared:
        log.warning(
            "rubric suite %r is scored with the UNDECLARED default pass threshold "
            "0.60 — declare scoring_config['rubric_pass_threshold'] AND "
            "scoring_config['rubric_threshold_rationale'] per suite (RC-12); until "
            "then these rows carry rubric_threshold_source=undeclared-default-0.60 "
            "and certify nothing decision-grade",
            suite,
        )
    else:
        log.warning(
            "rubric suite %r declares rubric_pass_threshold but no "
            "rubric_threshold_rationale (RC-12) — name the derivation in "
            "scoring_config['rubric_threshold_rationale']",
            suite,
        )


def _configured_rubric_judge_roles() -> list[str]:
    raw = os.environ.get("AUTOPILOT_RUBRIC_JUDGE_ROLES", "").strip()
    if not raw:
        return []
    return [role.strip() for role in raw.split(",") if role.strip()]


def _rubric_judge_validity_gate_enabled() -> bool:
    try:
        from src.flag_env import flag_env

        raw = str(flag_env().get("AUTOPILOT_RUBRIC_JUDGE_VALIDITY_GATE", "")).strip().lower()
    except Exception:
        raw = os.environ.get("AUTOPILOT_RUBRIC_JUDGE_VALIDITY_GATE", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _filter_validated_rubric_judge_roles(
    roles: list[str],
    *,
    quality_axis_enabled: bool = True,
) -> tuple[list[str], str]:
    """EV-16 (S3-EV-02): fail-closed validity gate for AUTOPILOT_RUBRIC_JUDGE_ROLES."""
    if not roles or not _rubric_judge_validity_gate_enabled():
        return roles, "validity_gate_disabled"
    try:
        from scripts.benchmark.ev16_rubric_judge_validity import evaluate_rubric_judge_validity
    except ImportError:
        from ev16_rubric_judge_validity import evaluate_rubric_judge_validity  # type: ignore[import-not-found]

    receipt_path = os.environ.get("AUTOPILOT_RUBRIC_JUDGE_VALIDITY_RECEIPT", "").strip() or None
    decision = evaluate_rubric_judge_validity(
        judge_roles=roles,
        receipt=receipt_path,
        quality_axis_enabled=quality_axis_enabled,
    )
    if not decision.allowed:
        log.warning(
            "EV-16 fail-closed refusal for AUTOPILOT_RUBRIC_JUDGE_ROLES=%r: %s",
            roles,
            decision.reason,
        )
        return [], decision.reason
    return list(decision.validated_roles), decision.reason


def _rubric_judge_timeout_s(default_timeout: int) -> int:
    raw = os.environ.get("AUTOPILOT_RUBRIC_JUDGE_TIMEOUT_S", "").strip()
    if not raw:
        return default_timeout
    try:
        return max(1, int(raw))
    except ValueError:
        log.warning("Invalid AUTOPILOT_RUBRIC_JUDGE_TIMEOUT_S=%r; using default", raw)
        return default_timeout


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    candidates = [cleaned]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if 0 <= start < end:
        candidates.append(cleaned[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _scores_from_rubric_payload(parsed: Mapping[str, Any]) -> dict[str, float]:
    """Validate/clamp a parsed ``{"scores": {dim: value}}`` payload.

    Factored out of ``_parse_rubric_judge_scores`` (TD-21.15) so the
    ``CONSTRAIN_JUDGE_OUTPUT`` repair path (``_rubric_scores_for_answer``),
    which already has a schema-validated dict from ``parse_with_repair``, can
    reuse the exact same per-dimension range check instead of round-tripping
    back through JSON text.
    """
    raw_scores = parsed.get("scores")
    if not isinstance(raw_scores, dict):
        return {}
    scores: dict[str, float] = {}
    rejected: list[str] = []
    for key, value in raw_scores.items():
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(numeric):
            continue
        # SCORE-07 (audit 2026-07-20): VALIDATE the judge's declared [0,1] scale,
        # do NOT clamp. Clamping let a 0-10-scale judge answering "7" saturate to
        # a perfect 1.0 on every dimension. An out-of-range value is instead
        # REJECTED (treated as unparseable for that dimension) so the dimension
        # falls back to the deterministic heuristic path. In-range values —
        # including the exact 0.0 and 1.0 boundaries — are unchanged.
        if numeric < 0.0 or numeric > 1.0:
            rejected.append(str(key))
            continue
        scores[str(key)] = numeric
    if rejected:
        log.warning(
            "rubric judge scale drift: rejected %d out-of-[0,1] dimension score(s): %s",
            len(rejected),
            ", ".join(sorted(rejected)),
        )
    return scores


def _parse_rubric_judge_scores(text: str) -> dict[str, float]:
    parsed = _extract_json_object(text)
    if not parsed:
        return {}
    return _scores_from_rubric_payload(parsed)
