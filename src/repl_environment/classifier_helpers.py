"""CM-4 REPL-Callable Classifier & Scorer Helpers (disjoint foundation).

Safe, bounded, read-only helper functions designed for eventual registration
into REPL globals ONLY when explicitly enabled after ``CODEMODE-AB`` and ``S4``
gates.  Importing this module performs zero network I/O, zero disk writes, and
zero state mutations; ``build_cm4_repl_namespace(enabled=False)`` returns an
empty dict ``{}`` by default.

Public surface:
    - ``classify(text, labels, *, model_backend=None, max_text_chars=8192, timeout_s=10.0)``
    - ``score_routing_candidates(task_ir, candidates, *, scorer_fn=None, max_candidates=16)``
    - ``score_uncertainty(logprobs, *, entropy_threshold=0.75)``
    - ``build_cm4_repl_namespace(*, enabled=False, ...)``
"""

from __future__ import annotations

import copy
import functools
import inspect
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from src.repl_environment.types import neutralise_tool_markers
from src.security.control_tokens import has_control_tokens, neutralise_control_tokens

DEFAULT_MAX_TEXT_CHARS = 8192
DEFAULT_TIMEOUT_S = 10.0
DEFAULT_MAX_CANDIDATES = 16
DEFAULT_ENTROPY_THRESHOLD = 0.75

_WORD_RE = re.compile(r"[a-z0-9]+")
_LABEL_SPLIT_RE = re.compile(r"[\s_\-/]+")

# Lightweight deterministic cues used ONLY when a label name itself maps to a
# known domain/role token and no explicit model_backend is supplied.
_DOMAIN_CUES: dict[str, tuple[str, ...]] = {
    "code": ("def ", "class ", "import ", "traceback", "exception", "python", "function", "bug", "compile", "syntax"),
    "coding": ("def ", "class ", "import ", "traceback", "exception", "python", "function", "bug", "compile"),
    "coder": ("def ", "class ", "import ", "traceback", "exception", "python", "function", "bug", "patch"),
    "plan": ("plan", "decompose", "architecture", "design", "strategy", "tradeoff", "trade-off", "roadmap"),
    "thinker": ("plan", "decompose", "architecture", "design", "strategy", "tradeoff", "trade-off"),
    "verify": ("verify", "review", "audit", "validate", "check", "correctness", "critique"),
    "verifier": ("verify", "review", "audit", "validate", "check", "correctness", "critique"),
    "factual": ("when did", "who was", "capital of", "population", "cite", "citation", "source", "according to"),
    "worker": ("extract", "format", "summarize", "translate", "list", "parse", "compute"),
}


@dataclass(frozen=True)
class ClassificationResult:
    """Typed closed-set classification result returned by ``classify()``."""

    label: str | None
    confidence: float
    labels: tuple[str, ...]
    matched: bool = False
    source: str = "heuristic"
    truncated: bool = False
    neutralised: bool = False
    reason: str = ""
    scores: dict[str, float] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.matched and self.label is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 6),
            "labels": list(self.labels),
            "matched": self.matched,
            "source": self.source,
            "truncated": self.truncated,
            "neutralised": self.neutralised,
            "reason": self.reason,
            "scores": {k: round(v, 6) for k, v in self.scores.items()},
        }


@dataclass(frozen=True)
class ScoredCandidate:
    """Read-only ranked routing candidate produced by ``score_routing_candidates()``."""

    candidate_id: str
    score: float
    confidence: float
    rationale_tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "score": round(self.score, 6),
            "confidence": round(self.confidence, 6),
            "rationale_tags": list(self.rationale_tags),
        }


@dataclass(frozen=True)
class UncertaintySummary:
    """Observe-only uncertainty summary aligned with the URE-1 contract."""

    confidence: float
    entropy: float
    top2_margin: float | None
    ure_raw_score: float
    ure_calibrated_prob: float
    escalation_hint: bool
    ure_escalate_recommended: bool
    observe_only: bool = True
    source: str = "ure_1"
    n_alternatives: int = 0
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD

    def to_dict(self) -> dict[str, Any]:
        return {
            "confidence": round(self.confidence, 6),
            "entropy": round(self.entropy, 6),
            "top2_margin": round(self.top2_margin, 6) if self.top2_margin is not None else None,
            "ure_raw_score": round(self.ure_raw_score, 6),
            "ure_calibrated_prob": round(self.ure_calibrated_prob, 6),
            "escalation_hint": self.escalation_hint,
            "ure_escalate_recommended": self.ure_escalate_recommended,
            "observe_only": self.observe_only,
            "source": self.source,
            "n_alternatives": self.n_alternatives,
            "entropy_threshold": round(self.entropy_threshold, 6),
        }


def _clip01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer (got {value!r})")
    return value


def _validate_timeout(timeout_s: Any) -> float:
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
        raise ValueError(f"timeout_s must be a finite positive number (got {timeout_s!r})")
    val = float(timeout_s)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"timeout_s must be a finite positive number (got {timeout_s!r})")
    return val


def _validate_labels(labels: Any) -> tuple[str, ...]:
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
        raise ValueError("labels must be a sequence of at least 2 distinct non-empty strings")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in labels:
        if not isinstance(item, str):
            raise ValueError(f"every label must be a non-empty string (got {type(item).__name__})")
        stripped = item.strip()
        if not stripped:
            raise ValueError("labels must not contain empty or whitespace-only entries")
        if has_control_tokens(item) or "<<<" in item:
            raise ValueError("labels must not contain control-token or tool-marker spellings")
        if item in seen:
            raise ValueError(f"duplicate label in closed label set: {item!r}")
        seen.add(item)
        cleaned.append(item)
    if len(cleaned) < 2:
        raise ValueError("classify requires at least 2 distinct labels")
    return tuple(cleaned)


def _sanitize_untrusted_text(text: str, max_text_chars: int) -> tuple[str, bool, bool]:
    if not isinstance(text, str):
        raise TypeError(f"text must be a str (got {type(text).__name__})")
    truncated = len(text) > max_text_chars
    bounded = text[:max_text_chars]
    sanitized = neutralise_tool_markers(neutralise_control_tokens(bounded))
    return sanitized, truncated, (sanitized != bounded)


def _heuristic_label_scores(sanitized_text: str, labels: tuple[str, ...]) -> dict[str, float]:
    lowered = sanitized_text.lower()
    text_tokens = set(_WORD_RE.findall(lowered))

    # Optionally incorporate lightweight, pure-regex repo classifiers when labels
    # align with Trinity roles or risk bands.
    trinity_role = ""
    risk_band = ""
    try:
        from src.classifiers.role_classifier import classify_role

        trinity_role = classify_role(sanitized_text).role.lower()
    except Exception:
        trinity_role = ""
    try:
        from src.classifiers.factual_risk import assess_risk

        risk_band = assess_risk(sanitized_text).risk_band.lower()
    except Exception:
        risk_band = ""

    scores: dict[str, float] = {}
    for lbl in labels:
        lbl_low = lbl.strip().lower()
        score = 0.0

        # Exact phrase / whole-word label match
        if re.search(rf"(?<![a-z0-9]){re.escape(lbl_low)}(?![a-z0-9])", lowered):
            score += 2.0

        # Sub-token overlap for snake_case / kebab-case / multi-word labels
        parts = [p for p in _LABEL_SPLIT_RE.split(lbl_low) if p]
        if parts:
            hits = sum(1 for p in parts if p in text_tokens)
            if hits:
                score += hits / len(parts)

        # Deterministic domain cues keyed strictly by label token
        cues = _DOMAIN_CUES.get(lbl_low)
        if cues:
            cue_hits = sum(1 for cue in cues if cue in lowered)
            if cue_hits:
                score += min(1.5, 0.35 * cue_hits)

        if trinity_role and lbl_low == trinity_role:
            score += 0.5
        if risk_band and lbl_low in (risk_band, f"{risk_band}_risk"):
            score += 0.4

        scores[lbl] = round(score, 6)
    return scores


def _invoke_backend(
    model_backend: Any,
    sanitized_text: str,
    labels: tuple[str, ...],
    timeout_s: float,
) -> Any:
    fn = getattr(model_backend, "classify", None)
    if not callable(fn):
        if callable(model_backend):
            fn = model_backend
        else:
            raise TypeError("model_backend must be callable or provide a .classify() method")

    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "timeout_s" in params or accepts_kwargs:
            return fn(sanitized_text, labels, timeout_s=timeout_s)
    except (TypeError, ValueError):
        pass
    return fn(sanitized_text, labels)


def _extract_backend_choice(raw: Any, label_set: frozenset[str]) -> tuple[str | None, float, str]:
    candidate: Any = None
    confidence = 1.0

    if isinstance(raw, ClassificationResult):
        candidate = raw.label
        confidence = raw.confidence
    elif isinstance(raw, str):
        candidate = raw.strip()
    elif isinstance(raw, tuple) and len(raw) == 2:
        candidate, conf_raw = raw
        if isinstance(candidate, str):
            candidate = candidate.strip()
        if isinstance(conf_raw, (int, float)) and not isinstance(conf_raw, bool) and math.isfinite(float(conf_raw)):
            confidence = _clip01(float(conf_raw))
        else:
            return None, 0.0, "invalid_backend_confidence"
    elif isinstance(raw, Mapping):
        if "label" in raw:
            candidate = raw.get("label")
        elif "choice" in raw:
            candidate = raw.get("choice")
        elif isinstance(raw.get("answers"), Mapping):
            lbl_entry = raw["answers"].get("label")
            if isinstance(lbl_entry, Mapping):
                candidate = lbl_entry.get("choice")
        if isinstance(candidate, str):
            candidate = candidate.strip()
        conf_raw = raw.get("confidence", 1.0)
        if isinstance(conf_raw, (int, float)) and not isinstance(conf_raw, bool) and math.isfinite(float(conf_raw)):
            confidence = _clip01(float(conf_raw))
        else:
            return None, 0.0, "invalid_backend_confidence"
    else:
        lbl_attr = getattr(raw, "label", None)
        if isinstance(lbl_attr, str):
            candidate = lbl_attr.strip()
            conf_attr = getattr(raw, "confidence", 1.0)
            if isinstance(conf_attr, (int, float)) and not isinstance(conf_attr, bool) and math.isfinite(float(conf_attr)):
                confidence = _clip01(float(conf_attr))

    if not isinstance(candidate, str) or candidate not in label_set:
        return None, 0.0, "label_not_in_closed_set"
    return candidate, round(confidence, 6), "ok"


def classify(
    text: str,
    labels: Sequence[str],
    *,
    model_backend: Any | None = None,
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> ClassificationResult:
    """Deterministic one-shot closed-set classification over explicit ``labels``.

    Bounds ``text`` to ``max_text_chars``, neutralises control-token and tool
    delimiter spellings before scoring or invoking ``model_backend``, and
    validates label membership strictly fail-closed (never returns an
    out-of-set label or makes unguarded network calls).
    """
    max_chars = _validate_positive_int(max_text_chars, "max_text_chars")
    timeout = _validate_timeout(timeout_s)
    validated_labels = _validate_labels(labels)
    sanitized_text, truncated, neutralised = _sanitize_untrusted_text(text, max_chars)

    if model_backend is not None:
        if not callable(model_backend) and not callable(getattr(model_backend, "classify", None)):
            raise TypeError("model_backend must be callable or provide a .classify() method")
        t0 = time.monotonic()
        try:
            raw = _invoke_backend(model_backend, sanitized_text, validated_labels, timeout)
        except TimeoutError:
            return ClassificationResult(
                label=None,
                confidence=0.0,
                labels=validated_labels,
                matched=False,
                source="fail_closed",
                truncated=truncated,
                neutralised=neutralised,
                reason="backend_timeout",
            )
        except Exception as exc:
            return ClassificationResult(
                label=None,
                confidence=0.0,
                labels=validated_labels,
                matched=False,
                source="fail_closed",
                truncated=truncated,
                neutralised=neutralised,
                reason=f"backend_error:{type(exc).__name__}",
            )
        if (time.monotonic() - t0) > timeout:
            return ClassificationResult(
                label=None,
                confidence=0.0,
                labels=validated_labels,
                matched=False,
                source="fail_closed",
                truncated=truncated,
                neutralised=neutralised,
                reason="backend_timeout",
            )

        choice, conf, reason = _extract_backend_choice(raw, frozenset(validated_labels))
        if choice is None:
            return ClassificationResult(
                label=None,
                confidence=0.0,
                labels=validated_labels,
                matched=False,
                source="fail_closed",
                truncated=truncated,
                neutralised=neutralised,
                reason=reason,
            )
        return ClassificationResult(
            label=choice,
            confidence=conf,
            labels=validated_labels,
            matched=True,
            source="backend",
            truncated=truncated,
            neutralised=neutralised,
            reason="ok",
        )

    if not sanitized_text.strip():
        return ClassificationResult(
            label=None,
            confidence=0.0,
            labels=validated_labels,
            matched=False,
            source="fail_closed",
            truncated=truncated,
            neutralised=neutralised,
            reason="empty_text",
            scores={lbl: 0.0 for lbl in validated_labels},
        )

    scores = _heuristic_label_scores(sanitized_text, validated_labels)
    best_score = max(scores.values())
    if best_score <= 0.0:
        return ClassificationResult(
            label=None,
            confidence=0.0,
            labels=validated_labels,
            matched=False,
            source="fail_closed",
            truncated=truncated,
            neutralised=neutralised,
            reason="no_signal",
            scores=scores,
        )

    winners = [lbl for lbl in validated_labels if math.isclose(scores[lbl], best_score, rel_tol=1e-9, abs_tol=1e-9)]
    if len(winners) > 1:
        return ClassificationResult(
            label=None,
            confidence=0.0,
            labels=validated_labels,
            matched=False,
            source="fail_closed",
            truncated=truncated,
            neutralised=neutralised,
            reason="ambiguous_tie",
            scores=scores,
        )

    winner = winners[0]
    total_score = sum(scores.values())
    confidence = round(_clip01(best_score / (total_score + 0.25)), 6)
    return ClassificationResult(
        label=winner,
        confidence=confidence,
        labels=validated_labels,
        matched=True,
        source="heuristic",
        truncated=truncated,
        neutralised=neutralised,
        reason="ok",
        scores=scores,
    )


@functools.lru_cache(maxsize=1)
def _load_readonly_q_scorer_priors() -> tuple[dict[str, float], dict[str, float], dict[str, float], bool]:
    """Read-only snapshot of ``q_scorer`` priors without instantiating ``QScorer``."""
    try:
        from orchestration.repl_memory.q_scorer import descriptor_q_scorer_priors_by_role

        priors = descriptor_q_scorer_priors_by_role()
        return (
            dict(priors.baseline_quality_by_role),
            dict(priors.baseline_tps_by_role),
            dict(priors.memory_cost_by_role),
            not priors.uses_degraded_fallback,
        )
    except Exception:
        return {}, {}, {}, False


def _canonicalize_readonly_task_ir(task_ir: Mapping[str, Any] | str | None) -> dict[str, Any]:
    if task_ir is None:
        raw: dict[str, Any] = {}
    elif isinstance(task_ir, str):
        raw = {"task_type": "chat", "objective": task_ir, "priority": "interactive"}
    elif isinstance(task_ir, Mapping):
        raw = copy.deepcopy(dict(task_ir))
    else:
        raise TypeError(f"task_ir must be a Mapping, str, or None (got {type(task_ir).__name__})")

    try:
        from src.orchestration.task_ir import canonicalize_task_ir

        canon = canonicalize_task_ir(raw)
    except Exception:
        canon = {
            "task_type": str(raw.get("task_type") or "chat")[:40],
            "objective": str(raw.get("objective", raw.get("prompt", "")) or "")[:512],
            "priority": str(raw.get("priority") or "interactive")[:24],
        }

    obj = str(canon.get("objective", "") or "")
    canon["objective"] = neutralise_tool_markers(neutralise_control_tokens(obj))
    return canon


def _extract_candidate(cand: str | Mapping[str, Any]) -> tuple[str, str, dict[str, Any]]:
    if isinstance(cand, str):
        cid = cand.strip()
        if not cid:
            raise ValueError("candidate_id must be a non-empty string")
        return cid, cid, {"candidate_id": cid, "role": cid}
    if isinstance(cand, Mapping):
        meta = copy.deepcopy(dict(cand))
        cid_raw = meta.get("candidate_id", meta.get("id", meta.get("role")))
        if not isinstance(cid_raw, str) or not cid_raw.strip():
            raise ValueError("candidate mapping must define a non-empty string candidate_id/id/role")
        cid = cid_raw.strip()
        role_raw = meta.get("role", cid)
        role = role_raw.strip() if isinstance(role_raw, str) and role_raw.strip() else cid
        return cid, role, meta
    raise TypeError(f"candidate must be a str or Mapping (got {type(cand).__name__})")


def _parse_custom_scorer_output(cid: str, raw: Any) -> ScoredCandidate:
    if isinstance(raw, ScoredCandidate):
        return ScoredCandidate(
            candidate_id=cid,
            score=round(float(raw.score), 6),
            confidence=round(_clip01(float(raw.confidence)), 6),
            rationale_tags=tuple(str(t) for t in raw.rationale_tags),
        )
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError("scorer_fn returned non-finite score")
        return ScoredCandidate(
            candidate_id=cid,
            score=round(val, 6),
            confidence=round(_clip01(val), 6),
            rationale_tags=("custom_scorer",),
        )
    if isinstance(raw, tuple) and len(raw) in (2, 3):
        val = float(raw[0])
        conf = float(raw[1])
        if not (math.isfinite(val) and math.isfinite(conf)):
            raise ValueError("scorer_fn returned non-finite score or confidence")
        tags = tuple(str(t) for t in raw[2]) if len(raw) == 3 else ("custom_scorer",)
        return ScoredCandidate(
            candidate_id=cid,
            score=round(val, 6),
            confidence=round(_clip01(conf), 6),
            rationale_tags=tags,
        )
    if isinstance(raw, Mapping):
        val = float(raw["score"])
        conf = float(raw.get("confidence", _clip01(val)))
        if not (math.isfinite(val) and math.isfinite(conf)):
            raise ValueError("scorer_fn returned non-finite score or confidence")
        raw_tags = raw.get("rationale_tags", ("custom_scorer",))
        tags = (str(raw_tags),) if isinstance(raw_tags, str) else tuple(str(t) for t in raw_tags)
        return ScoredCandidate(
            candidate_id=cid,
            score=round(val, 6),
            confidence=round(_clip01(conf), 6),
            rationale_tags=tags,
        )
    raise TypeError(f"unsupported scorer_fn return type: {type(raw).__name__}")


def score_routing_candidates(
    task_ir: Mapping[str, Any] | str | None,
    candidates: Sequence[str | Mapping[str, Any]],
    *,
    scorer_fn: Callable[..., Any] | None = None,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> list[ScoredCandidate]:
    """Read-only ranking over routing candidates using ``q_scorer`` / routing priors.

    Never mutates Q-values, episodic memory, ``task_ir``, or ``candidates``.
    Breaks score ties deterministically by confidence then ``candidate_id``.
    """
    cap = _validate_positive_int(max_candidates, "max_candidates")
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise TypeError("candidates must be a sequence of candidate IDs or mappings")
    if len(candidates) > cap:
        raise ValueError(f"candidates is capped at {cap} per call (got {len(candidates)})")
    if not candidates:
        return []
    if scorer_fn is not None and not callable(scorer_fn):
        raise TypeError("scorer_fn must be callable")

    canon_ir = _canonicalize_readonly_task_ir(task_ir)
    objective = str(canon_ir.get("objective", "") or "")

    if scorer_fn is not None:
        custom_out: list[ScoredCandidate] = []
        for cand in candidates:
            cid, _role, meta = _extract_candidate(cand)
            arg = cand if isinstance(cand, str) else meta
            raw = scorer_fn(copy.deepcopy(canon_ir), copy.deepcopy(arg))
            custom_out.append(_parse_custom_scorer_output(cid, raw))
        custom_out.sort(key=lambda item: (-round(item.score, 9), -round(item.confidence, 9), item.candidate_id))
        return custom_out

    quality_by_role, tps_by_role, mem_by_role, live_priors = _load_readonly_q_scorer_priors()

    rule_role = ""
    trinity_role = ""
    try:
        from src.classifiers.keyword_matcher import classify_and_route

        rule_role = str(classify_and_route(objective).role)
    except Exception:
        rule_role = ""
    try:
        from src.classifiers.role_classifier import classify_role

        trinity_role = str(classify_role(objective).role)
    except Exception:
        trinity_role = ""

    max_tps = max(tps_by_role.values()) if tps_by_role else 0.0
    scored: list[ScoredCandidate] = []

    for cand in candidates:
        cid, role, meta = _extract_candidate(cand)
        tags: list[str] = []
        signal_count = 0

        q_raw = meta.get("q_value", meta.get("prior_q"))
        explicit_q: float | None = None
        if isinstance(q_raw, (int, float)) and not isinstance(q_raw, bool) and math.isfinite(float(q_raw)):
            explicit_q = _clip01(float(q_raw))
            tags.append("explicit_q_value")
            signal_count += 1

        prior_q_raw = meta.get("quality", quality_by_role.get(role))
        prior_quality: float | None = None
        if isinstance(prior_q_raw, (int, float)) and not isinstance(prior_q_raw, bool) and math.isfinite(float(prior_q_raw)):
            prior_quality = _clip01(float(prior_q_raw))
            tags.append("q_scorer_prior" if live_priors else "fallback_prior")
            signal_count += 1

        if explicit_q is not None and prior_quality is not None:
            base_score = 0.65 * explicit_q + 0.35 * prior_quality
        elif explicit_q is not None:
            base_score = explicit_q
        elif prior_quality is not None:
            base_score = prior_quality
        else:
            base_score = 0.5
            tags.append("neutral_prior")

        # Rule-router & Trinity affinity bonus (bounded, read-only)
        if rule_role and role == rule_role:
            base_score += 0.12
            tags.append("rule_role_match")
            signal_count += 1
        elif trinity_role == "thinker" and role.startswith("architect"):
            base_score += 0.10
            tags.append("trinity_thinker_affinity")
            signal_count += 1
        elif trinity_role == "verifier" and ("critic" in role or "verifier" in role or "architect" in role):
            base_score += 0.08
            tags.append("trinity_verifier_affinity")
            signal_count += 1

        # Memory residency cost penalty (aligned with QScorer cost_lambda_memory = 0.05)
        mem_cost_raw = meta.get("memory_cost", mem_by_role.get(role))
        if isinstance(mem_cost_raw, (int, float)) and not isinstance(mem_cost_raw, bool) and math.isfinite(float(mem_cost_raw)):
            mem_cost = float(mem_cost_raw)
            if mem_cost > 1.0:
                base_score -= min(0.15, 0.05 * (mem_cost - 1.0))
                tags.append("warm_tier_penalty")
            else:
                tags.append("hot_residency")

        # Small bounded speed tie-breaker when TPS prior exists
        tps_raw = meta.get("tps", tps_by_role.get(role))
        if (
            max_tps > 0.0
            and isinstance(tps_raw, (int, float))
            and not isinstance(tps_raw, bool)
            and math.isfinite(float(tps_raw))
            and float(tps_raw) > 0.0
        ):
            base_score += 0.03 * min(1.0, float(tps_raw) / max_tps)
            tags.append("tps_prior")

        confidence = _clip01(0.35 + 0.2 * min(3, signal_count))
        scored.append(
            ScoredCandidate(
                candidate_id=cid,
                score=round(base_score, 6),
                confidence=round(confidence, 6),
                rationale_tags=tuple(dict.fromkeys(tags)),
            )
        )

    scored.sort(key=lambda item: (-round(item.score, 9), -round(item.confidence, 9), item.candidate_id))
    return scored


def _extract_logprob_values(logprobs: Any) -> list[float]:
    if logprobs is None or isinstance(logprobs, (str, bytes)):
        raise ValueError("logprobs must be a non-empty sequence or mapping of finite logprobs <= 0.0")

    raw_vals: list[Any]
    if isinstance(logprobs, Mapping):
        if not logprobs:
            raise ValueError("logprobs mapping must not be empty")
        raw_vals = list(logprobs.values())
    elif isinstance(logprobs, Sequence):
        if not logprobs:
            raise ValueError("logprobs sequence must not be empty")
        if isinstance(logprobs[0], Mapping):
            raw_vals = []
            for idx, entry in enumerate(logprobs):
                if not isinstance(entry, Mapping):
                    raise TypeError(f"logprobs[{idx}] must be a mapping")
                if "logprob" in entry:
                    raw_vals.append(entry["logprob"])
                elif "prob" in entry:
                    p = entry["prob"]
                    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(float(p)):
                        raise ValueError(f"logprobs[{idx}].prob must be a finite probability in (0, 1]")
                    pf = float(p)
                    if pf <= 0.0 or pf > 1.0:
                        raise ValueError(f"logprobs[{idx}].prob must be in (0, 1]")
                    raw_vals.append(math.log(pf))
                else:
                    raise ValueError(f"logprobs[{idx}] must contain 'logprob' or 'prob'")
        else:
            raw_vals = list(logprobs)
    else:
        raise TypeError("logprobs must be a sequence or mapping")

    vals: list[float] = []
    for idx, item in enumerate(raw_vals):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"logprobs[{idx}] must be numeric (got {type(item).__name__})")
        val = float(item)
        if not math.isfinite(val):
            raise ValueError(f"logprobs[{idx}] must be finite (got {item!r})")
        if val > 1e-9:
            raise ValueError(f"logprobs[{idx}] must be <= 0.0 (got {val!r})")
        vals.append(min(0.0, val))
    return vals


def score_uncertainty(
    logprobs: Sequence[float] | Mapping[str, float] | Sequence[Mapping[str, Any]],
    *,
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
) -> UncertaintySummary:
    """Observe-only uncertainty scorer aligned with ``URE-1`` (``uncertainty_escalation.py``).

    Converts finite log-probabilities via numerically stable log-softmax into a
    normalized probability distribution, delegates composite uncertainty scoring
    to ``compute_uncertainty(classifier_probs=...)`` when importable cleanly,
    and returns a calibrated confidence + escalation hint without emitting any
    shadow telemetry or mutating state.
    """
    if isinstance(entropy_threshold, bool) or not isinstance(entropy_threshold, (int, float)):
        raise ValueError(f"entropy_threshold must be in [0.0, 1.0] (got {entropy_threshold!r})")
    thresh = float(entropy_threshold)
    if not math.isfinite(thresh) or thresh < 0.0 or thresh > 1.0:
        raise ValueError(f"entropy_threshold must be in [0.0, 1.0] (got {entropy_threshold!r})")

    vals = _extract_logprob_values(logprobs)
    n_alt = len(vals)

    if n_alt == 1:
        single_prob = _clip01(math.exp(vals[0]))
        raw_uncertainty = _clip01(1.0 - single_prob)
        try:
            from src.routing.uncertainty_escalation import compute_uncertainty

            est = compute_uncertainty(classifier_confidence=single_prob)
            ure_raw = float(est.raw_score)
            ure_cal = float(est.calibrated_prob)
            ure_esc = bool(est.escalate_recommended)
            src = "ure_1"
        except Exception:
            ure_raw = raw_uncertainty
            ure_cal = raw_uncertainty
            ure_esc = raw_uncertainty >= 0.60
            src = "fallback_entropy"

        return UncertaintySummary(
            confidence=round(single_prob, 6),
            entropy=0.0,
            top2_margin=None,
            ure_raw_score=round(ure_raw, 6),
            ure_calibrated_prob=round(ure_cal, 6),
            escalation_hint=(raw_uncertainty >= thresh),
            ure_escalate_recommended=ure_esc,
            observe_only=True,
            source=src,
            n_alternatives=1,
            entropy_threshold=round(thresh, 6),
        )

    max_lp = max(vals)
    exps = [math.exp(v - max_lp) for v in vals]
    denom = sum(exps)
    probs = [e / denom for e in exps]

    try:
        from src.routing.uncertainty_escalation import compute_uncertainty

        est = compute_uncertainty(classifier_probs=probs)
        norm_entropy = float(est.classifier_entropy or 0.0)
        top2_margin = float(est.classifier_top2_margin) if est.classifier_top2_margin is not None else None
        ure_raw = float(est.raw_score)
        ure_cal = float(est.calibrated_prob)
        ure_esc = bool(est.escalate_recommended)
        src = "ure_1"
    except Exception:
        raw_entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
        norm_entropy = _clip01(raw_entropy / math.log(n_alt))
        probs_desc = sorted(probs, reverse=True)
        top2_margin = probs_desc[0] - probs_desc[1]
        ure_raw = norm_entropy
        ure_cal = norm_entropy
        ure_esc = ure_raw >= 0.60
        src = "fallback_entropy"

    confidence = _clip01(1.0 - ure_cal)
    return UncertaintySummary(
        confidence=round(confidence, 6),
        entropy=round(norm_entropy, 6),
        top2_margin=round(top2_margin, 6) if top2_margin is not None else None,
        ure_raw_score=round(ure_raw, 6),
        ure_calibrated_prob=round(ure_cal, 6),
        escalation_hint=(norm_entropy >= thresh),
        ure_escalate_recommended=ure_esc,
        observe_only=True,
        source=src,
        n_alternatives=n_alt,
        entropy_threshold=round(thresh, 6),
    )


def build_cm4_repl_namespace(
    *,
    enabled: bool = False,
    model_backend: Any | None = None,
    scorer_fn: Callable[..., Any] | None = None,
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
) -> dict[str, Callable[..., Any]]:
    """Build the bounded CM-4 REPL helper namespace.

    Returns ``{}`` when ``enabled=False`` (strict zero-surface default) and the
    bounded read-only callable mapping when ``enabled=True``.
    """
    if not enabled:
        return {}

    bound_max_chars = _validate_positive_int(max_text_chars, "max_text_chars")
    bound_timeout = _validate_timeout(timeout_s)
    bound_max_candidates = _validate_positive_int(max_candidates, "max_candidates")
    if isinstance(entropy_threshold, bool) or not isinstance(entropy_threshold, (int, float)):
        raise ValueError(f"entropy_threshold must be in [0.0, 1.0] (got {entropy_threshold!r})")
    bound_entropy_threshold = float(entropy_threshold)
    if not math.isfinite(bound_entropy_threshold) or bound_entropy_threshold < 0.0 or bound_entropy_threshold > 1.0:
        raise ValueError(f"entropy_threshold must be in [0.0, 1.0] (got {entropy_threshold!r})")

    def _classify(
        text: str,
        labels: Sequence[str],
        *,
        model_backend: Any | None = model_backend,
        max_text_chars: int = bound_max_chars,
        timeout_s: float = bound_timeout,
    ) -> ClassificationResult:
        req_chars = _validate_positive_int(max_text_chars, "max_text_chars")
        req_timeout = _validate_timeout(timeout_s)
        return classify(
            text,
            labels,
            model_backend=model_backend,
            max_text_chars=min(req_chars, bound_max_chars),
            timeout_s=min(req_timeout, bound_timeout),
        )

    def _score_routing_candidates(
        task_ir: Mapping[str, Any] | str | None,
        candidates: Sequence[str | Mapping[str, Any]],
        *,
        scorer_fn: Callable[..., Any] | None = scorer_fn,
        max_candidates: int = bound_max_candidates,
    ) -> list[ScoredCandidate]:
        req_cap = _validate_positive_int(max_candidates, "max_candidates")
        return score_routing_candidates(
            task_ir,
            candidates,
            scorer_fn=scorer_fn,
            max_candidates=min(req_cap, bound_max_candidates),
        )

    def _score_uncertainty(
        logprobs: Sequence[float] | Mapping[str, float] | Sequence[Mapping[str, Any]],
        *,
        entropy_threshold: float = bound_entropy_threshold,
    ) -> UncertaintySummary:
        return score_uncertainty(logprobs, entropy_threshold=entropy_threshold)

    _classify.__name__ = "classify"
    _classify.__doc__ = classify.__doc__
    _score_routing_candidates.__name__ = "score_routing_candidates"
    _score_routing_candidates.__doc__ = score_routing_candidates.__doc__
    _score_uncertainty.__name__ = "score_uncertainty"
    _score_uncertainty.__doc__ = score_uncertainty.__doc__

    return {
        "classify": _classify,
        "score_routing_candidates": _score_routing_candidates,
        "score_uncertainty": _score_uncertainty,
    }


__all__ = [
    "ClassificationResult",
    "ScoredCandidate",
    "UncertaintySummary",
    "build_cm4_repl_namespace",
    "classify",
    "score_routing_candidates",
    "score_uncertainty",
]
