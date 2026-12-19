"""Answer-tail confidence and queue-aware value of information."""

from __future__ import annotations

import math
import os
import re
from dataclasses import asdict, dataclass
from typing import Any


def _env_float(name: str, default: float, *, min_value: float) -> float:
    try:
        value = float(os.environ[name])
    except (KeyError, ValueError, OverflowError):
        return default
    return value if math.isfinite(value) and value >= min_value else default


def uncertainty_gate_mode() -> str:
    mode = os.environ.get("ORCHESTRATOR_UNCERTAINTY_GATE_MODE", "shadow").strip().lower()
    return mode if mode in {"off", "shadow", "enforce"} else "off"


@dataclass
class TokenConfidenceSummary:
    token_count: int
    mean_logprob: float | None
    min_logprob: float | None
    min_top1_top2_margin: float | None
    mean_top1_top2_margin: float | None
    answer_window_tokens: int
    explicit_consult: bool = False
    consult_reason: str = ""


def extract_explicit_consult(text: str) -> tuple[bool, str]:
    visible = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", text or "", flags=re.I | re.S)
    match = re.search(r"<consult>(.*?)</consult>", visible, flags=re.I | re.S)
    return (True, match.group(1).strip()) if match else (False, "")


def _logprob(candidate: Any) -> float | None:
    if not isinstance(candidate, dict):
        return None
    try:
        if "logprob" in candidate:
            value = float(candidate["logprob"])
        else:
            prob = float(candidate["prob"])
            if not 0 < prob <= 1:
                return None
            value = math.log(prob)
        return value if math.isfinite(value) and value <= 0 else None
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def summarize_completion_probabilities(
    completion_probabilities: Any, *, answer_text: str = "", tail_window: int = 16
) -> TokenConfidenceSummary:
    explicit, reason = extract_explicit_consult(answer_text)
    rows = completion_probabilities if isinstance(completion_probabilities, list) else []
    window = rows[-tail_window:] if isinstance(tail_window, int) and tail_window > 0 else []
    logprobs, margins = [], []
    for row in window:
        if not isinstance(row, dict):
            continue
        candidates = row.get("top_logprobs") or row.get("probs") or []
        if not isinstance(candidates, list):
            candidates = []
        values = sorted((v for c in candidates if (v := _logprob(c)) is not None), reverse=True)
        chosen = _logprob(row)
        if chosen is None and values:
            chosen = values[0]
        if chosen is not None:
            logprobs.append(chosen)
        if len(values) >= 2:
            margins.append(values[0] - values[1])
    return TokenConfidenceSummary(
        token_count=len(rows),
        mean_logprob=sum(logprobs) / len(logprobs) if logprobs else None,
        min_logprob=min(logprobs) if logprobs else None,
        min_top1_top2_margin=min(margins) if margins else None,
        mean_top1_top2_margin=sum(margins) / len(margins) if margins else None,
        answer_window_tokens=len(window),
        explicit_consult=explicit,
        consult_reason=reason,
    )


@dataclass
class UncertaintyDecision:
    action: str
    voi_margin: float
    estimated_gain: float
    effective_cost: float
    reason: str
    mode: str
    summary: dict[str, Any]


def evaluate_uncertainty_voi(
    summary: TokenConfidenceSummary,
    *,
    queue_depth_gpu1: int = 0,
    queue_depth_arch: int = 0,
    is_code_task: bool = False,
) -> UncertaintyDecision:
    mode = uncertainty_gate_mode()
    data = asdict(summary)
    try:
        max_tokens = int(os.environ.get("ORCHESTRATOR_UNCERTAINTY_GATE_MAX_TOKENS", "200"))
    except ValueError:
        max_tokens = 200
    if mode != "off" and max_tokens > 0 and summary.token_count > max_tokens:
        return UncertaintyDecision("accept", 0.0, 0.0, 0.0, "long_output_skip", mode, data)
    lp_low = _env_float("ORCHESTRATOR_UNCERTAINTY_GATE_LP_LOW", 0.15, min_value=0.0)
    lp_span = _env_float("ORCHESTRATOR_UNCERTAINTY_GATE_LP_SPAN", 0.60, min_value=0.05)
    if summary.explicit_consult:
        uncertainty = 0.85
        signal = "explicit_consult"
    elif summary.mean_logprob is not None:
        uncertainty = min(1.0, max(0.0, (-summary.mean_logprob - lp_low) / lp_span))
        signal = "mean_logprob"
    elif summary.min_top1_top2_margin is not None:
        margin = summary.min_top1_top2_margin
        uncertainty = min(1.0, max(0.0, (2.0 - margin) / 1.4))
        if summary.min_logprob is not None:
            tail_risk = min(1.0, max(0.0, (-summary.min_logprob - 1.5) / 1.5))
            uncertainty = max(uncertainty, tail_risk)
        signal = "min_margin_fallback"
    else:
        return UncertaintyDecision("accept", 0.0, 0.0, 0.0, "no_logprob_signal", mode, data)
    data["uncertainty_score"] = uncertainty
    data["uncertainty_signal"] = signal
    gpu_cost = 0.12 * (1.0 + 0.5 * max(0, queue_depth_gpu1))
    arch_cost = 0.35 * (1.0 + 0.85 * max(0, queue_depth_arch))
    gpu_gain = uncertainty * (0.65 if is_code_task else 0.45)
    arch_gain = uncertainty * (0.55 if is_code_task else 0.72)
    options = [(gpu_gain - gpu_cost, "escalate_gpu1", gpu_gain, gpu_cost)]
    if queue_depth_arch < 2:
        options.append((arch_gain - arch_cost, "consult_architect", arch_gain, arch_cost))
    voi, action, gain, cost = max(options, key=lambda item: item[0])
    if voi <= 0:
        return UncertaintyDecision("accept", voi, gain, cost, "nonpositive_voi", mode, data)
    return UncertaintyDecision(action, voi, gain, cost, "positive_voi", mode, data)
