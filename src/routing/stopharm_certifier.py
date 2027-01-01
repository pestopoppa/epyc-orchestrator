"""Independent request-level stop-harm calibration and a request-local stream hook."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Any


@dataclass(frozen=True)
class Checkpoint:
    score: float
    answer_correct: bool
    # Full reference tokens minus all stopped-policy tokens, including the answer.
    tokens_saved: int


@dataclass(frozen=True)
class CalibrationRequest:
    reference_correct: bool
    checkpoints: tuple[Checkpoint, ...]


@dataclass(frozen=True)
class StopHarmCertificate:
    threshold: float
    confirmation: int
    requests: int
    envelope_losses: int
    upper_bound: float
    mean_tokens_saved: float


def _finite(value: object) -> bool:
    try:
        return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)
    except OverflowError:
        return False


def exact_binomial_ucb(losses: int, requests: int, delta: float) -> float:
    """One-sided Clopper–Pearson upper bound; invalid counts return 1."""
    if (
        type(losses) is not int
        or type(requests) is not int
        or not 0 <= losses < requests
        or not _finite(delta)
        or not 0 < delta < 1
    ):
        return 1.0

    from scipy.special import betainccinv

    bound = float(betainccinv(losses + 1, requests - losses, delta))
    return bound if isfinite(bound) else 1.0


def _next_streak(score: float, threshold: float, streak: int) -> int:
    return streak + 1 if score <= threshold else 0


def certify_stopping(
    requests: Sequence[CalibrationRequest],
    thresholds: Sequence[float],
    *,
    alpha: float,
    delta: float,
    confirmation: int = 1,
) -> StopHarmCertificate | None:
    """Select the highest empirical savings among passing policies and full decoding.

    Freeze the predictor, ascending grid, confirmation rule, reference and answer
    protocol before drawing independent, identically distributed calibration requests
    from the deployment population. A request with no eligible checkpoint contributes
    zero loss. The first failing cumulative-envelope test ends the fixed sequence.
    """
    if (
        not isinstance(requests, Sequence)
        or not requests
        or not isinstance(thresholds, Sequence)
        or not thresholds
        or not _finite(alpha)
        or not _finite(delta)
        or not (0 < alpha < 1 and 0 < delta < 1)
        or type(confirmation) is not int
        or confirmation < 1
        or any(not _finite(t) for t in thresholds)
        or any(a >= b for a, b in zip(thresholds, thresholds[1:]))
    ):
        return None

    for request in requests:
        if (
            not isinstance(request, CalibrationRequest)
            or type(request.reference_correct) is not bool
            or not isinstance(request.checkpoints, tuple)
            or any(
                not isinstance(cp, Checkpoint)
                or not _finite(cp.score)
                or type(cp.answer_correct) is not bool
                or type(cp.tokens_saved) is not int
                for cp in request.checkpoints
            )
        ):
            return None

    envelope = [False] * len(requests)
    best = None
    for threshold in thresholds:
        savings = 0
        for index, request in enumerate(requests):
            streak = 0
            for cp in request.checkpoints:
                streak = _next_streak(cp.score, threshold, streak)
                if streak == confirmation:
                    envelope[index] |= request.reference_correct and not cp.answer_correct
                    savings += cp.tokens_saved
                    break
        losses = sum(envelope)
        upper = exact_binomial_ucb(losses, len(requests), delta)
        if upper > alpha:
            break
        mean_savings = savings / len(requests)
        if mean_savings > (best.mean_tokens_saved if best else 0):
            best = StopHarmCertificate(
                threshold, confirmation, len(requests), losses, upper, mean_savings
            )
    return best


class StopHarmStreamHook:
    """Single-turn interceptor for OpenAI-style llama-server reasoning deltas.

    The scorer receives each observed reasoning chunk in order and owns prefix
    accumulation, tokenization and checkpoint detection. Return None between
    checkpoints. Use the same frozen scorer and answer protocol as calibration.
    A true return asks the caller to close the transport and hand off the prefix.
    """

    def __init__(
        self,
        certificate: StopHarmCertificate | None,
        scorer: Callable[[str], float | None],
        *,
        enabled: bool = False,
    ) -> None:
        self.active = enabled and certificate is not None
        self.stop_reason: str | None = None
        self.tokens_saved: int | None = None
        self._certificate = certificate
        self._scorer = scorer
        self._streak = 0

    def intercept_line(self, line: str) -> bool:
        """Inspect one decoded SSE data line, tolerating framing and malformed JSON."""
        if not self.active or not line.startswith("data:"):
            return False
        payload = line[5:].strip()
        if payload == "[DONE]":
            self.active = False
            return False
        try:
            event = json.loads(payload)
        except ValueError:
            return False
        return self.intercept_event(event)

    def intercept_event(self, event: object) -> bool:
        if not self.active or self.stop_reason or not isinstance(event, dict) or "error" in event:
            return False
        choices = event.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            return False
        choice = choices[0]
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            return False
        if choice.get("finish_reason") or delta.get("content") or delta.get("tool_calls"):
            self.active = False
            return False
        chunk = delta.get("reasoning_content")
        return isinstance(chunk, str) and bool(chunk) and self.intercept_chunk(chunk)

    def intercept_chunk(self, chunk: str) -> bool:
        if not self.active or self.stop_reason or self._certificate is None:
            return False
        score = self._scorer(chunk)
        if score is None:
            return False
        if not _finite(score):
            self.active = False
            return False
        self._streak = _next_streak(score, self._certificate.threshold, self._streak)
        if self._streak < self._certificate.confirmation:
            return False
        self.stop_reason = "stopharm_certified"
        return True

    def record_token_usage(self, *, reference_tokens: int, stopped_tokens: int) -> None:
        """Record paired savings after accounting for the stopped answer."""
        if (
            self.stop_reason
            and type(reference_tokens) is int
            and type(stopped_tokens) is int
            and min(reference_tokens, stopped_tokens) >= 0
        ):
            self.tokens_saved = reference_tokens - stopped_tokens


def audit_stitch_causal_inputs(
    events: Sequence[dict[str, Any]], alternate_events: Sequence[dict[str, Any]]
) -> bool:
    """Check truncation at every step and mutation of each corresponding future suffix."""
    import numpy as np

    from src.routing.stitch_realtrace_detector import causal_features, extract_step_features

    def features(trajectory):
        raw = extract_step_features(deepcopy(list(trajectory)))
        return causal_features(raw, np.zeros(len(raw), dtype=int))

    if not events:
        return False
    full = features(events)
    for end in range(1, len(events) + 1):
        prefix = list(events[:end])
        if not np.array_equal(full[:end], features(prefix)):
            return False
        if not np.array_equal(full[:end], features(prefix + list(alternate_events[end:]))[:end]):
            return False
    return True
