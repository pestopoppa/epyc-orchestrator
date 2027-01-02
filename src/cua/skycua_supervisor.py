# SPDX-License-Identifier: Apache-2.0
"""Offline SkyCUA gating and SpeedCUA supervision for a single rollout."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, Future
from dataclasses import dataclass
from enum import StrEnum
from heapq import nlargest
from itertools import chain
from threading import Lock
from typing import Generic, TypeVar

Observation = TypeVar("Observation")


@dataclass(frozen=True)
class GateScores:
    top2_margin: float
    normalized_op_entropy: float
    normalized_spatial_entropy: float

    @property
    def uncertainty(self) -> float:
        return max(
            1 - self.top2_margin, self.normalized_op_entropy, self.normalized_spatial_entropy
        )


def _distribution_scores(logits: Sequence[float]) -> tuple[float, float]:
    if any(math.isnan(logit) or logit == math.inf for logit in logits):
        raise ValueError("invalid logit")
    valid = [logit for logit in logits if logit != -math.inf]
    if not valid:
        raise ValueError("no valid choices")
    peak = max(valid)
    weights = [math.exp(logit - peak) for logit in valid]
    total = math.fsum(weights)
    probabilities = [weight / total for weight in weights]
    first, second = nlargest(2, chain(probabilities, (0.0,)))
    entropy = -math.fsum(p * math.log(p) for p in probabilities if p)
    return first - second, min(1.0, entropy / math.log(max(2, len(valid))))


def gate_scores(
    op_logits: Sequence[float], spatial_logits: Sequence[Sequence[float]] = ()
) -> GateScores:
    """Score operation logits and zero or more spatial endpoints. -inf masks choices."""
    margin, op_entropy = _distribution_scores(op_logits)
    spatial_entropy = max((_distribution_scores(head)[1] for head in spatial_logits), default=0.0)
    return GateScores(margin, op_entropy, spatial_entropy)


class GateReason(StrEnum):
    INVALID_OUTPUT = "invalid_output"
    UNCERTAINTY = "uncertainty"
    STALL = "stall"


@dataclass(frozen=True)
class GateDecision:
    scores: GateScores | None
    reasons: tuple[GateReason, ...]

    @property
    def escalate(self) -> bool:
        return bool(self.reasons)


class LocalPolicy:
    """Call once per fast step. Progress may be measured independently of screen changes."""

    def __init__(
        self,
        *,
        entropy_threshold: float = 0.8,
        repeated_observation_window: int = 3,
        no_progress_window: int = 3,
    ) -> None:
        if not 0 <= entropy_threshold <= 1:
            raise ValueError("entropy threshold must be in [0, 1]")
        if repeated_observation_window < 2 or no_progress_window < 1:
            raise ValueError("stall windows must allow at least one unchanged or stalled step")
        self.entropy_threshold = entropy_threshold
        self.repeated_observation_window = repeated_observation_window
        self.no_progress_window = no_progress_window
        self.reset()

    def reset(self) -> None:
        self._previous_hash: str | None = None
        self._repeated_observations = 0
        self._no_progress_steps = 0

    def assess(
        self,
        observation_hash: str,
        op_logits: Sequence[float],
        spatial_logits: Sequence[Sequence[float]] = (),
        *,
        made_progress: bool | None = None,
    ) -> GateDecision:
        if observation_hash != self._previous_hash:
            self._repeated_observations = 0
        self._repeated_observations += 1
        self._previous_hash = observation_hash
        self._no_progress_steps = self._no_progress_steps + 1 if made_progress is False else 0

        reasons: list[GateReason] = []
        try:
            scores = gate_scores(op_logits, spatial_logits)
        except ValueError:
            scores = None
            reasons.append(GateReason.INVALID_OUTPUT)
        else:
            if scores.uncertainty > self.entropy_threshold:
                reasons.append(GateReason.UNCERTAINTY)
        if (
            self._repeated_observations >= self.repeated_observation_window
            or self._no_progress_steps >= self.no_progress_window
        ):
            reasons.append(GateReason.STALL)
        return GateDecision(scores, tuple(reasons))


class ReviewKind(StrEnum):
    PLAN = "plan"
    WATCH = "watch"
    INTERVENE = "intervene"
    COMPLETE = "complete"


@dataclass(frozen=True)
class SupervisorReview:
    """Transport payload. The fast tier grounds any plan text in its current observation."""

    kind: ReviewKind
    plan: str = ""

    def __post_init__(self) -> None:
        ReviewKind(self.kind)
        if not isinstance(self.plan, str) or len(self.plan) > 512:
            raise ValueError("a plan must be text of at most 512 characters")


@dataclass(frozen=True)
class CompletionClaim:
    exit_code: int | None = None


@dataclass(frozen=True)
class CompletionVerification:
    accepted: bool
    failed_checks: tuple[str, ...]


class CompletionVerifier(Generic[Observation]):
    """Evaluate every configured postcondition against the current observation."""

    def __init__(self, checks: Mapping[str, Callable[[Observation], bool]]) -> None:
        self._checks = tuple(checks.items())

    def verify(self, claim: CompletionClaim, observation: Observation) -> CompletionVerification:
        # Exit status is claim metadata. Only independent postconditions supply evidence.
        if not self._checks:
            return CompletionVerification(False, ("no_postconditions",))
        failures = []
        for name, check in self._checks:
            try:
                passed = check(observation) is True
            except Exception:
                passed = False
            if not passed:
                failures.append(name)
        return CompletionVerification(not failures, tuple(failures))


class SupervisorState(StrEnum):
    FAST = "fast"
    TAKEOVER = "takeover"
    HAND_BACK = "hand_back"
    COMPLETE = "complete"


@dataclass(frozen=True)
class Handback(Generic[Observation]):
    observation: Observation
    actions: tuple[str, ...]


@dataclass(frozen=True)
class DecisionBoundary(Generic[Observation]):
    state: SupervisorState
    review: SupervisorReview | None = None
    handback: Handback[Observation] | None = None
    verification: CompletionVerification | None = None


class AsymmetricSupervisor(Generic[Observation]):
    """Coordinate external fast and supervisor tiers without owning either backend.

    Supply a fresh observation at each boundary. The caller owns the background
    executor and schedules fast actions only after a FAST boundary. Callbacks
    must not reenter the coordinator.
    """

    INTERVENTIONS_BEFORE_TAKEOVER = 6
    MAX_TAKEOVER_STEPS = 8

    def __init__(self, executor: Executor, verifier: CompletionVerifier[Observation]) -> None:
        self._executor = executor
        self._verifier = verifier
        self._lock = Lock()
        self._pending: Future[SupervisorReview] | None = None
        self._state = SupervisorState.FAST
        self._interventions = 0
        self._actions: list[str] = []

    def request_review(
        self, observation: Observation, review: Callable[[Observation], SupervisorReview]
    ) -> bool:
        """Queue a plan or watch call. A finished review still owns the slot until merged."""
        with self._lock:
            if self._state != SupervisorState.FAST or self._pending is not None:
                return False
            self._pending = self._executor.submit(review, observation)
            return True

    def decision_boundary(
        self, observation: Observation, *, completion_claim: CompletionClaim | None = None
    ) -> DecisionBoundary[Observation]:
        """Merge a ready review once. An explicit completion claim drains any pending review."""
        with self._lock:
            if self._state == SupervisorState.COMPLETE:
                return DecisionBoundary(self._state)

            review = None
            handback = None
            verification = None
            if self._state == SupervisorState.HAND_BACK:
                handback = Handback(observation, tuple(self._actions))
                self._actions.clear()
                self._state = SupervisorState.FAST
            if self._pending is not None and (self._pending.done() or completion_claim is not None):
                pending, self._pending = self._pending, None
                try:
                    review = pending.result()
                except Exception:
                    self._interventions = 0
                    raise
                if review.kind == ReviewKind.INTERVENE:
                    self._interventions += 1
                else:
                    self._interventions = 0
                if self._interventions == self.INTERVENTIONS_BEFORE_TAKEOVER:
                    self._state = SupervisorState.TAKEOVER
                    self._interventions = 0
                if review.kind == ReviewKind.COMPLETE and completion_claim is None:
                    completion_claim = CompletionClaim()
            if completion_claim is not None:
                verification = self._verifier.verify(completion_claim, observation)
                if verification.accepted:
                    self._state = SupervisorState.COMPLETE
                    self._actions.clear()
            return DecisionBoundary(self._state, review, handback, verification)

    def takeover_step(self, act: Callable[[], str]) -> None:
        """Execute one supervisor step and record its action summary for handback."""
        with self._lock:
            if self._state != SupervisorState.TAKEOVER:
                raise RuntimeError("takeover is inactive")
            try:
                self._actions.append(act())
            except BaseException:
                self._state = SupervisorState.HAND_BACK
                raise
            if len(self._actions) == self.MAX_TAKEOVER_STEPS:
                self._state = SupervisorState.HAND_BACK

    def finish_takeover(self) -> None:
        """End takeover early. The next boundary supplies the handback observation."""
        with self._lock:
            if self._state != SupervisorState.TAKEOVER:
                raise RuntimeError("takeover is inactive")
            self._state = SupervisorState.HAND_BACK
