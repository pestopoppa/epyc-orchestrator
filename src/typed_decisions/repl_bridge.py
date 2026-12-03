"""ORCH-JAZ-TYPED-INVOKE-AND-BUDGET-1: REPL bridge for scoped escalation + typed gates.

Two JAZ operator patterns, adapted to the local orchestrator (no LiteLLM, no
USD budgets, no unbounded self-recursion):

* **Scoped escalation helper** — :func:`scoped_escalate` / :func:`make_escalate_helper`
  run one sub-agent call under a :class:`ConfigOverride` (role/model override),
  charged against a deterministic :class:`TokenWallClockBudgetPool` (tokens +
  wall-clock seconds) and an explicit :class:`RecursionLimit`. Every limit is
  fail-closed: exhaustion raises :class:`BudgetExhausted` /
  :class:`RecursionLimitExceeded` *before* the next call is made.
* **Zero-extra-hop typed gate** — :func:`classify_turn`, :func:`check_response`
  and :func:`should_escalate` expose the deterministic ``src.typed_decisions``
  classifiers (``OfflineHeuristicClassifier`` / ``offline_heuristic_self_check``)
  as plain Python callables inside the REPL. They never invoke a model
  (``llm_hops == 0``), so the REPL can gate escalation without paying a hop.

Default-off: :func:`build_repl_bindings` returns ``{}`` and
:func:`install_repl_bindings` leaves the namespace untouched unless explicitly
enabled (``enabled=True`` or ``ORCHESTRATOR_JAZ_TYPED_INVOKE=1``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import os
import threading
import time
from typing import Any, Iterator

JAZ_TYPED_INVOKE_ENV = "ORCHESTRATOR_JAZ_TYPED_INVOKE"

#: Hard ceiling on any configured recursion depth (no unbounded self-recursion).
MAX_RECURSION_DEPTH_CEILING = 8


def jaz_typed_invoke_enabled(enabled: bool | None = None) -> bool:
    """Resolve the default-off opt-in (explicit arg wins over the env var)."""
    if enabled is not None:
        return bool(enabled)
    return os.environ.get(JAZ_TYPED_INVOKE_ENV, "0").strip().lower() in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------


class BudgetExhausted(RuntimeError):
    """Raised when a token or wall-clock budget is exhausted (fail-closed)."""


class RecursionLimitExceeded(RuntimeError):
    """Raised when an escalation would exceed the explicit recursion limit."""


def _require_positive_finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return float(value)


class TokenWallClockBudgetPool:
    """Deterministic shared token + wall-clock budget (replaces JAZ USD budgets).

    The clock is injectable for deterministic tests. Once exhausted, the pool
    stays exhausted (latching, fail-closed).
    """

    def __init__(
        self,
        max_tokens: int,
        max_wall_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError(f"max_tokens must be a positive int, got {max_tokens!r}")
        self.max_tokens = max_tokens
        self.max_wall_seconds = _require_positive_finite("max_wall_seconds", max_wall_seconds)
        self._clock = clock
        self._start = float(clock())
        self._used_tokens = 0
        self._exhausted_reason: str | None = None
        self._lock = threading.Lock()

    @property
    def used_tokens(self) -> int:
        return self._used_tokens

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.max_tokens - self._used_tokens)

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, float(self._clock()) - self._start)

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.max_wall_seconds - self.elapsed_seconds)

    @property
    def exhausted_reason(self) -> str | None:
        return self._exhausted_reason

    def _latch(self, reason: str) -> None:
        if self._exhausted_reason is None:
            self._exhausted_reason = reason
        raise BudgetExhausted(self._exhausted_reason)

    def check(self) -> None:
        """Raise :class:`BudgetExhausted` if no budget remains for another call."""
        with self._lock:
            if self._exhausted_reason is not None:
                raise BudgetExhausted(self._exhausted_reason)
            if self._used_tokens >= self.max_tokens:
                self._latch(f"token budget exhausted ({self._used_tokens}/{self.max_tokens})")
            if self.elapsed_seconds >= self.max_wall_seconds:
                self._latch(
                    f"wall-clock budget exhausted "
                    f"({self.elapsed_seconds:.3f}s/{self.max_wall_seconds:.3f}s)"
                )

    def charge(self, tokens: int) -> None:
        """Record *tokens* spent; raises (and latches) if the pool is now over budget."""
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
            raise ValueError(f"tokens must be a non-negative int, got {tokens!r}")
        with self._lock:
            self._used_tokens += tokens
            if self._used_tokens > self.max_tokens:
                self._latch(f"token budget exceeded ({self._used_tokens}/{self.max_tokens})")
            if self.elapsed_seconds > self.max_wall_seconds:
                self._latch(
                    f"wall-clock budget exceeded "
                    f"({self.elapsed_seconds:.3f}s/{self.max_wall_seconds:.3f}s)"
                )

    def snapshot(self) -> dict[str, Any]:
        return {
            "max_tokens": self.max_tokens,
            "used_tokens": self._used_tokens,
            "remaining_tokens": self.remaining_tokens,
            "max_wall_seconds": self.max_wall_seconds,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "exhausted_reason": self._exhausted_reason,
        }


class RecursionLimit:
    """Explicit, bounded escalation depth (``0`` forbids any escalation)."""

    def __init__(self, max_depth: int) -> None:
        if isinstance(max_depth, bool) or not isinstance(max_depth, int):
            raise ValueError(f"max_depth must be an int, got {max_depth!r}")
        if not 0 <= max_depth <= MAX_RECURSION_DEPTH_CEILING:
            raise ValueError(
                f"max_depth must be in [0, {MAX_RECURSION_DEPTH_CEILING}], got {max_depth}"
            )
        self.max_depth = max_depth
        self._depth = 0
        self._lock = threading.Lock()

    @property
    def depth(self) -> int:
        return self._depth

    @contextmanager
    def enter(self) -> Iterator[int]:
        with self._lock:
            if self._depth >= self.max_depth:
                raise RecursionLimitExceeded(
                    f"recursion limit reached (depth={self._depth}, max_depth={self.max_depth})"
                )
            self._depth += 1
            depth = self._depth
        try:
            yield depth
        finally:
            with self._lock:
                self._depth -= 1


# ---------------------------------------------------------------------------
# Scoped escalation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfigOverride:
    """Scoped role/model override applied on top of a base invoke config."""

    role: str
    model: str | None = None
    max_tokens: int | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("ConfigOverride.role must be a non-empty string")

    def apply(self, base: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Return a new config dict; *base* is never mutated."""
        merged: dict[str, Any] = dict(base or {})
        merged.update(dict(self.extra))
        merged["role"] = self.role
        if self.model is not None:
            merged["model"] = self.model
        if self.max_tokens is not None:
            merged["max_tokens"] = self.max_tokens
        return merged


@dataclass(frozen=True)
class EscalationResult:
    text: str
    tokens: int
    elapsed_seconds: float
    depth: int
    role: str


InvokeFn = Callable[[str, Mapping[str, Any]], Any]


def estimate_tokens(text: str) -> int:
    """Deterministic conservative token estimate (ceil(chars / 4))."""
    return (len(text) + 3) // 4


def _normalize_invoke_output(raw: Any, prompt: str) -> tuple[str, int]:
    if isinstance(raw, tuple) and len(raw) == 2:
        text, tokens = raw
    elif isinstance(raw, Mapping):
        text = raw.get("text", raw.get("content", ""))
        tokens = raw.get("tokens")
    else:
        text, tokens = raw, None
    text = "" if text is None else str(text)
    if tokens is None:
        tokens = estimate_tokens(prompt) + estimate_tokens(text)
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise ValueError(f"invoke returned invalid token count: {tokens!r}")
    return text, tokens


def scoped_escalate(
    invoke: InvokeFn,
    prompt: str,
    *,
    override: ConfigOverride,
    budget: TokenWallClockBudgetPool,
    recursion: RecursionLimit,
    base_config: Mapping[str, Any] | None = None,
) -> EscalationResult:
    """Run one escalation under override + budget + recursion limit (fail-closed)."""
    budget.check()
    with recursion.enter() as depth:
        config = override.apply(base_config)
        if "max_tokens" not in config or int(config["max_tokens"]) > budget.remaining_tokens:
            config["max_tokens"] = budget.remaining_tokens
        start = budget.elapsed_seconds
        raw = invoke(prompt, config)
        text, tokens = _normalize_invoke_output(raw, prompt)
        budget.charge(tokens)
        return EscalationResult(
            text=text,
            tokens=tokens,
            elapsed_seconds=budget.elapsed_seconds - start,
            depth=depth,
            role=override.role,
        )


def make_escalate_helper(
    invoke: InvokeFn,
    *,
    budget: TokenWallClockBudgetPool,
    recursion: RecursionLimit,
    base_config: Mapping[str, Any] | None = None,
) -> Callable[..., EscalationResult]:
    """Return compact ``escalate(prompt, role=..., model=None, **extra)`` for the REPL."""

    def escalate(
        prompt: str,
        role: str,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        **extra: Any,
    ) -> EscalationResult:
        override = ConfigOverride(role=role, model=model, max_tokens=max_tokens, extra=extra)
        return scoped_escalate(
            invoke,
            prompt,
            override=override,
            budget=budget,
            recursion=recursion,
            base_config=base_config,
        )

    return escalate


# ---------------------------------------------------------------------------
# Zero-extra-hop typed classifiers
# ---------------------------------------------------------------------------


def classify_turn(
    prompt: str,
    context: str = "",
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministic risk/intent classification (no model call)."""
    from src.typed_decisions.predispatch_classifier import (
        OfflineHeuristicClassifier,
        proposed_posture,
    )

    risk, intent, confidence, rationale = OfflineHeuristicClassifier().classify(
        prompt=str(prompt or ""), context=str(context or ""), tools=tools
    )
    return {
        "risk": risk.value,
        "intent": intent.value,
        "confidence": confidence,
        "rationale": rationale,
        "proposed_decision": proposed_posture(risk, intent).value,
        "llm_hops": 0,
    }


def check_response(
    prompt: str,
    response_text: str,
    *,
    finish_reason: str | None = None,
    error: str | None = None,
    tool_calls_count: int = 0,
) -> dict[str, Any]:
    """Deterministic satisfied/confidence self-check of a response (no model call)."""
    from src.typed_decisions.self_check import SelfCheckInput, offline_heuristic_self_check

    verdict = offline_heuristic_self_check(
        SelfCheckInput(
            prompt=str(prompt or ""),
            response_text=str(response_text or ""),
            finish_reason=finish_reason,
            error=error,
            tool_calls_count=tool_calls_count,
        )
    )
    return {
        "satisfied": verdict.satisfied,
        "confidence": verdict.confidence,
        "llm_hops": 0,
    }


def should_escalate(
    prompt: str,
    response_text: str,
    *,
    min_confidence: float = 0.75,
    allow_high_risk: bool = False,
    finish_reason: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Gate escalation with the typed classifiers; zero extra LLM hops.

    Escalate when the response is unsatisfied or low-confidence, unless the turn
    is classified high-risk (fail-closed: never escalate high-risk turns unless
    ``allow_high_risk``).
    """
    turn = classify_turn(prompt)
    check = check_response(prompt, response_text, finish_reason=finish_reason, error=error)
    if turn["risk"] == "high" and not allow_high_risk:
        escalate, reason = False, "blocked_high_risk"
    elif not check["satisfied"]:
        escalate, reason = True, "unsatisfied"
    elif check["confidence"] < min_confidence:
        escalate, reason = True, "low_confidence"
    else:
        escalate, reason = False, "satisfied"
    return {
        "escalate": escalate,
        "reason": reason,
        "risk": turn["risk"],
        "intent": turn["intent"],
        "satisfied": check["satisfied"],
        "confidence": check["confidence"],
        "llm_hops": 0,
    }


# ---------------------------------------------------------------------------
# REPL wiring (default-off)
# ---------------------------------------------------------------------------


def build_repl_bindings(
    invoke: InvokeFn | None = None,
    *,
    budget: TokenWallClockBudgetPool | None = None,
    recursion: RecursionLimit | None = None,
    base_config: Mapping[str, Any] | None = None,
    enabled: bool | None = None,
) -> dict[str, Callable[..., Any]]:
    """Return REPL-callable helpers; ``{}`` when the opt-in is off.

    ``escalate`` is only bound when *invoke*, *budget* and *recursion* are all
    provided (no implicit/unbounded budgets).
    """
    if not jaz_typed_invoke_enabled(enabled):
        return {}
    bindings: dict[str, Callable[..., Any]] = {
        "classify_turn": classify_turn,
        "check_response": check_response,
        "should_escalate": should_escalate,
    }
    if invoke is not None:
        if budget is None or recursion is None:
            raise ValueError("escalate requires an explicit budget and recursion limit")
        bindings["escalate"] = make_escalate_helper(
            invoke, budget=budget, recursion=recursion, base_config=base_config
        )
    return bindings


def install_repl_bindings(
    namespace: MutableMapping[str, Any],
    invoke: InvokeFn | None = None,
    **kwargs: Any,
) -> list[str]:
    """Install :func:`build_repl_bindings` into *namespace*; returns installed names."""
    bindings = build_repl_bindings(invoke, **kwargs)
    namespace.update(bindings)
    return sorted(bindings)
