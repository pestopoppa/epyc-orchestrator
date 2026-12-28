"""LB-3 — Reviewer control-plane sampling, quick_mode tiering, and fan-out scaling.

Pure, deterministic, zero-inference policies sitting ABOVE ``policy_reducer``:

1. **Deterministic k% sampling (``sample_rate`` / ``k_percent``)**:
   Keyed by ``(session_id, task_id)`` via SHA-256 so replay is strictly
   reproducible across runs and processes. Critical, escalated, and HG-3
   protected-action items are NEVER randomly dropped (explicit override).

2. **``quick_mode`` tier wiring (``ReviewTier``)**:
   Routes low-risk / low-to-medium complexity sampled items to
   ``ArchitectReviewService.QUICK_REVIEW_PROMPT`` (``quick_mode=True``) while
   keeping complex, critical, high-risk, and escalated items on full architect
   review (``REVIEW_PROMPT_TEMPLATE``, ``quick_mode=False``).

3. **Task-type-gated fan-out effort-scaling**:
   Scales agent and call budgets by task type and complexity (e.g., simple
   tasks: ``1`` agent / ``3-10`` calls; complex/comparison/architectural tasks:
   ``2-4`` agents with explicit call ceiling ``24``) with fail-closed cap
   validation.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from src.autopilot_core.protected_actions import classify_protected_action
from src.proactive_delegation.complexity import classify_task_complexity, has_thinking_trigger
from src.proactive_delegation.types import ComplexitySignals, TaskComplexity

HARD_MAX_AGENTS_CEILING = 4
HARD_MAX_CALLS_CEILING = 24
ABSOLUTE_MAX_CALLS_CEILING = 100

COMPLEXITY_RANK: dict[TaskComplexity, int] = {
    TaskComplexity.TRIVIAL: 0,
    TaskComplexity.SIMPLE: 1,
    TaskComplexity.MODERATE: 2,
    TaskComplexity.COMPLEX: 3,
}

_CRITICAL_RISK_CLASSES = frozenset({"critical", "high"})
_CRITICAL_PRIORITIES = frozenset({"critical", "urgent"})

_TRIVIAL_TASK_TYPES = frozenset({"trivial", "chat", "factual"})
_SIMPLE_TASK_TYPES = frozenset({"simple", "qa", "lookup", "single_step"})
_MODERATE_TASK_TYPES = frozenset(
    {"moderate", "implementation", "code", "refactor", "debug", "research", "analysis"}
)
_COMPLEX_COMPARISON_TASK_TYPES = frozenset(
    {
        "complex",
        "comparison",
        "compare",
        "architectural",
        "architecture",
        "design",
        "system_design",
        "tradeoff",
        "evaluation",
        "ablation",
        "multi_agent",
    }
)


class ReviewTier(str, Enum):
    """Review depth tier selected by LB-3 policy."""

    SKIP = "skip"
    QUICK_MODE = "quick_mode"
    FULL_ARCHITECT = "full_architect"


class FanoutCapError(ValueError):
    """Raised when fan-out effort-scaling inputs or caps fail closed."""


def _validate_int_cap(value: Any, name: str, *, lo: int = 1, hi: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FanoutCapError(f"{name} must be an integer, got {value!r}")
    if value < lo:
        raise FanoutCapError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise FanoutCapError(f"{name} must be <= {hi}, got {value}")
    return value


def _validate_unit_rate(value: Any, name: str, *, lo: float = 0.0, hi: float = 1.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < lo or val > hi:
        raise ValueError(f"{name} must be finite and in [{lo}, {hi}], got {value!r}")
    return val


def resolve_sample_rate(
    *,
    sample_rate: float | None = None,
    k_percent: float | None = None,
) -> float:
    """Validate and normalize ``sample_rate`` in [0.0, 1.0] or ``k_percent`` in [0, 100]."""
    if sample_rate is None and k_percent is None:
        return 1.0
    if sample_rate is not None:
        rate = _validate_unit_rate(sample_rate, "sample_rate", lo=0.0, hi=1.0)
    else:
        rate = None
    if k_percent is not None:
        pct = _validate_unit_rate(k_percent, "k_percent", lo=0.0, hi=100.0)
        pct_rate = pct / 100.0
        if rate is not None and abs(rate - pct_rate) > 1e-6:
            raise ValueError(
                f"conflicting sample_rate={rate!r} and k_percent={pct!r}"
            )
        rate = pct_rate
    assert rate is not None
    return rate


def deterministic_sample_draw(
    session_id: Any,
    task_id: Any,
    *,
    seed: int | str = 0,
    subtask_id: Any | None = None,
) -> float:
    """Return a deterministic uniform float in [0.0, 1.0) keyed by (session_id, task_id)."""
    payload: dict[str, Any] = {
        "seed": seed if isinstance(seed, (int, str)) and not isinstance(seed, bool) else str(seed),
        "session_id": "" if session_id is None else str(session_id),
        "task_id": "" if task_id is None else str(task_id),
    }
    if subtask_id is not None:
        payload["subtask_id"] = str(subtask_id)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(blob.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def is_critical_or_escalated(
    task_ir: Mapping[str, Any] | None = None,
    step: Mapping[str, Any] | None = None,
    *,
    signals: ComplexitySignals | None = None,
    critical: bool = False,
    escalated: bool = False,
    risk_class: str | None = None,
    priority: str | None = None,
    action_context: Mapping[str, Any] | str | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Determine whether an item is critical/escalated and must never be randomly dropped."""
    reasons: list[str] = []
    task = task_ir or {}
    sub = step or {}

    if critical or bool(task.get("critical")) or bool(sub.get("critical")):
        reasons.append("explicit_critical")

    if escalated or bool(task.get("escalated")) or bool(sub.get("escalated")):
        reasons.append("explicit_escalated")

    eff_risk = str(
        risk_class or sub.get("risk_class") or task.get("risk_class") or ""
    ).strip().lower()
    if eff_risk in _CRITICAL_RISK_CLASSES:
        reasons.append(f"risk_class:{eff_risk}")

    eff_priority = str(
        priority or sub.get("priority") or task.get("priority") or ""
    ).strip().lower()
    if eff_priority in _CRITICAL_PRIORITIES:
        reasons.append(f"priority:{eff_priority}")

    eff_severity = str(sub.get("severity") or task.get("severity") or "").strip().lower()
    if eff_severity == "critical":
        reasons.append("severity:critical")

    if signals is not None:
        if signals.architect_requested:
            reasons.append("signals:architect_requested")
    if (signals is not None and signals.thinking_requested) or has_thinking_trigger(
        str(task.get("objective") or "")
    ):
        reasons.append("signals:thinking_requested")

    ctx = action_context or sub.get("action_context") or task.get("action_context")
    if ctx is not None:
        assessment = classify_protected_action(ctx)
        if assessment.is_protected:
            reasons.append("protected_action")

    return bool(reasons), tuple(reasons)


def select_review_tier(
    complexity: TaskComplexity,
    *,
    quick_mode_tiering_enabled: bool = False,
    quick_mode_max_complexity: int = 2,
    critical_or_escalated: bool = False,
    risk_class: str | None = None,
) -> tuple[ReviewTier, str]:
    """Select ``QUICK_MODE`` vs ``FULL_ARCHITECT`` for a sampled review item."""
    if critical_or_escalated:
        return ReviewTier.FULL_ARCHITECT, "critical_or_escalated_full_review"

    eff_risk = str(risk_class or "").strip().lower()
    if eff_risk in _CRITICAL_RISK_CLASSES:
        return ReviewTier.FULL_ARCHITECT, f"high_risk_{eff_risk}_full_review"

    if not quick_mode_tiering_enabled:
        return ReviewTier.FULL_ARCHITECT, "quick_mode_tiering_disabled"

    rank = COMPLEXITY_RANK.get(complexity, 0)
    if rank <= quick_mode_max_complexity:
        return ReviewTier.QUICK_MODE, "quick_mode_low_or_medium_complexity"

    return ReviewTier.FULL_ARCHITECT, "complex_full_review"


@dataclass(frozen=True)
class ReviewSamplingConfig:
    """Configuration for LB-3 sampling and ``quick_mode`` tier selection."""

    sample_rate: float = 1.0
    sampling_seed: int | str = 0
    complexity_threshold: int = 0
    per_subtask_review_enabled: bool = True
    quick_mode_tiering_enabled: bool = False
    quick_mode_max_complexity: int = 2
    always_sample_complex: bool = False
    max_session_iterations: int | None = None

    def __post_init__(self) -> None:
        rate = resolve_sample_rate(sample_rate=self.sample_rate)
        object.__setattr__(self, "sample_rate", rate)
        if isinstance(self.complexity_threshold, bool) or not isinstance(
            self.complexity_threshold, int
        ):
            raise ValueError("complexity_threshold must be an integer in [0, 3]")
        if self.complexity_threshold < 0 or self.complexity_threshold > 3:
            raise ValueError("complexity_threshold must be in [0, 3]")
        if isinstance(self.quick_mode_max_complexity, bool) or not isinstance(
            self.quick_mode_max_complexity, int
        ):
            raise ValueError("quick_mode_max_complexity must be an integer in [0, 3]")
        if self.quick_mode_max_complexity < 0 or self.quick_mode_max_complexity > 3:
            raise ValueError("quick_mode_max_complexity must be in [0, 3]")
        if self.max_session_iterations is not None:
            _validate_int_cap(self.max_session_iterations, "max_session_iterations", lo=0)

    @classmethod
    def from_percent(cls, k_percent: float, **kwargs: Any) -> "ReviewSamplingConfig":
        rate = resolve_sample_rate(k_percent=k_percent)
        return cls(sample_rate=rate, **kwargs)


@dataclass(frozen=True)
class ReviewSamplingDecision:
    """Auditable outcome of the LB-3 review sampling & tiering policy."""

    should_review: bool
    review_tier: ReviewTier
    quick_mode: bool
    prompt_template: str | None
    reason: str
    tier_reason: str
    complexity: TaskComplexity
    complexity_rank: int
    sample_rate: float
    k_percent: float
    sample_draw: float
    session_id: str
    task_id: str
    critical_or_escalated: bool
    override_reasons: tuple[str, ...] = ()
    session_cap_reached: bool = False
    reminder_substituted: bool = False

    def to_metadata(self) -> dict[str, Any]:
        """Serialize as telemetry/decision metadata."""
        return {
            "should_review": self.should_review,
            "review_tier": self.review_tier.value,
            "quick_mode": self.quick_mode,
            "prompt_template": self.prompt_template,
            "reason": self.reason,
            "tier_reason": self.tier_reason,
            "complexity": self.complexity.value,
            "complexity_rank": self.complexity_rank,
            "sample_rate": self.sample_rate,
            "k_percent": self.k_percent,
            "sample_draw": self.sample_draw,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "critical_or_escalated": self.critical_or_escalated,
            "override_reasons": list(self.override_reasons),
            "session_cap_reached": self.session_cap_reached,
            "reminder_substituted": self.reminder_substituted,
        }


def evaluate_review_sampling_policy(
    task_ir: Mapping[str, Any] | None = None,
    step: Mapping[str, Any] | None = None,
    *,
    config: ReviewSamplingConfig | None = None,
    sample_rate: float | None = None,
    k_percent: float | None = None,
    sampling_seed: int | str | None = None,
    session_id: Any | None = None,
    task_id: Any | None = None,
    complexity: TaskComplexity | None = None,
    signals: ComplexitySignals | None = None,
    critical: bool = False,
    escalated: bool = False,
    risk_class: str | None = None,
    priority: str | None = None,
    action_context: Mapping[str, Any] | str | None = None,
    session_iterations_used: int | None = None,
    reminder_substituted: bool = False,
) -> ReviewSamplingDecision:
    """Evaluate complexity gate + session cap + k% sampling + quick_mode tier."""
    base = config or ReviewSamplingConfig()
    eff_rate = (
        resolve_sample_rate(sample_rate=sample_rate, k_percent=k_percent)
        if (sample_rate is not None or k_percent is not None)
        else base.sample_rate
    )
    eff_seed = base.sampling_seed if sampling_seed is None else sampling_seed
    task = task_ir or {}
    sub = step or {}

    eff_session_id = "" if session_id is None else str(session_id)
    if session_id is None and task.get("session_id") is not None:
        eff_session_id = str(task.get("session_id"))

    eff_task_id = "" if task_id is None else str(task_id)
    if task_id is None and task.get("task_id") is not None:
        eff_task_id = str(task.get("task_id"))

    if complexity is None:
        text = str(sub.get("action") or task.get("objective") or "")
        eff_complexity, derived_signals = classify_task_complexity(text)
        eff_signals = signals or derived_signals
    else:
        eff_complexity = complexity
        eff_signals = signals

    rank = COMPLEXITY_RANK.get(eff_complexity, 0)
    crit_or_esc, override_reasons = is_critical_or_escalated(
        task,
        sub,
        signals=eff_signals,
        critical=critical,
        escalated=escalated,
        risk_class=risk_class,
        priority=priority,
        action_context=action_context,
    )
    if base.always_sample_complex and eff_complexity == TaskComplexity.COMPLEX:
        if not crit_or_esc:
            crit_or_esc = True
            override_reasons = (*override_reasons, "complexity:complex")

    draw = deterministic_sample_draw(eff_session_id, eff_task_id, seed=eff_seed)
    k_pct = round(eff_rate * 100.0, 6)
    eff_risk = str(risk_class or sub.get("risk_class") or task.get("risk_class") or "").strip() or None

    # 1. Per-session cap check
    if (
        base.max_session_iterations is not None
        and session_iterations_used is not None
        and session_iterations_used >= base.max_session_iterations
    ):
        return ReviewSamplingDecision(
            should_review=False,
            review_tier=ReviewTier.SKIP,
            quick_mode=False,
            prompt_template=None,
            reason="session_cap_reached",
            tier_reason="session_cap_reached",
            complexity=eff_complexity,
            complexity_rank=rank,
            sample_rate=eff_rate,
            k_percent=k_pct,
            sample_draw=draw,
            session_id=eff_session_id,
            task_id=eff_task_id,
            critical_or_escalated=crit_or_esc,
            override_reasons=override_reasons,
            session_cap_reached=True,
            reminder_substituted=reminder_substituted,
        )

    # 2. Global per-subtask review switch
    if not base.per_subtask_review_enabled and not crit_or_esc:
        return ReviewSamplingDecision(
            should_review=False,
            review_tier=ReviewTier.SKIP,
            quick_mode=False,
            prompt_template=None,
            reason="per_subtask_disabled",
            tier_reason="per_subtask_disabled",
            complexity=eff_complexity,
            complexity_rank=rank,
            sample_rate=eff_rate,
            k_percent=k_pct,
            sample_draw=draw,
            session_id=eff_session_id,
            task_id=eff_task_id,
            critical_or_escalated=crit_or_esc,
            override_reasons=override_reasons,
            reminder_substituted=reminder_substituted,
        )

    # 3. Complexity-threshold gate (critical/escalated tasks are never dropped)
    if base.complexity_threshold > 0 and rank < base.complexity_threshold and not crit_or_esc:
        return ReviewSamplingDecision(
            should_review=False,
            review_tier=ReviewTier.SKIP,
            quick_mode=False,
            prompt_template=None,
            reason="complexity_below_threshold",
            tier_reason="complexity_below_threshold",
            complexity=eff_complexity,
            complexity_rank=rank,
            sample_rate=eff_rate,
            k_percent=k_pct,
            sample_draw=draw,
            session_id=eff_session_id,
            task_id=eff_task_id,
            critical_or_escalated=crit_or_esc,
            override_reasons=override_reasons,
            reminder_substituted=reminder_substituted,
        )

    # 4. Deterministic k% sampling (critical/escalated tasks are never dropped)
    if crit_or_esc:
        review_reason = "critical_or_escalated_override"
    elif eff_rate >= 1.0:
        review_reason = "sample_rate_all"
    elif eff_rate <= 0.0 or draw >= eff_rate:
        return ReviewSamplingDecision(
            should_review=False,
            review_tier=ReviewTier.SKIP,
            quick_mode=False,
            prompt_template=None,
            reason="sampled_out",
            tier_reason="sampled_out",
            complexity=eff_complexity,
            complexity_rank=rank,
            sample_rate=eff_rate,
            k_percent=k_pct,
            sample_draw=draw,
            session_id=eff_session_id,
            task_id=eff_task_id,
            critical_or_escalated=crit_or_esc,
            override_reasons=override_reasons,
            reminder_substituted=reminder_substituted,
        )
    else:
        review_reason = "sampled_in"

    # 5. Tier selection (quick_mode vs full_architect)
    tier, tier_reason = select_review_tier(
        eff_complexity,
        quick_mode_tiering_enabled=base.quick_mode_tiering_enabled,
        quick_mode_max_complexity=base.quick_mode_max_complexity,
        critical_or_escalated=crit_or_esc,
        risk_class=eff_risk,
    )
    is_quick = tier is ReviewTier.QUICK_MODE
    return ReviewSamplingDecision(
        should_review=True,
        review_tier=tier,
        quick_mode=is_quick,
        prompt_template="QUICK_REVIEW_PROMPT" if is_quick else "REVIEW_PROMPT_TEMPLATE",
        reason=review_reason,
        tier_reason=tier_reason,
        complexity=eff_complexity,
        complexity_rank=rank,
        sample_rate=eff_rate,
        k_percent=k_pct,
        sample_draw=draw,
        session_id=eff_session_id,
        task_id=eff_task_id,
        critical_or_escalated=crit_or_esc,
        override_reasons=override_reasons,
        reminder_substituted=False,
    )


@dataclass(frozen=True)
class FanoutRule:
    """Static effort-scaling envelope for a task category."""

    task_category: str
    min_agents: int
    max_agents: int
    min_calls: int
    max_calls: int


FANOUT_RULES: dict[str, FanoutRule] = {
    "trivial": FanoutRule("trivial", min_agents=1, max_agents=1, min_calls=1, max_calls=3),
    "simple": FanoutRule("simple", min_agents=1, max_agents=1, min_calls=3, max_calls=10),
    "moderate": FanoutRule("moderate", min_agents=1, max_agents=2, min_calls=4, max_calls=16),
    "complex_comparison": FanoutRule(
        "complex_comparison", min_agents=2, max_agents=4, min_calls=6, max_calls=24
    ),
}


@dataclass(frozen=True)
class FanoutBudget:
    """Resolved agent and call budget for a task under LB-3 fan-out scaling."""

    task_category: str
    task_type: str
    complexity: TaskComplexity
    min_agents: int
    max_agents: int
    recommended_agents: int
    min_calls: int
    max_calls: int
    recommended_calls: int
    call_ceiling: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_category": self.task_category,
            "task_type": self.task_type,
            "complexity": self.complexity.value,
            "min_agents": self.min_agents,
            "max_agents": self.max_agents,
            "recommended_agents": self.recommended_agents,
            "min_calls": self.min_calls,
            "max_calls": self.max_calls,
            "recommended_calls": self.recommended_calls,
            "call_ceiling": self.call_ceiling,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class FanoutCapValidation:
    """Result of fail-closed fan-out cap validation."""

    allowed: bool
    reason: str
    planned_agents: int
    planned_calls: int
    budget: FanoutBudget
    violations: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "planned_agents": self.planned_agents,
            "planned_calls": self.planned_calls,
            "violations": list(self.violations),
            "budget": self.budget.to_dict(),
        }


def _classify_fanout_category(
    task_type: str,
    complexity: TaskComplexity,
    signals: ComplexitySignals | None,
) -> tuple[str, str]:
    norm_type = task_type.strip().lower()
    if norm_type in _COMPLEX_COMPARISON_TASK_TYPES or (
        signals is not None and (signals.has_architecture_keywords or signals.architect_requested)
    ):
        return "complex_comparison", "task_type_or_architecture_comparison"
    if complexity == TaskComplexity.COMPLEX:
        return "complex_comparison", "complex_task_complexity"
    if norm_type in _SIMPLE_TASK_TYPES:
        return "simple", "explicit_simple_task_type"
    if norm_type in _MODERATE_TASK_TYPES:
        if complexity == TaskComplexity.SIMPLE:
            return "simple", "simple_complexity_within_code_task"
        return "moderate", "moderate_task_type"
    if norm_type in _TRIVIAL_TASK_TYPES:
        if complexity == TaskComplexity.TRIVIAL:
            return "trivial", "trivial_task"
        if complexity == TaskComplexity.SIMPLE:
            return "simple", "simple_task_complexity"
        if complexity == TaskComplexity.MODERATE:
            return "moderate", "moderate_task_complexity"
    # Fail-closed conservative fallback for unknown/unrecognized task types.
    if complexity == TaskComplexity.MODERATE:
        return "moderate", "fallback_moderate_complexity"
    if complexity == TaskComplexity.TRIVIAL:
        return "trivial", "fallback_trivial_complexity"
    return "simple", "fail_closed_unknown_task_type_default"


def resolve_fanout_budget(
    task_ir: Mapping[str, Any] | None = None,
    *,
    task_type: str | None = None,
    objective: str | None = None,
    complexity: TaskComplexity | None = None,
    step_count: int | None = None,
    requested_agents: int | None = None,
    requested_calls: int | None = None,
    max_agents_ceiling: int = HARD_MAX_AGENTS_CEILING,
    max_calls_ceiling: int = HARD_MAX_CALLS_CEILING,
    fail_closed_on_overage: bool = True,
) -> FanoutBudget:
    """Resolve task-type-gated fan-out agent/call budget with fail-closed cap validation."""
    agents_ceiling = _validate_int_cap(
        max_agents_ceiling, "max_agents_ceiling", lo=1, hi=HARD_MAX_AGENTS_CEILING * 4
    )
    calls_ceiling = _validate_int_cap(
        max_calls_ceiling, "max_calls_ceiling", lo=1, hi=ABSOLUTE_MAX_CALLS_CEILING
    )
    if step_count is not None:
        _validate_int_cap(step_count, "step_count", lo=0)
    if requested_agents is not None:
        _validate_int_cap(requested_agents, "requested_agents", lo=1)
    if requested_calls is not None:
        _validate_int_cap(requested_calls, "requested_calls", lo=1)

    task = task_ir or {}
    eff_task_type = str(task_type if task_type is not None else task.get("task_type") or "chat")
    eff_objective = str(objective if objective is not None else task.get("objective") or "")
    eff_steps = (
        step_count
        if step_count is not None
        else len((task.get("plan") or {}).get("steps") or [])
    )

    if complexity is None:
        eff_complexity, signals = classify_task_complexity(eff_objective)
    else:
        eff_complexity = complexity
        _, signals = classify_task_complexity(eff_objective) if eff_objective else (complexity, None)

    category, reason = _classify_fanout_category(eff_task_type, eff_complexity, signals)
    rule = FANOUT_RULES[category]

    eff_max_agents = min(rule.max_agents, agents_ceiling)
    eff_min_agents = min(rule.min_agents, eff_max_agents)
    eff_max_calls = min(rule.max_calls, calls_ceiling)
    eff_min_calls = min(rule.min_calls, eff_max_calls)

    if category == "complex_comparison":
        target_agents = max(eff_min_agents, min(eff_max_agents, max(2, eff_steps or 2)))
    elif category == "moderate":
        target_agents = max(eff_min_agents, min(eff_max_agents, 2 if eff_steps >= 2 else 1))
    else:
        target_agents = eff_min_agents

    if requested_agents is not None:
        if requested_agents > eff_max_agents and fail_closed_on_overage:
            raise FanoutCapError(
                f"requested_agents={requested_agents} exceeds cap {eff_max_agents} "
                f"for category={category}"
            )
        target_agents = max(eff_min_agents, min(eff_max_agents, requested_agents))

    scaled_calls = max(eff_min_calls, min(eff_max_calls, target_agents * 4 if category == "complex_comparison" else max(eff_min_calls, eff_steps * 2)))
    if requested_calls is not None:
        if requested_calls > eff_max_calls and fail_closed_on_overage:
            raise FanoutCapError(
                f"requested_calls={requested_calls} exceeds cap {eff_max_calls} "
                f"for category={category}"
            )
        scaled_calls = max(eff_min_calls, min(eff_max_calls, requested_calls))

    return FanoutBudget(
        task_category=category,
        task_type=eff_task_type,
        complexity=eff_complexity,
        min_agents=eff_min_agents,
        max_agents=eff_max_agents,
        recommended_agents=target_agents,
        min_calls=eff_min_calls,
        max_calls=eff_max_calls,
        recommended_calls=scaled_calls,
        call_ceiling=eff_max_calls,
        reason=reason,
    )


def validate_fanout_allocation(
    budget: FanoutBudget,
    *,
    planned_agents: int,
    planned_calls: int,
    fail_closed: bool = False,
) -> FanoutCapValidation:
    """Validate planned agents/calls against ``budget`` (fail-closed on cap breach)."""
    agents = _validate_int_cap(planned_agents, "planned_agents", lo=1)
    calls = _validate_int_cap(planned_calls, "planned_calls", lo=1)

    violations: list[str] = []
    if agents > budget.max_agents:
        violations.append(
            f"planned_agents={agents} exceeds max_agents={budget.max_agents}"
        )
    if calls > budget.max_calls:
        violations.append(
            f"planned_calls={calls} exceeds max_calls={budget.max_calls}"
        )

    allowed = not violations
    reason = "within_budget" if allowed else "; ".join(violations)
    if not allowed and fail_closed:
        raise FanoutCapError(f"Fan-out cap violation ({budget.task_category}): {reason}")

    return FanoutCapValidation(
        allowed=allowed,
        reason=reason,
        planned_agents=agents,
        planned_calls=calls,
        budget=budget,
        violations=tuple(violations),
    )


__all__ = [
    "ABSOLUTE_MAX_CALLS_CEILING",
    "COMPLEXITY_RANK",
    "FANOUT_RULES",
    "HARD_MAX_AGENTS_CEILING",
    "HARD_MAX_CALLS_CEILING",
    "FanoutBudget",
    "FanoutCapError",
    "FanoutCapValidation",
    "FanoutRule",
    "ReviewSamplingConfig",
    "ReviewSamplingDecision",
    "ReviewTier",
    "deterministic_sample_draw",
    "evaluate_review_sampling_policy",
    "is_critical_or_escalated",
    "resolve_fanout_budget",
    "resolve_sample_rate",
    "select_review_tier",
    "validate_fanout_allocation",
]
