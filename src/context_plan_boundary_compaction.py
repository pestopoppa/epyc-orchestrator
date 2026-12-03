"""CF-PB-1: plan-boundary compaction trigger priced by local break-even.

A compaction rewrite replaces a warm (prefix-cached) history with a shorter summary. On llama.cpp the
first request after the rewrite must cold-prefill the whole replacement (prefix-cache invalidation),
while every later request reuses a *shorter* cached prefix and so pays less per-token attention cost
on prefill and decode. The rewrite is only worth it when the remaining turns repay the overhead.

Pricing follows the local protocol (docs/design/cf-plan-boundary-protocol-20261118.md):

* ``overhead`` = first rewrite request cost - first retain request cost (+ summary-generation cost,
  which the protocol excludes from the diagnostic but which must be added before adoption);
* ``later_savings`` = mean(retain - rewrite) over requests 2..N;
* break-even requests = ``1 + ceil(max(0, overhead) / later_savings)`` when ``later_savings > 0``,
  otherwise no finite break-even.

SoL-Pi's formula structure ports; its fixed 12.5 cache ratio does not -- every coefficient here is a
local measurement. The trigger fires ONLY at a plan boundary and only when the local net benefit over
the remaining turns is strictly positive. When it fires, the step progress must travel INTO the
summary request (SoL-Pi #42 drops it); :func:`build_summary_request` enforces that.

The legacy ``len(state.context) > 12000`` OR-trigger in ``src/graph/compaction.py`` is not modified.
Pure functions, no I/O, no inference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

__all__ = [
    "LocalCostModel",
    "RewritePrice",
    "CompactionDecision",
    "MeasuredPairPrice",
    "price_rewrite",
    "price_from_measurements",
    "break_even_requests",
    "decide_plan_boundary_compaction",
    "format_step_progress",
    "build_summary_request",
]


def _check_nonneg(name: str, value: float) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or math.isnan(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative number, got {value!r}")


def _check_count(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")


@dataclass(frozen=True)
class LocalCostModel:
    """Locally measured per-token costs (milliseconds).

    Processed (cold) prompt tokens cost ``prefill_ms_per_token + prefill_ms_per_token_ctx * ctx``;
    reused (cached) tokens cost ``cached_ms_per_token`` each; generated tokens cost
    ``decode_ms_per_token + decode_ms_per_token_ctx * ctx``, where ``ctx`` is the context length
    seen by that token. The ``*_ctx`` terms model attention growth -- the source of later savings.
    """

    prefill_ms_per_token: float
    cached_ms_per_token: float = 0.0
    decode_ms_per_token: float = 0.0
    prefill_ms_per_token_ctx: float = 0.0
    decode_ms_per_token_ctx: float = 0.0
    fixed_request_ms: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "prefill_ms_per_token",
            "cached_ms_per_token",
            "decode_ms_per_token",
            "prefill_ms_per_token_ctx",
            "decode_ms_per_token_ctx",
            "fixed_request_ms",
        ):
            _check_nonneg(name, getattr(self, name))
        if self.cached_ms_per_token > self.prefill_ms_per_token:
            raise ValueError("cached_ms_per_token must not exceed prefill_ms_per_token")

    def request_cost(self, cached: int, processed: int, generated: int) -> float:
        """Cost of one request reusing ``cached`` tokens, prefilling ``processed`` and decoding ``generated``."""
        _check_count("cached", cached)
        _check_count("processed", processed)
        _check_count("generated", generated)
        cost = self.fixed_request_ms + cached * self.cached_ms_per_token
        # Processed tokens sit at positions cached .. cached+processed-1; sum of positions in closed form.
        pos_sum = processed * cached + processed * (processed - 1) / 2
        cost += processed * self.prefill_ms_per_token + self.prefill_ms_per_token_ctx * pos_sum
        start = cached + processed
        gen_sum = generated * start + generated * (generated - 1) / 2
        cost += generated * self.decode_ms_per_token + self.decode_ms_per_token_ctx * gen_sum
        return cost


def break_even_requests(overhead: float, later_savings: float) -> int | None:
    """``1 + ceil(max(0, overhead) / later_savings)`` or ``None`` when later savings are not positive."""
    if math.isnan(overhead) or math.isnan(later_savings):
        return None
    if later_savings <= 0:
        return None
    return 1 + math.ceil(max(0.0, overhead) / later_savings)


@dataclass(frozen=True)
class RewritePrice:
    overhead_ms: float
    later_savings_ms: float  # mean per-request savings on requests 2..N
    summary_generation_ms: float
    retain_costs_ms: tuple[float, ...]
    rewrite_costs_ms: tuple[float, ...]
    break_even_requests: int | None
    net_benefit_ms: float  # sum(retain) - sum(rewrite) - summary generation

    @property
    def positive(self) -> bool:
        return self.net_benefit_ms > 0


def price_rewrite(
    model: LocalCostModel,
    *,
    original_prefix_tokens: int,
    compacted_prefix_tokens: int,
    remaining_requests: int,
    growth_tokens_per_request: int = 0,
    generated_tokens_per_request: int = 0,
    summary_generation_ms: float = 0.0,
) -> RewritePrice:
    """Price retain-vs-rewrite over ``remaining_requests`` future requests.

    Retain: request 1 reuses the warm original prefix. Rewrite: request 1 cold-prefills the compacted
    prefix (cache invalidated). Afterwards both paths reuse their own prefix plus accumulated growth;
    each request appends ``growth_tokens_per_request`` new prompt tokens and the generated tokens.
    """
    _check_count("original_prefix_tokens", original_prefix_tokens)
    _check_count("compacted_prefix_tokens", compacted_prefix_tokens)
    _check_count("remaining_requests", remaining_requests)
    _check_count("growth_tokens_per_request", growth_tokens_per_request)
    _check_count("generated_tokens_per_request", generated_tokens_per_request)
    _check_nonneg("summary_generation_ms", summary_generation_ms)
    if compacted_prefix_tokens > original_prefix_tokens:
        raise ValueError("compacted prefix must not be longer than the original prefix")

    g, d = growth_tokens_per_request, generated_tokens_per_request
    retain: list[float] = []
    rewrite: list[float] = []
    for i in range(remaining_requests):
        prior = i * (g + d)  # tokens appended by earlier requests (prompt growth + generated), all cached
        retain.append(model.request_cost(original_prefix_tokens + prior, g, d))
        if i == 0:
            rewrite.append(model.request_cost(0, compacted_prefix_tokens + g, d))
        else:
            rewrite.append(model.request_cost(compacted_prefix_tokens + prior, g, d))

    if retain:
        overhead = rewrite[0] - retain[0] + summary_generation_ms
    else:
        overhead = summary_generation_ms
    later = [r - w for r, w in zip(retain[1:], rewrite[1:])]
    later_savings = sum(later) / len(later) if later else 0.0
    net = sum(retain) - sum(rewrite) - summary_generation_ms
    return RewritePrice(
        overhead_ms=overhead,
        later_savings_ms=later_savings,
        summary_generation_ms=summary_generation_ms,
        retain_costs_ms=tuple(retain),
        rewrite_costs_ms=tuple(rewrite),
        break_even_requests=break_even_requests(overhead, later_savings),
        net_benefit_ms=net,
    )


@dataclass(frozen=True)
class MeasuredPairPrice:
    overhead_ms: float
    later_savings_ms: float | None
    total_delta_ms: float  # sum(retain) - sum(rewrite); positive = rewrite cheaper overall
    break_even_requests: int | None


def price_from_measurements(retain_costs: Sequence[float], rewrite_costs: Sequence[float]) -> MeasuredPairPrice:
    """Protocol pricing from one measured retain/rewrite pair (per-request native or wall-clock costs)."""
    if len(retain_costs) != len(rewrite_costs):
        raise ValueError("retain and rewrite cost sequences must have equal length")
    if not retain_costs:
        raise ValueError("need at least one request per path")
    for v in (*retain_costs, *rewrite_costs):
        _check_nonneg("cost", v)
    overhead = rewrite_costs[0] - retain_costs[0]
    later = [r - w for r, w in zip(retain_costs[1:], rewrite_costs[1:])]
    later_savings = sum(later) / len(later) if later else None
    return MeasuredPairPrice(
        overhead_ms=overhead,
        later_savings_ms=later_savings,
        total_delta_ms=sum(retain_costs) - sum(rewrite_costs),
        break_even_requests=break_even_requests(overhead, later_savings) if later_savings is not None else None,
    )


@dataclass(frozen=True)
class CompactionDecision:
    compact: bool
    reason: str
    price: RewritePrice | None = None
    meta: dict = field(default_factory=dict)


def decide_plan_boundary_compaction(
    model: LocalCostModel,
    *,
    at_plan_boundary: bool,
    original_prefix_tokens: int,
    compacted_prefix_tokens: int,
    remaining_requests: int,
    growth_tokens_per_request: int = 0,
    generated_tokens_per_request: int = 0,
    summary_generation_ms: float = 0.0,
    min_net_benefit_ms: float = 0.0,
) -> CompactionDecision:
    """Fire only at a plan boundary and only when the local net benefit is strictly positive."""
    _check_nonneg("min_net_benefit_ms", min_net_benefit_ms)
    if not at_plan_boundary:
        return CompactionDecision(False, "not_plan_boundary")
    if remaining_requests <= 0:
        return CompactionDecision(False, "no_remaining_requests")
    if compacted_prefix_tokens >= original_prefix_tokens:
        return CompactionDecision(False, "no_reduction")
    price = price_rewrite(
        model,
        original_prefix_tokens=original_prefix_tokens,
        compacted_prefix_tokens=compacted_prefix_tokens,
        remaining_requests=remaining_requests,
        growth_tokens_per_request=growth_tokens_per_request,
        generated_tokens_per_request=generated_tokens_per_request,
        summary_generation_ms=summary_generation_ms,
    )
    if price.break_even_requests is None:
        return CompactionDecision(False, "no_finite_break_even", price)
    if price.net_benefit_ms <= min_net_benefit_ms:
        return CompactionDecision(False, "break_even_not_reached", price)
    return CompactionDecision(True, "local_break_even_positive", price)


def format_step_progress(steps: Sequence[str], completed: int) -> str:
    """Render plan step progress for inclusion in the summary request."""
    _check_count("completed", completed)
    if completed > len(steps):
        raise ValueError("completed exceeds number of plan steps")
    lines = [f"Plan progress: {completed}/{len(steps)} steps complete."]
    for i, step in enumerate(steps):
        mark = "x" if i < completed else (">" if i == completed else " ")
        lines.append(f"[{mark}] {i + 1}. {step}")
    return "\n".join(lines)


def build_summary_request(history: str, steps: Sequence[str], completed: int, instruction: str | None = None) -> str:
    """Summary-request prompt that carries step progress INTO the summarizer (fixes SoL-Pi #42 shape)."""
    if not steps:
        raise ValueError("plan-boundary compaction requires plan steps for step progress")
    instr = instruction or (
        "Summarize the history below for continuation. Preserve the plan progress verbatim, "
        "completed results, open questions and every identifier needed by the remaining steps."
    )
    return f"{instr}\n\n{format_step_progress(steps, completed)}\n\n--- HISTORY ---\n{history}"
