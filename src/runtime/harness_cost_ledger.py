"""Harness cost ledger + default-off tool-output capper + paired cap A/B evaluator.

Brief: HARNESS-COST-LEDGER-AND-TOOLCAP-AB-1 (HarnessTax intake-3458; Prompt-Induced
Waste intake-3491). Pure-python, no I/O; tokenization is pluggable (default:
whitespace split) so accounting is deterministic and exact.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

Tokenizer = Callable[[str], list[str]]
CATEGORIES = ("prompt_tokens", "tool_output_tokens", "reasoning_tokens", "completion_tokens")
TRUNCATION_MARKER = "[... {dropped} tokens truncated by harness ToolOutputCapper ...]"


def whitespace_tokenize(text: str) -> list[str]:
    return text.split()


@dataclass(frozen=True)
class CapResult:
    text: str
    original_tokens: int
    kept_tokens: int
    dropped_tokens: int

    @property
    def truncated(self) -> bool:
        return self.dropped_tokens > 0


@dataclass
class ToolOutputCapper:
    """Head+tail tool-output cap. Default OFF -> identity."""

    max_tokens: int = 2000
    enabled: bool = False
    head_fraction: float = 0.5
    tokenizer: Tokenizer = whitespace_tokenize

    def __post_init__(self) -> None:
        if self.max_tokens < 2:
            raise ValueError("max_tokens must be >= 2")
        if not 0.0 < self.head_fraction < 1.0:
            raise ValueError("head_fraction must be in (0, 1)")

    def cap(self, text: str) -> CapResult:
        toks = self.tokenizer(text)
        n = len(toks)
        if not self.enabled or n <= self.max_tokens:
            return CapResult(text, n, n, 0)
        head_n = max(1, min(self.max_tokens - 1, int(self.max_tokens * self.head_fraction)))
        tail_n = self.max_tokens - head_n
        dropped = n - self.max_tokens
        marker = TRUNCATION_MARKER.format(dropped=dropped)
        out = " ".join(toks[:head_n]) + "\n" + marker + "\n" + " ".join(toks[n - tail_n :])
        return CapResult(out, n, self.max_tokens, dropped)


@dataclass(frozen=True)
class TruncationEvent:
    tool_name: str
    original_tokens: int
    dropped_tokens: int


@dataclass
class HarnessCostLedger:
    task_id: str
    prompt_tokens: int = 0
    tool_output_tokens: int = 0
    reasoning_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: dict[str, int] = field(default_factory=dict)
    truncation_events: list[TruncationEvent] = field(default_factory=list)

    def add(self, category: str, n: int) -> None:
        if category not in CATEGORIES:
            raise KeyError(f"unknown category {category!r}")
        if n < 0:
            raise ValueError("token count must be >= 0")
        setattr(self, category, getattr(self, category) + n)

    def record_tool_output(
        self, tool_name: str, text: str, capper: ToolOutputCapper | None = None
    ) -> str:
        capper = capper or ToolOutputCapper()
        res = capper.cap(text)
        self.tool_calls[tool_name] = self.tool_calls.get(tool_name, 0) + 1
        self.tool_output_tokens += res.kept_tokens
        if res.truncated:
            self.truncation_events.append(
                TruncationEvent(tool_name, res.original_tokens, res.dropped_tokens)
            )
        return res.text

    @property
    def total_tool_calls(self) -> int:
        return sum(self.tool_calls.values())

    @property
    def dropped_tokens(self) -> int:
        return sum(e.dropped_tokens for e in self.truncation_events)

    @property
    def total_tokens(self) -> int:
        return sum(getattr(self, c) for c in CATEGORIES)

    def by_category(self) -> dict[str, int]:
        return {c: getattr(self, c) for c in CATEGORIES}


# ----------------------------------------------------------------- A/B evaluation


def wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass(frozen=True)
class PairedTaskResult:
    task_id: str
    uncapped_success: bool
    capped_success: bool
    uncapped: HarnessCostLedger
    capped: HarnessCostLedger


def classify_pair(r: PairedTaskResult) -> str:
    if r.capped_success:
        return "pass"
    if r.uncapped_success and r.capped.truncation_events:
        return "truncation_caused"
    return "independent_failure"


@dataclass(frozen=True)
class ToolcapABReport:
    n: int
    uncapped_rate: float
    capped_rate: float
    uncapped_ci: tuple[float, float]
    capped_ci: tuple[float, float]
    savings_pct: dict[str, float]
    classification: dict[str, int]
    futility_checked_at: int
    futility_triggered: bool
    verdict: str


def _savings(results: Sequence[PairedTaskResult]) -> dict[str, float]:
    out: dict[str, float] = {}
    for c in (*CATEGORIES, "total_tokens"):
        u = sum(getattr(r.uncapped, c) for r in results)
        k = sum(getattr(r.capped, c) for r in results)
        out[c] = 0.0 if u == 0 else 100.0 * (u - k) / u
    return out


def run_toolcap_ab(
    results: Sequence[PairedTaskResult],
    *,
    min_savings_pct: float = 10.0,
    max_success_drop: float = 0.05,
    max_truncation_failures: int = 0,
) -> ToolcapABReport:
    """Paired capped-vs-uncapped verdict with an N/2 futility look.

    Futility (at first N/2 pairs): total-token savings < min_savings_pct/2, or
    truncation-caused failures already exceed max_truncation_failures.
    ADOPT: savings >= min_savings_pct, truncation failures within budget, and
    capped Wilson lower bound >= uncapped rate - max_success_drop. Else CLOSE.
    """
    n = len(results)
    if n == 0:
        raise ValueError("need at least one paired result")
    half = n // 2
    futile = False
    if half > 0:
        first = results[:half]
        trunc_half = sum(classify_pair(r) == "truncation_caused" for r in first)
        futile = (
            _savings(first)["total_tokens"] < min_savings_pct / 2
            or trunc_half > max_truncation_failures
        )
    u_s = sum(r.uncapped_success for r in results)
    c_s = sum(r.capped_success for r in results)
    cls = {"pass": 0, "truncation_caused": 0, "independent_failure": 0}
    for r in results:
        cls[classify_pair(r)] += 1
    sav = _savings(results)
    u_rate, c_rate = u_s / n, c_s / n
    c_ci = wilson_ci(c_s, n)
    if futile:
        verdict = "STOP_ON_FUTILITY"
    elif (
        sav["total_tokens"] >= min_savings_pct
        and cls["truncation_caused"] <= max_truncation_failures
        and c_ci[0] >= u_rate - max_success_drop
    ):
        verdict = "ADOPT"
    else:
        verdict = "CLOSE"
    return ToolcapABReport(
        n=n,
        uncapped_rate=u_rate,
        capped_rate=c_rate,
        uncapped_ci=wilson_ci(u_s, n),
        capped_ci=c_ci,
        savings_pct=sav,
        classification=cls,
        futility_checked_at=half,
        futility_triggered=futile,
        verdict=verdict,
    )
