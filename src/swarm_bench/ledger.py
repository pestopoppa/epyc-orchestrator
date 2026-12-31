"""Atomic weighted cost accounting for mock work and coordination."""

from dataclasses import asdict, dataclass
from threading import Lock


class BudgetExceeded(RuntimeError):
    """The proposed operation would exceed an arm's allowance."""


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    wall_ms: int = 0
    message_count: int = 0

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 0 for value in asdict(self).values()):
            raise ValueError("usage values must be nonnegative integers")
        if self.cached_prompt_tokens > self.prompt_tokens:
            raise ValueError("cached prompt tokens exceed prompt tokens")

    @property
    def cost(self) -> int:
        """Weighted cost in hundredths of a token."""
        return (
            25 * self.prompt_tokens - 23 * self.cached_prompt_tokens + 100 * self.completion_tokens
        )


class TokenLedger:
    def __init__(self, budget_tokens: int, *, chatter_tokens: int | None = None):
        if type(budget_tokens) is not int or budget_tokens <= 0:
            raise ValueError("budget_tokens must be a positive integer")
        if chatter_tokens is not None and (type(chatter_tokens) is not int or chatter_tokens < 0):
            raise ValueError("chatter_tokens must be a nonnegative integer")
        self._ceiling = 100 * budget_tokens
        self._chatter_ceiling = None if chatter_tokens is None else 100 * chatter_tokens
        self._lock = Lock()
        self._usage = Usage()
        self._chatter = 0

    def charge(self, usage: Usage, *, chatter: bool = False) -> int:
        """Reserve known mock costs before execution and return cumulative cost units."""
        with self._lock:
            cost = self._usage.cost + usage.cost
            chatter_cost = self._chatter + (usage.cost if chatter else 0)
            if cost > self._ceiling:
                raise BudgetExceeded("arm budget exhausted")
            if self._chatter_ceiling is not None and chatter_cost > self._chatter_ceiling:
                raise BudgetExceeded("chatter budget exhausted")
            current = asdict(self._usage)
            self._usage = Usage(
                **{key: current[key] + value for key, value in asdict(usage).items()}
            )
            self._chatter = chatter_cost
            return cost

    def snapshot(self) -> dict:
        with self._lock:
            return {
                **asdict(self._usage),
                "budget_tokens": self._ceiling / 100,
                "weighted_tokens": self._usage.cost / 100,
                "chatter_tokens": self._chatter / 100,
                "chatter_share": self._chatter / self._usage.cost if self._usage.cost else 0,
            }
