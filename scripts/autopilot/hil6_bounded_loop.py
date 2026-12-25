"""HIL-6 Option B bounded improvement loop controller (offline; daemon HELD)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

MAX_ITERATIONS_HARD_CAP = 20


class Hil6PolicyError(ValueError):
    """Raised when a config violates the bounded-loop policy."""


@dataclass(frozen=True)
class Hil6BoundedConfig:
    max_iterations: int = 3
    per_iteration_seconds: float = 600.0
    total_token_budget: int = 100_000
    total_cost_budget: float = 10.0
    max_regressions: int = 2
    continuous_daemon_allowed: bool = False
    daemon: bool = False
    dry_run: bool = True

    def __post_init__(self) -> None:
        if self.daemon or self.continuous_daemon_allowed:
            raise Hil6PolicyError("continuous daemon is HELD")
        if self.max_iterations <= 0 or self.max_iterations > MAX_ITERATIONS_HARD_CAP:
            raise Hil6PolicyError(f"max_iterations must be in 1..{MAX_ITERATIONS_HARD_CAP}")
        if self.max_regressions <= 0:
            raise Hil6PolicyError("max_regressions must be >= 1")


# executor(iteration) -> {"delta": float, "tokens": int, "cost": float}
StepExecutor = Callable[[int], dict[str, Any]]


def _dry_step(_i: int) -> dict[str, Any]:
    return {"delta": 0.0, "tokens": 0, "cost": 0.0}


@dataclass
class Hil6BoundedLoop:
    config: Hil6BoundedConfig = field(default_factory=Hil6BoundedConfig)
    executor: StepExecutor | None = None
    receipt_path: Path | None = None
    clock: Callable[[], float] = time.monotonic

    def run(self) -> dict[str, Any]:
        cfg = self.config
        step = self.executor if (self.executor and not cfg.dry_run) else _dry_step
        rows: list[dict[str, Any]] = []
        tokens = 0
        cost = 0.0
        regs = 0
        stop = "completed"
        for i in range(1, cfg.max_iterations + 1):
            t0 = self.clock()
            try:
                out = step(i)
            except Exception as exc:  # fail closed
                rows.append({"iteration": i, "error": repr(exc)})
                stop = "executor_error"
                break
            elapsed = self.clock() - t0
            tokens += int(out.get("tokens", 0))
            cost += float(out.get("cost", 0.0))
            delta = float(out.get("delta", 0.0))
            regs = regs + 1 if delta < 0 else 0
            rows.append({"iteration": i, "delta": delta, "elapsed_s": elapsed,
                         "tokens": tokens, "cost": cost, "consecutive_regressions": regs})
            if regs >= cfg.max_regressions:
                stop = "regression"
                break
            if elapsed > cfg.per_iteration_seconds:
                stop = "iteration_time_exceeded"
                break
            if tokens >= cfg.total_token_budget or cost >= cfg.total_cost_budget:
                stop = "budget_exhausted"
                break
        receipt = {"schema": "hil6.receipt.v1", "stop_reason": stop,
                   "iterations": len([r for r in rows if "error" not in r]),
                   "dry_run": cfg.dry_run, "daemon": False, "rows": rows}
        if self.receipt_path:
            self.receipt_path.parent.mkdir(parents=True, exist_ok=True)
            with self.receipt_path.open("w") as f:
                for r in rows:
                    f.write(json.dumps({"type": "iteration", **r}) + "\n")
                f.write(json.dumps({"type": "summary", **{k: v for k, v in receipt.items() if k != "rows"}}) + "\n")
        return receipt
