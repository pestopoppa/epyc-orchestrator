"""Job-level dispatch and retry policy for durable AutoPilot sessions."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from time import monotonic, sleep

if __package__:
    from .state_store import (
        DispatchRecord,
        get_resumable_session,
        mark_step_completed,
        record_dispatch_intent,
    )
else:  # standalone AutoPilot scripts use bare imports
    from state_store import (
        DispatchRecord,
        get_resumable_session,
        mark_step_completed,
        record_dispatch_intent,
    )


class FailureClass(StrEnum):
    RATE_LIMIT = "rate_limit"
    CONTEXT_PRESSURE = "context_pressure"
    PROVIDER_NETWORK = "provider_network"
    OUTPUT_STALL = "output_stall"
    TERMINAL_SETUP = "terminal_setup"
    HUMAN_BLOCK = "human_block"


_FAILURE_SIGNALS = (
    (FailureClass.HUMAN_BLOCK, r"human block|approval required|awaiting (?:human|approval)"),
    (FailureClass.TERMINAL_SETUP, r"terminal setup|invalid api key|authentication failed"),
    (FailureClass.CONTEXT_PRESSURE, r"context (?:pressure|length|window|limit)|too many tokens"),
    (FailureClass.RATE_LIMIT, r"rate limit|too many requests"),
    (FailureClass.OUTPUT_STALL, r"output stall|stream (?:stalled|frozen)"),
    (FailureClass.PROVIDER_NETWORK, r"provider network|connection (?:reset|refused)|network error"),
)


def classify_failure(failure: FailureClass | Exception | str) -> FailureClass:
    """Classify a worker code or exception, defaulting unknown failures to a stop."""
    if isinstance(failure, FailureClass):
        return failure
    # Prefer structured worker codes before falling back to provider text.
    for signal in (getattr(failure, "code", None), str(failure)):
        if isinstance(signal, str) and signal in FailureClass._value2member_map_:
            return FailureClass(signal)
    message = str(failure).lower().replace("_", " ").replace("-", " ")
    for category, pattern in _FAILURE_SIGNALS:
        if re.search(pattern, message):
            return category
    status = getattr(failure, "status_code", None)
    if status == 429:
        return FailureClass.RATE_LIMIT
    if isinstance(failure, (ConnectionError, TimeoutError)) or status in (408, 500, 502, 503, 504):
        return FailureClass.PROVIDER_NETWORK
    return FailureClass.TERMINAL_SETUP


class ProgressTracker:
    """Monitor elapsed time since the last output advance or tool heartbeat."""

    def __init__(
        self,
        stall_timeout: float,
        *,
        clock: Callable[[], float] = monotonic,
        on_progress: Callable[[], None] | None = None,
    ) -> None:
        if not math.isfinite(stall_timeout) or stall_timeout <= 0:
            raise ValueError("stall_timeout must be positive and finite")
        self._stall_timeout = stall_timeout
        self._clock = clock
        self._on_progress = on_progress
        self._last_progress = clock()
        self._output_total = 0

    def tool_heartbeat(self) -> None:
        """Record a heartbeat from the running tool."""
        self._last_progress = self._clock()
        if self._on_progress is not None:
            self._on_progress()

    def output_progress(self, total: int) -> None:
        """Record a cumulative output count. Repeated counts do not signal progress."""
        if total > self._output_total:
            self._output_total = total
            self.tool_heartbeat()

    def poll(self) -> FailureClass | None:
        if self._clock() - self._last_progress >= self._stall_timeout:
            return FailureClass.OUTPUT_STALL
        return None


@dataclass(frozen=True)
class RetryDecision:
    delay: float = 0.0
    compact_context: bool = False


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 5
    initial_delay: float = 10.0
    max_delay: float = 600.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        if not 0 < self.initial_delay <= self.max_delay < math.inf:
            raise ValueError("retry delays must be positive, ordered and finite")

    def decide(self, failure: FailureClass, attempt: int) -> RetryDecision | None:
        """Use the durable attempt number as the shared budget across failures."""
        if attempt < 1:
            raise ValueError("attempt must be positive")
        if attempt >= self.max_attempts:
            return None
        match failure:
            case FailureClass.RATE_LIMIT | FailureClass.PROVIDER_NETWORK:
                try:
                    delay = math.ldexp(self.initial_delay, attempt - 1)
                except OverflowError:
                    delay = self.max_delay
                return RetryDecision(delay=min(delay, self.max_delay))
            case FailureClass.CONTEXT_PRESSURE:
                return RetryDecision(compact_context=True)
            case FailureClass.OUTPUT_STALL:
                return RetryDecision()
            case _:
                return None

    def dispatch(
        self,
        state_path: Path,
        job_id: str,
        session_id: str,
        launch: Callable[[DispatchRecord], None],
        *,
        failed_attempt: tuple[int, FailureClass] | None = None,
        wait: Callable[[float], None] = sleep,
    ) -> DispatchRecord | None:
        """Start or recover an intent, or retry a specific failed attempt.

        Recover only after the previous worker has stopped. Launch must return
        promptly and honor the record's compact_context mode before resuming.
        """
        attempt = None
        decision = RetryDecision()
        if failed_attempt is not None:
            attempt, failure = failed_attempt
            decision = self.decide(failure, attempt)
            if decision is None:
                return None
            if decision.delay:
                wait(decision.delay)
        return record_dispatch_intent(
            state_path,
            job_id,
            session_id,
            retry_from=attempt,
            compact_context=decision.compact_context,
            on_recorded=launch,
        )


def commit_step_effect(
    state_path: Path,
    job_id: str,
    step: str,
    output_dedup_key: str,
    publish: Callable[[tuple[str, str]], None],
) -> bool:
    """Publish with a stable key and checkpoint the receipt and step together.

    The destination must deduplicate the supplied (job_id, output_dedup_key)
    atomically with publication. It can then handle a repeat invocation after
    a crash before the local receipt was committed.
    """
    record = get_resumable_session(state_path, job_id)
    if record is None:
        raise KeyError(job_id)
    if step in record["completed_steps"]:
        return False
    needs_publication = output_dedup_key not in record["output_dedup_keys"]
    if needs_publication:
        publish((job_id, output_dedup_key))
    mark_step_completed(state_path, job_id, step, output_dedup_key=output_dedup_key)
    return needs_publication
