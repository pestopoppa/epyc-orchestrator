"""Structured call spec, leak-free admission lease, and chunk observer (A2-08)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CallSpec:
    """Immutable bundle of inference call parameters passed across internal hops."""

    prompt: str
    role: str
    n_tokens: int = -1
    stop_sequences: list[str] | None = None
    json_schema: dict | None = None
    grammar: str | None = None
    temperature: float | None = None
    seed: int | None = None
    top_p: float | None = None
    top_k: int | None = None
    n_probs: int | None = None
    post_sampling_probs: bool = False
    on_chunk: Callable[[str], None] | None = None


class AdmissionLease:
    """Context manager guaranteeing release of HTTP admission and KV-pool tickets.

    Entered immediately before acquisition so any exception between
    ``admission.acquire`` and the main try/finally (e.g. ``reservation_tokens``,
    ``bind_lifecycle_context``, or ``KVPoolQueueFull``) never leaks a slot.
    """

    def __init__(self) -> None:
        self._admission: Any = None
        self._backend_url: str = ""
        self._admitted: bool = False
        self._pool_admission: Any = None
        self._pool_url: str = ""
        self._pool_ticket: Any = None
        self.pool_success: bool = False

    def __enter__(self) -> AdmissionLease:
        return self

    def acquire_http(
        self,
        admission: Any,
        backend_url: str,
        *,
        priority: Any,
        wait: bool,
        timeout_s: float | None,
        deadline_s: float | None,
        cancel_check: Callable[[], bool] | None,
    ) -> bool:
        acquired = admission.acquire(
            backend_url,
            priority=priority,
            wait=wait,
            timeout_s=timeout_s,
            deadline_s=deadline_s,
            cancel_check=cancel_check,
        )
        if acquired:
            self._admission = admission
            self._backend_url = backend_url
            self._admitted = True
        return acquired

    def attach_pool_ticket(self, pool_admission: Any, backend_url: str, ticket: Any) -> None:
        self._pool_admission = pool_admission
        self._pool_url = backend_url
        self._pool_ticket = ticket

    def admission_record(self) -> Any:
        if self._pool_admission is not None and self._pool_ticket is not None:
            return self._pool_admission.admission_record(self._pool_ticket)
        return None

    def prefill_done(self) -> None:
        if self._pool_admission is not None and self._pool_ticket is not None:
            self._pool_admission.prefill_done(self._pool_url, self._pool_ticket)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._pool_admission is not None and self._pool_ticket is not None:
                self._pool_admission.release(
                    self._pool_url, self._pool_ticket, success=self.pool_success
                )
        finally:
            if self._admitted and self._admission is not None:
                self._admission.release(self._backend_url)
                self._admitted = False


class ChunkObserver:
    """Unified streaming chunk callback replacing _on_chunk_guarded/_on_chunk_tap/_cancel_only."""

    REP_CHECK_INTERVAL = 50

    def __init__(
        self,
        *,
        first_output_cb: Callable[[str], None],
        on_chunk: Callable[[str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        tap: Any = None,
        early_stop: Callable[[str], bool] | None = None,
        rep_guard: Callable[[str], bool] | None = None,
    ) -> None:
        self._first_output_cb = first_output_cb
        self._on_chunk = on_chunk
        self._cancel_check = cancel_check
        self._tap = tap
        self._early_stop = early_stop
        self._rep_guard = rep_guard
        self._text = ""
        self._chunk_count = 0
        # Optional opt-in (A2-03): a predicate may expose ``triggers`` (str of
        # characters); it is then only evaluated when the new chunk contains one.
        # Valid only for append-only predicates whose matches end on a trigger.
        self._early_stop_triggers: str | None = getattr(early_stop, "triggers", None)

    def __call__(self, content: str) -> None:
        self._first_output_cb(content)
        if self._tap is not None:
            self._tap.write_chunk(content)
        if self._early_stop is not None or self._rep_guard is not None:
            self._text += content
            self._chunk_count += 1
        if self._on_chunk is not None:
            self._on_chunk(content)
        if self._cancel_check is not None and self._cancel_check():
            raise StopIteration
        if self._early_stop is not None and (
            self._early_stop_triggers is None
            or any(t in content for t in self._early_stop_triggers)
        ):
            if self._early_stop(self._text):
                raise StopIteration
        if (
            self._rep_guard is not None
            and self._chunk_count % self.REP_CHECK_INTERVAL == 0
            and self._rep_guard(self._text)
        ):
            log.warning(
                "Repetition loop detected after %d chunks, aborting generation",
                self._chunk_count,
            )
            raise StopIteration
