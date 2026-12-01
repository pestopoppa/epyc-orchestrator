"""Round-robin backend for distributing requests across NUMA replica instances.

Wraps multiple LlamaServerBackend (or CachingBackend) instances and cycles
through them using an atomic counter. Provides transparent load distribution
for multi-instance roles (frontdoor, coder_escalation).

Usage:
    backends = [CachingBackend(srv1, ...), CachingBackend(srv2, ...)]
    rr = RoundRobinBackend(backends)
    result = rr.infer(role_config, request)  # routes to next instance
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)


def _record_streaming_handoff(
    backend: Any, role_config: Any, request: Any, ts0: float, error: BaseException | None
) -> None:
    """dispatch.v1 for a non-fleet streaming handle: completion is the consumer's,
    so the record is ``handed_off`` (as the fleet's ``infer_streaming``). Never raises."""
    try:
        from src.backends import dispatch_log, serving_calls

        st = serving_calls.peek_staged() or {}
        url = getattr(getattr(backend, "config", None), "base_url", None)
        prompt = getattr(request, "prompt", None)
        n_tokens = getattr(request, "n_tokens", None)
        dispatch_log.record_standalone(
            lane="direct",
            method="infer_streaming",
            role=st.get("role") or getattr(role_config, "name", None) or getattr(request, "role", None),
            base_url=url,
            port=serving_calls._port_of(url),
            ts_arrival=st.get("_ts0") or ts0,
            ts_dispatch=ts0,
            ts_end=time.time(),
            request_id=st.get("request_id"),
            session_id=st.get("session_id"),
            client_class=st.get("client_class"),
            client_class_provenance=st.get("client_class_provenance"),
            client=st.get("client"),
            workload_class=st.get("workload_class"),
            priority=st.get("priority"),
            trace_keys=st.get("trace_keys"),
            prompt_chars=len(prompt) if isinstance(prompt, str) else None,
            n_tokens_budget=n_tokens if isinstance(n_tokens, int) else None,
            outcome="exception" if error is not None else "handed_off",
            error_type=type(error).__name__ if error is not None else None,
            completion_observed=False,
        )
    except Exception:
        pass


def _extract_backend_url(backend: Any, fallback: str) -> str:
    """Extract base_url from a CachingBackend or LlamaServerBackend."""
    inner = getattr(backend, "backend", None) or getattr(backend, "_backend", backend)
    config = getattr(inner, "config", None)
    url = getattr(config, "base_url", None) if config is not None else None
    if isinstance(url, str) and url.strip():
        return url.strip().rstrip("/")
    return fallback


class RoundRobinBackend:
    """Distributes inference requests across multiple backend instances.

    Thread-safe via a simple lock on the counter. For our workload
    (serial roles with admission control), contention is negligible.
    When ``features().prefix_len_router`` is enabled, replaces blind modulo
    rotation with pre-call prompt-length fit filtering and SMG-style
    prefix-hash cache-affinity scoring.
    """

    def __init__(
        self,
        backends: list[Any],
        role: str = "",
        *,
        prefix_len_router: Any = None,
        context_limit_resolver: Any = None,
    ):
        if not backends:
            raise ValueError("RoundRobinBackend requires at least one backend")
        self._backends = backends
        self._role = role
        self._counter = 0
        self._lock = threading.Lock()
        self._prefix_len_router = prefix_len_router
        self._context_limit_resolver = context_limit_resolver
        # DS-1: Queue depth telemetry — per-instance active request tracking
        self._active_per_instance: list[int] = [0] * len(backends)
        self._total_per_instance: list[int] = [0] * len(backends)
        self._last_request_ts: float = 0.0
        logger.info(
            "RoundRobinBackend initialized for %s with %d instances",
            role or "unknown",
            len(backends),
        )

    def _next(self) -> tuple[Any, int]:
        with self._lock:
            idx = self._counter % len(self._backends)
            backend = self._backends[idx]
            self._counter += 1
            self._active_per_instance[idx] += 1
            self._total_per_instance[idx] += 1
            self._last_request_ts = time.monotonic()
        return backend, idx

    def _next_for_request(self, request: Any) -> tuple[Any, int]:
        from src.backends.prefix_len_router import (
            SlotCandidate,
            extract_request_max_tokens,
            extract_request_prompt_text,
            extract_request_prompt_tokens,
            get_prefix_len_router,
            prefix_len_router_enabled,
        )

        if request is None or not prefix_len_router_enabled():
            return self._next()

        from src.backends.context_limits import get_context_limit_resolver

        router = self._prefix_len_router or get_prefix_len_router()
        resolver = self._context_limit_resolver or get_context_limit_resolver()
        prompt_text = extract_request_prompt_text(request)
        exact_tokens = extract_request_prompt_tokens(request)
        max_tokens = extract_request_max_tokens(request)

        with self._lock:
            backends_snapshot = list(self._backends)
            active_snapshot = list(self._active_per_instance)

        candidates: list[SlotCandidate] = []
        for idx, backend in enumerate(backends_snapshot):
            fallback_id = f"{self._role or 'rr'}:idx:{idx}"
            url = _extract_backend_url(backend, fallback_id)
            limit = resolver.limit_for_url(url) if url.startswith(("http://", "https://")) else None
            n_ctx = limit.per_request_n_ctx if limit is not None else None
            max_conc = (limit.total_slots or 1) if limit is not None else 1
            candidates.append(
                SlotCandidate(
                    instance_id=url,
                    role=self._role,
                    n_ctx=n_ctx,
                    url=url,
                    tier=0,
                    priority=idx,
                    in_flight=active_snapshot[idx] if idx < len(active_snapshot) else 0,
                    max_concurrency=max(1, int(max_conc)),
                    healthy=True,
                    internal_idx=idx,
                )
            )

        decision = router.route(
            candidates,
            prompt=prompt_text,
            exact_prompt_tokens=exact_tokens,
            max_tokens=max_tokens,
            primary_role=self._role,
            record_prefix=False,
        )
        if not decision.admitted or decision.selected is None:
            raise router.to_overflow_error(decision, role=self._role)

        chosen_idx = int(decision.selected.internal_idx or 0)
        with self._lock:
            if chosen_idx < 0 or chosen_idx >= len(self._backends):
                chosen_idx = self._counter % len(self._backends)
            backend = self._backends[chosen_idx]
            self._counter += 1
            self._active_per_instance[chosen_idx] += 1
            self._total_per_instance[chosen_idx] += 1
            self._last_request_ts = time.monotonic()

        router.record_dispatch(decision.selected.instance_id, prompt=prompt_text)
        return backend, chosen_idx

    def _release(self, idx: int) -> None:
        with self._lock:
            self._active_per_instance[idx] = max(0, self._active_per_instance[idx] - 1)

    # === Forward all CachingBackend / LlamaServerBackend interface methods ===

    def infer(self, role_config: Any, request: Any) -> Any:
        backend, idx = self._next_for_request(request)
        try:
            return backend.infer(role_config, request)
        finally:
            self._release(idx)

    def infer_streaming(self, role_config: Any, request: Any) -> Any:
        backend, idx = self._next_for_request(request)
        _t0 = time.time()
        _err: BaseException | None = None
        try:
            return backend.infer_streaming(role_config, request)
        except BaseException as exc:
            _err = exc
            raise
        finally:
            self._release(idx)
            _record_streaming_handoff(backend, role_config, request, _t0, _err)

    def infer_stream_text(self, role_config: Any, request: Any, on_chunk: Any = None) -> Any:
        backend, idx = self._next_for_request(request)
        try:
            return backend.infer_stream_text(role_config, request, on_chunk=on_chunk)
        finally:
            self._release(idx)

    def health_check(self, pid: int = 0) -> bool:
        return all(b.health_check(pid) for b in self._backends)

    def get_stats(self) -> dict[str, Any]:
        """Aggregate stats across all instances including queue depth telemetry."""
        with self._lock:
            active = list(self._active_per_instance)
            totals = list(self._total_per_instance)
            last_ts = self._last_request_ts

        combined: dict[str, Any] = {
            "role": self._role,
            "round_robin_instances": len(self._backends),
            "round_robin_requests": self._counter,
            # DS-1: Queue depth telemetry
            "active_per_instance": active,
            "total_active": sum(active),
            "idle_instances": sum(1 for a in active if a == 0),
            "total_per_instance": totals,
            "seconds_since_last_request": (
                round(time.monotonic() - last_ts, 1) if last_ts > 0 else None
            ),
            "per_instance": [],
        }
        for i, b in enumerate(self._backends):
            inst_stats: dict[str, Any] = {
                "instance": i,
                "active": active[i] if i < len(active) else 0,
                "total_served": totals[i] if i < len(totals) else 0,
            }
            if hasattr(b, "get_stats"):
                inst_stats.update(b.get_stats())
            combined["per_instance"].append(inst_stats)
        return combined

    # DS-6: Dynamic instance management for QuarterScheduler

    def add_instance(self, backend: Any) -> None:
        """Add a new backend instance to the round-robin pool.

        Thread-safe. The new instance starts receiving requests immediately.
        """
        with self._lock:
            self._backends.append(backend)
            self._active_per_instance.append(0)
            self._total_per_instance.append(0)
        logger.info(
            "RoundRobin[%s]: added instance (now %d total)",
            self._role, len(self._backends),
        )

    def remove_instance(self, idx: int) -> bool:
        """Remove a backend instance by index. Returns False if index invalid.

        Thread-safe. Refuses removal if the instance has active requests.
        Caller must drain traffic before calling this.
        """
        with self._lock:
            if idx < 0 or idx >= len(self._backends):
                return False
            if self._active_per_instance[idx] > 0:
                logger.warning(
                    "RoundRobin[%s]: refusing to remove instance %d with %d active requests",
                    self._role, idx, self._active_per_instance[idx],
                )
                return False
            self._backends.pop(idx)
            self._active_per_instance.pop(idx)
            self._total_per_instance.pop(idx)
        logger.info(
            "RoundRobin[%s]: removed instance %d (now %d total)",
            self._role, idx, len(self._backends),
        )
        return True

    def instance_count(self) -> int:
        """Return current number of backend instances."""
        with self._lock:
            return len(self._backends)

    def __len__(self) -> int:
        return len(self._backends)

    def __repr__(self) -> str:
        return f"RoundRobinBackend(role={self._role!r}, instances={len(self._backends)})"
