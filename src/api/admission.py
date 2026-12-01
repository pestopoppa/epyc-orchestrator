"""Per-backend admission control using asyncio semaphores.

Prevents request pile-up on slow backends (especially architects) by limiting
concurrent in-flight requests per backend URL. When a backend's queue is full,
requests are rejected immediately with a clear error rather than blocking
until timeout.

OBSERVATION (2026-02-20): Slot/Admission Alignment
===================================================
Key finding from backend saturation investigation (handoffs/active/backend-saturation-504-429.md):
Every backend had 2x more llama-server slots than admission controller allowed. llama-server
partitions KV cache evenly across all slots, so 50% of KV cache was wasted on idle slots.

Concurrency sweep results (concurrent_sweep_20260219_144159.summary.json) showed:
- frontdoor: optimal at concurrency=2, p95 latency 1.33x (acceptable)
- coder_escalation: p95 latency 1.98x at concurrency=2 (degradation) — reduced to serial
- worker: ALL concurrent levels (2,3,4) rejected on p95 threshold — reduced to serial
- architects: already serial

Changes applied:
  - Aligned admission limits with llama-server slot counts (no idle slots)
  - Reduced coder_escalation from 2→1 and worker from 4→1 based on sweep data
  - Also updated orchestration/model_registry.yaml server_mode slot counts
  - Increased frontdoor timeout from 90→180s in model_registry.yaml

Expected impact: 50% reduction in idle KV cache pressure across all backends.

See DEFAULT_LIMITS comments for per-backend rationale.

Usage:
    controller = AdmissionController.from_defaults()
    if not controller.try_acquire(backend_url):
        raise RuntimeError("Backend queue full")
    try:
        result = do_inference(backend_url, ...)
    finally:
        controller.release(backend_url)
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import threading
import time

from src.registry.stack_priors import (
    live_stack_serving_slot_limits,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SlotCapacity:
    """DAR-LAT-1 compatible admission-ledger capacity snapshot for one backend."""

    role: str
    backend_url: str
    queued: int
    waiting_interactive: int
    waiting_background: int
    running: int
    limit: int
    kv_occupancy: float | None = None
    expected_latency_s: float | None = None
    observed_at_monotonic: float | None = None
    source: str = "admission_ledger"
    basis: str = "admission_ledger"


@dataclass(frozen=True)
class WaitEstimate:
    """DAR-LAT-1 compatible expected wait estimate with provenance."""

    expected_wait_s: float | None
    basis: str
    source: str
    snapshot: SlotCapacity | None = None
    stale: bool = False


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STACK_PRIORS_PATH = PROJECT_ROOT / "orchestration" / "derived" / "stack_priors.yaml"

# Embedding servers (8090-8095) are not gated — they're lightweight.


def _limits_from_stack_priors(path: Path = STACK_PRIORS_PATH) -> dict[str, int]:
    return live_stack_serving_slot_limits(path)


def _manifest_server_slots(server: dict[str, object], serial_roles: set[str]) -> int:
    roles = server.get("roles")
    primary_role = roles[0] if isinstance(roles, list) and roles else None
    if server.get("worker_pool") is True:
        return 4 if server.get("worker_type") == "fast" else 1
    if server.get("vision") is True:
        return 1 if server.get("vision_type") == "escalation" else 2
    if isinstance(primary_role, str) and primary_role in serial_roles:
        return 1
    return 2


def _limits_from_stack_manifest() -> dict[str, int]:
    """Return degraded admission limits from the computed stack manifest."""
    try:
        from scripts.server.stack_manifest import HOT_SERVERS, SERIAL_ROLES, WARM_SERVERS
    except Exception:
        logger.warning("Stack manifest admission fallback unavailable", exc_info=True)
        return {}

    limits: dict[str, int] = {}
    serial_roles = set(SERIAL_ROLES)
    for server in [*HOT_SERVERS, *WARM_SERVERS]:
        if not isinstance(server, dict):
            continue
        if server.get("embedding") is True:
            continue
        port = server.get("port")
        if not isinstance(port, int):
            continue
        limits[f"http://localhost:{port}"] = _manifest_server_slots(server, serial_roles)
    return limits


# Compatibility export for tests and callers that inspect degraded defaults.
# _load_default_limits() recomputes from the manifest at call time.
FALLBACK_LIMITS: dict[str, int] = _limits_from_stack_manifest()


def _load_default_limits(path: Path = STACK_PRIORS_PATH) -> dict[str, int]:
    try:
        limits = _limits_from_stack_priors(path)
    except (OSError, AttributeError, TypeError):
        logger.warning("Falling back to stack-manifest admission limits", exc_info=True)
        return _limits_from_stack_manifest()
    if limits:
        return limits
    logger.warning("Falling back to stack-manifest admission limits; no stack-prior limits found")
    return _limits_from_stack_manifest()


DEFAULT_LIMITS: dict[str, int] = _load_default_limits()


class AdmissionController:
    """Thread-safe per-backend concurrency limiter.

    Uses threading.Semaphore (not asyncio.Semaphore) because inference calls
    must run in worker threads (asyncio.to_thread / inference_lock (fcntl));
    acquire() blocks, so a caller on the event loop stalls the whole worker.

    SCOPE (multi-worker audit, 2026-11): production runs ``uvicorn --workers 6`` and this
    controller is built per process (``AppState.admission``), so its semaphores and
    ``_waiting`` counters are PER PROCESS: an ``n``-slot backend can have up to ``6n``
    requests past this gate. That is deliberate and safe, because this gate is NOT where the
    per-backend execution cap is enforced. The cap that matters (concurrent inference on one
    server) is held host-wide by the downstream flocks every dispatch takes before touching
    the server: ``src.runtime.cpu_region_lock`` (exclusive ``LOCK_EX`` per atomic region, one
    holder per serving instance across all processes; shared leases only for the certified
    native-batch cohort, width-capped and tracked in the crash-pruned occupancy registry) and,
    with per-region locks off, the global ``src.runtime.inference_lock``. Requests admitted
    here in excess of ``n`` simply wait on those flocks (bounded by their timeout/deadline);
    they never run concurrently. ``tests/unit/test_admission_xproc_cap.py`` proves the cap
    holds across processes. This controller is therefore a per-process burst/priority
    damper (interactive-before-background, early 429), not the host-wide cap; do not tighten
    it to a host-wide counter without a reason the region flocks do not already cover.
    """

    def __init__(self, limits: dict[str, int] | None = None):
        self._limits = dict(limits) if limits is not None else _load_default_limits()
        self._semaphores: dict[str, threading.Semaphore] = {
            url: threading.Semaphore(n) for url, n in self._limits.items()
        }
        self._lock = threading.Lock()
        self._waiting: dict[str, dict[str, int]] = {
            url: {"interactive": 0, "background": 0}
            for url in self._limits
        }
        self._latency_ema_s: dict[str, tuple[float, float]] = {}

    @classmethod
    def from_defaults(cls) -> AdmissionController:
        return cls(_load_default_limits())

    def _norm_priority(self, priority: str | None) -> str:
        p = str(priority or "interactive").strip().lower()
        return "background" if p == "background" else "interactive"

    def acquire(
        self,
        backend_url: str,
        *,
        priority: str = "interactive",
        wait: bool = False,
        timeout_s: float | None = None,
        deadline_s: float | None = None,
        cancel_check=None,
        poll_s: float = 0.02,
    ) -> bool:
        """Acquire admission slot with optional bounded wait.

        Interactive requests are prioritized over background requests when
        waiters exist on the same backend.
        """
        sem = self._semaphores.get(backend_url)
        if sem is None:
            return True

        prio = self._norm_priority(priority)
        start = time.perf_counter()
        waited = False
        with self._lock:
            q = self._waiting.setdefault(
                backend_url, {"interactive": 0, "background": 0}
            )
            q[prio] = q.get(prio, 0) + 1
            waited = True
        try:
            while True:
                if cancel_check is not None:
                    try:
                        if cancel_check():
                            return False
                    except Exception:
                        pass
                now = time.perf_counter()
                if deadline_s is not None and now >= deadline_s:
                    return False
                if timeout_s is not None and (now - start) >= max(0.0, timeout_s):
                    return False

                with self._lock:
                    waiting_interactive = self._waiting.get(backend_url, {}).get(
                        "interactive", 0
                    )
                # Keep one slot path open for interactive arrivals while background waits.
                if prio == "background" and waiting_interactive > 0:
                    if not wait:
                        return False
                    time.sleep(poll_s)
                    continue

                if sem.acquire(blocking=False):
                    return True

                if not wait:
                    return False
                time.sleep(poll_s)
        finally:
            if waited:
                with self._lock:
                    q = self._waiting.setdefault(
                        backend_url, {"interactive": 0, "background": 0}
                    )
                    q[prio] = max(0, q.get(prio, 0) - 1)

    def try_acquire(self, backend_url: str) -> bool:
        """Non-blocking acquire. Returns True if admitted, False if queue full."""
        acquired = self.acquire(backend_url, wait=False)
        if not acquired:
            logger.warning(
                "Admission rejected for %s (limit=%d)",
                backend_url,
                self._limits.get(backend_url, 0),
            )
        return acquired

    def release(self, backend_url: str) -> None:
        """Release a slot for the backend."""
        sem = self._semaphores.get(backend_url)
        if sem is not None:
            sem.release()

    def get_status(self) -> dict[str, dict[str, int]]:
        """Return current admission status per backend."""
        status = {}
        for url, sem in self._semaphores.items():
            limit = self._limits.get(url, 0)
            # Semaphore._value is the current counter (available slots)
            available = sem._value  # type: ignore[attr-defined]
            with self._lock:
                waiting = self._waiting.get(url, {})
            status[url] = {
                "limit": limit,
                "available": available,
                "in_flight": limit - available,
                "waiting_interactive": int(waiting.get("interactive", 0)),
                "waiting_background": int(waiting.get("background", 0)),
            }
        return status

    def record_latency(
        self,
        backend_url: str,
        latency_s: float,
        *,
        alpha: float = 0.3,
        now: float | None = None,
    ) -> None:
        """Record an observed service latency sample (seconds) for EMA estimation."""
        if (
            isinstance(latency_s, bool)
            or not isinstance(latency_s, (int, float))
            or not math.isfinite(latency_s)
            or latency_s < 0.0
        ):
            return
        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, (int, float))
            or not math.isfinite(alpha)
            or not (0.0 < alpha <= 1.0)
        ):
            alpha = 0.3
        sample_ts = time.monotonic() if now is None else float(now)
        with self._lock:
            prev = self._latency_ema_s.get(backend_url)
            if prev is None:
                ema = float(latency_s)
            else:
                ema = float(alpha) * float(latency_s) + (1.0 - float(alpha)) * prev[0]
            self._latency_ema_s[backend_url] = (ema, sample_ts)

    def slot_capacity(
        self,
        backend_url: str,
        *,
        role: str = "",
        kv_occupancy: float | None = None,
        expected_latency_s: float | None = None,
        now: float | None = None,
    ) -> SlotCapacity | None:
        """Return a DAR-LAT-1 ``SlotCapacity`` snapshot for ``backend_url``."""
        sem = self._semaphores.get(backend_url)
        if sem is None:
            return None
        limit = int(self._limits.get(backend_url, 0))
        available = int(sem._value)  # type: ignore[attr-defined]
        running = max(0, limit - available)
        with self._lock:
            waiting = dict(self._waiting.get(backend_url, {}))
            ema_entry = self._latency_ema_s.get(backend_url)
        waiting_interactive = int(waiting.get("interactive", 0))
        waiting_background = int(waiting.get("background", 0))
        queued = waiting_interactive + waiting_background
        resolved_latency = expected_latency_s
        observed_at = time.monotonic() if now is None else float(now)
        source = "admission_ledger"
        if resolved_latency is None and ema_entry is not None:
            resolved_latency, observed_at = ema_entry
            source = "admission_ledger_ema"
        return SlotCapacity(
            role=role,
            backend_url=backend_url,
            queued=queued,
            waiting_interactive=waiting_interactive,
            waiting_background=waiting_background,
            running=running,
            limit=limit,
            kv_occupancy=kv_occupancy,
            expected_latency_s=resolved_latency,
            observed_at_monotonic=observed_at,
            source=source,
            basis="admission_ledger",
        )

    def expected_wait_s(
        self,
        backend_url: str,
        priority: str = "interactive",
        *,
        role: str = "",
        kv_occupancy: float | None = None,
        expected_latency_s: float | None = None,
        now: float | None = None,
    ) -> WaitEstimate:
        """Estimate expected queue wait in seconds from the single admission ledger."""
        snapshot = self.slot_capacity(
            backend_url,
            role=role,
            kv_occupancy=kv_occupancy,
            expected_latency_s=expected_latency_s,
            now=now,
        )
        if snapshot is None:
            return WaitEstimate(
                expected_wait_s=None,
                basis="absent",
                source="admission_ledger",
                snapshot=None,
            )
        if snapshot.limit > 0 and snapshot.running < snapshot.limit and snapshot.queued == 0:
            return WaitEstimate(
                expected_wait_s=0.0,
                basis="free_slot",
                source=snapshot.source,
                snapshot=snapshot,
            )
        lat = snapshot.expected_latency_s
        if (
            lat is None
            or isinstance(lat, bool)
            or not isinstance(lat, (int, float))
            or not math.isfinite(lat)
            or lat < 0.0
        ):
            return WaitEstimate(
                expected_wait_s=None,
                basis="no_latency_prior",
                source=snapshot.source,
                snapshot=snapshot,
            )
        prio = self._norm_priority(priority)
        ahead_waiters = (
            snapshot.waiting_interactive if prio == "interactive" else snapshot.queued
        )
        effective_limit = max(1, snapshot.limit)
        in_flight_ahead = 1 if snapshot.running >= effective_limit else 0
        wait_s = float(lat) * ((ahead_waiters + in_flight_ahead) / effective_limit)
        return WaitEstimate(
            expected_wait_s=max(0.0, wait_s),
            basis="dar_lat_1_ledger",
            source=snapshot.source,
            snapshot=snapshot,
        )


# Shared (unified) KV pool admission lives in src/scheduling/kv_pool_admission.py
# (importable without pulling in the FastAPI app); re-exported here because it
# is admission control.
from src.scheduling.kv_pool_admission import (  # noqa: E402,F401
    DEFAULT_KV_POOL_MAX_QUEUED,
    DEFAULT_KV_POOL_WAIT_S,
    KV_POOL_MAX_QUEUED_ENV,
    KV_POOL_WAIT_ENV,
    KVPoolQueueFull,
    SharedKVPoolAdmission,
    get_shared_pool_admission,
)
