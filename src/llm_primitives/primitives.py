"""Main LLMPrimitives class that combines all mixins."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import os
import threading
import time
import weakref
from dataclasses import replace
from typing import Any, Callable

from .backend import BackendMixin
from .config import LLMPrimitivesConfig
from .cost_tracking import CostTrackingMixin
from .inference import InferenceMixin
from .mock import MockMixin
from .persona import PersonaMixin
from .request_scope import RequestScope, ScopeField
from .stats import StatsMixin
from .tokens import TokensMixin
from .teleport import TeleportDecision, TeleportInputs, TeleportPolicy, decide_teleport
from .types import CallLogEntry, LLMResult
from .usage import NATIVE_OUTPUT_SOURCES, UsageLedger, token_count
from src.solo_isolation import STRICT_SOLO_LITERAL_ROLES, get_strict_solo_role
from src.exceptions import AdmissionDenied, AdmissionDeniedText, RoleParkedError
from src.roles import Role
from src.workload_model import infer_workload_class


def _truncation_notice(cap: int) -> str:
    """AEI-TRUNC-NOTICE: the marker appended when an llm_call result exceeds ``output_cap``.

    Flag off (``truncation_narrowing_hint``): the bare legacy marker. Flag on: the marker also
    says how to get the rest, matching the REPL spill footer's peek/grep hint. The cut text is
    not kept anywhere, so the way to the rest is a narrower request, not a file.
    """
    from src.features import features as _get_features

    hint = (
        "; the rest was not kept: re-ask for a narrower part (one section, a shorter answer or a smaller n_tokens), or have the call write to a file and use peek/grep on it"
        if _get_features().truncation_narrowing_hint
        else ""
    )
    return f"\n[... truncated at {cap} chars{hint}]"


_NO_PROMPT_USAGE_ATTEMPT = object()
_NO_OUTPUT_USAGE_ATTEMPT = object()
_CHUNK_SINK_UNSET = object()


_usage_collectors: weakref.WeakSet = weakref.WeakSet()


def _reset_usage_collectors_after_fork() -> None:
    for collector in list(_usage_collectors):
        collector._lock = threading.Lock()
        collector._calls = 0
        collector._total = 0
        collector._complete = False
        collector._pending = set()
        if hasattr(collector, "_sources"):
            collector._sources = set()


os.register_at_fork(after_in_child=_reset_usage_collectors_after_fork)


class _RequestPromptUsage:
    """Thread-safe sum of server-reported prompt usage for one request scope."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls = 0
        self._total = 0
        self._complete = True
        self._pending: set[object] = set()
        _usage_collectors.add(self)

    def begin(self) -> object:
        token = object()
        with self._lock:
            self._pending.add(token)
        return token

    def record(self, value: Any, token: object | None = None) -> None:
        with self._lock:
            if token is not None:
                if token not in self._pending:
                    return
                self._pending.remove(token)
            self._calls += 1
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                self._complete = False
                return
            self._total += value

    def total(self) -> int | None:
        with self._lock:
            if self._calls == 0 or not self._complete or self._pending:
                return None
            return self._total


class _RequestOutputUsage:
    """Thread-safe sum of native reported output counts in one request scope."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls = 0
        self._total = 0
        self._complete = True
        self._pending: set[object] = set()
        self._sources: set[str] = set()
        _usage_collectors.add(self)

    def begin(self) -> object:
        token = object()
        with self._lock:
            self._pending.add(token)
        return token

    def record(self, value: Any, source: Any, token: object | None = None) -> None:
        with self._lock:
            if token is not None:
                if token not in self._pending:
                    return
                self._pending.remove(token)
            self._calls += 1
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
                or not isinstance(source, str)
                or source not in NATIVE_OUTPUT_SOURCES | {"content_cache"}
            ):
                self._complete = False
                return
            self._total += value
            self._sources.add(source)

    def snapshot(self) -> tuple[int | None, str, list[str]]:
        with self._lock:
            complete = self._calls > 0 and self._complete and not self._pending
            return (
                self._total if complete else None,
                "reported" if complete else "unknown",
                sorted(self._sources),
            )


class LLMPrimitives(
    BackendMixin,
    CostTrackingMixin,
    TokensMixin,
    PersonaMixin,
    MockMixin,
    InferenceMixin,
    StatsMixin,
):
    """LLM primitives for sub-LM spawning.

    Provides llm_call() for single calls and llm_batch() for parallel calls.
    Operates in mock mode for testing or with CachingBackend (RadixAttention).
    """

    _DEFAULT_DEPTH_ROLE_OVERRIDES = {1: str(Role.WORKER_GENERAL)}
    _DEFAULT_DEPTH_OVERRIDE_MAX_DEPTH = 3

    # Per-request state, stored on the context's RequestScope (see request_scope.py).
    call_log = ScopeField()
    total_calls = ScopeField()
    total_batch_calls = ScopeField()
    total_tokens_generated = ScopeField()
    total_prompt_tokens_reported = ScopeField()
    total_prompt_eval_ms = ScopeField()
    total_generation_ms = ScopeField()
    total_http_overhead_ms = ScopeField()
    _last_predicted_tps = ScopeField()
    _max_recursion_depth_reached = ScopeField()
    cache_prompt = ScopeField()
    _current_query = ScopeField()
    _completed_queries = ScopeField()
    _budget_diagnostics = ScopeField()
    _request_trace_keys = ScopeField()

    def __init__(
        self,
        model_server: Any | None = None,
        mock_mode: bool = True,
        config: LLMPrimitivesConfig | None = None,
        mock_responses: dict[str, str] | None = None,
        server_urls: dict[str, str] | None = None,
        num_slots: int = 2,
        registry: Any | None = None,
        worker_pool: Any | None = None,
        use_worker_pool: bool = False,
        health_tracker: Any | None = None,
        admission_controller: Any | None = None,
        gpu_lease_manager: Any | None = None,
        teleport_policy: TeleportPolicy | None = None,
        server_urls_source: str = "config",
        backend_pool: dict | None = None,
    ):
        """Initialize LLM primitives.

        Args:
            model_server: Optional ModelServer instance for legacy inference.
            mock_mode: If True, return mock responses instead of real inference.
            config: Optional configuration for output caps, parallelism, etc.
            mock_responses: Optional dict mapping prompts to mock responses.
            server_urls: Dict mapping role names to llama-server URLs.
                        If provided and not mock_mode, uses CachingBackend.
            num_slots: Number of slots per server for prefix caching.
            registry: Optional RegistryLoader for role-based generation defaults.
            worker_pool: Optional WorkerPoolManager for worker role routing.
            use_worker_pool: If True and worker_pool provided, route worker calls through pool.
            health_tracker: Optional BackendHealthTracker for circuit breaker integration.
            admission_controller: Optional AdmissionController for per-backend queue limiting.
            gpu_lease_manager: Optional process-local lease manager for AXA-2 decisions.
            teleport_policy: Optional default-off AXA-2 teleport policy.
            backend_pool: Optional shared pool of built backends (see
                BackendMixin._init_caching_backends).
        """
        # Unbound contexts (scripts, tests, /v1's per-request instance) share the
        # instance-level default scope; begin_request() binds a fresh one.
        self._default_scope = RequestScope()
        self._request_scope_ctx: contextvars.ContextVar[RequestScope | None] = (
            contextvars.ContextVar("llm_primitives_request_scope", default=None)
        )
        # Nesting depth follows the call stack, not the instance (A1-M2).
        self._recursion_depth_ctx: contextvars.ContextVar[int] = contextvars.ContextVar(
            "llm_primitives_recursion_depth", default=0
        )
        self._early_stop_ctx: contextvars.ContextVar[Callable[[str], bool] | None] = (
            contextvars.ContextVar("llm_primitives_early_stop", default=None)
        )
        self.model_server = model_server
        self.mock_mode = mock_mode
        self.health_tracker = health_tracker
        self.admission_controller = admission_controller
        self.gpu_lease_manager = gpu_lease_manager
        self.teleport_policy = teleport_policy if teleport_policy is not None else TeleportPolicy()
        self.config = config if config is not None else LLMPrimitivesConfig()
        # Preserve explicitly supplied caps; raise the legacy implicit default.
        if (
            config is None
            and self.config.output_cap == 8192
            and "ORCHESTRATOR_LLM_OUTPUT_CAP" not in os.environ
        ):
            self.config.output_cap = 32768
        self.mock_responses = mock_responses if mock_responses is not None else {}
        self.server_urls = server_urls
        # WP-12: "config" (default) marks server_urls as config-derived — the
        # fleet layer (when flagged on) may serve those roles from fleet truth.
        # "request" marks caller-supplied overrides as authoritative; the fleet
        # layer then leaves every role on the legacy per-role build.
        self.server_urls_source = server_urls_source
        self.num_slots = num_slots
        self.registry = registry
        self.worker_pool = worker_pool
        self.use_worker_pool = use_worker_pool and worker_pool is not None

        # CachingBackend instances per role (RadixAttention)
        self._backends: dict[str, Any] = {}

        # Initialize backends if server URLs provided and not mock mode
        if not mock_mode and server_urls:
            self._init_caching_backends(server_urls, num_slots, backend_pool)

        # Accurate token counting via llama-server /tokenize (C2)
        self._tokenizer = None
        try:
            from src.features import features as _get_features

            if _get_features().accurate_token_counting and not mock_mode and server_urls:
                from .tokenizer import LlamaTokenizer

                # Use first available server URL for tokenization
                first_url = next(iter(server_urls.values()), None)
                if first_url:
                    self._tokenizer = LlamaTokenizer(base_url=first_url)
        except Exception:
            self._tokenizer = None

        # Per-request cancellation/deadline hooks (set by API layer).
        self._request_cancel_check = None
        self._request_deadline_s = None
        self._request_task_id = None
        self._request_priority = "interactive"
        self._request_workload_class = "interactive"
        # Request-local context to avoid cross-request overwrite on shared primitives.
        self._request_cancel_check_ctx: contextvars.ContextVar[Any] = contextvars.ContextVar(
            "llm_primitives_request_cancel_check",
            default=None,
        )
        self._request_deadline_s_ctx: contextvars.ContextVar[float | None] = contextvars.ContextVar(
            "llm_primitives_request_deadline_s",
            default=None,
        )
        self._request_task_id_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            "llm_primitives_request_task_id",
            default=None,
        )
        self._request_session_id_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            "llm_primitives_request_session_id",
            default=None,
        )
        self._request_id_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            "llm_primitives_request_id",
            default=None,
        )
        self._request_trial_id_ctx: contextvars.ContextVar[Any] = contextvars.ContextVar(
            "llm_primitives_request_trial_id",
            default=None,
        )
        self._request_batch_id_ctx: contextvars.ContextVar[Any] = contextvars.ContextVar(
            "llm_primitives_request_batch_id",
            default=None,
        )
        self._max_queue_wait_ms_ctx: contextvars.ContextVar[int | None] = contextvars.ContextVar(
            "llm_primitives_max_queue_wait_ms",
            default=None,
        )
        self._request_priority_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            "llm_primitives_request_priority",
            default=None,
        )
        self._request_workload_class_ctx: contextvars.ContextVar[str | None] = (
            contextvars.ContextVar(
                "llm_primitives_request_workload_class",
                default=None,
            )
        )
        self._batch_placement_mode_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            "llm_primitives_batch_placement_mode",
            default=None,
        )
        # HS-4 P0.1: structured chat payload bound for one chat_completion_call.
        self._chat_payload_ctx: contextvars.ContextVar[dict[str, Any] | None] = (
            contextvars.ContextVar("llm_primitives_chat_payload", default=None)
        )
        # CS-14: request-local streaming chunk sink (ContextVar + explicit forwarding).
        self._chunk_sink_ctx: contextvars.ContextVar[Callable[[str], None] | None] = (
            contextvars.ContextVar("llm_primitives_chunk_sink", default=None)
        )
        # TD-21.21 concurrency fix (coordinator review of 56e33d49): `_last_inference_meta`
        # below is a PLAIN instance attribute, reassigned by every `llm_call`/`chat_completion_call`
        # against this (often SHARED -- see `_init_primitives` reuse of `state._real_primitives`)
        # instance, so a concurrent request's call can overwrite it between one call finishing and
        # its own caller reading it back -- there is no way to tell whose data is in it. This
        # ContextVar is the per-call-safe counterpart, set at the SAME points `_last_inference_meta`
        # is (see `src/llm_primitives/inference.py`): `asyncio.to_thread`/`asyncio.Task` each copy
        # the calling context once at creation (`contextvars.copy_context()`), so two concurrent
        # calls against the SAME primitives instance mutate two independent copies and can never
        # observe each other's value here, unlike the plain attribute. Read via
        # `get_last_inference_meta()`. Not a replacement for `_last_inference_meta` -- existing
        # consumers of the plain attribute are unchanged; this is additive.
        self._last_inference_meta_ctx: contextvars.ContextVar[dict[str, Any] | None] = (
            contextvars.ContextVar("llm_primitives_last_inference_meta", default=None)
        )
        # RTG-ASK-TELEMETRY: request-local entropy snapshot populated by monitored calls
        # when rtg_ask_telemetry is enabled (zero overhead / stays None when off).
        self._last_entropy_snapshot_ctx: contextvars.ContextVar[Any | None] = (
            contextvars.ContextVar("llm_primitives_last_entropy_snapshot", default=None)
        )
        # A request sums the backend-reported prompt count for every inference call it
        # makes. The ContextVar separates concurrent requests, while the shared collector
        # is locked because asyncio.to_thread and copied executor contexts inherit the same
        # mutable collector object. Nested request_context scopes retain the outer collector.
        self._request_prompt_usage_ctx: contextvars.ContextVar[_RequestPromptUsage | None] = (
            contextvars.ContextVar("llm_primitives_request_prompt_usage", default=None)
        )
        self._request_output_usage_ctx: contextvars.ContextVar[_RequestOutputUsage | None] = (
            contextvars.ContextVar("llm_primitives_request_output_usage", default=None)
        )
        # HS-4 P0.2: typed /v1 request keys stamped onto the inference trace.
        # Stored on RequestScope: /v1 per-request instances share _default_scope
        # across the streaming body task, while shared /chat instances isolate
        # per-request scopes via begin_request().
        self._usage_ledger = UsageLedger()
        self._bound_request_usage: UsageLedger | None = None
        self._usage_ledger_ctx: contextvars.ContextVar[UsageLedger | None] = contextvars.ContextVar(
            "llm_primitives_usage_ledger", default=None
        )
        self._usage_parent_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            "llm_primitives_usage_parent", default=None
        )
        self._depth_model_overrides_enabled = False
        self._depth_role_overrides: dict[int, str] = {}
        self._depth_override_max_depth = self._DEFAULT_DEPTH_OVERRIDE_MAX_DEPTH
        try:
            from src.features import features as _get_features

            self._depth_model_overrides_enabled = bool(_get_features().depth_model_overrides)
        except Exception:
            self._depth_model_overrides_enabled = False
        if self._depth_model_overrides_enabled:
            self._depth_role_overrides = self._load_depth_role_overrides()
            self._depth_override_max_depth = self._load_depth_override_max_depth()

        # Concurrency policy (small workers only)
        from src.concurrency import get_role_max_concurrency

        self._role_limits = {
            role: get_role_max_concurrency(role) for role in (server_urls or {}).keys()
        }
        self._role_semaphores: dict[str, threading.Semaphore] = {}

    def evaluate_teleport_decision(
        self,
        inputs: TeleportInputs,
        *,
        lease_owner: str | None = None,
    ) -> TeleportDecision:
        """Evaluate AXA-2 teleport eligibility without performing cutover.

        The disabled default returns before consulting the optional lease
        manager. An enabled policy treats a lease held by another owner as an
        unavailable GPU, but this helper never acquires or releases a lease.
        """
        if not self.teleport_policy.enabled:
            return decide_teleport(self.teleport_policy, inputs)

        effective_inputs = inputs
        if self.gpu_lease_manager is not None:
            lease_status = self.gpu_lease_manager.status()
            if lease_status.acquired and lease_status.owner != lease_owner:
                effective_inputs = replace(
                    inputs,
                    gpu_available=False,
                    metadata={
                        **inputs.metadata,
                        "gpu_lease_owner": lease_status.owner,
                    },
                )
        return decide_teleport(self.teleport_policy, effective_inputs)

    def _request_scope(self) -> RequestScope:
        return self._request_scope_ctx.get() or self._default_scope

    def begin_request(self, *, cache_prompt: bool | None = None) -> RequestScope:
        """Bind a fresh RequestScope to the calling context (one per API request).

        Call it in the request's own task, before any `asyncio.to_thread` hop, so
        every thread the request spawns inherits the scope.
        """
        scope = RequestScope(cache_prompt=cache_prompt)
        self._request_scope_ctx.set(scope)
        return scope

    @property
    def _recursion_depth(self) -> int:
        return self._recursion_depth_ctx.get()

    @property
    def _early_stop_check(self) -> Callable[[str], bool] | None:
        """Streaming early-stop predicate of the calling context (never another request's)."""
        return self._early_stop_ctx.get()

    @_early_stop_check.setter
    def _early_stop_check(self, predicate: Callable[[str], bool] | None) -> None:
        self._early_stop_ctx.set(predicate)

    def _get_role_limit(self, role: str) -> int:
        """Return per-role concurrency limit (defaults to 1)."""
        from src.concurrency import get_role_max_concurrency

        return self._role_limits.get(role) or get_role_max_concurrency(role)

    def get_request_cancel_check(self):
        """Get request-local cancellation callback if present."""
        value = self._request_cancel_check_ctx.get()
        if value is not None:
            return value
        return self._request_cancel_check

    def get_request_deadline_s(self) -> float | None:
        """Get request-local deadline (perf_counter seconds) if present."""
        value = self._request_deadline_s_ctx.get()
        if value is not None:
            return value
        return self._request_deadline_s

    def get_request_task_id(self) -> str | None:
        """Get request-local task id for telemetry attribution."""
        value = self._request_task_id_ctx.get()
        if value is not None:
            return value
        return self._request_task_id

    def get_request_id(self) -> str | None:
        """Get caller-supplied request id for telemetry attribution."""
        value = self._request_id_ctx.get()
        return str(value) if value not in (None, "") else None

    def get_request_trial_id(self):
        """Get caller-supplied autopilot/benchmark trial id, if present."""
        return self._request_trial_id_ctx.get()

    def get_request_batch_id(self):
        """Get caller-supplied batch/concurrency id, if present."""
        return self._request_batch_id_ctx.get()

    def get_request_session_id(self) -> str | None:
        """Get caller-supplied conversation/session id, if present."""
        value = self._request_session_id_ctx.get()
        return str(value) if value not in (None, "") else None

    def get_request_priority(self) -> str:
        """Get request-local priority used by admission control."""
        value = self._request_priority_ctx.get()
        if value:
            return str(value)
        return str(self._request_priority or "interactive")

    def get_request_workload_class(self) -> str:
        """Get request-local workload class used for attribution."""
        value = self._request_workload_class_ctx.get()
        if value:
            return str(value)
        return str(self._request_workload_class or "interactive")

    def get_batch_placement_mode(self) -> str:
        """Get validated request-local burst placement intent."""
        from src.scheduling.placement_policy import coerce_batch_placement_mode

        return coerce_batch_placement_mode(self._batch_placement_mode_ctx.get()).value

    def get_chunk_sink(self) -> Callable[[str], None] | None:
        """Get request-local streaming chunk sink bound via ContextVar, if any."""
        return self._chunk_sink_ctx.get()

    @contextlib.contextmanager
    def chunk_sink(self, sink: Callable[[str], None] | None):
        """Bind a request-local streaming chunk sink in the current ContextVar scope."""
        token = self._chunk_sink_ctx.set(sink)
        try:
            yield
        finally:
            self._chunk_sink_ctx.reset(token)

    def get_last_inference_meta(self) -> dict[str, Any] | None:
        """Per-call-safe counterpart of the plain `_last_inference_meta` attribute (TD-21.21).

        Returns the metadata dict (role, completion_reason, tokens, timings, ...) of the most
        recent `llm_call`/`chat_completion_call` made from THIS context (this asyncio Task or
        `asyncio.to_thread` offload and anything called synchronously from it) -- never a
        concurrent call's data, even when this primitives instance is shared across requests.
        `None` when no call has been made yet in this context, which callers that need the
        finish reason should treat as unknown (fail-closed), never as a stale value.
        """
        return self._last_inference_meta_ctx.get()

    def get_last_entropy_snapshot(self) -> Any | None:
        """Return the request-local RTG-ASK-TELEMETRY entropy snapshot, if recorded."""
        return self._last_entropy_snapshot_ctx.get()

    def record_last_entropy_snapshot(self, snapshot: Any | None) -> None:
        """Record the request-local RTG-ASK-TELEMETRY entropy snapshot."""
        self._last_entropy_snapshot_ctx.set(snapshot)

    def get_request_prompt_tokens(self) -> int | None:
        """Return complete server-reported generation prompt usage for this request.

        ``None`` means no backend call occurred or at least one attempted backend call
        lacked an exact non-negative integer usage count. Estimates and shared cumulative
        counters are deliberately excluded. Embedding-only work is outside this metric.
        """
        collector = self._request_prompt_usage_ctx.get()
        return collector.total() if collector is not None else None

    def mark_request_prompt_usage_unknown(self) -> None:
        """Invalidate request generation usage after an unmetered generation call."""
        collector = self._request_prompt_usage_ctx.get()
        if collector is not None:
            collector.record(None)

    def _begin_request_prompt_tokens(self) -> tuple[_RequestPromptUsage, object] | None:
        """Register an in-flight backend attempt in the current request, if active."""
        collector = self._request_prompt_usage_ctx.get()
        return (collector, collector.begin()) if collector is not None else None

    def _record_request_prompt_tokens(
        self,
        value: Any,
        attempt: tuple[_RequestPromptUsage, object] | None | object = _NO_PROMPT_USAGE_ATTEMPT,
    ) -> None:
        """Finish one backend attempt with exact usage or an explicit unknown."""
        if attempt is None:
            return
        if attempt is _NO_PROMPT_USAGE_ATTEMPT:
            collector = self._request_prompt_usage_ctx.get()
            token = None
        else:
            collector, token = attempt
        if collector is not None:
            collector.record(value, token)

    def get_request_output_usage(self) -> tuple[int | None, str, list[str]]:
        """Return complete native decoded-output counts and their parser sources."""
        collector = self._request_output_usage_ctx.get()
        return collector.snapshot() if collector is not None else (None, "unknown", [])

    def mark_request_output_usage_unknown(self) -> None:
        """Invalidate request output usage after unmetered generation."""
        collector = self._request_output_usage_ctx.get()
        if collector is not None:
            collector.record(None, None)
        ledger = self._get_usage_ledger()
        ledger.finish(ledger.begin("unmetered"), censored=True, error="unmetered generation")

    def bind_request_usage(self, request_id: str | None = None) -> None:
        """Bind a request-owned instance across separate streaming thread contexts.

        Only call on a primitives instance created for this request, never the
        shared /chat instance. Ordinary request_context scopes isolate that one.
        """
        self._bound_request_usage = UsageLedger(request_id=request_id)
        self._request_prompt_usage_ctx.set(None)
        self._request_output_usage_ctx.set(None)

    def _get_usage_ledger(self) -> UsageLedger:
        return self._bound_request_usage or self._usage_ledger_ctx.get() or self._usage_ledger

    def get_request_usage(self) -> dict[str, Any]:
        return self._get_usage_ledger().summary()

    def _record_estimated_usage(self, prompt: str, result: str, role: str) -> None:
        if not self.mock_mode:
            raise RuntimeError("real generation usage cannot be estimated")
        ledger = self._get_usage_ledger()
        ledger.finish(
            ledger.begin(role, parent_call_id=self._usage_parent_ctx.get()),
            prompt_tokens=self._estimate_prompt_tokens(prompt),
            completion_tokens=self._estimate_completion_tokens(result),
            provenance="estimated",
            source="mock:chars4",
            finish_reason="stop",
        )

    def _begin_request_output_tokens(self, role: str = "unknown") -> tuple:
        collector = self._request_output_usage_ctx.get()
        ledger = self._get_usage_ledger()
        # Clear stale per-call metadata before the backend can fail.
        self._last_inference_meta_ctx.set(None)
        from src.backends.serving_calls import last_call

        return (
            collector,
            collector.begin() if collector is not None else None,
            ledger,
            ledger.begin(role, parent_call_id=self._usage_parent_ctx.get()),
            (last_call() or {}).get("record_id"),
        )

    def _record_request_output_tokens(
        self,
        value: Any,
        source: Any,
        attempt: tuple | None | object = _NO_OUTPUT_USAGE_ATTEMPT,
    ) -> None:
        if attempt is None:
            return
        if attempt is _NO_OUTPUT_USAGE_ATTEMPT:
            collector = self._request_output_usage_ctx.get()
            token = None
        else:
            collector, token, ledger, call_id, previous_backend_id = attempt
            meta = self.get_last_inference_meta() or {}
            from src.backends.serving_calls import last_call

            backend_id = (last_call() or {}).get("record_id")
            native_source = (
                source if isinstance(source, str) and source in NATIVE_OUTPUT_SOURCES else None
            )
            completion = token_count(value) if native_source is not None else None
            reason = meta.get("completion_reason")
            ledger.finish(
                call_id,
                prompt_tokens=meta.get("prompt_tokens") if native_source else None,
                completion_tokens=completion,
                provenance="server_reported" if native_source else None,
                cached_tokens=meta.get("cached_prompt_tokens") if native_source else None,
                source=native_source,
                finish_reason=reason,
                error=meta.get("error"),
                backend_record_id=backend_id if backend_id != previous_backend_id else None,
                censored=bool(meta.get("usage_censored"))
                or completion is None
                or reason in {"read_timeout", "exception"},
            )
            meta["usage_call_id"] = call_id
        if collector is not None:
            collector.record(value, source, token)

    def _update_query_usage(
        self, before: set[str], log_entry: CallLogEntry, *, batch: bool = False
    ) -> None:
        calls = [
            c
            for c in self._get_usage_ledger().records()
            if c["call_id"] not in before and c["parent_call_id"] == log_entry.call_id
        ]
        log_entry.usage = calls
        query = self._current_query
        if query is None:
            return
        prompt = sum(c["prompt_tokens"] or 0 for c in calls)
        completion = sum(c["completion_tokens"] or 0 for c in calls)
        query.prompt_tokens += prompt
        query.completion_tokens += completion
        query.total_tokens += prompt + completion
        provenance = set(query.usage_provenance) | {
            c["provenance"] for c in calls if c["provenance"]
        }
        query.usage_provenance = sorted(provenance)
        if not calls or any(
            c["pending"]
            or c["censored"]
            or c["prompt_tokens"] is None
            or c["completion_tokens"] is None
            for c in calls
        ):
            query.usage_status = "unknown"
        elif query.usage_status != "unknown" and "estimated" in provenance:
            query.usage_status = "estimated"
        if batch:
            query.batch_calls_made += 1
        else:
            query.calls_made += 1
        query.elapsed_seconds += log_entry.elapsed_seconds

    def get_max_queue_wait_ms(self) -> int | None:
        """Get request-local cross-role contention gate budget, if set.

        Returns None when the request did not specify one — the gate will
        then pick a class-appropriate default (5 s foreground / 90 s background).
        """
        value = self._max_queue_wait_ms_ctx.get()
        if value is not None:
            return int(value)
        return None

    @contextlib.contextmanager
    def request_context(
        self,
        *,
        cancel_check=None,
        deadline_s: float | None = None,
        task_id: str | None = None,
        session_id: str | None = None,
        request_id: str | None = None,
        trial_id=None,
        batch_id=None,
        priority: str = "interactive",
        workload_class: str | None = None,
        batch_placement_mode: str | None = None,
        max_queue_wait_ms: int | None = None,
        on_chunk: Any = _CHUNK_SINK_UNSET,
    ):
        """Bind cancellation/deadline metadata to the current request context.

        `max_queue_wait_ms` is the cross-role contention gate budget — how
        long the gate may queue a request before rejecting (per the
        cross-role-bw-aware-routing handoff Phase B). None lets the gate
        pick the class-appropriate default.
        """
        normalized_priority = (
            "background"
            if str(priority or "interactive").strip().lower() == "background"
            else "interactive"
        )
        normalized_workload_class = infer_workload_class(
            explicit=workload_class,
            priority=normalized_priority,
            batch_id=str(batch_id) if batch_id is not None else None,
        )
        start_remaining_ms = None
        if deadline_s is not None:
            start_remaining_ms = max(0.0, (deadline_s - time.perf_counter()) * 1000.0)
        self._budget_diagnostics = {
            "deadline_present": deadline_s is not None,
            "budget_applied": False,
            "deadline_remaining_ms_start": round(start_remaining_ms, 1)
            if start_remaining_ms is not None
            else None,
            "deadline_remaining_ms_end": None,
            "timeout_clamp_events": 0,
            "depth_override_enabled": self._depth_model_overrides_enabled,
            "depth_override_events": 0,
            "depth_override_roles": [],
            "depth_override_skip_events": 0,
            "depth_override_skip_reasons": [],
            "request_priority": normalized_priority,
            "session_id": session_id,
            "request_id": request_id,
            "trial_id": trial_id,
            "batch_id": batch_id,
            "workload_class": normalized_workload_class,
            "batch_placement_mode": self.get_batch_placement_mode()
            if batch_placement_mode is None
            else batch_placement_mode,
        }
        token_cancel = self._request_cancel_check_ctx.set(cancel_check)
        token_deadline = self._request_deadline_s_ctx.set(deadline_s)
        token_task = self._request_task_id_ctx.set(task_id)
        token_session = self._request_session_id_ctx.set(session_id)
        token_request = self._request_id_ctx.set(request_id)
        token_trial = self._request_trial_id_ctx.set(trial_id)
        token_batch = self._request_batch_id_ctx.set(batch_id)
        token_priority = self._request_priority_ctx.set(normalized_priority)
        token_workload_class = self._request_workload_class_ctx.set(normalized_workload_class)
        token_batch_placement = self._batch_placement_mode_ctx.set(batch_placement_mode)
        token_queue_wait = self._max_queue_wait_ms_ctx.set(max_queue_wait_ms)
        token_chunk_sink = (
            self._chunk_sink_ctx.set(on_chunk) if on_chunk is not _CHUNK_SINK_UNSET else None
        )
        token_prompt_usage = None
        if self._request_prompt_usage_ctx.get() is None:
            token_prompt_usage = self._request_prompt_usage_ctx.set(_RequestPromptUsage())
        token_output_usage = None
        if self._request_output_usage_ctx.get() is None:
            token_output_usage = self._request_output_usage_ctx.set(_RequestOutputUsage())
        token_usage_ledger = None
        if self._bound_request_usage is None and self._usage_ledger_ctx.get() is None:
            token_usage_ledger = self._usage_ledger_ctx.set(UsageLedger(request_id=request_id))
        try:
            yield
        finally:
            end_remaining_ms = None
            if deadline_s is not None:
                end_remaining_ms = max(0.0, (deadline_s - time.perf_counter()) * 1000.0)
            self._budget_diagnostics["deadline_remaining_ms_end"] = (
                round(end_remaining_ms, 1) if end_remaining_ms is not None else None
            )
            self._request_cancel_check_ctx.reset(token_cancel)
            self._request_deadline_s_ctx.reset(token_deadline)
            self._request_task_id_ctx.reset(token_task)
            self._request_session_id_ctx.reset(token_session)
            self._request_id_ctx.reset(token_request)
            self._request_trial_id_ctx.reset(token_trial)
            self._request_batch_id_ctx.reset(token_batch)
            self._request_priority_ctx.reset(token_priority)
            self._request_workload_class_ctx.reset(token_workload_class)
            self._batch_placement_mode_ctx.reset(token_batch_placement)
            self._max_queue_wait_ms_ctx.reset(token_queue_wait)
            if token_chunk_sink is not None:
                self._chunk_sink_ctx.reset(token_chunk_sink)
            if token_prompt_usage is not None:
                self._request_prompt_usage_ctx.reset(token_prompt_usage)
            if token_output_usage is not None:
                self._request_output_usage_ctx.reset(token_output_usage)
            if token_usage_ledger is not None:
                self._usage_ledger_ctx.reset(token_usage_ledger)

    def _remaining_deadline_s(self) -> float | None:
        """Return remaining request deadline in seconds, if any."""
        deadline_s = self.get_request_deadline_s()
        if deadline_s is None:
            return None
        return max(0.0, deadline_s - time.perf_counter())

    def _bind_current_context(self, fn, *args, **kwargs):
        """Bind current contextvars to a callable for thread/executor execution."""
        ctx = contextvars.copy_context()

        def _runner():
            return ctx.run(fn, *args, **kwargs)

        return _runner

    def _load_depth_role_overrides(self) -> dict[int, str]:
        """Load depth->role overrides from config (env fallback) with sane defaults."""
        raw = ""
        try:
            from src.config import get_config

            raw = str(get_config().llm.depth_role_overrides or "").strip()
        except Exception:
            raw = ""
        if not raw:
            raw = os.environ.get("ORCHESTRATOR_LLM_DEPTH_ROLE_OVERRIDES", "").strip()
        if not raw:
            return dict(self._DEFAULT_DEPTH_ROLE_OVERRIDES)

        parsed: dict[int, str] = {}
        # JSON object format: {"1":"worker_general","2":"worker_math"}
        if raw.startswith("{"):
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    for key, value in obj.items():
                        depth = int(key)
                        role = str(value).strip()
                        if depth >= 1 and role:
                            parsed[depth] = role
            except (json.JSONDecodeError, ValueError, TypeError):
                parsed = {}
        else:
            # CSV format: "1:worker_general,2:worker_math"
            for item in raw.split(","):
                item = item.strip()
                if not item or ":" not in item:
                    continue
                d_raw, r_raw = item.split(":", 1)
                try:
                    depth = int(d_raw.strip())
                except ValueError:
                    continue
                role = r_raw.strip()
                if depth >= 1 and role:
                    parsed[depth] = role

        if not parsed:
            return dict(self._DEFAULT_DEPTH_ROLE_OVERRIDES)
        return parsed

    def _load_depth_override_max_depth(self) -> int:
        """Load max depth eligible for override routing."""
        raw: Any = None
        try:
            from src.config import get_config

            raw = get_config().llm.depth_override_max_depth
        except Exception:
            raw = None
        if raw is None:
            raw = os.environ.get("ORCHESTRATOR_LLM_DEPTH_OVERRIDE_MAX_DEPTH", "").strip()
        try:
            max_depth = int(raw)
        except (TypeError, ValueError):
            max_depth = self._DEFAULT_DEPTH_OVERRIDE_MAX_DEPTH
        return max(1, max_depth)

    def _record_depth_override_skip(self, reason: str) -> None:
        self._budget_diagnostics["depth_override_skip_events"] += 1
        reasons = self._budget_diagnostics.get("depth_override_skip_reasons")
        if isinstance(reasons, list) and reason not in reasons:
            reasons.append(reason)

    def _resolve_depth_override_role(self, role: str) -> str:
        """Resolve role override for nested llm_call depth when feature is enabled."""
        if (
            get_strict_solo_role() in STRICT_SOLO_LITERAL_ROLES
            or not self._depth_model_overrides_enabled
        ):
            return role
        # llm_call increments _recursion_depth before dispatch.
        # depth=0 means the caller level (no override).
        depth = max(0, self._recursion_depth - 1)
        if depth <= 0:
            return role
        if depth > self._depth_override_max_depth:
            self._record_depth_override_skip("over_max_depth")
            return role

        # Exact depth override wins. Otherwise use depth-1 baseline if configured.
        override_role = self._depth_role_overrides.get(depth) or self._depth_role_overrides.get(1)
        if not override_role:
            self._record_depth_override_skip("no_override_for_depth")
            return role
        # Depth overrides should remain on the worker tier for predictable cost/latency.
        if not override_role.startswith("worker_"):
            self._record_depth_override_skip("non_worker_target")
            return role
        # Keep behavior safe: if override role backend is unavailable, preserve requested role.
        if self.server_urls:
            if override_role not in self.server_urls:
                self._record_depth_override_skip("target_backend_unavailable")
                return role
        elif self._backends:
            # Tests and lightweight setups may inject _backends directly without server_urls.
            # Avoid remapping to a role that has no backend binding.
            if override_role not in self._backends:
                self._record_depth_override_skip("target_backend_unavailable")
                return role
        self._budget_diagnostics["depth_override_events"] += 1
        roles = self._budget_diagnostics.get("depth_override_roles")
        if isinstance(roles, list):
            role_edge = f"{role}->{override_role}"
            if role_edge not in roles:
                roles.append(role_edge)
        return override_role

    def _clamp_timeout_to_request_budget(self, timeout_s: int | float) -> int:
        """Bound a per-call timeout to the request deadline budget.

        The effective llama timeout is::

            min(remaining_budget, max(role_base_timeout, remaining_budget))
              == remaining_budget

        i.e. a call may use the whole remaining request budget, and is never
        capped below it. This is byte-IDENTICAL to the historic
        ``min(role_base, remaining)`` clamp for every budget where
        ``remaining <= role_base`` — which is exactly all interactive traffic,
        whose request deadline STARTS at the role SLA (``resolve_timeout``) and
        only decreases, so ``remaining`` never exceeds the base. It differs ONLY
        when ``remaining > role_base``, which happens solely for an eval_batch
        request that extended its deadline past the SLA (2026-07-21 EV-11c):
        there the historic clamp shrank the call back to the 60s worker SLA,
        producing a doomed >60s MATH-tail call that 504'd and tripped the
        circuit breaker. Extending to ``remaining`` fixes that without touching
        any interactive path.
        """
        timeout_f = max(1.0, float(timeout_s))
        remaining_s = self._remaining_deadline_s()
        if remaining_s is None:
            return int(timeout_f)
        if remaining_s > timeout_f:
            # Deadline budget EXCEEDS the role base: use the full remaining
            # budget rather than capping DOWN to the (interactive) role SLA.
            # This is NOT a clamp (we are not shrinking), so no budget_applied /
            # timeout_clamp_events diagnostic is recorded — matching the historic
            # path, which also recorded nothing when min() returned the base.
            return int(remaining_s)
        clamped_f = max(1.0, min(timeout_f, remaining_s))
        if clamped_f < timeout_f:
            self._budget_diagnostics["budget_applied"] = True
            self._budget_diagnostics["timeout_clamp_events"] += 1
        return int(clamped_f)

    def get_budget_diagnostics(self) -> dict[str, Any]:
        """Return request-budget telemetry for current response diagnostics."""
        return dict(self._budget_diagnostics)

    @contextlib.contextmanager
    def _acquire_role(self, role: str):
        """Acquire per-role concurrency gate."""
        if role in STRICT_SOLO_LITERAL_ROLES and role == get_strict_solo_role():
            # The isolated server has four slots. Keep its limiter independent
            # of the ordinary warm-worker policy and its semaphores.
            sem = self._role_semaphores.setdefault(f"strict_solo:{role}", threading.Semaphore(4))
            with sem:
                yield
            return
        limit = self._get_role_limit(role)
        if limit <= 1:
            sem = self._role_semaphores.setdefault(role, threading.Semaphore(1))
        else:
            sem = self._role_semaphores.setdefault(role, threading.Semaphore(limit))
        sem.acquire()
        try:
            yield
        finally:
            sem.release()

    def llm_call(
        self,
        prompt: str,
        context_slice: str = "",
        role: str = "worker",
        n_tokens: int | None = None,
        skip_suffix: bool = False,
        stop_sequences: list[str] | None = None,
        persona: str | None = None,
        json_schema: dict | None = None,
        grammar: str | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        n_probs: int | None = None,
        post_sampling_probs: bool = False,
        on_chunk: Callable[[str], None] | None = None,
        raise_parked_errors: bool = False,
        disable_repetition_guard: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: str | int | None = None,
        reasoning_budget_tokens: int | None = None,
        system_prompt: str | None = None,
        *,
        pin_slot: bool = False,
    ) -> str:
        """Call a sub-LM with optional context slice.

        Args:
            prompt: The instruction/prompt for the sub-LM.
            system_prompt: Optional system message, sent via the structured chat transport.
            context_slice: Optional context to include (appended to prompt).
            role: Role determining which model to use (e.g., "worker", "coder").
            n_tokens: Max tokens to generate. If None, uses role default from registry.
            skip_suffix: If True, skip the registry system_prompt_suffix for this role.
                Used in direct-answer mode where any suffix (like "Elaborate on
                specialist outputs") degrades instruction precision quality.
            stop_sequences: Optional list of stop sequences to halt generation early.
            persona: Optional persona name (e.g., "security_auditor"). When set and
                the personas feature is enabled, injects the persona's system prompt
                before the user prompt.
            json_schema: Optional JSON schema to constrain output structure.
            grammar: Optional GBNF grammar for constrained generation.
            pin_slot: Opt in to backend slot pinning and prompt caching (default slot 0).
            temperature: Optional explicit decode temperature override.
            seed: Optional explicit deterministic decode seed.
            top_p: Optional explicit nucleus sampling override.
            top_k: Optional explicit top-k sampling override.
            n_probs: Optional llama.cpp top-k token probability capture.
            post_sampling_probs: When True and n_probs is set, the captured
                top-k comes from AFTER the full sampler chain (grammar mask
                included) instead of the default pre-sampling raw logits —
                see typed_decisions/native.py for why grammar-constrained
                callers need this (TD-1d.2).
            disable_repetition_guard: Bypass the streaming repetition guard only
                when explicitly True. Defaults to False.
            raise_parked_errors: If True, propagate typed parked-role refusals
                after logging them instead of converting them to an in-band error.
            enable_thinking / reasoning_effort / reasoning_budget_tokens: Optional
                explicit thinking controls for this call (Wave O.1). None inherits the
                registry/role defaults; set values reach the chat-lane wire payload
                regardless of the ``repl_thinking_budget`` flag.

        Returns:
            Sub-LM response (capped at output_cap chars).

        Raises:
            RecursionError: If max recursion depth exceeded.
        """
        role = get_strict_solo_role() or role
        depth = self._recursion_depth_ctx.get()
        if depth >= self.config.max_recursion_depth:
            raise RecursionError(
                f"Maximum recursion depth ({self.config.max_recursion_depth}) exceeded. "
                f"Sub-LM calls cannot be nested more than {self.config.max_recursion_depth} levels deep."
            )

        chat_token = None
        if system_prompt is not None:
            chat_token = self._chat_payload_ctx.set(
                {
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": prompt
                            + (f"\n\nContext:\n{context_slice}" if context_slice else ""),
                        },
                    ]
                }
            )
        depth_token = self._recursion_depth_ctx.set(depth + 1)
        scope = self._request_scope()
        scope.max_recursion_depth_reached = max(scope.max_recursion_depth_reached, depth + 1)

        try:
            sampling_kwargs: dict[str, float | int | bool] = {}
            if temperature is not None:
                sampling_kwargs["temperature"] = temperature
            if seed is not None:
                sampling_kwargs["seed"] = seed
            if top_p is not None:
                sampling_kwargs["top_p"] = top_p
            if top_k is not None:
                sampling_kwargs["top_k"] = top_k
            if n_probs is not None:
                sampling_kwargs["n_probs"] = n_probs
            if disable_repetition_guard is True:
                sampling_kwargs["disable_repetition_guard"] = True
            if post_sampling_probs:
                sampling_kwargs["post_sampling_probs"] = True
            if pin_slot:
                sampling_kwargs["pin_slot"] = True
            from src.backends.repl_thinking_budget import (
                DS41F_ROLES,
                split_orphan_think,
                thinking_controls_scope,
            )

            with thinking_controls_scope(
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                reasoning_budget_tokens=reasoning_budget_tokens,
            ):
                output = self._llm_call_impl(
                    prompt,
                    context_slice,
                    role,
                    n_tokens,
                    skip_suffix,
                    stop_sequences,
                    persona,
                    json_schema,
                    grammar,
                    **sampling_kwargs,
                    raise_parked_errors=raise_parked_errors,
                    on_chunk=on_chunk,
                )
            if role in DS41F_ROLES and isinstance(output, str):
                # Wave O.1: DS41F thinking-on leaks "reasoning</think>answer" into content.
                reasoning, answer = split_orphan_think(output)
                if reasoning:
                    self.last_orphan_think_reasoning = reasoning
                    import logging

                    logging.getLogger(__name__).debug(
                        "DS41F orphan </think>: split %d reasoning chars from %s output",
                        len(reasoning),
                        role,
                    )
                    return answer
            return output
        finally:
            self._recursion_depth_ctx.reset(depth_token)
            if chat_token is not None:
                self._chat_payload_ctx.reset(chat_token)

    def get_request_chat_payload(self) -> dict[str, Any] | None:
        """HS-4 P0.1: structured payload bound by ``chat_completion_call``."""
        return self._chat_payload_ctx.get()

    def set_request_trace_keys(self, keys: dict[str, Any] | None) -> None:
        """HS-4 P0.2: bind typed request keys (x_session_id, ...) for tracing."""
        self._request_trace_keys = {k: v for k, v in (keys or {}).items() if v is not None}

    def get_request_trace_keys(self) -> dict[str, Any]:
        return dict(getattr(self, "_request_trace_keys", None) or {})

    def chat_completion_call(
        self,
        messages: list[dict[str, Any]],
        *,
        role: str,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        n_tokens: int | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        on_chunk: Callable[[str], None] | None = None,
        parallel_tool_calls: bool | None = None,
    ) -> dict[str, Any]:
        """HS-4 P0.1: one structured chat-completions call (client tool mode).

        Unlike ``llm_call`` the caller's messages, tools and tool_choice reach
        llama-server's ``/v1/chat/completions`` verbatim, and the model's tool
        calls come back to the caller instead of being executed here.

        The call runs through the same ``_real_call`` seam as ``llm_call``:
        contention gate, per-role semaphore, admission control, region locks,
        circuit breaker, same-tier model fallback and the inference tap all
        apply. It deliberately does NOT apply the prompt-shaping steps of
        ``llm_call`` (role system-prompt suffix, persona, RAG injection) —
        the client owns the conversation — nor the content cache.

        Returns ``{"content", "tool_calls", "finish_reason", "usage"}``;
        ``usage`` holds the backend's own ``prompt_tokens`` /
        ``completion_tokens`` / ``cached_tokens`` (None when the server did
        not report one — never re-tokenized or estimated). Backend
        failures RAISE (no in-band ``[ERROR: ...]`` string). The
        ``output_cap`` truncation of ``_llm_call_impl`` is not applied here;
        ``n_tokens`` (the request's ``max_tokens``) bounds the output.
        """
        role = get_strict_solo_role() or role
        if self.mock_mode:
            raise RuntimeError("client tool mode requires a real backend (mock_mode is on)")
        if n_tokens is None and self.registry:
            n_tokens = self.registry.get_role_defaults(role)[0]
        if n_tokens is None:
            n_tokens = -1

        payload: dict[str, Any] = {"messages": [dict(m) for m in messages]}
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if parallel_tool_calls is not None:
            payload["parallel_tool_calls"] = parallel_tool_calls
        # The text form is what the prefix-cache slot router hashes and the tap
        # records as the prompt; the backend sends the structured payload.
        trace_prompt = json.dumps(payload, sort_keys=True)

        sampling_kwargs: dict[str, float | int] = {}
        if temperature is not None:
            sampling_kwargs["temperature"] = temperature
        if seed is not None:
            sampling_kwargs["seed"] = seed
        if top_p is not None:
            sampling_kwargs["top_p"] = top_p
        if top_k is not None:
            sampling_kwargs["top_k"] = top_k

        start_time = time.perf_counter()
        self.total_calls += 1
        log_entry = CallLogEntry(
            timestamp=time.time(),
            call_type="chat_completion",
            prompt=trace_prompt[:2000],
            role=role,
        )
        self._last_inference_meta = {}
        token = self._chat_payload_ctx.set(payload)
        token_usage_parent = self._usage_parent_ctx.set(log_entry.call_id)
        try:
            role_for_call = self._resolve_depth_override_role(role)
            effective_on_chunk = on_chunk if on_chunk is not None else self.get_chunk_sink()
            content = self._real_call(
                trace_prompt,
                role_for_call,
                n_tokens,
                None,
                on_chunk=effective_on_chunk,
                **sampling_kwargs,
            )
        except Exception as exc:
            log_entry.error = str(exc)
            raise
        finally:
            self._chat_payload_ctx.reset(token)
            log_entry.usage = [
                c
                for c in self._get_usage_ledger().records()
                if c["parent_call_id"] == log_entry.call_id
            ]
            self._usage_parent_ctx.reset(token_usage_parent)
            log_entry.elapsed_seconds = time.perf_counter() - start_time
            self.call_log.append(log_entry)

        # TD-21.33: `self._real_call` above and this read are in the SAME synchronous method
        # call (no thread/task boundary crossed) -- the per-call-safe getter applies cleanly,
        # and `self` is always a real `LLMPrimitives`, so no duck-typed fallback is needed here.
        meta = self.get_last_inference_meta() or {}
        tool_calls = [tc for tc in (meta.get("tool_calls") or []) if isinstance(tc, dict)]
        log_entry.result = (content or json.dumps(tool_calls))[:500]

        def _count(value: Any) -> int | None:
            return value if isinstance(value, int) and not isinstance(value, bool) else None

        return {
            "content": content or "",
            "tool_calls": tool_calls,
            "finish_reason": str(meta.get("completion_reason") or "stop"),
            "usage": {
                "prompt_tokens": _count(meta.get("prompt_tokens")),
                "completion_tokens": _count(meta.get("output_tokens_reported")),
                "cached_tokens": _count(meta.get("cached_prompt_tokens")),
            },
        }

    def _llm_call_impl(
        self,
        prompt: str,
        context_slice: str = "",
        role: str = "worker",
        n_tokens: int | None = None,
        skip_suffix: bool = False,
        stop_sequences: list[str] | None = None,
        persona: str | None = None,
        json_schema: dict | None = None,
        grammar: str | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        n_probs: int | None = None,
        post_sampling_probs: bool = False,
        on_chunk: Callable[[str], None] | None = None,
        raise_parked_errors: bool = False,
        disable_repetition_guard: bool = False,
        pin_slot: bool = False,
    ) -> str:
        """Internal implementation of llm_call (after recursion check)."""
        start_time = time.perf_counter()
        self.total_calls += 1

        # Get role defaults from registry if available
        system_prompt_suffix = None
        if self.registry and not skip_suffix:
            default_n, _default_temp, system_prompt_suffix = self.registry.get_role_defaults(role)
            if n_tokens is None:
                n_tokens = default_n
        elif self.registry:
            # Still get default n_tokens even when skipping suffix
            default_n, _default_temp, _ = self.registry.get_role_defaults(role)
            if n_tokens is None:
                n_tokens = default_n
        if n_tokens is None:
            n_tokens = -1  # Unlimited — timeout is the real limit

        # Inject persona system prompt if specified and feature enabled
        if persona and not skip_suffix:
            prompt = self._apply_persona_prefix(prompt, persona)

        # Apply system prompt suffix if configured for this role
        if system_prompt_suffix:
            prompt = f"{prompt}\n\n{system_prompt_suffix}"

        # RAG quality injection for eligible worker roles
        if not skip_suffix and self._should_rag(role):
            full_prompt = self._apply_rag_context(prompt, context_slice)
        elif context_slice:
            full_prompt = f"{prompt}\n\nContext:\n{context_slice}"
        else:
            full_prompt = prompt

        # Create log entry
        log_entry = CallLogEntry(
            timestamp=time.time(),
            call_type="call",
            prompt=prompt,
            context_slice=context_slice[:500] if context_slice else None,
            role=role,
            persona=persona,
        )

        # Cost accounting consumes the same per-call records as response usage.
        _usage_before = {c["call_id"] for c in self._get_usage_ledger().records()}
        token_usage_parent = self._usage_parent_ctx.set(log_entry.call_id)
        streamed_characters = 0
        effective_on_chunk = on_chunk if on_chunk is not None else self.get_chunk_sink()

        def _capped_chunk(content: str) -> None:
            nonlocal streamed_characters
            if effective_on_chunk is None or not isinstance(content, str):
                return
            remaining = max(0, self.config.output_cap - streamed_characters)
            if remaining:
                clipped = content[:remaining]
                streamed_characters += len(clipped)
                effective_on_chunk(clipped)

        try:
            if self.mock_mode:
                result = self._mock_call(full_prompt, role)
                self._record_estimated_usage(full_prompt, result, role)
            else:
                role_for_call = self._resolve_depth_override_role(role)
                sampling_kwargs: dict[str, float | int | bool] = {}
                if temperature is not None:
                    sampling_kwargs["temperature"] = temperature
                if seed is not None:
                    sampling_kwargs["seed"] = seed
                if top_p is not None:
                    sampling_kwargs["top_p"] = top_p
                if top_k is not None:
                    sampling_kwargs["top_k"] = top_k
                if n_probs is not None:
                    sampling_kwargs["n_probs"] = n_probs
                if disable_repetition_guard is True:
                    sampling_kwargs["disable_repetition_guard"] = True
                if post_sampling_probs:
                    sampling_kwargs["post_sampling_probs"] = True
                if pin_slot:
                    sampling_kwargs["pin_slot"] = True
                result = self._real_call(
                    full_prompt,
                    role_for_call,
                    n_tokens,
                    stop_sequences,
                    json_schema=json_schema,
                    grammar=grammar,
                    on_chunk=_capped_chunk if effective_on_chunk is not None else None,
                    **sampling_kwargs,
                )

            # Cap output
            if len(result) > self.config.output_cap:
                result = result[: self.config.output_cap] + _truncation_notice(
                    self.config.output_cap
                )

            log_entry.result = result[:500]  # Truncate for log
            log_entry.elapsed_seconds = time.perf_counter() - start_time
            self.call_log.append(log_entry)

            # Real and cache paths already added their reported output count.
            if self.mock_mode:
                self.total_tokens_generated += self._estimate_completion_tokens(result)
            self._update_query_usage(_usage_before, log_entry)

            return result

        except Exception as e:
            log_entry.error = str(e)
            log_entry.elapsed_seconds = time.perf_counter() - start_time
            self._update_query_usage(_usage_before, log_entry)
            self.call_log.append(log_entry)
            if raise_parked_errors and isinstance(e, RoleParkedError):
                raise
            if isinstance(e, AdmissionDenied):
                return AdmissionDeniedText(e)
            return f"[ERROR: {e}]"
        finally:
            self._usage_parent_ctx.reset(token_usage_parent)

    def _should_rag(self, role: str) -> bool:
        """Check if RAG quality injection should be applied for this role."""
        try:
            from src.services.corpus_retrieval import CorpusRetriever

            retriever = CorpusRetriever.get_instance()
            # Check RAG config on retriever; if not set, try registry
            rag_enabled = retriever.config.rag_enabled
            rag_roles = retriever.config.rag_roles
            if not rag_enabled and self.registry:
                corpus_cfg = self.registry.get_corpus_config()
                rag_enabled = corpus_cfg.get("rag_enabled", False)
                rag_roles = corpus_cfg.get("rag_roles")
                if rag_enabled:
                    # Propagate to singleton for future calls
                    retriever.config.rag_enabled = True
                    retriever.config.rag_roles = rag_roles
            if not rag_enabled:
                return False
            if rag_roles and role not in rag_roles:
                return False
            return True
        except Exception:
            return False

    def _apply_rag_context(self, prompt: str, context_slice: str) -> str:
        """Inject corpus RAG context into worker prompt."""
        from src.services.corpus_retrieval import CorpusRetriever, extract_code_query

        retriever = CorpusRetriever.get_instance()
        query = extract_code_query(prompt)
        snippets = retriever.retrieve_for_rag(query)
        if context_slice:
            task = f"{prompt}\n\nContext:\n{context_slice}"
        else:
            task = prompt
        if not snippets:
            return task
        return retriever.format_for_rag(snippets, task)

    def llm_batch(
        self,
        prompts: list[str],
        role: str = "worker",
        persona: str | None = None,
        json_schema: dict | None = None,
        grammar: str | None = None,
        n_tokens: int | None = None,
    ) -> list[str]:
        """Call multiple sub-LMs in parallel.

        Args:
            prompts: List of prompts to send to sub-LMs.
            role: Role determining which model to use.
            persona: Optional persona name for system prompt injection.
            json_schema: Optional JSON schema constraining EVERY prompt in
                this batch (TD-21.22a). One schema per call, not per-prompt —
                matches how ``combined_ops._batch_llm_query`` builds a batch
                (one schema shared by the whole list of prompts); a batch
                that genuinely needs per-prompt schemas should call
                ``llm_call`` per prompt instead. Threaded down to the same
                ``InferenceRequest.json_schema`` field ``llm_call`` uses.
                Default None reproduces the pre-TD-21.22a call exactly.
            grammar: Optional GBNF grammar, applied to the whole batch the
                same way as json_schema.
            n_tokens: Optional max-tokens cap applied to EVERY prompt in this
                batch (same per-batch semantics as json_schema/grammar above;
                ``llm_call`` has always had this parameter — two production
                callers, `src/api/routes/chat_summarization.py` and
                `src/repl_environment/context.py`, already passed it to
                ``llm_batch`` under the assumption it existed, which raised
                ``TypeError`` against the real class (MagicMock-based tests
                never caught it) and silently degraded to a
                slower/less-parallel fallback path. Threaded down to the same
                ``InferenceRequest.n_tokens``/``max_tokens`` fields
                ``llm_call`` uses. Default None (unlimited, timeout-bounded)
                reproduces the pre-existing call shape.

        Returns:
            List of responses in the same order as prompts.
        """
        start_time = time.perf_counter()
        self.total_batch_calls += 1
        role = get_strict_solo_role() or role

        # Apply persona prefix to all prompts if specified
        if persona:
            prompts = [self._apply_persona_prefix(p, persona) for p in prompts]

        # Create log entry
        log_entry = CallLogEntry(
            timestamp=time.time(),
            call_type="batch",
            prompts=prompts[:5] if len(prompts) <= 5 else prompts[:5] + ["..."],
            role=role,
            persona=persona,
        )

        _usage_before = {c["call_id"] for c in self._get_usage_ledger().records()}
        token_usage_parent = self._usage_parent_ctx.set(log_entry.call_id)
        try:
            if self.mock_mode:
                results = self._mock_batch(
                    prompts,
                    role,
                    json_schema=json_schema,
                    grammar=grammar,
                    n_tokens=n_tokens,
                )
                for prompt, result in zip(prompts, results):
                    self._record_estimated_usage(prompt, result, role)
            else:
                results = self._real_batch(
                    prompts,
                    role,
                    json_schema=json_schema,
                    grammar=grammar,
                    n_tokens=n_tokens,
                )

            # Cap each output
            capped_results = []
            for result in results:
                if len(result) > self.config.output_cap:
                    result = result[: self.config.output_cap] + _truncation_notice(
                        self.config.output_cap
                    )
                capped_results.append(result)

            log_entry.result = [r[:200] for r in capped_results[:3]]  # Truncate for log
            log_entry.elapsed_seconds = time.perf_counter() - start_time
            self.call_log.append(log_entry)

            # Track tokens for current query cost
            if self.mock_mode:
                self.total_tokens_generated += sum(
                    self._estimate_completion_tokens(r) for r in results
                )
            self._update_query_usage(_usage_before, log_entry, batch=True)

            return capped_results

        except Exception as e:
            log_entry.error = str(e)
            log_entry.elapsed_seconds = time.perf_counter() - start_time
            self._update_query_usage(_usage_before, log_entry, batch=True)
            self.call_log.append(log_entry)
            return [f"[ERROR: {e}]" for _ in prompts]
        finally:
            self._usage_parent_ctx.reset(token_usage_parent)

    async def llm_batch_async(
        self,
        prompts: list[str],
        role: str = "worker",
        persona: str | None = None,
        json_schema: dict | None = None,
        grammar: str | None = None,
        n_tokens: int | None = None,
    ) -> list[str]:
        """Call multiple sub-LMs in parallel using asyncio.

        This is the async version of llm_batch() for use in async contexts.
        Uses asyncio.gather for parallel execution.

        Args:
            prompts: List of prompts to send to sub-LMs.
            role: Role determining which model to use.
            persona: Optional persona name for system prompt injection.
            json_schema: Optional JSON schema constraining every prompt in
                this batch (TD-21.22a; see ``llm_batch`` for the per-batch
                vs per-prompt rationale). Default None reproduces the
                pre-TD-21.22a call exactly.
            grammar: Optional GBNF grammar for the whole batch.
            n_tokens: Optional max-tokens cap for the whole batch (see
                ``llm_batch``'s docstring for why this exists). Default None
                reproduces the pre-existing call shape.

        Returns:
            List of responses in the same order as prompts.
        """
        start_time = time.perf_counter()
        self.total_batch_calls += 1
        role = get_strict_solo_role() or role

        # Apply persona prefix to all prompts if specified
        if persona:
            prompts = [self._apply_persona_prefix(p, persona) for p in prompts]

        # Create log entry
        log_entry = CallLogEntry(
            timestamp=time.time(),
            call_type="batch_async",
            prompts=prompts[:5] if len(prompts) <= 5 else prompts[:5] + ["..."],
            role=role,
            persona=persona,
        )

        # Only forward the constraint kwargs when set, so a caller that omits
        # them reaches _real_call with the exact pre-TD-21.22a argument list.
        _extra: dict[str, Any] = {}
        if json_schema is not None:
            _extra["json_schema"] = json_schema
        if grammar is not None:
            _extra["grammar"] = grammar
        if n_tokens is not None:
            _extra["n_tokens"] = n_tokens

        _usage_before = {c["call_id"] for c in self._get_usage_ledger().records()}
        token_usage_parent = self._usage_parent_ctx.set(log_entry.call_id)
        try:
            if self.mock_mode:
                # Mock mode: simulate async calls
                results = self._mock_batch(
                    prompts,
                    role,
                    json_schema=json_schema,
                    grammar=grammar,
                    n_tokens=n_tokens,
                )
                for prompt, result in zip(prompts, results):
                    self._record_estimated_usage(prompt, result, role)
            else:
                role_limit = self._get_role_limit(role)
                if role_limit <= 1:
                    results = []
                    for prompt in prompts:
                        results.append(
                            await asyncio.to_thread(self._real_call, prompt, role, **_extra)
                        )
                else:
                    # Real mode: run calls in parallel using asyncio
                    loop = asyncio.get_event_loop()
                    tasks = [
                        loop.run_in_executor(
                            None,
                            self._bind_current_context(self._real_call, prompt, role, **_extra),
                        )
                        for prompt in prompts
                    ]
                    results = await asyncio.gather(*tasks, return_exceptions=True)
                    # Convert exceptions to error strings
                    results = [str(r) if isinstance(r, Exception) else r for r in results]

            # Cap each output
            capped_results = []
            for result in results:
                if len(result) > self.config.output_cap:
                    result = result[: self.config.output_cap] + _truncation_notice(
                        self.config.output_cap
                    )
                capped_results.append(result)

            log_entry.result = [r[:200] for r in capped_results[:3]]  # Truncate for log
            log_entry.elapsed_seconds = time.perf_counter() - start_time
            self.call_log.append(log_entry)

            # Track tokens for current query cost
            if self.mock_mode:
                self.total_tokens_generated += sum(
                    self._estimate_completion_tokens(r) for r in results
                )
            self._update_query_usage(_usage_before, log_entry, batch=True)

            return capped_results

        except Exception as e:
            log_entry.error = str(e)
            log_entry.elapsed_seconds = time.perf_counter() - start_time
            self._update_query_usage(_usage_before, log_entry, batch=True)
            self.call_log.append(log_entry)
            return [f"[ERROR: {e}]" for _ in prompts]
        finally:
            self._usage_parent_ctx.reset(token_usage_parent)

    def llm_call_monitored(
        self,
        prompt: str,
        context_slice: str = "",
        role: str = "worker",
        monitor: Any = None,
        expected_length: int | None = None,
        *,
        progress_logger: Any = None,
        task_id: str | None = None,
    ) -> LLMResult:
        """Call a sub-LM with generation monitoring for early abort.

        This method integrates with GenerationMonitor to detect likely
        failures during generation and abort early to save compute.

        Args:
            prompt: The instruction/prompt for the sub-LM.
            context_slice: Optional context to include.
            role: Role determining which model to use.
            monitor: GenerationMonitor instance (required).
            expected_length: Expected output length (for runaway detection).

        Returns:
            LLMResult with text and abort information.

        Raises:
            ValueError: If monitor is None.
        """
        if monitor is None:
            raise ValueError("monitor required for llm_call_monitored")

        start_time = time.perf_counter()
        self.total_calls += 1

        # Build full prompt
        if context_slice:
            full_prompt = f"{prompt}\n\nContext:\n{context_slice}"
        else:
            full_prompt = prompt

        # Set expected length if provided
        if expected_length:
            monitor.expected_length = expected_length

        # Create log entry
        log_entry = CallLogEntry(
            timestamp=time.time(),
            call_type="call_monitored",
            prompt=prompt,
            context_slice=context_slice[:500] if context_slice else None,
            role=role,
        )

        try:
            if self.mock_mode:
                result = self._mock_call_monitored(full_prompt, role, monitor)
                self._record_estimated_usage(full_prompt, result.text, role)
            else:
                raise NotImplementedError(
                    "Real monitored streaming is not implemented; use mock_mode=True"
                )

            log_entry.result = result.text[:500] if result.text else None
            log_entry.elapsed_seconds = time.perf_counter() - start_time
            self.call_log.append(log_entry)

            result.elapsed_seconds = log_entry.elapsed_seconds
            from src.orchestration.ask_telemetry import (
                ask_telemetry_enabled,
                emit_ask_entropy,
                entropy_from_monitor,
            )

            if ask_telemetry_enabled():
                snap = entropy_from_monitor(monitor)
                if snap is not None:
                    self.record_last_entropy_snapshot(snap)
                    emit_ask_entropy(
                        progress_logger=progress_logger,
                        task_id=task_id,
                        role=role,
                        ask_point="monitored_generation",
                        snapshot=snap,
                        primitives=self,
                    )
            return result

        except Exception as e:
            log_entry.error = str(e)
            log_entry.elapsed_seconds = time.perf_counter() - start_time
            self.call_log.append(log_entry)
            return LLMResult(
                text=f"[ERROR: {e}]",
                aborted=False,
                elapsed_seconds=log_entry.elapsed_seconds,
            )
