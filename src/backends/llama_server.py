#!/usr/bin/env python3
"""LlamaServerBackend - Persistent HTTP server mode for llama.cpp inference.

This backend connects to a running llama-server instance instead of spawning
per-inference subprocesses. Enables:
- KV cache reuse across requests (prefix caching)
- Lower latency (no model load per inference)
- Multi-slot parallel processing

Usage:
    from src.backends.llama_server import LlamaServerBackend

    backend = LlamaServerBackend(base_url="http://localhost:8080")
    result = backend.infer(role_config, request)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import socket
import threading
import time
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

import httpx

from src.backends import gatesight_compact, serving_calls
from src.backends.llama_wire import (
    build_chat_payload,
    extract_spec_decode_telemetry,
    http_status_failure,
    in_band_stream_error_result,
    length_stop_is_context_limit,
    record_cache_stats,
    request_timeout,
    sanitize_json_schema_for_llama_gbnf,
    stream_read_timeout_result,
)
from src.backends.llama_wire.results import (
    GrammarRejection,
    ReasoningEffortRejection,
    raise_deterministic_rejection,
)
from src.backends.native_tool_parse import NativeToolParseLoss, detect_loss
from src.backends.grammar_guard import reject_unsafe_grammar
from src.backends.context_overflow import (
    ContextOverflowInfo,
    classify_error_body,
    classify_error_payload,
)
from src import spec_policy
from src.backends.stream_degeneration import DegenerationGuard
from src.metrics import stream_degeneration as stream_degeneration_metrics
from src.model_server import InferenceRequest, InferenceResult, ModelBackend
from src.registry_loader import RoleConfig

_REPO_ROOT = Path(__file__).resolve().parents[2]

if TYPE_CHECKING:
    from src.routing.stopharm_certifier import StopHarmStreamHook

logger = logging.getLogger(__name__)

_kv_caller = ContextVar("kv_preemption_caller", default=None)
_chat_reasoning = ContextVar[tuple[str | None, bool | None] | None](
    "llama_chat_reasoning", default=None
)


@contextmanager
def chat_reasoning_scope(
    *, reasoning_effort: str | None, enable_thinking: bool | None
) -> Iterator[None]:
    """Carry ingress controls through the OpenAI pipeline and its worker thread."""
    token = _chat_reasoning.set((reasoning_effort, enable_thinking))
    try:
        yield
    finally:
        _chat_reasoning.reset(token)


def _apply_chat_reasoning(payload: dict[str, Any]) -> None:
    controls = _chat_reasoning.get()
    if controls is None or controls == (None, None):
        return
    effort, enable_thinking = controls
    ctk = dict(payload.get("chat_template_kwargs") or {})
    if effort is not None:
        # Forward the exact effort so the serving template can validate it.
        payload["reasoning_effort"] = effort
        if effort == "none":
            ctk.pop("reasoning_effort", None)
            # Older servers only read the template switch.
            if enable_thinking is None:
                enable_thinking = False
        else:
            ctk["reasoning_effort"] = effort
    if enable_thinking is not None:
        ctk["enable_thinking"] = enable_thinking
    payload["chat_template_kwargs"] = ctk


# Logit probe output file (append-only JSONL)
_LOGIT_PROBE_PATH = str(_REPO_ROOT / "data/logit_probe.jsonl")

# Fixed RNG seed for reproducible decode. Sampling is deterministic for a given
# (prompt, params, seed); callers may override per-request via request.seed.
_DETERMINISTIC_SAMPLING_SEED = 42


def _is_transport_error(exc: BaseException) -> bool:
    """True for network/wire failures (counts toward circuit accounting)."""
    return isinstance(exc, (httpx.HTTPError, json.JSONDecodeError, OSError))


def _client_parse_failure(
    role_config: RoleConfig, lane: str, exc: BaseException, elapsed: float, output: str = ""
) -> InferenceResult:
    """A bug in our own response handling, not a sick backend (A2-16).

    ``failure_stage='client'`` / ``client_parse_error`` is skipped by circuit
    accounting, like ``context_overflow``.
    """
    logger.error("%s client-side handling failed role=%s", lane, role_config.name, exc_info=exc)
    return InferenceResult(
        role=role_config.name, output=output, tokens_generated=0,
        generation_speed=0.0, elapsed_time=elapsed, success=False,
        error_message=f"{lane} client error: {type(exc).__name__}: {exc}",
        failure_stage="client", failure_reason="client_parse_error",
        completion_reason="client_parse_error",
    )


def _empty_generation_failure_after_s() -> float:
    """Seconds after which an empty model response is treated as infrastructure failure."""
    try:
        return max(0.0, float(os.environ.get("LLAMA_EMPTY_GENERATION_FAILURE_AFTER_S", "30")))
    except (TypeError, ValueError):
        return 30.0


# Model-output failures: the server answered over HTTP but the generation had no usable
# content. These are not endpoint ill-health and must never feed the circuit breaker.
NON_TRANSPORT_FAILURE_REASONS = frozenset(
    {"client_parse_error", "thinking_exhausted", "reasoning_only"}
)


def _is_reasoning_only(
    output: str | None,
    reasoning: str | None,
    tool_calls: Any,
    finish_reason: str | None = None,
) -> bool:
    """Empty content with non-empty reasoning_content on non-length stops: thinking, not transport.

    finish_reason == "length" is governed by is_thinking_exhausted() (behind thinking_budget_headroom).
    """
    if finish_reason == "length":
        return False
    return not tool_calls and not (output or "").strip() and bool((reasoning or "").strip())


def _is_empty_long_generation(output: str, elapsed_s: float) -> bool:
    from src.features import features as _get_features

    if _get_features().empty_output_vacuity_guard:
        # Vacuity guard: an empty output is a failure at any elapsed time (callers already
        # exclude tool-call turns).
        return not (output or "").strip()
    threshold = _empty_generation_failure_after_s()
    return threshold > 0 and not (output or "").strip() and elapsed_s >= threshold


def _stopharm_finish(tracker: Any, role: str, endpoint: str) -> dict[str, Any] | None:
    """Finalize v15.0 StopHarm stream telemetry (note + one log line); None when absent."""
    telemetry = tracker.to_dict() if tracker is not None else None
    if telemetry is None:
        return None
    serving_calls.note_stopharm(telemetry)
    logger.info(
        "stopharm telemetry role=%s endpoint=%s checkpoints=%d triggered=%s min_prob=%.4g last_prob=%.4g",
        role, endpoint, telemetry["checkpoints"], telemetry["triggered"],
        telemetry["min_prob"], telemetry["last_prob"],
    )
    return telemetry


def _stopharm_from_body(body: Any, role: str, endpoint: str) -> dict[str, Any] | None:
    if not isinstance(body, dict) or "stop_harm_prob" not in body:
        return None
    from src.routing.stopharm_control import StopHarmStreamTracker

    tracker = StopHarmStreamTracker()
    tracker.observe_event(body)
    return _stopharm_finish(tracker, role, endpoint)


def _server_count(value: Any) -> int | None:
    """A nonnegative integer count actually supplied by llama-server."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _write_logit_probe(prompt: str, first_token_probs: dict) -> None:
    """Append first-token log-probabilities to JSONL for routing classifier P1.5.

    Args:
        prompt: The input prompt (hashed, not stored raw).
        first_token_probs: First token probability data from llama.cpp completion_probabilities.
    """
    import hashlib
    from pathlib import Path

    try:
        probs = first_token_probs.get("probs", [])
        if not probs:
            return

        entry = {
            "timestamp": time.time(),
            "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "prompt_len": len(prompt),
            "first_token": first_token_probs.get("content", ""),
            "top_k_probs": [
                {"tok": p.get("tok_str", ""), "prob": p.get("prob", 0.0)}
                for p in probs[:64]
            ],
        }

        path = Path(_LOGIT_PROBE_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    except Exception:
        logger.debug("logit_probe write failed", exc_info=True)


def resolve_sampler_params(role_config: Any, request: Any) -> dict[str, Any]:
    """The sampler parameters this backend sends for ``request`` (single source of truth).

    ``_apply_deterministic_sampling`` writes them onto the wire; the inference tap
    (SPEC-DTREE-DICE step 1) records the same dict on its START event, so the logged
    values cannot drift from the sent ones. Temperature precedence: explicit request
    override -> role acceleration override -> role generation_defaults -> 0.0. A
    negative temperature is not sent (``None``). ``top_k``/``top_p``/``min_p``/``presence_penalty``/
    ``repeat_penalty`` come from role generation_defaults when declared, else the legacy
    constants (40/0.95/unset/unset/1.1). ``speculative_n_max`` is the
    per-request / in-context ``speculative.n_max`` (``None`` = key omitted, the server's
    launch default applies) and ``speculative_requested`` is ``n_max > 0`` (``None`` when
    unspecified). Pure: no I/O, never reads ``self``.
    """
    temp = request.temperature
    if temp is None:
        temp = role_config.acceleration.temperature
    if temp is None and role_config.generation_defaults is not None:
        temp = role_config.generation_defaults.temperature
    if temp is None:
        temp = 0.0
    n_max = getattr(request, "speculative_n_max", None)
    if n_max is None:
        n_max = spec_policy.current_override()
    n_max = max(0, int(n_max)) if isinstance(n_max, (int, float)) and not isinstance(n_max, bool) else None
    gd = role_config.generation_defaults

    def _gd(name: str, legacy: Any) -> Any:
        # OFFICIAL-SAMPLING-20261124: role generation_defaults (vendor-recommended values,
        # cited in the registry) beat the legacy backend constants; a request override wins.
        v = getattr(gd, name, None) if gd is not None else None
        return legacy if v is None else v

    return {
        "temperature": temp if temp >= 0 else None,
        "top_k": request.top_k if request.top_k is not None else _gd("top_k", 40),
        "top_p": request.top_p if request.top_p is not None else _gd("top_p", 0.95),
        "min_p": _gd("min_p", None),
        "presence_penalty": _gd("presence_penalty", None),
        "repeat_penalty": _gd("repeat_penalty", 1.1),
        "speculative_n_max": n_max,
        "speculative_requested": None if n_max is None else n_max > 0,
    }


def _apply_pinned_slot(payload: dict[str, Any], request: Any) -> None:
    """Chat lane: forward ``slot_id`` as ``id_slot`` only on an explicit ``pin_slot`` opt-in.

    llama-server's OAI shim copies unknown body keys into the completion params, so
    ``id_slot`` works on /v1/chat/completions. Opt-in so a router-assigned slot never
    starts pinning a production chat role (coherence judge, 2026-10-04).
    """
    slot = getattr(request, "slot_id", None)
    if getattr(request, "pin_slot", False) and isinstance(slot, int) and not isinstance(slot, bool) and slot >= 0:
        payload["id_slot"] = slot


def _cache_prompt(request: Any, role_config: Any = None) -> bool:
    """The request's ``cache_prompt`` override, else True (llama-server's own default).

    UFH14-B4: the /completion lane always sent this; the chat lanes omitted it, so a
    caller's ``cache_prompt=False`` was silently ignored there and a server launched
    with ``--no-cache-prompt`` would have disabled reuse for every chat-lane call.
    """
    if role_config is not None and getattr(role_config, "cache_prompt", None) is False:
        # Wave BP: fail-closed for backends with broken KV-cache restore.
        return False
    value = getattr(request, "cache_prompt", None)
    return bool(value) if value is not None else True


def _chat_payload(request: Any) -> dict[str, Any] | None:
    """HS-4 P0.1: the structured /v1 client-tool-mode payload, if any."""
    payload = getattr(request, "chat_payload", None)
    return payload if isinstance(payload, dict) else None


def _thinking_chat_lane(role_config: Any, request: Any) -> bool:
    """RI-23: per-request chat-lane admission of a thinking-on role (flag-gated, live).

    False whenever ``thinking_roles_chat_lane`` is off, so flag-off routing is unchanged.
    """
    try:
        from src.chat_completions_roles import thinking_chat_lane_role

        return thinking_chat_lane_role(
            getattr(request, "role", None) or getattr(role_config, "name", None)
        )
    except Exception:
        return False


def _chat_template_kwargs(role_config: Any, request: Any) -> dict[str, Any] | None:
    """The chat_template_kwargs for one /v1/chat/completions request.

    Legacy request kwargs replace the role's kwargs and typed per-call overrides
    overlay them. Preservation follows the serving host unless the caller sets it,
    independently of whether this generation is allowed to think.
    """
    from src.registry.registry_loader import (
        chat_template_kwargs_for_role,
        chat_template_preservation_for_role,
    )

    role = getattr(request, "role", None) or getattr(role_config, "name", "")
    explicit = request.extra.get("chat_template_kwargs") if getattr(request, "extra", None) else None
    ctk = explicit or chat_template_kwargs_for_role(role)
    override = getattr(request, "chat_template_kwargs", None)
    if isinstance(override, dict) and override:
        ctk = {**(ctk or {}), **override}
    preserve = chat_template_preservation_for_role(role)
    if preserve is None or (ctk and not isinstance(ctk, dict)):
        return ctk

    resolved = dict(ctk or {})
    for source in (override, explicit):
        if not isinstance(source, dict):
            continue
        if "preserve_thinking" in source:
            if "preserve_reasoning" not in source:
                resolved.pop("preserve_reasoning", None)
            return resolved
        if isinstance(source.get("preserve_reasoning"), bool):
            # Use the template's native control too, so this overrides the
            # launch default on templates that only read preserve_thinking.
            resolved["preserve_thinking"] = source["preserve_reasoning"]
            return resolved
    resolved.setdefault("preserve_thinking", preserve)
    return resolved


def _response_text(response: Any) -> str:
    try:
        text = response.text
    except Exception:
        return ""
    return text.strip() if isinstance(text, str) else ""


def _overflow_from_error_response(response: Any) -> ContextOverflowInfo | None:
    """Raise deterministic HTTP rejections, or classify a context overflow.

    Streaming responses have an unread body; read it first (bounded: the server
    sends a small JSON error object, server-context.cpp:4362-4365).
    """
    try:
        status = int(response.status_code)
    except Exception:
        return None
    if status < 400:
        return None
    try:
        response.read()
    except Exception:
        pass
    body = _response_text(response)
    raise_deterministic_rejection(body, status=status)
    return classify_error_body(body, status)


def _context_overflow_result(
    role_config: Any,
    info: ContextOverflowInfo,
    elapsed: float,
    *,
    partial_output: str = "",
) -> InferenceResult:
    """A failed InferenceResult that carries the overflow for the inference layer.

    ``output`` stays empty on purpose: a request the server aborted mid-way has
    its slot cleared (server-context.cpp:3776-3782), so partial text is not an
    answer and must never be returned as one. Its length is kept in the message.
    """
    logger.warning(
        "llama-server context overflow role=%s kind=%s status=%s n_prompt=%s n_ctx=%s "
        "partial_chars=%d: %s",
        getattr(role_config, "name", "?"), info.kind, info.http_status,
        info.n_prompt_tokens, info.n_ctx, len(partial_output), info.message,
    )
    return InferenceResult(
        role=getattr(role_config, "name", ""),
        output="",
        tokens_generated=0,
        generation_speed=0.0,
        elapsed_time=elapsed,
        success=False,
        error_message=f"context overflow ({info.kind}): {info.message}",
        partial=False,
        degraded=True,
        failure_stage="context",
        failure_reason="context_overflow",
        completion_reason="context_overflow",
        prompt_tokens=info.n_prompt_tokens,
        context_overflow=info.to_dict(),
    )


def _server_cfg():
    from src.config import get_config

    return get_config().server


@dataclass
class ServerConfig:
    """Configuration for a llama-server instance."""

    base_url: str = field(default_factory=lambda: _server_cfg().default_url)
    timeout: int = field(default_factory=lambda: _server_cfg().timeout)
    num_slots: int = field(default_factory=lambda: _server_cfg().num_slots)
    connect_timeout: int = field(default_factory=lambda: _server_cfg().connect_timeout)
    retry_count: int = field(default_factory=lambda: _server_cfg().retry_count)
    retry_backoff: float = field(default_factory=lambda: _server_cfg().retry_backoff)
    # 2026-05-23: when True, this backend routes through /v1/chat/completions
    # instead of /completion. Used for models whose GGUF chat_template emits
    # multi-channel output (e.g. gemma-4-26B-A4B-it's <|channel>thought
    # markers) that /completion can't apply server-side. The OpenAI-style
    # endpoint with --jinja handles templating + response parsing properly.
    # See backend.py:_init_caching_backends for env-driven role selection.
    use_chat_completions: bool = False


@dataclass
class CacheStats:
    """Statistics for cache performance."""

    total_requests: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    total_prompt_tokens: int = 0
    cached_prompt_tokens: int = 0

    @property
    def hit_rate(self) -> float:
        """Cache hit rate as a percentage."""
        if self.total_requests == 0:
            return 0.0
        return (self.cache_hits / self.total_requests) * 100

    @property
    def token_savings_rate(self) -> float:
        """Percentage of prompt tokens served from cache."""
        if self.total_prompt_tokens == 0:
            return 0.0
        return (self.cached_prompt_tokens / self.total_prompt_tokens) * 100


class LlamaServerError(Exception):
    """Error communicating with llama-server."""

    pass


def _repair_stream_tool_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Streaming parity with batch: same lossless DSML normalizer."""
    from src.backends.dsml_tool_repair import repair_dsml_tool_calls

    return repair_dsml_tool_calls([c for c in calls if isinstance(c, dict)])


class _NativeCompletionAttempt:
    """Own a dedicated HTTP/1.1 connection and its native task observation."""

    def __init__(self, caller, config: ServerConfig):
        self.caller = caller
        self.config = config
        self.socket = None
        self.closed = threading.Event()
        self.cancelled = threading.Event()
        self.task_id = None
        self.slot_id = None
        self.receipt = None
        self.drained_slot = None

    @contextmanager
    def stream(self, payload, timeout):
        from src.scheduling.kv_preemption import AttemptPreempted

        payload["return_progress"] = True
        payload["timings_per_token"] = True
        try:
            with httpx.Client(
                base_url=self.config.base_url,
                transport=httpx.HTTPTransport(retries=self.config.retry_count),
                headers={"Connection": "close"},
            ) as client:
                with client.stream("POST", "/completion", json=payload, timeout=timeout) as response:
                    network = response.extensions.get("network_stream")
                    if network is not None:
                        self.socket = network.get_extra_info("socket")
                    yield response
        finally:
            self.closed.set()
            if self.cancelled.is_set():
                raise AttemptPreempted("native HTTP completion cancelled")

    def observe(self, data) -> None:
        # Native fork timings bind the slot and task to this SSE response.
        if (
            self.task_id is not None
            or self.caller.output_committed
            or not isinstance(self.socket, socket.socket)
        ):
            return
        if data.get("stop") or not isinstance(timings := data.get("timings"), dict):
            return
        task_id, slot_id = timings.get("id_task"), timings.get("id_slot")
        if type(task_id) is not int or task_id < 0 or type(slot_id) is not int or slot_id < 0:
            return
        if data.get("id_slot", slot_id) != slot_id:
            return

        from src.scheduling.kv_preemption import NativeAttemptCallbacks

        self.task_id, self.slot_id = task_id, slot_id
        save = os.getenv("ORCHESTRATOR_KV_PREEMPTION_SLOT_SAVE") == "1"
        self.caller.register(NativeAttemptCallbacks(
            server_task_id=str(task_id),
            cancel_and_drain=self.cancel_and_drain,
            verify_drain=self.verify_drain,
            slot_id=slot_id,
            save_filename=f"kvu5-{self.caller.request_id}-{task_id}.bin" if save else None,
            save=self.save if save else None,
        ))

    async def save(self, slot_id: int, filename: str) -> None:
        async with asyncio.timeout(0.5), httpx.AsyncClient(
            base_url=self.config.base_url, trust_env=False,
        ) as client:
            async with client.stream(
                "POST", f"/slots/{slot_id}?action=save", json={"filename": filename},
            ) as response:
                response.raise_for_status()

    async def cancel_and_drain(self, command):
        from src.scheduling.kv_preemption import NativeDrainWitness

        if self.receipt is not None and self.receipt.cancel_nonce == command.nonce:
            return self.receipt
        if command.server_task_id != str(self.task_id):
            raise ValueError("cancellation does not match the HTTP task")
        self.cancelled.set()
        # Wake the synchronous reader and let its context close httpcore state.
        with suppress(OSError):
            self.socket.shutdown(socket.SHUT_RDWR)

        async with asyncio.timeout(3), httpx.AsyncClient(
            base_url=self.config.base_url, trust_env=False,
        ) as client:
            while not self.closed.is_set():
                await asyncio.sleep(0.01)
            while True:
                response = await client.get("/slots", headers={"Cache-Control": "no-cache"})
                response.raise_for_status()
                slots = response.json()
                if not isinstance(slots, list):
                    raise ValueError("invalid native slot snapshot")
                for slot in slots:
                    if self._is_drained_slot(slot):
                        self.drained_slot = slot
                        self.receipt = NativeDrainWitness(
                            command.victim.attempt_id, command.victim.server_url,
                            command.server_task_id, command.nonce, "terminal",
                            hashlib.sha256(command.nonce.encode() + response.content).hexdigest(),
                        )
                        return self.receipt
                await asyncio.sleep(0.02)

    def _is_drained_slot(self, slot) -> bool:
        return (
            isinstance(slot, dict)
            and type(slot.get("id")) is int
            and slot["id"] == self.slot_id
            and type(slot.get("id_task")) is int
            and slot["id_task"] == self.task_id
            and slot.get("is_processing") is False
        )

    def verify_drain(self, witness) -> bool:
        return (
            self.cancelled.is_set()
            and self.closed.is_set()
            and self.receipt is witness
            and self._is_drained_slot(self.drained_slot)
        )


class LlamaServerBackend(ModelBackend):
    """Backend using persistent llama-server HTTP API.

    This backend connects to a running llama-server instance and uses its
    HTTP API for inference. Enables KV cache reuse for prefix caching.

    Key features:
    - cache_prompt=True enables automatic prefix caching
    - id_slot parameter enables sticky slot routing for cache hits
    - Slot state management for optimal cache utilization

    Attributes:
        config: Server configuration.
        session: HTTP session with retry logic.
        slots: Current slot information.
        cache_stats: Cache performance statistics.
    """

    def __init__(
        self,
        config: ServerConfig | None = None,
        base_url: str = "http://localhost:8080",
    ):
        """Initialize the llama-server backend.

        Args:
            config: Server configuration. If None, creates default config.
            base_url: Base URL for the server (used if config is None).
        """
        if config is not None:
            self.config = config
        else:
            self.config = ServerConfig(base_url=base_url)

        self._gatesight_port = gatesight_compact.is_specialist_url(self.config.base_url)

        # Create httpx client with connection pooling for ~6x latency reduction
        # Connection pool keeps persistent connections to reduce per-request overhead
        self.client = httpx.Client(
            base_url=self.config.base_url,
            timeout=httpx.Timeout(
                connect=self.config.connect_timeout,
                read=self.config.timeout,
                write=self.config.timeout,
                pool=self.config.timeout,
            ),
            limits=httpx.Limits(
                max_connections=20,  # Total connections in pool
                max_keepalive_connections=10,
                keepalive_expiry=5.0,  # Short expiry as safety net
            ),
            transport=httpx.HTTPTransport(retries=self.config.retry_count),
        )

        # Cache statistics (guarded by lock for concurrent dispatches)
        self.cache_stats = CacheStats()
        self._cache_stats_lock = threading.Lock()

        # Server health
        self._healthy = False
        self._last_health_check = 0.0
        self._thinking_rescue_state = threading.local()

    def load(self, role_config: RoleConfig) -> int:
        """Verify server is running and healthy.

        In server mode, models are pre-loaded. This method validates connectivity.

        Args:
            role_config: Role configuration (used for logging).

        Returns:
            0 (server mode doesn't track PIDs).

        Raises:
            LlamaServerError: If server is not reachable.
        """
        if not self.health_check(0):
            raise LlamaServerError(
                f"Cannot reach llama-server at {self.config.base_url}. "
                "Start the server with: llama-server -m MODEL.gguf --host 0.0.0.0 --port 8080"
            )

        logger.info(f"Connected to llama-server for role {role_config.name}")
        return 0

    def unload(self, pid: int) -> bool:
        """No-op in server mode (model stays loaded).

        Args:
            pid: Ignored in server mode.

        Returns:
            True (always succeeds).
        """
        return True

    def health_check(self, pid: int) -> bool:
        """Check if the llama-server is healthy.

        Args:
            pid: Ignored in server mode.

        Returns:
            True if server is reachable and healthy.
        """
        # Rate limit health checks
        now = time.time()
        if now - self._last_health_check < 1.0 and self._healthy:
            return self._healthy

        try:
            response = self.client.get(
                "/health",
                timeout=self.config.connect_timeout,
            )
            self._healthy = response.status_code == 200
            self._last_health_check = now
            return self._healthy
        except httpx.RequestError:
            self._healthy = False
            return False

    def _refuse_if_parked(self, role_config: Any) -> None:
        """Backstop for callers that bypass the primitives layer: a server whose
        port is parked (GPU lent to AutoKernel, ``src/runtime/gpu_window.py``)
        raises ``RoleParkedError`` before any HTTP call. The ``recorded_call``
        wrapper records it as ``outcome="refused"`` with the ``refusal`` block."""
        from src.runtime import gpu_window

        port = None
        try:
            from urllib.parse import urlparse

            port = urlparse(self.config.base_url).port
        except (TypeError, ValueError, AttributeError):
            port = None
        gpu_window.refuse_if_parked(
            getattr(role_config, "name", None), port, base_url=self.config.base_url, record=False,
        )

    @serving_calls.recorded_call("infer")
    def infer(
        self,
        role_config: RoleConfig,
        request: InferenceRequest,
    ) -> InferenceResult:
        """Run inference via llama-server HTTP API.

        Args:
            role_config: Configuration for the role/model.
            request: Inference request parameters.

        Returns:
            InferenceResult with output and metrics.
        """
        self._refuse_if_parked(role_config)
        start_time = time.time()
        self.cache_stats.total_requests += 1

        # 2026-05-23: when use_chat_completions is set on this backend's
        # ServerConfig, route through /v1/chat/completions (server-side
        # jinja template applied by --jinja flag). Otherwise legacy
        # /completion path.
        # HS-4 P0.1: a structured chat payload (the /v1 client-executed tool
        # mode) can only be expressed on /v1/chat/completions, whatever this
        # backend's default endpoint is.
        # RI-23: thinking-on roles join per request while thinking_roles_chat_lane is on.
        if (
            self.config.use_chat_completions
            or _chat_payload(request) is not None
            or _thinking_chat_lane(role_config, request)
        ):
            return self._with_tool_parse_retry(
                role_config, request,
                lambda req: self._infer_chat_completions(role_config, req, start_time),
            )

        # Build request payload
        payload = self._build_payload(role_config, request)
        if self._gatesight_port:
            gatesight_compact.compact_before_request(
                self.config.base_url, payload.get("id_slot"), self.client
            )

        try:
            http_start = time.perf_counter()
            _batch_timeout, _overall = request_timeout(request, self.config, stream=False)
            _prompt_len = len(request.prompt or "")
            logger.warning(
                "llama POST /completion start role=%s prompt_chars=%d n_predict=%d timeout=%.0f",
                role_config.name, _prompt_len, request.n_tokens, _overall,
            )
            response = self.client.post(
                "/completion",
                json=payload,
                timeout=_batch_timeout,
            )
            http_elapsed_ms = (time.perf_counter() - http_start) * 1000
            logger.warning(
                "llama POST /completion done role=%s elapsed_ms=%.0f status=%d",
                role_config.name, http_elapsed_ms, response.status_code,
            )
            overflow = _overflow_from_error_response(response)
            if overflow is not None:
                return _context_overflow_result(role_config, overflow, time.time() - start_time)
            response.raise_for_status()
            result_data = response.json()
            if isinstance(result_data, dict) and "error" in result_data:
                raise_deterministic_rejection(result_data)

            elapsed = time.time() - start_time

            # Extract metrics
            output = result_data.get("content", "")
            output_tokens_reported = _server_count(result_data.get("tokens_predicted"))
            tokens_generated = output_tokens_reported or 0
            prompt_tokens = _server_count(result_data.get("tokens_evaluated")) or 0
            completion_reason = str(
                result_data.get("stop_type")
                or result_data.get("finish_reason")
                or ("stop" if result_data.get("stop") else "")
            )
            if result_data.get("truncated") is True:
                # server-context.cpp:1929-1936: with context shift disabled the
                # server stops generation when the slot's n_ctx is full and
                # marks the result truncated. Never let that pass as a clean
                # stop — the answer was cut by the context limit.
                logger.warning(
                    "llama /completion truncated by context limit role=%s "
                    "tokens_evaluated=%s tokens_predicted=%s",
                    role_config.name, result_data.get("tokens_evaluated"),
                    result_data.get("tokens_predicted"),
                )
                completion_reason = "context_limit"

            # Extract clean timing data from llama.cpp timings object
            timings = result_data.get("timings") or {}
            serving_calls.note_timings(timings, endpoint="/completion", stream=False)
            serving_calls.note_server_slot(result_data.get("id_slot"))
            prompt_eval_ms = timings.get("prompt_ms", 0.0)
            generation_ms = timings.get("predicted_ms", 0.0)
            predicted_per_second = timings.get("predicted_per_second", 0.0)

            # Cache-hit count: llama.cpp's `timings.cache_n` is the true
            # number of prompt tokens reused from the KV cache (server-task
            # result_timings.cache_n = n_prompt_tokens_cache). The legacy
            # `tokens_cached` response field is the TOTAL tokens held in the
            # slot after the request (slot.prompt.n_tokens()), which is
            # non-zero for essentially every non-empty prompt — counting it
            # as a hit inflated cache_hits on nearly every request (RTE-Prefix
            # measurement defect, fixed 2026-08-13).
            cached_tokens = timings.get("cache_n", 0)

            # Compute server-side overhead (HTTP round-trip minus reported inference)
            inference_ms = prompt_eval_ms + generation_ms
            http_overhead_ms = max(0.0, http_elapsed_ms - inference_ms)

            # Log overhead when significant (> 5s)
            if http_overhead_ms > 5000:
                logger.warning(
                    f"Server overhead: {http_overhead_ms:.0f}ms "
                    f"(HTTP={http_elapsed_ms:.0f}ms, inference={inference_ms:.0f}ms) "
                    f"for {role_config.name}"
                )

            # Update cache stats
            record_cache_stats(
                self.cache_stats, self._cache_stats_lock, prompt_tokens, cached_tokens
            )

            # Use clean predicted_per_second if available, else fall back to elapsed
            speed = (
                predicted_per_second
                if predicted_per_second > 0
                else (tokens_generated / elapsed if elapsed > 0 else 0.0)
            )

            # Log cache performance
            if cached_tokens > 0:
                logger.debug(
                    f"Cache hit: {cached_tokens}/{prompt_tokens} tokens "
                    f"({100 * cached_tokens / prompt_tokens:.1f}%) from cache"
                )

            # Extract speculative decoding acceptance telemetry
            n_drafted, n_accepted, accept_rate = extract_spec_decode_telemetry(
                timings, role_config.name
            )

            # Logit probe: capture first-token probabilities for routing classifier
            from src.features import features
            if features().logit_probe and role_config.name == "frontdoor":
                completion_probs = result_data.get("completion_probabilities", [])
                if completion_probs:
                    _write_logit_probe(
                        prompt=request.prompt or "",
                        first_token_probs=completion_probs[0] if completion_probs else {},
                    )

            empty_generation = _is_empty_long_generation(output, elapsed)
            if empty_generation:
                logger.warning(
                    "Empty llama response after %.1fs for %s "
                    "(tokens=%s completion_reason=%s)",
                    elapsed,
                    role_config.name,
                    tokens_generated,
                    completion_reason or "unknown",
                )

            return InferenceResult(
                role=role_config.name,
                output=output,
                tokens_generated=tokens_generated,
                generation_speed=speed,
                elapsed_time=elapsed,
                success=not empty_generation,
                error_message=(
                    f"Empty generation after {elapsed:.1f}s"
                    if empty_generation else None
                ),
                partial=False,
                degraded=empty_generation,
                failure_stage="generation" if empty_generation else "",
                failure_reason="empty_generation" if empty_generation else "",
                prompt_eval_ms=prompt_eval_ms,
                generation_ms=generation_ms,
                predicted_per_second=predicted_per_second,
                http_overhead_ms=http_overhead_ms,
                n_tokens_drafted=n_drafted,
                n_tokens_accepted=n_accepted,
                acceptance_rate=accept_rate,
                completion_reason=(
                    "empty_generation" if empty_generation else completion_reason
                ),
                completion_probabilities=list(result_data.get("completion_probabilities") or []),
                prompt_tokens=(
                    prompt_n + cache_n
                    if isinstance(timings, dict)
                    and (prompt_n := _server_count(timings.get("prompt_n"))) is not None
                    and (cache_n := _server_count(timings.get("cache_n"))) is not None
                    else None
                ),
                cached_prompt_tokens=_server_count(timings.get("cache_n")),
                timings=dict(timings) if isinstance(timings, dict) else {},
                output_tokens_reported=output_tokens_reported,
                output_tokens_source=(
                    "llama_server:/completion.tokens_predicted"
                    if output_tokens_reported is not None else None
                ),
                stopharm_telemetry=_stopharm_from_body(result_data, role_config.name, "/completion"),
            )

        except httpx.TimeoutException:
            return InferenceResult(
                role=role_config.name,
                output="",
                tokens_generated=0,
                generation_speed=0.0,
                elapsed_time=request.timeout or self.config.timeout,
                success=False,
                error_message=f"Request timed out after {request.timeout}s",
                failure_stage="request",
                failure_reason="timeout",
                completion_reason="timeout",
            )

        except httpx.HTTPStatusError as e:
            # A 4xx/5xx from the backend (e.g. worker_vision:8086 returning
            # HTTP 400 to a misrouted text /completion) is raised by
            # response.raise_for_status(). HTTPStatusError is a SIBLING of
            # RequestError, not a subclass, so without this clause it escaped
            # infer() uncaught and surfaced to the caller as a raw in-band
            # "[ERROR: ...]" answer string that the eval then mis-scored.
            # Convert it to a structured degraded result, matching the
            # /v1/chat/completions path (failure_stage/reason: transport/http_status).
            elapsed = time.time() - start_time
            overflow = _overflow_from_error_response(e.response)
            if overflow is not None:
                return _context_overflow_result(role_config, overflow, elapsed)
            return InferenceResult(
                role=role_config.name,
                output="",
                tokens_generated=0,
                generation_speed=0.0,
                elapsed_time=elapsed,
                success=False,
                error_message=f"llama-server HTTP {e.response.status_code}",
                failure_stage="transport",
                failure_reason="http_status",
                completion_reason="http_error",
            )

        except httpx.RequestError as e:
            elapsed = time.time() - start_time
            return InferenceResult(
                role=role_config.name,
                output="",
                tokens_generated=0,
                generation_speed=0.0,
                elapsed_time=elapsed,
                success=False,
                error_message=f"Server request failed: {e}",
                failure_stage="transport",
                failure_reason="request_error",
                completion_reason="request_error",
            )

    @staticmethod
    def _tool_parse_error_of(body: Any) -> dict[str, Any] | None:
        """The server's tool_call_parse_error object (keyed on error.type, not the status), only
        while ``tool_call_parse_error_retry`` is on; None otherwise so flag-off paths are unchanged.
        ``body`` is a decoded SSE event / JSON object or a raw response text."""
        from src.features import features as _features

        if not getattr(_features(), "tool_call_parse_error_retry", False):
            return None
        from src.backends import tool_parse_retry as _tpr

        if isinstance(body, str):
            return _tpr.parse_error_from_text(body)
        return _tpr.parse_error_from_payload(body)

    def _with_tool_parse_retry(
        self,
        role_config: RoleConfig,
        request: InferenceRequest,
        attempt: Any,
    ) -> InferenceResult:
        """Shared one-retry seam for two default-off flags (at most ONE re-prompt per call).

        ``tool_call_parse_error_retry``: the SERVER failed to parse a tool call: a result whose
        failure_reason is ``tool_call_parse_error`` (error.type, batch body or stream event) or a
        NativeToolParseLoss (current servers). ``tool_call_arg_leak_guard``: a successful result
        whose parsed tool-call args carry tool-call markup (tool_arg_guard). Both off: ``attempt``
        runs once, untouched. The retry appends the trigger's correction as a user turn to the same
        history (never the raw_excerpt). A second failure raises ToolCallParseFailed /
        ToolCallArgLeak (NativeToolParseLoss subclasses: no model fallback; FORMAT category: no
        tier escalation).
        """
        from src.features import features as _features

        _f = _features()
        parse_on = bool(getattr(_f, "tool_call_parse_error_retry", False))
        leak_on = bool(getattr(_f, "tool_call_arg_leak_guard", False))
        from src.backends import tool_leak_salvage as tls

        salvage_on = tls.enabled()
        if not (parse_on or leak_on or salvage_on):
            return attempt(request)

        import dataclasses

        from src.backends import tool_arg_guard as tag
        from src.backends import tool_parse_retry as tpr
        from src.metrics import tool_call_parse_retry as metrics

        def _trigger(res: InferenceResult | None, exc: NativeToolParseLoss | None) -> tuple[str, str] | None:
            """(trigger, detail) with trigger in {parse_error, arg_leak}."""
            if exc is not None:
                if (not parse_on or isinstance(exc, (tpr.ToolCallParseFailed, tag.ToolCallArgLeak))
                        or str(exc) in tpr.NOT_RETRYABLE_LOSS_REASONS):
                    return None
                return ("parse_error", f"native_parser_loss:{exc}")
            if res is None:
                return None
            if parse_on and not res.success and res.failure_reason == tpr.FAILURE_REASON:
                return ("parse_error", res.error_message or "")
            if leak_on and res.success and res.tool_calls:
                leak = tag.find_call_leak(res.tool_calls)
                if leak is not None:
                    return ("arg_leak", f"tool={leak[0]} key={leak[1]} marker={leak[2]}")
            if salvage_on and res is not None:
                lf = tls.classify_result(res, request)
                if lf is not None:
                    tls.record(lf.kind, "detected")
                    return ("tool_leak", f"{lf.kind}:{lf.detail}")
            return None

        def _salvage(res: InferenceResult) -> InferenceResult:
            """Zero-roundtrip: a cleanly parsed leaked/buried call becomes a real tool call."""
            lf = tls.classify_result(res, request)
            if lf is not None and lf.salvageable:
                tls.record(lf.kind, "detected")
                tls.record(lf.kind, "salvaged")
                logger.info("tool-call salvaged kind=%s role=%s", lf.kind, role_config.name)
                return tls.apply_salvage(res, lf)
            return res

        first_exc: NativeToolParseLoss | None = None
        result: InferenceResult | None = None
        try:
            result = attempt(request)
        except NativeToolParseLoss as exc:
            first_exc = exc
        if salvage_on and result is not None:
            result = _salvage(result)
        first = _trigger(result, first_exc)
        if first is None:
            if first_exc is not None:
                raise first_exc
            return result  # type: ignore[return-value]
        logger.warning(
            "tool-call %s role=%s (%s); re-prompting once",
            first[0], role_config.name, first[1][:300],
        )
        correction = (
            tag.CORRECTION if first[0] == "arg_leak"
            else tls.CORRECTION if first[0] == "tool_leak" else tpr.CORRECTION
        )
        chat_payload = _chat_payload(request)
        if chat_payload is not None:
            retry_payload = dict(chat_payload)
            retry_payload["messages"] = [
                *(dict(m) for m in chat_payload.get("messages") or []),
                {"role": "user", "content": correction},
            ]
            retry_request = dataclasses.replace(request, chat_payload=retry_payload)
        else:
            retry_request = dataclasses.replace(
                request, prompt=f"{request.prompt or ''}\n\n{correction}"
            )
        try:
            retried = attempt(retry_request)
            if salvage_on:
                retried = _salvage(retried)
            second = _trigger(retried, None)
            extra = tls.max_retries() - 1 if first[0] == "tool_leak" else 0
            while second is not None and second[0] == "tool_leak" and extra > 0:
                extra -= 1
                retried = attempt(retry_request)
                retried = _salvage(retried)
                second = _trigger(retried, None)
        except NativeToolParseLoss as exc:
            retried, second = None, _trigger(None, exc) or ("parse_error", f"native_parser_loss:{exc}")
        if second is not None:
            if second[0] == "tool_leak":
                tls.record(second[1].split(":", 1)[0], "exhausted")
                raise tpr.ToolCallParseFailed(
                    "tool call leak/silent stop persisted after bounded retry (model format error): "
                    + second[1][:200]
                )
            metrics.record(role_config.name, second[0], "failed", second[1])
            if second[0] == "arg_leak":
                raise tag.ToolCallArgLeak(
                    "tool call arguments still contained tool-call markup after one corrective "
                    "retry (model format error)"
                )
            raise tpr.ToolCallParseFailed(
                "tool call parse error persisted after one corrective retry (model format error)"
            )
        if retried is not None and retried.success:
            if first[0] == "tool_leak":
                tls.record(first[1].split(":", 1)[0], "retried_ok")
            else:
                metrics.record(role_config.name, first[0], "retried_ok", first[1])
        return retried  # type: ignore[return-value]

    def _attempt_thinking_exhausted_rescue(
        self,
        role_config: RoleConfig,
        payload: dict[str, Any],
        reasoning_text: str,
        tokens_generated: int,
        elapsed: float,
        remaining_timeout: float,
        prompt_tokens: int = 0,
        prompt_eval_ms: float = 0.0,
        generation_ms: float = 0.0,
    ) -> InferenceResult | None:
        """Try one thinking-off continuation; any failure preserves the original result."""
        if (
            os.environ.get("ORCHESTRATOR_THINKING_EXHAUSTED_SAME_ROLE_RESCUE", "1") == "0"
            or not reasoning_text.strip()
            or getattr(self._thinking_rescue_state, "active", False)
            or any(key in payload for key in ("grammar", "json_schema", "response_format"))
        ):
            return None
        rescue_start = time.perf_counter()
        self._thinking_rescue_state.active = True
        try:
            if remaining_timeout <= 0:
                raise TimeoutError("No request time remaining for continuation")
            # Build from scratch: no inherited budgets, tools, or streaming options.
            rescue_payload = {
                "messages": [
                    *(dict(message) for message in payload.get("messages", [])),
                    {"role": "assistant", "content": reasoning_text[-3000:]},
                    {
                        "role": "user",
                        "content": (
                            "Reasoning complete. Based on your analysis above, output ONLY "
                            "the final answer (or complete corrected code if requested). No preamble."
                        ),
                    },
                ],
                "chat_template_kwargs": {"enable_thinking": False},
                "max_tokens": min(2048, max(512, int(payload.get("max_tokens") or 1024) // 2)),
                "stream": False,
                "temperature": 0.0,
            }
            if "model" in payload:
                rescue_payload["model"] = payload["model"]
            # Direct HTTP deliberately avoids re-entering either inference path.
            response = self.client.post(
                "/v1/chat/completions",
                json=rescue_payload,
                timeout=min(60.0, remaining_timeout),
            )
            response.raise_for_status()
            data = response.json()
            rescued_text = (data["choices"][0]["message"].get("content") or "").strip()
            if not rescued_text:
                raise ValueError("Continuation returned empty content")
            usage = data.get("usage") or {}
            rescued_tokens = _server_count(usage.get("completion_tokens")) or 0
            total_tokens = tokens_generated + rescued_tokens
            total_elapsed = elapsed + time.perf_counter() - rescue_start
            rescued_timings = data.get("timings") or {}
            rescued_prompt_tokens = _server_count(usage.get("prompt_tokens")) or 0
            total_prompt_ms = prompt_eval_ms + float(rescued_timings.get("prompt_ms") or 0.0)
            total_gen_ms = generation_ms + float(rescued_timings.get("predicted_ms") or 0.0)
            total_prompt_tokens = (prompt_tokens or 0) + rescued_prompt_tokens
            result = InferenceResult(
                role=role_config.name,
                output=rescued_text,
                tokens_generated=total_tokens,
                generation_speed=total_tokens / total_elapsed if total_elapsed > 0 else 0.0,
                elapsed_time=total_elapsed,
                success=True,
                degraded=False,
                failure_stage="",
                failure_reason="",
                completion_reason=data["choices"][0].get("finish_reason") or "stop",
                reasoning_content=reasoning_text,
                prompt_eval_ms=total_prompt_ms,
                generation_ms=total_gen_ms,
                predicted_per_second=(
                    total_tokens / (total_gen_ms / 1000.0) if total_gen_ms > 0
                    else (total_tokens / total_elapsed if total_elapsed > 0 else 0.0)
                ),
                prompt_tokens=total_prompt_tokens or None,
                output_tokens_reported=total_tokens if total_tokens > 0 else None,
                output_tokens_source=(
                    "llama_server:/v1/chat/completions.usage.completion_tokens"
                    if total_tokens > 0 else None
                ),
            )
            logger.info(
                "Thinking-exhausted same-role rescue succeeded for %s (rescued_chars=%d, total_tokens=%d)",
                role_config.name, len(rescued_text), total_tokens,
            )
            return result
        except Exception as exc:
            logger.warning("Thinking-exhausted same-role rescue failed for %s: %s", role_config.name, exc)
            return None
        finally:
            self._thinking_rescue_state.active = False

    def _infer_chat_completions(
        self,
        role_config: RoleConfig,
        request: InferenceRequest,
        start_time: float,
    ) -> InferenceResult:
        """Run inference via the OpenAI-compatible /v1/chat/completions endpoint.

        Used for models whose chat template needs server-side jinja
        application (gemma-4-26B-A4B-it's multi-channel format, etc.).
        Builds a single-user-turn messages list from request.prompt and
        lets llama-server's --jinja flag handle templating + response
        parsing.

        Caller's prompt is treated as PLAIN user content — if the caller
        pre-templated, the inner-template markers will appear as literal
        user content and likely confuse the model. The chat.py path
        knows to skip pre-templating when this backend mode is in use
        (see _per_region_locks_enabled + chat_completion_roles env).
        """
        payload, user_content, chat_payload = build_chat_payload(
            role_config,
            request,
            base_url=self.config.base_url,
            stream=False,
            apply_sampling=self._apply_deterministic_sampling,
            apply_schema=self._apply_schema_constraint,
            chat_payload_fn=_chat_payload,
            cache_prompt_fn=lambda req: _cache_prompt(req, role_config),
            apply_pinned_slot_fn=_apply_pinned_slot,
            chat_template_kwargs_fn=_chat_template_kwargs,
        )
        _apply_chat_reasoning(payload)
        if self._gatesight_port:
            gatesight_compact.compact_before_request(
                self.config.base_url, payload.get("id_slot"), self.client
            )
        from src.features import features

        if chat_payload is None and features().stable_head_system_message:
            from src.backends.prompt_layout import split_stable_head_messages

            payload["messages"] = split_stable_head_messages(user_content)

        try:
            http_start = time.perf_counter()
            _batch_timeout, _overall = request_timeout(request, self.config, stream=False)
            logger.warning(
                "llama POST /v1/chat/completions start role=%s prompt_chars=%d max_tokens=%d timeout=%.0f",
                role_config.name, len(user_content), payload["max_tokens"], _overall,
            )
            response = self.client.post(
                "/v1/chat/completions",
                json=payload,
                timeout=_batch_timeout,
            )
            http_elapsed_ms = (time.perf_counter() - http_start) * 1000
            logger.warning(
                "llama POST /v1/chat/completions done role=%s elapsed_ms=%.0f status=%d",
                role_config.name, http_elapsed_ms, response.status_code,
            )
            overflow = _overflow_from_error_response(response)
            if overflow is not None:
                return _context_overflow_result(role_config, overflow, time.time() - start_time)
            response.raise_for_status()
            data = response.json()
            if isinstance(data, dict) and "error" in data:
                raise_deterministic_rejection(data)
            verbose = data.pop("__verbose", None)
            raw_generation = verbose.get("content") if isinstance(verbose, dict) else None
            del verbose

            elapsed = time.time() - start_time

            choices = data.get("choices", [])
            output = ""
            completion_reason = "stop"
            reported_finish_reason = None
            chat_logprob_rows: list[dict[str, Any]] = []
            tool_calls: list[dict[str, Any]] = []
            reasoning_content: str | None = None
            if choices:
                msg = choices[0].get("message", {})
                output = msg.get("content", "") or ""
                # RI-23: llama-server's reasoning parser splits thinking out of content.
                _rc = msg.get("reasoning_content")
                if isinstance(_rc, str) and _rc:
                    reasoning_content = _rc
                raw_tool_calls = msg.get("tool_calls") if chat_payload is not None else None
                if isinstance(raw_tool_calls, list):
                    tool_calls = [tc for tc in raw_tool_calls if isinstance(tc, dict)]
                    from src.backends.dsml_tool_repair import repair_dsml_tool_calls

                    tool_calls = repair_dsml_tool_calls(tool_calls)
                reported_finish_reason = choices[0].get("finish_reason")
                completion_reason = str(reported_finish_reason or "stop")
                # OpenAI-shape logprobs.content rows carry a top-level
                # "logprob" per token — the confidence extractor
                # (_completion_probabilities_confidence) consumes them as-is.
                _lp = choices[0].get("logprobs")
                if isinstance(_lp, dict) and isinstance(_lp.get("content"), list):
                    chat_logprob_rows = [
                        row for row in _lp["content"] if isinstance(row, dict)
                    ]

            raw_usage = data.get("usage")
            usage = raw_usage if isinstance(raw_usage, dict) else {}
            prompt_tokens = _server_count(usage.get("prompt_tokens"))
            tokens_generated = _server_count(usage.get("completion_tokens")) or 0
            output_tokens_reported = _server_count(usage.get("completion_tokens"))
            # KV-reuse count: usage.prompt_tokens_details.cached_tokens (the
            # server's n_prompt_tokens_cache), else timings.cache_n — the same
            # quantity on both fields; None when the server reported neither.
            _details = usage.get("prompt_tokens_details")
            _cached_raw = _details.get("cached_tokens") if isinstance(_details, dict) else None
            if _cached_raw is None:
                _cached_raw = (data.get("timings") or {}).get("cache_n")
            cached_prompt_tokens = _server_count(_cached_raw)
            if length_stop_is_context_limit(completion_reason, tokens_generated, payload["max_tokens"]):
                logger.warning(
                    "chat_completions truncated by context limit role=%s prompt=%s completion=%d max_tokens=%s",
                    role_config.name, prompt_tokens, tokens_generated, payload["max_tokens"],
                )
                completion_reason = "context_limit"

            if chat_payload is not None and chat_payload.get("tools"):
                from src.structured_output import parse_events

                reason = (detect_loss(raw_generation, output, tool_calls,
                                      completion_reason)
                          if isinstance(raw_generation, str) else None)
                # Missing raw output does not prove loss. Preserve compatible servers'
                # existing behavior and distinguish this diagnostic in classification.
                unknown = not isinstance(raw_generation, str)
                if reason or unknown:
                    with parse_events.generation_context(
                        finish_reason=completion_reason if reported_finish_reason else "unknown",
                        n_tokens=output_tokens_reported,
                        max_tokens=int(payload["max_tokens"]),
                        call_site="llama_chat_completions",
                    ):
                        parse_events.record_parse_event(
                            "native_tool_call", "llama_chat_completions",
                            "failed" if reason else "provenance_unknown",
                            reason=reason or "raw_output_unavailable",
                        )
                if reason:
                    raise NativeToolParseLoss(reason)

            # llama-server's OpenAI shim doesn't always emit timings; estimate
            timings = data.get("timings", {}) or {}
            serving_calls.note_timings(timings, endpoint="/v1/chat/completions", stream=False)
            serving_calls.note_usage(usage)
            prompt_eval_ms = float(timings.get("prompt_ms", 0.0))
            generation_ms = float(timings.get("predicted_ms", 0.0))
            predicted_per_second = float(timings.get("predicted_per_second", 0.0))
            inference_ms = prompt_eval_ms + generation_ms
            http_overhead_ms = max(0.0, http_elapsed_ms - inference_ms)

            if prompt_tokens is not None:
                self.cache_stats.total_prompt_tokens += prompt_tokens
            speed = (
                predicted_per_second if predicted_per_second > 0
                else (tokens_generated / elapsed if elapsed > 0 else 0.0)
            )

            # A tool-call-only turn legitimately has empty content.
            empty_generation = not tool_calls and _is_empty_long_generation(output, elapsed)
            from src.backends.repl_thinking_budget import is_thinking_exhausted

            thinking_exhausted = is_thinking_exhausted(
                output, reasoning_content, completion_reason, tool_calls
            )
            reasoning_only = not thinking_exhausted and _is_reasoning_only(
                output, reasoning_content, tool_calls, completion_reason
            )
            if thinking_exhausted or reasoning_only:
                rescued = self._attempt_thinking_exhausted_rescue(
                    role_config, payload, reasoning_content or "", tokens_generated,
                    elapsed, _overall - (time.time() - start_time),
                    prompt_tokens or 0, prompt_eval_ms, generation_ms,
                )
                if rescued is not None:
                    return rescued
                empty_generation = False  # distinct, more specific failure
                logger.warning(
                    "%s for %s (tokens=%s completion_reason=%s): empty content, reasoning present",
                    "Thinking exhausted the cap" if thinking_exhausted
                    else "Reasoning-only response (cap not hit)",
                    role_config.name, tokens_generated, completion_reason or "unknown",
                )
            if empty_generation:
                logger.warning(
                    "Empty chat_completions response after %.1fs for %s "
                    "(tokens=%s completion_reason=%s)",
                    elapsed,
                    role_config.name,
                    tokens_generated,
                    completion_reason or "unknown",
                )

            return InferenceResult(
                role=role_config.name,
                output=output,
                tokens_generated=tokens_generated,
                generation_speed=speed,
                elapsed_time=elapsed,
                success=not (empty_generation or thinking_exhausted or reasoning_only),
                error_message=(
                    f"Empty generation after {elapsed:.1f}s"
                    if empty_generation else (
                        "Thinking exhausted the token cap before any answer"
                        if (thinking_exhausted or reasoning_only) else None
                    )
                ),
                partial=False,
                degraded=empty_generation or thinking_exhausted or reasoning_only,
                failure_stage=(
                    "generation" if (empty_generation or thinking_exhausted or reasoning_only)
                    else ""
                ),
                failure_reason=(
                    "empty_generation" if empty_generation
                    else ("thinking_exhausted" if thinking_exhausted
                          else ("reasoning_only" if reasoning_only else ""))
                ),
                prompt_eval_ms=prompt_eval_ms,
                generation_ms=generation_ms,
                predicted_per_second=predicted_per_second,
                http_overhead_ms=http_overhead_ms,
                completion_reason=(
                    "empty_generation" if empty_generation else completion_reason
                ),
                completion_probabilities=chat_logprob_rows,
                tool_calls=tool_calls,
                prompt_tokens=int(prompt_tokens) if prompt_tokens else None,
                cached_prompt_tokens=cached_prompt_tokens,
                reasoning_content=reasoning_content,
                timings=dict(timings) if isinstance(timings, dict) and timings else None,
                output_tokens_reported=output_tokens_reported,
                output_tokens_source=(
                    "llama_server:/v1/chat/completions.usage.completion_tokens"
                    if output_tokens_reported is not None else None
                ),
                stopharm_telemetry=_stopharm_from_body(
                    data, role_config.name, "/v1/chat/completions"
                ),
            )
        except (NativeToolParseLoss, GrammarRejection, ReasoningEffortRejection):
            raise
        except httpx.HTTPStatusError as e:
            elapsed = time.time() - start_time
            overflow = _overflow_from_error_response(e.response)
            if overflow is not None:
                return _context_overflow_result(role_config, overflow, elapsed)
            _parse_err = self._tool_parse_error_of(_response_text(e.response))
            if _parse_err is not None:
                from src.backends import tool_parse_retry as _tpr

                return InferenceResult(
                    role=role_config.name, output="", tokens_generated=0,
                    generation_speed=0.0, elapsed_time=elapsed, success=False,
                    error_message=f"chat_completions HTTP {e.response.status_code}: {_tpr.describe(_parse_err)}",
                    failure_stage="generation", failure_reason=_tpr.FAILURE_REASON,
                    completion_reason="http_error",
                )
            return http_status_failure(
                role_config.name, "chat_completions", e.response, elapsed, _response_text
            )
        except Exception as e:
            elapsed = time.time() - start_time
            if not _is_transport_error(e):
                return _client_parse_failure(role_config, "chat_completions", e, elapsed)
            return InferenceResult(
                role=role_config.name, output="", tokens_generated=0,
                generation_speed=0.0, elapsed_time=elapsed, success=False,
                error_message=f"chat_completions failed: {e}",
                failure_stage="transport", failure_reason="request_error",
                completion_reason="request_error",
            )

    @serving_calls.recorded_call("infer_stream_text")
    def infer_stream_text(
        self,
        role_config: RoleConfig,
        request: InferenceRequest,
        on_chunk: Any | None = None,
        *,
        stopharm_hook: StopHarmStreamHook | None = None,
    ) -> InferenceResult:
        """Stream inference and return text result (with optional per-chunk callback).

        Like ``infer()`` but uses SSE streaming so that an ``on_chunk``
        callback can observe tokens as they arrive (e.g. for the
        inference tap).  The return value is identical to ``infer()``.

        Args:
            role_config: Configuration for the role/model.
            request: Inference request parameters.
            on_chunk: Optional callback ``(str) -> None`` called for each
                text chunk received from the server.
            stopharm_hook: Optional certified interceptor for tool-free chat reasoning.

        Returns:
            InferenceResult with output and metrics (same shape as batch).
        """
        import json as _json

        self._refuse_if_parked(role_config)

        # Tool-enabled calls need the complete raw response for loss detection.
        chat_payload = _chat_payload(request)
        if stopharm_hook is not None and not stopharm_hook.active:
            stopharm_hook = None
        if chat_payload is not None and (
            chat_payload.get("tools") or (on_chunk is None and stopharm_hook is None)
        ):
            # The final streaming response has no raw generated content; defer
            # tool-enabled text until the batch parser-loss check has passed.
            result = self.infer(role_config, request)
            if on_chunk is not None and result.success and result.output:
                on_chunk(result.output)
            return result

        start_time = time.time()
        self.cache_stats.total_requests += 1

        # 2026-05-23: chat-completions streaming path. The orchestrator's
        # inference tap consumes per-token text chunks via on_chunk; the
        # OpenAI streaming format emits the same kind of incremental
        # content deltas, so we can route through /v1/chat/completions
        # without changing the on_chunk contract.
        if (_chat_payload(request) is not None or self.config.use_chat_completions
                or _thinking_chat_lane(role_config, request)):
            return self._with_tool_parse_retry(
                role_config, request,
                lambda req: self._infer_stream_text_chat_completions(
                    role_config, req, on_chunk, start_time, stopharm_hook=stopharm_hook,
                ),
            )

        payload = self._build_payload(role_config, request)
        if self._gatesight_port:
            gatesight_compact.compact_before_request(
                self.config.base_url, payload.get("id_slot"), self.client
            )
        payload["stream"] = True

        # The inference caller binds this context only when preemption is enabled.
        # CachingBackend may copy the request and discard dynamic bind attributes.
        native_attempt = None
        caller = _kv_caller.get()
        if (
            caller is not None
            and caller.ticket is not None
            and caller.attempt is None
            and not caller.output_committed
            and isinstance(payload["prompt"], str)
            and caller.server_url.rstrip("/") == self.config.base_url.rstrip("/")
        ):
            native_attempt = _NativeCompletionAttempt(caller, self.config)

        try:
            http_start = time.perf_counter()

            _stream_timeout, _overall_timeout = request_timeout(request, self.config, stream=True)
            _read_timeout = _overall_timeout
            chunks: list[str] = []  # outside with-block so ReadTimeout handler can access
            _prompt_len = len(request.prompt or "")
            logger.info(
                "llama STREAM /completion start role=%s prompt_chars=%d n_predict=%d timeout=%.0f id_slot=%s",
                role_config.name, _prompt_len, request.n_tokens, _overall_timeout,
                payload.get("id_slot", "NONE"),
            )

            if native_attempt is None:
                stream = self.client.stream(
                    "POST", "/completion", json=payload, timeout=_stream_timeout,
                )
            else:
                stream = native_attempt.stream(payload, _stream_timeout)
            with stream as response:
                # The FIRST error of a stream is sent as a plain (non-SSE)
                # error response with its own status (server-context.cpp:4506-4519).
                overflow = _overflow_from_error_response(response)
                if overflow is not None:
                    return _context_overflow_result(role_config, overflow, time.time() - start_time)
                response.raise_for_status()

                timings: dict[str, Any] = {}
                tokens_generated = 0
                output_tokens_reported: int | None = None
                prompt_tokens = 0
                cached_tokens = 0
                first_token_ms = 0.0
                stream_chunks = 0
                completion_reason = ""
                stopharm_tracker = None

                for line in response.iter_lines():
                    if not line:
                        continue
                    line_str = line if isinstance(line, str) else line.decode("utf-8")
                    if not line_str.startswith("data: "):
                        continue

                    try:
                        data = _json.loads(line_str[6:])
                    except _json.JSONDecodeError:
                        continue

                    if isinstance(data, dict) and "error" in data:
                        # A LATER error arrives in-band as `data: {"error": ...}`
                        # (server-context.cpp:4540-4550) — e.g. every in-flight
                        # request when a unified KV pool runs dry. Ignoring it
                        # used to return the partial text (or "") as a success.
                        raise_deterministic_rejection(data)
                        overflow = classify_error_payload(data)
                        if overflow is not None:
                            return _context_overflow_result(
                                role_config, overflow, time.time() - start_time,
                                partial_output="".join(chunks),
                            )
                        return in_band_stream_error_result(
                            role_config.name, "llama-server", data.get("error"), time.time() - start_time
                        )

                    if native_attempt is not None:
                        native_attempt.observe(data)
                    if "stop_harm_prob" in data:
                        if stopharm_tracker is None:
                            from src.routing.stopharm_control import StopHarmStreamTracker

                            stopharm_tracker = StopHarmStreamTracker()
                        stopharm_tracker.observe_event(data)
                    content = data.get("content", "")
                    if content:
                        if (
                            native_attempt is not None
                            and not native_attempt.caller.output_committed
                        ):
                            native_attempt.caller.commit()
                        if first_token_ms <= 0.0:
                            first_token_ms = (time.perf_counter() - http_start) * 1000
                        stream_chunks += 1
                        chunks.append(content)
                    early_stopped = False
                    if content and on_chunk is not None:
                        try:
                            on_chunk(content)
                        except StopIteration:
                            early_stopped = True
                    if early_stopped:
                        # Each SSE delta is >=1 real server-delivered token event; a
                        # lower bound (NOT reported usage: output_tokens_reported stays None).
                        tokens_generated = stream_chunks
                        _es_elapsed = (time.perf_counter() - http_start) * 1000
                        timings = {
                            "predicted_ms": _es_elapsed,
                            "predicted_per_second": (
                                tokens_generated / (_es_elapsed / 1000)
                                if _es_elapsed > 0
                                else 0.0
                            ),
                        }
                        break

                    if data.get("stop", False):
                        timings = data.get("timings") or {}
                        serving_calls.note_server_slot(data.get("id_slot"))
                        output_tokens_reported = _server_count(
                            data.get("tokens_predicted")
                        )
                        tokens_generated = output_tokens_reported or 0
                        prompt_tokens = _server_count(data.get("tokens_evaluated")) or 0
                        # cache_n = true KV-reuse hit count (see non-streaming
                        # path for the tokens_cached-vs-cache_n defect history).
                        cached_tokens = timings.get("cache_n", 0)
                        completion_reason = str(
                            data.get("stop_type")
                            or data.get("finish_reason")
                            or "stop"
                        )
                        if data.get("truncated") is True:
                            logger.warning(
                                "llama STREAM /completion truncated by context limit role=%s "
                                "tokens_evaluated=%s tokens_predicted=%s",
                                role_config.name, prompt_tokens, tokens_generated,
                            )
                            completion_reason = "context_limit"
                        break

            if native_attempt is not None and not native_attempt.caller.output_committed:
                native_attempt.caller.commit()
            http_elapsed_ms = (time.perf_counter() - http_start) * 1000
            elapsed = time.time() - start_time

            serving_calls.note_timings(timings, endpoint="/completion", stream=True)
            prompt_eval_ms = timings.get("prompt_ms", 0.0)
            generation_ms = timings.get("predicted_ms", 0.0)
            predicted_per_second = timings.get("predicted_per_second", 0.0)

            # Missing timing durations may use observed HTTP wall time. Token
            # usage stays server-reported: chunks cannot replace exact zero.
            if stream_chunks > 0:
                if generation_ms == 0.0:
                    generation_ms = http_elapsed_ms
                if predicted_per_second == 0.0 and generation_ms > 0.0:
                    predicted_per_second = tokens_generated / (generation_ms / 1000.0)

            inference_ms = prompt_eval_ms + generation_ms
            http_overhead_ms = max(0.0, http_elapsed_ms - inference_ms)

            # Update cache stats
            record_cache_stats(
                self.cache_stats, self._cache_stats_lock, prompt_tokens, cached_tokens
            )

            speed = (
                predicted_per_second
                if predicted_per_second > 0
                else (tokens_generated / elapsed if elapsed > 0 else 0.0)
            )

            # Extract speculative decoding acceptance telemetry (streaming)
            n_drafted, n_accepted, accept_rate = extract_spec_decode_telemetry(
                timings, role_config.name
            )

            output = "".join(chunks)
            empty_generation = _is_empty_long_generation(output, elapsed)
            if empty_generation:
                logger.warning(
                    "Empty llama stream after %.1fs for %s "
                    "(tokens=%s completion_reason=%s)",
                    elapsed,
                    role_config.name,
                    tokens_generated,
                    completion_reason or "unknown",
                )

            return InferenceResult(
                role=role_config.name,
                output=output,
                tokens_generated=tokens_generated,
                generation_speed=speed,
                elapsed_time=elapsed,
                success=not empty_generation,
                error_message=(
                    f"Empty generation after {elapsed:.1f}s"
                    if empty_generation else None
                ),
                partial=False,
                degraded=empty_generation,
                failure_stage="generation" if empty_generation else "",
                failure_reason="empty_generation" if empty_generation else "",
                prompt_eval_ms=prompt_eval_ms,
                generation_ms=generation_ms,
                predicted_per_second=predicted_per_second,
                http_overhead_ms=http_overhead_ms,
                n_tokens_drafted=n_drafted,
                n_tokens_accepted=n_accepted,
                acceptance_rate=accept_rate,
                first_token_ms=first_token_ms,
                stream_chunks=stream_chunks,
                completion_reason=(
                    "empty_generation" if empty_generation else completion_reason
                ),
                prompt_tokens=(
                    prompt_n + cache_n
                    if isinstance(timings, dict)
                    and (prompt_n := _server_count(timings.get("prompt_n"))) is not None
                    and (cache_n := _server_count(timings.get("cache_n"))) is not None
                    else None
                ),
                cached_prompt_tokens=_server_count(timings.get("cache_n")),
                timings=dict(timings) if isinstance(timings, dict) else {},
                output_tokens_reported=output_tokens_reported,
                output_tokens_source=(
                    "llama_server:/completion.stream.tokens_predicted"
                    if output_tokens_reported is not None else None
                ),
                stopharm_telemetry=_stopharm_finish(
                    stopharm_tracker, role_config.name, "/completion"
                ),
            )

        except httpx.HTTPStatusError as e:
            elapsed = time.time() - start_time
            return http_status_failure(
                role_config.name, "llama-server", e.response, elapsed, _response_text
            )

        except httpx.ReadTimeout:
            return stream_read_timeout_result(
                role_config.name,
                chunks,
                time.time() - start_time,
                _read_timeout,
                log_prefix="Stream",
            )

        except httpx.TimeoutException:
            return InferenceResult(
                role=role_config.name,
                output="",
                tokens_generated=0,
                generation_speed=0.0,
                elapsed_time=request.timeout or self.config.timeout,
                success=False,
                error_message=f"Request timed out after {request.timeout}s",
                failure_stage="request",
                failure_reason="timeout",
                completion_reason="timeout",
            )

        except httpx.RequestError as e:
            elapsed = time.time() - start_time
            return InferenceResult(
                role=role_config.name,
                output="",
                tokens_generated=0,
                generation_speed=0.0,
                elapsed_time=elapsed,
                success=False,
                error_message=f"Server request failed: {e}",
                failure_stage="transport",
                failure_reason="request_error",
                completion_reason="request_error",
            )

    def _apply_deterministic_sampling(
        self,
        payload: dict[str, Any],
        role_config: RoleConfig,
        request: InferenceRequest,
    ) -> None:
        """Pin sampling identically across /completion and /v1/chat/completions.

        Temperature precedence: explicit request override -> role acceleration
        override -> role generation_defaults (the registry's per-role intent,
        e.g. 0.1-0.3) -> greedy fallback. A fixed seed makes decode
        reproducible for a given (prompt, params); callers may override via
        request.seed. top_k/top_p/repeat_penalty are pinned to identical values
        on both endpoints unless the request explicitly overrides top_k/top_p.
        """
        from src.llm_primitives.phase_sampler import (
            apply_reasoning_budget_payload,
            role_reasoning_budget,
        )

        budget = role_reasoning_budget(str(role_config.name))
        if os.environ.get("ORCHESTRATOR_QWEN4_REASONING_BUDGET") == "1":
            # Preserve explicit budgets from structured payloads and request fields.
            for source in (getattr(request, "chat_payload", None), getattr(request, "extra", None)):
                if isinstance(source, dict):
                    for key in ("reasoning_budget", "reasoning_budget_tokens", "thinking_budget_tokens"):
                        if source.get(key) is not None:
                            payload.setdefault(key, source[key])
            for key in ("reasoning_budget", "reasoning_budget_tokens", "thinking_budget_tokens"):
                value = getattr(request, key, None)
                if value is not None:
                    payload.setdefault(key, value)
            explicit = getattr(request, "thinking_budget", None)
            payload.update(
                apply_reasoning_budget_payload(payload, explicit if explicit is not None else budget)
            )

        sampler = resolve_sampler_params(role_config, request)
        if sampler["temperature"] is not None:
            payload["temperature"] = sampler["temperature"]
        payload["top_k"] = sampler["top_k"]
        payload["top_p"] = sampler["top_p"]
        payload["repeat_penalty"] = sampler["repeat_penalty"]
        if sampler["min_p"] is not None:
            payload["min_p"] = sampler["min_p"]
        if sampler["presence_penalty"] is not None:
            payload["presence_penalty"] = sampler["presence_penalty"]
        seed = getattr(request, "seed", None)
        payload["seed"] = seed if isinstance(seed, int) else _DETERMINISTIC_SAMPLING_SEED

    def _apply_schema_constraint(
        self,
        payload: dict[str, Any],
        request: InferenceRequest,
    ) -> None:
        """Forward json_schema/grammar onto the /v1/chat/completions wire (TD-21.0).

        Before this method existed, ``_infer_chat_completions`` and
        ``_infer_stream_text_chat_completions`` built their payloads with no
        schema field at all, so every /v1-lane role (frontdoor, worker*,
        toolrunner, architect_critic) silently ignored a caller's
        ``json_schema``/``grammar`` even though ``_build_payload`` (the native
        /completion lane, below) has forwarded both since HS-4. Confirmed
        against the frozen production tree
        (tools/server/server-common.cpp:939-953,1146-1154 +
        tools/server/server-schema.cpp:258-288): llama-server's OAI-compat
        chat endpoint accepts a JSON-schema constraint only via the OpenAI
        ``response_format`` envelope (a raw top-level ``json_schema`` key is
        also read, but is redundant with response_format and not needed
        here); a raw top-level ``grammar`` string is copied through
        unchanged to the same GBNF-constrained sampling path used by
        /completion.

        Mirrors ``_build_payload``: json_schema and grammar are forwarded
        independently, with no client-side precedence logic — if a caller
        sets both, both land on the wire and the server decides. Two
        relevant server behaviors observed in the frozen tree: (1) if a
        request carries a raw top-level ``json_schema`` key *and* a raw
        top-level ``grammar`` key, ``oaicompat_chat_params_parse`` throws
        "Cannot use both json_schema and grammar" (server-common.cpp:935-937)
        — not triggered here since we always wrap json_schema in
        response_format, never as a raw top-level key; (2) with
        ``response_format`` + ``grammar`` both present, that specific guard
        does not fire, and downstream chat-format handlers resolve the two
        inconsistently across model families (some let the schema-derived
        grammar win, e.g. common/chat.cpp:2844-2847; others pass the raw
        grammar straight through regardless of schema, e.g.
        common/chat.cpp:2667) — precedence in that dual-set case is
        model-format-dependent on the server side, not something this
        client layer can normalize.
        """
        if request.json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": sanitize_json_schema_for_llama_gbnf(request.json_schema)},
            }
        if request.grammar:
            reject_unsafe_grammar(request.grammar)
            payload["grammar"] = request.grammar

    def _build_payload(
        self,
        role_config: RoleConfig,
        request: InferenceRequest,
    ) -> dict[str, Any]:
        """Build the JSON payload for the completion endpoint.

        Args:
            role_config: Role configuration with acceleration settings.
            request: Inference request parameters.

        Returns:
            Dictionary payload for POST request.
        """
        # Honor per-request cache_prompt override; default to True
        payload: dict[str, Any] = {
            "prompt": request.prompt or "",
            "n_predict": request.n_tokens,
            "cache_prompt": _cache_prompt(request, role_config),
        }

        # Deterministic sampling (temperature honors generation_defaults; pinned
        # top_k/top_p/repeat_penalty + fixed seed, shared with the chat path).
        self._apply_deterministic_sampling(payload, role_config, request)

        # Forward stop sequences to llama-server
        stop_seqs = getattr(request, "stop_sequences", None)
        if stop_seqs:
            payload["stop"] = stop_seqs

        # Grammar-constrained generation (llama-server native support)
        if request.json_schema:
            payload["json_schema"] = sanitize_json_schema_for_llama_gbnf(request.json_schema)
        if request.grammar:
            reject_unsafe_grammar(request.grammar)
            payload["grammar"] = request.grammar

        if request.n_probs is not None and int(request.n_probs) > 0:
            payload["n_probs"] = min(128, int(request.n_probs))
            # TD-1d.2: see the matching comment in _infer_chat_completions —
            # same server-side field, same pre- vs post-grammar-mask tradeoff,
            # on the /completion lane.
            if getattr(request, "post_sampling_probs", False):
                payload["post_sampling_probs"] = True

        # Prefix cache slot routing (id_slot=-1 means auto-assign)
        if request.slot_id is not None:
            payload["id_slot"] = request.slot_id

        # Logit probe: request top-k token probabilities for routing classifier
        from src.features import features
        if "n_probs" not in payload and features().logit_probe and role_config.name == "frontdoor":
            payload["n_probs"] = 64
        # RTG-ASK-TELEMETRY: request top-k token probabilities on non-architect roles when flag is ON.
        if (
            "n_probs" not in payload
            and features().rtg_ask_telemetry
            and not str(role_config.name).startswith("architect")
        ):
            from src.orchestration.ask_telemetry import ask_telemetry_n_probs

            _ask_n_probs = ask_telemetry_n_probs()
            if _ask_n_probs > 0:
                payload["n_probs"] = _ask_n_probs

        # Q38-T10: per-request speculation cap; no-op unless set (request field or context).
        spec_policy.apply_to_payload(payload, getattr(request, "speculative_n_max", None))
        # UFH-CDOPD: per-request LoRA mode (0.0|1.0) only for LoRA backends (:8070); else no-op.
        from src.ufh_controls import apply_lora_to_payload

        apply_lora_to_payload(payload, self.config.base_url)
        from src.routing.stopharm_control import apply_stopharm_to_payload

        apply_stopharm_to_payload(payload, request)

        return payload

    def get_cache_stats(self) -> CacheStats:
        """Get cache performance statistics.

        Returns:
            CacheStats with hit rates and token savings.
        """
        return self.cache_stats

    def _infer_stream_text_chat_completions(
        self,
        role_config: RoleConfig,
        request: InferenceRequest,
        on_chunk,
        start_time: float,
        *,
        stopharm_hook: StopHarmStreamHook | None = None,
    ) -> InferenceResult:
        """Streaming variant of /v1/chat/completions for use with the inference tap.

        Parses OpenAI-style SSE chunks (`data: {"choices":[{"delta":{"content":"..."}}]}`)
        and forwards each delta to on_chunk before assembling the final
        InferenceResult. Treats the request.prompt as PLAIN user content
        (same un-templating as _infer_chat_completions).
        """
        import json as _json

        payload, user_content, chat_payload = build_chat_payload(
            role_config,
            request,
            base_url=self.config.base_url,
            stream=True,
            apply_sampling=self._apply_deterministic_sampling,
            apply_schema=self._apply_schema_constraint,
            chat_payload_fn=_chat_payload,
            cache_prompt_fn=lambda req: _cache_prompt(req, role_config),
            apply_pinned_slot_fn=_apply_pinned_slot,
            chat_template_kwargs_fn=_chat_template_kwargs,
        )
        _apply_chat_reasoning(payload)
        if self._gatesight_port:
            gatesight_compact.compact_before_request(
                self.config.base_url, payload.get("id_slot"), self.client
            )
        from src.features import features

        if chat_payload is None and features().stable_head_system_message:
            from src.backends.prompt_layout import split_stable_head_messages

            payload["messages"] = split_stable_head_messages(user_content)

        chunks: list[str] = []
        reasoning_chunks: list[str] = []
        tool_call_parts: dict[int, dict[str, Any]] = {}
        completion_reason = "stop"
        terminal_event_seen = False
        interrupted = False
        stream_usage: dict[str, Any] = {}
        stopharm_tracker = None
        # llama-server attaches its `timings` object to the LAST chunk of a chat
        # stream (server-task.cpp to_json_oaicompat_chat_stream: `if (timings.prompt_n
        # >= 0) deltas.back().push_back({"timings", ...})`).
        stream_timings: dict[str, Any] = {}
        output_tokens_reported: int | None = None

        # stream_degeneration_guard (default off): per-token timings + abort on degenerate output.
        degen_guard: DegenerationGuard | None = None
        degenerate: tuple[str, str, int] | None = None
        from src.features import features as _features

        if _features().stream_degeneration_guard:
            degen_guard = DegenerationGuard()
            payload["timings_per_token"] = True

        try:
            _stream_timeout, _overall = request_timeout(request, self.config, stream=True)
            _read_timeout = _overall
            logger.info(
                "llama STREAM /v1/chat/completions start role=%s prompt_chars=%d max_tokens=%d",
                role_config.name, len(user_content), payload["max_tokens"],
            )
            with self.client.stream(
                "POST", "/v1/chat/completions",
                json=payload, timeout=_stream_timeout,
            ) as response:
                overflow = _overflow_from_error_response(response)
                if overflow is not None:
                    return _context_overflow_result(role_config, overflow, time.time() - start_time)
                response.raise_for_status()
                try:
                    for line in response.iter_lines():
                        if not line:
                            continue
                        if line.startswith("data: "):
                            data = line[6:]
                            if data == "[DONE]":
                                break
                            try:
                                evt = _json.loads(data)
                                if isinstance(evt, dict) and "error" in evt:
                                    # In-band stream error (server-context.cpp:4540-4550).
                                    raise_deterministic_rejection(evt)
                                    overflow = classify_error_payload(evt)
                                    if overflow is not None:
                                        return _context_overflow_result(
                                            role_config, overflow, time.time() - start_time,
                                            partial_output="".join(chunks),
                                        )
                                    _parse_err = self._tool_parse_error_of(evt)
                                    if _parse_err is not None:
                                        # Strict-parser stream error: no partial tool_calls delta
                                        # precedes it and the stream closes without [DONE].
                                        from src.backends import tool_parse_retry as _tpr

                                        return InferenceResult(
                                            role=role_config.name, output="", tokens_generated=0,
                                            generation_speed=0.0,
                                            elapsed_time=time.time() - start_time, success=False,
                                            error_message=f"chat_completions stream error: {_tpr.describe(_parse_err)}",
                                            failure_stage="generation",
                                            failure_reason=_tpr.FAILURE_REASON,
                                            completion_reason="server_error",
                                        )
                                    return in_band_stream_error_result(
                                        role_config.name,
                                        "chat_completions",
                                        evt.get("error"),
                                        time.time() - start_time,
                                    )
                                _evt_timings = evt.get("timings")
                                if isinstance(_evt_timings, dict) and _evt_timings:
                                    stream_timings = _evt_timings
                                _evt_usage = evt.get("usage")
                                if isinstance(_evt_usage, dict) and _evt_usage:
                                    stream_usage = _evt_usage
                                if "stop_harm_prob" in evt:
                                    if stopharm_tracker is None:
                                        from src.routing.stopharm_control import StopHarmStreamTracker

                                        stopharm_tracker = StopHarmStreamTracker()
                                    stopharm_tracker.observe_event(evt)
                                choices = evt.get("choices") or []
                                _chunk_text = ""
                                if choices:
                                    delta = choices[0].get("delta") or {}
                                    _chunk_text = delta.get("content") or ""
                                    # RI-23: reasoning deltas are collected, never fed to
                                    # on_chunk (FINAL/early-stop checks see content only).
                                    _rc = delta.get("reasoning_content")
                                    if isinstance(_rc, str) and _rc:
                                        reasoning_chunks.append(_rc)
                                    if stopharm_hook is not None and stopharm_hook.intercept_event(evt):
                                        # Return the prefix for the caller's calibrated answer protocol.
                                        # Exiting the response context closes the unfinished stream.
                                        return InferenceResult(
                                            role=role_config.name,
                                            output="",
                                            tokens_generated=_server_count(
                                                stream_timings.get("predicted_n")
                                            ) or 0,
                                            generation_speed=0.0,
                                            elapsed_time=time.time() - start_time,
                                            success=False,
                                            partial=True,
                                            completion_reason=stopharm_hook.stop_reason,
                                            reasoning_content="".join(reasoning_chunks),
                                        )
                                    content = delta.get("content")
                                    if content:
                                        chunks.append(content)
                                        if on_chunk is not None:
                                            try:
                                                on_chunk(content)
                                            except StopIteration:
                                                # Caller-controlled early stop
                                                logger.debug(
                                                    "chat_completions stream aborted by on_chunk"
                                                )
                                                interrupted = True
                                                break
                                    raw_tool_deltas = delta.get("tool_calls")
                                    if isinstance(raw_tool_deltas, list):
                                        for raw_delta in raw_tool_deltas:
                                            if not isinstance(raw_delta, dict):
                                                continue
                                            raw_index = raw_delta.get("index")
                                            if (not isinstance(raw_index, int)
                                                    or isinstance(raw_index, bool) or raw_index < 0):
                                                continue
                                            partial = tool_call_parts.setdefault(raw_index, {
                                                "id": "", "type": "function",
                                                "function": {"name": "", "arguments": ""},
                                            })
                                            call_id = raw_delta.get("id")
                                            if isinstance(call_id, str) and call_id:
                                                partial["id"] = call_id
                                            function_delta = raw_delta.get("function")
                                            if isinstance(function_delta, dict):
                                                name_delta = function_delta.get("name")
                                                args_delta = function_delta.get("arguments")
                                                if isinstance(name_delta, str):
                                                    partial["function"]["name"] += name_delta
                                                if isinstance(args_delta, str):
                                                    partial["function"]["arguments"] += args_delta
                                    fr = choices[0].get("finish_reason")
                                    if fr:
                                        completion_reason = str(fr)
                                        terminal_event_seen = True
                                if degen_guard is not None:
                                    _tm = evt.get("timings")
                                    _verdict = degen_guard.feed(
                                        _chunk_text,
                                        _tm if isinstance(_tm, dict) else None,
                                    )
                                    if _verdict is not None:
                                        degenerate = (
                                            _verdict[0], _verdict[1], degen_guard.predicted_n,
                                        )
                                        break
                            except _json.JSONDecodeError:
                                continue
                except httpx.ReadTimeout:
                    return stream_read_timeout_result(
                        role_config.name,
                        chunks,
                        time.time() - start_time,
                        _read_timeout,
                        log_prefix="chat_completions stream",
                    )
                if degenerate is not None:
                    # Stop reading and drop the connection so llama-server cancels the slot.
                    response.close()

            if degenerate is not None:
                _d_reason, _d_detail, _d_tokens = degenerate
                _d_tokens = _d_tokens or len("".join(chunks).split())
                stream_degeneration_metrics.record_abort(_d_reason, role_config.name, _d_tokens)
                logger.warning(
                    "chat_completions stream aborted as degenerate generation role=%s reason=%s (%s) tokens=%d",
                    role_config.name, _d_reason, _d_detail, _d_tokens,
                )
                # Infra-classified (request_error is in INFRA_FAILURE_REASONS and the graph error
                # reasons): retryable, never a model-capability failure. partial=True keeps the
                # backend health tracker from counting a healthy server as failed.
                return InferenceResult(
                    role=role_config.name, output="", tokens_generated=0,
                    generation_speed=0.0, elapsed_time=time.time() - start_time,
                    success=False, partial=True,
                    error_message=f"degenerate_generation:{_d_reason}: {_d_detail}",
                    failure_stage="transport", failure_reason="request_error",
                    completion_reason="request_error",
                )

            output = "".join(chunks)
            elapsed = time.time() - start_time
            tokens_generated = 0  # legacy numeric carrier; strict usage below stays None
            serving_calls.note_timings(
                stream_timings, endpoint="/v1/chat/completions", stream=True
            )
            prompt_eval_ms, generation_ms, http_overhead_ms = 0.0, elapsed * 1000, 0.0
            predicted_per_second = 0.0
            prompt_tokens: int | None = None
            cached_prompt_tokens: int | None = None
            n_drafted = n_accepted = 0
            if stream_timings:
                # Native terminal timings can supply counts on older servers.
                prompt_eval_ms = float(stream_timings.get("prompt_ms", 0.0) or 0.0)
                if stream_timings.get("predicted_ms") is not None:
                    generation_ms = float(stream_timings.get("predicted_ms") or 0.0)
                predicted_per_second = float(
                    stream_timings.get("predicted_per_second", 0.0) or 0.0
                )
                if terminal_event_seen and not interrupted:
                    output_tokens_reported = _server_count(
                        stream_timings.get("predicted_n")
                    )
                _prompt_n = _server_count(stream_timings.get("prompt_n"))
                cached_prompt_tokens = _server_count(stream_timings.get("cache_n"))
                if _prompt_n is not None and cached_prompt_tokens is not None:
                    prompt_tokens = _prompt_n + cached_prompt_tokens
                n_drafted = int(stream_timings.get("draft_n", 0) or 0)
                n_accepted = int(stream_timings.get("draft_n_accepted", 0) or 0)
                http_overhead_ms = max(0.0, elapsed * 1000 - (prompt_eval_ms + generation_ms))
            output_source = "llama_server:/v1/chat/completions.stream.timings.predicted_n"
            if terminal_event_seen and not interrupted:
                # Usage-only final chunks have choices=[] and must still be read.
                if "completion_tokens" in stream_usage:
                    output_tokens_reported = _server_count(stream_usage.get("completion_tokens"))
                    output_source = "llama_server:/v1/chat/completions.stream.usage.completion_tokens"
                if "prompt_tokens" in stream_usage:
                    prompt_tokens = _server_count(stream_usage.get("prompt_tokens"))
                details = stream_usage.get("prompt_tokens_details")
                if isinstance(details, dict) and "cached_tokens" in details:
                    cached_prompt_tokens = _server_count(details.get("cached_tokens"))
            else:
                prompt_tokens = None
                output_tokens_reported = None
            tokens_generated = output_tokens_reported or 0
            if interrupted and output_tokens_reported is None:
                # Caller early-stop (FINAL(...)): no terminal usage frame, but every
                # delta was real server decode. Lower-bound count so the answer is not
                # mistaken for a zero-decode stub. Provenance field stays None.
                tokens_generated = len(chunks) + len(reasoning_chunks)
            if length_stop_is_context_limit(completion_reason, tokens_generated, payload["max_tokens"]):
                logger.warning(
                    "chat_completions stream truncated by context limit role=%s "
                    "prompt=%s completion=%d max_tokens=%s",
                    role_config.name, prompt_tokens, tokens_generated, payload["max_tokens"],
                )
                completion_reason = "context_limit"
            serving_calls.note_usage(stream_usage)
            speed = (
                predicted_per_second if predicted_per_second > 0
                else (tokens_generated / elapsed if elapsed > 0 else 0.0)
            )
            empty_generation = (
                not tool_call_parts and completion_reason != "read_timeout"
                and _is_empty_long_generation(output, elapsed)
            )
            from src.backends.repl_thinking_budget import is_thinking_exhausted

            thinking_exhausted = is_thinking_exhausted(
                output, "".join(reasoning_chunks), completion_reason, tool_call_parts
            )
            reasoning_only = not thinking_exhausted and _is_reasoning_only(
                output, "".join(reasoning_chunks), tool_call_parts, completion_reason
            )
            if thinking_exhausted or reasoning_only:
                rescued = self._attempt_thinking_exhausted_rescue(
                    role_config, payload, "".join(reasoning_chunks), tokens_generated,
                    elapsed, _overall - (time.time() - start_time),
                    prompt_tokens or 0, prompt_eval_ms, generation_ms,
                )
                if rescued is not None:
                    return rescued
                empty_generation = False  # distinct, more specific failure
                logger.warning(
                    "%s for %s (stream, completion_reason=%s): empty content, reasoning present",
                    "Thinking exhausted the cap" if thinking_exhausted
                    else "Reasoning-only response (cap not hit)",
                    role_config.name, completion_reason or "unknown",
                )
            if empty_generation:
                logger.warning(
                    "Empty chat_completions stream after %.1fs for %s "
                    "(completion_reason=%s)",
                    elapsed,
                    role_config.name,
                    completion_reason or "unknown",
                )
            return InferenceResult(
                role=role_config.name,
                output=output,
                tokens_generated=tokens_generated,
                generation_speed=speed,
                elapsed_time=elapsed,
                success=(
                    bool(output)
                    or (completion_reason != "read_timeout" and not empty_generation)
                ) and not (thinking_exhausted or reasoning_only),
                error_message=(
                    f"Empty generation after {elapsed:.1f}s"
                    if empty_generation else (
                        "Thinking exhausted the token cap before any answer"
                        if (thinking_exhausted or reasoning_only) else None
                    )
                ),
                partial=interrupted,
                degraded=empty_generation or thinking_exhausted or reasoning_only,
                failure_stage=(
                    "generation" if (empty_generation or thinking_exhausted or reasoning_only)
                    else ""
                ),
                failure_reason=(
                    "empty_generation" if empty_generation
                    else ("thinking_exhausted" if thinking_exhausted
                          else ("reasoning_only" if reasoning_only else ""))
                ),
                prompt_eval_ms=prompt_eval_ms,
                generation_ms=generation_ms,
                predicted_per_second=speed,
                http_overhead_ms=http_overhead_ms,
                n_tokens_drafted=n_drafted,
                n_tokens_accepted=n_accepted,
                acceptance_rate=(n_accepted / n_drafted) if n_drafted > 0 else 0.0,
                completion_reason=(
                    "empty_generation" if empty_generation else completion_reason
                ),
                prompt_tokens=prompt_tokens,
                cached_prompt_tokens=cached_prompt_tokens,
                reasoning_content="".join(reasoning_chunks) or None,
                timings=dict(stream_timings) if stream_timings else None,
                tool_calls=_repair_stream_tool_calls(
                    [tool_call_parts[index] for index in sorted(tool_call_parts)]
                ),
                output_tokens_reported=output_tokens_reported,
                output_tokens_source=(
                    output_source
                    if output_tokens_reported is not None else None
                ),
                stopharm_telemetry=_stopharm_finish(
                    stopharm_tracker, role_config.name, "/v1/chat/completions"
                ),
            )
        except httpx.HTTPStatusError as e:
            elapsed = time.time() - start_time
            overflow = _overflow_from_error_response(e.response)
            if overflow is not None:
                return _context_overflow_result(role_config, overflow, elapsed)
            return http_status_failure(
                role_config.name, "chat_completions stream", e.response, elapsed, _response_text
            )
        except (GrammarRejection, ReasoningEffortRejection):
            raise
        except Exception as e:
            elapsed = time.time() - start_time
            if not _is_transport_error(e):
                return _client_parse_failure(
                    role_config, "chat_completions stream", e, elapsed, "".join(chunks)
                )
            return InferenceResult(
                role=role_config.name,
                output="".join(chunks),
                tokens_generated=0,
                generation_speed=0.0, elapsed_time=elapsed, success=False,
                error_message=f"chat_completions stream failed: {e}",
                failure_stage="transport", failure_reason="request_error",
                completion_reason="request_error",
            )

    def close(self) -> None:
        """Close the HTTP client and release connections.

        Call this when done with the backend to properly clean up resources.
        """
        self.client.close()
