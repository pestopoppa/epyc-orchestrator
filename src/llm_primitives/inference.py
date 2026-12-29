"""Real inference methods using backends."""

import contextlib
import contextvars
import json
import logging
import math
import os
import re
import time
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

from src.solo_isolation import STRICT_SOLO_LITERAL_ROLES, get_strict_solo_role
from src.backends import serving_calls
from src.backends.llama_server import _kv_caller
from src.exceptions import (
    AdmissionDenied,
    BackendCircuitOpenError,
    ContextOverflowError,
    InferenceFailed,
)
from src.scheduling import gate_observation

from .call_helpers import AdmissionLease, ChunkObserver
from .phase_sampler import PhaseSamplerConfig, PhaseSamplerState, apply_phase_sampler_payload

log = logging.getLogger(__name__)


def _with_kv_preemption(fn):
    """Keep the disabled call path free of runtime/transport allocations."""
    from functools import wraps

    @wraps(fn)
    def call(*args, **kwargs):
        from src.features import features

        if not features().kv_pool_preemption:
            return fn(*args, **kwargs)
        from src.scheduling.kv_preemption import AttemptPreempted, CallerAttempt

        caller = CallerAttempt()
        token = _kv_caller.set(caller)
        try:
            while True:
                previous_preemptions = caller.preemptions
                try:
                    return fn(*args, **kwargs)
                except AttemptPreempted:
                    if caller.preemptions == previous_preemptions:
                        raise
                    # finish() consumes exactly this request's verified retry.
                    continue
        finally:
            _kv_caller.reset(token)

    return call


def _tap_record_tool_calls(tap: Any, result: Any, request: Any, *, streamed: bool) -> None:
    """Write the final response / structured ``tool_calls`` to the tap (HS-19d.P0).

    Streamed turns already wrote prose via ``write_chunk``; only the structured
    calls are added. ``tool_calls`` is passed to ``write_response`` ONLY when
    non-empty so duck-typed ``write_response(text)`` stubs and the no-tool tap
    output stay byte-identical.
    """
    raw = getattr(result, "tool_calls", None)
    calls = [tc for tc in raw if isinstance(tc, dict)] if isinstance(raw, list) else []
    if calls:
        text = "" if streamed else result.output
        try:
            tap.write_response(text, tool_calls=calls)
        except TypeError:
            if not streamed:
                tap.write_response(text)
    elif not streamed:
        tap.write_response(result.output)
    if getattr(request, "chat_payload", None) is not None:
        tap.set_metadata(client_tool_calls=[(tc.get("function") or {}).get("name") for tc in calls])


def _server_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _server_duration(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        numeric = float(value)
    except (OverflowError, ValueError):
        return None
    return numeric if math.isfinite(numeric) and numeric >= 0 else None


def _prefix_index_kwargs(request: Any) -> dict[str, Any]:
    """``{"prefix_key": ...}`` for the KV pool gate when ORCHESTRATOR_PREFIX_INDEX
    is on (RTG-58 P2), else ``{}`` so the gate call is unchanged. Never raises."""
    try:
        from src.inference import prefix_index

        if prefix_index.enabled():
            return {"prefix_key": prefix_index.key_text_for_request(request)}
    except Exception:
        log.debug("prefix index: key failed", exc_info=True)
    return {}


from src.backends.topology_helpers import (
    frontdoor_trace_enabled as _frontdoor_trace_enabled,
    per_region_locks_enabled as _per_region_locks_enabled,
    port_of as _port_of,
    primary_url as _primary_url,
    shape_for_regions as _shape_for_regions,
)


def _is_frontdoor_role(role: str) -> bool:
    norm = (role or "").strip().lower()
    return norm == "frontdoor" or norm.endswith(".frontdoor")


def _request_is_grammar_constrained(request: Any) -> bool:
    """Whether *request* already bounds output shape via json_schema/grammar.

    The streaming repetition guard (`_detect_streaming_repetition`) exists to
    catch degenerate free-form loops (the same paragraph repeated forever).
    A schema- or grammar-constrained response is a different shape: TD-1's
    per-question JSON answers are legitimately near-identical objects
    (``{"noul": false, "probabilities": {...}, "confidence": 1.0}`` repeated
    once per question), and the grammar/schema already bounds the output —
    there is no unbounded-loop risk for the guard to protect against. See
    TD-1d.2 (handoffs/active/typed-decision-plane.md): the guard aborted a
    24-question schema-constrained JSON response after 300 chunks, producing
    a truncated, unparseable object with zero decisions recovered.
    """
    return bool(getattr(request, "json_schema", None)) or bool(getattr(request, "grammar", None))


_MD_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


# Ordinary batches may contain identical records; 64 consecutive duplicate array
# elements are treated as runaway generation, independently of pretty-printing.
_JSON_DUPLICATE_LIMIT = 64
_JSON_NUMBER_RE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


def _json_prefix_repetition(text: str, min_block: int, min_repeats: int) -> bool | None:
    """Structured-prefix verdict, or None for non-JSON / invalid JSON.

    EOF is allowed at any valid prefix, including within a token. Repeated
    schema lines are harmless; consecutive identical array elements have a
    higher threshold. String contents retain the ordinary free-text guard.
    Trailing non-JSON text and invalid syntax receive no exemption.
    """
    text = text.lstrip()
    if not text.startswith(("[", "{")):
        return None
    decoder = json.JSONDecoder()
    pos = 0
    fired = False

    def space() -> None:
        nonlocal pos
        while pos < len(text) and text[pos] in " \t\r\n":
            pos += 1

    def take(char: str) -> None:
        nonlocal pos
        space()
        if pos == len(text):
            raise EOFError
        if text[pos] != char:
            raise ValueError
        pos += 1

    def string() -> str:
        nonlocal pos, fired
        start = pos
        take('"')
        while pos < len(text):
            char = text[pos]
            pos += 1
            if char == '"':
                decoded = decoder.decode(text[start:pos])
                fired |= _detect_text_repetition(decoded, min_block, min_repeats)
                return decoded
            if ord(char) < 32:
                raise ValueError
            if char == "\\":
                if pos == len(text):
                    raise EOFError
                escape = text[pos]
                pos += 1
                if escape == "u":
                    digits = text[pos : pos + 4]
                    if any(c not in "0123456789abcdefABCDEF" for c in digits):
                        raise ValueError
                    if len(digits) < 4:
                        raise EOFError
                    pos += 4
                elif escape not in '"\\/bfnrt':
                    raise ValueError
        decoded = decoder.decode(text[start:pos] + '"')
        fired |= _detect_text_repetition(decoded, min_block, min_repeats)
        raise EOFError

    def value() -> Any:
        nonlocal pos, fired
        space()
        if pos == len(text):
            raise EOFError
        char = text[pos]
        if char == '"':
            return string()
        if char in "[{":
            is_array = char == "["
            end = "]" if is_array else "}"
            pos += 1
            result = [] if is_array else {}
            previous = None
            run = 0
            space()
            if pos < len(text) and text[pos] == end:
                pos += 1
                return result
            while True:
                if is_array:
                    item = value()
                    key = json.dumps(item, sort_keys=True, ensure_ascii=True)
                    run = run + 1 if key == previous else 1
                    previous = key
                    fired |= run >= _JSON_DUPLICATE_LIMIT
                    result.append(item)
                else:
                    space()
                    key = string()
                    take(":")
                    result[key] = value()
                space()
                if pos == len(text):
                    raise EOFError
                if text[pos] == end:
                    pos += 1
                    return result
                take(",")
        for literal, parsed in (("true", True), ("false", False), ("null", None)):
            if literal.startswith(text[pos:]):
                raise EOFError
            if text.startswith(literal, pos):
                pos += len(literal)
                return parsed
        match = _JSON_NUMBER_RE.match(text, pos)
        if match:
            pos = match.end()
            if text[pos:] in (".", "e", "E", "e+", "e-", "E+", "E-"):
                raise EOFError
            return decoder.decode(match.group())
        if text[pos:] == "-":
            raise EOFError
        raise ValueError

    try:
        value()
        space()
        if pos != len(text):
            return None
    except EOFError:
        pass
    except (ValueError, RecursionError):
        return None
    return fired


def _detect_streaming_repetition(text: str, min_block: int = 60, min_repeats: int = 3) -> bool:
    """Guard JSON prefixes structurally, and free text with the original thresholds."""
    structured = _json_prefix_repetition(text, min_block, min_repeats)
    if structured is not None:
        return structured
    return _detect_text_repetition(text, min_block, min_repeats)


def keel_zlib_repetition_ratio(text: str) -> float | None:
    """Level-6 zlib compressed-to-raw byte ratio of the last 6,000 characters."""
    tail = text[-6000:].encode("utf-8")
    return len(zlib.compress(tail, level=6)) / len(tail) if tail else None


def is_keel_repetition_loop(text: str) -> bool:
    """Offline Keel text signal. The census applies it to token-limit cutoffs."""
    ratio = keel_zlib_repetition_ratio(text)
    return ratio is not None and ratio < 0.15


def _detect_text_repetition(text: str, min_block: int = 60, min_repeats: int = 3) -> bool:
    """Detect paragraph-level repetition in streaming text.

    Scans the most recent output for any line-aligned block of >= *min_block*
    chars that appears *min_repeats* or more times.  Designed to catch
    degenerate generation loops where the model repeats the same paragraph.

    Only called periodically (every ~50 chunks) to avoid overhead.
    """
    if len(text) < min_block * min_repeats:
        return False
    # Work on a reasonable tail to limit cost.
    tail = text[-4000:] if len(text) > 4000 else text
    # Single-line token / prose / code loops have no three-line window. Keep
    # the same minimum evidence span, checking only a bounded periodic suffix.
    for period in range(1, min(256, len(tail) // min_repeats) + 1):
        repeats = max(min_repeats, math.ceil(min_block * min_repeats / period))
        span = period * repeats
        if span <= len(tail):
            block = tail[-period:]
            if any(_MD_TABLE_SEPARATOR_RE.match(line) for line in block.splitlines()):
                continue
            if block.strip() and tail[-span:] == block * repeats:
                return True
    # Split into lines and check line-aligned blocks.
    lines = tail.split("\n")
    if len(lines) < 6:
        return False
    # Slide a window of 3 consecutive lines over the tail.  If the same
    # 3-line block appears min_repeats times, it's a repetition loop.
    for i in range(len(lines) - 2):
        block = "\n".join(lines[i : i + 3])
        if len(block) < min_block or not block.strip():
            continue
        # TD-30f: a Markdown table header/separator is legitimate structure that
        # recurs once per table in long coherent documents, not a loop.
        if any(_MD_TABLE_SEPARATOR_RE.match(ln) for ln in lines[i : i + 3]):
            continue
        if tail.count(block) >= min_repeats:
            return True
    return False


def _extract_port(url: str) -> int | None:
    """Extract port number from a backend URL (resolving comma/'full:' lists)."""
    return _port_of(url, primary=True)


def _failure_message(result: Any) -> str:
    """Non-empty message for a failed result (a bare ``None`` helps nobody)."""
    msg = getattr(result, "error_message", None)
    if msg:
        return str(msg)
    reason = getattr(result, "failure_reason", "") or getattr(result, "completion_reason", "")
    return str(reason) if reason else "backend returned success=False with no error message"


def _raise_if_context_overflow(result: Any, role: str, backend_url: str) -> None:
    """Turn a backend result that carries a context overflow into the typed error."""
    overflow = getattr(result, "context_overflow", None)
    if not isinstance(overflow, dict) or not overflow:
        return
    from src.backends.context_overflow import context_overflow_error_from_info

    raise context_overflow_error_from_info(overflow, role=role, backend_url=backend_url)


# Generation budget assumed for a request that sets no max_tokens (the
# chat-completions path uses the same default).
DEFAULT_GENERATION_BUDGET_TOKENS = 4096
# Headroom kept below n_ctx when clamping max_tokens (template/special tokens
# the character estimate cannot see).
MAX_TOKENS_CLAMP_MARGIN = 64
# Below this, clamping would leave no useful answer; leave the request as is
# and let the server be the judge (400 → reroute / typed error).
MIN_CLAMPED_MAX_TOKENS = 256


def _clamp_max_tokens(prompt: str, n_tokens: int, limit: Any) -> tuple[int, dict[str, Any] | None]:
    """Clamp ``n_tokens`` so prompt + generation fits the role's per-request n_ctx.

    llama-server never checks max_tokens: with context shift off it stops at
    n_ctx - 1 and marks the result truncated (server-context.cpp:1929-1936).
    vLLM refuses such a request, TGI's max_total_tokens budgets it; we clamp and
    annotate. Unbounded (<= 0) budgets are left alone.
    """
    if limit is None or not n_tokens or n_tokens <= 0:
        return n_tokens, None
    from src.backends.context_limits import estimate_tokens_conservative

    prompt_est = estimate_tokens_conservative(prompt)
    room = int(limit.per_request_n_ctx) - prompt_est - MAX_TOKENS_CLAMP_MARGIN
    if prompt_est + n_tokens < int(limit.per_request_n_ctx) - MAX_TOKENS_CLAMP_MARGIN:
        return n_tokens, None
    if room < MIN_CLAMPED_MAX_TOKENS:
        return n_tokens, None
    return room, {
        "from": int(n_tokens),
        "to": int(room),
        "n_ctx": int(limit.per_request_n_ctx),
        "prompt_tokens_est": int(prompt_est),
        "source": getattr(limit, "source", ""),
    }


def _request_cap_refusal(prompt: str, limit: Any) -> int | None:
    """Estimated prompt tokens when they reach a BINDING model cap, else None.

    Only when the cap is below the server's own slot n_ctx (the server would
    accept the request); otherwise the server decides as before. Uses the rough
    4 chars/token estimate so an estimate error never refuses a request that
    fits — the cap protects quality (n_ctx_train), it is not a hard VRAM bound.
    """
    if limit is None or not getattr(limit, "cap_binding", False):
        return None
    from src.backends.context_limits import estimate_tokens

    prompt_est = estimate_tokens(prompt)
    return prompt_est if prompt_est >= int(limit.per_request_n_ctx) else None


def _prefill_allowance(server_urls: str | None, prompt: str) -> dict[str, Any] | None:
    """UFH14-B1 F1: the seconds a long prompt's SILENT prefill needs on top of the
    role timeout (``src/backends/serving_params.py``: the server's measured prefill
    rate from serving-call records, per-request context from ContextLimitResolver).
    None for a short prompt or when nothing can be derived — the timeout is then
    exactly today's. Never raises."""
    if not server_urls:
        return None
    try:
        from src.backends.context_limits import estimate_tokens_conservative
        from src.backends.serving_params import get_serving_params_resolver

        return get_serving_params_resolver().prefill_allowance(
            server_urls, estimate_tokens_conservative(prompt)
        )
    except Exception:
        log.debug("prefill allowance unavailable", exc_info=True)
        return None


def _derived_prefill_timeout_enabled() -> bool:
    try:
        from src.features import features as _get_features

        return bool(_get_features().derived_prefill_timeout)
    except Exception:
        return False


def _note_prefill_budget(
    allowance: dict[str, Any],
    timeout_s: Any,
    *,
    prefill_tokens_est: Any = None,
    raised: bool = False,
) -> None:
    """Stamp the allowance and the post-clamp timeout on the serving record
    (``serving_params.budget_block``: ``at_risk`` vs the padded allowance, ``doomed``
    when the timeout cannot cover even one prefill of the uncached tokens — the call
    is abandoned mid-prefill while the server keeps prefilling it, D1). Never raises."""
    try:
        from src.backends.serving_params import budget_block

        block = budget_block(
            allowance, timeout_s, prefill_tokens_est=prefill_tokens_est, raised=raised
        )
        serving_calls.annotate_staged(serving_params=block)
        if block["doomed"]:
            log.warning(
                "doomed prefill: ~%s uncached prompt tokens need ~%ss of silent prefill on %s "
                "but the call's timeout is %ss; the server will keep prefilling after it",
                block.get("expected_prefill_tokens"),
                block.get("expected_prefill_s"),
                allowance.get("url"),
                block["timeout_s"],
            )
    except Exception:
        pass


def _sampling_cache_key(
    *,
    temperature: float | None = None,
    seed: int | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    thinking_budget: int | None = None,
) -> str:
    sampling = {
        "temperature": temperature,
        "seed": seed,
        "top_p": top_p,
        "top_k": top_k,
    }
    active = {key: value for key, value in sampling.items() if value is not None}
    # UFH14-B1f: a positive caller budget changes the response. Off/unset/zero
    # retain the legacy key, matching thinking_budget_fields()'s empty payload.
    if thinking_budget:
        active["thinking_budget"] = thinking_budget
    if not active:
        return ""
    return json.dumps(active, sort_keys=True, separators=(",", ":"))


def _role_config_for_backend(registry: Any | None, role: str):
    """Use registry generation defaults instead of a synthetic greedy role."""
    if registry is not None:
        try:
            return registry.get_role(role)
        except Exception:
            pass

    from src.registry_loader import (
        AccelerationConfig,
        MemoryConfig,
        ModelConfig,
        PerformanceMetrics,
        RoleConfig,
    )

    return RoleConfig(
        name=role,
        tier="C",
        description=f"Dynamic role for {role}",
        model=ModelConfig(
            name="dynamic-model",
            path="",  # Backend already knows the model.
            quant="Q4_K_M",
            size_gb=0.0,
        ),
        acceleration=AccelerationConfig(type="baseline", temperature=None),
        performance=PerformanceMetrics(),
        memory=MemoryConfig(residency="warm"),
    )


def _is_local_queue_timeout(err_text: str) -> bool:
    """True when the error is a local region-admission queue wait timeout."""
    return (
        "region admission deadline exceeded" in err_text
        or "admission_queue_timeout" in err_text
        or "queue admission timeout" in err_text
        or ("cpu_region:" in err_text and "timeout" in err_text.lower())
    )


def _backend_manages_region_locks(backend: Any) -> bool:
    """True for backends that acquire cpu_region_lock internally."""
    return hasattr(backend, "_dispatch") and hasattr(backend, "_tap_dispatch_metadata")


def _direct_native_batch_lock_spec(
    owner: Any,
    role: str,
    backend_url: str,
    *,
    request: Any | None = None,
) -> tuple[str, int, int] | None:
    """Return the certified shared-lock spec for one direct CPU backend.

    Direct auxiliary lanes do not have a ``ConcurrencyAwareBackend`` dispatcher,
    but their external region lock still owns placement and native-slot capacity.
    This helper is shared by the coarse-gate bypass and the actual lock acquire so
    the two decisions cannot drift apart.
    """
    if not backend_url or not _per_region_locks_enabled():
        return None
    try:
        from src.llm_primitives.backend import _certified_native_batch_width
        from src.runtime.cpu_region_lock import _cross_role_mutex_enabled
        from src.runtime.instance_topology import topology_instance_for_port

        resolved = topology_instance_for_port(_extract_port(backend_url) or 0)
        lock_role, lock_idx = resolved or (role, 0)
        if request is None:
            workload_class = owner.get_request_workload_class()
            batch_id = owner.get_request_batch_id()
            placement_mode = owner.get_batch_placement_mode()
        else:
            workload_class = getattr(request, "workload_class", "")
            batch_id = getattr(request, "batch_id", "")
            placement_mode = getattr(request, "batch_placement_mode", "auto")
        native_width = _certified_native_batch_width(
            owner,
            topology_role=lock_role,
            full_url=backend_url,
            logical_role=role,
        )
        from src.runtime.cpu_region_lock import (
            _gpu_host_lane_exempt_enabled,
            gpu_host_lane_info,
        )

        if _gpu_host_lane_exempt_enabled() and lock_idx == 0:
            gpu_info = gpu_host_lane_info(lock_role)
            if gpu_info is not None:
                return lock_role, lock_idx, max(native_width, gpu_info[1])
        if (
            native_width > 1
            and _cross_role_mutex_enabled()
            and lock_idx == 0
            and (
                lock_role == "architect_general"
                or (
                    str(workload_class or "") == "eval_batch"
                    and bool(str(batch_id or "").strip())
                    and (
                        str(placement_mode or "auto") != "mixed_role_split"
                        or lock_role == "eval_batch_frontdoor"
                    )
                )
            )
        ):
            return lock_role, lock_idx, native_width
    except Exception:
        return None
    return None


def _direct_region_lock_metadata(
    role: str,
    backend_url: str,
    port: int | None,
    *,
    topology_role: str | None = None,
    topology_idx: int = 0,
) -> dict[str, Any]:
    """Tap metadata for a direct backend's resolved physical topology instance."""
    try:
        from src.runtime.instance_topology import get_instance_regions

        instance_regions = get_instance_regions()
    except Exception:
        return {}
    lock_role = topology_role or role
    key = (lock_role, topology_idx)
    if key not in instance_regions:
        return {}
    regions = instance_regions.get(key, frozenset())
    return {
        "topology_role": lock_role,
        "lock_role": lock_role,
        "instance_idx": topology_idx,
        "concurrency_idx": -1,
        "instance_shape": _shape_for_regions(regions),
        "instance_regions": sorted(regions),
        "port": port,
        "backend_url": backend_url,
    }


def _metadata_from_request_or_env(
    request: Any,
    attr_names: tuple[str, ...],
    env_names: tuple[str, ...],
) -> Any:
    for name in attr_names:
        value = getattr(request, name, None)
        if value not in (None, ""):
            return value
    extra = getattr(request, "extra", None)
    if isinstance(extra, dict):
        for name in attr_names:
            value = extra.get(name)
            if value not in (None, ""):
                return value
    for name in env_names:
        value = os.environ.get(name)
        if value not in (None, ""):
            return value
    return None


def _request_constraints(request: Any, chat_payload: Any = None) -> list[str]:
    """HIL-LB1a: which output-shape constraints the request carries, for the inference tap.

    Same truth as ``_request_is_grammar_constrained`` (``json_schema`` / ``grammar``) plus a
    structured ``response_format`` (type other than ``text``), read from the request or the bound
    /v1 chat payload. Always a list: ``[]`` means "recorded, unconstrained"; the key being ABSENT
    from a tap event means the event predates this hook and carries no label. Never raises.
    """
    try:
        found: list[str] = []
        js = getattr(request, "json_schema", None)
        if isinstance(js, (dict, str)) and js:
            found.append("json_schema")
        gr = getattr(request, "grammar", None)
        if isinstance(gr, str) and gr:
            found.append("grammar")
        rf = getattr(request, "response_format", None)
        if rf is None and isinstance(chat_payload, dict):
            rf = chat_payload.get("response_format")
        if isinstance(rf, dict) and rf and str(rf.get("type", "")).lower() not in ("", "text"):
            found.append("response_format")
        return found
    except Exception:  # noqa: BLE001 - a label must never break dispatch
        return []


def _resolved_sampler(role_config: Any, request: Any) -> dict[str, Any] | None:
    """SPEC-DTREE-DICE step 1: the sampler params llama-server is sent, for the tap START event.

    ``{temperature, top_k, top_p, min_p, speculative_n_max, speculative_requested}`` from the
    backend's own resolver, so the record equals the wire. ``None`` (key omitted) when no role
    config is bound or resolution fails: absent means "predates this hook / unknown", never a
    guessed value. Never raises.
    """
    if role_config is None:
        return None
    try:
        from src.backends.llama_server import resolve_sampler_params

        return resolve_sampler_params(role_config, request)
    except Exception:  # noqa: BLE001 - a label must never break dispatch
        return None


def _build_tap_metadata(
    request: Any,
    *,
    role: str,
    backend_url: str,
    port: int | None,
    task_id: str | None,
    parent_request_id: str | None = None,
    context_trial_id: Any = None,
    context_batch_id: Any = None,
    chat_payload: Any = None,
    role_config: Any = None,
) -> dict[str, Any]:
    parent_request_id = parent_request_id or _metadata_from_request_or_env(
        request,
        ("parent_request_id", "request_id"),
        ("ORCHESTRATOR_REQUEST_ID", "AUTOPILOT_REQUEST_ID"),
    )
    request_id = _metadata_from_request_or_env(
        request,
        ("inference_request_id",),
        ("ORCHESTRATOR_INFERENCE_REQUEST_ID", "AUTOPILOT_INFERENCE_REQUEST_ID"),
    )
    if not request_id:
        base = parent_request_id or task_id
        request_id = f"{base}:{uuid.uuid4().hex[:8]}" if base else None
    trial_id = _metadata_from_request_or_env(
        request,
        ("trial_id", "trial", "current_trial"),
        ("ORCHESTRATOR_TRIAL_ID", "AUTOPILOT_TRIAL_ID", "GEPA_TRIAL_ID"),
    )
    if trial_id in (None, ""):
        trial_id = context_trial_id
    batch_id = _metadata_from_request_or_env(
        request,
        ("batch_id", "concurrency_batch_id", "eval_batch_id"),
        ("ORCHESTRATOR_BATCH_ID", "AUTOPILOT_BATCH_ID", "GEPA_BATCH_ID"),
    )
    if batch_id in (None, ""):
        batch_id = context_batch_id
    meta = {
        "request_id": request_id,
        "parent_request_id": parent_request_id,
        "task_id": task_id or getattr(request, "task_id", None),
        "trial_id": trial_id,
        "batch_id": batch_id,
        "batch_placement_mode": getattr(request, "batch_placement_mode", "auto"),
        "role": role,
        "backend_url": backend_url,
        "port": port,
        "request_constraints": _request_constraints(request, chat_payload),
    }
    sampler = _resolved_sampler(role_config, request)
    if sampler is not None:
        meta["sampler"] = sampler
    return meta


def _request_chat_payload(owner: Any) -> dict[str, Any] | None:
    """HS-4 P0.1: structured /v1 client-tool-mode payload bound to this call."""
    getter = getattr(owner, "get_request_chat_payload", None)
    payload = getter() if callable(getter) else None
    return payload if isinstance(payload, dict) else None


def _request_trace_keys(owner: Any) -> dict[str, Any]:
    """HS-4 P0.2: typed /v1 request keys to stamp onto the inference trace."""
    getter = getattr(owner, "get_request_trace_keys", None)
    keys = getter() if callable(getter) else None
    return dict(keys) if isinstance(keys, dict) else {}


def _model_fallback_grace_s() -> float:
    """Grace budget (s) for model-fallback after the deadline expires."""
    try:
        val = float(os.environ.get("ORCHESTRATOR_MODEL_FALLBACK_GRACE_S", "45.0"))
    except ValueError:
        return 45.0
    if not math.isfinite(val):
        return 45.0
    return min(max(val, 0.0), 120.0)


class InferenceMixin:
    """Mixin for real inference methods."""

    # HARNESS-PHASE-SAMPLER-SEAM-1: opt-in; None or enabled=False changes nothing.
    phase_sampler: PhaseSamplerConfig | None = None

    def _stage_serving_caller(
        self, role: str, request: Any, backend_url: str | None, port: int | None
    ) -> None:
        """Stage this call's caller identity for the per-call serving record.

        Called BEFORE the inference / region lock is taken, so the recorded
        ``queue.pre_dispatch_wait_ms`` is the time this call spent queued. Never
        raises (``src/backends/serving_calls.py``).
        """
        try:
            meta = _build_tap_metadata(
                request,
                role=role,
                backend_url=backend_url or "",
                port=port,
                task_id=self.get_request_task_id(),
                parent_request_id=(
                    self.get_request_id() if hasattr(self, "get_request_id") else None
                ),
                context_trial_id=(
                    self.get_request_trial_id() if hasattr(self, "get_request_trial_id") else None
                ),
                context_batch_id=(
                    self.get_request_batch_id() if hasattr(self, "get_request_batch_id") else None
                ),
            )
            getter = getattr(self, "get_request_session_id", None)
            meta["session_id"] = getter() if callable(getter) else None
            getter = getattr(self, "get_request_workload_class", None)
            meta["workload_class"] = getter() if callable(getter) else None
            getter = getattr(self, "get_request_priority", None)
            meta["priority"] = getter() if callable(getter) else None
            trace_keys = _request_trace_keys(self)
            meta["trace_keys"] = trace_keys or None
            client_class = trace_keys.get("x_client_class")
            if isinstance(client_class, str) and client_class:
                # Only an explicit typed request tag is a client-class claim.
                # Scheduler workload and process-wide client id are separate fields.
                meta["client_class"] = client_class
                meta["client_class_provenance"] = "caller_supplied:x_client_class"
            meta["client"] = os.environ.get("ORCHESTRATOR_CLIENT_ID") or None
            serving_calls.stage_caller(**meta)
        except Exception:
            pass

    def _refuse_if_role_parked(self, role: str) -> None:
        """Raise ``RoleParkedError`` (and request a preempt) for a parked role."""
        from src.runtime import gpu_window

        backend_url = (
            _primary_url(self.server_urls.get(role, ""))
            if getattr(self, "server_urls", None)
            else ""
        )
        request_id = None
        for getter_name in ("get_request_id", "get_request_task_id"):
            getter = getattr(self, getter_name, None)
            if callable(getter):
                try:
                    request_id = getter() or None
                except Exception:
                    request_id = None
                if request_id:
                    break
        gpu_window.refuse_if_parked(
            role,
            _extract_port(backend_url) if backend_url else None,
            request_id=request_id,
            base_url=backend_url or None,
            caller={"source": "primitives", "role": role, "request_id": request_id},
        )

    def _set_last_inference_meta(self, meta: dict[str, Any]) -> None:
        """Record this call's metadata on BOTH channels (TD-21.21 coordinator fix).

        `self._last_inference_meta` is the long-standing plain attribute every existing
        consumer (`graph/helpers.py`, `typed_decisions/*`, `chat_pipeline/telemetry.py`,
        `chat_delegation.py`, ...) already reads -- kept unchanged so none of them regress.
        `self._last_inference_meta_ctx` is the per-call-safe `contextvars.ContextVar`
        counterpart (`src/llm_primitives/primitives.py`): a concurrent call against this same
        (often SHARED) primitives instance runs in its OWN copied context
        (`asyncio.to_thread`/`asyncio.Task` each `contextvars.copy_context()` at creation), so
        it can only ever mutate its OWN copy of this var, never this one. Every site that used
        to write `self._last_inference_meta = {...}` directly now goes through this one method
        so a future call site cannot add a 6th assignment that forgets the ContextVar half.
        """
        self._last_inference_meta = meta
        self._last_inference_meta_ctx.set(meta)

    def _resolve_chunk_sink(
        self, on_chunk: Callable[[str], None] | None
    ) -> Callable[[str], None] | None:
        """Resolve an explicit per-call chunk sink or fall back to the request ContextVar."""
        if on_chunk is not None:
            return on_chunk
        getter = getattr(self, "get_chunk_sink", None)
        return getter() if callable(getter) else None

    def _real_call(
        self,
        prompt: str,
        role: str,
        n_tokens: int = -1,
        stop_sequences: list[str] | None = None,
        json_schema: dict | None = None,
        grammar: str | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        n_probs: int | None = None,
        post_sampling_probs: bool = False,
        on_chunk: Callable[[str], None] | None = None,
        disable_repetition_guard: bool = False,
        pin_slot: bool = False,
    ) -> str:
        """Make a real inference call via CachingBackend or legacy ModelServer.

        Args:
            prompt: The full prompt.
            role: The role determining which model to use.
            n_tokens: Maximum tokens to generate.
            stop_sequences: Optional stop sequences to halt generation.
            json_schema: Optional JSON schema to constrain output structure.
            grammar: Optional GBNF grammar for constrained generation.
            temperature: Optional explicit decode temperature override.
            seed: Optional explicit deterministic decode seed.
            top_p: Optional explicit nucleus sampling override.
            top_k: Optional explicit top-k sampling override.
            n_probs: Optional llama.cpp top-k token probability capture.
            disable_repetition_guard: Skip only the repetition guard when
                explicitly True; cancellation and early stopping remain active.
            post_sampling_probs: When True, the n_probs top-k is captured
                AFTER the full sampler chain (grammar mask included).

        Returns:
            Model response.

        Raises:
            RuntimeError: If no backend configured for this role.
        """
        from src.backends.repl_thinking_budget import cap_generation_tokens

        on_chunk = self._resolve_chunk_sink(on_chunk)
        n_tokens = cap_generation_tokens(n_tokens)
        # Parked role (GPU lent to AutoKernel, src/runtime/gpu_window.py): refuse
        # FIRST — before the contention gate, role semaphore and region locks — so
        # the caller gets an explicit role_parked error in microseconds, not a
        # queue wait followed by connection-refused. llm_call turns the raise into
        # the in-band ``[ERROR: role_parked: ...]`` sentinel (a /chat infra failure,
        # 503 via _annotate_error). Not parked = one cached stat.
        role = get_strict_solo_role() or role
        self._refuse_if_role_parked(role)

        # Cross-role contention gate (Phase B of cross-role-bw-aware-routing).
        # MUST run BEFORE _acquire_role — the per-role semaphore would hide
        # an admitted request from the active-decode snapshot during its wait.
        # ContentionDenied surfaces as 503 + Retry-After at the chat route.
        from src.scheduling.contention_gate import (
            _DEFAULT_BACKGROUND_WAIT_MS,
            _DEFAULT_FOREGROUND_WAIT_MS,
            ContentionDenied,
            get_gate,
        )
        from src.scheduling.contention import TrafficClass, shape_aware_contention_enabled

        priority = (
            self.get_request_priority() if hasattr(self, "get_request_priority") else "interactive"
        )
        traffic_class = (
            TrafficClass.BACKGROUND
            if str(priority).lower() == "background"
            else TrafficClass.FOREGROUND_INTERACTIVE
        )
        max_wait_ms = (
            self.get_max_queue_wait_ms() if hasattr(self, "get_max_queue_wait_ms") else None
        )
        workload_class = (
            self.get_request_workload_class()
            if hasattr(self, "get_request_workload_class")
            else "interactive"
        )
        wait_budget_ms = max_wait_ms
        if wait_budget_ms is None:
            wait_budget_ms = (
                _DEFAULT_BACKGROUND_WAIT_MS
                if traffic_class == TrafficClass.BACKGROUND
                else _DEFAULT_FOREGROUND_WAIT_MS
            )

        backend = self._backends.get(role) if hasattr(self, "_backends") else None
        backend_url = _primary_url(self.server_urls.get(role, "")) if self.server_urls else ""
        direct_native_lock = (
            _direct_native_batch_lock_spec(self, role, backend_url)
            if backend is not None and not _backend_manages_region_locks(backend)
            else None
        )
        defer_to_dispatch = (
            backend is not None
            and shape_aware_contention_enabled()
            and (_backend_manages_region_locks(backend) or direct_native_lock is not None)
        )
        if not defer_to_dispatch and get_strict_solo_role() not in STRICT_SOLO_LITERAL_ROLES:
            gate = get_gate()
            decision = gate.admit(role, traffic_class, max_wait_ms)
            # BRIDGE RESIDUAL 1 — observational only, after the verdict.
            gate_observation.record(
                admitted=decision.admitted,
                decision=getattr(decision.decision, "value", str(decision.decision)),
                waited_s=decision.waited_s,
                blocking_roles=list(decision.blocking_roles or []),
                reason=decision.reason,
                role=role,
            )
            if not decision.admitted:
                raise ContentionDenied(
                    f"contention gate denied role={role} class={traffic_class.value}: {decision.reason}",
                    role=role,
                    workload_class=str(workload_class or "interactive"),
                    wait_budget_ms=wait_budget_ms,
                    failure_class="admission_denied",
                    code="contention_gate_timeout",
                )

        acquire = getattr(self, "_acquire_role", None)
        if acquire:
            with acquire(role):
                return self._real_call_impl(
                    prompt,
                    role,
                    n_tokens,
                    stop_sequences,
                    json_schema=json_schema,
                    grammar=grammar,
                    temperature=temperature,
                    seed=seed,
                    top_p=top_p,
                    top_k=top_k,
                    n_probs=n_probs,
                    post_sampling_probs=post_sampling_probs,
                    on_chunk=on_chunk,
                    **({"pin_slot": True} if pin_slot else {}),
                    **(
                        {"disable_repetition_guard": True}
                        if disable_repetition_guard is True
                        else {}
                    ),
                )
        return self._real_call_impl(
            prompt,
            role,
            n_tokens,
            stop_sequences,
            json_schema=json_schema,
            grammar=grammar,
            temperature=temperature,
            seed=seed,
            top_p=top_p,
            top_k=top_k,
            n_probs=n_probs,
            post_sampling_probs=post_sampling_probs,
            on_chunk=on_chunk,
            **({"pin_slot": True} if pin_slot else {}),
            **({"disable_repetition_guard": True} if disable_repetition_guard is True else {}),
        )

    def _real_call_impl(
        self,
        prompt: str,
        role: str,
        n_tokens: int = -1,
        stop_sequences: list[str] | None = None,
        json_schema: dict | None = None,
        grammar: str | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        n_probs: int | None = None,
        post_sampling_probs: bool = False,
        on_chunk: Callable[[str], None] | None = None,
        disable_repetition_guard: bool = False,
        pin_slot: bool = False,
    ) -> str:
        """Internal real call implementation (no concurrency gating)."""
        on_chunk = self._resolve_chunk_sink(on_chunk)
        # Content-addressable cache check
        from src.features import features as _get_features

        cache = getattr(self, "_content_cache", None)
        cache_key = None
        if (
            cache is not None
            and get_strict_solo_role() not in STRICT_SOLO_LITERAL_ROLES
            and _get_features().content_cache
            and disable_repetition_guard is not True
            and not pin_slot
            and stop_sequences is None
            and n_probs is None
            and _request_chat_payload(self) is None
            and on_chunk is None
        ):
            from src.llm_cache import ContentAddressableCache

            from src.backends.repl_thinking_budget import current_budget

            sampling_key = _sampling_cache_key(
                temperature=temperature,
                seed=seed,
                top_p=top_p,
                top_k=top_k,
                thinking_budget=current_budget(),
            )
            if self.phase_sampler is not None:
                sampling_key += self.phase_sampler.cache_key()
            cache_key = ContentAddressableCache.make_key(
                prompt,
                role,
                n_tokens,
                model_hash=getattr(self, "_model_hash", ""),
                sampling_key=sampling_key,
            )
            # A legacy text-only entry has no measurement warrant. Recompute it;
            # never convert a previous estimate into server-reported usage.
            from .usage import NATIVE_OUTPUT_SOURCES, token_count

            cached = cache.get_entry(cache_key)
            usage = (
                cached.metadata.get("usage")
                if cached is not None and isinstance(cached.metadata, dict)
                else None
            )
            if (
                isinstance(usage, dict)
                and usage.get("provenance") == "server_reported"
                and cache.verifies_native_usage(cache_key, cached)
            ):
                prompt_count = token_count(usage.get("prompt_tokens"))
                completion_count = token_count(usage.get("completion_tokens"))
                if (
                    prompt_count is not None
                    and completion_count is not None
                    and (n_tokens <= 0 or completion_count <= n_tokens)
                    and isinstance(usage.get("native_source"), str)
                    and usage["native_source"] in NATIVE_OUTPUT_SOURCES
                    and isinstance(usage.get("finish_reason"), str)
                    and isinstance(usage.get("server_call_id"), str)
                    and usage["server_call_id"]
                ):
                    ledger = self._get_usage_ledger()
                    ledger.finish(
                        ledger.begin(role, parent_call_id=self._usage_parent_ctx.get()),
                        prompt_tokens=prompt_count,
                        completion_tokens=completion_count,
                        cached_tokens=usage.get("cached_tokens"),
                        provenance="cached_replay_of_server_reported",
                        source="content_cache",
                        finish_reason=usage["finish_reason"],
                        replay_of_call_id=usage["server_call_id"],
                    )
                    self._set_last_inference_meta(
                        {
                            "role": role,
                            "transport": "content_cache",
                            "guard_fired": False,
                            "tokens": completion_count,
                            "output_tokens_reported": completion_count,
                            "prompt_tokens": prompt_count,
                            "usage_provenance": "cached_replay_of_server_reported",
                            "cached_prompt_tokens": usage.get("cached_tokens"),
                            "completion_reason": usage["finish_reason"],
                        }
                    )
                    # Replayed logical usage is charged only to the request
                    # ledger. No model decoded tokens during this cache hit.
                    self._record_request_prompt_tokens(prompt_count)
                    self._record_request_output_tokens(completion_count, "content_cache")
                    return cached.response

        result = None
        streamed_chunks = 0

        def _forward_chunk(content: str) -> None:
            nonlocal streamed_chunks
            if on_chunk is not None:
                streamed_chunks += 1
                on_chunk(content)

        def _call_on(target_role: str) -> str:
            return self._real_call_single(
                prompt,
                target_role,
                n_tokens,
                stop_sequences,
                json_schema=json_schema,
                grammar=grammar,
                temperature=temperature,
                seed=seed,
                top_p=top_p,
                top_k=top_k,
                n_probs=n_probs,
                post_sampling_probs=post_sampling_probs,
                on_chunk=_forward_chunk if on_chunk is not None else None,
                **({"pin_slot": True} if pin_slot else {}),
                **({"disable_repetition_guard": True} if disable_repetition_guard is True else {}),
            )

        # RTG-W27-PREFIX-LEN-ROUTER: pre-call prompt-length fit check and
        # ordered cross-role fallback BEFORE any HTTP dispatch (0 HTTP 400s).
        # Flag OFF → returns `role` untouched with zero overhead.
        effective_role = self._preflight_prefix_len_route(prompt, role, n_tokens)

        try:
            result = _call_on(effective_role)
        except ContextOverflowError as overflow:
            if streamed_chunks:
                # A second generation after visible partial output would splice
                # two answers into one client stream. Preserve the typed failure.
                raise
            solo = get_strict_solo_role() is not None
            if solo and overflow.kind != ContextOverflowError.POOL_EXHAUSTED:
                raise
            # MUST precede `except RuntimeError` (ContextOverflowError is one):
            # same-tier model fallback is the wrong remedy for a request that
            # does not fit, and it would mask the typed error.
            from src.backends.context_limits import context_overflow_roles

            from .context_recovery import recover_context_overflow

            server_urls = getattr(self, "server_urls", None) or {}
            backends = getattr(self, "_backends", None) or {}
            # Only reroute to roles this primitives instance can actually call.
            reroute_candidates = [
                r
                for r in (() if solo else context_overflow_roles())
                if r in backends or getattr(self, "model_server", None) is not None
            ]
            result = recover_context_overflow(
                overflow,
                prompt=prompt,
                role=effective_role,
                call=_call_on,
                reroute_candidates=reroute_candidates,
                urls_for_role=(lambda r: server_urls.get(r)) if server_urls else None,
                deadline_s=self.get_request_deadline_s()
                if hasattr(self, "get_request_deadline_s")
                else None,
                cancel_check=self.get_request_cancel_check()
                if hasattr(self, "get_request_cancel_check")
                else None,
            )
        except RuntimeError as primary_error:
            from src.backends.native_tool_parse import NativeToolParseLoss

            if isinstance(primary_error, NativeToolParseLoss):
                raise
            if streamed_chunks:
                raise
            # Model fallback: try same-tier alternatives on infrastructure failure
            if get_strict_solo_role() is not None or not _get_features().model_fallback:
                raise
            # Local region-admission queue wait is not an unreachable backend;
            # switching roles would only burn grace time with a mismatched prompt.
            _err_text = str(primary_error)
            if _is_local_queue_timeout(_err_text):
                raise

            from src.roles import get_fallback_roles

            fallback_roles = get_fallback_roles(role)
            if not fallback_roles:
                raise

            # Classify the failure
            reason = "unknown"
            if self.health_tracker:
                reason = self.health_tracker.classify_failure(primary_error)

            log = logging.getLogger(__name__)
            cancel_check = (
                self.get_request_cancel_check()
                if hasattr(self, "get_request_cancel_check")
                else None
            )
            if cancel_check is not None and cancel_check():
                raise
            grace_s = _model_fallback_grace_s()
            deadline_ctx = getattr(self, "_request_deadline_s_ctx", None)
            for fallback_role in fallback_roles:
                fb_role_str = str(fallback_role)
                log.warning(
                    "Model fallback: %s → %s (reason: %s)",
                    role,
                    fb_role_str,
                    reason,
                )
                orig_deadline = (
                    self.get_request_deadline_s()
                    if hasattr(self, "get_request_deadline_s")
                    else None
                )
                token = None
                if (
                    grace_s > 0
                    and deadline_ctx is not None
                    and orig_deadline is not None
                    and orig_deadline - time.perf_counter() < grace_s
                ):
                    token = deadline_ctx.set(time.perf_counter() + grace_s)
                try:
                    fb_result = _call_on(fb_role_str)
                except (RuntimeError, AdmissionDenied):
                    if streamed_chunks:
                        # Never splice a later fallback answer after this
                        # fallback has exposed any part of its own response.
                        raise
                    continue
                finally:
                    if token is not None:
                        deadline_ctx.reset(token)
                if isinstance(fb_result, str) and fb_result.startswith("[ERROR:"):
                    continue
                result = fb_result
                break
            else:
                # All fallbacks failed
                raise primary_error

        # Store in content cache on success
        if result is not None and cache_key is not None and cache is not None:
            from .usage import NATIVE_OUTPUT_SOURCES, token_count

            meta = self.get_last_inference_meta() or {}
            prompt_count = token_count(meta.get("prompt_tokens"))
            completion_count = token_count(meta.get("output_tokens_reported"))
            if (
                prompt_count is not None
                and completion_count is not None
                and isinstance(meta.get("output_tokens_source"), str)
                and meta["output_tokens_source"] in NATIVE_OUTPUT_SOURCES
                and not meta.get("usage_censored")
            ):
                native_usage = {
                    "prompt_tokens": prompt_count,
                    "completion_tokens": completion_count,
                    "provenance": "server_reported",
                    "native_source": meta["output_tokens_source"],
                    "cached_tokens": token_count(meta.get("cached_prompt_tokens")),
                    "server_call_id": meta.get("usage_call_id"),
                    "finish_reason": str(meta.get("completion_reason") or "unknown"),
                }
                cache.put(cache_key, result, metadata={"role": role, "usage": native_usage})
                cache._remember_native_usage(cache_key, result, native_usage)

        return result

    def _preflight_prefix_len_route(
        self,
        prompt: str,
        role: str,
        n_tokens: int,
    ) -> str:
        """Pre-call fit check + ordered fallback across heterogeneous instances and roles.

        Active only when ``features().prefix_len_router`` is True. Checks Tier 0
        (all instances of ``role``) followed by ordered Tier 1+ fallback roles
        (``context_overflow_roles()`` present on this primitives instance).
        Raises ``ContextOverflowError(..., source="prefix_len_router")`` when
        known slot limits prove NO candidate can fit (preventing HTTP 400).
        """
        if get_strict_solo_role() is not None:
            return role

        from src.backends.prefix_len_router import (
            SlotCandidate,
            extract_request_prompt_text,
            get_prefix_len_router,
            prefix_len_router_enabled,
        )

        if not prefix_len_router_enabled():
            return role

        from src.backends.context_limits import (
            context_overflow_roles,
            get_context_limit_resolver,
            split_urls,
        )

        resolver = get_context_limit_resolver()
        router = get_prefix_len_router()
        server_urls = getattr(self, "server_urls", None) or {}
        backends = getattr(self, "_backends", None) or {}
        health_tracker = getattr(self, "health_tracker", None)
        chat_payload = _request_chat_payload(self)
        prompt_text = extract_request_prompt_text(
            {"chat_payload": chat_payload, "prompt": prompt} if chat_payload is not None else None,
            prompt=prompt,
        )

        ordered_roles: list[str] = [role]
        for fallback_role in context_overflow_roles():
            if fallback_role == role or fallback_role in ordered_roles:
                continue
            if (
                fallback_role in backends
                or fallback_role in server_urls
                or getattr(self, "model_server", None) is not None
            ):
                ordered_roles.append(fallback_role)

        candidates: list[SlotCandidate] = []
        any_known_limit = False
        for tier_idx, cand_role in enumerate(ordered_roles):
            raw_urls = server_urls.get(cand_role)
            urls = split_urls(raw_urls) if raw_urls else resolver.urls_for_role(cand_role)
            for priority, url in enumerate(urls):
                limit = resolver.limit_for_url(url)
                n_ctx = limit.per_request_n_ctx if limit is not None else None
                if n_ctx is not None:
                    any_known_limit = True
                healthy = True
                if health_tracker is not None:
                    try:
                        healthy = bool(health_tracker.is_available(url))
                    except Exception:
                        healthy = True
                max_conc = (limit.total_slots or 1) if limit is not None else 1
                candidates.append(
                    SlotCandidate(
                        instance_id=url,
                        role=cand_role,
                        n_ctx=n_ctx,
                        url=url,
                        tier=tier_idx,
                        priority=priority,
                        in_flight=0,
                        max_concurrency=max(1, int(max_conc)),
                        healthy=healthy,
                    )
                )

        if not candidates or not any_known_limit:
            return role

        decision = router.route(
            candidates,
            prompt=prompt_text,
            max_tokens=n_tokens,
            primary_role=role,
            record_prefix=False,
        )
        if not decision.admitted or decision.selected is None:
            raise router.to_overflow_error(decision, role=role)

        target_role = decision.selected.role
        if target_role != role:
            log.warning(
                "PrefixLenRouter pre-call fallback: %s -> %s "
                "(required=%d tokens, target_url=%s, target_n_ctx=%s, affinity=%.3f)",
                role,
                target_role,
                decision.required_tokens,
                decision.selected.url,
                decision.selected.n_ctx,
                decision.cache_affinity,
            )
            # Single-instance fallback backends (e.g. CachingBackend for ingest_long_context)
            # do not pass through ConcurrencyAwareBackend/RoundRobinBackend, so record prefix here.
            target_backend = backends.get(target_role)
            if target_backend is not None and not hasattr(target_backend, "_prefix_len_router"):
                router.record_dispatch(decision.selected.instance_id, prompt=prompt_text)
        else:
            role_backend = backends.get(role)
            if role_backend is not None and not hasattr(role_backend, "_prefix_len_router"):
                router.record_dispatch(decision.selected.instance_id, prompt=prompt_text)

        return target_role

    def _real_call_single(
        self,
        prompt: str,
        role: str,
        n_tokens: int = -1,
        stop_sequences: list[str] | None = None,
        json_schema: dict | None = None,
        grammar: str | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        n_probs: int | None = None,
        post_sampling_probs: bool = False,
        on_chunk: Callable[[str], None] | None = None,
        disable_repetition_guard: bool = False,
        pin_slot: bool = False,
    ) -> str:
        """Execute a single inference call against one role's backend."""
        on_chunk = self._resolve_chunk_sink(on_chunk)
        # Try CachingBackend first (RadixAttention)
        backend = self._backends.get(role)
        if backend is not None:
            return self._call_caching_backend(
                backend,
                prompt,
                role,
                n_tokens,
                stop_sequences,
                json_schema=json_schema,
                grammar=grammar,
                temperature=temperature,
                seed=seed,
                top_p=top_p,
                top_k=top_k,
                n_probs=n_probs,
                post_sampling_probs=post_sampling_probs,
                on_chunk=on_chunk,
                **({"pin_slot": True} if pin_slot else {}),
                **({"disable_repetition_guard": True} if disable_repetition_guard is True else {}),
            )

        raise RuntimeError(f"No backend configured for role '{role}'")

    @_with_kv_preemption
    def _call_caching_backend(
        self,
        backend: Any,
        prompt: str,
        role: str,
        n_tokens: int = -1,
        stop_sequences: list[str] | None = None,
        json_schema: dict | None = None,
        grammar: str | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        n_probs: int | None = None,
        post_sampling_probs: bool = False,
        on_chunk: Callable[[str], None] | None = None,
        disable_repetition_guard: bool = False,
        pin_slot: bool = False,
    ) -> str:
        """Call a CachingBackend with RadixAttention prefix caching.

        Args:
            backend: CachingBackend instance.
            prompt: The full prompt.
            role: The role name.
            n_tokens: Maximum tokens to generate.
            stop_sequences: Optional stop sequences to halt generation.
            json_schema: Optional JSON schema to constrain output structure.
            grammar: Optional GBNF grammar for constrained generation.
            post_sampling_probs: When True, the n_probs top-k is captured
                AFTER the full sampler chain (grammar mask included) instead
                of the default pre-sampling raw logits (TD-1d.2).

        Returns:
            Model response.
        """
        from src.model_server import InferenceRequest

        on_chunk = self._resolve_chunk_sink(on_chunk)
        role_config = _role_config_for_backend(getattr(self, "registry", None), role)

        from src.config import get_config

        role_timeout = (
            get_config().timeouts.role_timeouts_dict().get(role, self.config.call_timeout)
        )
        role_timeout = self._clamp_timeout_to_request_budget(role_timeout)

        chat_payload = _request_chat_payload(self)
        # RI-23: per-call thinking-off override (chat_completions_roles.thinking_off();
        # None unless thinking_roles_chat_lane is on and the caller asked).
        from src.chat_completions_roles import current_chat_template_kwargs_override

        ctk_override = current_chat_template_kwargs_override()
        from src.backends.repl_thinking_budget import current_budget, current_thinking_controls

        _explicit_think = current_thinking_controls().get("enable_thinking")
        if isinstance(_explicit_think, bool):
            ctk_override = {**(ctk_override or {}), "enable_thinking": _explicit_think}

        thinking_budget = current_budget()
        reasoning_kwargs = {}
        from src.features import features

        if features().reasoning_level_routing_action:
            from src.backends.repl_thinking_budget import current_thinking_controls
            from src.routing.reasoning_action import (
                apply_reasoning_action_if_enabled,
                load_physical_models,
            )

            # Explicit caller controls take precedence over a routing default.
            if ctk_override is None and thinking_budget is None and not current_thinking_controls():
                try:
                    matches = [
                        model.model_id for model in load_physical_models() if role in model.roles
                    ]
                    if len(matches) == 1:
                        reasoning_kwargs = apply_reasoning_action_if_enabled(
                            {}, model_id=matches[0], enabled=True
                        )
                except (ValueError, OSError):
                    log.warning("Reasoning action unavailable for role %s", role, exc_info=True)
        request = InferenceRequest(
            role=role,
            prompt=prompt,
            n_tokens=n_tokens,
            timeout=role_timeout,
            stop_sequences=stop_sequences,
            cache_prompt=True if pin_slot else self.cache_prompt,
            slot_id=0 if pin_slot else None,
            pin_slot=pin_slot,
            temperature=temperature,
            seed=seed,
            top_p=top_p,
            top_k=top_k,
            json_schema=json_schema,
            grammar=grammar,
            n_probs=n_probs,
            post_sampling_probs=post_sampling_probs,
            # HS-4 P0.1: only passed when set, so the default request is
            # constructed exactly as before.
            **({"chat_payload": chat_payload} if chat_payload is not None else {}),
            **({"chat_template_kwargs": ctk_override} if ctk_override is not None else {}),
            **({"thinking_budget": thinking_budget} if thinking_budget is not None else {}),
            **reasoning_kwargs,
        )
        # A structured chat payload is templated server-side, so `prompt` cannot
        # tell us the reasoning state: leave its sampling alone.
        phase_cfg = self.phase_sampler
        if phase_cfg is not None and phase_cfg.enabled and chat_payload is None:
            state = PhaseSamplerState(phase_cfg, prompt, temperature)
            fields = apply_phase_sampler_payload({"temperature": temperature}, phase_cfg, state)
            request.temperature = fields["temperature"]
        # Dynamic attrs consumed by ConcurrencyAwareBackend's dispatch-time
        # placement-aware contention gate. The local dataclass has no slots.
        request.request_priority = self.get_request_priority()
        request.workload_class = self.get_request_workload_class()
        request.batch_placement_mode = self.get_batch_placement_mode()
        request.batch_id = self.get_request_batch_id()
        request.max_queue_wait_ms = self.get_max_queue_wait_ms()
        request.session_id = self.get_request_session_id()
        request.task_id = self.get_request_task_id()
        request.parent_request_id = self.get_request_id()
        request.inference_request_id = (
            f"{request.parent_request_id or request.task_id}:{uuid.uuid4().hex[:8]}"
            if (request.parent_request_id or request.task_id)
            else uuid.uuid4().hex
        )
        kv_caller = _kv_caller.get()
        if kv_caller is not None:
            request.inference_request_id = kv_caller.request_id
        # Clamp max_tokens to the role's real per-request context before
        # dispatch, so a prompt that fits but whose budget does not comes back
        # as an explicit context_limit, not a silent finish_reason=length.
        max_tokens_clamp = None
        try:
            from src.backends.context_limits import get_context_limit_resolver
            from src.backends.prefix_len_router import prefix_len_router_enabled

            _resolver = get_context_limit_resolver()
            _role_urls = (self.server_urls or {}).get(role) if self.server_urls else None
            # When prefix_len_router is on, heterogeneous roles steer wide prompts
            # to wider instances (:8080/:8180 64k instead of :8070 16k), so clamp
            # against the widest instance limit rather than the narrowest.
            _clamp_limit = (
                _resolver.max_limit_for_role(role, _role_urls)
                if prefix_len_router_enabled()
                else _resolver.limit_for_role(role, _role_urls)
            )
            clamped, max_tokens_clamp = _clamp_max_tokens(prompt, n_tokens, _clamp_limit)
        except Exception:
            _clamp_limit = None
            clamped, max_tokens_clamp = n_tokens, None
        # Per-request cap: when the model's trained context (config ctx_max), not
        # the server, sets the limit (unified -c above n_ctx_train), the server
        # would accept the prompt, so refuse it here — never dispatched, typed
        # like the server's own 400 so context recovery reroutes/compacts it.
        _cap_refusal = _request_cap_refusal(prompt, _clamp_limit)
        if _cap_refusal is not None:
            raise ContextOverflowError(
                f"context overflow (per-request cap) on role {role}: ~{_cap_refusal} prompt "
                f"tokens exceed the model's per-request limit {_clamp_limit.per_request_n_ctx} "
                f"(server slot n_ctx {_clamp_limit.slot_n_ctx}); never dispatched",
                kind=ContextOverflowError.REQUEST_TOO_LARGE,
                role=role,
                backend_url=getattr(_clamp_limit, "url", "") or "",
                n_prompt_tokens=_cap_refusal,
                n_ctx=_clamp_limit.per_request_n_ctx,
                source="request_cap",
            )
        if max_tokens_clamp is not None:
            log.warning(
                "max_tokens clamped for role=%s: %d -> %d (per-request n_ctx %d, ~%d prompt tokens, %s)",
                role,
                max_tokens_clamp["from"],
                max_tokens_clamp["to"],
                max_tokens_clamp["n_ctx"],
                max_tokens_clamp["prompt_tokens_est"],
                max_tokens_clamp["source"],
            )
            n_tokens = clamped
            request.n_tokens = clamped
            if hasattr(request, "max_tokens"):
                request.max_tokens = clamped
        wants_probabilities = n_probs is not None and int(n_probs) > 0
        # Tool calls and probabilities need the whole batch response. Plain chat
        # can stream for early-stop/cancellation, but keep unobserved chat batched.
        cp = getattr(request, "chat_payload", None)
        batch_only = (
            wants_probabilities
            or (isinstance(cp, dict) and bool(cp.get("tools")))
            or (
                cp is not None
                and on_chunk is None
                and getattr(self, "_early_stop_check", None) is None
            )
        )
        req_started = time.perf_counter()

        # Admission control: reject early if backend queue is full
        # Use primary URL for admission/health tracking (round-robin handled by backend layer)
        backend_url = _primary_url(self.server_urls.get(role, "")) if self.server_urls else ""
        admission = getattr(self, "admission_controller", None)
        cancel_check = self.get_request_cancel_check()
        deadline_s = self.get_request_deadline_s()
        request_priority = self.get_request_priority()

        # UFH14-B1 F1 (D1): the role timeout is a DECODE budget; a long prompt's silent
        # prefill is added on top, derived per server (never a constant), when the
        # derived_prefill_timeout flag is on. Covers every fleet instance the call may
        # land on. NOTE: with a request deadline, _clamp_timeout_to_request_budget at
        # dispatch returns the REMAINING budget whatever the input, so this only
        # changes calls WITHOUT a deadline; deadlined calls (interactive and extended
        # eval/task_root alike) are byte-identical and get only the record block.
        prefill_allowance = _prefill_allowance(
            self.server_urls.get(role, "") if self.server_urls else "", prompt
        )
        prefill_timeout_raised = False
        if (
            prefill_allowance
            and prefill_allowance.get("allowance_s")
            and _derived_prefill_timeout_enabled()
        ):
            request.timeout = int(request.timeout or self.config.call_timeout) + int(
                prefill_allowance["allowance_s"]
            )
            prefill_timeout_raised = deadline_s is None
        # HSF-3: the native backend-admission boundary. This is not frontend
        # arrival, and is recorded only on records produced after this hook.
        enqueue_ts_epoch = time.time()
        lease = AdmissionLease()
        lifecycle_token = None
        from src.runtime.live_telemetry import (
            bind_lifecycle_context,
            emit_lifecycle_transition,
            reset_lifecycle_context,
        )

        prompt_usage_attempt = None
        output_usage_attempt = None
        try:
            self._acquire_admissions(
                lease,
                role=role,
                prompt=prompt,
                n_tokens=n_tokens,
                request=request,
                backend_url=backend_url,
                admission=admission,
                request_priority=request_priority,
                deadline_s=deadline_s,
                cancel_check=cancel_check,
            )

            # WP-12 fleet layer: a fleet-shared backend records health per
            # DISPATCHED endpoint itself (one circuit per fleet port).
            fleet_managed = bool(getattr(backend, "fleet_health_managed", False))
            lifecycle_identity = {
                "request_id": request.inference_request_id,
                "task_id": request.task_id,
                "batch_id": request.batch_id,
                "role": role,
                "model": getattr(getattr(role_config, "model", None), "name", None),
                "port": _extract_port(backend_url),
            }
            lifecycle_token = bind_lifecycle_context(**lifecycle_identity)

            # Circuit breaker: fast-fail if backend is known to be down
            if backend_url and self.health_tracker:
                if fleet_managed:
                    if not backend.any_endpoint_available():
                        raise BackendCircuitOpenError(
                            f"Backend unavailable (circuit open): {backend_url}",
                            backend_url=backend_url,
                            role=role,
                        )
                elif not self.health_tracker.is_available(backend_url):
                    raise BackendCircuitOpenError(
                        f"Backend unavailable (circuit open): {backend_url}",
                        backend_url=backend_url,
                        role=role,
                    )

            from src.inference_lock import inference_lock

            can_stream = False
            guard_fired = False
            _cb_port = _extract_port(backend_url)
            # Phase 3 of per-region-lock migration (2026-05-22): while the
            # feature flag is on, ConcurrencyAwareBackend takes precise locks
            # internally for multi-instance pools. Direct single-instance
            # CachingBackend roles (architect_general — the full-CPU :8074
            # instance since the 2026-09-27 swap —, architect_critic, worker_vision) still
            # need an external idx=0 region lock; otherwise they can stream
            # without appearing in /proc/locks or the contention gate snapshot.
            _per_region_on = _per_region_locks_enabled()
            direct_region_metadata: dict[str, Any] = {}
            if get_strict_solo_role() in STRICT_SOLO_LITERAL_ROLES:
                lock_ctx = contextlib.nullcontext()
            elif backend_url and _per_region_on and not _backend_manages_region_locks(backend):
                from src.runtime.cpu_region_lock import cpu_region_lock_for_instance
                from src.runtime.instance_topology import topology_instance_for_port

                resolved_topology = topology_instance_for_port(_cb_port or 0)
                lock_role, lock_idx = resolved_topology or (role, 0)
                direct_region_metadata = _direct_region_lock_metadata(
                    role,
                    backend_url,
                    _cb_port,
                    topology_role=lock_role,
                    topology_idx=lock_idx,
                )
                lock_kwargs: dict[str, Any] = {
                    "cancel_check": self.get_request_cancel_check(),
                    "deadline_s": self.get_request_deadline_s(),
                    "request_tag": self.get_request_task_id(),
                }
                direct_native_lock = _direct_native_batch_lock_spec(
                    self,
                    role,
                    backend_url,
                    request=request,
                )
                if direct_native_lock is not None:
                    _native_lock_role, _native_lock_idx, native_width = direct_native_lock
                    lock_kwargs.update(
                        shared=True,
                        capacity=native_width,
                        request_tag=str(
                            getattr(request, "batch_id", "")
                            or self.get_request_task_id()
                            or "interactive"
                        ),
                    )
                lock_ctx = cpu_region_lock_for_instance(lock_role, lock_idx, **lock_kwargs)
            else:
                lock_ctx = (
                    inference_lock(
                        role,
                        cancel_check=self.get_request_cancel_check(),
                        deadline_s=self.get_request_deadline_s(),
                        request_tag=self.get_request_task_id(),
                        port=_cb_port,
                    )
                    if (backend_url and not _per_region_on)
                    else contextlib.nullcontext()
                )

            self._stage_serving_caller(role, request, backend_url, _cb_port)
            serving_calls.annotate_staged(enqueue_ts_epoch=enqueue_ts_epoch)
            _kv_record = lease.admission_record()
            if _kv_record is not None:
                # KVU-15c: the admission decision (credit, its source) rides
                # the serving record as ``kv_admission``, so KVU-15b can compare
                # the credited prefix with the server's ``cache_n``.
                serving_calls.annotate_staged(kv_admission=_kv_record)
            prompt_usage_attempt = self._begin_request_prompt_tokens()
            output_usage_attempt = self._begin_request_output_tokens(role)
            try:
                with lock_ctx:
                    request.timeout = self._clamp_timeout_to_request_budget(request.timeout)
                    if prefill_allowance:
                        _kv_info = lease.admission_record() or {}
                        _note_prefill_budget(
                            prefill_allowance,
                            request.timeout,
                            prefill_tokens_est=(
                                _kv_info.get("prefill_tokens_est")
                                if _kv_info.get("cache_credit_source")
                                else None
                            ),
                            raised=prefill_timeout_raised,
                        )
                    from src.inference_tap import (
                        is_active as _tap_active,
                        should_stream_role as _tap_should_stream_role,
                        tap_section,
                    )

                    tap_enabled = _tap_active() and bool(backend_url)
                    first_output_emitted = False

                    def _emit_first_output(content: str = "") -> None:
                        nonlocal first_output_emitted
                        if first_output_emitted:
                            return
                        if kv_caller is not None:
                            kv_caller.commit()
                        first_output_emitted = True
                        lease.prefill_done()
                        emit_lifecycle_transition(
                            "first_output",
                            details={"content_chars": len(content)},
                        )

                    def _new_observer(tap: Any = None) -> ChunkObserver:
                        def repetition_guard(text: str) -> bool:
                            nonlocal guard_fired
                            if not _detect_streaming_repetition(text):
                                return False
                            guard_fired = True
                            if tap is not None:
                                tap.set_metadata(guard_fired=True)
                            return True

                        # One observer config for every streaming branch (A2-M2):
                        # early stop + repetition guard apply with or without the tap.
                        return ChunkObserver(
                            first_output_cb=_emit_first_output,
                            on_chunk=on_chunk,
                            cancel_check=self.get_request_cancel_check(),
                            tap=tap,
                            early_stop=getattr(self, "_early_stop_check", None),
                            rep_guard=(
                                None
                                if disable_repetition_guard is True
                                or _request_is_grammar_constrained(request)
                                else repetition_guard
                            ),
                        )

                    if not _backend_manages_region_locks(backend):
                        emit_lifecycle_transition(
                            "backend_dispatched",
                            details={
                                "backend_url": backend_url,
                                "topology_role": direct_region_metadata.get("topology_role", role),
                                "instance_idx": direct_region_metadata.get("instance_idx", 0),
                                "instance_shape": direct_region_metadata.get(
                                    "instance_shape", "unknown"
                                ),
                                "batch_placement_mode": getattr(
                                    request, "batch_placement_mode", "auto"
                                ),
                            },
                        )
                    can_stream = hasattr(backend, "infer_stream_text") and not batch_only
                    tap_stream_chunks = tap_enabled and can_stream and _tap_should_stream_role(role)
                    if tap_enabled:
                        tap_metadata = _build_tap_metadata(
                            request,
                            role=role,
                            backend_url=backend_url,
                            port=_cb_port,
                            task_id=self.get_request_task_id(),
                            parent_request_id=(
                                self.get_request_id() if hasattr(self, "get_request_id") else None
                            ),
                            context_trial_id=(
                                self.get_request_trial_id()
                                if hasattr(self, "get_request_trial_id")
                                else None
                            ),
                            context_batch_id=(
                                self.get_request_batch_id()
                                if hasattr(self, "get_request_batch_id")
                                else None
                            ),
                            chat_payload=_request_chat_payload(self),
                            role_config=role_config,
                        )
                        tap_metadata.update(direct_region_metadata)
                        tap_metadata["guard_fired"] = False
                        trace_keys = _request_trace_keys(self)
                        if trace_keys:
                            tap_metadata["request_keys"] = trace_keys
                        with tap_section(role, prompt, metadata=tap_metadata) as tap:
                            if tap_stream_chunks:
                                observer = _new_observer(tap)
                                result = backend.infer_stream_text(
                                    role_config, request, on_chunk=observer
                                )
                            else:
                                # Prefer streaming for cancellation support
                                if can_stream:
                                    observer = _new_observer()
                                    result = backend.infer_stream_text(
                                        role_config, request, on_chunk=observer
                                    )
                                else:
                                    result = backend.infer(role_config, request)
                                _emit_first_output(result.output)
                            tap.set_metadata(guard_fired=guard_fired)
                            _tap_record_tool_calls(tap, result, request, streamed=tap_stream_chunks)
                            _emit_first_output(result.output)
                            tap.write_timings(
                                result.tokens_generated,
                                result.prompt_eval_ms,
                                result.generation_ms,
                                result.predicted_per_second,
                                # 5th positional = terminal prompt-token count
                                # as the server reported it (None when it did
                                # not); the tap records it WITH provenance and
                                # never estimates. Positional so duck-typed
                                # tap stubs (`write_timings(*a)`) keep working.
                                getattr(result, "prompt_tokens", None),
                            )
                    else:
                        # Use streaming even without tap — each chunk is a
                        # cancellation checkpoint, preventing indefinite lock
                        # hold when the httpx batch read hangs.
                        if can_stream:
                            observer = _new_observer()
                            result = backend.infer_stream_text(
                                role_config, request, on_chunk=observer
                            )
                        else:
                            result = backend.infer(role_config, request)
                        _emit_first_output(result.output)
            except Exception as exc:
                serving_calls.abandon_staged(exc)
                req_elapsed_ms = (time.perf_counter() - req_started) * 1000
                transport = "stream" if can_stream else "batch"
                self._set_last_inference_meta(
                    {
                        "role": role,
                        "transport": transport,
                        "elapsed_ms": req_elapsed_ms,
                        "completion_reason": "exception",
                        "guard_fired": guard_fired,
                        "error": str(exc),
                    }
                )
                self._record_request_prompt_tokens(None, prompt_usage_attempt)
                self._record_request_output_tokens(None, None, output_usage_attempt)
                if "lock timeout" in str(exc).lower() or "cancelled" in str(exc).lower():
                    log.warning(
                        "Inference aborted before backend response (role=%s, transport=%s, elapsed_ms=%.1f): %s",
                        role,
                        transport,
                        req_elapsed_ms,
                        exc,
                    )
                raise

            serving_calls.clear_staged()
            req_elapsed_ms = (time.perf_counter() - req_started) * 1000
            transport = "stream" if can_stream else "batch"
            # Keep a LOCAL handle on this call's dict: the plain attribute is shared by
            # concurrent calls on this instance (asyncio.to_thread), so the follow-up
            # writes below must not re-read it (TD-21.33c).
            call_meta: dict[str, Any] = {
                "role": role,
                "transport": transport,
                "elapsed_ms": req_elapsed_ms,
                "first_token_ms": getattr(result, "first_token_ms", 0.0),
                "stream_chunks": getattr(result, "stream_chunks", 0),
                "completion_reason": getattr(result, "completion_reason", "") or "unknown",
                "guard_fired": guard_fired,
                "tokens": result.tokens_generated,
                "output_tokens_reported": getattr(result, "output_tokens_reported", None),
                "output_tokens_source": getattr(result, "output_tokens_source", None),
                "prompt_tokens": getattr(result, "prompt_tokens", None),
                "usage_censored": not result.success or result.partial,
                "error": getattr(result, "error_message", None),
                "prompt_ms": result.prompt_eval_ms,
                "gen_ms": result.generation_ms,
                "overhead_ms": result.http_overhead_ms,
                "completion_probabilities": list(
                    getattr(result, "completion_probabilities", []) or []
                ),
                # The server's own prompt accounting (None = not reported; never
                # estimated): total prompt tokens and, of those, the KV-cache hits.
                "server_prompt_tokens": getattr(result, "prompt_tokens", None),
                "server_cache_n": getattr(result, "cached_prompt_tokens", None),
            }
            server_timings = getattr(result, "timings", None)
            if isinstance(server_timings, dict):
                # Raw /completion telemetry is authoritative; missing or
                # malformed fields stay unknown instead of being estimated.
                prompt_n = _server_count(server_timings.get("prompt_n"))
                cache_n = _server_count(server_timings.get("cache_n"))
                call_meta.update(
                    {
                        "prompt_n": prompt_n,
                        "cache_n": cache_n,
                        "prompt_ms": _server_duration(server_timings.get("prompt_ms")),
                        "prompt_tokens": call_meta.get("prompt_tokens")
                        if _server_count(call_meta.get("prompt_tokens")) is not None
                        else (
                            prompt_n + cache_n
                            if prompt_n is not None and cache_n is not None
                            else None
                        ),
                        "cached_prompt_tokens": cache_n,
                    }
                )
            _reasoning = getattr(result, "reasoning_content", None)
            if isinstance(_reasoning, str) and _reasoning:
                from src.chat_completions_roles import thinking_roles_chat_lane_enabled

                if thinking_roles_chat_lane_enabled():
                    # RI-23: the server-split reasoning, for /v1 reasoning_content and
                    # telemetry. Key absent unless the flag is on (flag-off meta unchanged).
                    call_meta["reasoning_content"] = _reasoning
            if getattr(request, "chat_payload", None) is not None:
                call_meta["tool_calls"] = list(getattr(result, "tool_calls", None) or [])
                # HS-4 P0.4: the server's own usage numbers for the /v1 client
                # response (None = not reported; never estimated).
                call_meta["prompt_tokens"] = getattr(result, "prompt_tokens", None)
                call_meta["cached_prompt_tokens"] = getattr(result, "cached_prompt_tokens", None)
            self._set_last_inference_meta(call_meta)
            # The structured chat lane overwrites prompt_tokens from the terminal
            # /v1 usage object above. Record only after that finalized value is known.
            self._record_request_prompt_tokens(call_meta.get("prompt_tokens"), prompt_usage_attempt)
            if _is_frontdoor_role(role) and _frontdoor_trace_enabled():
                log.warning(
                    "Frontdoor inference telemetry: transport=%s elapsed_ms=%.1f "
                    "first_token_ms=%.1f chunks=%d completion_reason=%s "
                    "tokens=%d prompt_ms=%.1f gen_ms=%.1f overhead_ms=%.1f",
                    transport,
                    req_elapsed_ms,
                    getattr(result, "first_token_ms", 0.0),
                    getattr(result, "stream_chunks", 0),
                    getattr(result, "completion_reason", "") or "unknown",
                    result.tokens_generated,
                    result.prompt_eval_ms,
                    result.generation_ms,
                    result.http_overhead_ms,
                )

            # A context overflow is a property of the REQUEST (or of concurrent
            # load), not a sick backend: raise the typed error BEFORE the
            # circuit-breaker bookkeeping so it never counts toward opening
            # the circuit on a healthy server.
            _overflow = getattr(result, "context_overflow", None)
            if (
                isinstance(_overflow, dict)
                and _overflow.get("kind") == ContextOverflowError.POOL_EXHAUSTED
                and backend_url
            ):
                from src.scheduling.kv_pool_admission import get_shared_pool_admission

                get_shared_pool_admission().report_pool_exhausted(backend_url)
            # The context-overflow branch is a failed generation attempt even if its
            # backend-shaped result happens to carry a token count.
            try:
                _raise_if_context_overflow(result, role, backend_url)
            except Exception as exc:
                call_meta["error"] = str(exc)
                call_meta["usage_censored"] = True
                self._record_request_output_tokens(None, None, output_usage_attempt)
                raise
            self._record_request_output_tokens(
                getattr(result, "output_tokens_reported", None)
                if result.success
                and not result.partial
                and getattr(result, "completion_reason", "") != "read_timeout"
                else None,
                getattr(result, "output_tokens_source", None),
                output_usage_attempt,
            )
            if max_tokens_clamp is not None:
                call_meta["max_tokens_clamped"] = dict(max_tokens_clamp)
                reason = str(getattr(result, "completion_reason", "") or "")
                if reason in {"length", "limit", "context_limit"} or (
                    getattr(result, "tokens_generated", 0) >= max_tokens_clamp["to"]
                ):
                    result.completion_reason = "context_limit"
                    call_meta["completion_reason"] = "context_limit"
            lease.pool_success = True

            # Record success/failure for circuit breaker.
            # Partial results (read_timeout with salvaged output) count as
            # degraded — not a full success for health tracking, but not a
            # hard failure that should trip the circuit breaker either.
            if backend_url and self.health_tracker and not fleet_managed:
                from src.backends.llama_server import NON_TRANSPORT_FAILURE_REASONS

                if result.success and not result.partial:
                    self.health_tracker.record_success(backend_url)
                elif (
                    not result.success
                    and not result.partial
                    and getattr(result, "failure_reason", "") not in NON_TRANSPORT_FAILURE_REASONS
                ):
                    self.health_tracker.record_failure(backend_url)
                # partial results: skip health tracking (neither success nor failure)
            # fleet_managed: the fleet backend recorded per-endpoint health
            # for the endpoint it actually dispatched to.

            if not result.success and not result.partial:
                raise InferenceFailed(
                    f"Inference failed: {_failure_message(result)}",
                    role=role,
                    backend_url=backend_url or "",
                    failure_stage=str(getattr(result, "failure_stage", "") or ""),
                    failure_reason=str(getattr(result, "failure_reason", "") or ""),
                    completion_reason=str(getattr(result, "completion_reason", "") or ""),
                )

            # SINGLE SOURCE OF TRUTH for model-decode token accounting. This is the
            # backend's EXACT completion count; the primitives layer must NOT re-add a
            # char-estimate on top of it (it guards against that via a snapshot). The
            # Pareto/HV speed objective is derived from this count, so it must equal
            # MODEL-decoded tokens counted exactly once — tool output is never included
            # here (effective tool-output throughput is log-only, eval_log_format.py).
            # Server-reported prompt tokens (same provenance as the tap's
            # server_terminal count) — summed so /v1 can report measured usage
            # instead of a chars/4 estimate. Calls that reported none add 0.
            _reported_prompt = getattr(result, "prompt_tokens", None)
            scope = self._request_scope()
            with scope.lock:
                _reported_out = _server_count(getattr(result, "output_tokens_reported", None))
                if _reported_out is None and getattr(result, "partial", False) is True:
                    # Caller-interrupted stream: lower-bound streamed-delta count.
                    _reported_out = _server_count(getattr(result, "tokens_generated", None))
                scope.total_tokens_generated += _reported_out or 0
                scope.total_prompt_eval_ms += result.prompt_eval_ms
                scope.total_generation_ms += result.generation_ms
                scope.total_http_overhead_ms += result.http_overhead_ms
                if isinstance(_reported_prompt, int) and _reported_prompt > 0:
                    scope.total_prompt_tokens_reported += _reported_prompt
                if result.predicted_per_second > 0:
                    scope.last_predicted_tps = result.predicted_per_second
            return result.output
        finally:
            if lifecycle_token is not None:
                reset_lifecycle_context(lifecycle_token)
            retry_preempted = False
            try:
                if kv_caller is not None:
                    retry_preempted = kv_caller.finish(lease)
            finally:
                lease.__exit__(None, None, None)
            if retry_preempted:
                from src.scheduling.kv_preemption import AttemptPreempted

                raise AttemptPreempted("retry verified preempted attempt")

    def _acquire_admissions(
        self,
        lease: AdmissionLease,
        *,
        role: str,
        prompt: str,
        n_tokens: int,
        request: Any,
        backend_url: str,
        admission: Any,
        request_priority: Any,
        deadline_s: float | None,
        cancel_check: Callable[[], bool] | None,
    ) -> None:
        """Acquire HTTP admission and optional unified KV-pool ticket into ``lease``."""
        if backend_url and admission:
            wait_budget_s = 2.0 if deadline_s is None else None
            if not lease.acquire_http(
                admission,
                backend_url,
                priority=request_priority,
                wait=True,
                timeout_s=wait_budget_s,
                deadline_s=deadline_s,
                cancel_check=cancel_check,
            ):
                if deadline_s is not None and time.perf_counter() >= deadline_s:
                    raise AdmissionDenied(
                        f"[ERROR: admission] Deadline expired before acquiring {backend_url}"
                    )
                if cancel_check is not None and cancel_check():
                    raise AdmissionDenied(
                        f"[ERROR: admission] Request cancelled before acquiring {backend_url}"
                    )
                raise AdmissionDenied(f"[ERROR: admission] Backend queue full for {backend_url}")

        if backend_url and "," not in (self.server_urls.get(role, "") or ""):
            try:
                from src.backends.context_limits import get_context_limit_resolver

                pool_limit = get_context_limit_resolver().limit_for_url(backend_url)
            except Exception:
                pool_limit = None
            if pool_limit is not None and pool_limit.shared_pool:
                from src.backends.context_limits import estimate_tokens_conservative
                from src.scheduling.kv_pool_admission import (
                    KVPoolQueueFull,
                    get_shared_pool_admission,
                )

                pool_admission = get_shared_pool_admission()
                kv_caller = _kv_caller.get()
                preemption_kwargs = {}
                if kv_caller is not None:
                    runtime = pool_admission.caller_preemption_runtime()
                    if kv_caller.queue_sequence is None:
                        kv_caller.queue_sequence = next(runtime.sequence)
                    priority = (
                        request_priority
                        if type(request_priority) is int
                        else (0 if request_priority == "background" else 1)
                    )
                    preemption_kwargs = {
                        "request_id": kv_caller.request_id,
                        "priority": priority,
                        "queue_sequence": kv_caller.queue_sequence,
                    }
                pool_prompt_tokens = estimate_tokens_conservative(prompt)
                pool_new_tokens = (
                    n_tokens if n_tokens and n_tokens > 0 else DEFAULT_GENERATION_BUDGET_TOKENS
                )
                pool_tokens_needed = pool_admission.reservation_tokens(
                    backend_url, pool_prompt_tokens, pool_new_tokens
                )
                try:
                    pool_ticket = pool_admission.acquire(
                        backend_url,
                        pool_prompt_tokens,
                        pool_limit.pool_tokens,
                        max_new_tokens=pool_new_tokens,
                        deadline_s=deadline_s,
                        cancel_check=cancel_check,
                        prompt_text=(
                            prompt if getattr(request, "chat_payload", None) is None else None
                        ),
                        prefix_ladder=serving_calls.prefix_ladder(request),
                        **_prefix_index_kwargs(request),
                        **preemption_kwargs,
                    )
                except KVPoolQueueFull as queue_full:
                    raise ContextOverflowError(
                        f"context overflow (shared KV pool admission queue full) on role {role} "
                        f"({backend_url}): {queue_full.queued} requests already queued "
                        f"(limit {queue_full.limit}); retry later — never dispatched",
                        kind=ContextOverflowError.POOL_EXHAUSTED,
                        role=role,
                        backend_url=backend_url,
                        n_ctx=pool_limit.per_request_n_ctx,
                        source="admission",
                    ) from queue_full
                if pool_ticket is None:
                    raise ContextOverflowError(
                        f"context overflow (shared KV pool busy) on role {role} ({backend_url}): "
                        f"queued {pool_tokens_needed} tokens behind "
                        f"{pool_admission.in_flight_tokens(backend_url)} reserved "
                        f"(pool {pool_limit.pool_tokens}"
                        + (
                            ", waiting for the in-flight long prefill"
                            if pool_admission.is_long_prefill(pool_prompt_tokens)
                            and pool_admission.long_prefill_lease_busy(backend_url)
                            else ""
                        )
                        + ") and the request's wait budget ended before it fit; "
                        "it was never dispatched",
                        kind=ContextOverflowError.POOL_EXHAUSTED,
                        role=role,
                        backend_url=backend_url,
                        n_ctx=pool_limit.per_request_n_ctx,
                        source="admission",
                    )
                lease.attach_pool_ticket(pool_admission, backend_url, pool_ticket)
                if kv_caller is not None:
                    kv_caller.bind(runtime, pool_ticket, request, priority, backend_url)

    def _real_batch(
        self,
        prompts: list[str],
        role: str,
        json_schema: dict | None = None,
        grammar: str | None = None,
        n_tokens: int | None = None,
    ) -> list[str]:
        """Make real inference calls in parallel.

        Args:
            prompts: List of prompts.
            role: The role determining which model to use.
            json_schema: Optional JSON schema constraining every prompt in
                this batch (TD-21.22a: per-batch, not per-prompt — mirrors
                how ``combined_ops._batch_llm_query`` builds one batch under
                one schema). Omitted (None) reproduces the pre-TD-21.22a
                call shape byte-for-byte.
            grammar: Optional GBNF grammar, applied to the whole batch the
                same way as json_schema.
            n_tokens: Optional max-tokens cap applied to every prompt in this
                batch (batch/n_tokens follow-up to TD-21.22a). Omitted (None)
                reproduces the pre-existing call shape.

        Returns:
            List of model responses in order.
        """
        # Check if we have a backend for this role
        backend = self._backends.get(role)
        if backend is None:
            raise RuntimeError(f"No backend configured for role '{role}'")

        role_limit = getattr(self, "_get_role_limit", lambda _r: self.config.batch_parallelism)(
            role
        )
        # Only forward the constraint kwargs when set, so a caller that omits
        # them (every caller before TD-21.22a) reaches _real_call with the
        # exact same argument list as before.
        extra: dict[str, Any] = {}
        if json_schema is not None:
            extra["json_schema"] = json_schema
        if grammar is not None:
            extra["grammar"] = grammar
        if n_tokens is not None:
            extra["n_tokens"] = n_tokens

        if role_limit <= 1:
            results = []
            for prompt in prompts:
                try:
                    results.append(self._real_call(prompt, role, **extra))
                except Exception as e:
                    results.append(f"[ERROR: {e}]")
            return results

        results: list[str | None] = [None] * len(prompts)
        max_workers = min(self.config.batch_parallelism, role_limit)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {}
            for i, prompt in enumerate(prompts):
                ctx = contextvars.copy_context()
                future = executor.submit(ctx.run, self._real_call, prompt, role, **extra)
                future_to_idx[future] = i

            # Collect results in order
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    results[idx] = f"[ERROR: {e}]"

        return [r if r is not None else "" for r in results]
