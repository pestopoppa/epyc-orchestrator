#!/usr/bin/env python3
"""Clean-room tool-call fidelity and propensity-drift verifier (TOOLCALL-K2VV-EXACTO-GATE-1).

Scores LLM tool-calling responses across four decomposed fidelity axes inspired by
OpenRouter Exacto (intake-3210) and MoonshotAI K2-Vendor-Verifier methodology
(intake-3219, clean-room only — zero code reused):

1. JSON validity: catches malformed, truncated, empty-string, or non-standard JSON
   (NaN/Infinity) tool arguments.
2. Input-tool membership: rejects hallucinated/unknown tool names not present in the
   request's ``tools`` schema list and flags leaked orchestrator ``SERVER_TOOLS``.
3. Schema compliance: validates parsed object arguments via JSON Schema while
   explicitly supporting zero-argument ``{}`` (and omitted ``parameters``) schemas
   and checking for empty ``tool_calls`` arrays and EPYC XML argument-markup leaks.
4. Tool-calling propensity & drift tracking: computes aggregate and per-tool
   invocation propensity, detects over/under-triggering drift vs. a baseline or
   paired reference run, and computes paired ``tool_call_f1`` (precision/recall/F1 on
   ``finish_reason == "tool_calls"``).

Supports both offline ``--fixture`` evaluation (zero inference / zero network) and
bounded-retry live HTTP evaluation against direct ``llama-server`` endpoints
(``:8080``/``:8070``/``:8083``/``:8074``) and EPYC's ``openai_compat.py`` endpoint
(``:8000``), with ``MEASUREMENT.md`` ETR-1 ``infra_failed`` accounting.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse, urlunparse

import httpx
import jsonschema
from jsonschema import exceptions as js_exceptions
from jsonschema import validators as js_validators


ORCHESTRATOR_SERVER_TOOLS: frozenset[str] = frozenset(
    {"list_tools", "search_tools", "describe_tool"}
)

# Mirrors src/backends/tool_arg_guard.py markup-leak markers without coupling to runtime internals.
ARG_LEAK_MARKERS: tuple[str, ...] = (
    "<parameter=",
    "<function=",
    "<tool_call>",
    "</tool_call>",
    "</parameter>",
    "</function>",
)

LLAMA_SERVER_PORTS: frozenset[int] = frozenset({8070, 8074, 8080, 8081, 8082, 8083, 8084})
ORCHESTRATOR_PORTS: frozenset[int] = frozenset({8000})
RETRYABLE_HTTP_STATUS: frozenset[int] = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True)
class EndpointConfig:
    """Normalized OpenAI-compatible target endpoint description."""

    raw_base_url: str
    base_v1_url: str
    chat_completions_url: str
    scheme: str
    host: str
    port: int | None
    lane: str  # "llama_server_direct" | "orchestrator_openai_compat" | "openai_compatible"
    model: str = "local-model"
    role: str | None = None
    api_key: str = "not-needed"

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["api_key"] = "***" if self.api_key and self.api_key != "not-needed" else self.api_key
        return out


@dataclass(frozen=True)
class RetryPolicy:
    """Strictly bounded retry policy (prevents unbounded loops on wedged servers)."""

    max_retries: int = 3
    initial_backoff_s: float = 0.5
    max_backoff_s: float = 8.0
    backoff_multiplier: float = 2.0
    timeout_s: float = 60.0

    def __post_init__(self) -> None:
        if isinstance(self.max_retries, bool) or self.max_retries < 0:
            raise ValueError(f"max_retries must be a non-negative integer, got {self.max_retries!r}")
        if self.initial_backoff_s < 0:
            raise ValueError(f"initial_backoff_s must be >= 0, got {self.initial_backoff_s!r}")
        if self.max_backoff_s < 0:
            raise ValueError(f"max_backoff_s must be >= 0, got {self.max_backoff_s!r}")
        if self.backoff_multiplier < 1.0:
            raise ValueError(
                f"backoff_multiplier must be >= 1.0, got {self.backoff_multiplier!r}"
            )
        if self.timeout_s <= 0:
            raise ValueError(f"timeout_s must be > 0, got {self.timeout_s!r}")

    def backoff_for_attempt(self, attempt: int, retry_after_s: float | None = None) -> float:
        """Compute bounded backoff delay (seconds) after 1-indexed failed attempt."""
        delay = self.initial_backoff_s * (self.backoff_multiplier ** max(attempt - 1, 0))
        if retry_after_s is not None and math.isfinite(retry_after_s) and retry_after_s >= 0:
            delay = max(delay, retry_after_s)
        return min(delay, self.max_backoff_s)


@dataclass(frozen=True)
class ToolCallCheckResult:
    """Decomposed validation result for a single emitted tool call."""

    index: int
    tool_call_id: str | None
    tool_name: str
    valid_json: bool
    is_json_object: bool
    valid_name: bool
    schema_match: bool
    zero_arg_schema: bool
    arg_leak_detected: bool
    arg_leak_markers: tuple[str, ...]
    server_tool_leak: bool
    error_category: str | None
    error_detail: str | None

    @property
    def fully_valid(self) -> bool:
        return (
            self.valid_json
            and self.is_json_object
            and self.valid_name
            and self.schema_match
            and not self.arg_leak_detected
        )

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["arg_leak_markers"] = list(self.arg_leak_markers)
        out["fully_valid"] = self.fully_valid
        return out


@dataclass(frozen=True)
class RequestEvaluation:
    """Evaluation outcome for a single tool-bearing (or general) chat completion."""

    request_id: str
    status: str  # "ok" | "infra_failed"
    finish_reason: str | None
    tools_provided: bool
    tool_call_triggered: bool
    empty_tool_calls: bool
    call_checks: tuple[ToolCallCheckResult, ...]
    all_calls_valid: bool | None
    called_tool_names: tuple[str, ...]
    attempts: int = 1
    error_detail: str | None = None
    latency_ms: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status": self.status,
            "finish_reason": self.finish_reason,
            "tools_provided": self.tools_provided,
            "tool_call_triggered": self.tool_call_triggered,
            "empty_tool_calls": self.empty_tool_calls,
            "call_checks": [c.to_dict() for c in self.call_checks],
            "all_calls_valid": self.all_calls_valid,
            "called_tool_names": list(self.called_tool_names),
            "attempts": self.attempts,
            "error_detail": self.error_detail,
            "latency_ms": self.latency_ms,
            "usage": dict(self.usage),
        }


@dataclass(frozen=True)
class VerificationSummary:
    """Aggregate Exacto 3-way + K2VV single-run telemetry summary."""

    total_requests: int
    completed_requests: int
    infra_failed_count: int
    tool_eligible_completed_requests: int
    finish_reason_counts: dict[str, int]
    triggered_requests: int
    finish_tool_calls_requests: int
    successful_tool_call_requests: int
    empty_tool_calls_requests: int
    total_tool_calls: int
    valid_json_calls: int
    valid_name_calls: int
    schema_match_calls: int
    fully_valid_calls: int
    zero_arg_schema_calls: int
    zero_arg_schema_passed_calls: int
    invalid_json_count: int
    non_object_args_count: int
    unknown_tool_name_count: int
    schema_mismatch_count: int
    arg_leak_calls: int
    server_tool_leak_calls: int
    valid_json_rate: float | None
    valid_name_rate: float | None
    schema_match_rate: float | None
    full_validity_rate: float | None
    request_schema_accuracy: float | None
    tool_call_propensity: float | None
    mean_tool_calls_per_triggered_request: float | None
    mean_tool_calls_per_completed_request: float | None
    tool_name_counts: dict[str, int]
    tool_name_propensity: dict[str, float]
    endpoint: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PropensityDriftReport:
    """Propensity drift and optional paired K2VV tool_call_f1 comparison."""

    reference_propensity: float | None
    candidate_propensity: float | None
    propensity_delta: float | None
    propensity_ratio: float | None
    drift_direction: str  # "within_band" | "over_trigger" | "under_trigger" | "insufficient_data"
    propensity_drift_flagged: bool
    max_abs_propensity_delta: float
    min_propensity_ratio: float
    max_propensity_ratio: float
    paired_count: int
    tp: int
    fp: int
    fn: int
    tn: int
    tool_call_precision: float | None
    tool_call_recall: float | None
    tool_call_f1: float | None
    min_f1_threshold: float | None
    f1_pass: bool | None
    schema_accuracy_delta: float | None
    valid_json_rate_delta: float | None
    valid_name_rate_delta: float | None
    full_validity_rate_delta: float | None
    per_tool_propensity_delta: dict[str, float]
    tool_distribution_l1_drift: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_base_url(
    base_url: str,
    *,
    model: str = "local-model",
    lane: str | None = None,
    role: str | None = None,
    api_key: str = "not-needed",
) -> EndpointConfig:
    """Parse and normalize ``--base-url`` for direct ``llama-server`` or ``:8000`` orchestrator.

    Accepts bare host:port (``http://127.0.0.1:8080``), ``/v1`` base
    (``http://127.0.0.1:8000/v1``), or full chat-completions path
    (``http://127.0.0.1:8080/v1/chat/completions``).
    """
    raw = (base_url or "").strip()
    if not raw:
        raise ValueError("base_url must be a non-empty http(s) URL")

    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"base_url must use http or https scheme, got {raw!r}")
    if not parsed.hostname:
        raise ValueError(f"base_url is missing a hostname: {raw!r}")

    # Validate explicit port parses cleanly.
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"base_url has invalid port: {raw!r}") from exc

    path = (parsed.path or "").rstrip("/")
    if path.endswith("/v1/chat/completions"):
        base_v1_path = path[: -len("/chat/completions")]
        chat_path = path
    elif path.endswith("/chat/completions"):
        base_v1_path = path[: -len("/chat/completions")] or "/v1"
        chat_path = path
    elif path.endswith("/v1"):
        base_v1_path = path
        chat_path = f"{path}/chat/completions"
    else:
        base_v1_path = f"{path}/v1" if path else "/v1"
        chat_path = f"{base_v1_path}/chat/completions"

    base_v1_url = urlunparse((parsed.scheme, parsed.netloc, base_v1_path, "", "", ""))
    chat_url = urlunparse((parsed.scheme, parsed.netloc, chat_path, "", "", ""))

    resolved_lane = _resolve_endpoint_lane(port, lane)

    return EndpointConfig(
        raw_base_url=raw,
        base_v1_url=base_v1_url,
        chat_completions_url=chat_url,
        scheme=parsed.scheme,
        host=parsed.hostname,
        port=port,
        lane=resolved_lane,
        model=model,
        role=role,
        api_key=api_key,
    )


def _resolve_endpoint_lane(port: int | None, lane: str | None) -> str:
    if lane is not None and lane != "auto":
        aliases = {
            "llama-server": "llama_server_direct",
            "llama_server": "llama_server_direct",
            "llama_server_direct": "llama_server_direct",
            "orchestrator": "orchestrator_openai_compat",
            "openai_compat": "orchestrator_openai_compat",
            "orchestrator_openai_compat": "orchestrator_openai_compat",
            "openai_compatible": "openai_compatible",
            "generic": "openai_compatible",
        }
        if lane not in aliases:
            raise ValueError(f"Unsupported lane {lane!r}; expected one of {sorted(aliases)}")
        return aliases[lane]

    if port in ORCHESTRATOR_PORTS:
        return "orchestrator_openai_compat"
    if port in LLAMA_SERVER_PORTS:
        return "llama_server_direct"
    return "openai_compatible"


def _reject_nonstandard_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token}")


def _parse_json_strict(raw_arguments: Any) -> tuple[bool, Any, str | None]:
    """Parse OpenAI tool-call arguments strictly, rejecting truncated or NaN/Infinity JSON."""
    if isinstance(raw_arguments, dict):
        return True, raw_arguments, None
    if not isinstance(raw_arguments, str):
        return False, None, f"arguments must be JSON string or object, got {type(raw_arguments).__name__}"
    if not raw_arguments.strip():
        return False, None, "arguments string is empty (expected valid JSON object)"
    try:
        parsed = json.loads(raw_arguments, parse_constant=_reject_nonstandard_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        return False, None, f"malformed JSON arguments: {exc}"
    return True, parsed, None


def _extract_input_tool_schemas(
    input_tools: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Mapping[str, Any] | None]:
    """Map tool name -> JSON schema (preserving ``{}`` and omitted ``parameters`` as valid keys)."""
    tool_map: dict[str, Mapping[str, Any] | None] = {}
    if not input_tools:
        return tool_map
    for tool in input_tools:
        if not isinstance(tool, Mapping):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), Mapping) else tool
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        params = fn.get("parameters")
        if params is not None and not isinstance(params, Mapping):
            params = None
        tool_map[name] = params
    return tool_map


def _is_zero_arg_schema(schema: Mapping[str, Any] | None) -> bool:
    """Return True when a tool schema represents a zero-argument tool (``None``, ``{}``, or empty props)."""
    if schema is None:
        return True
    if len(schema) == 0:
        return True
    if schema.get("type") == "object":
        props = schema.get("properties")
        required = schema.get("required")
        if (props is None or len(props) == 0) and (required is None or len(required) == 0):
            return True
    return False


def _scan_arg_leak_markers(value: Any, found: list[str]) -> None:
    """Recursively scan parsed argument strings for leaked raw tool-call XML markup."""
    if isinstance(value, str):
        for marker in ARG_LEAK_MARKERS:
            if marker in value and marker not in found:
                found.append(marker)
    elif isinstance(value, Mapping):
        for v in value.values():
            _scan_arg_leak_markers(v, found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _scan_arg_leak_markers(item, found)


def validate_tool_call(
    tool_call: Mapping[str, Any],
    input_tools: Sequence[Mapping[str, Any]] | None,
    *,
    index: int = 0,
    strict_empty_schema: bool = False,
) -> ToolCallCheckResult:
    """Validate one tool call against Exacto 3-way checks + EPYC arg-leak / server-tool guards.

    Explicitly handles zero-argument ``"parameters": {}`` (and omitted ``parameters``)
    schemas without treating ``bool({}) == False`` as a missing schema.
    """
    tool_map = _extract_input_tool_schemas(input_tools)

    raw_id = tool_call.get("id") if isinstance(tool_call, Mapping) else None
    tool_call_id = str(raw_id) if raw_id is not None else None

    fn = tool_call.get("function") if isinstance(tool_call, Mapping) else None
    if not isinstance(fn, Mapping):
        fn = tool_call if isinstance(tool_call, Mapping) else {}

    raw_name = fn.get("name")
    tool_name = raw_name if isinstance(raw_name, str) else ""
    valid_name = bool(tool_name) and tool_name in tool_map
    server_tool_leak = bool(tool_name) and (tool_name in ORCHESTRATOR_SERVER_TOOLS) and not valid_name

    raw_args = fn.get("arguments")
    valid_json, parsed_args, json_err = _parse_json_strict(raw_args)
    is_json_object = valid_json and isinstance(parsed_args, dict)

    leak_markers: list[str] = []
    if valid_json:
        _scan_arg_leak_markers(parsed_args, leak_markers)

    zero_arg_schema = False
    schema_match = False
    error_category: str | None = None
    error_detail: str | None = None

    if not valid_name:
        error_category = "unknown_tool_name"
        if not tool_name:
            error_detail = "tool_call is missing function.name"
        elif server_tool_leak:
            error_detail = f"orchestrator SERVER_TOOL {tool_name!r} leaked into client tool_calls"
        else:
            error_detail = f"tool {tool_name!r} not in input tools {sorted(tool_map)}"
    elif not valid_json:
        error_category = "invalid_json"
        error_detail = json_err
    elif not is_json_object:
        error_category = "non_object_arguments"
        error_detail = (
            f"OpenAI tool arguments must decode to a JSON object, got {type(parsed_args).__name__}"
        )
    else:
        schema = tool_map[tool_name]
        zero_arg_schema = _is_zero_arg_schema(schema)
        if schema is None or len(schema) == 0:
            # Explicit fix for zero-arg `{}` schemas: valid empty `{}` must pass.
            if strict_empty_schema and len(parsed_args) > 0:
                schema_match = False
                error_category = "schema_mismatch"
                error_detail = (
                    f"zero-arg schema {{}} rejected unexpected keys {sorted(parsed_args)}"
                )
            else:
                schema_match = True
        else:
            try:
                validator_cls = js_validators.validator_for(schema)
                validator_cls.check_schema(schema)
                validator = validator_cls(schema)
                validator.validate(parsed_args)
                schema_match = True
            except js_exceptions.SchemaError as exc:
                schema_match = False
                error_category = "schema_mismatch"
                error_detail = f"invalid input tool schema for {tool_name!r}: {exc.message}"
            except js_exceptions.ValidationError as exc:
                schema_match = False
                error_category = "schema_mismatch"
                error_detail = f"schema violation for {tool_name!r}: {exc.message}"

    return ToolCallCheckResult(
        index=index,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        valid_json=valid_json,
        is_json_object=is_json_object,
        valid_name=valid_name,
        schema_match=schema_match,
        zero_arg_schema=zero_arg_schema,
        arg_leak_detected=bool(leak_markers),
        arg_leak_markers=tuple(leak_markers),
        server_tool_leak=server_tool_leak,
        error_category=error_category,
        error_detail=error_detail,
    )


def _extract_choice_fields(
    response: Mapping[str, Any],
) -> tuple[str | None, list[Mapping[str, Any]], dict[str, Any]]:
    """Extract (finish_reason, tool_calls, usage) from OpenAI or flat fixture response."""
    usage_raw = response.get("usage")
    usage = dict(usage_raw) if isinstance(usage_raw, Mapping) else {}

    choices = response.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0] if isinstance(choices[0], Mapping) else {}
        finish_reason = first.get("finish_reason")
        message = first.get("message") if isinstance(first.get("message"), Mapping) else {}
        raw_tcs = message.get("tool_calls")
    else:
        finish_reason = response.get("finish_reason")
        raw_tcs = response.get("tool_calls")

    finish_str = str(finish_reason) if finish_reason is not None else None
    tool_calls = [tc for tc in raw_tcs if isinstance(tc, Mapping)] if isinstance(raw_tcs, list) else []
    return finish_str, tool_calls, usage


def evaluate_response(
    request_id: str,
    input_tools: Sequence[Mapping[str, Any]] | None,
    response: Mapping[str, Any],
    *,
    strict_empty_schema: bool = False,
    attempts: int = 1,
    latency_ms: float | None = None,
) -> RequestEvaluation:
    """Score a single completed chat-completions response."""
    tools_provided = bool(input_tools)
    finish_reason, tool_calls, usage = _extract_choice_fields(response)

    is_finish_tool_calls = finish_reason == "tool_calls"
    empty_tool_calls = is_finish_tool_calls and len(tool_calls) == 0
    tool_call_triggered = is_finish_tool_calls or len(tool_calls) > 0

    checks = tuple(
        validate_tool_call(
            tc,
            input_tools,
            index=idx,
            strict_empty_schema=strict_empty_schema,
        )
        for idx, tc in enumerate(tool_calls)
    )

    if empty_tool_calls:
        all_calls_valid: bool | None = False
    elif checks:
        all_calls_valid = all(c.fully_valid for c in checks)
    else:
        all_calls_valid = None

    called_names = tuple(c.tool_name for c in checks if c.tool_name)

    return RequestEvaluation(
        request_id=request_id,
        status="ok",
        finish_reason=finish_reason,
        tools_provided=tools_provided,
        tool_call_triggered=tool_call_triggered,
        empty_tool_calls=empty_tool_calls,
        call_checks=checks,
        all_calls_valid=all_calls_valid,
        called_tool_names=called_names,
        attempts=attempts,
        error_detail="finish_reason='tool_calls' with empty tool_calls list" if empty_tool_calls else None,
        latency_ms=latency_ms,
        usage=usage,
    )


def build_chat_request_payload(
    record: Mapping[str, Any],
    endpoint: EndpointConfig,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    allow_toolless_orchestrator: bool = False,
) -> dict[str, Any]:
    """Construct an OpenAI chat-completions payload with lane-specific safety guards.

    Enforces ``openai_compat.py`` invariants when targeting ``:8000``:
    - Rejects ``x_disable_repl=True`` alongside non-empty ``tools`` (HTTP 422 trap).
    - Rejects empty ``tools`` on ``:8000`` by default (avoids silent text-REPL fallback
      where ``max_tokens`` maps to 1..5 turns per HS-OD-4).
    - Does NOT artificially clamp ``temperature`` to ``[0, 1]`` (allows ``T >= 0``).
    """
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Request record must include a non-empty 'messages' list")

    tools = record.get("tools")
    has_tools = isinstance(tools, list) and len(tools) > 0

    payload: dict[str, Any] = {
        "model": str(record.get("model") or endpoint.model),
        "messages": messages,
    }
    if has_tools:
        payload["tools"] = tools
    if "tool_choice" in record and record["tool_choice"] is not None:
        payload["tool_choice"] = record["tool_choice"]

    eff_temp = temperature if temperature is not None else record.get("temperature")
    if eff_temp is not None:
        if isinstance(eff_temp, bool) or not isinstance(eff_temp, (int, float)) or eff_temp < 0:
            raise ValueError(f"temperature must be >= 0, got {eff_temp!r}")
        payload["temperature"] = float(eff_temp)

    eff_max_tokens = max_tokens if max_tokens is not None else record.get("max_tokens")
    if eff_max_tokens is not None:
        if isinstance(eff_max_tokens, bool) or not isinstance(eff_max_tokens, int) or eff_max_tokens <= 0:
            raise ValueError(f"max_tokens must be a positive integer, got {eff_max_tokens!r}")
        payload["max_tokens"] = eff_max_tokens

    extra = record.get("extra_body")
    if isinstance(extra, Mapping):
        for k, v in extra.items():
            payload[k] = v

    if endpoint.lane == "orchestrator_openai_compat":
        if payload.get("x_disable_repl") is True and has_tools and payload.get("x_tool_mode") != "client":
            raise ValueError(
                "Orchestrator :8000 rejects x_disable_repl=true with tools (HTTP 422); "
                "omit x_disable_repl or set x_tool_mode='client'"
            )
        if not has_tools and not allow_toolless_orchestrator:
            raise ValueError(
                "Refusing toolless request against orchestrator :8000 (enters text REPL mode "
                "where max_tokens maps to turns per HS-OD-4); pass tools or target direct llama-server"
            )
        if endpoint.role and "x_force_role" not in payload:
            payload["x_force_role"] = endpoint.role

    return payload


def _parse_retry_after(header_val: str | None) -> float | None:
    if not header_val:
        return None
    try:
        parsed = float(header_val.strip())
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) and parsed >= 0 else None


def send_with_bounded_retries(
    client: httpx.Client,
    url: str,
    payload: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    retry_policy: RetryPolicy | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, Any] | None, int, str | None, float]:
    """POST chat-completions payload with strictly bounded retries.

    Executes at most ``1 + retry_policy.max_retries`` attempts and fails closed with an
    error string (recorded as ``infra_failed`` per ETR-1) instead of looping forever.
    """
    policy = retry_policy or RetryPolicy()
    max_attempts = 1 + policy.max_retries
    t0 = time.monotonic()
    last_error = "unknown transport failure"

    for attempt in range(1, max_attempts + 1):
        try:
            resp = client.post(
                url,
                json=dict(payload),
                headers=dict(headers) if headers else None,
                timeout=policy.timeout_s,
            )
        except (
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.ReadError,
            httpx.RemoteProtocolError,
            httpx.NetworkError,
            OSError,
        ) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_attempts:
                sleep_fn(policy.backoff_for_attempt(attempt))
                continue
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            return None, attempt, f"bounded retries exhausted ({attempt}/{max_attempts}): {last_error}", elapsed_ms

        if resp.status_code == 200:
            try:
                body = resp.json()
            except ValueError as exc:
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                return None, attempt, f"invalid JSON HTTP 200 response body: {exc}", elapsed_ms
            if not isinstance(body, dict):
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                return None, attempt, f"expected JSON object response body, got {type(body).__name__}", elapsed_ms
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            return body, attempt, None, elapsed_ms

        snippet = (resp.text or "")[:240].replace("\n", " ")
        last_error = f"HTTP {resp.status_code}: {snippet}"
        if resp.status_code in RETRYABLE_HTTP_STATUS and attempt < max_attempts:
            retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
            sleep_fn(policy.backoff_for_attempt(attempt, retry_after_s=retry_after))
            continue

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        prefix = (
            f"bounded retries exhausted ({attempt}/{max_attempts})"
            if resp.status_code in RETRYABLE_HTTP_STATUS
            else "non-retryable HTTP error"
        )
        return None, attempt, f"{prefix}: {last_error}", elapsed_ms

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    return None, max_attempts, last_error, elapsed_ms


def _safe_rate(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return num / den


def summarize_evaluations(
    evaluations: Sequence[RequestEvaluation],
    *,
    endpoint: EndpointConfig | None = None,
) -> VerificationSummary:
    """Aggregate per-request evaluations into Exacto 3-way + propensity metrics."""
    total_requests = len(evaluations)
    completed = [e for e in evaluations if e.status == "ok"]
    infra_failed_count = total_requests - len(completed)
    tool_eligible = [e for e in completed if e.tools_provided]

    finish_counts: Counter[str] = Counter()
    for e in completed:
        key = e.finish_reason if e.finish_reason is not None else "unknown"
        finish_counts[key] += 1

    triggered = [e for e in completed if e.tool_call_triggered]
    finish_tool_calls = [e for e in completed if e.finish_reason == "tool_calls"]
    empty_tc_reqs = sum(1 for e in completed if e.empty_tool_calls)
    successful_tc_reqs = sum(
        1 for e in finish_tool_calls if (not e.empty_tool_calls and e.all_calls_valid is True)
    )

    all_checks = [c for e in completed for c in e.call_checks]
    total_calls = len(all_checks)
    valid_json_calls = sum(1 for c in all_checks if c.valid_json)
    valid_name_calls = sum(1 for c in all_checks if c.valid_name)
    schema_match_calls = sum(1 for c in all_checks if c.schema_match)
    fully_valid_calls = sum(1 for c in all_checks if c.fully_valid)
    zero_arg_calls = sum(1 for c in all_checks if c.zero_arg_schema)
    zero_arg_passed = sum(1 for c in all_checks if c.zero_arg_schema and c.schema_match)

    invalid_json_count = sum(1 for c in all_checks if c.error_category == "invalid_json")
    non_object_args_count = sum(1 for c in all_checks if c.error_category == "non_object_arguments")
    unknown_tool_name_count = sum(1 for c in all_checks if c.error_category == "unknown_tool_name")
    schema_mismatch_count = sum(1 for c in all_checks if c.error_category == "schema_mismatch")
    arg_leak_calls = sum(1 for c in all_checks if c.arg_leak_detected)
    server_tool_leak_calls = sum(1 for c in all_checks if c.server_tool_leak)

    tool_name_counts: Counter[str] = Counter()
    for e in completed:
        for name in e.called_tool_names:
            tool_name_counts[name] += 1

    # Propensity denominator is completed tool-eligible requests (falls back to all completed if none declare tools).
    prop_denom = len(tool_eligible) if tool_eligible else len(completed)
    prop_num = (
        sum(1 for e in tool_eligible if e.tool_call_triggered)
        if tool_eligible
        else len(triggered)
    )
    tool_call_propensity = _safe_rate(prop_num, prop_denom)

    tool_name_propensity = (
        {name: count / prop_denom for name, count in sorted(tool_name_counts.items())}
        if prop_denom > 0
        else {}
    )

    return VerificationSummary(
        total_requests=total_requests,
        completed_requests=len(completed),
        infra_failed_count=infra_failed_count,
        tool_eligible_completed_requests=len(tool_eligible),
        finish_reason_counts=dict(sorted(finish_counts.items())),
        triggered_requests=len(triggered),
        finish_tool_calls_requests=len(finish_tool_calls),
        successful_tool_call_requests=successful_tc_reqs,
        empty_tool_calls_requests=empty_tc_reqs,
        total_tool_calls=total_calls,
        valid_json_calls=valid_json_calls,
        valid_name_calls=valid_name_calls,
        schema_match_calls=schema_match_calls,
        fully_valid_calls=fully_valid_calls,
        zero_arg_schema_calls=zero_arg_calls,
        zero_arg_schema_passed_calls=zero_arg_passed,
        invalid_json_count=invalid_json_count,
        non_object_args_count=non_object_args_count,
        unknown_tool_name_count=unknown_tool_name_count,
        schema_mismatch_count=schema_mismatch_count,
        arg_leak_calls=arg_leak_calls,
        server_tool_leak_calls=server_tool_leak_calls,
        valid_json_rate=_safe_rate(valid_json_calls, total_calls),
        valid_name_rate=_safe_rate(valid_name_calls, total_calls),
        schema_match_rate=_safe_rate(schema_match_calls, total_calls),
        full_validity_rate=_safe_rate(fully_valid_calls, total_calls),
        request_schema_accuracy=_safe_rate(successful_tc_reqs, len(finish_tool_calls)),
        tool_call_propensity=tool_call_propensity,
        mean_tool_calls_per_triggered_request=_safe_rate(total_calls, len(triggered)),
        mean_tool_calls_per_completed_request=_safe_rate(total_calls, len(completed)),
        tool_name_counts=dict(sorted(tool_name_counts.items())),
        tool_name_propensity=tool_name_propensity,
        endpoint=endpoint.to_dict() if endpoint is not None else None,
    )


def _diff_opt(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return a - b


def compare_propensity_and_f1(
    candidate_evals: Sequence[RequestEvaluation],
    reference_evals: Sequence[RequestEvaluation] | None = None,
    *,
    baseline_propensity: float | None = None,
    max_abs_propensity_delta: float = 0.05,
    min_propensity_ratio: float = 0.80,
    max_propensity_ratio: float = 1.25,
    min_f1: float | None = None,
) -> PropensityDriftReport:
    """Track tool-calling propensity drift and paired K2VV ``tool_call_f1`` vs. reference."""
    cand_summary = summarize_evaluations(candidate_evals)
    ref_summary = summarize_evaluations(reference_evals) if reference_evals is not None else None

    cand_prop = cand_summary.tool_call_propensity
    if ref_summary is not None and ref_summary.tool_call_propensity is not None:
        ref_prop: float | None = ref_summary.tool_call_propensity
    else:
        ref_prop = baseline_propensity

    prop_delta = _diff_opt(cand_prop, ref_prop)
    if cand_prop is not None and ref_prop is not None:
        if ref_prop > 0:
            prop_ratio: float | None = cand_prop / ref_prop
        elif cand_prop == 0:
            prop_ratio = 1.0
        else:
            prop_ratio = float("inf")
    else:
        prop_ratio = None

    if prop_delta is None:
        drift_direction = "insufficient_data"
        drift_flagged = False
    else:
        delta_breach = abs(prop_delta) > max_abs_propensity_delta
        ratio_breach = (
            prop_ratio is not None
            and (prop_ratio < min_propensity_ratio or prop_ratio > max_propensity_ratio)
        )
        drift_flagged = delta_breach or ratio_breach
        if not drift_flagged:
            drift_direction = "within_band"
        elif prop_delta > 0:
            drift_direction = "over_trigger"
        else:
            drift_direction = "under_trigger"

    # Paired K2VV finish_reason == "tool_calls" (or triggered) precision/recall/F1 by request_id.
    tp = fp = fn = tn = 0
    paired_count = 0
    if reference_evals is not None:
        ref_by_id = {e.request_id: e for e in reference_evals if e.status == "ok"}
        for cand in candidate_evals:
            if cand.status != "ok" or cand.request_id not in ref_by_id:
                continue
            ref = ref_by_id[cand.request_id]
            paired_count += 1
            c_pos = cand.tool_call_triggered
            r_pos = ref.tool_call_triggered
            if c_pos and r_pos:
                tp += 1
            elif c_pos and not r_pos:
                fp += 1
            elif not c_pos and r_pos:
                fn += 1
            else:
                tn += 1

    precision = _safe_rate(tp, tp + fp)
    recall = _safe_rate(tp, tp + fn)
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1: float | None = (2.0 * precision * recall) / (precision + recall)
    elif paired_count > 0 and (tp + fp + fn) == 0:
        f1 = 1.0
    elif paired_count > 0:
        f1 = 0.0
    else:
        f1 = None

    f1_pass = (f1 >= min_f1) if (min_f1 is not None and f1 is not None) else None

    per_tool_delta: dict[str, float] = {}
    tool_l1: float | None = None
    if ref_summary is not None:
        all_tools = sorted(
            set(cand_summary.tool_name_propensity) | set(ref_summary.tool_name_propensity)
        )
        for name in all_tools:
            c_v = cand_summary.tool_name_propensity.get(name, 0.0)
            r_v = ref_summary.tool_name_propensity.get(name, 0.0)
            per_tool_delta[name] = c_v - r_v
        tool_l1 = sum(abs(v) for v in per_tool_delta.values())

    return PropensityDriftReport(
        reference_propensity=ref_prop,
        candidate_propensity=cand_prop,
        propensity_delta=prop_delta,
        propensity_ratio=None if (prop_ratio is not None and math.isinf(prop_ratio)) else prop_ratio,
        drift_direction=drift_direction,
        propensity_drift_flagged=drift_flagged,
        max_abs_propensity_delta=max_abs_propensity_delta,
        min_propensity_ratio=min_propensity_ratio,
        max_propensity_ratio=max_propensity_ratio,
        paired_count=paired_count,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        tool_call_precision=precision,
        tool_call_recall=recall,
        tool_call_f1=f1,
        min_f1_threshold=min_f1,
        f1_pass=f1_pass,
        schema_accuracy_delta=_diff_opt(
            cand_summary.request_schema_accuracy,
            ref_summary.request_schema_accuracy if ref_summary else None,
        ),
        valid_json_rate_delta=_diff_opt(
            cand_summary.valid_json_rate,
            ref_summary.valid_json_rate if ref_summary else None,
        ),
        valid_name_rate_delta=_diff_opt(
            cand_summary.valid_name_rate,
            ref_summary.valid_name_rate if ref_summary else None,
        ),
        full_validity_rate_delta=_diff_opt(
            cand_summary.full_validity_rate,
            ref_summary.full_validity_rate if ref_summary else None,
        ),
        per_tool_propensity_delta=per_tool_delta,
        tool_distribution_l1_drift=tool_l1,
    )


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load JSON (list or ``{'records': [...]}``) or JSONL records from disk."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        records: list[dict[str, Any]] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{lineno}: expected JSON object per JSONL line")
            records.append(item)
        return records

    parsed = json.loads(text)
    if isinstance(parsed, list):
        if not all(isinstance(item, dict) for item in parsed):
            raise ValueError(f"{path}: JSON array must contain objects")
        return parsed
    if isinstance(parsed, dict) and isinstance(parsed.get("records"), list):
        return [item for item in parsed["records"] if isinstance(item, dict)]
    if isinstance(parsed, dict):
        return [parsed]
    raise ValueError(f"{path}: unsupported fixture format")


def evaluate_fixture_records(
    records: Sequence[Mapping[str, Any]],
    *,
    strict_empty_schema: bool = False,
) -> list[RequestEvaluation]:
    """Evaluate offline fixture records without network or inference."""
    results: list[RequestEvaluation] = []
    for idx, rec in enumerate(records):
        req_id = str(rec.get("request_id") or rec.get("id") or f"req-{idx:04d}")
        tools = rec.get("tools")
        if rec.get("status") == "infra_failed":
            results.append(
                RequestEvaluation(
                    request_id=req_id,
                    status="infra_failed",
                    finish_reason=None,
                    tools_provided=bool(tools),
                    tool_call_triggered=False,
                    empty_tool_calls=False,
                    call_checks=(),
                    all_calls_valid=None,
                    called_tool_names=(),
                    attempts=int(rec.get("attempts") or 1),
                    error_detail=str(rec.get("error_detail") or "fixture infra_failed"),
                )
            )
            continue

        response = rec.get("response") if isinstance(rec.get("response"), Mapping) else rec
        results.append(
            evaluate_response(
                req_id,
                tools if isinstance(tools, list) else None,
                response,
                strict_empty_schema=strict_empty_schema,
                attempts=int(rec.get("attempts") or 1),
                latency_ms=rec.get("latency_ms"),
            )
        )
    return results


def run_live_verification(
    records: Sequence[Mapping[str, Any]],
    endpoint: EndpointConfig,
    *,
    retry_policy: RetryPolicy | None = None,
    strict_empty_schema: bool = False,
    temperature: float | None = None,
    max_tokens: int | None = None,
    allow_toolless_orchestrator: bool = False,
    client: httpx.Client | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[RequestEvaluation]:
    """Run live OpenAI-compatible verification with strictly bounded retries."""
    policy = retry_policy or RetryPolicy()
    headers = {"Content-Type": "application/json"}
    if endpoint.api_key:
        headers["Authorization"] = f"Bearer {endpoint.api_key}"

    owns_client = client is None
    http_client = client if client is not None else httpx.Client(timeout=policy.timeout_s)
    results: list[RequestEvaluation] = []
    try:
        for idx, rec in enumerate(records):
            req_id = str(rec.get("request_id") or rec.get("id") or f"req-{idx:04d}")
            tools = rec.get("tools") if isinstance(rec.get("tools"), list) else None
            payload = build_chat_request_payload(
                rec,
                endpoint,
                temperature=temperature,
                max_tokens=max_tokens,
                allow_toolless_orchestrator=allow_toolless_orchestrator,
            )
            body, attempts, err, latency_ms = send_with_bounded_retries(
                http_client,
                endpoint.chat_completions_url,
                payload,
                headers=headers,
                retry_policy=policy,
                sleep_fn=sleep_fn,
            )
            if body is None:
                results.append(
                    RequestEvaluation(
                        request_id=req_id,
                        status="infra_failed",
                        finish_reason=None,
                        tools_provided=bool(tools),
                        tool_call_triggered=False,
                        empty_tool_calls=False,
                        call_checks=(),
                        all_calls_valid=None,
                        called_tool_names=(),
                        attempts=attempts,
                        error_detail=err,
                        latency_ms=latency_ms,
                    )
                )
            else:
                results.append(
                    evaluate_response(
                        req_id,
                        tools,
                        body,
                        strict_empty_schema=strict_empty_schema,
                        attempts=attempts,
                        latency_ms=latency_ms,
                    )
                )
    finally:
        if owns_client:
            http_client.close()
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Clean-room tool-call fidelity & propensity verifier targeting direct "
            "llama-server (:8080) and EPYC openai_compat (:8000), plus offline --fixture mode."
        )
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080/v1",
        help="Target OpenAI-compatible base URL (e.g., http://127.0.0.1:8080/v1 or http://127.0.0.1:8000/v1)",
    )
    parser.add_argument(
        "--lane",
        default="auto",
        choices=["auto", "llama-server", "orchestrator", "openai_compatible"],
        help="Endpoint lane override (auto detects :8000 as orchestrator and :8080/:8070/:8083/:8074 as llama-server)",
    )
    parser.add_argument("--model", default="local-model", help="Model name/alias for live requests")
    parser.add_argument("--role", default=None, help="Optional x_force_role header/body for :8000 orchestrator")
    parser.add_argument("--api-key", default="not-needed", help="Bearer API key for live requests")
    parser.add_argument(
        "--fixture",
        type=Path,
        default=None,
        help="Offline JSON/JSONL fixture of request+response pairs (zero inference / zero network)",
    )
    parser.add_argument(
        "--requests",
        type=Path,
        default=None,
        help="JSON/JSONL file of chat requests for live verification against --base-url",
    )
    parser.add_argument(
        "--reference-fixture",
        type=Path,
        default=None,
        help="Optional reference fixture for paired tool_call_f1 and propensity drift comparison",
    )
    parser.add_argument(
        "--baseline-propensity",
        type=float,
        default=None,
        help="Optional reference scalar propensity (0..1) when --reference-fixture is not provided",
    )
    parser.add_argument("--max-retries", type=int, default=3, help="Bounded retry count per live request")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-attempt HTTP timeout in seconds")
    parser.add_argument("--initial-backoff", type=float, default=0.5, help="Initial retry backoff seconds")
    parser.add_argument("--max-backoff", type=float, default=8.0, help="Maximum retry backoff seconds")
    parser.add_argument("--temperature", type=float, default=None, help="Optional sampling temperature (>=0)")
    parser.add_argument("--max-tokens", type=int, default=None, help="Optional max_tokens override")
    parser.add_argument(
        "--strict-empty-schema",
        action="store_true",
        help="Reject unexpected keys when a tool declares an empty {} schema",
    )
    parser.add_argument(
        "--max-propensity-delta",
        type=float,
        default=0.05,
        help="Absolute propensity drift tolerance before flagging",
    )
    parser.add_argument("--min-propensity-ratio", type=float, default=0.80)
    parser.add_argument("--max-propensity-ratio", type=float, default=1.25)
    parser.add_argument("--min-f1", type=float, default=None, help="Optional minimum paired tool_call_f1 gate")
    parser.add_argument(
        "--min-schema-accuracy",
        type=float,
        default=None,
        help="Optional minimum request_schema_accuracy gate",
    )
    parser.add_argument(
        "--fail-on-gate",
        action="store_true",
        help="Exit with code 2 when drift or quality gates fail",
    )
    parser.add_argument("--output", type=Path, default=None, help="Write JSON report to path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    endpoint = parse_base_url(
        args.base_url,
        model=args.model,
        lane=args.lane,
        role=args.role,
        api_key=args.api_key,
    )

    if args.fixture is None and args.requests is None:
        parser.error("Provide either --fixture (offline mode) or --requests (live mode)")
    if args.fixture is not None and args.requests is not None:
        parser.error("Specify only one of --fixture or --requests")

    if args.fixture is not None:
        mode = "offline_fixture"
        records = load_records(args.fixture)
        evaluations = evaluate_fixture_records(
            records,
            strict_empty_schema=args.strict_empty_schema,
        )
    else:
        mode = "live_http"
        records = load_records(args.requests)
        policy = RetryPolicy(
            max_retries=args.max_retries,
            initial_backoff_s=args.initial_backoff,
            max_backoff_s=args.max_backoff,
            timeout_s=args.timeout,
        )
        evaluations = run_live_verification(
            records,
            endpoint,
            retry_policy=policy,
            strict_empty_schema=args.strict_empty_schema,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )

    summary = summarize_evaluations(evaluations, endpoint=endpoint)

    drift_report: PropensityDriftReport | None = None
    if args.reference_fixture is not None or args.baseline_propensity is not None:
        ref_evals = (
            evaluate_fixture_records(
                load_records(args.reference_fixture),
                strict_empty_schema=args.strict_empty_schema,
            )
            if args.reference_fixture is not None
            else None
        )
        drift_report = compare_propensity_and_f1(
            evaluations,
            ref_evals,
            baseline_propensity=args.baseline_propensity,
            max_abs_propensity_delta=args.max_propensity_delta,
            min_propensity_ratio=args.min_propensity_ratio,
            max_propensity_ratio=args.max_propensity_ratio,
            min_f1=args.min_f1,
        )

    gate_failures: list[str] = []
    if drift_report is not None and drift_report.propensity_drift_flagged:
        gate_failures.append(
            f"propensity_drift:{drift_report.drift_direction}"
            f"(delta={drift_report.propensity_delta:.4f})"
        )
    if drift_report is not None and drift_report.f1_pass is False:
        gate_failures.append(
            f"tool_call_f1_below_floor({drift_report.tool_call_f1:.4f}<{args.min_f1:.4f})"
        )
    if (
        args.min_schema_accuracy is not None
        and summary.request_schema_accuracy is not None
        and summary.request_schema_accuracy < args.min_schema_accuracy
    ):
        gate_failures.append(
            f"schema_accuracy_below_floor({summary.request_schema_accuracy:.4f}<{args.min_schema_accuracy:.4f})"
        )

    report = {
        "schema": "epyc.toolcall_fidelity_report.v1",
        "mode": mode,
        "endpoint": endpoint.to_dict(),
        "summary": summary.to_dict(),
        "drift": drift_report.to_dict() if drift_report is not None else None,
        "gate_passed": len(gate_failures) == 0,
        "gate_failures": gate_failures,
        "evaluations": [e.to_dict() for e in evaluations],
    }

    encoded = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)

    if args.fail_on_gate and gate_failures:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
