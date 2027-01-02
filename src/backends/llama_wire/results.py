"""Shared InferenceResult factories, terminal-state rules, and stats helpers (A2-06)."""

from __future__ import annotations

import json
import logging
import re
import threading
from typing import Any, Callable

from src.model_server import InferenceResult

logger = logging.getLogger(__name__)


class GrammarRejection(ValueError):
    """A terminal request error that bypasses inference's RuntimeError fallback."""


class ReasoningEffortRejection(ValueError):
    """The serving template rejected the requested effort."""


_GRAMMAR_ERROR = re.compile(
    r"\b(?:llg_matcher_\w+|(?:llg|llguidance|grammar) error|llama_sampler_init_llg)\b"
    r"|\b(?:invalid|unsupported|malformed|unknown)\s+(?:[\w-]+\s+){0,2}"
    r"(?:grammar|(?:json[ _-])?schema)\b"
    r"|\b(?:(?:failed|unable) to (?:parse|compile|convert|initialize|load)"
    r"|error (?:parsing|compiling|converting))\b[^\n:]{0,80}"
    r"\b(?:grammar|json[ _-]schema|llguidance)\b"
    r"|\b(?:llguidance|grammar|json[ _-]schema)\b[\w :/()-]{0,60}"
    r"\b(?:failed|reject(?:ed|ion)|invalid|unsupported|not supported|"
    r"(?:parse|compile|compilation|conversion|syntax) error)\b"
    r"|\b(?:no llguidance support|cannot use (?:both json_schema and grammar|custom grammar))\b",
    re.IGNORECASE,
)
_GRAMMAR_ERROR_CODES = frozenset(
    {
        "grammar_error",
        "grammar_parse_error",
        "grammar_compile_error",
        "invalid_grammar",
        "invalid_schema",
        "invalid_json_schema",
        "json_schema_error",
        "llguidance_error",
        "unsupported_grammar_keyword",
    }
)
_EFFORT_ERROR = re.compile(
    r"\b(?:unsupported|invalid) reasoning[_ ]effort\b"
    r"|\breasoning[_ ]effort\b[^\n]{0,100}\b(?:not supported|unsupported|invalid|rejected)\b",
    re.IGNORECASE,
)


def raise_deterministic_rejection(error: Any, *, status: int | None = None) -> None:
    """Raise for explicit constraint or effort rejections in HTTP or SSE errors."""
    if isinstance(error, str):
        try:
            error = json.loads(error)
        except ValueError:
            pass
    if isinstance(error, dict):
        error = error.get("error", error)
    if isinstance(error, dict):
        code = error.get("code")
        if status is None and isinstance(code, int):
            status = code
        kinds = (error.get("type"), code)
        message = error.get("message")
    else:
        kinds = ()
        message = error
    # Sampler exceptions can arrive as HTTP 500 or as an in-band SSE error.
    if status not in (None, 400, 422, 500):
        return
    message = message if isinstance(message, str) else ""
    if any(isinstance(kind, str) and kind in _GRAMMAR_ERROR_CODES for kind in kinds) or (
        _GRAMMAR_ERROR.search(message)
    ):
        raise GrammarRejection(message or "llama-server rejected the grammar constraint")
    if _EFFORT_ERROR.search(message):
        raise ReasoningEffortRejection(message)


def length_stop_is_context_limit(
    completion_reason: str,
    tokens_generated: int,
    max_tokens: int,
) -> bool:
    """Return True when a 'length' stop fell short of max_tokens (slot n_ctx limit)."""
    return completion_reason == "length" and 0 < tokens_generated < int(max_tokens)


def http_status_failure(
    role_name: str,
    label: str,
    response: Any,
    elapsed: float,
    response_text_fn: Callable[[Any], str],
) -> InferenceResult:
    """Shared InferenceResult factory for non-overflow HTTP 4xx/5xx responses."""
    body = response_text_fn(response)
    raise_deterministic_rejection(body, status=response.status_code)
    return InferenceResult(
        role=role_name,
        output="",
        tokens_generated=0,
        generation_speed=0.0,
        elapsed_time=elapsed,
        success=False,
        error_message=(
            f"{label} HTTP {response.status_code}" + (f": {body[:200]}" if body else "")
        ),
        failure_stage="transport",
        failure_reason="http_status",
        completion_reason="http_error",
    )


def in_band_stream_error_result(
    role_name: str,
    label: str,
    err: Any,
    elapsed: float,
) -> InferenceResult:
    """Shared InferenceResult factory for in-band SSE error payloads."""
    raise_deterministic_rejection(err)
    err_msg = err.get("message") if isinstance(err, dict) else str(err)
    return InferenceResult(
        role=role_name,
        output="",
        tokens_generated=0,
        generation_speed=0.0,
        elapsed_time=elapsed,
        success=False,
        error_message=f"{label} stream error: {err_msg}",
        degraded=True,
        failure_stage="stream",
        failure_reason="server_error",
        completion_reason="server_error",
    )


def stream_read_timeout_result(
    role_name: str,
    chunks: list[str],
    elapsed: float,
    read_timeout: float,
    *,
    log_prefix: str,
) -> InferenceResult:
    """Shared ReadTimeout terminal-state result for both /completion and chat streams (A2-02)."""
    partial = "".join(chunks) if chunks else ""
    if partial:
        logger.warning(
            "%s read timeout after %.1fs with %d chunks for %s; returning partial content",
            log_prefix,
            elapsed,
            len(chunks),
            role_name,
        )
        return InferenceResult(
            role=role_name,
            output=partial,
            tokens_generated=0,
            generation_speed=0.0,
            elapsed_time=elapsed,
            success=False,
            partial=True,
            degraded=True,
            failure_stage="stream_read",
            failure_reason="read_timeout",
            completion_reason="read_timeout_partial",
            generation_ms=elapsed * 1000.0,
            predicted_per_second=0.0,
        )
    logger.warning(
        "%s read timeout after %.1fs with no content for %s",
        log_prefix,
        elapsed,
        role_name,
    )
    return InferenceResult(
        role=role_name,
        output="",
        tokens_generated=0,
        generation_speed=0.0,
        elapsed_time=elapsed,
        success=False,
        error_message=f"Stream read timed out after {read_timeout}s with no content",
        failure_stage="stream_read",
        failure_reason="timeout",
        completion_reason="timeout",
    )


def record_cache_stats(
    stats: Any,
    lock: threading.Lock,
    prompt_tokens: int,
    cached_tokens: int,
) -> None:
    """Thread-safe update of LlamaServerBackend.cache_stats."""
    with lock:
        stats.total_prompt_tokens += prompt_tokens
        stats.cached_prompt_tokens += cached_tokens
        if cached_tokens > 0:
            stats.cache_hits += 1
        else:
            stats.cache_misses += 1


def extract_spec_decode_telemetry(
    timings: dict[str, Any],
    role_name: str,
) -> tuple[int, int, float]:
    """Extract (n_drafted, n_accepted, accept_rate) and log when speculative decoding ran."""
    n_drafted = int(timings.get("draft_n", 0) or 0)
    n_accepted = int(timings.get("draft_n_accepted", 0) or 0)
    accept_rate = (n_accepted / n_drafted) if n_drafted > 0 else 0.0
    if n_drafted > 0:
        logger.info(
            "Spec accept: %d/%d (%.1f%%) for %s",
            n_accepted,
            n_drafted,
            accept_rate * 100,
            role_name,
        )
    return n_drafted, n_accepted, accept_rate
