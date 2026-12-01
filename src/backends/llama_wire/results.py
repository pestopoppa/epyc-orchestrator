"""Shared InferenceResult factories, terminal-state rules, and stats helpers (A2-06)."""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable

from src.model_server import InferenceResult

logger = logging.getLogger(__name__)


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
    return InferenceResult(
        role=role_name,
        output="",
        tokens_generated=0,
        generation_speed=0.0,
        elapsed_time=elapsed,
        success=False,
        error_message=(
            f"{label} HTTP {response.status_code}"
            + (f": {body[:200]}" if body else "")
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
