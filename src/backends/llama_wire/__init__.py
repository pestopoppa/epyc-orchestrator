"""Shared wire-level helpers for LlamaServerBackend request lanes (A2-06)."""

from src.backends.llama_wire.payloads import (
    build_chat_payload,
    request_timeout,
    sanitize_json_schema_for_llama_gbnf,
    strip_chat_template,
)
from src.backends.llama_wire.results import (
    extract_spec_decode_telemetry,
    http_status_failure,
    in_band_stream_error_result,
    length_stop_is_context_limit,
    record_cache_stats,
    stream_read_timeout_result,
)

__all__ = [
    "build_chat_payload",
    "extract_spec_decode_telemetry",
    "http_status_failure",
    "in_band_stream_error_result",
    "length_stop_is_context_limit",
    "record_cache_stats",
    "request_timeout",
    "sanitize_json_schema_for_llama_gbnf",
    "stream_read_timeout_result",
    "strip_chat_template",
]
