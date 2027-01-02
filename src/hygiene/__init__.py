"""Hermes-parity hygiene: overhead benchmark, parity linter, redaction, plugin hooks."""

from src.hygiene.hermes_parity_and_redact import (
    HOOK_SCHEMA_VERSION,
    HookContractError,
    build_clean_env,
    lint_parity_map,
    redact_params,
    redact_text,
    redact_value,
    run_overhead_benchmark,
    start_instant_mock,
    validate_hook_request,
    validate_hook_response,
)

__all__ = [
    "HOOK_SCHEMA_VERSION",
    "HookContractError",
    "build_clean_env",
    "lint_parity_map",
    "redact_params",
    "redact_text",
    "redact_value",
    "run_overhead_benchmark",
    "start_instant_mock",
    "validate_hook_request",
    "validate_hook_response",
]
from src.hygiene.cli_canary_telemetry_audit import LocalEgressProxy, audit_profiles  # noqa: F401
