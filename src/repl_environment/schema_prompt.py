"""Pure JSON-Schema validation and prompt formatting helpers for REPL mixins (A4-13).

Kept free of ``src.graph`` imports so importing ``src.repl_environment`` does not
pull in the graph orchestrator or create a circular import cycle.
"""

from __future__ import annotations

import json
from typing import Any


def validate_against_schema(answer: str, schema: dict) -> tuple[bool, str | None, Any]:
    """Parse ``answer`` as JSON and validate against a JSON-Schema ``schema``.

    Accepts any JSON-Schema dict, including ``pydantic.BaseModel.model_json_schema()``
    and hand-written schemas. Returns ``(ok, error_message_or_None, parsed_value)``.
    """
    try:
        parsed = json.loads(answer)
    except (json.JSONDecodeError, TypeError) as e:
        return False, f"FINAL value is not valid JSON: {e}", None
    try:
        import jsonschema  # type: ignore[import-untyped]

        jsonschema.validate(parsed, schema)
    except Exception as e:
        path = getattr(e, "json_path", "") or ""
        msg = getattr(e, "message", "") or str(e)
        err = f"{msg} (at {path})" if path else msg
        return False, err, parsed
    return True, None, parsed


def render_schema_preamble(schema: dict) -> str:
    """Prompt prefix for schema-constrained child/delegate LLM calls."""
    return (
        "Return only a JSON value matching this JSON Schema. Do not wrap it in markdown "
        "or add prose.\n```json\n"
        + json.dumps(schema, indent=2)
        + "\n```"
    )


def render_schema_retry_prompt(
    original_prompt: str,
    schema: dict,
    err: str,
    rejected: str,
    max_rejected_chars: int = 500,
) -> str:
    """Prompt asking a child/delegate LLM to repair a schema validation failure."""
    rejected_trunc = rejected[:max_rejected_chars]
    if len(rejected) > max_rejected_chars:
        rejected_trunc += f"...[truncated {len(rejected) - max_rejected_chars} chars]"
    return (
        f"{render_schema_preamble(schema)}\n\n"
        "Your previous response failed schema validation.\n"
        f"Validation error: {err}\n"
        f"Rejected response: {rejected_trunc}\n\n"
        f"Original task:\n{original_prompt}"
    )
