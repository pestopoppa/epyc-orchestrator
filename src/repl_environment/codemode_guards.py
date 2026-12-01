"""CODEMODE-GUARDS (intake-2789): per-cell per-tool call cap and middle output truncation.

All behavior in this module is gated behind the default-OFF ``codemode_guards``
feature flag (``ORCHESTRATOR_CODEMODE_GUARDS`` / ``ORCHESTRATOR_FEATURE_CODEMODE_GUARDS``).
When ``codemode_guards`` is False, callers must preserve 100% byte-identical
legacy REPL behavior.
"""

from __future__ import annotations

import json
from typing import Any

from src.flag_env import flag_env
from src.repl_environment.types import REPLError

ENV_PER_TOOL_CALL_CAP = "ORCHESTRATOR_CODEMODE_PER_TOOL_CALL_CAP"
ENV_OUTPUT_MAX_CHARS = "ORCHESTRATOR_CODEMODE_OUTPUT_MAX_CHARS"
ENV_OUTPUT_MAX_TOKENS = "ORCHESTRATOR_CODEMODE_OUTPUT_MAX_TOKENS"

DEFAULT_PER_TOOL_CALL_CAP = 25
DEFAULT_OUTPUT_MAX_CHARS = 8192
DEFAULT_OUTPUT_MAX_TOKENS = 0  # 0 disables independent token cap unless configured
CHARS_PER_TOKEN = 4


class CodemodeCallLimitError(REPLError):
    """Structured non-retryable refusal raised when a cell exceeds a per-tool call cap."""

    error_type: str = "call_limit"
    retryable: bool = False

    def __init__(self, tool_name: str, cap: int, observed_count: int) -> None:
        self.tool_name = str(tool_name)
        self.cap = int(cap)
        self.observed_count = int(observed_count)
        self.error_type = "call_limit"
        self.retryable = False
        super().__init__(
            json.dumps(
                {
                    "error_type": self.error_type,
                    "retryable": self.retryable,
                    "tool_name": self.tool_name,
                    "cap": self.cap,
                    "observed_count": self.observed_count,
                },
                sort_keys=True,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the structured non-retryable ``call_limit`` error payload."""
        return {
            "ok": False,
            "error_type": self.error_type,
            "retryable": self.retryable,
            "tool_name": self.tool_name,
            "cap": self.cap,
            "observed_count": self.observed_count,
            "message": (
                f"Per-cell call cap exceeded for tool {self.tool_name!r}: "
                f"{self.observed_count} > {self.cap}"
            ),
        }


def enabled() -> bool:
    """Return True when the ``codemode_guards`` feature flag is active."""
    from src.features import features

    return bool(getattr(features(), "codemode_guards", False))


def _read_nonneg_int_env(name: str, default: int) -> int:
    raw = flag_env().get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return max(0, int(str(raw).strip()))
    except ValueError:
        return default


def resolve_per_tool_call_cap(config: Any | None = None) -> int:
    """Resolve the configured per-cell per-tool call cap (0 disables)."""
    cfg_val = getattr(config, "codemode_per_tool_call_cap", None) if config is not None else None
    if cfg_val is not None:
        return max(0, int(cfg_val))
    return _read_nonneg_int_env(ENV_PER_TOOL_CALL_CAP, DEFAULT_PER_TOOL_CALL_CAP)


def resolve_output_limits(config: Any | None = None) -> tuple[int, int]:
    """Resolve ``(max_chars, max_tokens)`` for middle cell-output truncation."""
    cfg_chars = getattr(config, "codemode_output_max_chars", None) if config is not None else None
    if cfg_chars is not None:
        max_chars = max(0, int(cfg_chars))
    else:
        raw_chars = flag_env().get(ENV_OUTPUT_MAX_CHARS)
        if raw_chars is not None and str(raw_chars).strip() != "":
            max_chars = _read_nonneg_int_env(ENV_OUTPUT_MAX_CHARS, DEFAULT_OUTPUT_MAX_CHARS)
        else:
            output_cap = getattr(config, "output_cap", None) if config is not None else None
            if output_cap is not None:
                max_chars = max(0, min(DEFAULT_OUTPUT_MAX_CHARS, int(output_cap)))
            else:
                max_chars = DEFAULT_OUTPUT_MAX_CHARS

    cfg_tokens = getattr(config, "codemode_output_max_tokens", None) if config is not None else None
    if cfg_tokens is not None:
        max_tokens = max(0, int(cfg_tokens))
    else:
        max_tokens = _read_nonneg_int_env(ENV_OUTPUT_MAX_TOKENS, DEFAULT_OUTPUT_MAX_TOKENS)

    return max_chars, max_tokens


def check_and_increment_tool_call(
    counts: dict[str, int],
    tool_name: str,
    cap: int,
) -> int:
    """Increment per-cell count for *tool_name* and enforce *cap* before dispatch."""
    observed = counts.get(tool_name, 0) + 1
    counts[tool_name] = observed
    if cap > 0 and observed > cap:
        raise CodemodeCallLimitError(tool_name, cap, observed)
    return observed


def estimate_tokens(text: str, *, chars_per_token: int = CHARS_PER_TOKEN) -> int:
    """Deterministic character-based token estimate (ceiling division)."""
    if not text:
        return 0
    step = max(1, int(chars_per_token))
    return (len(text) + step - 1) // step


def _format_middle_marker(
    orig_chars: int,
    orig_tokens: int,
    head_len: int,
    tail_len: int,
    *,
    chars_per_token: int = CHARS_PER_TOKEN,
) -> str:
    omitted_chars = max(0, orig_chars - head_len - tail_len)
    step = max(1, int(chars_per_token))
    omitted_tokens = (omitted_chars + step - 1) // step if omitted_chars else 0
    span_end = orig_chars - tail_len
    return (
        f"\n...[truncated middle: {omitted_chars} chars (~{omitted_tokens} tokens) omitted "
        f"(span {head_len}:{span_end}); original {orig_chars} chars (~{orig_tokens} tokens)]...\n"
    )


def truncate_middle_output(
    text: str,
    *,
    max_chars: int | None = None,
    max_tokens: int | None = None,
    chars_per_token: int = CHARS_PER_TOKEN,
) -> tuple[str, bool]:
    """Perform deterministic head+tail truncation with an original-count/span marker.

    Returns:
        ``(output_text, was_truncated)``
    """
    if not text:
        return text, False

    orig_chars = len(text)
    orig_tokens = estimate_tokens(text, chars_per_token=chars_per_token)

    char_cap = int(max_chars) if max_chars is not None and int(max_chars) > 0 else None
    token_cap = int(max_tokens) if max_tokens is not None and int(max_tokens) > 0 else None

    exceeds_chars = char_cap is not None and orig_chars > char_cap
    exceeds_tokens = token_cap is not None and orig_tokens > token_cap
    if not exceeds_chars and not exceeds_tokens:
        return text, False

    step = max(1, int(chars_per_token))
    caps: list[int] = []
    if char_cap is not None:
        caps.append(char_cap)
    if token_cap is not None:
        caps.append(token_cap * step)
    budget = min(caps)

    probe_marker = _format_middle_marker(
        orig_chars,
        orig_tokens,
        budget // 2,
        budget // 2,
        chars_per_token=step,
    )
    avail = budget - len(probe_marker)
    if avail <= 0:
        return probe_marker[:budget], True

    head_len = (avail + 1) // 2 if avail >= 2 else avail
    tail_len = avail - head_len

    for _ in range(4):
        marker = _format_middle_marker(
            orig_chars,
            orig_tokens,
            head_len,
            tail_len,
            chars_per_token=step,
        )
        total = head_len + len(marker) + tail_len
        if total <= budget:
            break
        overflow = total - budget
        trim_tail = min(tail_len - 1 if tail_len > 1 else tail_len, (overflow + 1) // 2)
        tail_len -= trim_tail
        rem = overflow - trim_tail
        if rem > 0:
            trim_head = min(head_len - 1 if head_len > 1 else head_len, rem)
            head_len -= trim_head

    marker = _format_middle_marker(
        orig_chars,
        orig_tokens,
        head_len,
        tail_len,
        chars_per_token=step,
    )
    head = text[:head_len] if head_len > 0 else ""
    tail = text[orig_chars - tail_len :] if tail_len > 0 else ""
    combined = f"{head}{marker}{tail}"
    if len(combined) > budget:
        combined = marker[:budget]
    return combined, True


def truncate_cell_output(text: str, *, config: Any | None = None) -> tuple[str, bool]:
    """Apply middle truncation using configured ``codemode_guards`` char/token limits."""
    max_chars, max_tokens = resolve_output_limits(config)
    return truncate_middle_output(text, max_chars=max_chars, max_tokens=max_tokens)


def parse_call_limit_error_detail(etype: str | None, emsg: str | None) -> dict[str, Any] | None:
    """Reconstruct ``CodemodeCallLimitError.to_dict()`` from serialized error fields if applicable."""
    if etype != "CodemodeCallLimitError" or not emsg:
        return None
    try:
        data = json.loads(emsg)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("error_type") != "call_limit":
        return None
    return {
        "ok": False,
        "error_type": "call_limit",
        "retryable": bool(data.get("retryable", False)),
        "tool_name": str(data.get("tool_name", "")),
        "cap": int(data.get("cap", 0)),
        "observed_count": int(data.get("observed_count", 0)),
        "message": (
            f"Per-cell call cap exceeded for tool {data.get('tool_name', '')!r}: "
            f"{data.get('observed_count', 0)} > {data.get('cap', 0)}"
        ),
    }
