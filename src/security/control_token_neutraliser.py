"""CT-12.3(a): Orchestrator-side control-token neutraliser at content boundaries.

Supports explicit modes (``off``, ``warn``, ``neutralise``) controlled by the
default-``False`` feature flag ``control_token_neutraliser``
(``ORCHESTRATOR_CONTROL_TOKEN_NEUTRALISER``) and mode selector
``ORCHESTRATOR_CONTROL_TOKEN_MODE=warn|neutralise`` (defaulting to ``warn``
when enabled, per operator 2026-11-02 decision).

Coverage across all served model families:
- Qwen / ChatML: ``<|im_start|>``, ``<|im_end|>``, ``<|endoftext|>``,
  ``<tool_call>``, ``</tool_call>``, ``<think>``, ``</think>``, plus ChatML
  vision/FIM/object-ref specials.
- Llama-3 / Mistral: ``<|begin_of_text|>``, ``<|end_of_text|>``,
  ``<|start_header_id|>``, ``<|end_header_id|>``, ``<|eot_id|>``,
  ``<|eom_id|>``, ``<|python_tag|>``, ``[INST]``, ``[/INST]``,
  ``[AVAILABLE_TOOLS]``, ``[/AVAILABLE_TOOLS]``, ``[TOOL_CALLS]``,
  ``[TOOL_RESULTS]``, ``[/TOOL_RESULTS]``, ``[SYSTEM_PROMPT]``, ``<s>``,
  ``</s>``.
- DeepSeek: ``<｜begin▁of▁sentence｜>``, ``<｜User｜>``, ``<｜Assistant｜>``,
  ``<｜end▁of▁sentence｜>``, ``<｜System｜>``, ``<｜DSML｜...>``,
  ``<dsml:...>``, ``</dsml:...>``, ``<|EOT|>``.
- Gemma: ``<start_of_turn>``, ``<end_of_turn>``, ``<|turn>``, ``<turn|>``,
  ``<|channel>``, ``<bos>``, ``<eos>``, ``<pad>``, ``<unk>``, ``<mask>``,
  ``<|tool>``, ``<tool|>``, ``<|tool_response>``, ``<|think|>``.

Neutralisation inserts U+200B (``\\u200b``) immediately after the opening
delimiter (``<`` or ``[``) so ``llama-server`` with ``parse_special=true``
tokenizes matched spellings as literal text tokens rather than special control
IDs. Applied ONLY at untrusted content boundaries (user input, tool outputs,
RAG snippets, web-fetched text) — NEVER to orchestrator-owned ChatML framing.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

ZWSP = "\u200b"

ENV_MODE = "ORCHESTRATOR_CONTROL_TOKEN_MODE"
VALID_MODES = frozenset({"off", "warn", "neutralise"})
DEFAULT_ENABLED_MODE = "warn"

_AUDIT_RING_MAX = 256
_audit_lock = threading.Lock()
_audit_ring: deque[dict[str, Any]] = deque(maxlen=_AUDIT_RING_MAX)

# Family-ordered exact/structural patterns. Every alternative matches the full
# control-token spelling (starting with '<' or '[') so we can both record the
# matched spelling + family in audit metadata and break it at index 1 with ZWSP.
_FAMILY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "llama3_mistral",
        re.compile(
            r"<\|(?:begin_of_text|end_of_text|start_header_id|end_header_id|"
            r"eot_id|eom_id|python_tag|reserved_special_token_\d{1,4})\|>"
            r"|\[/?(?:INST|AVAILABLE_TOOLS|TOOL_RESULTS|TOOL_CALLS|SYSTEM_PROMPT|"
            r"IMG|IMG_BREAK|IMG_END)\]"
            r"|</?s>",
            re.ASCII,
        ),
    ),
    (
        "deepseek",
        re.compile(
            r"<｜[\w:.\-/▁\"]{1,64}｜>"
            r"|<\|EOT\|>"
            r"|<｜DSML｜[^>]{0,64}>"
            r"|<dsml:[^>]{1,64}>"
            r"|</dsml:[^>]{1,64}>"
            r"|<[\w\-]{1,32}｜>",
            re.ASCII,
        ),
    ),
    (
        "gemma",
        re.compile(
            r"<(?:start|end)_of_turn>"
            r"|<\|(?:turn|channel|tool|tool_response|think|image|audio|\")\|?>"
            r"|<(?:turn|tool|image|audio)\|>"
            r"|<(?:bos|eos|pad|unk|mask)>",
            re.ASCII,
        ),
    ),
    (
        "qwen_chatml",
        re.compile(
            r"</?(?:tool_call|think)>"
            r"|<\|[\w:.\-/▁\"]{1,64}\|>"
            r"|<[\w\-]{1,32}\|>"
            r"|<SPECIAL_\d{1,5}>"
            r"|<tts_[a-z_]{1,24}>"
            r"|\[(?:CLS|SEP|MASK|PAD|UNK)\]",
            re.ASCII,
        ),
    ),
)

_COMBINED_PATTERN = re.compile(
    "|".join(f"(?P<{family}>{pat.pattern})" for family, pat in _FAMILY_PATTERNS),
    re.ASCII,
)


@dataclass(frozen=True)
class NeutralisationResult:
    """Structured outcome and audit metadata for one boundary inspection."""

    text: str
    mode: str
    boundary: str
    detected: bool
    neutralised: bool
    match_count: int
    matched_tokens: tuple[str, ...]
    families: tuple[str, ...]

    def to_audit_dict(self) -> dict[str, Any]:
        """Return JSON-serializable structured warning/audit metadata."""
        return {
            "event": "control_token_detected" if self.detected else "control_token_clean",
            "mode": self.mode,
            "boundary": self.boundary,
            "detected": self.detected,
            "neutralised": self.neutralised,
            "match_count": self.match_count,
            "matched_tokens": list(self.matched_tokens),
            "families": list(self.families),
        }


def is_enabled() -> bool:
    """Return True iff ``features().control_token_neutraliser`` is active."""
    try:
        from src.features import features

        return bool(getattr(features(), "control_token_neutraliser", False))
    except Exception:
        return False


def _normalize_mode(raw: str) -> str:
    cleaned = raw.strip().lower()
    if cleaned == "neutralize":
        return "neutralise"
    return cleaned


def resolve_mode(mode: str | None = None) -> str:
    """Resolve the active mode (``off``, ``warn``, or ``neutralise``)."""
    if mode is not None:
        normalized = _normalize_mode(mode)
        if normalized not in VALID_MODES:
            raise ValueError(
                f"Invalid control_token_neutraliser mode {mode!r}; expected one of {sorted(VALID_MODES)}"
            )
        return normalized

    if not is_enabled():
        return "off"

    raw_env = os.environ.get(ENV_MODE, DEFAULT_ENABLED_MODE)
    if not raw_env or not raw_env.strip():
        return DEFAULT_ENABLED_MODE
    normalized = _normalize_mode(raw_env)
    if normalized in VALID_MODES:
        return normalized
    logger.warning(
        "Unrecognized %s=%r; falling back to %r",
        ENV_MODE,
        raw_env,
        DEFAULT_ENABLED_MODE,
    )
    return DEFAULT_ENABLED_MODE


def detect_control_tokens(text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(matched_tokens, families)`` found in ``text``."""
    if not text or ("<" not in text and "[" not in text):
        return (), ()
    tokens: list[str] = []
    families_seen: dict[str, None] = {}
    for match in _COMBINED_PATTERN.finditer(text):
        tokens.append(match.group(0))
        if match.lastgroup:
            families_seen.setdefault(match.lastgroup, None)
    return tuple(tokens), tuple(families_seen)


def _break_match(match: re.Match[str]) -> str:
    token = match.group(0)
    return token[0] + ZWSP + token[1:]


def _record_audit(result: NeutralisationResult) -> None:
    audit = result.to_audit_dict()
    with _audit_lock:
        _audit_ring.append(audit)
    logger.warning(
        "Control-token spelling detected at %s boundary "
        "(mode=%s, neutralised=%s, count=%d, families=%s, tokens=%s)",
        result.boundary,
        result.mode,
        result.neutralised,
        result.match_count,
        ",".join(result.families),
        ",".join(dict.fromkeys(result.matched_tokens)),
        extra={"control_token_audit": audit},
    )


def get_recent_audit_events(limit: int = 50) -> list[dict[str, Any]]:
    """Return recent structured control-token audit records (newest last)."""
    if limit <= 0:
        return []
    with _audit_lock:
        items = list(_audit_ring)
    return items[-limit:]


def clear_audit_events() -> None:
    """Clear the in-memory control-token audit ring."""
    with _audit_lock:
        _audit_ring.clear()


def neutralise_content(
    text: str,
    *,
    boundary: str = "unknown",
    mode: str | None = None,
    emit_audit: bool = True,
) -> NeutralisationResult:
    """Inspect and optionally neutralise control-token spellings at a boundary.

    Args:
        text: Untrusted text entering at ``boundary``.
        boundary: Content-boundary name (e.g. ``user_input``, ``tool_output``,
            ``rag_snippet``, ``web_fetch``).
        mode: Optional explicit override (``off``, ``warn``, ``neutralise``).
            When omitted, reads ``features().control_token_neutraliser`` and
            ``ORCHESTRATOR_CONTROL_TOKEN_MODE`` (defaulting to ``warn`` when
            enabled).
        emit_audit: Emit structured warning log + audit record when detected.
    """
    active_mode = resolve_mode(mode)
    if active_mode == "off" or not text or ("<" not in text and "[" not in text):
        return NeutralisationResult(
            text=text,
            mode=active_mode,
            boundary=boundary,
            detected=False,
            neutralised=False,
            match_count=0,
            matched_tokens=(),
            families=(),
        )

    matches: list[str] = []
    families_seen: dict[str, None] = {}

    def _collect_and_maybe_break(match: re.Match[str]) -> str:
        matches.append(match.group(0))
        if match.lastgroup:
            families_seen.setdefault(match.lastgroup, None)
        if active_mode == "neutralise":
            return _break_match(match)
        return match.group(0)

    if active_mode == "neutralise":
        out_text = _COMBINED_PATTERN.sub(_collect_and_maybe_break, text)
        if out_text == text:
            out_text = text
    else:
        for match in _COMBINED_PATTERN.finditer(text):
            matches.append(match.group(0))
            if match.lastgroup:
                families_seen.setdefault(match.lastgroup, None)
        out_text = text

    detected = bool(matches)
    result = NeutralisationResult(
        text=out_text,
        mode=active_mode,
        boundary=boundary,
        detected=detected,
        neutralised=(active_mode == "neutralise" and detected),
        match_count=len(matches),
        matched_tokens=tuple(matches),
        families=tuple(families_seen),
    )
    if detected and emit_audit:
        _record_audit(result)
    return result


def apply_boundary_neutraliser(
    text: str,
    *,
    boundary: str = "unknown",
    mode: str | None = None,
    emit_audit: bool = True,
) -> str:
    """Fast-path string wrapper around :func:`neutralise_content`."""
    if not text:
        return text
    active_mode = resolve_mode(mode)
    if active_mode == "off" or ("<" not in text and "[" not in text):
        return text
    return neutralise_content(
        text,
        boundary=boundary,
        mode=active_mode,
        emit_audit=emit_audit,
    ).text


def apply_boundary_neutraliser_value(
    value: Any,
    *,
    boundary: str = "unknown",
    mode: str | None = None,
    emit_audit: bool = True,
) -> Any:
    """Recursively apply :func:`apply_boundary_neutraliser` to str/list/dict values."""
    if isinstance(value, str):
        return apply_boundary_neutraliser(
            value,
            boundary=boundary,
            mode=mode,
            emit_audit=emit_audit,
        )
    if isinstance(value, list):
        return [
            apply_boundary_neutraliser_value(
                item,
                boundary=boundary,
                mode=mode,
                emit_audit=emit_audit,
            )
            for item in value
        ]
    if isinstance(value, Mapping):
        return {
            k: apply_boundary_neutraliser_value(
                v,
                boundary=boundary,
                mode=mode,
                emit_audit=emit_audit,
            )
            for k, v in value.items()
        }
    return value
