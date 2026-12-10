"""Prefix-freeze audit and request-scoped authority provenance.

Authority spans come ONLY from structured request messages whose role is
system/developer. They are never parsed out of rendered context text, so tool
output that imitates a role label cannot become authority.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from typing import Any

AUTHORITY_ROLES = ("system", "developer")
AUTHORITY_HEADER = "[Protected Authority"
AUTHORITY_FOOTER = "[/Protected Authority]"
_FORGED_RE = re.compile(r"(?i)\[(/?)\s*protected authority")

_SPANS: ContextVar[tuple[tuple[str, str], ...]] = ContextVar("authority_spans", default=())


def set_request_authority_spans(messages: Sequence[Mapping[str, Any]]) -> None:
    """Record this request's system/developer messages (replaces any earlier value)."""
    _SPANS.set(
        tuple(
            (str(m.get("role")), str(m.get("content")))
            for m in messages
            if m.get("role") in AUTHORITY_ROLES and m.get("content")
        )
    )


def current_authority_spans() -> list[dict[str, str]]:
    return [
        {"role": role, "content": content, "provenance": "request.messages"}
        for role, content in _SPANS.get()
    ]


def defang_authority_markers(text: str) -> str:
    """Rewrite protected-block markers found in unprotected text."""
    return _FORGED_RE.sub(r"[\1Untrusted Authority", text)


def render_authority_blocks(spans: Any) -> str:
    """Verbatim, role/provenance-tagged blocks for the trusted spans ("" if none)."""
    if not isinstance(spans, list):
        return ""
    return "\n\n".join(
        f"{AUTHORITY_HEADER} role={s['role']} provenance={s['provenance']}]\n"
        f"{s['content']}\n{AUTHORITY_FOOTER}"
        for s in spans
        if s.get("role") in AUTHORITY_ROLES
    )


class PrefixFreezeAuditor:
    """Audit successive rendered requests of ONE context window.

    The first observation freezes the prefix and tool catalog; each later one
    must keep both and only append to the admitted history. Call ``reset()`` at
    a committed compaction (a new window).
    """

    _VOLATILE = (
        ("timestamp", re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")),
        ("uuid", re.compile(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b")),
        ("request_id", re.compile(r"\b(?:chatcmpl|req)-[0-9a-zA-Z]{6,}")),
        ("epoch_seconds", re.compile(r"\b1[6-9]\d{8}\b")),
    )

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._frozen: tuple[str, str] | None = None
        self._history: list[str] = []

    def observe(self, *, prefix: str, tool_catalog: str, history: Sequence[str]) -> list[str]:
        """Return the violations of this request (empty list = frozen)."""
        violations = [
            f"volatile_prefix_field:{name}"
            for name, rx in self._VOLATILE
            if rx.search(f"{prefix}\n{tool_catalog}")
        ]
        if self._frozen is None:
            self._frozen = (prefix, tool_catalog)
        else:
            if prefix != self._frozen[0]:
                violations.append("prefix_drift")
            if tool_catalog != self._frozen[1]:
                violations.append("tool_catalog_drift")
            if list(history[: len(self._history)]) != self._history:
                violations.append("admitted_history_mutation")
        self._history = list(history)
        return violations
