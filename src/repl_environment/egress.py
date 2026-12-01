"""D-i: Canonical registry and explicit bounds for kernel-to-context egress channels.

Every route through which the REPL kernel emits text into model context is
enumerated in :data:`KERNEL_EGRESS_CHANNELS` with explicit character/byte caps
and deterministic truncation markers:

1. ``stdout``          — ``print()`` / ``sys.stdout`` captured during cell execution
2. ``stderr``          — ``sys.stderr`` captured during cell execution
3. ``final_expr_repr`` — opt-in auto-rendered ``repr()`` of a cell's final expression
4. ``traceback``       — exception / traceback / syntax / security error text
5. ``state_summary``   — ``REPLEnvironment.get_state()`` namespace digest
6. ``tool_output``     — ``TOOL()`` / ``CALL()`` / structured observation / wrapped tool results
7. ``artifact_summary`` — ``artifacts`` entries summarized into ``get_state()``

When ``features().repl_explicit_egress_bounds`` is ``False`` (the default),
legacy REPL output formatting is preserved unchanged. When enabled, every
channel is strictly bounded to its declared ``max_chars`` and ``max_bytes``
(including the truncation marker), and ``final_expr_repr`` remains suppressed
unless explicitly opted in via ``features().opt_in_final_expr_render``,
``REPLConfig.opt_in_final_expr_render``, or ``execute(..., render_final_expr=True)``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EgressChannelSpec:
    """Bounds and policy metadata for one kernel-to-context egress channel."""

    name: str
    max_chars: int
    max_bytes: int
    truncation_marker_template: str
    description: str
    opt_in_required: bool = False
    aliases: tuple[str, ...] = ()

    def format_marker(self, omitted: int) -> str:
        """Render the deterministic truncation marker for *omitted* characters."""
        return self.truncation_marker_template.format(
            channel=self.name,
            omitted=max(0, int(omitted)),
        )


KERNEL_EGRESS_CHANNELS: dict[str, EgressChannelSpec] = {
    "stdout": EgressChannelSpec(
        name="stdout",
        max_chars=8192,
        max_bytes=32768,
        truncation_marker_template="\n...[truncated {omitted} chars on channel '{channel}']",
        description="Standard output captured during REPL cell execution.",
    ),
    "stderr": EgressChannelSpec(
        name="stderr",
        max_chars=4096,
        max_bytes=16384,
        truncation_marker_template="\n...[truncated {omitted} chars on channel '{channel}']",
        description="Standard error captured during REPL cell execution.",
    ),
    "final_expr_repr": EgressChannelSpec(
        name="final_expr_repr",
        max_chars=2048,
        max_bytes=8192,
        truncation_marker_template="\n...[truncated {omitted} chars on channel '{channel}']",
        description="Opt-in repr() of a cell's trailing expression statement.",
        opt_in_required=True,
    ),
    "traceback": EgressChannelSpec(
        name="traceback",
        max_chars=2048,
        max_bytes=8192,
        truncation_marker_template="\n...[truncated {omitted} chars on channel '{channel}']",
        description="Exception, syntax error, security error, or traceback text in ExecutionResult.error.",
        aliases=("exception",),
    ),
    "state_summary": EgressChannelSpec(
        name="state_summary",
        max_chars=8192,
        max_bytes=32768,
        truncation_marker_template="\n...[truncated {omitted} chars on channel '{channel}']",
        description="Namespace and state summary returned by REPLEnvironment.get_state().",
    ),
    "tool_output": EgressChannelSpec(
        name="tool_output",
        max_chars=4096,
        max_bytes=16384,
        truncation_marker_template="\n...[truncated {omitted} chars on channel '{channel}']",
        description="Wrapped tool outputs and structured-mode tool observations.",
    ),
    "artifact_summary": EgressChannelSpec(
        name="artifact_summary",
        max_chars=2048,
        max_bytes=8192,
        truncation_marker_template="\n...[truncated {omitted} chars on channel '{channel}']",
        description="Artifact preview lines rendered inside REPLEnvironment.get_state().",
    ),
}

_CHANNEL_ALIASES: dict[str, str] = {
    alias: canonical
    for canonical, spec in KERNEL_EGRESS_CHANNELS.items()
    for alias in spec.aliases
}


def get_egress_channel_spec(channel: str) -> EgressChannelSpec:
    """Look up an :class:`EgressChannelSpec` by canonical name or alias."""
    canonical = _CHANNEL_ALIASES.get(channel, channel)
    if canonical not in KERNEL_EGRESS_CHANNELS:
        known = ", ".join(sorted(KERNEL_EGRESS_CHANNELS))
        raise KeyError(f"Unknown kernel egress channel {channel!r} (known: {known})")
    return KERNEL_EGRESS_CHANNELS[canonical]


def _truncate_utf8_prefix(text: str, max_chars: int, max_bytes: int) -> str:
    """Return the longest prefix of *text* fitting within both char and UTF-8 byte caps."""
    if max_chars <= 0 or max_bytes <= 0 or not text:
        return ""
    clipped = text[:max_chars]
    if len(clipped.encode("utf-8")) <= max_bytes:
        return clipped
    lo, hi = 0, len(clipped)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(clipped[:mid].encode("utf-8")) <= max_bytes:
            lo = mid
        else:
            hi = mid - 1
    return clipped[:lo]


def bound_egress_channel(
    channel: str,
    text: str,
    *,
    max_chars: int | None = None,
    max_bytes: int | None = None,
) -> tuple[str, bool]:
    """Enforce the per-channel char and UTF-8 byte bounds on *text*.

    Guarantees that the returned string (including the truncation marker) is
    within both ``max_chars`` and ``max_bytes``.

    Returns:
        ``(bounded_text, was_truncated)``.
    """
    spec = get_egress_channel_spec(channel)
    cap_chars = spec.max_chars if max_chars is None else max(0, int(max_chars))
    cap_bytes = spec.max_bytes if max_bytes is None else max(0, int(max_bytes))

    if text is None:
        text = ""
    elif not isinstance(text, str):
        text = str(text)

    if len(text) <= cap_chars and len(text.encode("utf-8")) <= cap_bytes:
        return text, False

    worst_marker = spec.format_marker(len(text))
    worst_marker_bytes = len(worst_marker.encode("utf-8"))
    head_chars_budget = max(0, cap_chars - len(worst_marker))
    head_bytes_budget = max(0, cap_bytes - worst_marker_bytes)

    head = _truncate_utf8_prefix(text, head_chars_budget, head_bytes_budget)
    marker = spec.format_marker(len(text) - len(head))
    combined = head + marker

    # Shrink head if marker somehow still exceeded cap (e.g., very tight custom caps).
    while head and (len(combined) > cap_chars or len(combined.encode("utf-8")) > cap_bytes):
        head = head[:-1]
        marker = spec.format_marker(len(text) - len(head))
        combined = head + marker

    if len(combined) > cap_chars or len(combined.encode("utf-8")) > cap_bytes:
        combined = _truncate_utf8_prefix(marker, cap_chars, cap_bytes)

    return combined, True


def egress_bounds_enabled() -> bool:
    """Return True when strict per-channel egress bounding is enabled."""
    from src.features import features

    return bool(getattr(features(), "repl_explicit_egress_bounds", False))


def final_expr_render_enabled() -> bool:
    """Return True when cell final-expression auto-rendering is opted in via feature flag."""
    from src.features import features

    return bool(getattr(features(), "opt_in_final_expr_render", False))
