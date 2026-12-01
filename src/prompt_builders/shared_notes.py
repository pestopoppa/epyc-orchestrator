"""D-d: Zero-LLM Grounding Admission Gate & Prefix-Stable Shared Notes Block.

Implements the deterministic foundation for shared/pinned notes per
``handoffs/active/memory-program.md`` (D-d acceptance; intake-1803 / intake-1820):

1. **Append-only immutable log (`SharedNote`, `SharedNoteLog`)**:
   - Monotonic ``seq_id`` assignment (1, 2, ...).
   - Event-triggered writes only (``"subtask_result"`` | ``"grounded_fact"``);
     synchronous ``"per_step"`` broadcasts are rejected per the DeLM 10.8-12.6x
     cost bound.
2. **Deterministic zero-LLM grounding admission gate (`admit_shared_note`)**:
   - Verbatim-anchor check (0 LLM calls): every cited ``quote`` / ``span`` in
     ``candidate.cited_spans`` must appear verbatim in ``source_outputs[source_id]``.
   - Execution-record check (0 LLM calls): any note claiming a result
     (``claim_kind == "result"`` or ``trigger == "subtask_result"``) must
     reference an ``execution_id`` present in ``execution_ids``.
   - Hard guardrails: summary/gist compression and LLM faithfulness stage stay
     strictly OFF (``allow_llm_stage=False``, ``max_llm_calls=0``) and admission
     is never routed to the architect.
3. **Prefix-stable append-only renderer (`render_shared_notes_prefix`,
   `compose_worker_prompt_with_notes`, `verify_prefix_stability`)**:
   - Renders admitted notes strictly append-only in admission order.
   - Byte-identical across all viewers/workers (no viewer-specific headers,
     timestamps-at-render, or random IDs).
   - Places the notes block strictly BEFORE any per-worker, per-step, or tools
     content so KV-cache prefixes remain intact.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from typing import Any

from src.security.control_tokens import neutralise_control_tokens

ALLOWED_TRIGGERS: frozenset[str] = frozenset({"subtask_result", "grounded_fact"})
REJECTED_TRIGGERS: frozenset[str] = frozenset({"per_step", "step_sync", "periodic"})
ALLOWED_CLAIM_KINDS: frozenset[str] = frozenset({"fact", "result"})

# Hard guardrails: zero-LLM deterministic gate; summary compression & architect routing OFF.
ALLOW_LLM_STAGE_DEFAULT: bool = False
MAX_LLM_CALLS_HARD_CAP: int = 0
ENABLE_SUMMARY_COMPRESSION_DEFAULT: bool = False
ARCHITECT_ADMISSION_ALLOWED: bool = False

SHARED_NOTES_HEADER: str = "## Shared Notes (append-only, grounded)"


@dataclass(frozen=True, init=False)
class CitedSpan:
    """Immutable verbatim anchor pointing into a named source output."""

    source_id: str
    span: str

    def __init__(
        self,
        source_id: str,
        span: str | None = None,
        *,
        quote: str | None = None,
    ) -> None:
        resolved = span if span is not None else quote
        if resolved is None:
            raise ValueError("CitedSpan requires 'span' or 'quote'")
        object.__setattr__(self, "source_id", str(source_id))
        object.__setattr__(self, "span", str(resolved))

    @property
    def quote(self) -> str:
        """Alias for ``span``."""
        return self.span


def _coerce_cited_span(item: CitedSpan | Mapping[str, Any] | tuple[str, str]) -> CitedSpan:
    if isinstance(item, CitedSpan):
        return item
    if isinstance(item, Mapping):
        if "source_id" not in item:
            raise ValueError("Cited span mapping requires 'source_id'")
        text = item["span"] if "span" in item else item.get("quote")
        if text is None:
            raise ValueError("Cited span mapping requires 'span' or 'quote'")
        return CitedSpan(source_id=str(item["source_id"]), span=str(text))
    if isinstance(item, tuple) and len(item) == 2:
        return CitedSpan(source_id=str(item[0]), span=str(item[1]))
    raise TypeError(f"Unsupported cited span type: {type(item).__name__}")


@dataclass(frozen=True)
class SharedNote:
    """Immutable shared note entry (or pre-admission candidate)."""

    content: str
    trigger: str = "grounded_fact"
    cited_spans: tuple[CitedSpan, ...] = ()
    claim_kind: str = "fact"
    execution_id: str | None = None
    seq_id: int = 0

    def __post_init__(self) -> None:
        normalized_spans = tuple(_coerce_cited_span(s) for s in self.cited_spans)
        object.__setattr__(self, "cited_spans", normalized_spans)
        object.__setattr__(self, "seq_id", int(self.seq_id))


SharedNoteCandidate = SharedNote


@dataclass(frozen=True)
class NoteAdmissionDecision:
    """Explicit outcome returned by the zero-LLM grounding admission gate."""

    admitted: bool
    reason: str
    llm_calls_used: int = 0
    verified_anchors: int = 0

    def __post_init__(self) -> None:
        if self.llm_calls_used != 0:
            raise ValueError(
                f"Zero-LLM grounding gate cannot report llm_calls_used={self.llm_calls_used}"
            )
        if self.verified_anchors < 0:
            raise ValueError("verified_anchors must be non-negative")


def _is_architect_role(role: str | None) -> bool:
    if not role:
        return False
    return "architect" in role.strip().lower()


def admit_shared_note(
    candidate: SharedNote,
    *,
    source_outputs: Mapping[str, str] | None,
    execution_ids: AbstractSet[str] | Iterable[str] | None,
    allow_llm_stage: bool = False,
    max_llm_calls: int = 0,
    enable_summary_compression: bool = False,
    verifier_role: str | None = None,
) -> NoteAdmissionDecision:
    """Deterministic zero-LLM grounding admission gate for shared/pinned notes.

    Fail-closed on:
    - Any attempt to route admission to an architect role.
    - Any attempt to enable the LLM faithfulness stage (``allow_llm_stage`` or
      ``max_llm_calls != 0``) or summary/gist compression.
    - Empty content.
    - Disallowed triggers (e.g., ``"per_step"`` synchronous writes).
    - Missing or unknown ``execution_id`` for result claims / ``subtask_result``.
    - Missing, empty, or non-verbatim ``cited_spans`` against ``source_outputs``.
    """
    if _is_architect_role(verifier_role):
        return NoteAdmissionDecision(
            admitted=False,
            reason="rejected:architect_admission_forbidden",
            llm_calls_used=0,
            verified_anchors=0,
        )
    if allow_llm_stage or max_llm_calls != 0:
        return NoteAdmissionDecision(
            admitted=False,
            reason="rejected:llm_stage_disabled",
            llm_calls_used=0,
            verified_anchors=0,
        )
    if enable_summary_compression:
        return NoteAdmissionDecision(
            admitted=False,
            reason="rejected:summary_compression_disabled",
            llm_calls_used=0,
            verified_anchors=0,
        )

    if not isinstance(candidate.content, str) or not candidate.content.strip():
        return NoteAdmissionDecision(
            admitted=False,
            reason="rejected:empty_content",
            llm_calls_used=0,
            verified_anchors=0,
        )

    trigger = (candidate.trigger or "").strip()
    if trigger in REJECTED_TRIGGERS:
        return NoteAdmissionDecision(
            admitted=False,
            reason=f"rejected:per_step_trigger_forbidden:{trigger}",
            llm_calls_used=0,
            verified_anchors=0,
        )
    if trigger not in ALLOWED_TRIGGERS:
        return NoteAdmissionDecision(
            admitted=False,
            reason=f"rejected:invalid_trigger:{trigger or 'empty'}",
            llm_calls_used=0,
            verified_anchors=0,
        )

    claim_kind = (candidate.claim_kind or "").strip()
    if claim_kind not in ALLOWED_CLAIM_KINDS:
        return NoteAdmissionDecision(
            admitted=False,
            reason=f"rejected:invalid_claim_kind:{claim_kind or 'empty'}",
            llm_calls_used=0,
            verified_anchors=0,
        )

    exec_set = (
        {str(eid).strip() for eid in execution_ids if str(eid).strip()}
        if execution_ids is not None
        else set()
    )
    if claim_kind == "result" or trigger == "subtask_result":
        exec_id = (candidate.execution_id or "").strip() if candidate.execution_id else ""
        if not exec_id:
            return NoteAdmissionDecision(
                admitted=False,
                reason="rejected:missing_execution_id",
                llm_calls_used=0,
                verified_anchors=0,
            )
        if exec_id not in exec_set:
            return NoteAdmissionDecision(
                admitted=False,
                reason=f"rejected:unknown_execution_id:{exec_id}",
                llm_calls_used=0,
                verified_anchors=0,
            )

    if not candidate.cited_spans:
        return NoteAdmissionDecision(
            admitted=False,
            reason="rejected:missing_cited_spans",
            llm_calls_used=0,
            verified_anchors=0,
        )

    sources = source_outputs if source_outputs is not None else {}
    verified = 0
    for anchor in candidate.cited_spans:
        source_id = (anchor.source_id or "").strip()
        span = anchor.span
        if not source_id or source_id not in sources:
            return NoteAdmissionDecision(
                admitted=False,
                reason=f"rejected:missing_source_output:{source_id or 'empty'}",
                llm_calls_used=0,
                verified_anchors=verified,
            )
        source_text = sources[source_id]
        if not isinstance(source_text, str):
            return NoteAdmissionDecision(
                admitted=False,
                reason=f"rejected:invalid_source_output:{source_id}",
                llm_calls_used=0,
                verified_anchors=verified,
            )
        if not span or not span.strip():
            return NoteAdmissionDecision(
                admitted=False,
                reason=f"rejected:empty_cited_span:{source_id}",
                llm_calls_used=0,
                verified_anchors=verified,
            )
        if span not in source_text:
            return NoteAdmissionDecision(
                admitted=False,
                reason=f"rejected:ungrounded_span:{source_id}",
                llm_calls_used=0,
                verified_anchors=verified,
            )
        verified += 1

    return NoteAdmissionDecision(
        admitted=True,
        reason="admitted",
        llm_calls_used=0,
        verified_anchors=verified,
    )


class SharedNoteLog:
    """Append-only log of immutable ``SharedNote`` entries with monotonic ``seq_id``."""

    def __init__(self, initial_notes: Iterable[SharedNote] = ()) -> None:
        self._entries: list[SharedNote] = []
        for note in initial_notes:
            self.append(note)

    @property
    def entries(self) -> tuple[SharedNote, ...]:
        """Immutable snapshot of admitted notes in admission order."""
        return tuple(self._entries)

    def snapshot(self) -> tuple[SharedNote, ...]:
        """Return an immutable tuple snapshot of the current log."""
        return tuple(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[SharedNote]:
        return iter(tuple(self._entries))

    def __getitem__(self, idx: int | slice) -> Any:
        return tuple(self._entries)[idx]

    def append(self, note: SharedNote) -> SharedNote:
        """Append an immutable note, validating trigger and monotonic ``seq_id``."""
        if not isinstance(note, SharedNote):
            raise TypeError(f"Expected SharedNote, got {type(note).__name__}")
        trigger = (note.trigger or "").strip()
        if trigger not in ALLOWED_TRIGGERS:
            raise ValueError(
                f"Trigger {trigger!r} rejected; allowed event triggers: {sorted(ALLOWED_TRIGGERS)}"
            )
        if not isinstance(note.content, str) or not note.content.strip():
            raise ValueError("SharedNote content must be non-empty")

        next_min_seq = (self._entries[-1].seq_id + 1) if self._entries else 1
        if note.seq_id <= 0:
            stored = replace(note, seq_id=next_min_seq)
        elif note.seq_id < next_min_seq:
            raise ValueError(
                f"Non-monotonic seq_id {note.seq_id}; expected >= {next_min_seq}"
            )
        else:
            stored = note
        self._entries.append(stored)
        return stored

    def append_admitted(self, note: SharedNote, decision: NoteAdmissionDecision) -> SharedNote:
        """Append ``note`` only if ``decision.admitted`` is True."""
        if not decision.admitted:
            raise ValueError(f"Cannot append rejected note: {decision.reason}")
        return self.append(note)

    def admit_and_append(
        self,
        candidate: SharedNote,
        *,
        source_outputs: Mapping[str, str] | None,
        execution_ids: AbstractSet[str] | Iterable[str] | None,
        allow_llm_stage: bool = False,
        max_llm_calls: int = 0,
        enable_summary_compression: bool = False,
        verifier_role: str | None = None,
    ) -> tuple[NoteAdmissionDecision, SharedNote | None]:
        """Run ``admit_shared_note`` and append only when admitted."""
        decision = admit_shared_note(
            candidate,
            source_outputs=source_outputs,
            execution_ids=execution_ids,
            allow_llm_stage=allow_llm_stage,
            max_llm_calls=max_llm_calls,
            enable_summary_compression=enable_summary_compression,
            verifier_role=verifier_role,
        )
        if not decision.admitted:
            return decision, None
        return decision, self.append_admitted(candidate, decision)


def _extract_notes(notes: SharedNoteLog | Sequence[SharedNote]) -> tuple[SharedNote, ...]:
    if isinstance(notes, SharedNoteLog):
        return notes.entries
    return tuple(notes)


def _format_note_entry(note: SharedNote, *, fallback_seq_id: int) -> str:
    seq = note.seq_id if note.seq_id > 0 else fallback_seq_id
    trigger = (note.trigger or "grounded_fact").strip()
    exec_part = f" exec={note.execution_id.strip()}" if note.execution_id else ""
    body = neutralise_control_tokens(note.content.replace("\r\n", "\n").replace("\r", "\n")).strip()
    return f"[note seq={seq} trigger={trigger}{exec_part}]\n{body}\n"


def render_shared_notes_prefix(
    notes: SharedNoteLog | Sequence[SharedNote],
    *,
    viewer_id: str | None = None,
    viewer_role: str | None = None,
) -> str:
    """Render shared notes strictly append-only as a viewer-invariant prefix.

    ``viewer_id`` and ``viewer_role`` are accepted purely to allow callers/tests
    to pass viewer identity and verify byte-exact invariance; neither parameter
    ever influences the rendered bytes. No timestamps-at-render or random IDs
    are emitted.
    """
    del viewer_id, viewer_role
    items = _extract_notes(notes)
    if not items:
        return ""
    parts = [SHARED_NOTES_HEADER + "\n"]
    for idx, note in enumerate(items, start=1):
        parts.append(_format_note_entry(note, fallback_seq_id=idx))
    return "".join(parts)


def compose_worker_prompt_with_notes(
    notes: SharedNoteLog | Sequence[SharedNote],
    per_worker_prompt: str,
    *,
    viewer_id: str | None = None,
    viewer_role: str | None = None,
) -> str:
    """Place the rendered shared-notes prefix strictly BEFORE per-worker content."""
    prefix = render_shared_notes_prefix(
        notes,
        viewer_id=viewer_id,
        viewer_role=viewer_role,
    )
    if not prefix:
        return per_worker_prompt
    if not per_worker_prompt:
        return prefix
    return f"{prefix}\n{per_worker_prompt}"


def verify_prefix_stability(
    log_before: SharedNoteLog | Sequence[SharedNote],
    log_after: SharedNoteLog | Sequence[SharedNote],
    *,
    viewer_ids: Sequence[str] = ("worker-a", "worker-b", "reviewer-c"),
) -> bool:
    """Static invariant check for append-only prefix stability & viewer identity.

    Verifies:
    1. ``log_after`` preserves ``log_before`` as its exact leading entries.
    2. Rendering is byte-identical across all distinct ``viewer_ids``.
    3. ``render(log_after).startswith(render(log_before))`` byte-for-byte.
    """
    before_notes = _extract_notes(log_before)
    after_notes = _extract_notes(log_after)
    if len(after_notes) < len(before_notes):
        return False
    if after_notes[: len(before_notes)] != before_notes:
        return False

    viewers = tuple(viewer_ids) if viewer_ids else ("worker-a", "worker-b")
    before_bytes = [
        render_shared_notes_prefix(before_notes, viewer_id=vid, viewer_role=vid).encode("utf-8")
        for vid in viewers
    ]
    after_bytes = [
        render_shared_notes_prefix(after_notes, viewer_id=vid, viewer_role=vid).encode("utf-8")
        for vid in viewers
    ]
    if len(set(before_bytes)) != 1 or len(set(after_bytes)) != 1:
        return False
    return after_bytes[0].startswith(before_bytes[0])


__all__ = [
    "ALLOW_LLM_STAGE_DEFAULT",
    "ALLOWED_CLAIM_KINDS",
    "ALLOWED_TRIGGERS",
    "ARCHITECT_ADMISSION_ALLOWED",
    "CitedSpan",
    "ENABLE_SUMMARY_COMPRESSION_DEFAULT",
    "MAX_LLM_CALLS_HARD_CAP",
    "NoteAdmissionDecision",
    "REJECTED_TRIGGERS",
    "SHARED_NOTES_HEADER",
    "SharedNote",
    "SharedNoteCandidate",
    "SharedNoteLog",
    "admit_shared_note",
    "compose_worker_prompt_with_notes",
    "render_shared_notes_prefix",
    "verify_prefix_stability",
]
