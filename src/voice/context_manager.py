"""Deterministic 16k context budget & trim management for voice interlocutors (CS-25).

Supports three deterministic context-trim policies over the 16,384-token
interlocutor window:

1. ``full_audio_history``: retain full multimodal/audio turn payloads up to
   the input budget, evicting oldest whole turns while preserving system
   prompt and active turn.
2. ``text_only_replacement``: downgrade older audio/multimodal turns to their
   compact text transcripts to reclaim token budget before evicting turns.
3. ``summary_refresh``: integrate directly with the canonical CS-15
   conversation store (``SQLiteSessionStore.refresh_conversation_summary``) to
   compact older turns into a deterministic semantic summary block while
   keeping recent verbatim turns within budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
import json
import math
from typing import TYPE_CHECKING, Any, Literal, Sequence

from src.backends.context_limits import CONSERVATIVE_CHARS_PER_TOKEN, estimate_tokens
from src.session.models import ConversationSemanticState, SessionMessage
from src.voice.contracts import VoiceTurn

if TYPE_CHECKING:
    from src.session.sqlite_store import SQLiteSessionStore


DEFAULT_INTERLOCUTOR_CONTEXT_BUDGET_TOKENS = 16_384
DEFAULT_INTERLOCUTOR_RESERVE_TOKENS = 2048
DEFAULT_INTERLOCUTOR_SUMMARY_MAX_CHARS = 2400
DEFAULT_INTERLOCUTOR_KEEP_RECENT_TURNS = 4
DEFAULT_INTERLOCUTOR_KEEP_RECENT_AUDIO_TURNS = 2
DEFAULT_AUDIO_TOKENS_PER_SECOND = 25.0
DEFAULT_AUDIO_BYTES_PER_SECOND = 32_000
DEFAULT_TURN_OVERHEAD_TOKENS = 8


class ContextTrimStrategy(str, Enum):
    """Supported interlocutor context budget & trim strategies (CS-25)."""

    FULL_AUDIO_HISTORY = "full_audio_history"
    TEXT_ONLY_REPLACEMENT = "text_only_replacement"
    SUMMARY_REFRESH = "summary_refresh"


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _require_float(
    value: Any, name: str, *, minimum: float = 0.0, strict: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    if (numeric <= minimum) if strict else (numeric < minimum):
        op = ">" if strict else ">="
        raise ValueError(f"{name} must be {op} {minimum}")
    return numeric


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _clip_text(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3].rstrip() + "..."


@dataclass(frozen=True)
class InterlocutorContextBudget:
    """Token budget and headroom configuration for the interlocutor window."""

    max_context_tokens: int = DEFAULT_INTERLOCUTOR_CONTEXT_BUDGET_TOKENS
    reserve_tokens: int = DEFAULT_INTERLOCUTOR_RESERVE_TOKENS
    summary_max_chars: int = DEFAULT_INTERLOCUTOR_SUMMARY_MAX_CHARS
    keep_recent_turns: int = DEFAULT_INTERLOCUTOR_KEEP_RECENT_TURNS
    keep_recent_audio_turns: int = DEFAULT_INTERLOCUTOR_KEEP_RECENT_AUDIO_TURNS
    chars_per_token: float = CONSERVATIVE_CHARS_PER_TOKEN
    audio_tokens_per_second: float = DEFAULT_AUDIO_TOKENS_PER_SECOND
    audio_bytes_per_second: int = DEFAULT_AUDIO_BYTES_PER_SECOND
    turn_overhead_tokens: int = DEFAULT_TURN_OVERHEAD_TOKENS

    def __post_init__(self) -> None:
        max_ctx = _require_int(self.max_context_tokens, "max_context_tokens", minimum=1)
        reserve = _require_int(self.reserve_tokens, "reserve_tokens", minimum=0)
        if reserve >= max_ctx:
            raise ValueError("reserve_tokens must be strictly less than max_context_tokens")
        summary_chars = _require_int(self.summary_max_chars, "summary_max_chars", minimum=1)
        keep_recent = _require_int(self.keep_recent_turns, "keep_recent_turns", minimum=0)
        keep_audio = _require_int(
            self.keep_recent_audio_turns, "keep_recent_audio_turns", minimum=0
        )
        cpt = _require_float(self.chars_per_token, "chars_per_token", minimum=0.5)
        tps = _require_float(
            self.audio_tokens_per_second, "audio_tokens_per_second", minimum=0.0, strict=True
        )
        bps = _require_int(self.audio_bytes_per_second, "audio_bytes_per_second", minimum=1)
        overhead = _require_int(self.turn_overhead_tokens, "turn_overhead_tokens", minimum=0)

        object.__setattr__(self, "max_context_tokens", max_ctx)
        object.__setattr__(self, "reserve_tokens", reserve)
        object.__setattr__(self, "summary_max_chars", summary_chars)
        object.__setattr__(self, "keep_recent_turns", keep_recent)
        object.__setattr__(self, "keep_recent_audio_turns", keep_audio)
        object.__setattr__(self, "chars_per_token", cpt)
        object.__setattr__(self, "audio_tokens_per_second", tps)
        object.__setattr__(self, "audio_bytes_per_second", bps)
        object.__setattr__(self, "turn_overhead_tokens", overhead)

    @property
    def available_input_tokens(self) -> int:
        """Usable prompt/history token budget after reserving generation headroom."""
        return self.max_context_tokens - self.reserve_tokens


@dataclass(frozen=True)
class InterlocutorContextTurn:
    """Normalized turn payload inside interlocutor context management."""

    turn_id: str
    role: str = "user"
    text: str = ""
    spoken_text: str | None = None
    audio_bytes: int = 0
    audio_tokens: int | None = None
    audio_duration_s: float | None = None
    modality: Literal["audio", "multimodal", "text", "summary"] | None = None
    must_preserve: tuple[str, ...] = ()
    display: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    replaced_audio_with_text: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.turn_id, str) or not self.turn_id.strip():
            raise ValueError("turn_id must be a non-empty string")
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("role must be a non-empty string")
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")
        if self.spoken_text is not None and not isinstance(self.spoken_text, str):
            raise TypeError("spoken_text must be a string or None")
        audio_bytes = _require_int(self.audio_bytes, "audio_bytes", minimum=0)
        object.__setattr__(self, "audio_bytes", audio_bytes)
        if self.audio_tokens is not None:
            object.__setattr__(
                self,
                "audio_tokens",
                _require_int(self.audio_tokens, "audio_tokens", minimum=0),
            )
        if self.audio_duration_s is not None:
            object.__setattr__(
                self,
                "audio_duration_s",
                _require_float(self.audio_duration_s, "audio_duration_s", minimum=0.0),
            )
        if not isinstance(self.must_preserve, tuple):
            object.__setattr__(self, "must_preserve", tuple(self.must_preserve))
        if self.metadata is None:
            object.__setattr__(self, "metadata", {})
        if self.modality is None:
            if self.has_audio:
                inferred: Literal["audio", "multimodal", "text", "summary"] = (
                    "multimodal" if self.effective_text else "audio"
                )
            else:
                inferred = "text"
            object.__setattr__(self, "modality", inferred)

    @property
    def effective_text(self) -> str:
        """Return primary text or spoken fallback."""
        return self.text if self.text else (self.spoken_text or "")

    @property
    def has_audio(self) -> bool:
        """Whether this turn still carries an audio segment."""
        return (
            self.audio_bytes > 0
            or (self.audio_tokens is not None and self.audio_tokens > 0)
            or (self.audio_duration_s is not None and self.audio_duration_s > 0.0)
        )

    def without_audio(self) -> InterlocutorContextTurn:
        """Return a text-only copy of this turn with audio payload stripped."""
        fallback_text = self.effective_text
        if not fallback_text and self.must_preserve:
            fallback_text = " ".join(self.must_preserve)
        if not fallback_text:
            fallback_text = "[audio turn transcript unavailable]"
        return replace(
            self,
            text=fallback_text,
            audio_bytes=0,
            audio_tokens=0,
            audio_duration_s=0.0,
            modality="text",
            replaced_audio_with_text=self.has_audio or self.replaced_audio_with_text,
        )

    def to_context_dict(
        self, *, budget: InterlocutorContextBudget | None = None
    ) -> dict[str, Any]:
        """Serialize into a dictionary compatible with ``VoiceTurn.conversation_context``."""
        payload: dict[str, Any] = {
            "turn_id": self.turn_id,
            "role": self.role,
            "text": self.effective_text,
            "modality": self.modality or ("multimodal" if self.has_audio else "text"),
            "audio_bytes": self.audio_bytes,
            "replaced_audio_with_text": self.replaced_audio_with_text,
        }
        if self.audio_duration_s is not None:
            payload["audio_duration_s"] = self.audio_duration_s
        if self.audio_tokens is not None:
            payload["audio_tokens"] = self.audio_tokens
        if self.must_preserve:
            payload["must_preserve"] = list(self.must_preserve)
        if self.display is not None:
            payload["display"] = dict(self.display)
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        if budget is not None:
            payload["estimated_tokens"] = estimate_turn_tokens(self, budget=budget)
        return payload

    @classmethod
    def from_any(
        cls, item: InterlocutorContextTurn | SessionMessage | VoiceTurn | dict[str, Any], *, index: int = 0
    ) -> InterlocutorContextTurn:
        """Normalize supported turn representations into ``InterlocutorContextTurn``."""
        if isinstance(item, cls):
            return item
        if isinstance(item, SessionMessage):
            meta = dict(item.metadata) if isinstance(item.metadata, dict) else {}
            audio_bytes = int(meta.get("audio_bytes", 0) or 0)
            audio_tokens = meta.get("audio_tokens")
            audio_duration_s = meta.get("audio_duration_s")
            return cls(
                turn_id=item.turn_id,
                role=item.role,
                text=item.text,
                spoken_text=item.spoken_text,
                audio_bytes=max(0, audio_bytes),
                audio_tokens=int(audio_tokens) if audio_tokens is not None else None,
                audio_duration_s=float(audio_duration_s) if audio_duration_s is not None else None,
                display=dict(item.display) if isinstance(item.display, dict) else None,
                metadata=meta,
            )
        if isinstance(item, VoiceTurn):
            meta = dict(item.metadata) if isinstance(item.metadata, dict) else {}
            audio_bytes = len(item.audio_chunk)
            if audio_bytes == 0 and "audio_bytes" in meta:
                audio_bytes = int(meta["audio_bytes"] or 0)
            audio_tokens = meta.get("audio_tokens")
            audio_duration_s = meta.get("audio_duration_s")
            return cls(
                turn_id=item.turn_id,
                role="user",
                text=item.transcript or "",
                audio_bytes=max(0, audio_bytes),
                audio_tokens=int(audio_tokens) if audio_tokens is not None else None,
                audio_duration_s=float(audio_duration_s) if audio_duration_s is not None else None,
                must_preserve=item.must_preserve,
                metadata=meta,
            )
        if isinstance(item, dict):
            turn_id = str(item.get("turn_id") or f"ctx-{index}")
            role = str(item.get("role") or "user")
            text_val = item.get("text")
            if text_val is None:
                text_val = item.get("transcript")
            if text_val is None:
                text_val = item.get("content")
            text = str(text_val) if text_val is not None else ""
            spoken_val = item.get("spoken_text")
            spoken_text = str(spoken_val) if spoken_val is not None else None
            raw_chunk = item.get("audio_chunk")
            audio_bytes = int(item.get("audio_bytes", 0) or 0)
            if audio_bytes == 0 and isinstance(raw_chunk, (bytes, bytearray)):
                audio_bytes = len(raw_chunk)
            raw_audio_tokens = item.get("audio_tokens")
            audio_tokens = int(raw_audio_tokens) if raw_audio_tokens is not None else None
            raw_duration = item.get("audio_duration_s")
            audio_duration_s = float(raw_duration) if raw_duration is not None else None
            raw_preserve = item.get("must_preserve") or ()
            must_preserve = tuple(str(v) for v in raw_preserve if str(v).strip())
            display = dict(item["display"]) if isinstance(item.get("display"), dict) else None
            metadata = dict(item["metadata"]) if isinstance(item.get("metadata"), dict) else {}
            modality = item.get("modality")
            return cls(
                turn_id=turn_id,
                role=role,
                text=text,
                spoken_text=spoken_text,
                audio_bytes=max(0, audio_bytes),
                audio_tokens=audio_tokens,
                audio_duration_s=audio_duration_s,
                modality=modality,
                must_preserve=must_preserve,
                display=display,
                metadata=metadata,
                replaced_audio_with_text=bool(item.get("replaced_audio_with_text", False)),
            )
        raise TypeError(
            "context turn must be InterlocutorContextTurn, SessionMessage, VoiceTurn, or dict"
        )


def estimate_audio_tokens(
    *,
    audio_bytes: int = 0,
    audio_tokens: int | None = None,
    audio_duration_s: float | None = None,
    budget: InterlocutorContextBudget | None = None,
) -> int:
    """Deterministically estimate audio token footprint for a voice turn."""
    cfg = budget or InterlocutorContextBudget()
    if audio_tokens is not None:
        return max(0, int(audio_tokens))
    if audio_duration_s is not None:
        if audio_duration_s <= 0.0:
            return 0
        return int(math.ceil(float(audio_duration_s) * cfg.audio_tokens_per_second))
    if audio_bytes > 0:
        seconds = float(audio_bytes) / float(cfg.audio_bytes_per_second)
        return int(math.ceil(seconds * cfg.audio_tokens_per_second))
    return 0


def estimate_turn_tokens(
    turn: InterlocutorContextTurn,
    *,
    budget: InterlocutorContextBudget | None = None,
    include_audio: bool = True,
) -> int:
    """Deterministically estimate total tokens (text + display + audio + framing) of a turn."""
    cfg = budget or InterlocutorContextBudget()
    text_parts: list[str] = []
    if turn.effective_text:
        text_parts.append(turn.effective_text)
    if turn.display:
        text_parts.append(json.dumps(turn.display, sort_keys=True, separators=(",", ":")))
    if turn.must_preserve:
        missing = [item for item in turn.must_preserve if item not in turn.effective_text]
        if missing:
            text_parts.append(" ".join(missing))
    text_blob = "\n".join(text_parts)
    text_tok = estimate_tokens(text_blob, chars_per_token=cfg.chars_per_token)
    audio_tok = (
        estimate_audio_tokens(
            audio_bytes=turn.audio_bytes,
            audio_tokens=turn.audio_tokens,
            audio_duration_s=turn.audio_duration_s,
            budget=cfg,
        )
        if include_audio
        else 0
    )
    if text_tok == 0 and audio_tok == 0:
        return 0
    return cfg.turn_overhead_tokens + text_tok + audio_tok


def _estimate_system_tokens(system_prompt: str, budget: InterlocutorContextBudget) -> int:
    if not system_prompt or not system_prompt.strip():
        return 0
    return budget.turn_overhead_tokens + estimate_tokens(
        system_prompt, chars_per_token=budget.chars_per_token
    )


def _estimate_summary_tokens(summary_text: str, budget: InterlocutorContextBudget) -> int:
    if not summary_text or not summary_text.strip():
        return 0
    return budget.turn_overhead_tokens + estimate_tokens(
        summary_text, chars_per_token=budget.chars_per_token
    )


def _build_in_memory_compact_summary(
    older_turns: Sequence[InterlocutorContextTurn], *, max_chars: int
) -> str:
    """Deterministic fallback summary when no SQLiteSessionStore is supplied."""
    if max_chars <= 0 or not older_turns:
        return ""
    sep = " | "
    min_slot_chars = 24
    max_items = max(1, (max_chars + len(sep)) // (min_slot_chars + len(sep)))
    selected = list(older_turns)
    omitted = 0
    if len(selected) > max_items:
        if max_items == 1:
            omitted = len(selected) - 1
            selected = selected[-1:]
        else:
            omitted = len(selected) - max_items
            selected = [selected[0], *selected[-(max_items - 1) :]]
    slot_count = len(selected) + (1 if omitted > 0 else 0)
    usable = max(1, max_chars - len(sep) * max(0, slot_count - 1))
    per_item = max(8, usable // max(1, slot_count))

    entries: list[str] = []
    for idx, turn in enumerate(selected):
        if omitted > 0 and idx == 1 and len(selected) >= 2:
            entries.append(f"[+{omitted} earlier]")
        prefix = f"[{turn.turn_id}] {turn.role}: "
        body_budget = max(1, per_item - len(prefix))
        body = _clip_text(_normalize_whitespace(turn.effective_text), body_budget)
        entries.append(_clip_text(f"{prefix}{body}", per_item))
    if omitted > 0 and len(selected) < 2:
        entries.insert(0, f"[+{omitted} earlier]")
    return _clip_text(sep.join(entry for entry in entries if entry), max_chars)


@dataclass(frozen=True)
class ContextTrimResult:
    """Deterministic accounting & output of one context-trim decision."""

    strategy: ContextTrimStrategy
    session_id: str
    max_context_tokens: int
    reserve_tokens: int
    available_input_tokens: int
    system_prompt_tokens: int
    active_turn_tokens: int
    history_tokens_before: int
    history_tokens_after: int
    total_tokens_before: int
    total_tokens_after: int
    reclaimed_tokens: int
    turns_before: int
    turns_retained: int
    turns_evicted: int
    turns_downgraded_to_text: int
    retained_turns: tuple[InterlocutorContextTurn, ...]
    evicted_turn_ids: tuple[str, ...]
    downgraded_turn_ids: tuple[str, ...]
    summary_text: str = ""
    summary_tokens: int = 0
    summary_through_message_id: int | None = None
    summary_source: Literal["none", "sqlite_store", "in_memory"] = "none"
    trimmed: bool = False
    within_budget: bool = True
    preserved_system_prompt: bool = True
    preserved_active_turn: bool = True

    def to_context_payload(
        self, *, budget: InterlocutorContextBudget | None = None
    ) -> tuple[dict[str, Any], ...]:
        """Build ordered ``VoiceTurn.conversation_context`` tuple."""
        items: list[dict[str, Any]] = []
        if self.summary_text:
            items.append(
                {
                    "turn_id": "summary",
                    "role": "system",
                    "modality": "summary",
                    "text": self.summary_text,
                    "through_message_id": self.summary_through_message_id,
                    "summary_source": self.summary_source,
                    "estimated_tokens": self.summary_tokens,
                }
            )
        for turn in self.retained_turns:
            items.append(turn.to_context_dict(budget=budget))
        return tuple(items)

    def rendered_text(self) -> str:
        """Render retained semantic state + turn transcripts for offline evaluation."""
        parts: list[str] = []
        if self.summary_text:
            parts.append(self.summary_text)
        for turn in self.retained_turns:
            if turn.effective_text:
                parts.append(turn.effective_text)
            if turn.display:
                parts.append(json.dumps(turn.display, sort_keys=True))
            if turn.must_preserve:
                parts.extend(turn.must_preserve)
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """Serialize trim decision & token accounting for telemetry and receipts."""
        return {
            "strategy": self.strategy.value,
            "session_id": self.session_id,
            "max_context_tokens": self.max_context_tokens,
            "reserve_tokens": self.reserve_tokens,
            "available_input_tokens": self.available_input_tokens,
            "system_prompt_tokens": self.system_prompt_tokens,
            "active_turn_tokens": self.active_turn_tokens,
            "history_tokens_before": self.history_tokens_before,
            "history_tokens_after": self.history_tokens_after,
            "total_tokens_before": self.total_tokens_before,
            "total_tokens_after": self.total_tokens_after,
            "reclaimed_tokens": self.reclaimed_tokens,
            "turns_before": self.turns_before,
            "turns_retained": self.turns_retained,
            "turns_evicted": self.turns_evicted,
            "turns_downgraded_to_text": self.turns_downgraded_to_text,
            "evicted_turn_ids": list(self.evicted_turn_ids),
            "downgraded_turn_ids": list(self.downgraded_turn_ids),
            "summary_tokens": self.summary_tokens,
            "summary_chars": len(self.summary_text),
            "summary_through_message_id": self.summary_through_message_id,
            "summary_source": self.summary_source,
            "trimmed": self.trimmed,
            "within_budget": self.within_budget,
            "preserved_system_prompt": self.preserved_system_prompt,
            "preserved_active_turn": self.preserved_active_turn,
        }


class InterlocutorContextManager:
    """Budget & trim manager for the 16k voice interlocutor window."""

    def __init__(
        self,
        *,
        strategy: ContextTrimStrategy | str = ContextTrimStrategy.SUMMARY_REFRESH,
        budget: InterlocutorContextBudget | None = None,
        store: SQLiteSessionStore | None = None,
        system_prompt: str = "",
        seed_store_if_empty: bool = False,
    ) -> None:
        self._strategy = ContextTrimStrategy(strategy)
        self._budget = budget or InterlocutorContextBudget()
        self._store = store
        if not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string")
        self._system_prompt = system_prompt
        if not isinstance(seed_store_if_empty, bool):
            raise TypeError("seed_store_if_empty must be a bool")
        self._seed_store_if_empty = seed_store_if_empty

    @property
    def strategy(self) -> ContextTrimStrategy:
        return self._strategy

    @property
    def budget(self) -> InterlocutorContextBudget:
        return self._budget

    @property
    def store(self) -> SQLiteSessionStore | None:
        return self._store

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    def sync_session_turns(
        self,
        store: SQLiteSessionStore,
        session_id: str,
        turns: Sequence[InterlocutorContextTurn | SessionMessage | dict[str, Any]],
        *,
        fencing_token: int | None = None,
    ) -> int:
        """Idempotently seed ``turns`` into an empty session in ``SQLiteSessionStore``."""
        store.ensure_session(session_id)
        existing = store.get_conversation_turns(session_id, limit=None)
        if existing:
            return 0
        normalized = [InterlocutorContextTurn.from_any(t, index=i) for i, t in enumerate(turns)]
        base = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
        appended = 0
        for idx, turn in enumerate(normalized):
            meta = dict(turn.metadata)
            if turn.audio_bytes:
                meta.setdefault("audio_bytes", turn.audio_bytes)
            if turn.audio_duration_s is not None:
                meta.setdefault("audio_duration_s", turn.audio_duration_s)
            if turn.audio_tokens is not None:
                meta.setdefault("audio_tokens", turn.audio_tokens)
            created_at = datetime.fromtimestamp(base.timestamp() + idx, tz=timezone.utc)
            store.append_conversation_turn(
                session_id,
                turn.role,
                turn.effective_text,
                turn_id=turn.turn_id,
                spoken_text=turn.spoken_text,
                display=turn.display,
                metadata=meta or None,
                created_at=created_at,
                fencing_token=fencing_token,
            )
            appended += 1
        return appended

    def prepare_context(
        self,
        *,
        session_id: str,
        history: Sequence[InterlocutorContextTurn | SessionMessage | dict[str, Any]] | None = None,
        active_turn: VoiceTurn | InterlocutorContextTurn | dict[str, Any] | None = None,
        strategy: ContextTrimStrategy | str | None = None,
        system_prompt: str | None = None,
        store: SQLiteSessionStore | None = None,
        fencing_token: int | None = None,
    ) -> ContextTrimResult:
        """Compute deterministic context retention/trimming under the configured budget."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        active_strategy = (
            ContextTrimStrategy(strategy) if strategy is not None else self._strategy
        )
        eff_system_prompt = self._system_prompt if system_prompt is None else system_prompt
        if not isinstance(eff_system_prompt, str):
            raise TypeError("system_prompt must be a string")
        eff_store = self._store if store is None else store
        budget = self._budget

        if history is not None:
            raw_turns = [
                InterlocutorContextTurn.from_any(item, index=i)
                for i, item in enumerate(history)
            ]
        elif eff_store is not None and eff_store.get_session(session_id) is not None:
            raw_turns = [
                InterlocutorContextTurn.from_any(msg, index=i)
                for i, msg in enumerate(eff_store.get_conversation_turns(session_id, limit=None))
            ]
        else:
            raw_turns = []

        active_ctx = (
            InterlocutorContextTurn.from_any(active_turn, index=len(raw_turns))
            if active_turn is not None
            else None
        )

        system_tokens = _estimate_system_tokens(eff_system_prompt, budget)
        active_tokens = (
            estimate_turn_tokens(active_ctx, budget=budget, include_audio=True)
            if active_ctx is not None
            else 0
        )
        history_tokens_before = sum(
            estimate_turn_tokens(t, budget=budget, include_audio=True) for t in raw_turns
        )
        total_before = system_tokens + active_tokens + history_tokens_before
        available_for_history = max(
            0, budget.available_input_tokens - system_tokens - active_tokens
        )

        if active_strategy is ContextTrimStrategy.FULL_AUDIO_HISTORY:
            return self._apply_full_audio_history(
                session_id=session_id,
                raw_turns=raw_turns,
                budget=budget,
                system_tokens=system_tokens,
                active_tokens=active_tokens,
                history_tokens_before=history_tokens_before,
                total_before=total_before,
                available_for_history=available_for_history,
            )

        if active_strategy is ContextTrimStrategy.TEXT_ONLY_REPLACEMENT:
            return self._apply_text_only_replacement(
                session_id=session_id,
                raw_turns=raw_turns,
                budget=budget,
                system_tokens=system_tokens,
                active_tokens=active_tokens,
                history_tokens_before=history_tokens_before,
                total_before=total_before,
                available_for_history=available_for_history,
            )

        return self._apply_summary_refresh(
            session_id=session_id,
            raw_turns=raw_turns,
            budget=budget,
            system_tokens=system_tokens,
            active_tokens=active_tokens,
            history_tokens_before=history_tokens_before,
            total_before=total_before,
            available_for_history=available_for_history,
            store=eff_store,
            fencing_token=fencing_token,
        )

    def apply_to_turn(
        self,
        turn: VoiceTurn,
        *,
        strategy: ContextTrimStrategy | str | None = None,
        system_prompt: str | None = None,
        store: SQLiteSessionStore | None = None,
        fencing_token: int | None = None,
    ) -> tuple[VoiceTurn, ContextTrimResult]:
        """Apply context budgeting to ``turn`` and return an updated ``VoiceTurn`` copy."""
        if not isinstance(turn, VoiceTurn):
            raise TypeError("turn must be a VoiceTurn")
        history_arg: Sequence[dict[str, Any]] | None = (
            turn.conversation_context if turn.conversation_context else None
        )
        result = self.prepare_context(
            session_id=turn.session_id,
            history=history_arg,
            active_turn=turn,
            strategy=strategy,
            system_prompt=system_prompt,
            store=store,
            fencing_token=fencing_token,
        )
        updated_metadata = dict(turn.metadata)
        updated_metadata["context_trim"] = result.to_dict()
        updated_turn = replace(
            turn,
            conversation_context=result.to_context_payload(budget=self._budget),
            metadata=updated_metadata,
        )
        return updated_turn, result

    def compare_strategies(
        self,
        *,
        session_id: str,
        history: Sequence[InterlocutorContextTurn | SessionMessage | dict[str, Any]] | None = None,
        active_turn: VoiceTurn | InterlocutorContextTurn | dict[str, Any] | None = None,
        system_prompt: str | None = None,
        store: SQLiteSessionStore | None = None,
        fencing_token: int | None = None,
    ) -> dict[str, ContextTrimResult]:
        """Evaluate all three CS-25 strategies over the exact same conversation state."""
        return {
            strat.value: self.prepare_context(
                session_id=session_id,
                history=history,
                active_turn=active_turn,
                strategy=strat,
                system_prompt=system_prompt,
                store=store,
                fencing_token=fencing_token,
            )
            for strat in ContextTrimStrategy
        }

    def _apply_full_audio_history(
        self,
        *,
        session_id: str,
        raw_turns: list[InterlocutorContextTurn],
        budget: InterlocutorContextBudget,
        system_tokens: int,
        active_tokens: int,
        history_tokens_before: int,
        total_before: int,
        available_for_history: int,
    ) -> ContextTrimResult:
        if history_tokens_before <= available_for_history:
            return self._build_result(
                strategy=ContextTrimStrategy.FULL_AUDIO_HISTORY,
                session_id=session_id,
                budget=budget,
                system_tokens=system_tokens,
                active_tokens=active_tokens,
                history_tokens_before=history_tokens_before,
                total_before=total_before,
                turns_before=len(raw_turns),
                retained_turns=raw_turns,
                evicted_turn_ids=(),
                downgraded_turn_ids=(),
            )

        retained_rev: list[InterlocutorContextTurn] = []
        used = 0
        for turn in reversed(raw_turns):
            cost = estimate_turn_tokens(turn, budget=budget, include_audio=True)
            if used + cost <= available_for_history:
                retained_rev.append(turn)
                used += cost
            else:
                # Preserve contiguous chronological suffix: stop at first overflow.
                break
        retained = list(reversed(retained_rev))
        evicted_count = len(raw_turns) - len(retained)
        evicted_ids = tuple(t.turn_id for t in raw_turns[:evicted_count])

        return self._build_result(
            strategy=ContextTrimStrategy.FULL_AUDIO_HISTORY,
            session_id=session_id,
            budget=budget,
            system_tokens=system_tokens,
            active_tokens=active_tokens,
            history_tokens_before=history_tokens_before,
            total_before=total_before,
            turns_before=len(raw_turns),
            retained_turns=retained,
            evicted_turn_ids=evicted_ids,
            downgraded_turn_ids=(),
        )

    def _apply_text_only_replacement(
        self,
        *,
        session_id: str,
        raw_turns: list[InterlocutorContextTurn],
        budget: InterlocutorContextBudget,
        system_tokens: int,
        active_tokens: int,
        history_tokens_before: int,
        total_before: int,
        available_for_history: int,
    ) -> ContextTrimResult:
        if history_tokens_before <= available_for_history:
            return self._build_result(
                strategy=ContextTrimStrategy.TEXT_ONLY_REPLACEMENT,
                session_id=session_id,
                budget=budget,
                system_tokens=system_tokens,
                active_tokens=active_tokens,
                history_tokens_before=history_tokens_before,
                total_before=total_before,
                turns_before=len(raw_turns),
                retained_turns=raw_turns,
                evicted_turn_ids=(),
                downgraded_turn_ids=(),
            )

        working = list(raw_turns)
        costs = [estimate_turn_tokens(t, budget=budget, include_audio=True) for t in working]
        running_total = sum(costs)
        downgraded_ids: list[str] = []

        # Phase 1: downgrade oldest audio turns outside keep_recent_audio_turns first.
        protected_tail = min(len(working), budget.keep_recent_audio_turns)
        older_limit = len(working) - protected_tail
        for idx in range(older_limit):
            if running_total <= available_for_history:
                break
            if working[idx].has_audio:
                downgraded = working[idx].without_audio()
                new_cost = estimate_turn_tokens(downgraded, budget=budget, include_audio=False)
                running_total = running_total - costs[idx] + new_cost
                working[idx] = downgraded
                costs[idx] = new_cost
                downgraded_ids.append(downgraded.turn_id)

        # Phase 2: if still over budget, downgrade remaining recent audio turns oldest-first
        # before evicting any turn completely.
        if running_total > available_for_history:
            for idx in range(older_limit, len(working)):
                if running_total <= available_for_history:
                    break
                if working[idx].has_audio:
                    downgraded = working[idx].without_audio()
                    new_cost = estimate_turn_tokens(downgraded, budget=budget, include_audio=False)
                    running_total = running_total - costs[idx] + new_cost
                    working[idx] = downgraded
                    costs[idx] = new_cost
                    downgraded_ids.append(downgraded.turn_id)

        # Phase 3: if text-only history still exceeds budget, evict oldest whole turns.
        evicted_ids: list[str] = []
        start_idx = 0
        while start_idx < len(working) and running_total > available_for_history:
            running_total -= costs[start_idx]
            evicted_ids.append(working[start_idx].turn_id)
            start_idx += 1

        retained = working[start_idx:]
        evicted_set = set(evicted_ids)
        kept_downgraded = tuple(tid for tid in downgraded_ids if tid not in evicted_set)

        return self._build_result(
            strategy=ContextTrimStrategy.TEXT_ONLY_REPLACEMENT,
            session_id=session_id,
            budget=budget,
            system_tokens=system_tokens,
            active_tokens=active_tokens,
            history_tokens_before=history_tokens_before,
            total_before=total_before,
            turns_before=len(raw_turns),
            retained_turns=retained,
            evicted_turn_ids=tuple(evicted_ids),
            downgraded_turn_ids=kept_downgraded,
        )

    def _apply_summary_refresh(
        self,
        *,
        session_id: str,
        raw_turns: list[InterlocutorContextTurn],
        budget: InterlocutorContextBudget,
        system_tokens: int,
        active_tokens: int,
        history_tokens_before: int,
        total_before: int,
        available_for_history: int,
        store: SQLiteSessionStore | None,
        fencing_token: int | None,
    ) -> ContextTrimResult:
        if not raw_turns:
            if store is not None and store.get_session(session_id) is not None:
                state = store.refresh_conversation_summary(
                    session_id,
                    max_chars=budget.summary_max_chars,
                    keep_recent_turns=budget.keep_recent_turns,
                    fencing_token=fencing_token,
                )
                assert isinstance(state, ConversationSemanticState)
                return self._build_result(
                    strategy=ContextTrimStrategy.SUMMARY_REFRESH,
                    session_id=session_id,
                    budget=budget,
                    system_tokens=system_tokens,
                    active_tokens=active_tokens,
                    history_tokens_before=0,
                    total_before=total_before,
                    turns_before=0,
                    retained_turns=[],
                    evicted_turn_ids=(),
                    downgraded_turn_ids=(),
                    summary_text=state.compact_summary,
                    summary_through_message_id=state.through_message_id,
                    summary_source="sqlite_store",
                )
            return self._build_result(
                strategy=ContextTrimStrategy.SUMMARY_REFRESH,
                session_id=session_id,
                budget=budget,
                system_tokens=system_tokens,
                active_tokens=active_tokens,
                history_tokens_before=0,
                total_before=total_before,
                turns_before=0,
                retained_turns=[],
                evicted_turn_ids=(),
                downgraded_turn_ids=(),
            )

        if (
            len(raw_turns) <= budget.keep_recent_turns
            and history_tokens_before <= available_for_history
        ):
            return self._build_result(
                strategy=ContextTrimStrategy.SUMMARY_REFRESH,
                session_id=session_id,
                budget=budget,
                system_tokens=system_tokens,
                active_tokens=active_tokens,
                history_tokens_before=history_tokens_before,
                total_before=total_before,
                turns_before=len(raw_turns),
                retained_turns=raw_turns,
                evicted_turn_ids=(),
                downgraded_turn_ids=(),
            )

        use_store = False
        if store is not None:
            if self._seed_store_if_empty:
                self.sync_session_turns(
                    store, session_id, raw_turns, fencing_token=fencing_token
                )
            if store.get_session(session_id) is not None:
                store_turns = store.get_conversation_turns(session_id, limit=None)
                if store_turns:
                    use_store = True

        max_chars_cap = min(
            budget.summary_max_chars,
            max(0, int(available_for_history * budget.chars_per_token)),
        )
        effective_keep_recent = min(budget.keep_recent_turns, len(raw_turns))

        while True:
            summary_text = ""
            through_msg_id: int | None = None
            summary_source: Literal["none", "sqlite_store", "in_memory"] = "none"

            if use_store:
                assert store is not None
                if max_chars_cap > 0:
                    state = store.refresh_conversation_summary(
                        session_id,
                        max_chars=max_chars_cap,
                        keep_recent_turns=effective_keep_recent,
                        fencing_token=fencing_token,
                    )
                    assert isinstance(state, ConversationSemanticState)
                    summary_text = state.compact_summary if len(raw_turns) > effective_keep_recent else ""
                    through_msg_id = state.through_message_id
                    summary_source = "sqlite_store"
                    recent_tail = self._match_recent_turns(raw_turns, state.recent_turns)
                else:
                    recent_tail = raw_turns[-effective_keep_recent:] if effective_keep_recent > 0 else []
            else:
                older = (
                    raw_turns[:-effective_keep_recent]
                    if effective_keep_recent > 0
                    else list(raw_turns)
                )
                recent_tail = raw_turns[-effective_keep_recent:] if effective_keep_recent > 0 else []
                if older and max_chars_cap > 0:
                    summary_text = _build_in_memory_compact_summary(older, max_chars=max_chars_cap)
                    summary_source = "in_memory"

            summary_tokens = _estimate_summary_tokens(summary_text, budget)
            recent_budget = max(0, available_for_history - summary_tokens)
            fitted_recent, downgraded_ids = self._fit_recent_turns(
                recent_tail, budget=budget, recent_budget=recent_budget
            )
            if fitted_recent is not None:
                older_count = max(0, len(raw_turns) - len(fitted_recent))
                evicted_ids = tuple(t.turn_id for t in raw_turns[:older_count])
                return self._build_result(
                    strategy=ContextTrimStrategy.SUMMARY_REFRESH,
                    session_id=session_id,
                    budget=budget,
                    system_tokens=system_tokens,
                    active_tokens=active_tokens,
                    history_tokens_before=history_tokens_before,
                    total_before=total_before,
                    turns_before=len(raw_turns),
                    retained_turns=fitted_recent,
                    evicted_turn_ids=evicted_ids,
                    downgraded_turn_ids=downgraded_ids,
                    summary_text=summary_text,
                    summary_through_message_id=through_msg_id,
                    summary_source=summary_source,
                )

            if effective_keep_recent > 0:
                effective_keep_recent -= 1
                continue

            # Even 0 recent turns + summary exceeded available_for_history: tighten summary chars.
            if max_chars_cap > 32:
                max_chars_cap = max(0, max_chars_cap // 2)
                continue

            return self._build_result(
                strategy=ContextTrimStrategy.SUMMARY_REFRESH,
                session_id=session_id,
                budget=budget,
                system_tokens=system_tokens,
                active_tokens=active_tokens,
                history_tokens_before=history_tokens_before,
                total_before=total_before,
                turns_before=len(raw_turns),
                retained_turns=[],
                evicted_turn_ids=tuple(t.turn_id for t in raw_turns),
                downgraded_turn_ids=(),
                summary_text="" if available_for_history == 0 else summary_text,
                summary_through_message_id=through_msg_id,
                summary_source=summary_source if available_for_history > 0 else "none",
            )

    @staticmethod
    def _match_recent_turns(
        raw_turns: list[InterlocutorContextTurn],
        store_recent: list[SessionMessage],
    ) -> list[InterlocutorContextTurn]:
        if not store_recent:
            return []
        if len(raw_turns) >= len(store_recent):
            tail = raw_turns[-len(store_recent) :]
            if all(
                raw.turn_id == msg.turn_id and raw.role == msg.role
                for raw, msg in zip(tail, store_recent)
            ):
                return list(tail)
        return [InterlocutorContextTurn.from_any(msg, index=i) for i, msg in enumerate(store_recent)]

    @staticmethod
    def _fit_recent_turns(
        recent_tail: Sequence[InterlocutorContextTurn],
        *,
        budget: InterlocutorContextBudget,
        recent_budget: int,
    ) -> tuple[list[InterlocutorContextTurn] | None, tuple[str, ...]]:
        working = list(recent_tail)
        costs = [estimate_turn_tokens(t, budget=budget, include_audio=True) for t in working]
        total = sum(costs)
        if total <= recent_budget:
            return working, ()

        downgraded_ids: list[str] = []
        for idx in range(len(working)):
            if total <= recent_budget:
                break
            if working[idx].has_audio:
                downgraded = working[idx].without_audio()
                new_cost = estimate_turn_tokens(downgraded, budget=budget, include_audio=False)
                total = total - costs[idx] + new_cost
                working[idx] = downgraded
                costs[idx] = new_cost
                downgraded_ids.append(downgraded.turn_id)

        if total <= recent_budget:
            return working, tuple(downgraded_ids)
        return None, ()

    @staticmethod
    def _build_result(
        *,
        strategy: ContextTrimStrategy,
        session_id: str,
        budget: InterlocutorContextBudget,
        system_tokens: int,
        active_tokens: int,
        history_tokens_before: int,
        total_before: int,
        turns_before: int,
        retained_turns: Sequence[InterlocutorContextTurn],
        evicted_turn_ids: tuple[str, ...],
        downgraded_turn_ids: tuple[str, ...],
        summary_text: str = "",
        summary_through_message_id: int | None = None,
        summary_source: Literal["none", "sqlite_store", "in_memory"] = "none",
    ) -> ContextTrimResult:
        retained_tuple = tuple(retained_turns)
        summary_tokens = _estimate_summary_tokens(summary_text, budget)
        retained_tokens = sum(
            estimate_turn_tokens(t, budget=budget, include_audio=True) for t in retained_tuple
        )
        history_tokens_after = summary_tokens + retained_tokens
        total_after = system_tokens + active_tokens + history_tokens_after
        reclaimed = max(0, total_before - total_after)
        trimmed = bool(evicted_turn_ids or downgraded_turn_ids or summary_text)
        return ContextTrimResult(
            strategy=strategy,
            session_id=session_id,
            max_context_tokens=budget.max_context_tokens,
            reserve_tokens=budget.reserve_tokens,
            available_input_tokens=budget.available_input_tokens,
            system_prompt_tokens=system_tokens,
            active_turn_tokens=active_tokens,
            history_tokens_before=history_tokens_before,
            history_tokens_after=history_tokens_after,
            total_tokens_before=total_before,
            total_tokens_after=total_after,
            reclaimed_tokens=reclaimed,
            turns_before=turns_before,
            turns_retained=len(retained_tuple),
            turns_evicted=len(evicted_turn_ids),
            turns_downgraded_to_text=len(downgraded_turn_ids),
            retained_turns=retained_tuple,
            evicted_turn_ids=evicted_turn_ids,
            downgraded_turn_ids=downgraded_turn_ids,
            summary_text=summary_text,
            summary_tokens=summary_tokens,
            summary_through_message_id=summary_through_message_id,
            summary_source=summary_source,
            trimmed=trimmed,
            within_budget=total_after <= budget.available_input_tokens,
            preserved_system_prompt=True,
            preserved_active_turn=True,
        )
