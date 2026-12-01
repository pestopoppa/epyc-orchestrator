"""CODEMODE-EFFECT (intake-2790): Retry-safety effect classes and durable append-only WAL.

Classifies tools into ``{none, idempotent, external}`` from ``SideEffect`` metadata
(failing closed to ``external`` when undeclared or unknown), writes and ``os.fsync``s
an append-only JSONL write-ahead record BEFORE dispatching any ``external`` call,
finalizes after completion, and resolves any open (unfinalized) ``external`` call
on resume to an explicit ``unknown`` outcome record so it is never silently
re-dispatched.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

ENV_EFFECT_WAL_PATH = "ORCHESTRATOR_CODEMODE_EFFECT_WAL_PATH"

_VALID_SIDE_EFFECTS = frozenset({
    "local_exec",
    "calls_llm",
    "modifies_files",
    "network_access",
    "system_state",
    "read_only",
})


class EffectClass(str, Enum):
    """Retry-safety effect class for tool invocations."""

    NONE = "none"
    IDEMPOTENT = "idempotent"
    EXTERNAL = "external"


def effect_wal_enabled() -> bool:
    """Return True when the ``codemode_effect_wal`` feature flag is active."""
    from src.features import features

    return bool(getattr(features(), "codemode_effect_wal", False))


def _coerce_effect_class(value: EffectClass | str | None) -> EffectClass | None:
    if value is None:
        return None
    if isinstance(value, EffectClass):
        return value
    try:
        return EffectClass(str(value).strip().lower())
    except ValueError:
        return None


def classify_effect_class(
    side_effects: Sequence[Any] | None,
    *,
    destructive: bool = False,
    explicit_effect_class: EffectClass | str | None = None,
) -> EffectClass:
    """Derive ``EffectClass`` from ``SideEffect`` metadata, failing closed to ``external``.

    Rules:
    - ``destructive=True`` is always ``EffectClass.EXTERNAL``.
    - Any unknown/invalid ``SideEffect`` value fails closed to ``EffectClass.EXTERNAL``.
    - If ``explicit_effect_class`` is provided:
        - Invalid string/value fails closed to ``EffectClass.EXTERNAL``.
        - Otherwise returns the coerced ``EffectClass`` (unless ``destructive`` or
          ``side_effects`` contains an unknown value).
    - Undeclared/empty ``side_effects`` fails closed to ``EffectClass.EXTERNAL``.
    - Strictly ``{"read_only"}`` maps to ``EffectClass.NONE``.
    - Any external/mutating effect (``local_exec``, ``calls_llm``, ``modifies_files``,
      ``network_access``, ``system_state``) maps to ``EffectClass.EXTERNAL`` unless
      explicitly declared ``idempotent``.
    """
    if destructive:
        return EffectClass.EXTERNAL

    normalized_effects: list[str] = []
    if side_effects is not None:
        for item in side_effects:
            val = item.value if isinstance(item, Enum) else str(item)
            if val not in _VALID_SIDE_EFFECTS:
                return EffectClass.EXTERNAL
            normalized_effects.append(val)

    if explicit_effect_class is not None:
        coerced = _coerce_effect_class(explicit_effect_class)
        if coerced is None:
            return EffectClass.EXTERNAL
        return coerced

    if not normalized_effects:
        return EffectClass.EXTERNAL

    if set(normalized_effects) == {"read_only"}:
        return EffectClass.NONE

    return EffectClass.EXTERNAL


def _hash_args(args: Any) -> str:
    payload = {} if args is None else args
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ToolEffectRecord:
    """One append-only record in the tool-effect write-ahead log."""

    seq: int
    record_type: str  # "intent" | "finalize" | "outcome"
    call_id: str
    session_id: str
    tool_name: str
    effect_class: str
    args_hash: str
    status: str  # "open" | "completed" | "failed" | "unknown" | "retry_safe"
    outcome: str | None
    retryable: bool
    attempt: int
    ts: str
    reason: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "record_type": self.record_type,
            "call_id": self.call_id,
            "session_id": self.session_id,
            "tool_name": self.tool_name,
            "effect_class": self.effect_class,
            "args_hash": self.args_hash,
            "status": self.status,
            "outcome": self.outcome,
            "retryable": self.retryable,
            "attempt": self.attempt,
            "ts": self.ts,
            "reason": self.reason,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolEffectRecord":
        return cls(
            seq=int(data["seq"]),
            record_type=str(data["record_type"]),
            call_id=str(data["call_id"]),
            session_id=str(data["session_id"]),
            tool_name=str(data["tool_name"]),
            effect_class=str(data["effect_class"]),
            args_hash=str(data["args_hash"]),
            status=str(data["status"]),
            outcome=data.get("outcome"),
            retryable=bool(data["retryable"]),
            attempt=int(data["attempt"]),
            ts=str(data["ts"]),
            reason=data.get("reason"),
            error=data.get("error"),
        )


class UnknownToolEffectError(RuntimeError):
    """Raised when an open or ``unknown`` external tool call cannot be safely re-dispatched."""

    outcome: str = "unknown"
    retryable: bool = False

    def __init__(self, record: ToolEffectRecord, message: str | None = None) -> None:
        self.record = record
        self.call_id = record.call_id
        self.tool_name = record.tool_name
        self.outcome = "unknown"
        self.retryable = False
        super().__init__(
            message
            or (
                f"Refusing redispatch of external tool call {record.call_id!r} "
                f"(tool={record.tool_name!r}, status={record.status!r}, outcome={record.outcome!r})"
            )
        )


class ToolEffectWAL:
    """Durable append-only JSONL WAL with explicit flush + ``os.fsync``."""

    def __init__(self, wal_path: Path | str) -> None:
        self.wal_path = Path(wal_path)
        self.wal_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._seq = self._scan_max_seq()

    def _scan_max_seq(self) -> int:
        if not self.wal_path.exists():
            return 0
        records = self.read_records()
        return max((r.seq for r in records), default=0)

    def _append_record(self, record: ToolEffectRecord) -> ToolEffectRecord:
        line = json.dumps(record.to_dict(), sort_keys=True, ensure_ascii=True) + "\n"
        with open(self.wal_path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        return record

    def read_records(self) -> list[ToolEffectRecord]:
        """Read all WAL records in append order."""
        with self._lock:
            if not self.wal_path.exists():
                return []
            out: list[ToolEffectRecord] = []
            with open(self.wal_path, "r", encoding="utf-8") as fh:
                for raw in fh:
                    stripped = raw.strip()
                    if not stripped:
                        continue
                    out.append(ToolEffectRecord.from_dict(json.loads(stripped)))
            return out

    def latest_by_call_id(self, session_id: str | None = None) -> dict[str, ToolEffectRecord]:
        """Return the latest record per ``call_id`` (optionally filtered by ``session_id``)."""
        latest: dict[str, ToolEffectRecord] = {}
        for rec in self.read_records():
            if session_id is not None and rec.session_id != session_id:
                continue
            latest[rec.call_id] = rec
        return latest

    def get_latest(self, call_id: str) -> ToolEffectRecord | None:
        """Return the latest record for *call_id*, if any."""
        latest: ToolEffectRecord | None = None
        for rec in self.read_records():
            if rec.call_id == call_id:
                latest = rec
        return latest

    def can_dispatch(
        self,
        call_id: str,
        effect_class: EffectClass | str = EffectClass.EXTERNAL,
    ) -> tuple[bool, str]:
        """Return ``(allowed, reason)`` for dispatching *call_id*."""
        eff = _coerce_effect_class(effect_class) or EffectClass.EXTERNAL
        latest = self.get_latest(call_id)
        if latest is None:
            return True, "new_call"
        rec_eff = _coerce_effect_class(latest.effect_class) or EffectClass.EXTERNAL
        if eff == EffectClass.EXTERNAL or rec_eff == EffectClass.EXTERNAL:
            if latest.status in ("open", "unknown") or latest.outcome == "unknown":
                return False, "unknown"
            return False, f"external_{latest.status}"
        return True, "retry_safe"

    def begin_call(
        self,
        *,
        call_id: str,
        tool_name: str,
        effect_class: EffectClass | str | None,
        args: Any = None,
        session_id: str = "default",
    ) -> ToolEffectRecord:
        """Persist and fsync an ``open`` intent record BEFORE tool dispatch."""
        eff = _coerce_effect_class(effect_class) or EffectClass.EXTERNAL
        args_hash = _hash_args(args)
        with self._lock:
            existing = self.get_latest(call_id)
            if existing is not None:
                rec_eff = _coerce_effect_class(existing.effect_class) or EffectClass.EXTERNAL
                if eff == EffectClass.EXTERNAL or rec_eff == EffectClass.EXTERNAL:
                    raise UnknownToolEffectError(existing)
                attempt = existing.attempt + 1
            else:
                attempt = 1

            self._seq += 1
            rec = ToolEffectRecord(
                seq=self._seq,
                record_type="intent",
                call_id=call_id,
                session_id=session_id,
                tool_name=tool_name,
                effect_class=eff.value,
                args_hash=args_hash,
                status="open",
                outcome=None,
                retryable=(eff != EffectClass.EXTERNAL),
                attempt=attempt,
                ts=_utc_now_iso(),
            )
            return self._append_record(rec)

    def finalize_call(
        self,
        call_id: str,
        *,
        status: str = "completed",
        outcome: str | None = None,
        error: str | None = None,
    ) -> ToolEffectRecord:
        """Append and fsync a terminal finalization record AFTER tool dispatch."""
        with self._lock:
            latest = self.get_latest(call_id)
            if latest is None:
                raise KeyError(f"Cannot finalize unknown call_id {call_id!r}")
            eff = _coerce_effect_class(latest.effect_class) or EffectClass.EXTERNAL
            self._seq += 1
            rec = ToolEffectRecord(
                seq=self._seq,
                record_type="finalize",
                call_id=latest.call_id,
                session_id=latest.session_id,
                tool_name=latest.tool_name,
                effect_class=eff.value,
                args_hash=latest.args_hash,
                status=status,
                outcome=outcome or status,
                retryable=(eff != EffectClass.EXTERNAL),
                attempt=latest.attempt,
                ts=_utc_now_iso(),
                error=error,
            )
            return self._append_record(rec)

    def recover_on_resume(self, session_id: str | None = None) -> list[ToolEffectRecord]:
        """Resolve all open calls on resume.

        Any open (unfinalized) ``external`` call appends and fsyncs an explicit
        ``outcome="unknown"``, ``retryable=False`` record and is never silently
        re-dispatched. Open ``none`` / ``idempotent`` calls resolve to
        ``outcome="retry_safe"``, ``retryable=True``.
        """
        with self._lock:
            latest_map = self.latest_by_call_id(session_id=session_id)
            resolutions: list[ToolEffectRecord] = []
            for rec in latest_map.values():
                if rec.status != "open":
                    continue
                eff = _coerce_effect_class(rec.effect_class) or EffectClass.EXTERNAL
                self._seq += 1
                if eff == EffectClass.EXTERNAL:
                    resolved = ToolEffectRecord(
                        seq=self._seq,
                        record_type="outcome",
                        call_id=rec.call_id,
                        session_id=rec.session_id,
                        tool_name=rec.tool_name,
                        effect_class=eff.value,
                        args_hash=rec.args_hash,
                        status="unknown",
                        outcome="unknown",
                        retryable=False,
                        attempt=rec.attempt,
                        ts=_utc_now_iso(),
                        reason="crash_recovery:unfinalized_external_call",
                    )
                else:
                    resolved = ToolEffectRecord(
                        seq=self._seq,
                        record_type="outcome",
                        call_id=rec.call_id,
                        session_id=rec.session_id,
                        tool_name=rec.tool_name,
                        effect_class=eff.value,
                        args_hash=rec.args_hash,
                        status="retry_safe",
                        outcome="retry_safe",
                        retryable=True,
                        attempt=rec.attempt,
                        ts=_utc_now_iso(),
                        reason="crash_recovery:retry_safe_effect",
                    )
                resolutions.append(self._append_record(resolved))
            return resolutions

    def unknown_calls(self, session_id: str | None = None) -> list[ToolEffectRecord]:
        """Return all calls whose latest resolved outcome is ``unknown``."""
        return [
            rec
            for rec in self.latest_by_call_id(session_id=session_id).values()
            if rec.status == "unknown" or rec.outcome == "unknown"
        ]


def default_effect_wal_path() -> Path:
    """Resolve default WAL path from env or ``artifacts_dir``."""
    override = os.environ.get(ENV_EFFECT_WAL_PATH)
    if override and override.strip():
        return Path(override.strip())
    try:
        from src.config import get_config

        return get_config().paths.artifacts_dir / "tool_effect_wal.jsonl"
    except Exception:
        return Path("/mnt/raid0/llm/tmp/tool_effect_wal.jsonl")
