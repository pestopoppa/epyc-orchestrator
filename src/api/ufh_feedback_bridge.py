"""Local passive feedback capture and offline learning staging."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from os import PathLike, fspath
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal, get_args

from src.api.a2ui_preference_capture import (
    HUMAN_DECISIONS,
    PreferenceCaptureLog,
    PreferenceEvent,
)

if TYPE_CHECKING:
    from orchestration.repl_memory.delta_skill_contrastive import DeltaSkillPayload
    from orchestration.repl_memory.episodic_store import MemoryEntry

Actor = Literal["human", "system"]
Signal = Literal["accept", "reject", "revise", "regenerate", "effort_change"]


@dataclass(frozen=True)
class FeedbackEvent:
    index: int
    chain_hash: str
    prev_hash: str
    timestamp: float
    actor: Actor
    signal: Signal
    turn_id: str
    role_path: str
    session_id: str
    revised_text: str | None = None
    effort_from: str | None = None
    effort_to: str | None = None


@dataclass(frozen=True)
class ContrastiveCandidate:
    turn_id: str
    role_path: str
    session_id: str
    reject_hash: str
    revise_hash: str
    payload: DeltaSkillPayload


@dataclass(frozen=True)
class StagedBatch:
    candidates: tuple[ContrastiveCandidate, ...] = ()
    requires_t4_drift_gate: bool = True


@dataclass(frozen=True)
class PromotionResult:
    promoted: bool
    reason: str


class _FeedbackChain(PreferenceCaptureLog):
    """Dedicated carrier log. UFH actor and signal are sealed in revision_ref.

    The base log's actor and decision constraints apply to the carrier only.
    All UFH readers decode the sealed fields before selecting a partition.
    """

    def __len__(self) -> int:
        return len(self._events)

    def failing_index(self) -> int | None:
        if self.verify_chain():
            return None

        # A bad record invalidates every prefix containing it. Reuse the
        # existing verifier on prefixes to locate that record.
        prefix = PreferenceCaptureLog()
        low, high = 0, len(self._events) - 1
        while low < high:
            mid = (low + high) // 2
            prefix._events = self._events[: mid + 1]
            if prefix.verify_chain():
                low = mid + 1
            else:
                high = mid
        return low


class UfhFeedbackBridge:
    def __init__(self) -> None:
        self._log = _FeedbackChain()
        self._lock = Lock()

    @staticmethod
    def _decode(index: int, record: PreferenceEvent) -> FeedbackEvent:
        return FeedbackEvent(
            index=index,
            chain_hash=record.event_hash,
            prev_hash=record.prev_hash,
            timestamp=record.timestamp,
            turn_id=record.proposal_id,
            session_id=record.session_id,
            **json.loads(record.revision_ref),
        )

    def capture(
        self,
        *,
        signal: Signal,
        turn_id: str,
        role_path: str,
        actor: Actor = "human",
        session_id: str = "",
        revised_text: str | None = None,
        effort_from: str | None = None,
        effort_to: str | None = None,
    ) -> FeedbackEvent:
        if actor not in get_args(Actor) or signal not in get_args(Signal):
            raise ValueError("invalid feedback actor or signal")
        if not turn_id.strip() or not role_path.strip():
            raise ValueError("turn_id and role_path are required")
        envelope = json.dumps(
            {
                "actor": actor,
                "signal": signal,
                "role_path": role_path,
                "revised_text": revised_text,
                "effort_from": effort_from,
                "effort_to": effort_to,
            },
            separators=(",", ":"),
        )
        decision = signal if signal in HUMAN_DECISIONS else "accept"
        with self._lock:
            index = len(self._log)
            record = self._log.append(turn_id, envelope, decision, "human", session_id)
        return self._decode(index, record)

    def verify_chain(self) -> tuple[bool, int | None]:
        with self._lock:
            index = self._log.failing_index()
        return index is None, index

    def _snapshot(self, *, verify: bool = False) -> tuple[PreferenceEvent, ...]:
        with self._lock:
            if verify:
                index = self._log.failing_index()
                if index is not None:
                    raise ValueError(f"feedback chain failed at event {index}")
            return self._log.events

    def verification_report(self) -> dict[str, Any]:
        with self._lock:
            index = self._log.failing_index()
            records = self._log.events
        counts = {"human": 0, "system": 0}
        # Only count the intact prefix if the log is damaged.
        for i, record in enumerate(records[:index]):
            counts[self._decode(i, record).actor] += 1
        return {"valid": index is None, "failing_index": index, "counts": counts}

    def _query(
        self,
        actor: Actor,
        turn_id: str | None,
        role_path: str | None,
        session_id: str | None,
        signal: Signal | None,
    ) -> list[FeedbackEvent]:
        events = (self._decode(i, event) for i, event in enumerate(self._snapshot(verify=True)))
        return [
            event
            for event in events
            if event.actor == actor
            and (turn_id is None or event.turn_id == turn_id)
            and (role_path is None or event.role_path == role_path)
            and (session_id is None or event.session_id == session_id)
            and (signal is None or event.signal == signal)
        ]

    def query_human_preferences(
        self,
        *,
        turn_id: str | None = None,
        role_path: str | None = None,
        session_id: str | None = None,
        signal: Signal | None = None,
    ) -> list[FeedbackEvent]:
        return self._query("human", turn_id, role_path, session_id, signal)

    def query_system_outcomes(
        self,
        *,
        turn_id: str | None = None,
        role_path: str | None = None,
        session_id: str | None = None,
        signal: Signal | None = None,
    ) -> list[FeedbackEvent]:
        return self._query("system", turn_id, role_path, session_id, signal)

    def stage_episodic_records(self) -> list[MemoryEntry]:
        from datetime import UTC, datetime

        from orchestration.repl_memory.episodic_store import MemoryEntry

        records = []
        for event in self.query_human_preferences():
            context = {
                "turn_id": event.turn_id,
                "role_path": event.role_path,
                "session_id": event.session_id,
                "actor": event.actor,
            }
            if event.signal == "revise" and event.revised_text:
                context["preferred_continuation"] = event.revised_text
            if event.signal == "effort_change":
                context.update(effort_from=event.effort_from, effort_to=event.effort_to)
            timestamp = datetime.fromtimestamp(event.timestamp, UTC)
            records.append(
                MemoryEntry(
                    id=event.chain_hash,
                    embedding=None,
                    action=event.signal,
                    action_type="ufh_feedback",
                    context=context,
                    created_at=timestamp,
                    updated_at=timestamp,
                )
            )
        return records

    def stage_skillbank_contrastive(self, flag_enabled: bool | None = None) -> StagedBatch:
        from orchestration.repl_memory.delta_skill_contrastive import (
            DeltaSkillPayload,
            failure_contrastive_enabled,
        )

        if not failure_contrastive_enabled(flag_enabled):
            return StagedBatch()
        pending: dict[tuple[str, str, str], FeedbackEvent] = {}
        candidates = []
        for event in self.query_human_preferences():
            key = (event.session_id, event.turn_id, event.role_path)
            if event.signal == "reject":
                pending[key] = event
            elif event.signal == "revise" and event.revised_text and event.revised_text.strip():
                rejected = pending.pop(key, None)
                if rejected is not None:
                    candidates.append(
                        ContrastiveCandidate(
                            turn_id=event.turn_id,
                            role_path=event.role_path,
                            session_id=event.session_id,
                            reject_hash=rejected.chain_hash,
                            revise_hash=event.chain_hash,
                            payload=DeltaSkillPayload(
                                failure_symptom="Human rejected the generated response",
                                violated_assumption=f"The {event.role_path} output was acceptable",
                                corrected_rule=event.revised_text,
                                transition_edge="reject->revise",
                            ),
                        )
                    )
        return StagedBatch(tuple(candidates))

    @staticmethod
    def evaluate_t4_promotion(
        staged_batch: StagedBatch, drift_result: Mapping[str, Any] | None
    ) -> PromotionResult:
        """Evaluate eligibility for promotion without writing to learning stores."""
        if not staged_batch.candidates:
            return PromotionResult(False, "empty_batch")
        checks = drift_result.get("checks") if drift_result else None
        if (
            not drift_result
            or drift_result.get("verdict") != "PASS"
            or not isinstance(checks, Mapping)
            or checks.get("t4_drift_recovery") is not True
            or any(value is not True for value in checks.values())
        ):
            return PromotionResult(False, "t4_drift_gate_not_passed")
        return PromotionResult(True, "t4_drift_gate_passed")

    def export_local_jsonl(self, dest_path: str | PathLike[str]) -> int:
        raw = fspath(dest_path)
        # Also reject URI strings already normalized by pathlib and UNC paths.
        if not raw or re.match(r"^(?:[a-z][a-z0-9+.-]*:|[/\\]{2})", raw, re.IGNORECASE):
            raise ValueError("feedback export requires a local filesystem path")
        records = self._snapshot(verify=True)
        with Path(raw).open("w", encoding="utf-8") as output:
            for index, record in enumerate(records):
                output.write(json.dumps(asdict(self._decode(index, record))) + "\n")
        return len(records)


def drain_staged_to_skillbank(
    bridge: UfhFeedbackBridge,
    skillbank: Any = None,
    drift_result: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write staged reject->revise delta-skill candidates, gated by flag AND T4 drift.

    Default OFF (``ORCHESTRATOR_SKILLBANK_FAILURE_CONTRASTIVE``) => zero writes. With the
    flag ON, nothing is written unless the T4 drift gate passes.
    """
    from orchestration.repl_memory.delta_skill_contrastive import (
        distill_contrastive_delta_skill,
        failure_contrastive_enabled,
    )

    if not failure_contrastive_enabled():
        return {"written": 0, "reason": "flag_off", "skill_ids": []}
    batch = bridge.stage_skillbank_contrastive()
    verdict = bridge.evaluate_t4_promotion(batch, drift_result)
    if not verdict.promoted:
        return {"written": 0, "reason": verdict.reason, "skill_ids": []}
    if skillbank is None:
        return {"written": 0, "reason": "skillbank_unconfigured", "skill_ids": []}
    ids = []
    for cand in batch.candidates:
        skill = distill_contrastive_delta_skill(
            skillbank,
            **cand.payload.to_dict(),
            source_trajectory_ids=(cand.turn_id,),
            enabled=True,
        )
        if skill is not None:
            ids.append(skill.id)
    return {"written": len(ids), "reason": verdict.reason, "skill_ids": ids}
