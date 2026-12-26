"""Server-owned audit export contract for T3-driven reviewer sessions.

Persist the original provider turn bytes, separate tool stdout/stderr bytes,
artifact digests, and protected-action verdicts to a server-owned append-only
sink before exposing corresponding steps to T3 retention. The sink owns
durability, ordering, and retention independently of UI event replay and step
pruning. It must return only after committing a record and raise on failure.
Session and event IDs identify records within the export. An intent ACK only
confirms the intent was recorded. Approval comes from authenticated server
state scoped to the exact session, intent, and action being dispatched.
"""

from __future__ import annotations

import json
from base64 import b64encode
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

from src.cua.linux_sandbox_harness import (
    ScreenGenerationApproval,
    verify_screen_generation,
)
from src.proactive_delegation.policy_reducer import evaluate_protected_action_gate

EXPORT_VERSION = "epyc.t3code.audit.v1"
EvidenceKind = Literal["provider_turn", "tool_stdout", "tool_stderr", "artifact", "verdict"]
Approval = Literal["pending", "denied", "approved"]


@dataclass(frozen=True, slots=True)
class AuditRecord:
    session_id: str
    event_id: str
    kind: EvidenceKind
    payload: bytes

    def __post_init__(self) -> None:
        if not self.session_id or not self.event_id or not isinstance(self.payload, bytes):
            raise ValueError("audit records require session and event IDs and immutable bytes")

    @property
    def sha256(self) -> str:
        return sha256(self.payload).hexdigest()

    def to_jsonl(self) -> bytes:
        """Encode one complete export record, retaining arbitrary payload bytes."""
        return (
            _json_bytes(
                {
                    "version": EXPORT_VERSION,
                    "session_id": self.session_id,
                    "event_id": self.event_id,
                    "kind": self.kind,
                    "payload_base64": b64encode(self.payload).decode("ascii"),
                    "sha256": self.sha256,
                    "size_bytes": len(self.payload),
                }
            )
            + b"\n"
        )

    @classmethod
    def artifact(cls, session_id: str, event_id: str, *, name: str, content: bytes) -> AuditRecord:
        return cls(
            session_id,
            event_id,
            "artifact",
            _json_bytes(
                {"name": name, "sha256": sha256(content).hexdigest(), "size_bytes": len(content)}
            ),
        )


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def authorize_action(
    *,
    session_id: str,
    intent_id: str,
    event_id: str,
    action: Mapping,
    server_approval: Approval,
    persist: Callable[[AuditRecord], None],
) -> bool:
    """Commit a reviewer verdict before the caller can dispatch a side effect.

    The server supplies the resolved action and its current approval state.
    Clients can propose intents and render verdicts through their own UI.
    """
    if not intent_id or server_approval not in ("pending", "denied", "approved"):
        raise ValueError("intent ID and valid server approval state required")
    action_bytes = _json_bytes(dict(action))
    assessment, gate = evaluate_protected_action_gate(
        json.loads(action_bytes), human_approved=server_approval == "approved"
    )
    allowed = server_approval != "denied" and gate is None
    persist(
        AuditRecord(
            session_id,
            event_id,
            "verdict",
            _json_bytes(
                {
                    "version": EXPORT_VERSION,
                    "intent_id": intent_id,
                    "action_sha256": sha256(action_bytes).hexdigest(),
                    "policy_version": assessment.contract_version,
                    "policy_sha256": assessment.contract_digest,
                    "protected_classes": [item.value for item in assessment.matched_classes],
                    "reason_codes": list(gate.reason_codes) if gate else [],
                    "server_approval": server_approval,
                    "allowed": allowed,
                }
            ),
        )
    )
    return allowed


def authorize_screen_bound_action(
    *,
    approval: ScreenGenerationApproval,
    current_generation: int,
    current_frame_sha256: str,
    **kwargs,
) -> bool:
    """Bind operator approval to the live screen generation before authorize_action.

    Raises StaleScreenGenerationError (before any verdict is persisted) if stale.
    """
    verify_screen_generation(approval, current_generation, current_frame_sha256)
    return authorize_action(**kwargs)
