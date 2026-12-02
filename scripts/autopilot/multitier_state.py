"""Typed state-machine accessor for multitier rollback fields in autopilot_state.

B3-25: Centralizes the multitier_* state keys and transition semantics that
were previously mutated inline as bare string keys across actions.py.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

MULTITIER_ROLLBACK_PENDING = "multitier_rollback_pending"
MULTITIER_PENDING_VALIDATION = "multitier_pending_validation"
MULTITIER_ROLLBACK_FAILURES = "multitier_rollback_failures"
MULTITIER_ROLLBACK_STALLED = "multitier_rollback_stalled"
MULTITIER_LAST_EVENT = "multitier_last_event"
MULTITIER_LAST_REJECTED = "multitier_last_rejected"


class MultitierState:
    """Pure state-transition wrapper over the mutable autopilot state dict."""

    __slots__ = ("_state",)

    def __init__(self, state: dict[str, Any]) -> None:
        self._state = state

    @property
    def rollback_pending(self) -> Any:
        return self._state.get(MULTITIER_ROLLBACK_PENDING)

    @property
    def pending_validation(self) -> Any:
        return self._state.get(MULTITIER_PENDING_VALIDATION)

    @property
    def rollback_failures(self) -> int:
        return int(self._state.get(MULTITIER_ROLLBACK_FAILURES) or 0)

    @property
    def rollback_stalled(self) -> Any:
        return self._state.get(MULTITIER_ROLLBACK_STALLED)

    @property
    def last_event(self) -> Any:
        return self._state.get(MULTITIER_LAST_EVENT)

    @property
    def last_rejected(self) -> Any:
        return self._state.get(MULTITIER_LAST_REJECTED)

    def record_failure(
        self,
        reason: str,
        *,
        max_failures: int,
        now_iso: str | None = None,
    ) -> tuple[int, bool]:
        """Increment failure count; enter stalled state once cap is reached.

        Returns ``(failures, newly_stalled)``.
        """
        failures = self.rollback_failures + 1
        self._state[MULTITIER_ROLLBACK_FAILURES] = failures
        if failures < max_failures or self._state.get(MULTITIER_ROLLBACK_STALLED):
            return failures, False
        self._state[MULTITIER_ROLLBACK_STALLED] = {
            "failures": failures,
            "reason": reason[:500],
            "at": now_iso if now_iso is not None else datetime.now(timezone.utc).isoformat(),
        }
        return failures, True

    def retire_external_change(
        self,
        pending: dict[str, Any],
        runtime_restore: dict[str, Any],
        *,
        public_pending: dict[str, Any],
        reason: str,
    ) -> None:
        """Retire a rejected candidate whose file was modified externally.

        Explicit policy: ``multitier_rollback_stalled`` is intentionally NOT
        cleared on external-change retirement so any pre-existing stall still
        requires operator inspection.
        """
        pending["status"] = "rejected_external_change"
        pending["blocked_reason"] = reason
        public_pending["status"] = "rejected_external_change"
        public_pending["blocked_reason"] = reason
        self._state[MULTITIER_LAST_REJECTED] = public_pending
        self._state.pop(MULTITIER_ROLLBACK_PENDING, None)
        self._state.pop(MULTITIER_PENDING_VALIDATION, None)
        self._state.pop(MULTITIER_ROLLBACK_FAILURES, None)
        self._state[MULTITIER_LAST_EVENT] = {
            "event": "rollback_skipped_external_change",
            "candidate": pending.get("candidate"),
            "runtime_restore": runtime_restore,
        }

    def clear_after_rollback(
        self,
        restore_result: dict[str, Any],
        runtime_restore: dict[str, Any] | None,
    ) -> None:
        """Clear rollback latch and stall state after a verified rollback."""
        self._state.pop(MULTITIER_ROLLBACK_PENDING, None)
        self._state.pop(MULTITIER_PENDING_VALIDATION, None)
        self._state.pop(MULTITIER_ROLLBACK_FAILURES, None)
        self._state.pop(MULTITIER_ROLLBACK_STALLED, None)
        self._state[MULTITIER_LAST_EVENT] = {
            "event": "rollback_applied",
            "result": restore_result,
            "runtime_restore": runtime_restore,
        }
