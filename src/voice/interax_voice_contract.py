"""Local Interax voice duplex contract (pure offline, injected clock, no I/O)."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

FOREGROUND = "foreground"
BACKGROUND = "background"
_LANES = (FOREGROUND, BACKGROUND)


@dataclass
class DuplexTask:
    task_id: str
    lane: str
    tool: str
    payload: dict[str, Any] = field(default_factory=dict)
    revision: int = 0
    state: str = "running"  # running | cancelled | done


class ToolRegistry:
    """Independent per-lane registry: names and concurrency never cross lanes."""

    def __init__(self, lane: str, max_active: int = 1) -> None:
        if lane not in _LANES or max_active < 1:
            raise ValueError("invalid lane or max_active")
        self.lane, self.max_active = lane, max_active
        self._tools: set[str] = set()
        self.tasks: dict[str, DuplexTask] = {}

    def register(self, tool: str) -> None:
        self._tools.add(tool)

    @property
    def tools(self) -> frozenset[str]:
        return frozenset(self._tools)

    def active(self) -> list[DuplexTask]:
        return [t for t in self.tasks.values() if t.state == "running"]


class DuplexVoiceContract:
    """Foreground/background registries, mid-flight mutate/cancel, idle standby, telemetry."""

    def __init__(
        self,
        *,
        idle_timeout_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        fg_max_active: int = 1,
        bg_max_active: int = 4,
    ) -> None:
        if not math.isfinite(idle_timeout_s) or idle_timeout_s <= 0:
            raise ValueError("idle_timeout_s must be finite and positive")
        self.idle_timeout_s, self._clock = idle_timeout_s, clock
        self._lock = threading.Lock()
        self.registries = {
            FOREGROUND: ToolRegistry(FOREGROUND, fg_max_active),
            BACKGROUND: ToolRegistry(BACKGROUND, bg_max_active),
        }
        self._index: dict[str, DuplexTask] = {}
        self.slot_held = True
        self.slot_releases = 0
        self.session_state: dict[str, Any] = {}
        self._last_activity = clock()
        self._turn_start: float | None = None
        self.ttfa_ms: list[float] = []
        self.drift: list[dict[str, float]] = []

    # -- registries -------------------------------------------------------
    def register_tool(self, lane: str, tool: str) -> None:
        self.registries[lane].register(tool)

    def start_task(self, lane: str, task_id: str, tool: str, **payload: Any) -> DuplexTask:
        with self._lock:
            reg = self.registries[lane]
            if tool not in reg.tools:
                raise KeyError(f"tool {tool!r} not registered in {lane} registry")
            if task_id in self._index:
                raise ValueError("duplicate task_id")
            if len(reg.active()) >= reg.max_active:
                raise RuntimeError(f"{lane} lane saturated")
            self._touch_locked()
            task = DuplexTask(task_id, lane, tool, dict(payload))
            reg.tasks[task_id] = task
            self._index[task_id] = task
            return task

    def finish_task(self, task_id: str) -> None:
        with self._lock:
            task = self._index[task_id]
            if task.state == "running":
                task.state = "done"
            self._touch_locked()

    def cancel_task(self, cancel_task_id: str) -> dict[str, Any]:
        """Idempotent: repeat/unknown cancels never raise and never bump revision."""
        with self._lock:
            task = self._index.get(cancel_task_id)
            if task is None:
                return {"cancel_task_id": cancel_task_id, "status": "unknown"}
            if task.state == "cancelled":
                return {"cancel_task_id": cancel_task_id, "status": "already_cancelled",
                        "revision": task.revision}
            if task.state == "done":
                return {"cancel_task_id": cancel_task_id, "status": "already_done",
                        "revision": task.revision}
            task.state = "cancelled"
            task.revision += 1
            self._touch_locked()
            return {"cancel_task_id": cancel_task_id, "status": "cancelled",
                    "revision": task.revision}

    def mutate_task(
        self, mutate_task_id: str, patch: dict[str, Any], *, expected_revision: int | None = None
    ) -> dict[str, Any]:
        """Monotonic revision; stale expected_revision is rejected, terminal tasks immutable."""
        with self._lock:
            task = self._index.get(mutate_task_id)
            if task is None:
                return {"mutate_task_id": mutate_task_id, "status": "unknown"}
            if task.state != "running":
                return {"mutate_task_id": mutate_task_id, "status": f"rejected_{task.state}",
                        "revision": task.revision}
            if expected_revision is not None and expected_revision != task.revision:
                return {"mutate_task_id": mutate_task_id, "status": "stale_revision",
                        "revision": task.revision}
            task.payload.update(patch)
            task.revision += 1
            self._touch_locked()
            return {"mutate_task_id": mutate_task_id, "status": "mutated",
                    "revision": task.revision}

    def handle_control(self, msg: dict[str, Any]) -> dict[str, Any]:
        if msg.get("cancel_task_id"):
            return self.cancel_task(msg["cancel_task_id"])
        if msg.get("mutate_task_id"):
            return self.mutate_task(
                msg["mutate_task_id"], msg.get("patch") or {},
                expected_revision=msg.get("expected_revision"),
            )
        raise ValueError("control message needs cancel_task_id or mutate_task_id")

    # -- idle standby -----------------------------------------------------
    def _touch_locked(self) -> None:
        self._last_activity = self._clock()
        self.slot_held = True

    def touch(self) -> None:
        with self._lock:
            self._touch_locked()

    def save_state(self, **state: Any) -> None:
        with self._lock:
            self.session_state.update(state)

    def tick(self) -> bool:
        """Release the STT/TTS worker slot after idle timeout; keep lightweight state."""
        with self._lock:
            busy = any(r.active() for r in self.registries.values())
            if (self.slot_held and not busy
                    and self._clock() - self._last_activity >= self.idle_timeout_s):
                self.slot_held = False
                self.slot_releases += 1
                return True
            return False

    def resume(self) -> dict[str, Any]:
        with self._lock:
            was_released = not self.slot_held
            self._touch_locked()
            return {"reacquired_slot": was_released, "state": dict(self.session_state)}

    # -- telemetry --------------------------------------------------------
    def turn_started(self) -> None:
        with self._lock:
            self._turn_start = self._clock()
            self._touch_locked()

    def first_audio(self) -> float | None:
        with self._lock:
            if self._turn_start is None:
                return None
            ms = (self._clock() - self._turn_start) * 1000
            self._turn_start = None
            self.ttfa_ms.append(ms)
            return ms

    def record_speaker_drift(self, identity_sim: float, style_sim: float) -> dict[str, float]:
        for v in (identity_sim, style_sim):
            if not math.isfinite(v) or not 0.0 <= v <= 1.0:
                raise ValueError("similarities must be in [0, 1]")
        row = {
            "identity_drift": 1.0 - identity_sim,
            "style_drift": 1.0 - style_sim,
            "identity_minus_style": style_sim - identity_sim,
        }
        with self._lock:
            self.drift.append(row)
        return row

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            n = len(self.ttfa_ms)
            ordered = sorted(self.ttfa_ms)
            d = len(self.drift)
            return {
                "ttfa_count": n,
                "ttfa_mean_ms": sum(ordered) / n if n else None,
                "ttfa_p95_ms": ordered[min(n - 1, math.ceil(0.95 * n) - 1)] if n else None,
                "identity_drift_mean": sum(r["identity_drift"] for r in self.drift) / d if d else None,
                "style_drift_mean": sum(r["style_drift"] for r in self.drift) / d if d else None,
                "slot_held": self.slot_held,
                "slot_releases": self.slot_releases,
            }
