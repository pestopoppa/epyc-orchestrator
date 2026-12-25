"""Concurrency-aware admission control: VRAM *and* BANDWIDTH guard (TB-6).

Spec: ``handoffs/active/context-and-token-economy.md`` (TB-6). The router must track
live ``Sigma(budget_i x kv_bytes_per_token_model)`` against each device and
admit / queue / defer requests so the sum never forces ``n_ctx_slot`` below a
request's budget. MEASURED 2026-07-22: the binding constraint at long context is
memory BANDWIDTH, not VRAM capacity -- "fits in VRAM" is NOT sufficient to raise
concurrency, because every decode step reads ``weights + Sigma(ctx_i) x kv_bpt``
and aggregate throughput stops improving (the ``np x context`` knee).

This module is a pure, device-agnostic complement to the surface-lookup controller in
``src.routing.gpu_concurrency_admission``: several roles (models) may share one device,
and both guards are evaluated analytically per device:

* **VRAM guard** -- ``Sigma reserved KV bytes + new <= kv_capacity x (1 - headroom)``.
* **Bandwidth guard** -- with an analytic roofline
  ``step_s = (active_weight_bytes + Sigma ctx_i x kv_bpt) / (mem_bw x efficiency)``
  (per co-resident role), admission must keep (a) every resident request's predicted
  decode rate ``>= min_per_request_tps`` and (b) the KV-read share of per-step traffic
  ``<= bw_saturation_fraction``, and (c) the marginal aggregate-throughput gain of the
  new slot ``>= min_marginal_gain`` (the decode-collapse knee).
* **Concurrency guard** -- per-role ``max_np`` and forbidden operating points (MoE ``np=2``).

Decisions (``AdmissionAction``):

* ``ADMIT``  -- reservation made.
* ``QUEUE``  -- hard VRAM/concurrency block that clears when a slot is released; the
  request is parked FIFO and re-tried automatically on ``release``.
* ``DEFER``  -- soft bandwidth saturation; caller should retry later or accept the
  ``suggested_budget_tokens`` (largest budget that would pass now), never truncate.
* ``REJECT`` -- cannot ever fit on this device even when idle (or unknown role).
"""

from __future__ import annotations

import enum
import itertools
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Mapping, Sequence

__all__ = [
    "AdmissionAction",
    "AdmissionDecision",
    "BindingConstraint",
    "DeviceSpec",
    "Reservation",
    "RoleProfile",
    "VramBandwidthAdmissionController",
    "predict_step",
]

_GIB = 1024**3


class AdmissionAction(str, enum.Enum):
    ADMIT = "ADMIT"
    QUEUE = "QUEUE"
    DEFER = "DEFER"
    REJECT = "REJECT"


class BindingConstraint(str, enum.Enum):
    NONE = "none"
    VRAM = "vram"
    BANDWIDTH_PER_REQUEST = "bandwidth_per_request"
    BANDWIDTH_SATURATION = "bandwidth_saturation"
    BANDWIDTH_MARGINAL_GAIN = "bandwidth_marginal_gain"
    CONCURRENCY = "concurrency"
    FORBIDDEN_NP = "forbidden_np"
    UNKNOWN_ROLE = "unknown_role"
    INVALID_REQUEST = "invalid_request"


@dataclass(frozen=True)
class DeviceSpec:
    """One accelerator (or CPU NUMA domain) whose VRAM and bandwidth are shared."""

    device_id: str
    kv_capacity_bytes: int
    mem_bw_bytes_per_s: float
    bw_efficiency: float = 0.7
    vram_headroom_fraction: float = 0.05
    bw_saturation_fraction: float = 0.85
    min_per_request_tps: float = 0.0
    min_marginal_gain: float = 0.0

    def __post_init__(self) -> None:
        if not self.device_id:
            raise ValueError("device_id must be non-empty")
        if int(self.kv_capacity_bytes) <= 0:
            raise ValueError("kv_capacity_bytes must be > 0")
        if not float(self.mem_bw_bytes_per_s) > 0:
            raise ValueError("mem_bw_bytes_per_s must be > 0")
        if not 0 < float(self.bw_efficiency) <= 1:
            raise ValueError("bw_efficiency must be in (0, 1]")
        if not 0 <= float(self.vram_headroom_fraction) < 1:
            raise ValueError("vram_headroom_fraction must be in [0, 1)")
        if not 0 < float(self.bw_saturation_fraction) <= 1:
            raise ValueError("bw_saturation_fraction must be in (0, 1]")
        if float(self.min_per_request_tps) < 0:
            raise ValueError("min_per_request_tps must be >= 0")
        if float(self.min_marginal_gain) < 0:
            raise ValueError("min_marginal_gain must be >= 0")

    @property
    def usable_kv_bytes(self) -> int:
        return int(self.kv_capacity_bytes * (1.0 - self.vram_headroom_fraction))

    @property
    def effective_bw(self) -> float:
        return float(self.mem_bw_bytes_per_s) * float(self.bw_efficiency)


@dataclass(frozen=True)
class RoleProfile:
    """A served role/model resident on a device.

    ``kv_bytes_per_token`` is the registry constant (``model_registry.yaml``); ``0``
    means KV-free (e.g. DFlash2 drafter) and is never VRAM-bound by context.
    ``active_weight_bytes`` is the bytes read per decode step independent of context
    (dense: full weights; MoE: active experts).
    """

    role: str
    device_id: str
    kv_bytes_per_token: int
    active_weight_bytes: int = 0
    max_np: int = 1
    forbidden_nps: tuple[int, ...] = ()
    prompt_overhead_tokens: int = 0
    shared_target_kv_bytes: int = 0
    incremental_drafter_scratch_bytes: int = 0

    def __post_init__(self) -> None:
        if not self.role:
            raise ValueError("role must be non-empty")
        if int(self.kv_bytes_per_token) < 0:
            raise ValueError("kv_bytes_per_token must be >= 0")
        if int(self.active_weight_bytes) < 0:
            raise ValueError("active_weight_bytes must be >= 0")
        if int(self.shared_target_kv_bytes) < 0:
            raise ValueError("shared_target_kv_bytes must be >= 0")
        if int(self.incremental_drafter_scratch_bytes) < 0:
            raise ValueError("incremental_drafter_scratch_bytes must be >= 0")
        if int(self.max_np) < 1:
            raise ValueError("max_np must be >= 1")
        if any(int(n) < 1 for n in self.forbidden_nps):
            raise ValueError("forbidden_nps entries must be >= 1")
        if 1 in self.forbidden_nps:
            raise ValueError("np=1 cannot be forbidden")
        if int(self.prompt_overhead_tokens) < 0:
            raise ValueError("prompt_overhead_tokens must be >= 0")

    def ctx_tokens(self, budget_tokens: int) -> int:
        return int(budget_tokens) + int(self.prompt_overhead_tokens)

    def kv_bytes(self, budget_tokens: int) -> int:
        return self.ctx_tokens(budget_tokens) * int(self.kv_bytes_per_token)


@dataclass(frozen=True)
class Reservation:
    request_id: str
    role: str
    device_id: str
    budget_tokens: int
    ctx_tokens: int
    kv_bytes: int


@dataclass(frozen=True)
class StepPrediction:
    """Roofline prediction for one role's decode step on a device."""

    step_bytes: float
    kv_read_bytes: float
    step_s: float
    per_request_tps: float
    aggregate_tps: float
    kv_read_fraction: float


@dataclass(frozen=True)
class AdmissionDecision:
    action: AdmissionAction
    request_id: str
    role: str
    device_id: str
    requested_budget_tokens: int
    binding_constraint: BindingConstraint
    reason: str
    projected_kv_bytes: int = 0
    usable_kv_bytes: int = 0
    projected_np: int = 0
    predicted_per_request_tps: float = 0.0
    predicted_aggregate_tps: float = 0.0
    predicted_kv_read_fraction: float = 0.0
    suggested_budget_tokens: int | None = None
    queue_position: int | None = None

    @property
    def admitted(self) -> bool:
        return self.action is AdmissionAction.ADMIT

    @property
    def projected_kv_gib(self) -> float:
        return round(self.projected_kv_bytes / _GIB, 6)


def predict_step(
    device: DeviceSpec, role: RoleProfile, ctx_tokens: Sequence[int]
) -> StepPrediction:
    """Roofline decode-step prediction for ``role`` with the given resident contexts.

    Each batched decode step reads the active weights once plus the full KV of every
    resident slot: ``Sigma(ctx_i) x kv_bpt``. Per-request decode rate = ``1/step_s``.
    """
    n = len(ctx_tokens)
    kv_read = float(sum(int(c) for c in ctx_tokens) * int(role.kv_bytes_per_token))
    step_bytes = float(role.active_weight_bytes) + kv_read
    if n == 0 or step_bytes <= 0:
        return StepPrediction(step_bytes, kv_read, 0.0, float("inf") if n else 0.0,
                              float("inf") if n else 0.0, 0.0)
    step_s = step_bytes / device.effective_bw
    per_req = 1.0 / step_s
    return StepPrediction(
        step_bytes=step_bytes,
        kv_read_bytes=kv_read,
        step_s=step_s,
        per_request_tps=per_req,
        aggregate_tps=per_req * n,
        kv_read_fraction=kv_read / step_bytes,
    )


@dataclass
class _Pending:
    request_id: str
    role: str
    budget_tokens: int
    seq: int = field(default=0)


class VramBandwidthAdmissionController:
    """Thread-safe per-device admission controller enforcing VRAM + bandwidth bounds."""

    def __init__(
        self,
        devices: Sequence[DeviceSpec],
        roles: Sequence[RoleProfile],
        *,
        max_queue_per_device: int = 64,
    ) -> None:
        if max_queue_per_device < 0:
            raise ValueError("max_queue_per_device must be >= 0")
        self._devices: dict[str, DeviceSpec] = {}
        for d in devices:
            if d.device_id in self._devices:
                raise ValueError(f"duplicate device_id {d.device_id!r}")
            self._devices[d.device_id] = d
        self._roles: dict[str, RoleProfile] = {}
        for r in roles:
            if r.role in self._roles:
                raise ValueError(f"duplicate role {r.role!r}")
            if r.device_id not in self._devices:
                raise ValueError(f"role {r.role!r} references unknown device {r.device_id!r}")
            self._roles[r.role] = r
        self._max_queue = int(max_queue_per_device)
        self._lock = threading.RLock()
        self._active: dict[str, Reservation] = {}
        self._queues: dict[str, OrderedDict[str, _Pending]] = {
            d: OrderedDict() for d in self._devices
        }
        self._seq = itertools.count()

    # ------------------------------------------------------------------ views
    @property
    def devices(self) -> Mapping[str, DeviceSpec]:
        return dict(self._devices)

    @property
    def roles(self) -> Mapping[str, RoleProfile]:
        return dict(self._roles)

    def active(self, *, device_id: str | None = None, role: str | None = None) -> tuple[Reservation, ...]:
        with self._lock:
            return tuple(
                r
                for r in self._active.values()
                if (device_id is None or r.device_id == device_id)
                and (role is None or r.role == role)
            )

    def queued(self, device_id: str) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._queues.get(device_id, OrderedDict()).keys())

    def device_kv_bytes(self, device_id: str) -> int:
        with self._lock:
            return sum(r.kv_bytes for r in self._active.values() if r.device_id == device_id)

    def snapshot(self) -> dict[str, dict[str, object]]:
        with self._lock:
            out: dict[str, dict[str, object]] = {}
            for dev_id, dev in self._devices.items():
                used = self.device_kv_bytes(dev_id)
                per_role: dict[str, dict[str, float]] = {}
                for role in self._roles.values():
                    if role.device_id != dev_id:
                        continue
                    ctxs = [r.ctx_tokens for r in self._active.values() if r.role == role.role]
                    p = predict_step(dev, role, ctxs)
                    per_role[role.role] = {
                        "np": len(ctxs),
                        "per_request_tps": p.per_request_tps if ctxs else 0.0,
                        "aggregate_tps": p.aggregate_tps if ctxs else 0.0,
                        "kv_read_fraction": p.kv_read_fraction,
                    }
                out[dev_id] = {
                    "kv_used_bytes": used,
                    "kv_usable_bytes": dev.usable_kv_bytes,
                    "kv_utilization": used / dev.usable_kv_bytes if dev.usable_kv_bytes else 0.0,
                    "queued": len(self._queues[dev_id]),
                    "roles": per_role,
                }
            return out

    # -------------------------------------------------------------- evaluation
    def _evaluate(
        self,
        role: RoleProfile,
        budget: int,
        active: Sequence[Reservation],
    ) -> tuple[AdmissionAction, BindingConstraint, str, dict[str, float | int]]:
        """Pure evaluation of admitting ``budget`` on ``role`` given ``active`` reservations."""
        dev = self._devices[role.device_id]
        new_kv = role.kv_bytes(budget)
        new_ctx = role.ctx_tokens(budget)
        dev_used = sum(r.kv_bytes for r in active if r.device_id == dev.device_id)
        role_ctxs = [r.ctx_tokens for r in active if r.role == role.role]
        np_after = len(role_ctxs) + 1
        before = predict_step(dev, role, role_ctxs)
        after = predict_step(dev, role, [*role_ctxs, new_ctx])
        metrics: dict[str, float | int] = {
            "projected_kv_bytes": dev_used + new_kv,
            "projected_np": np_after,
            "per_req": after.per_request_tps,
            "agg": after.aggregate_tps,
            "kv_frac": after.kv_read_fraction,
        }

        # Never-fits checks (device idle): REJECT rather than queue forever.
        if new_kv > dev.usable_kv_bytes:
            return (AdmissionAction.REJECT, BindingConstraint.VRAM,
                    f"request KV {new_kv}B exceeds usable device KV {dev.usable_kv_bytes}B", metrics)
        solo = predict_step(dev, role, [new_ctx])
        if dev.min_per_request_tps > 0 and solo.per_request_tps < dev.min_per_request_tps:
            return (AdmissionAction.REJECT, BindingConstraint.BANDWIDTH_PER_REQUEST,
                    f"solo decode {solo.per_request_tps:.2f} tok/s < floor "
                    f"{dev.min_per_request_tps:.2f} even on idle device", metrics)

        # Hard (capacity) blocks -> QUEUE until a release.
        if np_after > role.max_np:
            return (AdmissionAction.QUEUE, BindingConstraint.CONCURRENCY,
                    f"np {np_after} > max_np {role.max_np}", metrics)
        if dev_used + new_kv > dev.usable_kv_bytes:
            return (AdmissionAction.QUEUE, BindingConstraint.VRAM,
                    f"projected KV {dev_used + new_kv}B > usable {dev.usable_kv_bytes}B", metrics)
        if np_after in role.forbidden_nps:
            return (AdmissionAction.QUEUE, BindingConstraint.FORBIDDEN_NP,
                    f"np={np_after} is a forbidden operating point for {role.role}", metrics)

        # Soft (bandwidth) blocks -> DEFER; only meaningful with residents present.
        if role_ctxs:
            if dev.min_per_request_tps > 0 and after.per_request_tps < dev.min_per_request_tps:
                return (AdmissionAction.DEFER, BindingConstraint.BANDWIDTH_PER_REQUEST,
                        f"per-request decode would drop to {after.per_request_tps:.2f} tok/s "
                        f"< floor {dev.min_per_request_tps:.2f}", metrics)
            if after.kv_read_fraction > dev.bw_saturation_fraction:
                return (AdmissionAction.DEFER, BindingConstraint.BANDWIDTH_SATURATION,
                        f"KV-read share {after.kv_read_fraction:.3f} > saturation "
                        f"{dev.bw_saturation_fraction:.3f}", metrics)
            if dev.min_marginal_gain > 0 and before.aggregate_tps > 0:
                gain = after.aggregate_tps / before.aggregate_tps - 1.0
                if gain < dev.min_marginal_gain:
                    return (AdmissionAction.DEFER, BindingConstraint.BANDWIDTH_MARGINAL_GAIN,
                            f"marginal aggregate gain {gain:.3f} < {dev.min_marginal_gain:.3f} "
                            "(past np x context knee)", metrics)
        return AdmissionAction.ADMIT, BindingConstraint.NONE, "within VRAM and bandwidth bounds", metrics

    def _suggest_budget(self, role: RoleProfile, budget: int, active: Sequence[Reservation]) -> int | None:
        """Largest budget in ``[1, budget)`` that would ADMIT now (binary search; monotone)."""
        lo, hi, best = 1, int(budget) - 1, None
        while lo <= hi:
            mid = (lo + hi) // 2
            action = self._evaluate(role, mid, active)[0]
            if action is AdmissionAction.ADMIT:
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
        return best

    def evaluate(self, role: str, budget_tokens: int) -> AdmissionDecision:
        """Dry-run: what would ``request`` decide right now (no reservation, no queueing)."""
        with self._lock:
            return self._decide("<dry-run>", role, budget_tokens, commit=False, enqueue=False)

    def request(self, request_id: str, role: str, budget_tokens: int, *, enqueue: bool = True) -> AdmissionDecision:
        """Admit, queue, defer or reject ``request_id`` on ``role`` with ``budget_tokens``."""
        with self._lock:
            return self._decide(request_id, role, budget_tokens, commit=True, enqueue=enqueue)

    def _decide(self, request_id: str, role_name: str, budget_tokens: int, *,
                commit: bool, enqueue: bool) -> AdmissionDecision:
        role = self._roles.get(role_name)
        if role is None:
            return AdmissionDecision(AdmissionAction.REJECT, request_id, role_name, "",
                                     int(budget_tokens) if isinstance(budget_tokens, int) else 0,
                                     BindingConstraint.UNKNOWN_ROLE, f"unknown role {role_name!r}")
        if isinstance(budget_tokens, bool) or not isinstance(budget_tokens, int) or budget_tokens <= 0:
            return AdmissionDecision(AdmissionAction.REJECT, request_id, role.role, role.device_id, 0,
                                     BindingConstraint.INVALID_REQUEST,
                                     f"budget_tokens must be a positive int, got {budget_tokens!r}")
        dev = self._devices[role.device_id]
        if commit and request_id in self._active:
            raise ValueError(f"request_id {request_id!r} already active")
        queue = self._queues[dev.device_id]
        active = tuple(self._active.values())

        # FIFO fairness: a fresh request may not jump ahead of queued work on its device.
        if commit and queue and request_id not in queue:
            action, binding, reason, m = self._evaluate(role, budget_tokens, active)
            if action is AdmissionAction.ADMIT:
                action, binding, reason = (AdmissionAction.QUEUE, BindingConstraint.CONCURRENCY,
                                           "device has queued requests ahead (FIFO)")
        else:
            action, binding, reason, m = self._evaluate(role, budget_tokens, active)

        suggested = None
        if action is AdmissionAction.DEFER:
            suggested = self._suggest_budget(role, budget_tokens, active)
        queue_pos = None

        if commit and action is AdmissionAction.ADMIT:
            self._active[request_id] = Reservation(
                request_id, role.role, dev.device_id, budget_tokens,
                role.ctx_tokens(budget_tokens), role.kv_bytes(budget_tokens))
            queue.pop(request_id, None)
        elif commit and action is AdmissionAction.QUEUE:
            if not enqueue:
                pass
            elif request_id in queue:
                queue_pos = list(queue).index(request_id)
            elif len(queue) >= self._max_queue:
                action = AdmissionAction.REJECT
                reason = f"queue full ({self._max_queue}); {reason}"
            else:
                queue[request_id] = _Pending(request_id, role.role, budget_tokens, next(self._seq))
                queue_pos = len(queue) - 1

        return AdmissionDecision(
            action=action,
            request_id=request_id,
            role=role.role,
            device_id=dev.device_id,
            requested_budget_tokens=budget_tokens,
            binding_constraint=binding,
            reason=reason,
            projected_kv_bytes=int(m["projected_kv_bytes"]),
            usable_kv_bytes=dev.usable_kv_bytes,
            projected_np=int(m["projected_np"]),
            predicted_per_request_tps=float(m["per_req"]),
            predicted_aggregate_tps=float(m["agg"]),
            predicted_kv_read_fraction=float(m["kv_frac"]),
            suggested_budget_tokens=suggested,
            queue_position=queue_pos,
        )

    # -------------------------------------------------------------- lifecycle
    def cancel(self, request_id: str) -> bool:
        """Remove a queued (not yet admitted) request."""
        with self._lock:
            for q in self._queues.values():
                if q.pop(request_id, None) is not None:
                    return True
            return False

    def release(self, request_id: str) -> tuple[AdmissionDecision, ...]:
        """Release an active reservation and drain the device queue FIFO.

        Returns decisions for queued requests that were admitted as a result. Draining
        stops at the first head-of-line request that still cannot be admitted (strict
        FIFO, no starvation of large requests).
        """
        with self._lock:
            res = self._active.pop(request_id, None)
            if res is None:
                return ()
            return self._drain(res.device_id)

    def _drain(self, device_id: str) -> tuple[AdmissionDecision, ...]:
        queue = self._queues[device_id]
        admitted: list[AdmissionDecision] = []
        while queue:
            head = next(iter(queue.values()))
            role = self._roles[head.role]
            action = self._evaluate(role, head.budget_tokens, tuple(self._active.values()))[0]
            if action is not AdmissionAction.ADMIT:
                break
            admitted.append(self._decide(head.request_id, head.role, head.budget_tokens,
                                         commit=True, enqueue=True))
        return tuple(admitted)

    def clear(self) -> None:
        with self._lock:
            self._active.clear()
            for q in self._queues.values():
                q.clear()
