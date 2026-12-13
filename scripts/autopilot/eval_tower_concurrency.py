"""Eval fan-out concurrency policy ladder (ARCH-1 split from ``eval_tower``).

Degraded-reason contract: every place the ladder falls back to a conservative
width because it could not probe something calls ``_note_degraded``, which logs
a WARNING and records the reason. ``decide_eval_concurrency`` returns the width
together with those reasons. A policy answer (the matrix says no) is not a
degradation.

Dependencies that callers and tests override on ``eval_tower`` are injected as
keyword arguments by the wrappers there.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

import httpx

log = logging.getLogger("autopilot.eval")

_DEGRADED = threading.local()


def _note_degraded(reason: str, *, warn: bool = True) -> None:
    if warn:
        log.warning("eval fan-out DEGRADED: %s", reason)
    sink = getattr(_DEGRADED, "reasons", None)
    if sink is not None:
        sink.append(reason)


@dataclass(frozen=True)
class ConcurrencyDecision:
    width: int
    degraded_reason: str | None = None


def decide_eval_concurrency(
    roles: Sequence[str] | None = None,
    *,
    ladder: Callable[..., int] | None = None,
) -> ConcurrencyDecision:
    """Run the ladder and return its width plus any degraded reasons."""
    previous = getattr(_DEGRADED, "reasons", None)
    reasons: list[str] = []
    _DEGRADED.reasons = reasons
    try:
        width = (ladder or _eval_concurrency)(roles)
    finally:
        _DEGRADED.reasons = previous
    return ConcurrencyDecision(width, "; ".join(reasons) or None)


# Concurrent fan-out for sentinel/pool evaluations.
#
# Default behavior (J6/WP-7): matrix-aware topology safe-N from the bottleneck
# role (`AUTOPILOT_EVAL_BOTTLENECK_ROLE`, default "frontdoor"). The topology
# cap is the physical ceiling, and the same-role contention matrix must be
# certified fresh + ALLOW for background/eval traffic before the default rises
# above serial. Missing/stale/invalid matrix evidence fails closed to 1.
#
# Operators can still override via `AUTOPILOT_EVAL_CONCURRENCY=N`. The env
# override always wins, even over the topology/matrix cap, because some
# test/diag paths intentionally exceed it (e.g. WP-3 migration smoke tests).
#
def _live_role_ports(numa_config: dict, role: str) -> set[int]:
    instances = ((numa_config or {}).get(role) or {}).get("instances") or []
    live_ports: set[int] = set()
    for entry in instances:
        if not entry or len(entry) < 2:
            continue
        try:
            port = int(entry[1])
        except (TypeError, ValueError):
            continue
        try:
            resp = httpx.get(f"http://localhost:{port}/health", timeout=0.5)
            if resp.status_code == 200:
                live_ports.add(port)
        except Exception:
            continue
    return live_ports


def _iso_within_days(value: str, days: int) -> bool:
    if not value:
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    age_s = (datetime.now(timezone.utc) - parsed.astimezone(timezone.utc)).total_seconds()
    return 0 <= age_s <= days * 86400


def _same_role_certification_allows_eval_fanout(
    role: str, *, matrix: object, numa_config: dict, live_role_ports: Callable[..., set[int]] = _live_role_ports
) -> bool:
    try:
        from src.scheduling.contention import (
            MATRIX_STALENESS_DAYS,
            PairDecision,
            TrafficClass,
            pair_policy,
            role_topology_fingerprint,
        )
    except Exception as exc:
        _note_degraded(f"certification_import_failed role={role}: {exc!r}")
        return False

    get_cert = getattr(matrix, "get_same_role_certification", None)
    cert = get_cert(role) if callable(get_cert) else None
    if cert is None or getattr(cert, "verdict", "") != "allow":
        return False
    if pair_policy(role, role, TrafficClass.BACKGROUND, matrix=matrix) != PairDecision.ALLOW:
        return False
    if not _iso_within_days(str(getattr(cert, "measured_at", "")), MATRIX_STALENESS_DAYS):
        return False

    live_ports = live_role_ports(numa_config, role)
    if not live_ports:
        return False
    certified_ports = set(getattr(cert, "live_ports", ()) or ())
    if certified_ports and certified_ports != live_ports:
        return False
    role_hash = role_topology_fingerprint(numa_config, role, live_ports=live_ports)
    return role_hash == getattr(cert, "topology_hash", "")


# Reference certified safe-N: frontdoor=3, ingest_long_context=3,
# vision_escalation=3, worker_general=1, architect_general=1, worker_vision=1.
# (Historical labels: architect_general here was the :8083 27B, which serves
# architect_critic since the 2026-09-27 ARCHITECT SWAP.)
def _same_role_matrix_allows_eval_fanout(
    role: str,
    *,
    certification_allows: Callable[..., bool] = _same_role_certification_allows_eval_fanout,
) -> bool:
    try:
        from scripts.server.stack_numa import NUMA_CONFIG  # type: ignore[import-not-found]
        from src.scheduling.contention import (
            MatrixStatus,
            PairDecision,
            TrafficClass,
            load_contention_matrix,
            matrix_status,
            pair_policy,
            topology_fingerprint_for_matrix,
        )

        matrix = load_contention_matrix()
        current_hash = topology_fingerprint_for_matrix(NUMA_CONFIG, matrix)
        status = matrix_status(current_topology_hash=current_hash)
        if status == MatrixStatus.OK:
            return (
                pair_policy(role, role, TrafficClass.BACKGROUND, matrix=matrix)
                == PairDecision.ALLOW
            )
        if status != MatrixStatus.STALE:
            return False
        return certification_allows(
            role,
            matrix=matrix,
            numa_config=NUMA_CONFIG,
        )
    except Exception as exc:
        _note_degraded(f"contention_matrix_probe_failed role={role}: {exc!r}")
        return False


def _runtime_facts_stack_numa_mode() -> str | None:
    """Return the mode only when the canonical reader accepts the fleet lineup."""
    try:
        from scripts.server.runtime_facts_manifest import (
            read_runtime_stack_numa_mode,
            read_runtime_stack_selected_servers,
            runtime_facts_manifest_path,
        )
    except Exception:
        return None

    try:
        servers = read_runtime_stack_selected_servers()
        mode = read_runtime_stack_numa_mode() if servers else None
    except Exception:
        mode = None
    if mode:
        return mode

    try:
        manifest_present = runtime_facts_manifest_path().exists()
    except Exception:
        manifest_present = False
    if manifest_present:
        log.warning(
            "runtime-facts manifest rejected (fail-closed); "
            "falling back to ORCHESTRATOR_STACK_NUMA_MODE/NUMA_CONFIG",
        )
    return None


# Sentinel for "the stack NUMA mode governing eval fan-out could not be
# determined". It is deliberately NOT a member of VALID_STACK_NUMA_MODES so it
# can never be mistaken for a declared mode.
_EVAL_FANOUT_UNKNOWN_MODE = "unknown"


def _valid_stack_numa_modes() -> frozenset[str]:
    """The launcher's stack NUMA-mode vocabulary, read from its owner.

    ``scripts/server/stack_numa_mode.py`` is the single definition (and it is
    what ``orchestrator_stack.py --numa-mode`` validates against). Imported
    lazily so this module stays import-safe outside the orchestrator tree; the
    literal is a last-resort mirror, not a second source of truth.

    NOTE: ``half`` is NOT a mode. It is a cpu_shape_class (stack_numa.py
    ``_SHAPE_CLASSES``). On the current 1-full + 2-halves fleet the halves are
    the "quarter" (non-full sibling) instances in MODE terms.
    """
    try:
        from scripts.server.stack_numa_mode import (  # type: ignore[import-not-found]
            VALID_STACK_NUMA_MODES,
        )

        return frozenset(VALID_STACK_NUMA_MODES)
    except Exception:
        return frozenset({"full", "quarter", "both"})


def _resolve_stack_numa_mode_for_fanout(raw: object) -> tuple[str, str]:
    """Classify a raw stack NUMA mode into ``(mode, reason)`` for fan-out sizing.

    ``mode`` is a member of ``VALID_STACK_NUMA_MODES`` when the value is
    recognised, otherwise ``_EVAL_FANOUT_UNKNOWN_MODE``. ``reason`` is one of
    ``declared`` / ``unset`` / ``unrecognised``.

    This exists so "I could not tell what the fleet is" is a STRUCTURAL result
    rather than an implicit fall-through. The predecessor was
    ``str(mode or "").strip().lower() == "quarter"``: an equality test against
    one mode whose else-branch silently absorbed ``full``, ``both``, unset AND
    typos into the same conservative answer, so a fan-out of 1 could not be
    distinguished from a fan-out of 1 that means "unknown fleet".
    """
    text = "" if raw is None else str(raw).strip().lower()
    if not text:
        return (_EVAL_FANOUT_UNKNOWN_MODE, "unset")
    if text in _valid_stack_numa_modes():
        return (text, "declared")
    return (_EVAL_FANOUT_UNKNOWN_MODE, "unrecognised")


def _full_first_live_concurrency(live_regions: Sequence[frozenset[str]], topology_cap: int) -> int:
    """Largest disjoint live set reachable under the dispatcher's full-first policy.

    Instance 0 is the full instance by NUMA_CONFIG convention, so it is always
    accepted first and everything overlapping it is excluded — which is why the
    result is 1 whenever the full instance is live and covers every region.
    Bounded by ``topology_cap`` (``compute_max_safe_concurrency``).
    """
    if topology_cap <= 1 or not live_regions:
        return 1

    accepted_union: set[str] = set(live_regions[0])
    live_cap = 1
    for regions in sorted(
        live_regions[1:],
        key=lambda r: (bool(accepted_union & r), sorted(r)),
    ):
        if not regions or accepted_union & regions:
            continue
        accepted_union |= regions
        live_cap += 1
        if live_cap >= topology_cap:
            break
    return max(1, min(topology_cap, live_cap))


def _live_safe_concurrency(
    role: str,
    topology_cap: int,
    *,
    live_role_ports: Callable[..., set[int]] = _live_role_ports,
    runtime_mode: Callable[[], str | None] = _runtime_facts_stack_numa_mode,
) -> int:
    """Bound eval fan-out by the currently reachable role instances.

    Static topology can say a role is safe at N>1 while the live stack is
    intentionally launched in full-only mode. In that case, concurrent evals
    pile onto one llama-server and can corrupt evidence with 5xx/timeouts.

    Per-mode semantics (modes: ``full`` / ``quarter`` / ``both``):
      * ``quarter`` — the full instance is NOT launched, so the full-first
        dispatcher policy has nothing to bind to and the ceiling is the largest
        disjoint subset of the LIVE instances. Deliberately not bounded by
        ``topology_cap``, which models full-first.
      * ``full`` — only the full instance is live; one live instance, cap 1.
      * ``both`` — full AND siblings live; full-first binds, so the cap is the
        ``topology_cap``-bounded greedy from the full instance.
      * unset / unrecognised — the conservative ``both`` bound is used, but it
        is reported LOUDLY (see below), because a cap of 1 that means "could
        not determine the fleet mode" is otherwise indistinguishable from a cap
        of 1 that means "one usable slot". WP-14's fail-closed value is kept;
        only its silence is removed.
    """
    if os.environ.get("AUTOPILOT_EVAL_REQUIRE_LIVE_FLEET", "1") == "0":
        return topology_cap
    try:
        from scripts.server.stack_numa import NUMA_CONFIG  # type: ignore[import-not-found]
        from src.runtime.instance_topology import cpu_list_to_regions
        from src.runtime.instance_topology import compute_max_disjoint_live_concurrency
    except Exception as exc:
        _note_degraded(f"live_fleet_import_failed role={role}: {exc!r}")
        return 1

    numa_role = role
    instances = ((NUMA_CONFIG or {}).get(numa_role) or {}).get("instances") or []
    if not instances:
        # Alias roles (e.g. coder_escalation -> architect_critic :8083,
        # worker_explore -> frontdoor :8070) share a NUMA_CONFIG host port.
        try:
            from src.registry.stack_priors_reader import (
                live_stack_role_records,
                stack_prior_serving,
            )

            alias_rec = live_stack_role_records().get(role)
            server_role = (
                str(stack_prior_serving(alias_rec).get("server_role") or "").strip()
                if alias_rec
                else ""
            )
            if server_role and server_role in (NUMA_CONFIG or {}):
                numa_role = server_role
                instances = ((NUMA_CONFIG or {}).get(numa_role) or {}).get("instances") or []
        except Exception:
            pass
    if not instances:
        _note_degraded(f"no_configured_instances role={role}")
        return 1

    live_regions: list[frozenset[str]] = []
    live_ports = live_role_ports(NUMA_CONFIG, numa_role)
    for entry in instances:
        if not entry or len(entry) < 2:
            continue
        try:
            port = int(entry[1])
        except (TypeError, ValueError):
            continue
        if port not in live_ports:
            continue
        live_regions.append(cpu_list_to_regions(str(entry[0])))

    if not live_regions:
        _note_degraded(f"no_live_instances role={role}")
        return 1
    if len(live_regions) == 1:
        # Single live instance: for CPU roles the cap is 1 by construction, but
        # pure-GPU multi-slot lanes (-np N) serve up to N requests concurrently
        # on that single process without NUMA contention.
        gpu_slots = _gpu_lane_slots(role)
        if gpu_slots > 1:
            return max(1, min(topology_cap, gpu_slots))
        return 1

    raw_stack_numa_mode = runtime_mode()
    if raw_stack_numa_mode is None:
        raw_stack_numa_mode = os.environ.get("ORCHESTRATOR_STACK_NUMA_MODE")
    stack_numa_mode, mode_reason = _resolve_stack_numa_mode_for_fanout(raw_stack_numa_mode)

    if stack_numa_mode == "quarter":
        return compute_max_disjoint_live_concurrency(
            NUMA_CONFIG,
            role,
            live_ports=live_ports,
        )

    bounded = _full_first_live_concurrency(live_regions, topology_cap)

    if stack_numa_mode == _EVAL_FANOUT_UNKNOWN_MODE:
        # FAIL LOUD. The value returned is still the conservative full-first
        # bound (WP-14 fail-closed), but an undetermined mode is a
        # misconfiguration, not a measurement, and it silently costs fan-out.
        _note_degraded(f"stack_numa_mode_{mode_reason} role={role}", warn=False)
        try:
            disjoint = compute_max_disjoint_live_concurrency(
                NUMA_CONFIG, role, live_ports=live_ports
            )
        except Exception:
            disjoint = bounded
        log.error(
            "eval fan-out: stack NUMA mode %s (raw=%r); role=%r holding the "
            "conservative full-first bound N=%d while the largest disjoint LIVE "
            "subset is %d (live ports %s). This N means 'could not determine the "
            "fleet mode', NOT a measured slot ceiling — set "
            "ORCHESTRATOR_STACK_NUMA_MODE to one of %s or repair the "
            "runtime-facts manifest.",
            mode_reason,
            raw_stack_numa_mode,
            role,
            bounded,
            disjoint,
            sorted(live_ports),
            "/".join(sorted(_valid_stack_numa_modes())),
        )

    return bounded


def _gpu_lane_slots(role: str) -> int:
    """Parallel slots (``-np N``) of a pure-GPU single-instance lane, else 1.

    Instance-count topology caps a one-instance GPU lane at 1 even though the
    server decodes ``slots`` requests concurrently on the same device.
    """
    try:
        from src.registry.stack_priors_reader import (
            live_stack_role_records,
            stack_prior_gpu_device,
            stack_prior_serving,
        )

        record = live_stack_role_records().get(role)
        if not record or not stack_prior_gpu_device(record):
            return 1
        return max(1, int(stack_prior_serving(record).get("slots") or 1))
    except Exception as exc:
        _note_degraded(f"gpu_lane_slots_probe_failed role={role}: {exc!r}")
        return 1


def _eval_concurrency(
    roles: Sequence[str] | None = None,
    *,
    matrix_allows: Callable[[str], bool] = _same_role_matrix_allows_eval_fanout,
    live_safe: Callable[[str, int], int] = _live_safe_concurrency,
) -> int:
    raw = os.environ.get("AUTOPILOT_EVAL_CONCURRENCY")
    if raw is not None:
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            log.warning("Invalid AUTOPILOT_EVAL_CONCURRENCY=%r; using topology default", raw)

    role_candidates = [str(r).strip() for r in (roles or []) if str(r).strip()]
    if not role_candidates:
        role_candidates = [os.environ.get("AUTOPILOT_EVAL_BOTTLENECK_ROLE", "frontdoor")]

    try:
        from src.runtime.instance_topology import max_safe_concurrency
    except Exception as exc:
        _note_degraded(f"topology_import_failed: {exc!r}")
        return 1

    caps: list[int] = []
    for role in role_candidates:
        try:
            topology_cap = max(1, max_safe_concurrency(role), _gpu_lane_slots(role))
            if not matrix_allows(role):
                caps.append(1)
                continue
            caps.append(live_safe(role, topology_cap))
        except Exception as exc:
            _note_degraded(f"concurrency_probe_failed role={role}: {exc!r}")
            caps.append(1)
    return max(1, min(caps or [1]))


def _eval_scoring_concurrency(generation_workers: int) -> int:
    """Width of the client-side SCORING pool for the ``_eval_batch`` workers>1 path.

    Scoring for suites like HE-R+ (code_execution) is pure client CPU — the scorer
    subprocesses a sandbox — so it does NOT consume the inference fan-out budget
    that caps generation at ``_eval_concurrency``. Decoupling lets scoring run
    wider than the topology-derived generation width so a scoring-bound suite stops
    idling the serving fleet.

    Default: ``min(16, os.cpu_count() // 12)``, but never below the generation
    width so the pipeline can never be narrower than the pre-split single-pool
    executor. Operators override via ``AUTOPILOT_EVAL_SCORING_CONCURRENCY`` (also
    floored at the generation width — this env raises scoring throughput, it does
    not change the inference-contention-capped generation width).
    """
    gen = max(1, int(generation_workers))
    raw = os.environ.get("AUTOPILOT_EVAL_SCORING_CONCURRENCY", "").strip()
    if raw:
        try:
            override = int(raw)
        except ValueError:
            log.warning(
                "Invalid AUTOPILOT_EVAL_SCORING_CONCURRENCY=%r; using default",
                raw,
            )
        else:
            return max(gen, override)
    cpu = os.cpu_count() or 1
    default = min(16, max(1, cpu // 12))
    return max(gen, default)
