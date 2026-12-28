"""Opt-in, role-local prefix placement for sibling fan-out calls.

Placement enables shared-prefix kernels when the backend provides them; it does
not assert that a server implements shared attention. Unsupported dispatchers
retain ownership of their topology and are left unchanged.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from copy import copy
from dataclasses import dataclass
from typing import Any

from src.parallel_step_executor import StepExecutor
from src.proactive_delegation.paged_tail_cow import FreshnessVerifier

logger = logging.getLogger(__name__)
STABLE_PREFIX_DELIMITER = "\n<!-- stable-prefix-end -->\n"


def compute_prefix_hash(
    prompt: str,
    prefix_chars: int = 1024,
    *,
    delimiter: str = STABLE_PREFIX_DELIMITER,
) -> str:
    """SHA-256 of exact prefix bytes, or all text before an explicit delimiter.

    No whitespace or Unicode normalization: cache reuse requires identical bytes.
    The delimiter is a hashing convention only; prompts are never rewritten.
    """
    if prefix_chars <= 0 or not delimiter:
        raise ValueError("prefix_chars must be positive and delimiter nonempty")
    prefix = prompt.split(delimiter, 1)[0] if delimiter in prompt else prompt[:prefix_chars]
    return hashlib.sha256(prefix.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PrefixGrouping:
    """Assignments in input order; batch numbers delimit capacity overflow."""

    servers: tuple[str, ...]
    batches: tuple[int, ...]
    telemetry: dict[str, Any]


def group_subtasks_by_prefix(
    subtasks: Sequence[Mapping[str, Any]],
    servers: Sequence[str],
    max_slots_per_server: int | Mapping[str, int] = 2,
) -> PrefixGrouping:
    """Pack each first-seen prefix together; balance groups by current load.

    Each subtask supplies its actual ``prompt``. Overflow uses another server,
    then a new capacity batch. Never move tasks between logical model roles.
    shared_prefix_fraction is the fraction of tasks in non-singleton groups.
    """
    if len(set(servers)) != len(servers):
        raise ValueError("servers must be unique physical endpoints")
    capacities = {
        server: (
            max_slots_per_server[server]
            if isinstance(max_slots_per_server, Mapping)
            else max_slots_per_server
        )
        for server in servers
    }
    if any(not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in capacities.values()):
        raise ValueError("server slot capacities must be positive integers")
    if subtasks and not servers:
        raise ValueError("nonempty subtasks require servers")
    groups: dict[str, list[int]] = {}
    for i, task in enumerate(subtasks):
        groups.setdefault(compute_prefix_hash(task["prompt"]), []).append(i)
    assignments = [""] * len(subtasks)
    batches = [0] * len(subtasks)
    load = dict.fromkeys(servers, 0)
    batch = 0
    cursor = 0
    for indices in groups.values():
        remaining = list(indices)
        while remaining:
            available = [s for s in servers if load[s] < capacities[s]]
            if not available:
                batch += 1
                load = dict.fromkeys(servers, 0)
                available = list(servers)
            server = min(
                available,
                key=lambda s: (load[s] / capacities[s], (servers.index(s) - cursor) % len(servers)),
            )
            count = min(len(remaining), capacities[server] - load[server])
            for i in remaining[:count]:
                assignments[i] = server
                batches[i] = batch
            del remaining[:count]
            load[server] += count
            cursor = (servers.index(server) + 1) % len(servers)
    total = len(subtasks)
    return PrefixGrouping(
        tuple(assignments),
        tuple(batches),
        {
            "total_subtasks": total,
            "distinct_prefix_groups": len(groups),
            "shared_prefix_fraction": sum(len(g) for g in groups.values() if len(g) > 1) / total
            if total
            else 0.0,
            "server_assignments": [
                {"subtask_id": task.get("id", i), "server": assignments[i], "batch": batches[i]}
                for i, task in enumerate(subtasks)
            ],
            "server_counts": dict(Counter(assignments)),
        },
    )


class PrefixGroupedStepExecutor(StepExecutor):
    """Group only burst-safe steps within a dependency wave and model role.

    Request-local copies pin the primitives' backend map without mutating shared
    pools. Physical server semaphores also bound calls across capacity batches.
    Existing admission, inference, prompt construction and review paths remain.
    """

    def __init__(self, *args, freshness_verifier: FreshnessVerifier | None = None, **kwargs):
        """Optionally scope each pinned dispatch with a verifier context manager.

        The verifier takes the step ID and selected physical endpoint.
        """
        super().__init__(*args, **kwargs)
        self._freshness_verifier = freshness_verifier

    async def _execute_wave(self, task_ir, wave, role_mapping, failed_steps):
        from src.backends.round_robin import RoundRobinBackend, _extract_backend_url

        self._prefix_placements = {}
        self._prefix_semaphores = {}
        by_role: dict[str, list[dict[str, Any]]] = {}
        dispatch_order = {}
        for step in wave.steps:
            role = role_mapping.get(step.get("actor", "worker"), "worker_general")
            if role in self.burst_worker_roles and not any(
                dep in failed_steps for dep in step.get("depends_on", [])
            ):
                by_role.setdefault(role, []).append(step)
        for role, steps in by_role.items():
            pool = getattr(self.primitives, "_backends", {}).get(role)
            # Do not bypass ConcurrencyAwareBackend/fleet region-lock scheduling.
            if not isinstance(pool, RoundRobinBackend):
                continue
            with pool._lock:
                children = list(pool._backends)
            endpoints = {}
            capacities = {}
            for child in children:
                url = _extract_backend_url(child, "")
                inner = getattr(child, "backend", None) or getattr(child, "_backend", child)
                slots = getattr(getattr(inner, "config", None), "num_slots", 1)
                if not url or url in endpoints:
                    break
                endpoints[url] = child
                capacities[url] = slots
            else:
                prompts = [
                    {"id": s["id"], "prompt": self._build_step_prompt(task_ir, s)} for s in steps
                ]
                grouping = group_subtasks_by_prefix(prompts, list(endpoints), capacities)
                logger.info("prefix_group_dispatch %s", {"role": role, **grouping.telemetry})
                prefix_order = {}
                for step, prompt, url in zip(steps, prompts, grouping.servers):
                    key = compute_prefix_hash(prompt["prompt"])
                    prefix_order.setdefault(key, len(prefix_order))
                    dispatch_order[id(step)] = (role, prefix_order[key])
                    # Retain the round-robin interface and its fit checks, narrowing
                    # only this call's candidate list to the selected endpoint.
                    pinned = RoundRobinBackend(
                        [endpoints[url]],
                        role=pool._role,
                        prefix_len_router=pool._prefix_len_router,
                        context_limit_resolver=pool._context_limit_resolver,
                    )
                    self._prefix_placements[id(step)] = pinned
                    self._prefix_placements[(id(step), "url")] = url
                    sem = self._prefix_semaphores.setdefault(
                        url, asyncio.Semaphore(capacities[url])
                    )
                    self._prefix_placements[(id(step), "semaphore")] = sem
        if dispatch_order:
            wave = copy(wave)
            wave.steps = sorted(wave.steps, key=lambda s: dispatch_order.get(id(s), ("", -1)))
        return await super()._execute_wave(task_ir, wave, role_mapping, failed_steps)

    async def _execute_step(self, task_ir, step, role):
        pinned = self._prefix_placements.get(id(step))
        if pinned is None:
            return await super()._execute_step(task_ir, step, role)
        local = copy(self)
        local.reviews_skipped = 0
        local.primitives = copy(self.primitives)
        local.primitives._backends = {**self.primitives._backends, role: pinned}
        urls = getattr(self.primitives, "server_urls", None)
        if isinstance(urls, dict):
            # Admission, health tracking and region locks must see the same
            # endpoint as the narrowed backend, rather than the pool primary.
            local.primitives.server_urls = {
                **urls,
                role: self._prefix_placements[(id(step), "url")],
            }
        async with self._prefix_placements[(id(step), "semaphore")]:
            if self._freshness_verifier is None:
                result = await StepExecutor._execute_step(local, task_ir, step, role)
            else:
                with self._freshness_verifier(
                    step["id"], self._prefix_placements[(id(step), "url")]
                ):
                    result = await StepExecutor._execute_step(local, task_ir, step, role)
        self.reviews_skipped += local.reviews_skipped
        return result
