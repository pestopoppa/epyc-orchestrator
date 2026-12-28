"""Wave-based step executor for TaskIR plans.

Computes execution waves from step dependencies (depends_on, parallel_group),
then executes each wave with correct ordering. Only burst worker steps
(Tier C WARM) run concurrently — HOT tier models share a single EPYC CPU
and cannot overlap without contention.

Usage:
    from src.parallel_step_executor import compute_waves, StepExecutor

    waves = compute_waves(task_ir["plan"]["steps"])
    executor = StepExecutor(primitives=primitives)
    results = await executor.execute_plan(task_ir, waves)
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING

from src.security.control_tokens import neutralise_control_tokens
from src.registry.stack_priors import (
    DEFAULT_OUTPUT as DEFAULT_STACK_PRIORS,
    live_warm_worker_slots,
)

if TYPE_CHECKING:
    from src.llm_primitives import LLMPrimitives
    from src.metrics.critical_path import StepTiming
    from src.proactive_delegation import (
        ArchitectReviewService,
        IterationContext,
        SubtaskResult,
    )

logger = logging.getLogger(__name__)


def _live_burst_worker_roles(
    stack_priors_path: Path = DEFAULT_STACK_PRIORS,
) -> frozenset[str]:
    """Return live worker roles that stack priors mark as WARM burst-safe."""
    roles = frozenset(live_warm_worker_slots(stack_priors_path))
    if not roles:
        logger.debug("No stack-prior burst-worker roles available")
    return roles


BURST_WORKER_ROLES = _live_burst_worker_roles()


# ── Wave Computation ─────────────────────────────────────────────────────


@dataclass
class Wave:
    """A group of steps that can execute within the same dependency level.

    Attributes:
        index: Wave number (0-based). Wave 0 has no dependencies.
        step_ids: Step IDs in this wave.
        steps: Full step dicts from TaskIR plan.
    """

    index: int
    step_ids: list[str]
    steps: list[dict[str, Any]]


def _byte_stable_trunks() -> bool:
    """KPF-25: order fan-out prompts shared-first. Same condition as the fork
    features: INDEX on AND ``ORCHESTRATOR_PREFIX_INDEX_FORK`` in {1, auto}
    (``/props.slot_fork`` is not cheaply available in the executor path, so
    ``auto`` is accepted without it). INDEX-only (shadow window) = unchanged."""
    try:
        from src.inference import prefix_index

        return prefix_index.fork_requested()
    except Exception:  # noqa: BLE001
        return False


def _persona_system_text(persona: str) -> str | None:
    """The persona's system prompt (what ``llm_call`` would prepend), or None."""
    try:
        from src.persona_loader import get_persona_registry

        cfg = get_persona_registry().get(persona)
        return cfg.system_prompt if cfg else None
    except Exception:  # noqa: BLE001
        return None


def compute_waves(steps: list[dict[str, Any]]) -> list[Wave]:
    """Compute execution waves from step dependencies via topological sort.

    Uses Kahn's algorithm to group steps into waves by dependency level.
    Steps in the same wave have all their dependencies satisfied by
    prior waves. Steps sharing a ``parallel_group`` are merged into the
    same wave (the latest wave required by any group member).

    Args:
        steps: Plan steps from TaskIR. Each step must have an ``id`` field.
            Optional fields: ``depends_on`` (list of step IDs),
            ``parallel_group`` (string group name).

    Returns:
        Ordered list of Waves. Wave 0 has no dependencies, Wave 1 depends
        only on Wave 0 steps, etc.

    Raises:
        ValueError: If circular dependencies are detected, duplicate step
            IDs exist, or ``depends_on`` references a nonexistent step.
    """
    if not steps:
        return []

    # Build ID → step map and validate uniqueness
    step_map: dict[str, dict[str, Any]] = {}
    for step in steps:
        step_id = step.get("id", "")
        if not step_id:
            raise ValueError(f"Step missing 'id' field: {step}")
        if step_id in step_map:
            raise ValueError(f"Duplicate step ID: {step_id}")
        step_map[step_id] = step

    all_ids = set(step_map)

    # Validate depends_on references
    for step_id, step in step_map.items():
        for dep in step.get("depends_on", []):
            if dep not in all_ids:
                raise ValueError(f"Step {step_id} depends on nonexistent step {dep}")

    # Kahn's algorithm: compute in-degree and adjacency
    in_degree: dict[str, int] = {sid: 0 for sid in all_ids}
    dependents: dict[str, list[str]] = defaultdict(list)

    for step_id, step in step_map.items():
        deps = step.get("depends_on", [])
        in_degree[step_id] = len(deps)
        for dep in deps:
            dependents[dep].append(step_id)

    # Assign wave indices via BFS
    wave_index: dict[str, int] = {}
    remaining = set(all_ids)
    current_wave = 0

    while remaining:
        # Find all steps with in_degree 0 among remaining
        ready = [sid for sid in remaining if in_degree[sid] == 0]
        if not ready:
            cycle_members = ", ".join(sorted(remaining))
            raise ValueError(f"Circular dependency detected among steps: {cycle_members}")

        for sid in ready:
            wave_index[sid] = current_wave
            remaining.discard(sid)
            # Decrement in-degree for dependents
            for dep_id in dependents[sid]:
                in_degree[dep_id] -= 1

        current_wave += 1

    # Merge parallel_group members to the same wave (latest required)
    groups: dict[str, list[str]] = defaultdict(list)
    for step_id, step in step_map.items():
        pg = step.get("parallel_group")
        if pg:
            groups[pg].append(step_id)

    for group_name, member_ids in groups.items():
        max_wave = max(wave_index[sid] for sid in member_ids)
        for sid in member_ids:
            wave_index[sid] = max_wave

    # Build Wave objects
    waves_dict: dict[int, list[str]] = defaultdict(list)
    for step_id, wi in wave_index.items():
        waves_dict[wi].append(step_id)

    waves: list[Wave] = []
    for wi in sorted(waves_dict):
        sids = sorted(waves_dict[wi])  # Deterministic ordering
        waves.append(
            Wave(
                index=wi,
                step_ids=sids,
                steps=[step_map[sid] for sid in sids],
            )
        )

    return waves


# ── Step Timing Extraction ───────────────────────────────────────────────


def extract_step_timings(
    results: "list[SubtaskResult]",
    steps: list[dict[str, Any]],
) -> "list[StepTiming]":
    """Build StepTiming list from execution results and plan step definitions.

    Merges ``elapsed_seconds`` from SubtaskResult with ``depends_on`` from
    the original plan steps so that :func:`compute_critical_path` can
    determine the longest dependency chain.

    Args:
        results: Execution results (one per step) with timing data.
        steps: Original plan steps from TaskIR (carry ``depends_on``).

    Returns:
        List of StepTiming, one per result, preserving result order.
    """
    from src.metrics.critical_path import StepTiming

    deps_map: dict[str, tuple[str, ...]] = {s["id"]: tuple(s.get("depends_on", [])) for s in steps}
    return [
        StepTiming(
            step_id=r.subtask_id,
            elapsed_seconds=r.elapsed_seconds,
            depends_on=deps_map.get(r.subtask_id, ()),
        )
        for r in results
    ]


# ── Step Executor ────────────────────────────────────────────────────────


@dataclass
class StepExecutor:
    """Execute TaskIR steps in dependency-ordered waves.

    Waves execute sequentially (respecting dependencies). Within a wave:
    - Burst worker steps (WARM tier) run concurrently via asyncio.gather
    - All other steps run sequentially (HOT tier models share CPU)

    Attributes:
        primitives: LLM abstraction for inference calls.
        review_service: Optional architect review for quality gating.
        iteration_context: Optional iteration tracker (for review loops).
        max_burst_concurrent: Max concurrent burst worker calls per wave.
        burst_worker_roles: Stack-prior-derived roles safe for same-wave burst.
        step_outputs: Accumulated outputs keyed by step_id.
    """

    primitives: LLMPrimitives
    review_service: ArchitectReviewService | None = None
    iteration_context: IterationContext | None = None
    hybrid_router: Any | None = None
    max_burst_concurrent: int = 2
    burst_worker_roles: frozenset[str] = field(default_factory=_live_burst_worker_roles)
    step_outputs: dict[str, str] = field(default_factory=dict)
    # RD-10b/RD-10c: optional per-step review gate + skip counter. Default None →
    # review every step (behavior preserved). ``reviews_skipped`` lets the
    # delegator decide whether a final-aggregate review is warranted.
    should_review: Callable[[dict[str, Any]], bool] | None = None
    reviews_skipped: int = 0
    # LB-3: optional sampling + quick_mode policy resolver (task_ir, step) -> ReviewSamplingDecision
    resolve_review_policy: Callable[[dict[str, Any], dict[str, Any]], Any] | None = None
    sampling_decisions: list[dict[str, Any]] = field(default_factory=list)

    async def execute_plan(
        self,
        task_ir: dict[str, Any],
        waves: list[Wave],
        role_mapping: dict[str, str] | None = None,
    ) -> list[SubtaskResult]:
        """Execute all waves sequentially, steps within each wave by tier.

        Args:
            task_ir: Full TaskIR dict for context/objective.
            waves: Pre-computed execution waves from compute_waves().
            role_mapping: Optional actor → role name mapping.

        Returns:
            List of SubtaskResult, one per step, in plan order.
        """

        role_mapping = role_mapping or {}
        all_results: dict[str, SubtaskResult] = {}
        failed_steps: set[str] = set()

        for wave in waves:
            wave_results = await self._execute_wave(
                task_ir,
                wave,
                role_mapping,
                failed_steps,
            )
            for result in wave_results:
                all_results[result.subtask_id] = result
                if not result.success:
                    failed_steps.add(result.subtask_id)

        # Return in original plan step order
        step_order = []
        for wave in waves:
            for step in wave.steps:
                step_id = step["id"]
                if step_id in all_results:
                    step_order.append(all_results[step_id])

        return step_order

    async def _execute_wave(
        self,
        task_ir: dict[str, Any],
        wave: Wave,
        role_mapping: dict[str, str],
        failed_steps: set[str],
    ) -> list[SubtaskResult]:
        """Execute all steps in a single wave.

        Burst worker steps run concurrently; all others run sequentially.
        Steps whose dependencies failed are skipped.
        """
        from src.proactive_delegation import SubtaskResult

        results: list[SubtaskResult] = []

        # Partition steps by execution strategy
        burst_steps: list[dict[str, Any]] = []
        sequential_steps: list[dict[str, Any]] = []

        for step in wave.steps:
            # Check if any dependency failed
            deps = step.get("depends_on", [])
            if any(d in failed_steps for d in deps):
                results.append(
                    SubtaskResult(
                        subtask_id=step["id"],
                        role=role_mapping.get(step.get("actor", "worker"), "worker_general"),
                        output="",
                        success=False,
                        error="Skipped: dependency failed",
                    )
                )
                continue

            role = role_mapping.get(step.get("actor", "worker"), "worker_general")
            if role in self.burst_worker_roles:
                burst_steps.append(step)
            else:
                sequential_steps.append(step)

        # Execute sequential steps first (HOT tier, one at a time)
        for step in sequential_steps:
            role = role_mapping.get(step.get("actor", "worker"), "worker_general")
            result = await self._execute_step(task_ir, step, role)
            results.append(result)
            if result.success:
                self.step_outputs[step["id"]] = result.output

        # Execute burst worker steps concurrently
        if burst_steps:
            sem = asyncio.Semaphore(self.max_burst_concurrent)

            async def _bounded_execute(s: dict[str, Any]) -> SubtaskResult:
                r = role_mapping.get(s.get("actor", "worker"), "worker_general")
                async with sem:
                    return await self._execute_step(task_ir, s, r)

            burst_results = await asyncio.gather(
                *[_bounded_execute(s) for s in burst_steps],
                return_exceptions=True,
            )

            for step, result in zip(burst_steps, burst_results):
                if isinstance(result, Exception):
                    results.append(
                        SubtaskResult(
                            subtask_id=step["id"],
                            role=role_mapping.get(step.get("actor", "worker"), "worker_general"),
                            output="",
                            success=False,
                            error=str(result),
                        )
                    )
                else:
                    results.append(result)
                    if result.success:
                        self.step_outputs[step["id"]] = result.output

        return results

    async def _execute_step(
        self,
        task_ir: dict[str, Any],
        step: dict[str, Any],
        role: str,
    ) -> SubtaskResult:
        """Execute a single step with optional architect review.

        Args:
            task_ir: Full TaskIR for context.
            step: Step definition from plan.
            role: Resolved role name for LLM call.

        Returns:
            SubtaskResult with output and success status.
        """
        from src.proactive_delegation import SubtaskResult, ReviewDecision
        from src.proactive_delegation.worker_task_brief import append_step_worker_task_brief

        step_id = step["id"]

        # Resolve persona: explicit step field → MemRL auto-selection → None
        # Gated behind features().personas flag
        from src.features import features as _get_features

        persona = None
        if _get_features().personas:
            persona = step.get("persona") or step.get("persona_hint")
            if not persona and self.hybrid_router:
                persona = self._auto_select_persona(task_ir, step, role)

        persona_text = None
        if persona and _byte_stable_trunks():
            # KPF-25: llm_call would PREPEND the persona's system prompt, putting
            # per-step text before the shared trunk. Place it after the trunk.
            persona_text = _persona_system_text(persona)
            if persona_text is not None:
                persona = None
        prompt = self._build_step_prompt(task_ir, step, persona_text=persona_text)

        start = time.monotonic()
        try:
            output = await asyncio.to_thread(
                self.primitives.llm_call,
                append_step_worker_task_brief(prompt, step),
                role=role,
                n_tokens=1024,
                persona=persona,
            )
        except Exception as e:
            logger.warning("Step %s (%s) failed: %s", step_id, role, e)
            return SubtaskResult(
                subtask_id=step_id,
                role=role,
                output="",
                success=False,
                error=str(e),
                elapsed_seconds=time.monotonic() - start,
            )

        elapsed = time.monotonic() - start

        # Optional architect review (single pass, no iteration loop). RD-10b/RD-10c/LB-3:
        # honor the sampling/complexity gate + quick_mode tier + sticky decision cache.
        # Defaults (should_review=None, resolve_review_policy=None, cache disabled)
        # review every step -> behavior preserved.
        review_kwargs: dict[str, Any] = {}
        if self.resolve_review_policy is not None:
            policy_decision = self.resolve_review_policy(task_ir, step)
            if hasattr(policy_decision, "to_metadata"):
                meta = policy_decision.to_metadata()
                self.sampling_decisions.append(meta)
                review_kwargs["sampling_metadata"] = meta
            review_allowed = bool(getattr(policy_decision, "should_review", True))
            if getattr(policy_decision, "quick_mode", False):
                review_kwargs["quick_mode"] = True
        else:
            review_allowed = self.should_review(step) if self.should_review is not None else True
        if self.review_service is not None and not review_allowed:
            self.reviews_skipped += 1
        if self.review_service is not None and review_allowed:
            from src.proactive_delegation.semantics_serving import serving_enabled

            ctx = self.iteration_context
            signature = None
            if ctx is not None and getattr(ctx, "decision_cache_enabled", False):
                signature = ctx.subtask_signature(task_ir, step, output)
                if ctx.cached_decision(signature) == ReviewDecision.APPROVE:
                    return SubtaskResult(
                        subtask_id=step_id,
                        role=role,
                        output=output,
                        success=True,
                        elapsed_seconds=elapsed,
                    )
            try:
                review = self.review_service.review(
                    spec=task_ir,
                    subtask=step,
                    output=output,
                    **review_kwargs,
                )
                if review.decision == ReviewDecision.APPROVE:
                    output = review.approved_output or output
                    if signature is not None and ctx is not None:
                        ctx.remember_decision(signature, review.decision)
                elif review.decision == ReviewDecision.REJECT:
                    return SubtaskResult(
                        subtask_id=step_id,
                        role=role,
                        output=output,
                        success=False,
                        error=f"Rejected: {review.feedback}",
                        elapsed_seconds=elapsed,
                    )
                elif serving_enabled():
                    # EV-23: no fix loop here, so an unapproved step cannot succeed.
                    return SubtaskResult(
                        subtask_id=step_id,
                        role=role,
                        output=output,
                        success=False,
                        error=f"Not approved ({review.decision.value}): {review.feedback}",
                        elapsed_seconds=elapsed,
                    )
                # REQUEST_CHANGES and ESCALATE: accept output as-is in parallel mode
                # (full iteration loop is in ProactiveDelegator's sequential path)
            except Exception as e:
                logger.warning("Review failed for step %s: %s", step_id, e)
                if serving_enabled():
                    return SubtaskResult(
                        subtask_id=step_id,
                        role=role,
                        output=output,
                        success=False,
                        error=f"Review failed: {e}",
                        elapsed_seconds=elapsed,
                    )

        return SubtaskResult(
            subtask_id=step_id,
            role=role,
            output=output,
            success=True,
            elapsed_seconds=elapsed,
        )

    def _build_step_prompt(
        self,
        task_ir: dict[str, Any],
        step: dict[str, Any],
        *,
        persona_text: str | None = None,
    ) -> str:
        """Build prompt for a step, injecting context from prior steps.

        Includes outputs from steps listed in ``step['inputs']`` that
        were completed in earlier waves.

        With ``ORCHESTRATOR_PREFIX_INDEX`` and ``_FORK`` on (KPF-25) the prompt is ordered
        shared-first, so the steps of a wave share a byte-identical trunk the
        server can fork from: objective, prior context (input keys sorted),
        then the per-step persona, task and expected outputs. Flag off: the
        original order, byte for byte.
        """
        parts: list[str] = []
        objective = task_ir.get("objective", "")
        action = step.get("action", "")
        stable = _byte_stable_trunks()

        task_part = f"## Task\n{action}"
        if not stable:
            parts.append(task_part)

        if objective:
            parts.append(f"## Overall Objective\n{objective}")

        # Inject context from prior step outputs
        inputs = step.get("inputs", [])
        if stable:
            inputs = sorted(inputs, key=str)
        context_parts: list[str] = []
        for input_key in inputs:
            if input_key in self.step_outputs:
                # CT-12.3c: prior step outputs are model text; break control-token spellings.
                output = neutralise_control_tokens(str(self.step_outputs[input_key]))
                context_parts.append(f"### Output from {input_key}\n{output}")
        if context_parts:
            parts.append("## Prior Context\n" + "\n\n".join(context_parts))

        if stable:
            if persona_text:
                parts.append(persona_text.strip())
            parts.append(task_part)

        # Expected outputs
        outputs = step.get("outputs", [])
        if outputs:
            parts.append("## Expected Outputs\n" + ", ".join(outputs))

        return "\n\n".join(parts)

    def _auto_select_persona(
        self,
        task_ir: dict[str, Any],
        step: dict[str, Any],
        role: str,
    ) -> str | None:
        """Auto-select persona via MemRL Q-values for this (role, task_type) combo.

        Queries the HybridRouter's retriever for persona-related episodes,
        picks the highest Q-value persona above the confidence threshold.

        Returns:
            Persona name if confident match found, None otherwise.
        """
        try:
            retriever = self.hybrid_router.retriever
            task_type = task_ir.get("task_type", "chat")
            action_desc = step.get("action", "")[:100]
            query_ir = {
                "task_type": task_type,
                "objective": action_desc,
            }
            results = retriever.retrieve_for_routing(query_ir)
            if not results:
                return None

            # Filter for persona actions (format: "persona:{name}")
            persona_results = [r for r in results if r.memory.action.startswith("persona:")]
            if not persona_results:
                return None

            # Pick highest Q-value above threshold
            best = max(persona_results, key=lambda r: r.q_value)
            if best.q_value >= 0.6:
                persona_name = best.memory.action.removeprefix("persona:")
                logger.debug(
                    "Auto-selected persona %s (Q=%.2f) for step %s",
                    persona_name,
                    best.q_value,
                    step.get("id", "?"),
                )
                return persona_name
        except Exception as exc:
            logger.debug("Persona auto-selection failed: %s", exc)
        return None
