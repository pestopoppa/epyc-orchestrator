#!/usr/bin/env python3
"""Dispatcher for hierarchical local-agent orchestration.

This module reads TaskIR JSON and routes work to appropriate models
based on the model registry configuration.

Usage:
    from src.dispatcher import Dispatcher

    dispatcher = Dispatcher()
    result = dispatcher.dispatch(task_ir)
    # result contains routing decisions and generated commands
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, TYPE_CHECKING

from src.registry_loader import RegistryLoader, RoleConfig
from src.roles import Role, chain_name_to_role
from src.task_ir import canonicalize_task_ir

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from orchestration.repl_memory.progress_logger import ProgressLogger
    from orchestration.repl_memory.retriever import HybridRouter


@dataclass
class StepExecution:
    """Execution plan for a single step."""

    step_id: str
    actor: str
    action: str
    role_config: RoleConfig | None
    command: str
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    parallel_group: str | None = None


@dataclass
class DispatchResult:
    """Result of dispatching a TaskIR."""

    task_id: str
    timestamp: str
    roles_used: list[str]
    steps: list[StepExecution]
    routing_strategy: str = "rules"  # "learned" or "rules"
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    context_route: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        out: dict[str, Any] = {
            "task_id": self.task_id,
            "timestamp": self.timestamp,
            "roles_used": self.roles_used,
            "routing_strategy": self.routing_strategy,
            "steps": [
                {
                    "step_id": s.step_id,
                    "actor": s.actor,
                    "action": s.action,
                    "role": s.role_config.name if s.role_config else None,
                    "command": s.command,
                    "inputs": s.inputs,
                    "outputs": s.outputs,
                    "depends_on": s.depends_on,
                    "parallel_group": s.parallel_group,
                }
                for s in self.steps
            ],
            "warnings": self.warnings,
            "errors": self.errors,
        }
        if self.context_route is not None:
            out["context_route"] = self.context_route
        return out


class DispatchError(Exception):
    """Error during dispatch."""

    pass


class Dispatcher:
    """Dispatch TaskIR to appropriate models and generate execution plans."""

    # Map TaskIR agent roles to registry role names.
    #
    # Generic chain names and enum-backed aliases resolve through
    # Role.from_string() / chain_name_to_role(); this table keeps only the
    # special spellings that are not already canonicalized elsewhere.
    ROLE_MAPPING = {
        "docwriter": "worker_general",
        "math": "worker_math",
        "vision": "worker_vision",
        "draft": "draft_qwen25_coder",
        # Document processing roles
        "doc": "document_formalizer",
        "document": "document_formalizer",
        "document_formalizer": "document_formalizer",
        "ocr": "document_formalizer",
        # Input formalizer (MathSmith-8B)
        "formalizer": "formalizer",
        "formalize": "formalizer",
        # Image generation (virtual role — execution lives in the Hermes plugin)
        "image": "image_worker",
        "image_worker": "image_worker",
        "generate_image": "image_worker",
        "image_generate": "image_worker",
    }

    def __init__(
        self,
        registry: RegistryLoader | None = None,
        validate_paths: bool = True,
        progress_logger: "ProgressLogger | None" = None,
        hybrid_router: "HybridRouter | None" = None,
        prefix_len_router: Any = None,
        context_limit_resolver: Any = None,
    ):
        """Initialize the dispatcher.

        Args:
            registry: Pre-loaded registry. Loads default if None.
            validate_paths: Validate model paths exist.
            progress_logger: Optional ProgressLogger for MemRL integration.
            hybrid_router: Optional HybridRouter for learned routing.
            prefix_len_router: Optional PrefixLenRouter for RTG-W27 length/prefix routing.
            context_limit_resolver: Optional ContextLimitResolver for per-slot n_ctx facts.
        """
        self.registry = registry or RegistryLoader(
            validate_paths=validate_paths, allow_missing=True
        )
        self.progress_logger = progress_logger
        self.hybrid_router = hybrid_router
        self.prefix_len_router = prefix_len_router
        self.context_limit_resolver = context_limit_resolver
        self._warnings: list[str] = []
        self._errors: list[str] = []
        self._routing_strategy: str = "rules"  # Track last routing strategy

    def resolve_context_route(
        self,
        task_ir: dict[str, Any],
        primary_role: str,
        *,
        fallback_roles: list[str] | None = None,
        role_urls: dict[str, list[str]] | None = None,
    ) -> Any:
        """Evaluate pre-call fit + SMG prefix-hash affinity across heterogeneous slots.

        Returns a ``RouteDecision`` when ``features().prefix_len_router`` is on
        and at least one slot has a known ``n_ctx``; otherwise returns ``None``.
        """
        from src.backends.prefix_len_router import (
            SlotCandidate,
            extract_request_max_tokens,
            extract_request_prompt_text,
            extract_request_prompt_tokens,
            get_prefix_len_router,
            prefix_len_router_enabled,
        )

        if not prefix_len_router_enabled():
            return None

        from src.backends.context_limits import (
            context_overflow_roles,
            get_context_limit_resolver,
            split_urls,
        )

        resolver = self.context_limit_resolver or get_context_limit_resolver()
        router = self.prefix_len_router or get_prefix_len_router()

        ordered_roles = [primary_role]
        for fb in (fallback_roles if fallback_roles is not None else context_overflow_roles()):
            if fb and fb not in ordered_roles:
                ordered_roles.append(fb)

        candidates: list[SlotCandidate] = []
        any_known_limit = False
        for tier_idx, cand_role in enumerate(ordered_roles):
            if role_urls is not None and cand_role in role_urls:
                urls = list(role_urls[cand_role])
            else:
                urls = resolver.urls_for_role(cand_role)
            if not urls and cand_role in self.registry.roles:
                urls = split_urls(f"role://{cand_role}")
            for priority, url in enumerate(urls):
                limit = (
                    resolver.limit_for_url(url)
                    if url.startswith(("http://", "https://"))
                    else None
                )
                n_ctx = limit.per_request_n_ctx if limit is not None else None
                if n_ctx is not None:
                    any_known_limit = True
                max_conc = (limit.total_slots or 1) if limit is not None else 1
                candidates.append(
                    SlotCandidate(
                        instance_id=url,
                        role=cand_role,
                        n_ctx=n_ctx,
                        url=url,
                        tier=tier_idx,
                        priority=priority,
                        in_flight=0,
                        max_concurrency=max(1, int(max_conc)),
                        healthy=True,
                    )
                )

        if not candidates or not any_known_limit:
            return None

        prompt_text = extract_request_prompt_text(task_ir)
        exact_tokens = extract_request_prompt_tokens(task_ir)
        max_tokens = extract_request_max_tokens(task_ir)
        return router.route(
            candidates,
            prompt=prompt_text,
            exact_prompt_tokens=exact_tokens,
            max_tokens=max_tokens,
            primary_role=primary_role,
            record_prefix=True,
        )

    def dispatch(self, task_ir: dict[str, Any]) -> DispatchResult:
        """Dispatch a TaskIR to generate execution plan.

        Args:
            task_ir: Parsed TaskIR JSON.

        Returns:
            DispatchResult with execution plan and commands.
        """
        self._warnings = []
        self._errors = []
        self._routing_strategy = "rules"

        # Extract task info
        task_id = task_ir.get("task_id", str(uuid.uuid4()))
        timestamp = datetime.now().isoformat()

        # Determine roles needed (uses HybridRouter if available)
        roles_used = self._determine_roles(task_ir)

        # RTG-W27-PREFIX-LEN-ROUTER: flag-gated pre-call fit + prefix-affinity
        # route selection across heterogeneous slots and ordered fallback roles.
        context_route: dict[str, Any] | None = None
        role_overrides: dict[str, str] = {}
        if roles_used:
            primary_role = roles_used[0]
            decision = self.resolve_context_route(task_ir, primary_role)
            if decision is not None:
                context_route = decision.to_dict()
                if not decision.admitted:
                    self._errors.append(
                        f"Context overflow refusal ({decision.refusal_reason}): "
                        f"required={decision.required_tokens} tokens exceeds max available "
                        f"n_ctx={decision.max_available_n_ctx}"
                    )
                elif (
                    decision.cross_role_fallback
                    and decision.selected is not None
                    and decision.selected.role in self.registry.roles
                ):
                    target_role = decision.selected.role
                    role_overrides[primary_role] = target_role
                    roles_used = [target_role] + [
                        r for r in roles_used[1:] if r != target_role
                    ]
                    self._routing_strategy = f"{self._routing_strategy}:prefix_len_fallback"

        # Log task start with routing decision (MemRL integration)
        if self.progress_logger:
            self.progress_logger.log_task_started(
                task_id=task_id,
                task_ir=task_ir,
                routing_decision=roles_used,
                routing_strategy=self._routing_strategy,
            )

        # Generate step executions (skip command emission on structured context refusal)
        steps = (
            []
            if (context_route is not None and not context_route.get("admitted", True))
            else self._generate_steps(task_ir, roles_used, role_overrides=role_overrides)
        )

        return DispatchResult(
            task_id=task_id,
            timestamp=timestamp,
            roles_used=roles_used,
            routing_strategy=self._routing_strategy,
            steps=steps,
            warnings=self._warnings,
            errors=self._errors,
            context_route=context_route,
        )

    def _determine_roles(self, task_ir: dict[str, Any]) -> list[str]:
        """Determine which registry roles to use based on TaskIR.

        First checks explicit agents in TaskIR, then falls back to routing hints.
        """
        roles = []

        # Check explicit agents in TaskIR
        agents = task_ir.get("agents", [])
        for agent in agents:
            ir_role = agent.get("role", "")
            model_hint = agent.get("model_hint")

            # Use model_hint if provided, otherwise resolve the TaskIR role
            # through the canonical registry-role helper.
            registry_role = None
            if model_hint:
                registry_role = self._resolve_registry_role_name(model_hint)
            if registry_role is None:
                registry_role = self._resolve_registry_role_name(ir_role)
            if registry_role is None:
                self._warnings.append(f"Unknown role '{ir_role}', defaulting to worker_general")
                registry_role = "worker_general"

            if registry_role not in roles:
                roles.append(registry_role)

        # If no explicit agents, use HybridRouter (learned + rules) or fall back to registry
        if not roles:
            if self.hybrid_router:
                # Use learned routing with rule-based fallback
                roles, self._routing_strategy = self.hybrid_router.route(
                    canonicalize_task_ir(task_ir)
                )
            else:
                # Pure rule-based routing from registry
                roles = self.registry.route_task(task_ir)
                self._routing_strategy = "rules"

        roles = self._normalize_registry_roles(roles)

        # Always include draft model if using speculative decoding
        for role_name in list(roles):
            try:
                role = self.registry.get_role(role_name)
                if role.acceleration.type == "speculative_decoding":
                    draft_role = role.acceleration.draft_role
                    if draft_role and draft_role not in roles:
                        roles.append(draft_role)
            except KeyError:
                pass

        return roles

    def _resolve_registry_role_name(self, candidate: str) -> str | None:
        """Resolve a role or alias to a live registry role name."""
        if candidate in self.registry.roles:
            return candidate

        canonical = Role.from_string(candidate)
        if canonical is not None and canonical.value in self.registry.roles:
            return canonical.value

        chain_role = chain_name_to_role(candidate)
        if chain_role is not None and chain_role.value in self.registry.roles:
            return chain_role.value

        mapped = self.ROLE_MAPPING.get(candidate)
        if mapped and mapped in self.registry.roles:
            return mapped

        return None

    def _normalize_registry_roles(self, roles: list[str]) -> list[str]:
        """Canonicalize a role list against the live registry."""
        normalized: list[str] = []
        for role_name in roles:
            resolved = self._resolve_registry_role_name(role_name)
            if resolved is None:
                resolved = role_name if role_name in self.registry.roles else None
            if resolved is not None and resolved not in normalized:
                normalized.append(resolved)
        return normalized

    def _generate_steps(
        self,
        task_ir: dict[str, Any],
        roles_used: list[str],
        *,
        role_overrides: dict[str, str] | None = None,
    ) -> list[StepExecution]:
        """Generate step execution plans from TaskIR."""
        steps = []
        overrides = role_overrides or {}

        plan = task_ir.get("plan", {})
        plan_steps = plan.get("steps", [])

        for step in plan_steps:
            step_id = step.get("id", "S0")
            actor = step.get("actor", "")
            action = step.get("action", "")
            inputs = step.get("inputs", [])
            outputs = step.get("outputs", [])
            depends_on = step.get("depends_on", [])
            parallel_group = step.get("parallel_group")

            # Map actor to registry role (honoring any pre-call context-overflow fallback)
            registry_role = self._map_actor_to_role(actor, roles_used)
            if registry_role in overrides:
                registry_role = overrides[registry_role]

            # Get role config and generate command
            role_config = None
            command = ""

            if registry_role:
                try:
                    role_config = self.registry.get_role(registry_role)
                    command = self._generate_command_for_step(role_config, action, inputs)
                except KeyError:
                    self._errors.append(f"Role '{registry_role}' not found in registry")

            steps.append(
                StepExecution(
                    step_id=step_id,
                    actor=actor,
                    action=action,
                    role_config=role_config,
                    command=command,
                    inputs=inputs,
                    outputs=outputs,
                    depends_on=depends_on,
                    parallel_group=parallel_group,
                )
            )

        return steps

    def _map_actor_to_role(self, actor: str, roles_used: list[str]) -> str | None:
        """Map a step actor to a registry role name."""
        # Direct match in roles_used
        resolved_actor = self._resolve_registry_role_name(actor)
        if resolved_actor and resolved_actor in roles_used:
            return resolved_actor
        if actor in roles_used:
            return actor

        # Check role mapping
        if actor in self.ROLE_MAPPING:
            mapped = self.ROLE_MAPPING[actor]
            if mapped in roles_used or mapped in self.registry.roles:
                return mapped

        if resolved_actor and (resolved_actor in roles_used or resolved_actor in self.registry.roles):
            return resolved_actor

        # Try to find a role in roles_used that matches
        for role_name in roles_used:
            if actor.lower() in role_name.lower():
                return role_name

        # Default fallback
        if "worker_general" in roles_used:
            return "worker_general"

        return None

    def _generate_command_for_step(
        self,
        role: RoleConfig,
        action: str,
        inputs: list[str],
    ) -> str:
        """Generate a llama.cpp command for a step.

        Creates a prompt from the action and generates the appropriate command
        based on the role's acceleration configuration.
        """
        # Build prompt from action
        prompt = f"Task: {action}"
        if inputs:
            prompt += "\n\nInputs:\n" + "\n".join(f"- {i}" for i in inputs)

        # Use registry's command generation
        return self.registry.generate_command(
            role.name,
            prompt=prompt,
            n_tokens=512,  # Default, can be overridden
        )

    def log_task_completed(
        self,
        task_id: str,
        success: bool,
        details: str | None = None,
    ) -> None:
        """Log task completion for MemRL Q-scoring.

        Args:
            task_id: The task ID from DispatchResult.
            success: Whether the task completed successfully.
            details: Optional details about the outcome.
        """
        if self.progress_logger:
            self.progress_logger.log_task_completed(
                task_id=task_id,
                success=success,
                details=details,
            )

    def dispatch_from_file(self, path: Path | str) -> DispatchResult:
        """Dispatch from a TaskIR JSON file."""
        path = Path(path)
        if not path.exists():
            raise DispatchError(f"TaskIR file not found: {path}")

        try:
            with path.open("r", encoding="utf-8") as f:
                task_ir = json.load(f)
        except json.JSONDecodeError as e:
            raise DispatchError(f"Invalid JSON in TaskIR file: {e}") from e

        return self.dispatch(task_ir)

    def dispatch_from_stdin(self) -> DispatchResult:
        """Dispatch from stdin."""
        import sys

        try:
            task_ir = json.load(sys.stdin)
        except json.JSONDecodeError as e:
            raise DispatchError(f"Invalid JSON from stdin: {e}") from e

        return self.dispatch(task_ir)


def main() -> int:
    """CLI entry point."""
    import sys

    if len(sys.argv) < 2:
        logger.info("Usage: dispatcher.py <task_ir.json | ->")
        logger.info("  Use '-' to read from stdin")
        return 1

    try:
        dispatcher = Dispatcher()

        if sys.argv[1] == "-":
            result = dispatcher.dispatch_from_stdin()
        else:
            result = dispatcher.dispatch_from_file(sys.argv[1])

        # Output as JSON
        logger.info(json.dumps(result.to_dict(), indent=2))

        if result.errors:
            return 2
        return 0

    except DispatchError as e:
        logger.error("Dispatch error: %s", e)
        return 3


if __name__ == "__main__":
    import sys

    sys.exit(main())
