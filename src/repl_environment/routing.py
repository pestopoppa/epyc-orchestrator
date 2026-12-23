"""Routing, delegation, and episodic memory tools for the REPL environment.

Provides mixin with: escalate, my_role, route_advice, delegate, recall.
"""

from __future__ import annotations

import json
import logging

from src.solo_isolation import get_strict_solo_role
from src.constants import TASK_IR_OBJECTIVE_LEN
from src.delegation_reports import load_report
from src.repl_environment.schema_prompt import (
    render_schema_preamble as _render_delegate_schema_preamble,
    render_schema_retry_prompt as _render_delegate_schema_retry_prompt,
    validate_against_schema as _validate_final_answer,
)
from src.orchestration.delegation_records import (
    HANDOFF_CONTEXT_CAP_CHARS,
    delegation_record_capture_enabled,
    new_parallel_group_id,
    record_caller_followup,
    record_delegation_call,
)
from src.repl_environment.recall_telemetry import (
    emit_recall_telemetry as _emit_recall_telemetry_impl,
    recall_telemetry_enabled as recall_telemetry_enabled,
    record_recall_answer_attribution as record_recall_answer_attribution,
    summarize_recall_telemetry as summarize_recall_telemetry,
)
from src.structured_output.repair import parse_with_repair, primitives_completer
from src.task_ir import canonicalize_task_ir
from src.roles import Role
from src.security.control_tokens import neutralise_control_tokens

_MAX_SCHEMA_RETRIES = 2

logger = logging.getLogger(__name__)



def _log_schema_retry(
    source: str, attempt: int, max_retries: int, ok: bool, reason: str | None
) -> None:
    """Fail-open parse-event record for one schema retry attempt."""
    try:
        from src.structured_output.parse_events import record_parse_event

        record_parse_event(
            "schema_retry",
            source,
            "parsed" if ok else "failed",
            reason="" if ok else str(reason or "unknown validation error"),
            extra={"attempt": attempt, "max_retries": max_retries, "ok": ok, "source": source},
        )
    except Exception:
        pass


def _recall_memory_scope() -> dict:
    """Describe the capture contract, not the provenance of an individual hit."""
    return {
        "namespace": "exploration",
        "population": "seeds_or_explicit_writes",
        "automatic_live_repl_writeback": False,
    }


def _emit_recall_telemetry(
    tool: str,
    role: str,
    query: str,
    output: str,
    *,
    repl: object | None = None,
    hit_items: list[dict] | None = None,
) -> dict | None:
    """M-20: log one record per model-initiated recall()/route_advice() call.

    Default OFF (``ORCHESTRATOR_RECALL_TELEMETRY=1`` enables it). Records the query,
    result status, hit count, hit IDs/key tokens, never the full payload. Never raises
    into the REPL.
    """
    return _emit_recall_telemetry_impl(
        tool,
        role,
        query,
        output,
        repl=repl,
        hit_items=hit_items,
    )


def _recall_unavailable(reason: str) -> dict:
    """Explicit "recall is broken/unavailable" payload.

    Distinct from an empty-but-healthy result (``status == "ok"`` with
    ``results == []``) so callers can tell "no memories" from "recall broken".
    """
    return {
        "status": "unavailable",
        "memory_scope": _recall_memory_scope(),
        "results": [],
        "best_action": None,
        "confidence": None,
        "error": reason,
    }


SINGLE_ROLE_PARALLEL_CAP = 4
MULTI_ISLAND_PARALLEL_CAP = 9  # orthogonal 4+4+1 islands


def _item_role(item_roles: list[str] | None, idx: int, default: str) -> str:
    if item_roles and idx < len(item_roles) and item_roles[idx]:
        return item_roles[idx]
    return default


def parallel_worker_cap(
    work_items: list[str], target_role: str, item_roles: list[str] | None = None
) -> int:
    """Worker cap: 4 for a single role (unchanged); per-island 4 across distinct roles."""
    n = len(work_items)
    roles = {r for r in (item_roles or []) if r}
    if len(roles) <= 1:
        return min(SINGLE_ROLE_PARALLEL_CAP, n)
    return min(MULTI_ISLAND_PARALLEL_CAP, SINGLE_ROLE_PARALLEL_CAP * len(roles), n)


class _RoutingMixin:
    """Mixin providing routing and delegation tools (_recall, _escalate, _my_role, _route_advice, _delegate).

    Required attributes (provided by REPLEnvironment.__init__):
        config: REPLConfig — environment configuration
        context: str — full input context
        artifacts: dict — collected artifacts
        role: str — current agent role
        _exploration_calls: int — exploration call counter
        _exploration_log: ExplorationLog — exploration event history
        llm_primitives: Any | None — LLM primitives for delegation
        _retriever: TwoPhaseRetriever | None — episodic memory retriever (MemRL)
        _hybrid_router: HybridRouter | None — routing decision engine (MemRL)
    """

    def _recall(self, query: str, limit: int = 5) -> str:
        """Search seeded or explicitly written exploration memories with Q-values.

        Normal REPL completion journals exploration but does not automatically
        write exploration memories. Explicit imports and external Python writers
        may populate this namespace; this is not a live REPL history lookup.

        Args:
            query: Natural language description of what you're looking for.
            limit: Maximum number of results to return (default 5).

        Returns:
            JSON string with similar past tasks and routing advice.
        """
        from src.repl_environment.parallel_dispatch import locked_state

        with locked_state(self):
            self._exploration_calls += 1

        # Use retriever if available (reuses shared MemRL components)
        if self._retriever is not None:
            out = self._recall_via_retriever(query, limit)
        else:
            # Legacy fallback: create fresh instances
            out = self._recall_legacy(query, limit)
        if recall_telemetry_enabled():
            hit_items = getattr(self, "_pending_recall_hit_items", None)
            self._pending_recall_hit_items = None
            _emit_recall_telemetry(
                "recall",
                getattr(self, "role", ""),
                query,
                out,
                repl=self,
                hit_items=hit_items,
            )
        return out

    def _recall_via_retriever(self, query: str, limit: int = 5) -> str:
        """Recall using shared TwoPhaseRetriever (fast, Q-value aware)."""
        import json

        try:
            results_raw = self._retriever.retrieve_for_exploration(
                query=query,
                context_preview=self.context[:500] if self.context else "",
            )

            results = []
            telemetry_hits: list[dict] | None = [] if recall_telemetry_enabled() else None
            for idx, r in enumerate(results_raw[:limit]):
                ctx = r.memory.context or {}
                item = {
                    "task": ctx.get("objective", r.memory.action)[:200],
                    "outcome": r.memory.outcome or "pending",
                    "action": r.memory.action[:100],
                    "q_value": round(r.q_value, 3),
                    "similarity": round(r.similarity, 3),
                    "combined_score": round(r.combined_score, 3),
                    "role_used": ctx.get("role", "unknown"),
                }
                results.append(item)
                if telemetry_hits is not None:
                    telemetry_hits.append(
                        {
                            **item,
                            "id": getattr(r.memory, "id", None) or f"recall:{idx}",
                        }
                    )
            if telemetry_hits is not None:
                self._pending_recall_hit_items = telemetry_hits

            # Get best action recommendation
            best = self._retriever.get_best_action(results_raw)
            # Handle both base (action, conf) and graph-enhanced (action, conf, warnings)
            if best is not None:
                best_action = best[0]
                best_conf = round(best[1], 3)
            else:
                best_action = None
                best_conf = None

            response = {
                "status": "ok",
                "memory_scope": _recall_memory_scope(),
                "results": results,
                "best_action": best_action,
                "confidence": best_conf,
            }

            self._exploration_log.add_event("recall", {"query": query}, response)

            if self.config.use_toon_encoding and len(results) >= 3:
                from src.services.toon_encoder import encode

                output = encode(response)
            else:
                output = json.dumps(response, indent=2)
            return self._maybe_wrap_tool_output(output)

        except Exception as e:
            logger.error("recall() via retriever FAILED: %s", e, exc_info=True)
            output = json.dumps(_recall_unavailable(f"{type(e).__name__}: {e}"))
            return self._maybe_wrap_tool_output(output)

    def _recall_legacy(self, query: str, limit: int = 5) -> str:
        """Fallback recall for REPLs built without a shared retriever.

        Opens a fresh EpisodicStore + TaskEmbedder and uses the real store API
        (``TaskEmbedder.embed_exploration`` + ``EpisodicStore.retrieve_by_similarity``,
        exploration memories only, matching ``TwoPhaseRetriever.retrieve_for_exploration``).
        Any failure is logged at ERROR and returned as an explicit
        ``status: "unavailable"`` payload — never as a silent empty result.
        """
        import json

        logger.warning(
            "recall() has no shared retriever; using legacy fallback "
            "(fresh EpisodicStore + TaskEmbedder)"
        )
        try:
            from orchestration.repl_memory.episodic_store import EpisodicStore
            from orchestration.repl_memory.embedder import TaskEmbedder
        except ImportError as e:
            logger.error("recall() legacy fallback: episodic memory not importable: %s", e)
            return json.dumps(_recall_unavailable(f"Episodic memory not available: {e}"))

        store = None
        embedder = None
        try:
            store = EpisodicStore()
            embedder = TaskEmbedder()

            context_preview = self.context[:500] if self.context else ""
            query_embedding = embedder.embed_exploration(
                query, context_preview, side="query"
            )
            memories = store.retrieve_by_similarity(
                query_embedding,
                k=limit,
                action_type="exploration",
            )

            results = []
            telemetry_hits: list[dict] | None = [] if recall_telemetry_enabled() else None
            for idx, mem in enumerate(memories[:limit]):
                ctx = mem.context or {}
                item = {
                    "task": str(ctx.get("objective", mem.action))[:200],
                    "outcome": mem.outcome or "pending",
                    "action": mem.action[:100],
                    "q_value": round(mem.q_value, 3),
                    "similarity": round(mem.similarity_score, 3),
                    "combined_score": 0.0,
                    "role_used": ctx.get("role", "unknown"),
                }
                results.append(item)
                if telemetry_hits is not None:
                    telemetry_hits.append(
                        {
                            **item,
                            "id": getattr(mem, "id", None) or f"recall:{idx}",
                        }
                    )
            if telemetry_hits is not None:
                self._pending_recall_hit_items = telemetry_hits

            response = {
                "status": "ok",
                "memory_scope": _recall_memory_scope(),
                "results": results,
                "best_action": None,
                "confidence": None,
            }
            self._exploration_log.add_event("recall", {"query": query}, response)

            if self.config.use_toon_encoding and len(results) >= 3:
                from src.services.toon_encoder import encode

                output = encode(response)
            else:
                output = json.dumps(response, indent=2)
            return self._maybe_wrap_tool_output(output)

        except Exception as e:
            logger.error("recall() legacy fallback FAILED: %s", e, exc_info=True)
            output = json.dumps(_recall_unavailable(f"{type(e).__name__}: {e}"))
            return self._maybe_wrap_tool_output(output)
        finally:
            for resource in (embedder, store):
                if resource is not None:
                    try:
                        resource.close()
                    except Exception:  # pragma: no cover - best-effort cleanup
                        logger.debug("recall() fallback cleanup failed", exc_info=True)

    def _escalate(self, reason: str, target_role: str | None = None) -> str:
        """Request escalation to a higher-tier or specific model.

        Args:
            reason: Why escalation is needed (be specific).
            target_role: Optional specific role to escalate to.

        Returns:
            Acknowledgment message.
        """
        if get_strict_solo_role() is not None:
            return "[Solo mode: escalation disabled]"
        self.artifacts["_escalation_requested"] = True
        self.artifacts["_escalation_reason"] = reason
        if target_role:
            # Resolve role aliases (e.g., "reviewer_agent" -> "architect_general")
            target_role = self._resolve_role_alias(target_role)
            self.artifacts["_escalation_target"] = target_role

        from src.orchestration.ask_telemetry import (
            ask_telemetry_enabled,
            emit_escalate_handoff,
        )

        if ask_telemetry_enabled():
            if emit_escalate_handoff(
                progress_logger=getattr(self, "progress_logger", None),
                task_id=getattr(self, "task_id", None),
                from_role=str(getattr(self, "role", "") or "unknown"),
                target_role=target_role,
                reason=str(reason or ""),
                source="repl_escalate_tool",
                primitives=getattr(self, "llm_primitives", None),
            ):
                self.artifacts["_escalation_handoff_logged"] = True

        if delegation_record_capture_enabled():
            record_caller_followup(
                repl=self,
                kind="caller_escalated_after_delegate",
                is_reask=True,
                detail_text=str(reason or ""),
                escalation_target=target_role,
            )

        target_desc = target_role or "next-tier"
        return f"[ESCALATION REQUESTED -> {target_desc}]: {reason}"

    def _give_up(
        self,
        reason: str,
        partial_evidence: str = "",
        attempted_steps: list[str] | None = None,
        confidence: float = 0.0,
    ) -> str:
        """Explicit structured abstention routed to architect_critic (flag-gated)."""
        import json

        from src.repl_environment.give_up_tool import execute_give_up
        from src.typed_decisions.give_up_schema import explicit_giveup_enabled

        if not explicit_giveup_enabled():
            return "[ERROR] give_up is disabled"

        def _esc(*, reason: str, target_role: str, evidence: str) -> str:
            return self._escalate(reason, target_role)

        try:
            out = execute_give_up(
                reason,
                partial_evidence,
                attempted_steps=attempted_steps or (),
                confidence=confidence,
                artifacts=self.artifacts,
                escalate_fn=_esc,
            )
        except ValueError as exc:
            return f"[ERROR] {exc}"
        return json.dumps(out)

    def _my_role(self) -> str:
        """Get information about the current model's role and capabilities.

        Returns:
            JSON string with role metadata.
        """
        import json
        from src.roles import get_tier, get_escalation_chain

        try:
            tier = get_tier(self.role)
            tier_val = tier.value
        except Exception:
            tier_val = "C"

        TIER_CAPABILITIES = {
            "A": ["chat", "routing", "intent_classification", "delegation"],
            "B": ["specialized_execution", "complex_reasoning", "delegation"],
            "C": ["parallel_execution", "file_level_tasks"],
            "D": ["draft_speculation"],
        }

        # Workers that Tier A/B can delegate to
        WORKER_ROLES = [
            str(Role.WORKER_GENERAL),
            str(Role.WORKER_MATH),
            str(Role.WORKER_SUMMARIZE),
            str(Role.WORKER_VISION),
        ]

        delegate_targets: list[str] = []
        if tier_val in ("A", "B"):
            delegate_targets = list(WORKER_ROLES)
            # Both Tier A and B can delegate to specialists
            delegate_targets.extend(["coder_escalation", "vision_escalation"])

        # Get escalation target
        chain = get_escalation_chain(self.role)
        escalation_target = str(chain[1]) if len(chain) > 1 else None

        result = {
            "role": self.role,
            "tier": tier_val,
            "capabilities": TIER_CAPABILITIES.get(tier_val, []),
            "escalates_to": escalation_target,
            "can_delegate_to": delegate_targets,
        }

        if self.config.use_toon_encoding:
            from src.services.toon_encoder import encode

            output = encode(result)
        else:
            output = json.dumps(result, indent=2)

        # Track tool output so it can be stripped from answer
        return self._maybe_wrap_tool_output(output)

    def _route_advice(self, task_description: str) -> str:
        """Telemetry wrapper (M-20, default off) around :meth:`_route_advice_impl`."""
        out = self._route_advice_impl(task_description)
        if recall_telemetry_enabled():
            hit_items = getattr(self, "_pending_route_advice_hit_items", None)
            self._pending_route_advice_hit_items = None
            _emit_recall_telemetry(
                "route_advice",
                getattr(self, "role", ""),
                task_description,
                out,
                repl=self,
                hit_items=hit_items,
            )
        return out

    def _route_advice_impl(self, task_description: str) -> str:
        """Get MemRL-informed routing advice for a task.

        Args:
            task_description: Description of the task to route.

        Returns:
            JSON string with routing recommendation.
        """
        self._exploration_calls += 1
        import json

        if self._hybrid_router is None:
            output = json.dumps(
                {
                    "recommended_role": None,
                    "confidence": 0.0,
                    "strategy": "unavailable",
                    "similar_tasks": [],
                    "warnings": ["MemRL routing not initialized"],
                }
            )
            return self._maybe_wrap_tool_output(output)

        try:
            task_ir = {
                "task_type": "chat",
                "objective": task_description[:TASK_IR_OBJECTIVE_LEN],
                "priority": "interactive",
            }
            task_ir = canonicalize_task_ir(task_ir)
            routing_decision, strategy = self._hybrid_router.route(task_ir)

            # Get raw retrieval results for transparency
            results = self._hybrid_router.retriever.retrieve_for_routing(task_ir)

            # Aggregate results by role
            role_stats: dict[str, dict] = {}
            telemetry_hits: list[dict] | None = [] if recall_telemetry_enabled() else None
            for idx, r in enumerate(results):
                ctx = r.memory.context or {}
                role = ctx.get("role", r.memory.action)
                if role not in role_stats:
                    role_stats[role] = {"q_sum": 0.0, "count": 0}
                role_stats[role]["q_sum"] += r.q_value
                role_stats[role]["count"] += 1
                if telemetry_hits is not None and idx < 5:
                    telemetry_hits.append(
                        {
                            "id": getattr(r.memory, "id", None) or f"route_advice:{idx}",
                            "task": str(ctx.get("objective", r.memory.action))[:200],
                            "action": r.memory.action[:100],
                            "role_used": role,
                        }
                    )
            if telemetry_hits is not None:
                self._pending_route_advice_hit_items = telemetry_hits

            similar_tasks = []
            for role, stats in sorted(
                role_stats.items(),
                key=lambda x: x[1]["q_sum"] / max(x[1]["count"], 1),
                reverse=True,
            ):
                similar_tasks.append(
                    {
                        "role": role,
                        "q_value": round(stats["q_sum"] / max(stats["count"], 1), 3),
                        "count": stats["count"],
                    }
                )

            # Collect warnings from graph-enhanced results
            all_warnings: list[str] = []
            for r in results:
                if hasattr(r, "warnings") and r.warnings:
                    all_warnings.extend(r.warnings)

            # Confidence from best result
            confidence = round(results[0].combined_score, 3) if results else 0.0

            response = {
                "recommended_role": routing_decision[0] if routing_decision else None,
                "confidence": confidence,
                "strategy": strategy,
                "similar_tasks": similar_tasks[:5],
                "warnings": list(set(all_warnings))[:3],
            }

            self._exploration_log.add_event(
                "route_advice",
                {"task": task_description[:100]},
                response,
            )

            if self.config.use_toon_encoding:
                from src.services.toon_encoder import encode

                output = encode(response)
            else:
                output = json.dumps(response, indent=2)
            return self._maybe_wrap_tool_output(output)

        except Exception as e:
            output = json.dumps(
                {
                    "recommended_role": None,
                    "confidence": 0.0,
                    "strategy": "error",
                    "similar_tasks": [],
                    "warnings": [str(e)],
                }
            )
            return self._maybe_wrap_tool_output(output)

    # Role alias mapping: model-generated role names -> actual backend roles
    _ROLE_ALIASES: dict[str, str] = {
        "worker_coder": "coder_escalation",
        "worker_code": "coder_escalation",
    }

    def _resolve_role_alias(self, role: str) -> str:
        """Resolve a model-generated role alias to an actual backend role.

        Args:
            role: Role name (may be an alias like "researcher_agent").

        Returns:
            Resolved role name that exists in the backend config.
        """
        resolved = Role.from_string(role)
        if resolved is not None:
            return str(resolved)
        return self._ROLE_ALIASES.get(role, role)

    # Roles that can be delegation targets (any role can delegate to these)
    _DELEGATABLE_ROLES: frozenset[str] = frozenset({
        str(Role.WORKER_MATH),
        str(Role.WORKER_GENERAL),
        str(Role.WORKER_SUMMARIZE),
        str(Role.WORKER_VISION),
        "vision_escalation",
        str(Role.CODER_ESCALATION),
    })

    def _fetch_report(
        self,
        report_id: str,
        offset: int = 0,
        max_chars: int = 2400,
    ) -> str:
        """Fetch persisted delegation report chunk by report handle id."""
        self._exploration_calls += 1
        payload = load_report(report_id, offset=offset, max_chars=max_chars)
        output = json.dumps(payload, ensure_ascii=True)
        return self._maybe_wrap_tool_output(output)

    def _can_delegate_to(self, role: str) -> bool:
        """Check if a role can be a delegation target.

        Args:
            role: Target role to check.

        Returns:
            True if the role can receive delegations.
        """
        return role in self._DELEGATABLE_ROLES

    def _delegate(
        self,
        brief: str,
        to: str = "worker_general",
        parallel: bool = False,
        reason: str = "",
        persona: str = "",
        schema: dict | None = None,
        max_retries: int = 1,
    ) -> str | list[str]:
        """Delegate a subtask to another role.

        Available to ALL roles (no tier restrictions). Workers can delegate
        to other workers for parallel exploration and distributed work.

        Args:
            brief: What to do (becomes the worker's prompt).
            to: Target role (worker_general, worker_math, coder_escalation, etc.).
            parallel: If True, spawn multiple workers for list items in brief.
            reason: Why this role was chosen (helps MemRL learn).
            persona: Optional persona overlay.
            schema: Optional JSON Schema dict for validating a single delegate response.
            max_retries: Schema retry count, capped to 2.

        Returns:
            Worker's response (or list of responses if parallel).

        Examples:
            # Single delegation
            result = delegate("Summarize this file", to="worker_summarize")

            # Parallel delegation (brief should contain parseable work items)
            results = delegate(
                "Apply rename to these files: [a.py, b.py, c.py]",
                to="worker_general",
                parallel=True,
            )
        """
        self._exploration_calls += 1

        if get_strict_solo_role() is not None:
            return "[Solo mode: delegation disabled]"

        # Resolve role aliases (e.g., "researcher_agent" -> "worker_general")
        target_role = self._resolve_role_alias(to)

        # Check if target can receive delegations
        if not self._can_delegate_to(target_role):
            return f"[ERROR: Cannot delegate to '{target_role}'. Valid targets: {', '.join(sorted(self._DELEGATABLE_ROLES))}]"

        if self.llm_primitives is None:
            return "[ERROR: No LLM primitives available for delegation]"

        if schema is not None and not isinstance(schema, dict):
            return "[ERROR: schema must be a JSON Schema dict]"

        # Handle parallel delegation
        if parallel:
            if schema is not None:
                return "[ERROR: schema validation is only supported for single delegation]"
            return self._delegate_parallel(
                brief,
                target_role,
                reason,
                persona,
                target_role_raw=to,
            )

        return self._delegate_single(
            brief,
            target_role,
            reason,
            persona,
            schema=schema,
            max_retries=max_retries,
            target_role_raw=to,
        )

    def _delegate_single(
        self,
        brief: str,
        target_role: str,
        reason: str = "",
        persona: str = "",
        schema: dict | None = None,
        max_retries: int = 1,
        target_role_raw: str | None = None,
    ) -> str:
        """Execute a single delegation to one worker."""
        import time

        start = time.perf_counter()

        # Initialize delegation tracking list in artifacts
        if "_delegations" not in self.artifacts:
            self.artifacts["_delegations"] = []

        delegation_record: dict = {
            "from_role": self.role,
            "to_role": target_role,
            "reason": reason,
            "persona": persona,
            "prompt_preview": brief[:100],
            "timestamp": time.time(),
            "parallel": False,
        }

        # Build delegate prompt: include original task context so the
        # target model knows WHAT to solve, not just the brief instruction.
        # Without this, delegates only see terse briefs like "Implement X"
        # without problem constraints, examples, or method signatures.
        delegate_prompt = brief
        if hasattr(self, "context") and self.context:
            # Truncate context to avoid overwhelming small workers
            ctx_preview = self.context[:HANDOFF_CONTEXT_CAP_CHARS]
            if len(self.context) > HANDOFF_CONTEXT_CAP_CHARS:
                ctx_preview += "\n... [truncated]"
            delegate_prompt = (
                f"{ctx_preview}\n\n"
                f"## Task\n{brief}"
            )

        query_prompt = (
            f"{_render_delegate_schema_preamble(schema)}\n\n{delegate_prompt}"
            if schema is not None
            else delegate_prompt
        )
        delivered_prompt = neutralise_control_tokens(query_prompt)  # CT-12.3c
        retry_budget = max(0, min(max_retries, _MAX_SCHEMA_RETRIES))
        attempts = 1
        retry_count = 0

        try:
            # TD-21.22 (typed-decision-plane.md): forward the schema on the
            # wire now that TD-21.0 landed (json_schema constrains BOTH the
            # /completion and /v1 lanes), instead of relying only on the
            # prose preamble above to get the model to comply.
            result = self.llm_primitives.llm_call(
                delivered_prompt,
                role=target_role,
                persona=persona or None,
                json_schema=schema,
            )

            parsed = None
            ok = True
            err = None
            if schema is not None:
                ok, err, parsed = _validate_final_answer(result, schema)
                if not ok:
                    # TD-21.22 residual: one repair turn (fish, then at most
                    # one constrained extraction call to the same server)
                    # before paying for a full re-call. With the schema now
                    # on the wire above, this residual should rarely fire.
                    repair = parse_with_repair(
                        result,
                        schema=schema,
                        complete=primitives_completer(self.llm_primitives, target_role),
                        site="repl_delegate",
                        # TD-21.34: `schema` is the tool caller's own structured
                        # answer contract for this delegate -- same fabrication
                        # risk as `repl_final`.
                        require_evidence=True,
                    )
                    if repair.status in ("parsed", "repaired"):
                        parsed = repair.value
                        result = json.dumps(parsed)
                        ok, err = True, None
                    else:
                        err = repair.reason or err
                while not ok and attempts <= retry_budget:
                    retry_count += 1
                    attempts += 1
                    retry_prompt = _render_delegate_schema_retry_prompt(
                        delegate_prompt,
                        schema,
                        err or "unknown validation error",
                        result,
                    )
                    result = self.llm_primitives.llm_call(
                        neutralise_control_tokens(retry_prompt),  # CT-12.3c
                        role=target_role,
                        persona=persona or None,
                        json_schema=schema,
                    )
                    ok, err, parsed = _validate_final_answer(result, schema)
                    _log_schema_retry("repl_routing", retry_count, retry_budget, ok, err)

            elapsed = time.perf_counter() - start

            delegation_record["success"] = True
            delegation_record["elapsed_sec"] = round(elapsed, 3)
            delegation_record["result_len"] = len(result)
            if schema is not None:
                delegation_record["schema_validation"] = True
                delegation_record["schema_valid"] = ok
                delegation_record["schema_attempts"] = attempts
                delegation_record["schema_retry_count"] = retry_count
            self.artifacts["_delegations"].append(delegation_record)

            if delegation_record_capture_enabled():
                raw_ctx = (
                    self.context
                    if (hasattr(self, "context") and isinstance(self.context, str))
                    else ""
                )
                full_delegate_prompt = (
                    f"{raw_ctx}\n\n## Task\n{brief}" if raw_ctx else brief
                )
                full_query_prompt = (
                    f"{_render_delegate_schema_preamble(schema)}\n\n{full_delegate_prompt}"
                    if schema is not None
                    else full_delegate_prompt
                )
                record_delegation_call(
                    repl=self,
                    target_role=target_role,
                    target_role_raw=target_role_raw,
                    brief=brief,
                    reason=reason,
                    persona=persona,
                    raw_context=raw_ctx,
                    handoff_cap_chars=HANDOFF_CONTEXT_CAP_CHARS,
                    input_full_text=neutralise_control_tokens(full_query_prompt),
                    input_delivered_text=delivered_prompt,
                    answer_text=result,
                    outcome="ok" if (schema is None or ok) else "schema_invalid",
                    error=None if (schema is None or ok) else err,
                    elapsed_sec=elapsed,
                    parallel=False,
                    schema_validation=schema is not None,
                    schema_valid=ok if schema is not None else None,
                    schema_attempts=attempts if schema is not None else None,
                    schema_retry_count=retry_count if schema is not None else None,
                )

            self._exploration_log.add_event(
                "delegate",
                {
                    "target_role": target_role,
                    "reason": reason,
                    "schema": schema is not None,
                },
                {
                    "summary": f"[{len(result)} chars in {elapsed:.1f}s]",
                    "schema_valid": ok if schema is not None else None,
                    "retry_count": retry_count,
                },
            )

            if schema is not None:
                return json.dumps(
                    {
                        "operation": "delegate",
                        "target_role": target_role,
                        "schema_validation": True,
                        "valid": ok,
                        "response": parsed if ok else result,
                        "raw_response": result,
                        "error": None if ok else err,
                        "attempts": attempts,
                    },
                    indent=2,
                    default=str,
                )

            return result

        except Exception as e:
            elapsed = time.perf_counter() - start
            delegation_record["success"] = False
            delegation_record["error"] = str(e)
            delegation_record["elapsed_sec"] = round(elapsed, 3)
            self.artifacts["_delegations"].append(delegation_record)

            if delegation_record_capture_enabled():
                raw_ctx = (
                    self.context
                    if (hasattr(self, "context") and isinstance(self.context, str))
                    else ""
                )
                full_delegate_prompt = (
                    f"{raw_ctx}\n\n## Task\n{brief}" if raw_ctx else brief
                )
                full_query_prompt = (
                    f"{_render_delegate_schema_preamble(schema)}\n\n{full_delegate_prompt}"
                    if schema is not None
                    else full_delegate_prompt
                )
                record_delegation_call(
                    repl=self,
                    target_role=target_role,
                    target_role_raw=target_role_raw,
                    brief=brief,
                    reason=reason,
                    persona=persona,
                    raw_context=raw_ctx,
                    handoff_cap_chars=HANDOFF_CONTEXT_CAP_CHARS,
                    input_full_text=neutralise_control_tokens(full_query_prompt),
                    input_delivered_text=delivered_prompt,
                    answer_text="",
                    outcome="error",
                    error=str(e),
                    elapsed_sec=elapsed,
                    parallel=False,
                    schema_validation=schema is not None,
                    schema_valid=False if schema is not None else None,
                    schema_attempts=attempts if schema is not None else None,
                    schema_retry_count=retry_count if schema is not None else None,
                )

            return f"[DELEGATION FAILED: {target_role} -> {e}]"

    def _delegate_parallel(
        self,
        brief: str,
        target_role: str,
        reason: str = "",
        persona: str = "",
        target_role_raw: str | None = None,
        item_roles: list[str] | None = None,
    ) -> list[str]:
        """Execute parallel delegation to multiple workers.

        Parses the brief for work items (lists, file paths, etc.) and
        spawns concurrent workers for each item.

        Args:
            brief: Brief containing multiple work items.
            target_role: Role for all workers.
            reason: Why this delegation approach.
            persona: Optional persona overlay.

        Returns:
            List of worker responses (one per work item).
        """
        from src.concurrency import is_small_worker_role
        import concurrent.futures
        import time

        if not is_small_worker_role(target_role):
            # Large roles must never run concurrently; fall back to single.
            return [
                self._delegate_single(
                    brief,
                    target_role,
                    reason,
                    persona,
                    target_role_raw=target_role_raw,
                )
            ]

        # Parse work items from brief
        # Look for: [a, b, c], numbered lists, file paths, etc.
        work_items = self._parse_parallel_work_items(brief)

        if len(work_items) <= 1:
            # Not enough items for parallel, fall back to single
            return [
                self._delegate_single(
                    brief,
                    target_role,
                    reason,
                    persona,
                    target_role_raw=target_role_raw,
                )
            ]

        start = time.perf_counter()

        # Initialize delegation tracking
        if "_delegations" not in self.artifacts:
            self.artifacts["_delegations"] = []

        results: list[str] = []
        # Limit concurrent workers to prevent resource exhaustion
        max_workers = parallel_worker_cap(work_items, target_role, item_roles)
        parallel_group_id = (
            new_parallel_group_id() if delegation_record_capture_enabled() else None
        )

        from src.repl_environment.knowledge_fence import run_in_context

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all work items
            futures = {
                executor.submit(
                    run_in_context(self._delegate_single_item),
                    item,
                    _item_role(item_roles, idx, target_role),
                    persona,
                    reason,
                    parallel_group_id,
                    idx,
                    target_role_raw,
                ): item
                for idx, item in enumerate(work_items)
            }

            # Collect results as they complete
            for future in concurrent.futures.as_completed(futures):
                item = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    results.append(f"[PARALLEL WORKER FAILED for '{item[:50]}': {e}]")

        elapsed = time.perf_counter() - start

        # Log parallel delegation summary
        self._exploration_log.add_event(
            "delegate_parallel",
            {
                "target_role": target_role,
                "reason": reason,
                "work_items": len(work_items),
            },
            f"[{len(results)} results in {elapsed:.1f}s]",
        )

        # Record parallel delegation in artifacts
        self.artifacts["_delegations"].append({
            "from_role": self.role,
            "to_role": target_role,
            "reason": reason,
            "parallel": True,
            "work_items": len(work_items),
            "success": True,
            "elapsed_sec": round(elapsed, 3),
            "timestamp": time.time(),
        })

        return results

    def _delegate_single_item(
        self,
        item: str,
        target_role: str,
        persona: str = "",
        reason: str = "",
        parallel_group_id: str | None = None,
        parallel_item_index: int | None = None,
        target_role_raw: str | None = None,
    ) -> str:
        """Execute a single parallel work item (called from thread pool)."""
        import time

        item_start = time.perf_counter()
        # Include original task context (same as _delegate_single)
        delegate_prompt = item
        if hasattr(self, "context") and self.context:
            ctx_preview = self.context[:HANDOFF_CONTEXT_CAP_CHARS]
            if len(self.context) > HANDOFF_CONTEXT_CAP_CHARS:
                ctx_preview += "\n... [truncated]"
            delegate_prompt = f"{ctx_preview}\n\n## Task\n{item}"
        delivered_prompt = neutralise_control_tokens(delegate_prompt)  # CT-12.3c
        try:
            result = self.llm_primitives.llm_call(
                delivered_prompt,
                role=target_role,
                persona=persona or None,
            )
            if delegation_record_capture_enabled():
                raw_ctx = (
                    self.context
                    if (hasattr(self, "context") and isinstance(self.context, str))
                    else ""
                )
                full_delegate_prompt = f"{raw_ctx}\n\n## Task\n{item}" if raw_ctx else item
                record_delegation_call(
                    repl=self,
                    target_role=target_role,
                    target_role_raw=target_role_raw,
                    brief=item,
                    reason=reason,
                    persona=persona,
                    raw_context=raw_ctx,
                    handoff_cap_chars=HANDOFF_CONTEXT_CAP_CHARS,
                    input_full_text=neutralise_control_tokens(full_delegate_prompt),
                    input_delivered_text=delivered_prompt,
                    answer_text=result,
                    outcome="ok",
                    error=None,
                    elapsed_sec=time.perf_counter() - item_start,
                    parallel=True,
                    parallel_group_id=parallel_group_id,
                    parallel_item_index=parallel_item_index,
                )
            return result
        except Exception as e:
            if delegation_record_capture_enabled():
                raw_ctx = (
                    self.context
                    if (hasattr(self, "context") and isinstance(self.context, str))
                    else ""
                )
                full_delegate_prompt = f"{raw_ctx}\n\n## Task\n{item}" if raw_ctx else item
                record_delegation_call(
                    repl=self,
                    target_role=target_role,
                    target_role_raw=target_role_raw,
                    brief=item,
                    reason=reason,
                    persona=persona,
                    raw_context=raw_ctx,
                    handoff_cap_chars=HANDOFF_CONTEXT_CAP_CHARS,
                    input_full_text=neutralise_control_tokens(full_delegate_prompt),
                    input_delivered_text=delivered_prompt,
                    answer_text="",
                    outcome="error",
                    error=str(e),
                    elapsed_sec=time.perf_counter() - item_start,
                    parallel=True,
                    parallel_group_id=parallel_group_id,
                    parallel_item_index=parallel_item_index,
                )
            return f"[ERROR: {e}]"

    def _parse_parallel_work_items(self, brief: str) -> list[str]:
        """Parse a brief into individual work items for parallel execution.

        Handles various formats:
        - Python lists: [a, b, c]
        - Numbered lists: 1. item, 2. item
        - Comma-separated: a, b, c
        - Newline-separated with markers

        Args:
            brief: The brief text to parse.

        Returns:
            List of individual work items. If parsing fails, returns [brief].
        """
        import re

        # Try Python list format: [a, b, c] or ["a", "b", "c"]
        list_match = re.search(r'\[([^\]]+)\]', brief)
        if list_match:
            items_str = list_match.group(1)
            # Split on comma, respecting quotes
            items = []
            current = ""
            in_quotes = False
            quote_char = None
            for char in items_str:
                if char in ('"', "'") and not in_quotes:
                    in_quotes = True
                    quote_char = char
                elif char == quote_char and in_quotes:
                    in_quotes = False
                    quote_char = None
                elif char == ',' and not in_quotes:
                    if current.strip():
                        items.append(current.strip().strip('"\''))
                    current = ""
                    continue
                current += char
            if current.strip():
                items.append(current.strip().strip('"\''))
            if len(items) > 1:
                # Reconstruct full prompts with context from brief
                context = brief[:brief.find('[')].strip()
                return [f"{context}: {item}" if context else item for item in items]

        # Try numbered list format: 1. item\n2. item
        numbered = re.findall(r'^\d+[.)]\s*(.+)$', brief, re.MULTILINE)
        if len(numbered) > 1:
            return numbered

        # Fall back to single item
        return [brief]
