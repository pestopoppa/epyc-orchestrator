"""MemRL service for lazy-loaded memory-based RL components.

This module handles:
- Lazy loading of optional MemRL imports based on feature flags
- Initialization of Q-scorer and HybridRouter on first use
- Background task scoring for completed tasks
"""

from __future__ import annotations

import asyncio
import logging
import threading
import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from src.api.services.routing_models import build_routing_model_bundle, project_root
from src.autopilot_core.measurement_guards import (
    DISPOSITION_INFRA_FAILED,
    FAILURE_DISPOSITION_KEY,
    FAILURE_REASON_KEY,
    NON_QUALITY_DISPOSITIONS,
    infra_failure_reason,
    measurement_disposition,
)
from src.features import features

if TYPE_CHECKING:
    from src.api.state import AppState

logger = logging.getLogger(__name__)


def _resolve_skillbank_dir(episodic_store) -> Path:
    """Find the directory containing the episodic database and skill index."""
    sqlite_path = getattr(episodic_store, "sqlite_path", None)
    if isinstance(sqlite_path, (str, os.PathLike)):
        return Path(sqlite_path).parent
    db_path = getattr(episodic_store, "db_path", None)
    if isinstance(db_path, (str, os.PathLike)):
        path = Path(db_path)
        return path.parent if path.suffix == ".db" else path
    return project_root() / "orchestration/repl_memory/sessions"

# ── Live-serving measurement disposition ──────────────────────────────
#
# 2026-08-12. The live-serving path logged EVERY failure — including a backend
# that never answered — as `log_task_completed(success=False)`, and
# `score_completed_task` turned that into `failure_reward = -0.5`, hence
# `initial_q = 0.5 + (-0.5 * 0.5) = 0.25`. The retrieval floor is
# `memrl_retrieval.min_q_value = 0.3` and `EpisodicStore.retrieve_by_similarity`
# filters `q_value >= min_q_value`, so 0.25 < 0.3 dropped the memory from the
# learned router entirely. A transient backend blip therefore evicted a memory.
#
# The seeding path was fixed for the same defect class on 2026-08-11 (commit
# 2f41c3ad, guard at tests/unit/test_infra_reward_emission_guard.py). This is
# the live-serving half, and it deliberately reuses the SAME classifier —
# `src.autopilot_core.measurement_guards` — rather than growing a second
# definition of "infra", which would be a second source of truth for the one
# question that decides whether a number is admissible evidence.
#
# What is NOT done here: suppressing all failures. A genuine wrong answer must
# still emit its negative signal, or the router could only ever learn from
# successes and could never learn that a role is bad at something. The
# infra-vs-task-failure split is the whole point.


def task_failure_disposition(
    *,
    answer: object = None,
    error: object = None,
    tokens_generated: object = None,
    scoring_failed: bool = False,
    extra: dict | None = None,
) -> str:
    """Classify one live-serving task outcome via `measurement_guards`.

    Projects what a serving call site already holds — the answer text, the
    exception, the token count, and any structural failure fields it recorded —
    onto the response shape `measurement_disposition` consumes. Returns one of
    ``scored`` / ``infra_failed`` / ``scoring_failed`` / ``task_failed``.

    Every serving site holds at least one of these: the pipeline stages have the
    answer (an in-band ``[ERROR: ...]`` banner, or an empty zero-token reply, is
    an infra failure wearing a task failure's clothes), and the ``except``
    branches have the exception. Nothing here re-decides what "infra" means.
    """
    resp: dict = {}
    if extra:
        resp.update(extra)
    if answer is not None:
        resp["answer"] = answer
    if tokens_generated is not None:
        resp["tokens_generated"] = tokens_generated
    return measurement_disposition(resp, error=error, scoring_failed=scoring_failed)


def failure_disposition_meta(
    *,
    answer: object = None,
    error: object = None,
    tokens_generated: object = None,
    scoring_failed: bool = False,
    extra: dict | None = None,
) -> dict:
    """Return `completion_meta` fields stamping a non-quality disposition.

    Returns ``{}`` when the outcome carries real quality information (a success,
    or a genuine task failure), so call sites can splat it unconditionally and a
    genuine wrong answer keeps emitting its negative reward exactly as before.
    """
    disposition = task_failure_disposition(
        answer=answer,
        error=error,
        tokens_generated=tokens_generated,
        scoring_failed=scoring_failed,
        extra=extra,
    )
    if disposition not in NON_QUALITY_DISPOSITIONS:
        return {}
    meta = {FAILURE_DISPOSITION_KEY: disposition}
    if disposition == DISPOSITION_INFRA_FAILED:
        resp: dict = dict(extra or {})
        if answer is not None:
            resp["answer"] = answer
        if tokens_generated is not None:
            resp["tokens_generated"] = tokens_generated
        reason = infra_failure_reason(resp, error=error)
        if reason:
            meta[FAILURE_REASON_KEY] = reason
    return meta

# Optional imports - populated by load_optional_imports()
ProgressLogger: type | None = None
ProgressReader: type | None = None
EpisodicStore: type | None = None
TaskEmbedder: type | None = None
QScorer: type | None = None
ScoringConfig: type | None = None
TwoPhaseRetriever: type | None = None
HybridRouter: type | None = None
RuleBasedRouter: type | None = None
RetrievalConfig: type | None = None
ToolRegistry: type | None = None
ScriptRegistry: type | None = None
SkillBank: type | None = None
SkillRetriever: type | None = None
SkillAugmentedRouter: type | None = None


def _background_scoring_enabled() -> bool:
    """Return whether idle-time MemRL background scoring is enabled.

    Env override:
    - ORCHESTRATOR_MEMRL_BACKGROUND=0 disables background cleanup scoring.
    """
    raw = os.environ.get("ORCHESTRATOR_MEMRL_BACKGROUND", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def _require_live_q_scorer_priors() -> None:
    """Refuse live MemRL scoring when q_scorer priors are degraded."""
    from orchestration.repl_memory.q_scorer import require_live_q_scorer_stack_priors

    require_live_q_scorer_stack_priors()


def load_optional_imports() -> None:
    """Load optional module imports based on feature flags.

    This is called during app startup to load only the modules needed
    for the enabled features, improving startup time and reducing
    memory usage when features are disabled.
    """
    global ProgressLogger, ProgressReader, EpisodicStore, TaskEmbedder
    global QScorer, ScoringConfig, TwoPhaseRetriever, HybridRouter
    global RuleBasedRouter, RetrievalConfig, ToolRegistry, ScriptRegistry
    global SkillBank, SkillRetriever, SkillAugmentedRouter

    f = features()

    # MemRL components
    if f.memrl:
        from orchestration.repl_memory.progress_logger import (
            ProgressLogger as _PL,
            ProgressReader as _PR,
        )
        from orchestration.repl_memory.episodic_store import EpisodicStore as _ES
        from orchestration.repl_memory.embedder import TaskEmbedder as _TE
        from orchestration.repl_memory.q_scorer import QScorer as _QS, ScoringConfig as _SC
        from orchestration.repl_memory.retriever import (
            TwoPhaseRetriever as _TPR,
            HybridRouter as _HR,
            RuleBasedRouter as _RBR,
            RetrievalConfig as _RC,
        )

        ProgressLogger = _PL
        ProgressReader = _PR
        EpisodicStore = _ES
        TaskEmbedder = _TE
        QScorer = _QS
        ScoringConfig = _SC
        TwoPhaseRetriever = _TPR
        HybridRouter = _HR
        RuleBasedRouter = _RBR
        RetrievalConfig = _RC

        # SkillBank components (requires memrl + skillbank flags)
        if f.skillbank:
            from orchestration.repl_memory.skill_bank import SkillBank as _SB
            from orchestration.repl_memory.skill_retriever import SkillRetriever as _SR2
            from orchestration.repl_memory.retriever import SkillAugmentedRouter as _SAR

            SkillBank = _SB
            SkillRetriever = _SR2
            SkillAugmentedRouter = _SAR
    else:
        # Minimal progress logger that doesn't require MemRL
        from orchestration.repl_memory.progress_logger import (
            ProgressLogger as _PL,
            ProgressReader as _PR,
        )

        ProgressLogger = _PL
        ProgressReader = _PR

    # Tool registry
    if f.tools:
        from src.tool_registry import ToolRegistry as _TR

        ToolRegistry = _TR

    # Script registry (requires tools)
    if f.scripts:
        from src.script_registry import ScriptRegistry as _SR

        ScriptRegistry = _SR


def get_progress_logger_class() -> type | None:
    """Get the ProgressLogger class (after load_optional_imports called)."""
    return ProgressLogger


def get_tool_registry_class() -> type | None:
    """Get the ToolRegistry class (after load_optional_imports called)."""
    return ToolRegistry


def get_script_registry_class() -> type | None:
    """Get the ScriptRegistry class (after load_optional_imports called)."""
    return ScriptRegistry


_task_skill_ids: dict[str, list[str]] = {}
_task_skill_ids_lock = threading.Lock()
_TASK_SKILL_IDS_MAX = 2048


def register_task_skills(task_id: str, skill_ids: list[str] | None) -> None:
    """Remember which skills were retrieved+injected for a task (for reward writeback)."""
    if not task_id or not skill_ids:
        return
    with _task_skill_ids_lock:
        if len(_task_skill_ids) >= _TASK_SKILL_IDS_MAX:
            _task_skill_ids.pop(next(iter(_task_skill_ids)), None)
        _task_skill_ids[task_id] = list(skill_ids)


def _writeback_skill_reward(state: "AppState", task_id: str, result: object) -> None:
    """Credit the task's scored reward to its injected skills (reward only).

    record_picked is deliberately NOT called: all retrieved skills are injected
    wholesale (no selection step), so picked would equal offered.
    Never raises: a SkillBank error must not affect serving.
    """
    with _task_skill_ids_lock:
        skill_ids = _task_skill_ids.pop(task_id, None)
    if not skill_ids:
        return
    try:
        reward = result.get("reward") if isinstance(result, dict) else None
        bank = getattr(state, "skill_bank", None)
        if reward is None or bank is None or not hasattr(bank, "record_reward"):
            return
        bank.record_reward(skill_ids, float(reward))
    except Exception as e:
        logger.warning("SkillBank reward writeback failed for task %s: %s", task_id, e)


def _do_score(state: "AppState", task_id: str, mode: str | None = None) -> None:
    """Synchronous scoring helper — runs in a worker thread."""
    try:
        if mode is not None:
            result = state.q_scorer._score_task(task_id, mode_context=mode)
        else:
            result = state.q_scorer._score_task(task_id)
        _writeback_skill_reward(state, task_id, result)
        if state.progress_logger:
            state.progress_logger.flush()
    except Exception as e:
        logger.warning(f"Q-scoring failed for task {task_id}: {e}", exc_info=True)



from concurrent.futures import ThreadPoolExecutor

# Bounded thread pool for Q-scoring. Prevents unbounded thread accumulation
# when embedder (port 8090) is slow or unresponsive. Threads that can't
# acquire a slot are silently dropped (scoring is non-critical).
#
# The pool is lazily created and can be recreated after shutdown, solving
# the test-leaking bug where lifespan teardown permanently killed the pool.
_score_pool: ThreadPoolExecutor | None = None
_score_pool_lock = threading.Lock()


def _get_score_pool() -> ThreadPoolExecutor:
    """Get or create the Q-scorer thread pool (thread-safe, lazy)."""
    global _score_pool
    if _score_pool is None:
        with _score_pool_lock:
            if _score_pool is None:
                _score_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="q-scorer")
    return _score_pool


def _eval_freeze_episodic(task_id: str) -> bool:
    """Wave BO-3: EvalTower requests (knowledge fence installed) must not mutate episodic.db.

    Excludes the task from the idle backlog sweep too. No-op in production / seed_batch.
    """
    if os.environ.get("ORCHESTRATOR_EVAL_FREEZE_EPISODIC", "1") != "1":
        return False
    from src.repl_environment import knowledge_fence

    if knowledge_fence.current() is None:
        return False
    from src.runtime import quiescence

    quiescence.exclude_task(task_id)
    return True


_deferred_scoring: ContextVar[tuple[str, list[Callable[[], None]]] | None] = ContextVar(
    "deferred_scoring", default=None
)


@contextmanager
def defer_completed_task_scoring(task_id: str):
    """Submit scoring once after a multi-step task has resolved its outcome."""
    submissions: list[Callable[[], None]] = []
    token = _deferred_scoring.set((task_id, submissions))
    try:
        yield
    finally:
        _deferred_scoring.reset(token)
        if submissions:
            submissions[-1]()


def _submit_completed_task(state: "AppState", task_id: str) -> None:
    _get_score_pool().submit(_do_score, state, task_id)


def score_completed_task(
    state: "AppState",
    task_id: str,
    *,
    force_role: str | None = None,
    real_mode: bool = False,
) -> None:
    """Fire-and-forget task scoring in the Q-scorer thread pool.

    Scoring involves embedder calls (port 8090) which are synchronous HTTP.
    Running in the event loop would block all concurrent requests.

    Args:
        state: Application state containing Q-scorer.
        task_id: The task ID to score.
        force_role: Optional forced role from request context.
        real_mode: Whether request was real_mode.
    """
    from src.backends.prompt_layout import current_request_source, is_non_learning_source

    if is_non_learning_source(current_request_source()):
        return
    if should_skip_background_scoring(force_role=force_role, real_mode=real_mode):
        return
    scorer = getattr(state, "q_scorer", None)
    enabled = getattr(state, "q_scorer_enabled", False)
    if scorer is None or enabled is not True:
        return
    # INF-78 OAB-3 (R2): a quiescent_after request starts no trailing scoring, and its task
    # is excluded from the idle backlog so it is not scored later either. No-op otherwise.
    from src.runtime import quiescence

    if _eval_freeze_episodic(task_id) or quiescence.suppress_scoring(task_id):
        return
    deferred = _deferred_scoring.get()
    if deferred is not None and deferred[0] == task_id:
        deferred[1].append(partial(_submit_completed_task, state, task_id))
        return
    _submit_completed_task(state, task_id)


def should_skip_background_scoring(
    *,
    force_role: str | None = None,
    real_mode: bool = False,
) -> bool:
    """Return True when background task scoring should be suppressed.

    Forced-role real-mode calls are benchmark/eval probes where rewards are
    injected externally (e.g., /chat/reward). Skipping background scoring
    reduces extra embedder/lock load that can skew latency measurements.
    """
    return bool(force_role) and bool(real_mode)


def score_completed_task_for_request(
    state: "AppState",
    task_id: str,
    *,
    force_role: str | None = None,
    real_mode: bool = False,
) -> None:
    """Request-aware wrapper around score_completed_task()."""
    score_completed_task(
        state,
        task_id,
        force_role=force_role,
        real_mode=real_mode,
    )


def score_completed_task_with_mode(
    state: "AppState",
    task_id: str,
    mode: str = "direct",
) -> None:
    """Fire-and-forget task scoring with execution mode context.

    Args:
        state: Application state containing Q-scorer.
        task_id: The task ID to score.
        mode: Execution mode used ("direct", "react", or "repl").
    """
    from src.backends.prompt_layout import current_request_source, is_non_learning_source

    if is_non_learning_source(current_request_source()):
        return
    scorer = getattr(state, "q_scorer", None)
    enabled = getattr(state, "q_scorer_enabled", False)
    if scorer is None or enabled is not True:
        return
    from src.runtime import quiescence

    if _eval_freeze_episodic(task_id) or quiescence.suppress_scoring(task_id):
        return
    _get_score_pool().submit(_do_score, state, task_id, mode)


def shutdown_scoring() -> None:
    """Shutdown the Q-scorer thread pool. Called during app lifespan shutdown.

    The pool will be lazily recreated on the next submit call, making this
    safe across multiple test lifespan cycles.
    """
    global _score_pool
    with _score_pool_lock:
        if _score_pool is not None:
            _score_pool.shutdown(wait=False)
            _score_pool = None


def store_external_reward(
    state: "AppState",
    task_description: str,
    action: str,
    reward: float,
    context: dict | None = None,
    embedding: list[float] | None = None,
    action_type: str = "routing",
) -> bool:
    """Store an externally-computed reward in MemRL.

    Public API for external reward injection (e.g., from the MemRL learning loop).
    Bypasses progress log reader and directly updates episodic memory.

    Args:
        state: Application state with Q-scorer and episodic store.
        task_description: Description of the task that was scored.
        action: The action taken (e.g., "frontdoor:direct").
        reward: Pre-computed reward value (-1.0 to 1.0).
        context: Optional additional context to store with the memory.
        embedding: Precomputed embedding for task_description (avoids re-embedding).
        action_type: Episodic namespace for the action.

    Returns:
        True if reward was stored, False otherwise.
    """
    if not features().memrl:
        return False

    if not state.q_scorer or not state.episodic_store:
        return False

    try:
        result = state.q_scorer.score_external_result(
            task_description=task_description,
            action=action,
            reward=reward,
            context=context or {},
            embedding=embedding,
            action_type=action_type,
        )
        if state.progress_logger:
            state.progress_logger.flush()
        return result.get("memories_created", 0) > 0 or result.get("memories_updated", 0) > 0
    except Exception as e:
        logger.warning(f"External reward storage failed: {e}", exc_info=True)
        return False


async def background_cleanup(state: "AppState") -> None:
    """Background task for opportunistic cleanup when idle.

    Processes backlog of unscored tasks when server has no active requests.
    This catches any tasks that weren't scored immediately (e.g., from restarts).

    Args:
        state: Application state to check for idle and Q-scorer availability.
    """
    while True:
        try:
            # Check every 10 seconds
            await asyncio.sleep(10)

            if not _background_scoring_enabled():
                continue

            # INF-78 OAB-3 (R2): stay quiet while any quiescent_after request (served by ANY
            # worker) holds the post-reply window; the file-based hold is cross-process.
            from src.runtime import quiescence

            if quiescence.quiet_active():
                continue

            # Only run when idle and Q-scorer is available
            # Note: Don't call ensure_memrl_initialized() here - only init on real use
            if state.active_requests == 0 and state.q_scorer and state.q_scorer_enabled:
                # Score a small batch of pending tasks (run in thread to avoid
                # blocking the event loop — this does DB reads + embeddings).
                # should_stop ends an in-flight batch between tasks when a quiescent request
                # arrives; skip_task keeps its suppressed tasks out of the backlog for good.
                quiescence.prune_exclusions()
                results = await asyncio.to_thread(
                    state.q_scorer.score_pending_tasks,
                    should_stop=quiescence.quiet_active,
                    skip_task=quiescence.is_excluded,
                )

                if results and not results.get("skipped"):
                    tasks_processed = results.get("tasks_processed", 0)
                    if tasks_processed > 0 and state.progress_logger:
                        state.progress_logger.flush()

        except asyncio.CancelledError:
            break
        except Exception as e:
            # Log background task errors but continue running
            logger.warning(f"Background cleanup error: {e}", exc_info=True)


def _build_graph_retriever(state: "AppState", embedder, retrieval_config):
    """Build the Kuzu-backed GraphEnhancedRetriever, or return None to fall back.

    Expected degradations (``kuzu`` not installed; graph file locked by another
    uvicorn worker) log exactly one WARNING line with no traceback (NIB2-78).
    Anything else is unexpected and keeps its traceback.
    """
    from orchestration.repl_memory.graph_backend import (
        graph_backend_unavailable_reason,
        is_kuzu_lock_contention,
    )

    fallback = "failure/hypothesis graph scoring inactive, using TwoPhaseRetriever"
    reason = graph_backend_unavailable_reason()
    if reason is not None:
        logger.warning("Graph layer disabled: %s; %s", reason, fallback)
        return None

    failure_graph = hypothesis_graph = None
    try:
        from orchestration.repl_memory.failure_graph import FailureGraph
        from orchestration.repl_memory.hypothesis_graph import HypothesisGraph
        from orchestration.repl_memory.retriever import GraphEnhancedRetriever

        failure_graph = FailureGraph()
        hypothesis_graph = HypothesisGraph()
        retriever = GraphEnhancedRetriever(
            store=state.episodic_store,
            embedder=embedder,
            failure_graph=failure_graph,
            hypothesis_graph=hypothesis_graph,
            config=retrieval_config,
        )
    except Exception as e:
        for graph in (failure_graph, hypothesis_graph):
            if graph is not None:
                try:
                    graph.close()
                except Exception:
                    logger.debug("graph close after failed init raised", exc_info=True)
        if is_kuzu_lock_contention(e):
            logger.warning(
                "Graph layer disabled in this worker (pid %d): graph DB is held by another "
                "process (%s); %s",
                os.getpid(),
                str(e).splitlines()[0],
                fallback,
            )
        else:
            logger.warning(
                "GraphEnhancedRetriever init failed, falling back to TwoPhaseRetriever: %s",
                e,
                exc_info=True,
            )
        return None

    state.failure_graph = failure_graph
    state.hypothesis_graph = hypothesis_graph
    logger.info("MemRL initialized with GraphEnhancedRetriever (specialist routing)")
    return retriever


_MEMRL_INIT_LOCK = threading.RLock()


def ensure_memrl_initialized(state: "AppState") -> bool:
    """Lazy-load MemRL components on first real use.

    This function respects the memrl feature flag - if disabled, returns False
    immediately without attempting to load any MemRL components.

    MemRL components are only needed for:
    - Real inference with Q-scoring/HybridRouter
    - Background Q-value updates

    Args:
        state: Application state to initialize.

    Returns:
        True if MemRL is initialized and available, False otherwise.
    """
    # Check feature flag first
    if not features().memrl:
        return False

    with _MEMRL_INIT_LOCK:
        return _ensure_memrl_initialized_locked(state)


def _ensure_memrl_initialized_locked(state: "AppState") -> bool:
    """Initialize MemRL components while holding ``_MEMRL_INIT_LOCK``."""
    if state._memrl_initialized:
        return state.q_scorer is not None

    # Mark as initialized (even if it fails) to prevent repeated attempts
    state._memrl_initialized = True

    # Ensure optional imports are loaded
    if EpisodicStore is None or TaskEmbedder is None or QScorer is None:
        logger.warning("MemRL feature enabled but imports not available")
        return False

    try:
        _require_live_q_scorer_priors()
        state.episodic_store = EpisodicStore()
        embedder = TaskEmbedder()
        reader = ProgressReader()
        config = ScoringConfig(
            use_claude_judge=False,  # Basic mode only - no LLM required
            min_score_interval_seconds=30,  # Background cleanup interval
            batch_size=10,  # Process 10 tasks per cleanup round
        )
        state.q_scorer = QScorer(
            store=state.episodic_store,
            embedder=embedder,
            logger=state.progress_logger,
            reader=reader,
            config=config,
        )

        # Initialize HybridRouter for learned routing using centralized retrieval defaults.
        retrieval_config = RetrievalConfig()

        # Phase 3: Use GraphEnhancedRetriever when specialist routing is enabled
        if features().specialist_routing:
            retriever = _build_graph_retriever(state, embedder, retrieval_config)
            if retriever is None:
                retriever = TwoPhaseRetriever(
                    store=state.episodic_store,
                    embedder=embedder,
                    config=retrieval_config,
                )
        else:
            retriever = TwoPhaseRetriever(
                store=state.episodic_store,
                embedder=embedder,
                config=retrieval_config,
            )

        # Load routing hints from registry for rule-based fallback
        # Reuse existing registry if loaded at startup, otherwise load it
        if state.registry is None:
            from src.registry_loader import RegistryLoader

            state.registry = RegistryLoader(validate_paths=False)
        rule_router = RuleBasedRouter(routing_hints=state.registry.routing_hints)

        feature_flags = features()
        routing_models = build_routing_model_bundle(feature_flags, embedder, logger)
        if routing_models.routing_graph is not None:
            state.routing_graph = routing_models.routing_graph

        hybrid_router = HybridRouter(
            retriever=retriever,
            rule_based_router=rule_router,
            **routing_models.hybrid_router_kwargs(),
        )

        # SkillBank: wrap HybridRouter with skill retrieval if enabled
        if getattr(feature_flags, "skillbank", False) and SkillBank is not None and SkillRetriever is not None:
            try:
                skill_dir = _resolve_skillbank_dir(state.episodic_store)
                skill_db_path = skill_dir / "skills.db"
                faiss_dir = skill_dir

                state.skill_bank = SkillBank(
                    db_path=skill_db_path,
                    faiss_path=faiss_dir,
                    # None => marker > env > legacy: 256 for EG2 stores, 1024 legacy.
                    embedding_dim=None,
                )
                state.skill_retriever = SkillRetriever(skill_bank=state.skill_bank)

                if SkillAugmentedRouter is not None:
                    state.hybrid_router = SkillAugmentedRouter(
                        hybrid_router=hybrid_router,
                        skill_retriever=state.skill_retriever,
                        embedder=embedder,
                    )
                    logger.info(
                        "SkillBank initialized: %d skills, wrapped with SkillAugmentedRouter",
                        state.skill_bank.count(),
                    )
                else:
                    state.hybrid_router = hybrid_router
            except Exception as e:
                logger.warning(
                    "SkillBank init failed, continuing without skills: %s", e,
                    exc_info=True,
                )
                state.skill_bank = None
                state.skill_retriever = None
                state.hybrid_router = hybrid_router
        else:
            state.hybrid_router = hybrid_router

        return True
    except Exception as e:
        # MemRL initialization failed - log and continue without it
        logger.warning(f"MemRL initialization failed, continuing without it: {e}", exc_info=True)
        state.q_scorer = None
        state.episodic_store = None
        state.hybrid_router = None
        return False
