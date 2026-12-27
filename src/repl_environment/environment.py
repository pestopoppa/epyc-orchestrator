"""Core REPLEnvironment class, factory function, and restricted variant.

This module assembles all mixins into the final REPLEnvironment class and
provides the create_repl_environment() factory function.
"""

from __future__ import annotations

import ast
import io
import logging
import os
import re
import signal
import threading
import uuid
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from typing import Any, TYPE_CHECKING

from src.repl_environment.types import (
    ExplorationLog,
    ExecutionResult,
    FinalSignal,
    REPLConfig,
    REPLSecurityError,
    REPLDeadline,
    REPLTimeout,
    TOOL_OUTPUT_START,
    TOOL_OUTPUT_END,
    wrap_tool_output,
    neutralise_tool_markers,
)
from src.repl_environment.egress import (
    bound_egress_channel,
    egress_bounds_enabled,
    final_expr_render_enabled,
    get_egress_channel_spec,
)
from src.repl_environment.parallel_dispatch import (
    _ParallelCall,
    _eval_ast_arg,
    _extract_parallel_calls,
    extract_tool_calls,
    execute_parallel_calls,
)
from src.repl_environment.security import (
    ASTSecurityVisitor,
    _HandlerHardener,
    harden_exception_handlers,
)
from src.repl_environment.unicode_sanitizer import sanitize_code_unicode
from src.repl_environment import exception_schema as _exception_schema
from src import denial_hints as _denial_hints
from src.repl_environment.combined_ops import _CombinedOpsMixin
from src.repl_environment.suggestions import _SuggestionsMixin
from src.repl_environment.file_tools import _FileToolsMixin
from src.repl_environment.document_tools import _DocumentToolsMixin
from src.repl_environment.routing import _RoutingMixin
from src.repl_environment.code_search import _CodeSearchMixin
from src.repl_environment.procedure_tools import _ProcedureToolsMixin
from src.repl_environment.context import _ContextMixin
from src.repl_environment.state import _StateMixin
from src.research_context import ResearchContext
from src.security.control_tokens import neutralise_control_tokens

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from orchestration.repl_memory.progress_logger import ProgressLogger


def _get_allowed_file_paths() -> list[str]:
    """Get allowed file path prefixes from config with log-once fallback (A4-20)."""
    from src.repl_environment._paths import file_allowlist

    return file_allowlist()


class _LazyAllowedFilePaths:
    """Non-data descriptor that avoids import-time get_config() reads (A4-21)."""

    def __get__(self, obj: Any, objtype: type | None = None) -> list[str]:
        return _get_allowed_file_paths()


class REPLEnvironment(
    _SuggestionsMixin,
    _CombinedOpsMixin,
    _FileToolsMixin,
    _DocumentToolsMixin,
    _RoutingMixin,
    _CodeSearchMixin,
    _ProcedureToolsMixin,
    _ContextMixin,
    _StateMixin,
):
    """Sandboxed Python REPL with context-as-variable pattern.

    The REPL provides:
    - `context`: The full input as a string (never sent to LLM)
    - `artifacts`: Dict for storing intermediate results
    - `peek(n)`: Return first n characters of context
    - `grep(pattern)`: Regex search in context
    - `FINAL(answer)`: Signal completion with final answer
    - `FINAL_VAR(var_name)`: Signal completion, return variable contents

    When tool_registry is provided:
    - `TOOL(name, **kwargs)`: Invoke a registered tool
    - `list_tools()`: List available tools for current role

    When script_registry is provided:
    - `SCRIPT(id, **kwargs)`: Invoke a prepared script by ID
    - `find_scripts(query)`: Find scripts matching a description
    """

    # Allowed file paths for file operations (security; resolved lazily per A4-21)
    ALLOWED_FILE_PATHS = _LazyAllowedFilePaths()

    def __init__(
        self,
        context: str,
        artifacts: dict[str, Any] | None = None,
        config: REPLConfig | None = None,
        llm_primitives: Any | None = None,  # LLMPrimitives instance
        tool_registry: Any | None = None,  # ToolRegistry instance
        script_registry: Any | None = None,  # ScriptRegistry instance
        role: str | None = None,  # Role for permission checking
        progress_logger: ProgressLogger | None = None,  # For exploration logging
        task_id: str | None = None,  # Task ID for progress logging
        # MemRL components for routing-aware REPL
        retriever: Any | None = None,  # TwoPhaseRetriever for recall/route_advice
        hybrid_router: Any | None = None,  # HybridRouter for route_advice
        # Structured mode for React-style execution
        structured_mode: bool = False,
        tool_context: dict[str, Any] | None = None,
        effect_wal: Any | None = None,
        use_contained_lane: bool | None = None,
        containment_limits: Any | None = None,
        containment_lease: Any | None = None,
    ):
        """Initialize the REPL environment.

        Args:
            context: The full input context (stored as variable, not in LLM prompt).
            artifacts: Optional dict of pre-existing artifacts from previous turns.
            config: Optional configuration for timeouts, output caps, etc.
            llm_primitives: Optional LLMPrimitives instance for llm_call/llm_batch.
            tool_registry: Optional ToolRegistry for TOOL() invocations.
            script_registry: Optional ScriptRegistry for SCRIPT() invocations.
            role: Role name for permission checking (e.g., "frontdoor", "coder_escalation").
            progress_logger: Optional ProgressLogger for logging exploration events.
            task_id: Optional task ID for associating exploration logs with tasks.
            retriever: Optional TwoPhaseRetriever for recall/route_advice.
            hybrid_router: Optional HybridRouter for route_advice.
            structured_mode: If True, enforce one-tool-per-turn React-style execution.
            tool_context: Optional context dict for cascading tool policy (e.g. no_web).
        """
        self._contained_lane = None
        if use_contained_lane is None:
            use_contained_lane = os.environ.get(
                "ORCHESTRATOR_REPL_CONTAINED_LANE", ""
            ).strip().lower() in ("1", "true", "yes", "on")
        self._use_contained_lane = bool(use_contained_lane)
        self._containment_limits = containment_limits
        self._containment_lease = containment_lease
        self.context = context
        self.artifacts = artifacts if artifacts is not None else {}
        self.config = config if config is not None else REPLConfig()
        self.llm_primitives = llm_primitives
        self.progress_logger = progress_logger
        self.task_id = task_id or str(uuid.uuid4())
        self.tool_registry = tool_registry
        self.script_registry = script_registry
        self.role = role or "worker_general"  # Default to restricted role
        self.tool_context = tool_context or {}
        self._effect_wal = effect_wal
        if (
            effect_wal is not None
            and self.tool_registry is not None
            and hasattr(self.tool_registry, "attach_effect_wal")
            and getattr(self.tool_registry, "effect_wal", None) is None
        ):
            self.tool_registry.attach_effect_wal(effect_wal)

        # A timed-out REPL request may leave its worker thread running. Keep
        # this environment terminal so its late mutations cannot be executed
        # again or checkpointed as a completed turn.
        self._timeout_terminal = False

        # MemRL components for routing-aware functions (recall, route_advice)
        self._retriever = retriever
        self._hybrid_router = hybrid_router

        # Structured mode: React-style one-tool-per-turn execution
        # Can be set via config or constructor parameter (constructor takes precedence)
        self._structured_mode = structured_mode or self.config.structured_mode
        self._tool_chain_mode = os.environ.get("ORCHESTRATOR_TOOL_CHAIN_MODE", "seq").strip().lower()
        if self._tool_chain_mode not in {"legacy", "seq", "dep"}:
            self._tool_chain_mode = "seq"
        self._tool_chain_parallel_mutations = (
            os.environ.get("ORCHESTRATOR_TOOL_CHAIN_PARALLEL_MUTATIONS", "").strip().lower()
            in {"1", "true", "yes", "on"}
        )

        # Execution state
        self._final_answer: str | None = None
        self._provisional_answers: list[dict[str, Any]] = []
        self._provisional_seq: int = 0
        self._provisional_turn: int = 0
        self._execution_count = 0
        self._turn_counter = 0
        self._session_id = task_id or uuid.uuid4().hex[:8]
        from src.repl_environment.session_artifacts import session_artifact_root

        artifact_root = session_artifact_root()
        self._session_artifact_base = Path(os.path.realpath(artifact_root.parent))
        self._session_artifact_nonce = uuid.uuid4().hex
        self._session_artifact_dir = (
            self._session_artifact_base / artifact_root.name / self._session_artifact_nonce
        )
        self._session_read_artifacts: dict[str, tuple[str, int, int, int, int]] = {}
        self._last_spill_summary: str | None = None  # Rolling summary across spills
        self._spill_summary_failures: int = 0
        self._spill_summary_warned: bool = False
        self._tool_invocations = 0  # Count of TOOL()/CALL() invocations
        self._cell_tool_call_counts: dict[str, int] = {}
        self._active_counted_tool: str | None = None
        # Request-local invocation records (SimpleNamespace with tool_name,
        # elapsed_ms, success, chain_id, caller_type, result) captured at the
        # single _invoke_tool chokepoint (context.py), in call order. This is the
        # ONLY source the API uses for per-request tool telemetry — the shared
        # ToolRegistry invocation log is a process-global bounded diagnostic ring,
        # so reading it leaks other concurrent requests' tools into this one. Per-REPL (per request), so it is inherently request-scoped.
        self._invoked_tools: list = []
        self._active_tool_chain_id: str | None = None
        self._active_tool_chain_index: int = 0
        self._active_tool_chain_meta: dict[str, Any] | None = None
        self._chain_execution_log: list[dict[str, Any]] = []
        self._task_manager: Any = None
        self._task_type: str = "chat"

        # Exploration tracking (for forced exploration validation)
        self._exploration_calls = 0  # Count of peek/grep/llm_call calls
        self._exploration_log = ExplorationLog()  # Detailed exploration log

        # Grep hits buffer for two-stage summarization pipeline
        self._grep_hits_buffer: list[dict[str, Any]] = []

        # Key findings buffer for session persistence
        self._findings_buffer: list[dict[str, Any]] = []

        # Research context tracker for tool result lineage
        self._research_context = ResearchContext()
        self._last_research_node: str | None = None

        # Thread-safe locks for parallel read-only tool dispatch:
        # _state_lock protects _exploration_calls, _cell_tool_call_counts, _provisional_answers.
        # _research_lock protects _research_context.add and _last_research_node without
        # blocking _state_lock during research tracking.
        self._state_lock = threading.Lock()
        self._research_lock = threading.Lock()

        # Feature flags (lazy import to avoid circular deps)
        from src.features import features as _get_features
        self._features = _get_features()
        self._deferred_tool_results = bool(self._features.deferred_tool_results)
        # HIL-15: observed dependency logging (default OFF; nothing is constructed when off).
        self._dependency_log = None
        if getattr(self._features, "observed_dependency_logging", False):
            from src.trace.dependency_log import DependencyLog, trace_store_sink

            self._dependency_log = DependencyLog(str(self._session_id), sink=trace_store_sink())
            self._exploration_log.dependency_log = self._dependency_log
        # TOC-SUPERSEDE-REPL-LOG: per-turn tool-call + tool-output capture (default OFF; None == zero overhead).
        self._supersede_tool_log: list[dict[str, Any]] | None = None
        if getattr(self._features, "toc_supersede_repl_log", False):
            self._supersede_tool_log = []
            self._exploration_log.supersede_log = self._supersede_tool_log
        # HIL-13a: step-level tool events for the L2 scan (default OFF; nothing is constructed when off).
        self._step_events = None
        self._replay_recorder = None
        _replay_on = bool(getattr(self._features, "replay_recording", False))   # HIL-16, default OFF
        if not _replay_on:
            # CM-5: handles on => a handle-using run is recorded for replay unless REPLAY_RECORDING is set explicitly
            from src.repl_environment.codemode_tools import replay_default_on

            _replay_on = replay_default_on()
        if getattr(self._features, "step_event_logging", False) or _replay_on:
            from src.trace.step_events import StepEventLog, trace_store_sink as _step_sink

            self._step_events = StepEventLog(str(self._session_id), role=self.role, sink=_step_sink())
            if _replay_on:
                from src.trace.replay.cas import CAS
                from src.trace.replay.record import ReplayRecorder, trace_store_sink as _turn_sink

                _cas = CAS()
                self._step_events.cas = _cas
                self._replay_recorder = ReplayRecorder(str(self._session_id), _cas, sink=_turn_sink(), role=self.role)
            self._exploration_log.step_events = self._step_events
            self._step_events.attach(self)

        # INF-78 OAB-7: a request-carried context bundle (attach_context_bundle). None ==
        # the historical string `context`, unchanged.
        self._context_bundle = None
        # The bundle's print cap and preview size, COPIED at attach time so code that
        # reaches (and mutates) the bundle object cannot lift the cap.
        self._bundle_print_cap_bytes: int | None = None
        self._bundle_preview_chars: int | None = None

        # UTM-B1: session-scoped trace navigation tools join this request's registry (flag
        # ``trace_navigation_tools``, default off) so the picker/stubs see them. Before the
        # query_memory clone below, which copies the registry it is given.
        if self.tool_registry is not None:
            from src.repl_environment import trace_navigation_tools as _trace_nav

            if _trace_nav.enabled():
                self.tool_registry = _trace_nav.registry_with_trace_navigation(self.tool_registry, self)

        if (self.tool_registry is not None and self.llm_primitives is not None
                and os.environ.get("ORCHESTRATOR_QUERY_MEMORY", "").strip().lower()
                in {"1", "true", "yes", "on"}):
            from src.repl_environment.query_memory import registry_with_query_memory

            self.tool_registry = registry_with_query_memory(self.tool_registry, self)

        # A2 hooks are request-local and installed only when a guard is enabled.
        # Keep the default methods (and raw return objects) entirely unchanged.
        from src.features import features as _tool_features

        _a2 = _tool_features()
        if _a2.tool_output_envelope or _a2.tool_output_attest_canary or _a2.tool_preexec_gate:
            from src.security.runtime_hooks import RuntimeHooks

            self._runtime_hooks = RuntimeHooks.for_tool_dispatch(_a2)
            self._dispatch_tool = self._runtime_hooks.wrap_dispatch(self._dispatch_tool)
            self._registry_invoke_observed = self._runtime_hooks.wrap_dispatch(
                self._registry_invoke_observed
            )

        # Build restricted globals
        self._globals = self._build_globals()
        # Snapshot built-in/injected globals so get_state() can highlight
        # user-defined variables created by model code in later turns.
        self._builtin_global_keys = frozenset(self._globals.keys())

    @property
    def timed_out(self) -> bool:
        """Whether execution timed out and this environment is terminal."""
        return self._timeout_terminal

    @property
    def timeout_error(self) -> str:
        """Canonical user-facing error for this environment's timeout."""
        return f"REPLTimeout: Execution timed out after {self.config.timeout_seconds}s"

    # Deadline re-arm interval: if model code swallows the deadline exception (bare
    # ``except:`` / ``except BaseException``) the alarm fires again this often.
    _DEADLINE_REARM_S = 1

    def _make_deadline_handler(self, state: dict):
        """SIGALRM handler raising ``REPLDeadline`` (a BaseException) and re-arming itself,
        so neither ``except Exception`` nor a swallowed first alarm can bypass the timeout."""
        seconds = self.config.timeout_seconds

        def deadline_handler(signum, frame):
            state["hit"] = True
            try:
                signal.alarm(self._DEADLINE_REARM_S)
            except Exception:  # pragma: no cover
                pass
            raise REPLDeadline(f"Execution timed out after {seconds}s")

        return deadline_handler

    def _contained_execute(self, code: str, start_time: float) -> ExecutionResult:
        """Opt-in contained CPython lane (D-RI-CONTAIN). Fail-closed: never falls back to exec()."""
        import time

        def _err(text: str) -> ExecutionResult:
            return ExecutionResult(
                output="",
                is_final=False,
                error=self._bound_error(text),
                elapsed_seconds=time.perf_counter() - start_time,
            )

        try:
            if self._contained_lane is None:
                from src.repl_environment.contained_lane import ContainedPythonLane

                self._contained_lane = ContainedPythonLane(
                    self._containment_limits, acquire_lease=self._containment_lease
                )
            res = self._contained_lane.execute(code)
        except TimeoutError:
            self.close()
            return _err("[ERROR: contained lane timed out; child killed]")
        except Exception as exc:  # fail closed, bounded
            self.close()
            return _err(f"[ERROR: contained lane failed: {type(exc).__name__}]")
        out = str(res.get("output", ""))
        if res.get("truncated"):
            out += "\n[output truncated]"
        err = res.get("error")
        final = res.get("final")
        error_text = None
        detail = None
        if not res.get("ok", False) and isinstance(err, dict):
            error_text = f"{str(err.get('type', 'Error'))[:64]}: {str(err.get('message', ''))[:200]}"
            detail = {
                "type": str(err.get("type", ""))[:64],
                "message": str(err.get("message", ""))[:200],
                "truncated": bool(err.get("truncated")),
            }
        return ExecutionResult(
            output=out,
            is_final=final is not None,
            final_answer=final,
            error=error_text,
            elapsed_seconds=time.perf_counter() - start_time,
            error_detail=detail,
        )

    def restore_contained_state(self, state: dict[str, Any]) -> None:
        """Lease-gated warm-state restore into the contained lane."""
        if not self._use_contained_lane:
            raise RuntimeError("contained lane is not enabled")
        if self._contained_lane is None:
            from src.repl_environment.contained_lane import ContainedPythonLane

            self._contained_lane = ContainedPythonLane(
                self._containment_limits, acquire_lease=self._containment_lease
            )
        self._contained_lane.restore_state(state)

    def close(self) -> None:
        """Kill and reap the contained child, if any."""
        lane, self._contained_lane = self._contained_lane, None
        if lane is not None:
            lane.close()

    def close_child_lane(self) -> dict[str, Any]:
        """Kill and reap this request's contained child, if one was started (D-RI-CONTAIN-T2)."""
        from src.repl_environment import child_lane as _child_lane

        return _child_lane.close_lane(self)

    def mark_timed_out(self) -> str:
        """Make timeout terminal for this environment and return its error."""
        self._timeout_terminal = True
        return self.timeout_error

    def _timeout_result(self, start_time: float) -> ExecutionResult:
        import time

        return ExecutionResult(
            output="",
            is_final=False,
            error=self.timeout_error,
            elapsed_seconds=time.perf_counter() - start_time,
        )

    # Modules safe for import inside the REPL sandbox.  These are
    # pure-computation or data-structure libraries — no filesystem,
    # network, or process-spawning capabilities.
    SAFE_IMPORT_MODULES: frozenset[str] = frozenset({
        # Standard library — math & data
        "math", "cmath", "decimal", "fractions", "statistics",
        "random", "numbers",
        # Standard library — data structures & iteration
        "collections", "itertools", "functools", "operator",
        "heapq", "bisect", "array", "queue",
        # Standard library — string & text
        "re", "string", "textwrap", "unicodedata",
        # Standard library — time (read-only)
        "time", "datetime", "calendar",
        # Standard library — misc safe
        "copy", "enum", "dataclasses", "typing",
        "json", "csv", "io", "struct", "base64",
        "hashlib", "hmac", "secrets",
        "pprint", "reprlib",
        # Scientific computing (if installed)
        "numpy", "scipy", "sympy", "mpmath",
        # uuid: pure id generation. pathlib is deliberately NOT listed:
        # Path.read_text/open would bypass the file sandbox.
        "uuid",
    })
    # Safe modules NOT eagerly pre-loaded (slow import); `import X` stays in the
    # code and resolves through _safe_import.
    _LAZY_SAFE_MODULES: frozenset[str] = frozenset({"sympy", "mpmath"})

    @classmethod
    def preloaded_modules(cls) -> dict[str, Any]:
        """name -> module for every installed, eagerly pre-loaded SAFE_IMPORT_MODULES entry."""
        import importlib

        out: dict[str, Any] = {}
        for name in sorted(cls.SAFE_IMPORT_MODULES - cls._LAZY_SAFE_MODULES):
            try:
                out[name] = importlib.import_module(name)
            except Exception:  # noqa: BLE001 - optional module not installed/broken
                continue
        return out
    # Read-only REPL-callable helpers (safe for parallel dispatch).
    # This covers non-registry built-ins like peek/grep plus utility calls.
    _READ_ONLY_REPL_TOOLS: frozenset[str] = frozenset({
        "peek", "grep", "list_dir", "file_info", "list_tools",
        "recall", "list_findings", "registry_lookup", "my_role",
        "route_advice", "list_procedures", "get_procedure_status",
        "context_len", "find_scripts", "benchmark_compare", "fetch_report",
        "code_search", "doc_search",
        "search_tools", "describe_tool", "handles", "load",  # codemode CM-2/CM-5 (flag-gated)
    })
    _CHAINABLE_REPL_TOOLS: frozenset[str] = frozenset({
        "run_shell",
        "run_python_code",
        "file_write_safe",
        "log_append",
        "benchmark_run",
    })
    _PARALLEL_MUTATION_REPL_TOOLS: frozenset[str] = frozenset({
        "run_shell",
        "file_write_safe",
        "log_append",
        "benchmark_run",
    })

    def _build_globals(self) -> dict[str, Any]:
        """Build the restricted globals dict for exec()."""
        import builtins

        # Build safe builtins from the builtins module
        safe_builtins = {}
        for name in self.config.allowed_builtins:
            if hasattr(builtins, name):
                safe_builtins[name] = getattr(builtins, name)

        # Safe import: allows whitelisted modules only
        _safe_modules = self.SAFE_IMPORT_MODULES

        def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
            top = name.split(".")[0]
            if top not in _safe_modules:
                raise ImportError(
                    f"Module '{name}' is not allowed in the REPL sandbox. "
                    f"Allowed: {', '.join(sorted(_safe_modules))}"
                )
            return builtins.__import__(name, globals, locals, fromlist, level)

        safe_builtins["__import__"] = _safe_import

        # Pre-load every SAFE_IMPORT_MODULES entry (single source of truth) so
        # _strip_import_lines() dropping a plain `import X` never causes a NameError.
        _preloaded = self.preloaded_modules()

        globals_dict = {
            "__builtins__": safe_builtins,
            "__name__": "__main__",  # Needed for class definitions in exec()
            # Context variables. With a context bundle attached, `context` is its counted
            # view -- also after a checkpoint restore or reset() rebuilds these globals.
            "context": (self.context if getattr(self, "_context_bundle", None) is None
                        else self._bundle_view()),
            "artifacts": self.artifacts,
            # Safe modules (pre-loaded; derived from SAFE_IMPORT_MODULES)
            **_preloaded,
            # Built-in functions
            "peek": self._peek,
            "read_file": self._read_session_file,
            "grep": self._grep,
            "FINAL": self._final,
            "FINAL_VAR": self._final_var,
            "STUCK": self._stuck,
            # Curation: mark a variable as worth keeping, with a note (D-d)
            "remember": self.remember,
            # Document processing tools
            "ocr_document": self._ocr_document,
            "analyze_figure": self._analyze_figure,
            "extract_figure": self._extract_figure,
            # File system tools
            "list_dir": self._list_dir,
            "file_info": self._file_info,
            # Archive tools
            "archive_open": self._archive_open,
            "archive_extract": self._archive_extract,
            "archive_file": self._archive_file,
            "archive_search": self._archive_search,
            # Web tools
            "web_search": self._web_search,
            "web_fetch": self._web_fetch,
            # Combined operations (feature-gated by REPL_COMBINED_OPS env var)
            "batch_web_search": self._batch_web_search,
            "search_and_verify": self._search_and_verify,
            "peek_grep": self._peek_grep,
            "batch_llm_query": self._batch_llm_query,
            "workspace_scan": self._workspace_scan,
            # Memory tools
            "recall": self._recall,
            # Code & document retrieval (NextPLAID multi-vector search)
            "code_search": self._code_search,
            "doc_search": self._doc_search,
            # Session persistence tools
            "mark_finding": self._mark_finding,
            "list_findings": self._list_findings,
            # Routing & self-assessment tools
            "escalate": self._escalate,
            "my_role": self._my_role,
            "route_advice": self._route_advice,
            "delegate": self._delegate,
            "fetch_report": self._fetch_report,
            # Shell tools (sandboxed)
            "run_shell": self._run_shell,
            "run_python_code": self._run_python_code,
            # Self-management procedure tools
            "run_procedure": self._run_procedure,
            "list_procedures": self._list_procedures,
            "get_procedure_status": self._get_procedure_status,
            "checkpoint_create": self._checkpoint_create,
            "checkpoint_restore": self._checkpoint_restore,
            "registry_lookup": self._registry_lookup,
            "registry_update": self._registry_update,
            "benchmark_run": self._benchmark_run,
            "benchmark_compare": self._benchmark_compare,
            "gate_run": self._gate_run,
            "log_append": self._log_append,
            "file_write_safe": self._file_write_safe,
            # Long context exploration tools
            "chunk_context": self._chunk_context,
            "summarize_chunks": self._summarize_chunks,
            "context_len": self._context_len,
        }

        # Add LLM primitives if available (wrapped for exploration tracking)
        if self.llm_primitives is not None:
            globals_dict["llm_call"] = self._tracked_llm_call
            globals_dict["llm_batch"] = self._tracked_llm_batch

        # Add tool registry functions if available
        if self.tool_registry is not None:
            globals_dict["TOOL"] = self._tool_repl
            globals_dict["CALL"] = self._call_tool
            globals_dict["list_tools"] = self._list_tools

        # codemode CM-2/4/5: flag-gated additions (nothing is added unless an ORCHESTRATOR_REPL_* flag is on)
        from src.repl_environment.codemode_tools import install as _install_codemode_tools

        _install_codemode_tools(self, globals_dict)

        # UFH14-B1e: flag-gated non-terminal PROVISIONAL(answer) primitive (default off)
        from src.features import features as _get_features

        if getattr(_get_features(), "provisional_answer", False) is True:
            globals_dict["PROVISIONAL"] = self._provisional

        from src.typed_decisions.give_up_schema import explicit_giveup_enabled

        if explicit_giveup_enabled():
            globals_dict["give_up"] = self._give_up

        # Add script registry functions if available
        if self.script_registry is not None:
            globals_dict["SCRIPT"] = self._invoke_script
            globals_dict["find_scripts"] = self._find_scripts

        hooks = getattr(self, "_runtime_hooks", None)
        if hooks is not None:
            # Direct builtins bypass TOOL/CALL, including shell execution. Preserve
            # their positional signatures when checking arguments before dispatch.
            guarded_names = self._READ_ONLY_REPL_TOOLS | {
                "read_file", "run_shell", "run_python_code", "run_procedure",
                "registry_update", "benchmark_run", "gate_run", "log_append",
                "file_write_safe", "SCRIPT",
                "web_search", "web_fetch", "batch_web_search", "search_and_verify",
                "peek_grep", "batch_llm_query", "workspace_scan", "ocr_document",
                "analyze_figure", "extract_figure", "archive_open", "archive_extract",
                "archive_file", "archive_search",
            }
            for name in guarded_names:
                if name in globals_dict:
                    from src.prompt_builders.codemode_stubs import stubs_enabled
                    # C3 read_file returns raw text for json.loads; scanning stays on.
                    raw_text = name == "read_file" and stubs_enabled()
                    globals_dict[name] = hooks.wrap_dispatch(
                        globals_dict[name], tool_name=name, wrap=not raw_text
                    )

        # CT-12.3c: REPL data functions return RAW text (the agent's code may write
        # it back to files / tool args). Neutralisation happens only at model-bound
        # boundaries: last_output in the prompt builder, llm_call/llm_batch args.
        self._count_tool_calls(globals_dict)
        return globals_dict

    # Per-snippet tool-call budget (0 disables). Default 1000, not Monty's 100: code
    # mode's point is one snippet looping over a batch (e.g. 200 items x read+write),
    # and every REPL helper is charged, so 100 would truncate exactly those jobs.
    # 1000 still stops runaway loops; the wall-clock deadline is the hard bound.
    # Env: ORCHESTRATOR_REPL_MAX_TOOL_CALLS.  Reset at the start of every execute().
    @staticmethod
    def _max_tool_calls() -> int:
        try:
            return max(0, int(os.environ.get("ORCHESTRATOR_REPL_MAX_TOOL_CALLS", "1000")))
        except ValueError:
            return 1000

    def _charge_tool_call(self, name: str) -> None:
        cap = self._max_tool_calls()
        self._snippet_tool_calls = getattr(self, "_snippet_tool_calls", 0) + 1
        if cap and self._snippet_tool_calls > cap:
            raise RuntimeError(
                f"Tool-call budget exceeded: more than {cap} tool calls in one snippet "
                f"(at {name}); split the work across turns or batch it."
            )
        from src.repl_environment import codemode_guards as _cm_guards

        if _cm_guards.enabled():
            if getattr(self, "_active_counted_tool", None) == name:
                return
            from src.repl_environment.parallel_dispatch import locked_state

            per_tool_cap = _cm_guards.resolve_per_tool_call_cap(getattr(self, "config", None))
            with locked_state(self):
                counts = getattr(self, "_cell_tool_call_counts", None)
                if counts is None:
                    counts = self._cell_tool_call_counts = {}
                _cm_guards.check_and_increment_tool_call(counts, name, per_tool_cap)

    def _count_tool_calls(self, globals_dict: dict) -> None:
        """Wrap REPL-exposed bound-method tools so each call is charged to the snippet.
        TOOL/CALL are charged inside ``_invoke_tool`` (also reached by chains); FINAL*
        are control signals, not tools."""
        import functools as _ft
        import inspect as _inspect

        for key, fn in list(globals_dict.items()):
            if key in ("TOOL", "CALL") or key.startswith("FINAL") or not _inspect.ismethod(fn):
                continue
            if getattr(fn, "__self__", None) is not self:
                continue

            def _make(k, f):
                @_ft.wraps(f)
                def counted(*a, **kw):
                    self._charge_tool_call(k)
                    prev = getattr(self, "_active_counted_tool", None)
                    self._active_counted_tool = k
                    try:
                        return f(*a, **kw)
                    finally:
                        self._active_counted_tool = prev
                return counted

            globals_dict[key] = _make(key, fn)

        # D-RI-CONTAIN (e): per-tool argument validation (flag default OFF; a no-op returning the
        # same objects when off). Applied last so a bad argument is refused before it is charged.
        from src.repl_environment import tool_arg_validation as _tav

        if _tav.flag_enabled():
            for key in _tav.TOOL_SPECS:
                if key in globals_dict:
                    globals_dict[key] = _tav.wrap_tool(key, globals_dict[key])

    def _register_session_artifact(self, path: str, task_id: str) -> bool:
        """Record one graph-produced tmp file for this REPL, never a directory grant."""
        import os
        import stat

        if not task_id or task_id != self.task_id or not os.path.isabs(path):
            return False
        try:
            absolute = os.path.abspath(path)
            parent = os.path.dirname(absolute)
            if parent != str(self._session_artifact_dir):
                return False
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            base_fd = os.open(self._session_artifact_base, flags)
            try:
                root_fd = os.open(self._session_artifact_dir.parent.name, flags, dir_fd=base_fd)
                try:
                    parent_fd = os.open(self._session_artifact_nonce, flags, dir_fd=root_fd)
                finally:
                    os.close(root_fd)
            finally:
                os.close(base_fd)
            try:
                parent_stat = os.fstat(parent_fd)
                fd = os.open(os.path.basename(absolute), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                             dir_fd=parent_fd)
                try:
                    info = os.fstat(fd)
                    if not stat.S_ISREG(info.st_mode):
                        return False
                    self._session_read_artifacts[absolute] = (
                        parent, parent_stat.st_dev, parent_stat.st_ino, info.st_dev, info.st_ino,
                    )
                finally:
                    os.close(fd)
            finally:
                os.close(parent_fd)
            return True
        except (OSError, ValueError):
            return False

    def _read_session_file(self, path: str):
        """Use the registered read_file tool, preserving its permission and telemetry gates."""
        import os

        from src.repl_environment.session_artifacts import registry_artifact_read

        absolute = os.path.abspath(path)
        tool = getattr(self.tool_registry, "_tools", {}).get("read_file")
        if self.tool_registry is None:
            if absolute not in self._session_read_artifacts:
                raise PermissionError("not a registered session artifact")
            result = {"success": True, "content": self._read_registered_artifact(absolute, -1, 0)}
        else:
            if tool is None:
                raise ValueError("Unknown tool: read_file")
            handler = getattr(tool, "handler", None)
            trusted_builtin = (
                getattr(handler, "__module__", None) == "src.builtin_tools"
                and getattr(handler, "__qualname__", None) == "_register_file_tools.<locals>.read_file"
            )
            if absolute in self._session_read_artifacts and trusted_builtin:
                with registry_artifact_read(absolute, self._read_registered_artifact):
                    result = self._invoke_tool("read_file", path=absolute)
            else:
                result = self._invoke_tool("read_file", path=path)
        try:
            from src.features import features
            if features().context_arm_ab is True and absolute in self._session_read_artifacts:
                raw = result.output if getattr(result, "ok", False) else result
                if isinstance(raw, dict) and raw.get("success") is True:
                    self._exploration_log.add_event("read_file", {"file_path": absolute}, raw.get("content", ""))
        except Exception:
            _log.debug("read_file exploration telemetry failed", exc_info=True)  # Experiment telemetry must never affect the permitted read.
        from src.prompt_builders.codemode_stubs import stubs_enabled
        if stubs_enabled():
            from src.repl_environment.codemode_tools import ToolCallError, objectify
            raw = objectify(result)
            if isinstance(raw, dict) and ("success" in raw or "error" in raw or "content" in raw):
                if raw.get("success") is False or ("error" in raw and "content" not in raw):
                    raise ToolCallError(str(raw.get("error") or "read_file failed"))
                if isinstance(raw.get("content"), str):
                    return raw["content"]
            return raw
        return result

    def _validate_file_path(self, path: str) -> tuple[bool, str | None]:
        """Validate that a file path is allowed.

        Args:
            path: Path to validate.

        Returns:
            Tuple of (is_valid, error_message).
        """
        import os

        # BEP harness (Phase 1, #1/#2): when ORCHESTRATOR_EDIT_ROOT is active, a RELATIVE model
        # path resolves under the scratch task-root (not the process cwd), and the task-root is an
        # allowed prefix — so the model inspects/edits the same scratch repo. Default-off:
        # resolve_task_path == os.path.realpath and the allowed list is unchanged → exact parity.
        from src.repl_environment.task_root import (
            get_task_root,
            resolve_task_path,
            task_root_active,
        )

        resolved = resolve_task_path(path)
        from src.repl_environment.session_artifacts import is_reserved_artifact_path

        if is_reserved_artifact_path(path) or is_reserved_artifact_path(resolved):
            return False, "session artifact paths require a read capability"
        from src.repl_environment.task_root import request_scope

        scope = request_scope()
        if scope is not None:
            # INF-78 OAB-1: a task_root-scoped request reads ONLY its root plus the explicit
            # read_roots (writes are gated separately in _file_write_safe).
            denial = scope.read_denial(resolved)
            if denial is not None:
                return False, denial
            from src.repl_environment.knowledge_fence import check_path

            fence_denial = check_path(resolved)
            if fence_denial is not None:
                return False, fence_denial
            return True, None
        if task_root_active():
            # ISOLATION (BEP/DCP A/B): the model may touch ONLY the scratch task-root. The prior
            # code APPENDED the scratch root to the global allowed set (llm_root + /tmp), but the
            # scratch lives under /tmp, so the global /tmp prefix let every outside path (/tmp/x,
            # ../x, the orchestrator tree) validate — a real isolation leak (operator-found
            # 2026-05-27). Restrict to the scratch root ONLY; realpath both sides so a symlinked
            # /tmp (or trailing-slash differences) still match.
            tr = os.path.realpath(str(get_task_root()))
            allowed_prefixes = [tr if tr.endswith("/") else f"{tr}/"]
        else:
            allowed_prefixes = list(self.ALLOWED_FILE_PATHS)
        from src.repl_environment._paths import is_path_under_any

        if is_path_under_any(resolved, allowed_prefixes):
            # AP-54 eval knowledge fence: no-op unless the request carried
            # `eval_fence` (then it records the path, and denies when armed).
            from src.repl_environment.knowledge_fence import check_path

            fence_denial = check_path(path)
            if fence_denial is not None:
                return False, fence_denial
            return True, None
        return False, f"Path not in allowed locations: {allowed_prefixes}"

    def _maybe_wrap_tool_output(self, output: str) -> str:
        """Return wrapped tool output in legacy mode, raw output in deferred mode.

        Deferred mode emits NO TOOL_OUTPUT markers, so there is no block for content
        to close or spoof; the raw value stays in a REPL variable and reaches a
        prompt only if the model prints it, via ``last_output`` (control-token
        neutralised in ``builder.py``).  Legacy mode escapes markers inside the
        content, and records the escaped form so the exact-string strip fallback
        still matches what was emitted.
        """
        enforce_bounds = egress_bounds_enabled()
        from src.security.datafilter_sanitizer import (
            is_enabled as _df_enabled,
            shadow_inspect_tool_output as _df_shadow_inspect,
        )

        if _df_enabled():
            _df_tel = _df_shadow_inspect(output)
            if _df_tel is not None and isinstance(getattr(self, "artifacts", None), dict):
                self.artifacts.setdefault("_datafilter_audit", []).append(_df_tel.to_dict())
        if self._deferred_tool_results:
            if enforce_bounds:
                output, _ = bound_egress_channel("tool_output", output)
            return output
        output = neutralise_tool_markers(output)
        if enforce_bounds:
            spec = get_egress_channel_spec("tool_output")
            overhead_chars = len(TOOL_OUTPUT_START) + len(TOOL_OUTPUT_END)
            overhead_bytes = len((TOOL_OUTPUT_START + TOOL_OUTPUT_END).encode("utf-8"))
            output, _ = bound_egress_channel(
                "tool_output",
                output,
                max_chars=max(0, spec.max_chars - overhead_chars),
                max_bytes=max(0, spec.max_bytes - overhead_bytes),
            )
        self.artifacts.setdefault("_tool_outputs", []).append(output)
        return wrap_tool_output(output)

    def _get_read_only_tools(self) -> set[str]:
        """Return the unified read-only tool set for REPL dispatch/telemetry."""
        tools = set(self._READ_ONLY_REPL_TOOLS)
        if self.tool_registry and hasattr(self.tool_registry, "get_read_only_tools"):
            try:
                tools.update(self.tool_registry.get_read_only_tools())
            except Exception:
                _log.debug("_get_read_only_tools failed", exc_info=True)
        return tools

    def _validate_code(self, code: str) -> None:
        """Validate code for dangerous patterns using AST analysis.

        Args:
            code: Python code to validate.

        Raises:
            REPLSecurityError: If dangerous patterns detected or syntax is invalid.
        """
        # First, try to parse the code to get an AST
        try:
            tree = ast.parse(code, mode="exec")
        except SyntaxError:
            # Let the actual execution handle syntax errors for better messages
            return

        # Run AST-based security analysis
        visitor = ASTSecurityVisitor()
        visitor.visit(tree)

        if visitor.violations:
            violation = visitor.violations[0]
            # Provide actionable hints for common cases
            hints = ""
            if "input()" in violation:
                hints = (
                    " Hint: input() is not available in the REPL. "
                    "For competitive programming solutions that read from stdin, "
                    "wrap your solution in a string and use "
                    'CALL("run_python_code", code=your_code_string, stdin_data=test_input) '
                    "to test it, then FINAL(your_code_string) to submit."
                )

            elif "exec()" in violation or "eval()" in violation:
                hints = (
                    " Hint: use run_python_code(code_string, stdin_data) "
                    "to test code, or write code directly (it is executed "
                    "automatically). Do NOT use exec()/eval()."
                )
            elif "open()" in violation:
                hints = (
                    " Hint: use peek(path) to read files or "
                    "file_write_safe(path, content) to write."
                )
            elif "import " in violation:
                hints = (
                    " Hint: for competitive programming solutions that need sys/os, "
                    "wrap your solution in a string and use "
                    'CALL("run_python_code", code=your_code_string, stdin_data=test_input) '
                    "to test it, then FINAL(your_code_string) to submit."
                )
            from src.prompt_builders.codemode_prompt import prompt_v2_enabled

            if prompt_v2_enabled():  # ORCHESTRATOR_CODEMODE_PROMPT=v2: hints that match the sandbox contract (no run_python_code, real signatures)
                _fn = violation.split("(")[0].strip()
                hints = {
                    "open": " Hint: read files with read_file(path) or peek(n, file_path=path); write with file_write_safe(path, content).",
                    "eval": " Hint: eval/exec/compile are blocked; write the code directly.",
                    "exec": " Hint: eval/exec/compile are blocked; write the code directly.",
                    "compile": " Hint: eval/exec/compile are blocked; write the code directly.",
                    "getattr": " Hint: getattr/hasattr/setattr/dir/vars are blocked; use dict.get(key) or try/except.",
                    "hasattr": " Hint: getattr/hasattr/setattr/dir/vars are blocked; use dict.get(key) or try/except.",
                    "dir": " Hint: dir() is blocked; use list_tools() / list_dir(path) to explore.",
                    "vars": " Hint: dir/vars/globals/locals are blocked; use list_tools() / list_dir(path) to explore.",
                    "input": " Hint: input() is not available; the task input is the variable `context`.",
                }.get(_fn, " Hint: see the SANDBOX CONTRACT in the prompt for the blocked names and the allowed helpers.")
                if _fn not in ("open", "eval", "exec", "compile", "getattr", "hasattr", "dir", "vars", "input"):
                    hints = _denial_hints.sandbox_hint_fallback(hints, self.config.allowed_builtins, self.SAFE_IMPORT_MODULES)
            elif not hints:
                hints = _denial_hints.sandbox_hint_fallback(hints, self.config.allowed_builtins, self.SAFE_IMPORT_MODULES)
            raise REPLSecurityError(
                f"Dangerous operation not allowed: {violation}.{hints}"
            )

    def get_chain_execution_log(self) -> list[dict[str, Any]]:
        """Return structured chain execution diagnostics for this REPL session."""
        return [dict(item) for item in self._chain_execution_log]

    def _finalize_active_chain_meta(self) -> None:
        """Persist and clear active chain metadata for the current structured turn."""
        if self._active_tool_chain_meta is not None:
            self._chain_execution_log.append(dict(self._active_tool_chain_meta))
        self._active_tool_chain_id = None
        self._active_tool_chain_index = 0
        self._active_tool_chain_meta = None

    # ------------------------------------------------------------------
    # INF-78 OAB-7: the context bundle as the REPL variable `context`
    # ------------------------------------------------------------------
    def attach_context_bundle(self, bundle: Any) -> None:
        """Bind a request's ``ContextBundle`` to the REPL name ``context``.

        ``self.context`` (the root prompt text) stays a string for the internals that
        read it; the MODEL's ``context`` becomes the counted bundle view, and the
        no-``file_path`` forms of ``peek``/``grep``/``context_len``/``chunk_context``
        read the bundle (counted) instead of the root prompt the model already has.
        From here on every turn's printed output is capped at the bundle's
        ``print_cap_bytes`` -- the only route from a pulled value into the root prompt.
        The cap is copied here, into this environment, and applied from the copy.
        """
        from src.repl_environment.context_bundle import CAP_MARKER_MAX_CHARS

        if hasattr(self, "_restricted_executor"):
            # The RestrictedPython executor keeps its own globals (the string context);
            # a bundle bound here would be silently absent there. /chat never builds it.
            raise ValueError("context bundles are not supported under RestrictedPython execution")
        cap = int(bundle.print_cap_bytes)
        self._bundle_print_cap_bytes = cap
        self._bundle_preview_chars = cap + CAP_MARKER_MAX_CHARS
        self._context_bundle = bundle
        self._globals["context"] = self._bundle_view()

    def _bundle_view(self) -> Any:
        from src.repl_environment.context_bundle import repl_view

        return repl_view(self._context_bundle)

    @property
    def context_bundle(self) -> Any:
        """The attached ``ContextBundle``, or None."""
        return self._context_bundle

    @property
    def bundle_output_preview_chars(self) -> int | None:
        """Output-preview size the graph must allow so a capped turn is not re-truncated
        (None without a bundle: the graph keeps its own preview)."""
        return None if self._context_bundle is None else self._bundle_preview_chars

    def _bundle_begin_turn(self) -> None:
        if self._context_bundle is not None:
            self._context_bundle.begin_turn(self._execution_count)

    def _bundle_cap_output(self, output: str) -> str:
        """Cap one turn's printed output at the bundle's per-turn byte cap (no-op
        without a bundle). Runs BEFORE ``_spill_output``, so a capped turn never spills
        or asks the worker for a summary."""
        if self._context_bundle is None:
            return output
        from src.repl_environment.context_bundle import cap_printed_output

        shown, raw_bytes, shown_bytes, capped = cap_printed_output(
            output, self._bundle_print_cap_bytes)
        try:
            self._context_bundle.record_printed(raw_bytes, shown_bytes, capped)
        except Exception as exc:  # noqa: BLE001 -- accounting never un-caps a turn
            _log.warning("context bundle: print accounting failed: %s", exc)
        return shown

    # TOC-SP-8: error-bearing output is never LLM-summarised (flag default OFF).
    _ERROR_MARKER_RE = re.compile(
        r"\[STDERR\]|^Traceback \(most recent call last\)"
        r"|^\[?exit(?: code| status)?[:= ]+[1-9]\d*\]?",
        re.IGNORECASE | re.MULTILINE,
    )
    _ERROR_HEAD_CHARS = 300
    _ERROR_TAIL_CHARS = 200  # head+tail == the 500-char error budget (graph/helpers.py)

    @staticmethod
    def _spill_error_preserve_enabled() -> bool:
        return os.environ.get("ORCHESTRATOR_REPL_SPILL_ERROR_PRESERVE") == "1"

    def _error_text_for_result(self, text: str) -> str:
        """Exception text for ExecutionResult.error. Flag off: exactly the bundle cap
        (byte-identical to before). Flag on (TOC-SP-8) and over the spill threshold:
        routed through ``_spill_output(..., error=...)`` -> head+tail+peek, no worker."""
        capped = self._bundle_cap_output(text)
        if self._spill_error_preserve_enabled() and len(capped) > self.config.output_cap:
            capped = self._spill_output(capped, error=capped)
        if egress_bounds_enabled():
            capped, _ = bound_egress_channel("traceback", capped)
        return capped

    def _bound_error(self, text: str) -> str:
        """Bound an error/traceback string on the 'traceback' channel when egress bounds are active."""
        if not egress_bounds_enabled():
            return text
        bounded, _ = bound_egress_channel("traceback", text)
        return bounded

    def _should_render_final_expr(self, render_final_expr: bool | None) -> bool:
        """Return True only when cell final-expression auto-rendering is explicitly opted in."""
        if render_final_expr is not None:
            return bool(render_final_expr)
        if getattr(self.config, "opt_in_final_expr_render", False):
            return True
        return final_expr_render_enabled()

    def _exec_cell(self, code: str, *, render_final_expr: bool) -> str:
        """Execute *code* in ``self._globals``; optionally render a trailing expression value."""
        tree = ast.parse(code, mode="exec")
        tail = tree.body[-1] if tree.body else None
        render_helper = (
            not render_final_expr
            and isinstance(tail, ast.Expr)
            and isinstance(tail.value, ast.Call)
            and isinstance(tail.value.func, ast.Name)
            and tail.value.func.id in {
                "CALL", "TOOL", "peek", "grep", "list_dir", "find_files", "file_info",
                "web_search", "web_fetch", "recall", "run_shell",
            }
        )
        if not render_final_expr and not render_helper:
            exec(harden_exception_handlers(code), self._globals)
            return ""
        tree = ast.fix_missing_locations(_HandlerHardener().visit(tree))
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            prefix_body = tree.body[:-1]
            if prefix_body:
                prefix_mod = ast.Module(body=prefix_body, type_ignores=[])
                ast.fix_missing_locations(prefix_mod)
                exec(compile(prefix_mod, "<string>", "exec"), self._globals)
            tail_expr = ast.Expression(body=tree.body[-1].value)
            ast.fix_missing_locations(tail_expr)
            expr_val = eval(compile(tail_expr, "<string>", "eval"), self._globals)
            if expr_val is not None:
                from src.repl_environment.redaction import redact_if_enabled

                expr_repr = (
                    str(expr_val) if render_helper and isinstance(expr_val, str) else repr(expr_val)
                )
                expr_repr = redact_if_enabled(expr_repr)
                channel = "stdout" if render_helper else "final_expr_repr"
                bounded_expr, _ = bound_egress_channel(channel, expr_repr)
                return bounded_expr
            return ""
        exec(compile(tree, "<string>", "exec"), self._globals)
        return ""

    @staticmethod
    def _format_cell_output(
        stdout_raw: str,
        stderr_raw: str,
        final_expr_out: str,
        *,
        egress_bounds: bool,
    ) -> str:
        """Combine stdout, optional opt-in final_expr_repr, and stderr with channel bounds."""
        if egress_bounds:
            stdout_part, _ = bound_egress_channel("stdout", stdout_raw)
            stderr_part = bound_egress_channel("stderr", stderr_raw)[0] if stderr_raw else ""
        else:
            stdout_part = stdout_raw
            stderr_part = stderr_raw

        output = stdout_part
        if final_expr_out:
            if output and not output.endswith("\n"):
                output += "\n"
            output += final_expr_out
        if stderr_part:
            output += "\n[STDERR]\n" + stderr_part
        return output

    def _is_error_bearing(self, output: str, error: str | None) -> bool:
        return bool(error) or bool(self._ERROR_MARKER_RE.search(output))

    def _spill_output(self, output: str, error: str | None = None) -> str:
        """Write full output to file when it exceeds output_cap, return summary.

        Uses a rolling summary pattern: each spill passes the previous summary
        + new tail to the worker, so the summary accumulates knowledge across
        turns (like a compressed scratchpad). The model sees an always-up-to-date
        summary without re-reading earlier spill files.

        Fallback: static head/tail for unit tests or worker failure.

        Args:
            output: Raw execution output string.

        Returns:
            Original output if within cap, or summary string with spill path.
        """
        from src.features import features
        if features().context_arm_ab is True:
            from src.graph.context_arm_ab import settings
            settings()
            if self._context_bundle is not None:
                raise RuntimeError("context arms do not support capped context bundles")
            # The experimental graph applies its own spill preview after logging the
            # complete text that has passed the existing redaction policy.
            return output
        if len(output) <= self.config.output_cap:
            return output

        self._turn_counter += 1

        # 1. Spill full output to file
        spill_dir = Path(self.config.spill_dir) / self._session_id
        spill_dir.mkdir(parents=True, exist_ok=True)
        spill_path = spill_dir / f"turn_{self._turn_counter}.txt"
        spill_path.write_text(output)
        # Registration is itself flag-gated: no capture registry exists by default.
        from src.repl_environment import trace_capture

        trace_capture.register_spill(self, str(spill_path), output)

        lines = output.splitlines()
        n_lines = len(lines)
        header = f"[Output: {len(output)} chars, {n_lines} lines → {spill_path}]"
        # Signatures are peek(n, file_path=None) / grep(pattern, file_path=None): pass the
        # path by keyword, or peek/grep treat it as n / the regex and never read the file.
        footer = (
            f'Use peek(2000, file_path="{spill_path}") or '
            f'grep("<pattern>", file_path="{spill_path}") to inspect.'
        )

        # 1b. TOC-SP-8 (default off): error-bearing output keeps head+tail and the
        #     executable peek marker; it is never worker-summarised or aged out.
        if self._spill_error_preserve_enabled() and self._is_error_bearing(output, error):
            omitted = len(output) - self._ERROR_HEAD_CHARS - self._ERROR_TAIL_CHARS
            return (
                f"{header}\n{output[: self._ERROR_HEAD_CHARS]}\n"
                f"...[{omitted} chars omitted]...\n"
                f"{output[-self._ERROR_TAIL_CHARS:]}\n{footer}"
            )

        # 1c. REPL-EMB-3.1 (default off): extractive summary, verbatim head/tail + top-k
        #     chunks relevant to the cell that produced the output. No worker call.
        if getattr(features(), "spill_extractive_summary", False):
            from src.repl_environment.spill_extract import extractive_summary

            body = extractive_summary(
                output, getattr(self, "_last_cell_code", "") or "", head_chars=600, tail_chars=400
            )
            return f"{header}\n{body}\n{footer}"

        # 2. Try worker summary. role="worker" resolves to worker_general, an alias
        #    on frontdoor's :8070 fleet (Qwen3.6-35B-A3B MTP Q8, CPU) since the
        #    2026-09-22 lineup cutover; it shares that server with frontdoor traffic.
        if self.llm_primitives is not None:
            try:
                # Rolling summary: previous summary + new tail
                # The worker updates the running summary with new information,
                # so the model always has accumulated context.
                ctx_budget = 4000
                tail_budget = ctx_budget
                if self._last_spill_summary:
                    # Reserve space for previous summary context
                    previous_label = "Previous summary:\n"
                    output_label = "\n\nNew output (tail):\n"
                    # An oversized worker reply must not consume or exceed the next
                    # request's existing context budget. Keep at least one new tail char.
                    previous_budget = ctx_budget - len(previous_label) - len(output_label) - 1
                    previous = self._last_spill_summary[:previous_budget]
                    prev_ctx = previous_label + previous + output_label
                    tail_budget = ctx_budget - len(prev_ctx)
                    ctx = prev_ctx + output[-tail_budget:]
                    prompt = (
                        "Update the previous summary with information from this new output. "
                        "Preserve key findings from before, add new results/errors/values. "
                        "Drop details that are superseded by newer output. Max 10 lines."
                    )
                else:
                    # First spill: just summarize the tail
                    ctx = output[-tail_budget:]
                    prompt = (
                        "Summarize this program output concisely. "
                        "Include: key results, error indicators, final values, "
                        "pass/fail counts if present. Max 10 lines."
                    )

                from src.api.routes.worker_fast_routing import llm_call_with_fast_worker_fallback

                summary = llm_call_with_fast_worker_fallback(
                    self.llm_primitives, prompt=prompt,
                    context_slice=neutralise_control_tokens(ctx),  # CT-12.3c: program output
                    fallback_role="worker",
                    n_tokens=512,
                    skip_suffix=True,
                )
                self._last_spill_summary = summary
                return f"{header}\n{summary}\n{footer}"
            except Exception as exc:
                self._spill_summary_failures = getattr(self, "_spill_summary_failures", 0) + 1
                if not getattr(self, "_spill_summary_warned", False):
                    self._spill_summary_warned = True
                    _log.warning(
                        "_spill_output worker summary failed (falling back to static summary): %s",
                        exc,
                        exc_info=True,
                    )
                else:
                    _log.debug("_spill_output worker summary failed", exc_info=True)

        # 3. Fallback: static head/tail
        head = "\n".join(lines[:15])
        tail = "\n".join(lines[-5:]) if n_lines > 20 else ""
        parts = [header, head]
        if tail:
            parts.append(f"...\n[lines {n_lines - 4}–{n_lines}]")
            parts.append(tail)
        parts.append(footer)
        return "\n".join(parts)

    def _finalize_cell_output(self, output: str, error: str | None = None) -> str:
        """Apply codemode_guards middle truncation when enabled; otherwise legacy _spill_output."""
        from src.repl_environment import codemode_guards as _cm_guards

        if _cm_guards.enabled():
            truncated, did_truncate = _cm_guards.truncate_cell_output(output, config=self.config)
            if did_truncate:
                return truncated
        return self._spill_output(output, error=error)

    # ------------------------------------------------------------------
    # Tool-hint injection for failed code that looks like a tool call
    # ------------------------------------------------------------------
    def _import_name_error_hint(self, exc: Exception | None) -> str:
        """One-line hint when a NameError names an allowed or forbidden module."""
        if not isinstance(exc, NameError):
            return ""
        name = getattr(exc, "name", None)
        if not name:
            import re as _re

            m = _re.search(r"name '(\w+)' is not defined", str(exc))
            name = m.group(1) if m else ""
        if not name:
            return ""
        if name in self.SAFE_IMPORT_MODULES:
            return (f"\nHint: '{name}' is an allowed module but is not imported in this cell; "
                    f"add `import {name}` at the top (allowed: {', '.join(sorted(self.SAFE_IMPORT_MODULES))}).")
        from src.repl_environment.security import ASTSecurityVisitor

        if name in ASTSecurityVisitor.FORBIDDEN_MODULES:
            return f"\nHint: module '{name}' is not available in the sandbox."
        return ""

    def _tool_hint_if_relevant(self, code: str, exc: Exception | None = None) -> str:
        """Return a tool-usage hint string if *code* looks like a failed tool call.

        Returns empty string when no hint is appropriate.
        """
        import re as _re

        name_hint = self._import_name_error_hint(exc)
        if name_hint:
            return name_hint

        # Quick patterns that suggest the model tried to call a tool
        _TOOL_PATTERNS = (
            _re.compile(r'"(?:function|name)"\s*:\s*"(\w+)"'),       # JSON tool_call
            _re.compile(r'\b(web_search|web_research|calculator|python|bash)\s*\('),  # direct name()
            _re.compile(r'tool_call', _re.IGNORECASE),
            _re.compile(r'"type"\s*:\s*"function"'),
        )

        if not any(p.search(code) for p in _TOOL_PATTERNS):
            return ""

        # Build hint
        parts: list[str] = [
            "\n--- Tool Usage Hint ---",
            "It looks like you tried to call a tool but the syntax was incorrect.",
            "Use the CALL() function to invoke tools:",
            "  result = CALL('tool_name', arg1=value1, arg2=value2)",
        ]

        # List available tools if registry exists
        try:
            tools = self._list_tools()
            if tools:
                names = [t if isinstance(t, str) else getattr(t, "name", str(t)) for t in tools]
                parts.append(f"Available tools: {', '.join(names)}")
        except Exception:
            _log.debug("_tool_hint_if_relevant list_tools failed", exc_info=True)

        parts.append("Run list_tools() for full details.")
        parts.append("--- End Hint ---")
        return "\n".join(parts)

    def _execute_structured(
        self,
        code: str,
        start_time: float,
        *,
        render_final_expr: bool | None = None,
    ) -> ExecutionResult:
        """Execute in structured (React-style) mode: one tool call per turn.

        This mode enforces the Thought/Action/Observation pattern:
        - Parses code for a single tool function call
        - If FINAL() found, treats as completion
        - If multiple tools, returns error requesting one at a time
        - Otherwise executes single tool and returns observation

        Args:
            code: Python code to execute (should be single tool call).
            start_time: Performance timer start for elapsed_seconds.

        Returns:
            ExecutionResult with observation output or final answer.
        """
        import re
        import time

        if self.timed_out:
            return self._timeout_result(start_time)

        code = sanitize_code_unicode(code)

        # Validate code for dangerous patterns first
        try:
            self._validate_code(code)
        except REPLSecurityError as e:
            self._record_code_log(code, ok=False)
            return ExecutionResult(
                output="",
                is_final=False,
                error=self._error_text_for_result(str(e)),
                elapsed_seconds=time.perf_counter() - start_time,
            )

        self._record_code_log(code, ok=True)

        # Check for FINAL() call - treat as completion.
        # Try triple-quoted strings first (models wrap multi-line code in
        # FINAL('''...''') or FINAL(\"\"\"...\"\"\") — auto_wrap_final
        # also generates this form), then fall back to single-quoted.
        final_match = (
            re.search(r"""\bFINAL\s*\(\s*'{3}(.+?)'{3}\s*\)""", code, re.DOTALL)
            or re.search(r'''\bFINAL\s*\(\s*"{3}(.+?)"{3}\s*\)''', code, re.DOTALL)
            or re.search(r'\bFINAL\s*\(\s*["\'](.+?)["\']\s*\)', code, re.DOTALL)
        )
        final_var_match = re.search(r'\bFINAL_VAR\s*\(\s*["\'](\w+)["\']\s*\)', code)

        if final_match:
            answer = next((g for g in final_match.groups() if g is not None), "")
            return ExecutionResult(
                output="",
                is_final=True,
                final_answer=answer,
                elapsed_seconds=time.perf_counter() - start_time,
            )

        if final_var_match:
            var_name = final_var_match.group(1)
            answer = str(self._globals.get(var_name, f"[Variable '{var_name}' not found]"))
            return ExecutionResult(
                output="",
                is_final=True,
                final_answer=answer,
                elapsed_seconds=time.perf_counter() - start_time,
            )

        # List of known tool functions in the REPL environment
        tool_functions = {
            "peek",
            "grep",
            "llm_call",
            "llm_batch",
            "TOOL",
            "CALL",
            "list_tools",
            "SCRIPT",
            "find_scripts",
            "list_dir",
            "file_info",
            "ocr_document",
            "analyze_figure",
            "extract_figure",
            "archive_open",
            "archive_extract",
            "archive_file",
            "archive_search",
            "web_fetch",
            "recall",
            "mark_finding",
            "list_findings",
            "escalate",
            "my_role",
            "route_advice",
            "delegate",
            "fetch_report",
            "run_shell",
            "run_python_code",
            "run_procedure",
            "list_procedures",
            "get_procedure_status",
            "checkpoint_create",
            "checkpoint_restore",
            "registry_lookup",
            "registry_update",
            "benchmark_run",
            "benchmark_compare",
            "gate_run",
            "log_append",
            "file_write_safe",
            "chunk_context",
            "summarize_chunks",
            "context_len",
        }
        if "PROVISIONAL" in self._globals:
            tool_functions.add("PROVISIONAL")
        if "give_up" in self._globals:
            tool_functions.add("give_up")

        # Count tool function calls using AST, so comments/strings do not
        # trigger false positives.
        call_sites = extract_tool_calls(code, tool_functions)
        tool_calls = [site.func_name for site in call_sites]

        if len(tool_calls) > 1:
            self._active_tool_chain_id = uuid.uuid4().hex[:12]
            self._active_tool_chain_index = 0
            self._active_tool_chain_meta = {
                "chain_id": self._active_tool_chain_id,
                "mode_requested": self._tool_chain_mode,
                "mode_used": "seq",
                "fallback_to_seq": False,
                "parallel_mutations_enabled": self._tool_chain_parallel_mutations,
                "waves": 0,
                "steps": len(tool_calls),
                "wave_timeline": [],
            }
            # Check if ALL tool calls are read-only — if so, allow parallel execution
            # Read-only tools (grep, peek, list_dir, etc.) are safe to run concurrently
            read_only_tools = self._get_read_only_tools()
            tool_names = list(tool_calls)
            all_read_only = all(name in read_only_tools for name in tool_names)
            non_read_only = [name for name in tool_names if name not in read_only_tools]
            chainable_tools = set()
            if self.tool_registry and hasattr(self.tool_registry, "get_chainable_tools"):
                try:
                    chainable_tools = set(self.tool_registry.get_chainable_tools())
                except Exception:
                    chainable_tools = set()
            chainable_tools.update(self._CHAINABLE_REPL_TOOLS)
            blocked_routing_tools = {"delegate", "escalate", "give_up"}
            non_chainable: set[str] = set()
            for name in non_read_only:
                if name in blocked_routing_tools:
                    non_chainable.add(name)
                    continue
                if name in {"TOOL", "CALL"}:
                    # Check wrapped tool eligibility below.
                    continue
                if name not in chainable_tools:
                    non_chainable.add(name)

            # TOOL/CALL wrapping is allowed only if the referenced registry
            # tool is statically known and chain-enabled.
            if self.tool_registry:
                try:
                    parsed = ast.parse(code)
                except SyntaxError:
                    parsed = None
                if parsed is not None:
                    for node in ast.walk(parsed):
                        if not isinstance(node, ast.Call):
                            continue
                        if not isinstance(node.func, ast.Name):
                            continue
                        if node.func.id not in {"TOOL", "CALL"}:
                            continue
                        if not node.args:
                            non_chainable.add(f"{node.func.id}(dynamic)")
                            continue
                        first_arg = node.args[0]
                        if not (
                            isinstance(first_arg, ast.Constant)
                            and isinstance(first_arg.value, str)
                        ):
                            non_chainable.add(f"{node.func.id}(dynamic)")
                            continue
                        wrapped_tool = first_arg.value
                        if wrapped_tool not in chainable_tools:
                            non_chainable.add(f"{node.func.id}({wrapped_tool})")

            non_chainable_sorted = sorted(non_chainable)

            if not all_read_only and non_chainable_sorted:
                self._finalize_active_chain_meta()
                return ExecutionResult(
                    output="",
                    is_final=False,
                    error=(
                        "Structured mode: multi-tool chaining requires chain opt-in for non-read-only tools. "
                        f"Blocked tools: {', '.join(non_chainable_sorted)}. "
                        "Use one tool per turn, or mark tools with allowed_callers=['chain']."
                    ),
                    elapsed_seconds=time.perf_counter() - start_time,
                )
            # All read-only: attempt parallel dispatch via AST extraction
            if all_read_only and self._features.parallel_tools:
                parallel_calls = _extract_parallel_calls(
                    code, self._globals, read_only_tools
                )
                if parallel_calls is not None and len(parallel_calls) > 1:
                    self._active_tool_chain_meta = {
                        "chain_id": self._active_tool_chain_id,
                        "mode_requested": self._tool_chain_mode,
                        "mode_used": "parallel_read_only",
                        "fallback_to_seq": False,
                        "waves": 1,
                        "steps": len(parallel_calls),
                        "wave_timeline": [
                            {
                                "wave_index": 0,
                                "tools": [c.func_name for c in parallel_calls],
                                "mode_used": "parallel_read_only",
                                "elapsed_ms": None,
                                "fallback_to_seq": False,
                                "parallel_mutations_enabled": False,
                            }
                        ],
                    }
                    results = execute_parallel_calls(parallel_calls, self._globals)
                    # Inject results into globals for subsequent code
                    for var_name, value in results.items():
                        if var_name and not var_name.startswith("_result_"):
                            self._globals[var_name] = value
                    # Format combined observation
                    parts = []
                    for c in parallel_calls:
                        key = c.target_var or f"_result_{c.index}"
                        val = results.get(key, "")
                        label = c.target_var or c.func_name
                        parts.append(f"[{label}]: {val}")
                    raw_obs = self._bundle_cap_output(
                        "Observation:\n" + "\n---\n".join(parts)
                    )
                    observation = self._spill_output(raw_obs)
                    self._finalize_active_chain_meta()
                    return ExecutionResult(
                        output=observation,
                        is_final=False,
                        elapsed_seconds=time.perf_counter() - start_time,
                    )
            if self._tool_chain_mode == "dep":
                dep_result = self._execute_dependency_aware_chain(
                    code=code,
                    start_time=start_time,
                    read_only_tools=read_only_tools,
                    tool_functions=tool_functions,
                )
                if dep_result is not None:
                    self._finalize_active_chain_meta()
                    if self._context_bundle is not None:
                        dep_result.output = self._bundle_cap_output(dep_result.output or "")
                        if dep_result.error:
                            dep_result.error = self._bundle_cap_output(dep_result.error)
                    return dep_result
                if self._active_tool_chain_meta is not None:
                    self._active_tool_chain_meta["fallback_to_seq"] = True
                    self._active_tool_chain_meta["mode_used"] = "seq"
            # Fall through to sequential exec()

        # D-RI-CONTAIN-T2: the contained lane runs this fall-through cell too (flag default OFF).
        from src.repl_environment import child_lane as _child_lane

        if _child_lane.enabled():
            lane_res = _child_lane.execute_structured_in_lane(self, code, start_time, tool_calls)
            if self._context_bundle is not None:
                lane_res.output = self._bundle_cap_output(lane_res.output or "")
                if lane_res.error:
                    lane_res.error = self._bundle_cap_output(lane_res.error)
            return lane_res

        try:
            return self._exec_with_alarm(
                code,
                start_time,
                render_final_expr=render_final_expr,
                structured=True,
                tool_calls=tool_calls,
            )
        finally:
            self._finalize_active_chain_meta()

    def _exec_with_alarm(
        self,
        code: str,
        start_time: float,
        *,
        render_final_expr: bool | None = None,
        structured: bool = False,
        tool_calls: list[str] | None = None,
    ) -> ExecutionResult:
        """Shared SIGALRM + stdout/stderr capture + cap -> spill -> suggestions pipeline (A4-15)."""
        import time

        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()
        _deadline_state: dict = {"hit": False}
        timeout_handler = self._make_deadline_handler(_deadline_state)

        old_handler = None
        _alarm_set = False
        try:
            if hasattr(signal, "SIGALRM"):
                try:
                    old_handler = signal.signal(signal.SIGALRM, timeout_handler)
                    signal.alarm(self.config.timeout_seconds)
                    _alarm_set = True
                except ValueError:
                    pass  # Not main thread — skip signal-based timeout

            try:
                egress_bounds = egress_bounds_enabled()
                render_final = self._should_render_final_expr(render_final_expr)
                with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                    final_expr_out = self._exec_cell(code, render_final_expr=render_final)
                if _deadline_state["hit"]:
                    raise REPLDeadline(self.timeout_error)

                output = self._format_cell_output(
                    stdout_capture.getvalue(),
                    stderr_capture.getvalue(),
                    final_expr_out,
                    egress_bounds=egress_bounds,
                )

                from src.repl_environment.redaction import redact_if_enabled

                output = redact_if_enabled(output)

                if structured:
                    output = f"Observation: {output.strip()}" if output else "Observation: [No output]"

                # INF-78 OAB-7: per-turn print cap runs BEFORE _spill_output in BOTH modes
                # so a capped turn never spills uncapped bytes or calls the worker summarizer.
                output = self._bundle_cap_output(output)

                if structured:
                    if egress_bounds:
                        output, _ = bound_egress_channel("tool_output", output)
                    else:
                        output = self._finalize_cell_output(output)
                    _tool_name = tool_calls[0] if tool_calls else ""
                    output = self._maybe_append_suggestions(_tool_name, output)
                    if egress_bounds:
                        output, _ = bound_egress_channel("tool_output", output)
                else:
                    output = self._finalize_cell_output(output)
                    if egress_bounds and not stderr_capture.getvalue() and not final_expr_out:
                        output, _ = bound_egress_channel("stdout", output)

                return ExecutionResult(
                    output=output,
                    is_final=False,
                    elapsed_seconds=time.perf_counter() - start_time,
                )

            except REPLDeadline:
                signal.alarm(0)
                self.mark_timed_out()
                return self._timeout_result(start_time)

            except FinalSignal as e:
                final_out = stdout_capture.getvalue()
                if egress_bounds_enabled():
                    final_out, _ = bound_egress_channel("stdout", final_out)
                output = self._bundle_cap_output(final_out)
                return ExecutionResult(
                    output=output,
                    is_final=True,
                    final_answer=e.answer,
                    elapsed_seconds=time.perf_counter() - start_time,
                )

            except SyntaxError as e:
                hint = self._tool_hint_if_relevant(code, e)
                return ExecutionResult(
                    output="",
                    is_final=False,
                    error=self._error_text_for_result(f"SyntaxError: {e}{hint}"),
                    elapsed_seconds=time.perf_counter() - start_time,
                )

            except Exception as e:
                if isinstance(e, REPLTimeout):
                    self.mark_timed_out()
                    return self._timeout_result(start_time)
                from src.repl_environment.codemode_guards import CodemodeCallLimitError

                error_detail = e.to_dict() if isinstance(e, CodemodeCallLimitError) else None
                hint = "" if error_detail is not None else self._tool_hint_if_relevant(code, e)
                err_out = stdout_capture.getvalue()
                if egress_bounds_enabled():
                    err_out, _ = bound_egress_channel("stdout", err_out)
                return ExecutionResult(
                    output=self._bundle_cap_output(err_out),
                    is_final=False,
                    error=self._error_text_for_result(
                        _exception_schema.format_exception(e, hint=hint)
                    ),
                    elapsed_seconds=time.perf_counter() - start_time,
                    error_detail=error_detail,
                )

        finally:
            if _alarm_set:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)

    def _execute_dependency_aware_chain(
        self,
        *,
        code: str,
        start_time: float,
        read_only_tools: set[str],
        tool_functions: set[str],
    ) -> ExecutionResult | None:
        """Execute top-level tool chains via dependency-wave scheduling.

        Returns None to signal fallback to sequential exec() when analysis
        cannot safely classify the chain.
        """
        import time
        from collections import defaultdict, deque

        try:
            tree = ast.parse(code)
        except SyntaxError:
            return None

        steps: list[dict[str, Any]] = []
        produced_by: dict[str, int] = {}
        for idx, stmt in enumerate(tree.body):
            target_var: str | None = None
            call_node: ast.Call | None = None
            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                    return None
                if not isinstance(stmt.value, ast.Call) or not isinstance(stmt.value.func, ast.Name):
                    return None
                target_var = stmt.targets[0].id
                call_node = stmt.value
            elif isinstance(stmt, ast.Expr):
                if not isinstance(stmt.value, ast.Call) or not isinstance(stmt.value.func, ast.Name):
                    return None
                call_node = stmt.value
            else:
                return None

            func_name = call_node.func.id
            if func_name not in tool_functions:
                return None

            name_refs: set[str] = set()
            for arg_node in list(call_node.args) + [kw.value for kw in call_node.keywords if kw.arg is not None]:
                for n in ast.walk(arg_node):
                    if isinstance(n, ast.Name):
                        name_refs.add(n.id)

            deps = {produced_by[n] for n in name_refs if n in produced_by}
            is_read_only = func_name in read_only_tools
            parallel_mutation_candidate = (
                self._tool_chain_parallel_mutations
                and func_name in self._PARALLEL_MUTATION_REPL_TOOLS
            )

            steps.append(
                {
                    "index": idx,
                    "func_name": func_name,
                    "target_var": target_var,
                    "call_node": call_node,
                    "deps": deps,
                    "is_read_only": is_read_only,
                    "parallel_mutation_candidate": parallel_mutation_candidate,
                }
            )
            if target_var:
                produced_by[target_var] = idx

        if len(steps) < 2:
            return None

        # Build dependency waves (Kahn topological scheduling).
        indegree: dict[int, int] = {s["index"]: len(s["deps"]) for s in steps}
        dependents: dict[int, list[int]] = defaultdict(list)
        for s in steps:
            for dep in s["deps"]:
                dependents[dep].append(s["index"])

        ready = deque(sorted(i for i, d in indegree.items() if d == 0))
        waves: list[list[int]] = []
        scheduled = 0
        while ready:
            current_wave = list(ready)
            ready = deque()
            waves.append(current_wave)
            scheduled += len(current_wave)
            for node in current_wave:
                for dep in dependents.get(node, []):
                    indegree[dep] -= 1
                    if indegree[dep] == 0:
                        ready.append(dep)
            ready = deque(sorted(ready))

        if scheduled != len(steps):
            return None

        step_by_idx = {s["index"]: s for s in steps}
        obs_parts: list[str] = []

        def _eval_call_args(call_node: ast.Call) -> tuple[list[Any], dict[str, Any]] | None:
            args: list[Any] = []
            kwargs: dict[str, Any] = {}
            for arg_node in call_node.args:
                val = _eval_ast_arg(arg_node, self._globals)
                if val is None and not (isinstance(arg_node, ast.Constant) and arg_node.value is None):
                    return None
                args.append(val)
            for kw in call_node.keywords:
                if kw.arg is None:
                    return None
                val = _eval_ast_arg(kw.value, self._globals)
                if val is None and not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                    return None
                kwargs[kw.arg] = val
            return args, kwargs

        def _record_result(step: dict[str, Any], val: Any) -> None:
            key = step["target_var"] or step["func_name"]
            if step["target_var"]:
                self._globals[step["target_var"]] = val
            obs_parts.append(f"[{key}]: {val}")

        for wave in waves:
            wave_started = time.perf_counter()
            wave_steps = [step_by_idx[i] for i in sorted(wave)]
            parallel_calls: list[tuple[dict[str, Any], _ParallelCall]] = []
            serial_steps: list[tuple[dict[str, Any], list[Any], dict[str, Any]]] = []

            for s in wave_steps:
                evaluated = _eval_call_args(s["call_node"])
                if evaluated is None:
                    return None
                args, kwargs = evaluated

                should_parallel = bool(s["is_read_only"] or s["parallel_mutation_candidate"])
                if should_parallel:
                    parallel_calls.append(
                        (
                            s,
                            _ParallelCall(
                                func_name=s["func_name"],
                                args=args,
                                kwargs=kwargs,
                                target_var=s["target_var"],
                                index=s["index"],
                            ),
                        )
                    )
                else:
                    serial_steps.append((s, args, kwargs))

            if parallel_calls:
                only_calls = [pc for _, pc in parallel_calls]
                results = execute_parallel_calls(only_calls, self._globals)
                for s, pc in parallel_calls:
                    key = pc.target_var or f"_result_{pc.index}"
                    val = results.get(key, "")
                    if isinstance(val, str) and val.startswith("[ERROR:"):
                        return ExecutionResult(
                            output="",
                            is_final=False,
                            error=val.removeprefix("[ERROR:").rstrip("]"),
                            elapsed_seconds=time.perf_counter() - start_time,
                        )
                    _record_result(s, val)

            for s, args, kwargs in serial_steps:
                try:
                    val = self._globals[s["func_name"]](*args, **kwargs)
                except Exception as e:
                    return ExecutionResult(
                        output="",
                        is_final=False,
                        error=f"{type(e).__name__}: {e}",
                        elapsed_seconds=time.perf_counter() - start_time,
                    )
                _record_result(s, val)

            wave_elapsed_ms = (time.perf_counter() - wave_started) * 1000.0
            if self._active_tool_chain_meta is not None:
                self._active_tool_chain_meta.setdefault("wave_timeline", []).append(
                    {
                        "wave_index": len(self._active_tool_chain_meta.get("wave_timeline", [])),
                        "tools": [str(s["func_name"]) for s in wave_steps],
                        "mode_used": "dep",
                        "elapsed_ms": round(wave_elapsed_ms, 1),
                        "fallback_to_seq": False,
                        "parallel_mutations_enabled": bool(
                            self._tool_chain_parallel_mutations
                            and any(s["parallel_mutation_candidate"] for s in wave_steps)
                        ),
                    }
                )

        if self._active_tool_chain_meta is not None:
            self._active_tool_chain_meta["mode_used"] = "dep"
            self._active_tool_chain_meta["fallback_to_seq"] = False
            self._active_tool_chain_meta["waves"] = len(waves)
        observation = self._spill_output("Observation:\n" + "\n---\n".join(obs_parts))
        return ExecutionResult(
            output=observation,
            is_final=False,
            elapsed_seconds=time.perf_counter() - start_time,
        )

    def execute(self, code: str, *, render_final_expr: bool | None = None) -> ExecutionResult:
        """Execute model code. Refuses re-entrant calls: a nested ``execute`` would
        reset the outer call's SIGALRM deadline (``signal.alarm(0)`` in its ``finally``)."""
        if getattr(self, "_in_execute", False):
            return ExecutionResult(
                output="",
                is_final=False,
                error="[ERROR: nested REPL execute refused (the outer deadline must stay armed)]",
                elapsed_seconds=0.0,
            )
        self._in_execute = True
        self._last_cell_code = code  # REPL-EMB-3.1: relevance query for the extractive spill
        from src.features import features as _tsf

        if getattr(_tsf(), "tool_surface_logging", False):  # UFH14-TOOLS-1, default off
            from src.repl_environment import tool_surface as _ts

            self._tool_surface_turn = getattr(self, "_tool_surface_turn", 0) + 1
            self._tool_surface_cap_on = bool(getattr(_tsf(), "tool_surface_cap", False))
            _ts.record_turn(self, self._tool_surface_turn)
        self._snippet_tool_calls = 0
        self._cell_tool_call_counts = {}
        _hs = getattr(self, "_handle_store", None)
        if _hs is not None:
            _hs.begin_cell()
        try:
            _res = self._execute_impl(code, render_final_expr=render_final_expr)
            if _hs is not None:  # CM-5: only a cell that succeeded may write handles
                _hs.rollback() if getattr(_res, "error", None) else _hs.commit()
            return _res
        except BaseException:
            if _hs is not None:
                _hs.rollback()
            raise
        finally:
            self._in_execute = False

    def _execute_impl(
        self,
        code: str,
        *,
        render_final_expr: bool | None = None,
    ) -> ExecutionResult:
        """Execute Python code in the sandboxed environment.

        Args:
            code: Python code to execute.
            render_final_expr: Explicit per-call opt-in/out for trailing expression
                auto-rendering. ``None`` delegates to ``REPLConfig.opt_in_final_expr_render``
                and ``features().opt_in_final_expr_render`` (both default ``False``).

        Returns:
            ExecutionResult with output, is_final flag, and optional error.
        """
        import time

        if self.timed_out:
            return self._timeout_result(time.perf_counter())

        self._execution_count += 1
        start_time = time.perf_counter()
        self._bundle_begin_turn()

        # Structured mode: React-style one-tool-per-turn execution
        if self._structured_mode:
            return self._execute_structured(
                code, start_time, render_final_expr=render_final_expr
            )

        # Sanitize Unicode characters that models copy from question text
        code = sanitize_code_unicode(code)

        # Validate code for dangerous patterns
        try:
            self._validate_code(code)
        except REPLSecurityError as e:
            self._record_code_log(code, ok=False)
            return ExecutionResult(
                output="",
                is_final=False,
                error=self._bound_error(str(e)),
                elapsed_seconds=time.perf_counter() - start_time,
            )

        # Record the step for the resume code log (D-c1 measurement input).
        # Recording only — the log is NOT injected into any prompt today.
        self._record_code_log(code, ok=True)

        if getattr(self, "_use_contained_lane", False):
            return self._contained_execute(code, start_time)

        # D-RI-CONTAIN-T2: opt-in killable child lane (ORCHESTRATOR_REPL_CHILD_LANE, default OFF).
        from src.repl_environment import child_lane as _child_lane

        if _child_lane.enabled():
            return _child_lane.execute_in_lane(self, code, start_time)

        return self._exec_with_alarm(
            code,
            start_time,
            render_final_expr=render_final_expr,
            structured=False,
        )


def create_repl_environment(
    context: str,
    artifacts: dict[str, Any] | None = None,
    config: REPLConfig | None = None,
    llm_primitives: Any | None = None,
    tool_registry: Any | None = None,
    script_registry: Any | None = None,
    role: str | None = None,
    use_restricted_python: bool | None = None,
    progress_logger: ProgressLogger | None = None,
    task_id: str | None = None,
    structured_mode: bool = False,
) -> REPLEnvironment:
    """Factory function to create REPL environment with optional RestrictedPython.

    Args:
        context: The full input context.
        artifacts: Optional pre-existing artifacts.
        config: Optional REPL configuration.
        llm_primitives: Optional LLMPrimitives for llm_call/llm_batch.
        tool_registry: Optional ToolRegistry for TOOL() invocations.
        script_registry: Optional ScriptRegistry for SCRIPT() invocations.
        role: Role name for permission checking.
        use_restricted_python: Override feature flag (None = use flag).
        progress_logger: Optional ProgressLogger for exploration logging.
        task_id: Optional task ID for associating exploration logs.
        structured_mode: If True, enforce one-tool-per-turn React-style execution.

    Returns:
        REPLEnvironment instance (may use RestrictedExecutor internally).
    """
    # Check feature flag if not explicitly set
    if use_restricted_python is None:
        from src.features import features

        use_restricted_python = features().restricted_python

    # Try to use RestrictedPython if requested
    if use_restricted_python:
        try:
            from src.restricted_executor import is_available, RestrictedExecutor  # noqa: F401

            if is_available():
                # Create a wrapped environment that uses RestrictedExecutor
                return _RestrictedREPLEnvironment(
                    context=context,
                    artifacts=artifacts,
                    config=config,
                    llm_primitives=llm_primitives,
                    tool_registry=tool_registry,
                    script_registry=script_registry,
                    role=role,
                    progress_logger=progress_logger,
                    task_id=task_id,
                    structured_mode=structured_mode,
                )
        except ImportError:
            pass  # Fall back to standard REPL

    # Standard REPL environment
    return install_monty_lane(REPLEnvironment(
        context=context,
        artifacts=artifacts,
        config=config,
        llm_primitives=llm_primitives,
        tool_registry=tool_registry,
        script_registry=script_registry,
        role=role,
        progress_logger=progress_logger,
        task_id=task_id,
        structured_mode=structured_mode,
    ))


def install_monty_lane(env: REPLEnvironment) -> REPLEnvironment:
    """D-RI-MONTY-LANE: route this environment's cells through the Monty lane when ``monty_repl`` is ON.

    Flag OFF (the default): returns ``env`` untouched without importing the lane. Flag ON: installs the lane on
    ``env`` (same object, ``execute``/``restore`` overridden per instance) or, if the lane cannot be built
    (package missing, containment or worker caps unavailable, pool will not start), leaves ``env`` on CPython.
    """
    try:
        from src.features import features

        if not getattr(features(), "monty_repl", False):
            return env
        from src.repl_environment.monty_adapter import maybe_monty_adapter

        maybe_monty_adapter(env)
    except Exception:  # noqa: BLE001 - the experiment lane must never break environment construction
        import logging

        logging.getLogger(__name__).warning("monty lane install failed; CPython kept", exc_info=True)
    return env


class _RestrictedREPLEnvironment(REPLEnvironment):
    """REPL environment that uses RestrictedPython for execution.

    This is a wrapper around the standard REPLEnvironment that delegates
    execution to RestrictedExecutor for stronger security guarantees.
    """

    def __init__(self, *args, **kwargs):
        """Initialize with RestrictedExecutor."""
        super().__init__(*args, **kwargs)

        # Import here to avoid issues if not available
        from src.restricted_executor import RestrictedExecutor

        # Create restricted executor with same config
        self._restricted_executor = RestrictedExecutor(
            context=self.context,
            artifacts=self.artifacts,
            timeout_seconds=self.config.timeout_seconds,
            output_cap=self.config.output_cap,
            max_grep_results=self.config.max_grep_results,
            llm_primitives=self.llm_primitives,
        )

    def execute(self, code: str, *, render_final_expr: bool | None = None) -> ExecutionResult:
        """Execute using RestrictedPython.

        Args:
            code: Python code to execute.

        Returns:
            ExecutionResult with output, is_final flag, and optional error.
        """
        import time

        if self.timed_out:
            return self._timeout_result(time.perf_counter())

        from src.repl_environment import child_lane as _child_lane

        if _child_lane.enabled():  # D-RI-CONTAIN-T2: the contained lane has its own gates
            return REPLEnvironment.execute(self, code, render_final_expr=render_final_expr)

        # Use the restricted executor
        result = self._restricted_executor.execute(code)

        expected_timeout = f"Execution timed out after {self.config.timeout_seconds}s"
        if result.error == expected_timeout:
            self.mark_timed_out()
            result.error = self.timeout_error

        # Redact credentials from output
        output = result.output
        if output:
            from src.repl_environment.redaction import redact_if_enabled

            output = redact_if_enabled(output)

        error = result.error
        if egress_bounds_enabled():
            if output:
                output, _ = bound_egress_channel("stdout", output)
            if error:
                error, _ = bound_egress_channel("traceback", error)

        # Convert to our ExecutionResult type
        return ExecutionResult(
            output=output,
            is_final=result.is_final,
            final_answer=result.final_answer,
            error=error,
            elapsed_seconds=result.elapsed_seconds,
        )
