"""
Hierarchical Local-Agent Orchestration.

A multi-tier agent system for CPU-optimized LLM inference on AMD EPYC hardware.

Packages:
    api: FastAPI application, routes, request/response models, structured logging
    backends: LLM inference backends (llama.cpp HTTP, completion, speculative)
    classifiers: Intent and complexity classification for task routing
    db: SQLite models for episodic memory, skills, and session storage
    graph: Pydantic-graph orchestration nodes (triage, plan, execute, review)
    llm_primitives: Low-level LLM call wrappers with retry and streaming
    metrics: Inference telemetry and performance counters
    models: Pydantic models for document processing pipeline
    pipeline_monitor: Real-time pipeline health and anomaly detection
    proactive_delegation: Complexity-driven task delegation to specialist agents
    prompt_builders: Role-specific prompt assembly (frontdoor, coder, architect)
    repl_environment: Sandboxed Python REPL with AST security and tool access
    services: Document processing, caching, corpus retrieval services
    session: Session persistence, checkpointing, and document caching
    tools: Callable tool implementations (code, data, file, web, canvas)
    vision: Image/video analysis with CLIP embeddings and batch processing
"""

# --- Compat-alias bootstrap (TD-21; A3-16/A4-08; LOOP-62/RESUME-7) -----------
#
# Each key in ``_COMPAT_ALIASES`` is a backward-compatible top-level name for a
# module that now lives in a subpackage. Three CPython import-machinery hazards
# must be closed together for concurrent cold-start safety:
#
# 1. Abandoned-placeholder race (TD-21): a naive shim body that executes
#    ``sys.modules[__name__] = _real`` without first populating its placeholder
#    leaves concurrent ``from <alias> import X`` callers holding the empty
#    placeholder across ``_lock_unlock_module`` -> ``ImportError``.
# 2. Parent-init bypass window (LOOP-62/RESUME-7): CPython's
#    ``importlib._bootstrap._find_and_load_unlocked`` checks
#    ``if parent not in sys.modules:`` without waiting for
#    ``parent.__spec__._initializing`` to clear. While Thread A is still inside
#    ``src/__init__.py``, Threads B..N importing *different* aliases bypass
#    ``_CompatAliasFinder`` and execute the on-disk ``src/<alias>.py`` shims.
#    We therefore install ``_CompatAliasFinder`` with zero non-builtin imports
#    (no cold ``importlib.abc`` / ``importlib.util`` import delay) *and* keep
#    every on-disk shim independently race-safe using the same pre-populate ->
#    bind-parent -> publish protocol.
# 3. Canonical ``__spec__`` mutation race: returning the target module directly
#    from ``Loader.create_module()`` causes ``_init_module_attrs()`` to
#    temporarily overwrite ``target.__spec__ = alias_spec`` before
#    ``exec_module()`` can restore it, which concurrent readers of
#    ``target.__spec__.name`` can observe. Returning a freshly created staging
#    module pre-populated with ``target``'s attributes keeps ``target.__spec__``
#    and ``target.__name__`` strictly immutable while ``exec_module()`` binds
#    ``src.<attr> = target`` and publishes ``sys.modules[alias] = target``.
#
# This only teaches the import system how to resolve these 16 dotted names; no
# target module is imported eagerly.
import sys as _sys

_COMPAT_ALIASES = {
    "src.concurrency": "src.runtime.concurrency",
    "src.delegation_cache": "src.orchestration.delegation_cache",
    "src.delegation_reports": "src.orchestration.delegation_reports",
    "src.dispatcher": "src.orchestration.dispatcher",
    "src.escalation": "src.orchestration.escalation",
    "src.executor": "src.runtime.executor",
    "src.inference_lock": "src.runtime.inference_lock",
    "src.inference_tap": "src.runtime.inference_tap",
    "src.llm_cache": "src.inference.llm_cache",
    "src.model_server": "src.inference.model_server",
    "src.prefix_cache": "src.inference.prefix_cache",
    "src.registry_loader": "src.registry.registry_loader",
    "src.script_registry": "src.registry.script_registry",
    "src.task_ir": "src.orchestration.task_ir",
    "src.tool_loader": "src.registry.tool_loader",
    "src.tool_registry": "src.registry.tool_registry",
}

_self_spec = getattr(_sys.modules.get(__name__), "__spec__", None)
_ModuleSpec = (
    _self_spec.__class__
    if _self_spec is not None
    else _sys.modules["_frozen_importlib"].ModuleSpec
)
_ModuleType = type(_sys)
_SHIM_PRESERVED_ATTRS = frozenset({
    "__name__",
    "__loader__",
    "__package__",
    "__spec__",
    "__file__",
    "__cached__",
    "__builtins__",
})


class _AlwaysRedirectSpec(_ModuleSpec):
    """``ModuleSpec`` subclass whose ``_initializing`` property stays ``True``.

    ``importlib._bootstrap._find_and_load`` executes two separate steps outside
    ``_ModuleLockManager``: ``module = sys.modules.get(name)`` followed by
    ``getattr(getattr(module, "__spec__", None), "_initializing", False)``.
    If a concurrent thread loads the staging module and its ``__spec__`` onto
    its evaluation stack right before ``sys.modules[alias]`` is swapped to
    ``target``, and the loader exits ``_load_unlocked``'s ``finally`` block
    (setting ``spec._initializing = False``) before that thread reads
    ``_initializing``, CPython would return the abandoned staging module.
    Making ``_initializing`` a read-only ``True`` data descriptor on the
    staging spec itself ensures ``finally: spec._initializing = False`` is a
    no-op, forcing every thread that ever saw the staging module to enter
    ``_ModuleLockManager`` and re-read ``sys.modules[alias]`` (receiving
    ``target``) without ever mutating ``target.__spec__``.
    """

    @property
    def _initializing(self):
        return True

    @_initializing.setter
    def _initializing(self, _value):
        pass


class _CompatAliasLoader:
    """Resolve an alias to its canonical target without mutating target metadata."""

    def create_module(self, spec):
        import importlib

        target = importlib.import_module(_COMPAT_ALIASES[spec.name])
        self._alias = spec.name
        self._attr = spec.name.rpartition(".")[2]
        self._target = target
        staging = _ModuleType(spec.name)
        staging_dict = staging.__dict__
        for key, value in target.__dict__.items():
            if key not in _SHIM_PRESERVED_ATTRS:
                staging_dict[key] = value
        return staging

    def exec_module(self, module):
        parent = _sys.modules.get("src")
        if parent is not None:
            setattr(parent, self._attr, self._target)
        _sys.modules[self._alias] = self._target


class _CompatAliasFinder:
    """Resolves only the names in ``_COMPAT_ALIASES``; defers everything else."""

    def find_spec(self, fullname, path, target=None):
        if fullname not in _COMPAT_ALIASES:
            return None
        return _AlwaysRedirectSpec(fullname, _CompatAliasLoader())


if not any(isinstance(_finder, _CompatAliasFinder) for _finder in _sys.meta_path):
    _sys.meta_path.insert(0, _CompatAliasFinder())
