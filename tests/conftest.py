#!/usr/bin/env python3
"""Pytest configuration, hermetic fixtures and memory guard. See tests/README.md."""

import atexit
import dataclasses
import fnmatch
import importlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# This conftest is loaded before test modules. Set the construction-time logger
# override before application imports so test-time default loggers stay isolated.
# Keep this as a literal to avoid importing application modules during pytest setup.
_PROGRESS_LOG_DIR_ENV = "ORCHESTRATOR_PROGRESS_LOG_DIR"
_PREVIOUS_PROGRESS_LOG_DIR = os.environ.get(_PROGRESS_LOG_DIR_ENV)
_TEST_PROGRESS_LOG_TEMP = tempfile.TemporaryDirectory(prefix="orchestrator-pytest-progress-")
os.environ[_PROGRESS_LOG_DIR_ENV] = _TEST_PROGRESS_LOG_TEMP.name
# Hermetic API runtime mode (A1-10): replaces PYTEST_CURRENT_TEST sniffing in src/api.
# Literal-path import of a dependency-free module; must run before `src.api` import.
from src.api_runtime_mode import configure as _configure_api_runtime_mode  # noqa: E402

_configure_api_runtime_mode(run_lifespan=False, watch_disconnect=False, inline_plan_calls=True)
# Isolate URE-2 live escalation SQLite writes from data/trace/events.sqlite during pytest.
_TRACE_DB_PATH_ENV = "ORCHESTRATOR_TRACE_DB_PATH"
_TEST_TRACE_DB_TEMP = tempfile.TemporaryDirectory(prefix="orchestrator-pytest-trace-")
os.environ.setdefault(
    _TRACE_DB_PATH_ENV,
    os.path.join(_TEST_TRACE_DB_TEMP.name, "events.sqlite"),
)

# Runtime stores that default into the checkout, pinned to a temp dir for the whole run
# (also before application imports: some bind their path at import).
_TEST_RUNTIME_STORES = tempfile.TemporaryDirectory(prefix="orchestrator-pytest-stores-")
_TEST_TRACE_DB_PATHS: set[Path] = set()
_RUNTIME_STORE_ENVS = {
    "ORCHESTRATOR_DELEGATION_REPORT_DIR": "delegation_reports",
    "AUTOPILOT_EVAL_INSTRUMENT_LEDGER": "eval_instrument_ledger.json",
}
_PREVIOUS_RUNTIME_STORE_ENVS = {key: os.environ.get(key) for key in _RUNTIME_STORE_ENVS}
for _env, _name in _RUNTIME_STORE_ENVS.items():
    os.environ[_env] = os.path.join(_TEST_RUNTIME_STORES.name, _name)

_PRODUCTION_KERNEL_STORE_CPU = Path("/mnt/raid0/llm/kernels/production/cpu")


def _install_hermetic_kernel_store() -> None:
    """Give the suite a stub kernel store when the production one is absent.

    `src.config` resolves `src.registry.kernel_paths.backend_dir()` in dataclass
    default factories, and `src.api` builds a config at import — so without the
    store at `/mnt/raid0/llm/kernels/production/<backend>` this conftest could not
    even be imported, and no test ran anywhere but the production host.

    Only acts when the production store is missing and no store was named
    explicitly, so a run on the production host is unchanged. The stubs are inert
    executables: nothing in mock mode launches them.
    """
    if os.environ.get("ORCHESTRATOR_PATHS_KERNEL_ROOT") or _PRODUCTION_KERNEL_STORE_CPU.is_dir():
        return
    root = Path(tempfile.mkdtemp(prefix="orchestrator-test-kernels-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    os.environ["ORCHESTRATOR_PATHS_KERNEL_ROOT"] = str(root)

    from src.registry import kernel_paths

    for backend, binary in kernel_paths.BACKEND_BINARIES.items():
        backend_dir = kernel_paths.PRODUCTION_ROOT / backend
        backend_dir.mkdir(parents=True)
        stub = backend_dir / binary
        stub.write_text("#!/bin/sh\nexit 0\n")
        stub.chmod(0o755)


def _import_stack_manifest_off_serving_host() -> None:
    """Import `scripts.server.stack_manifest` on a machine smaller than the serving host.

    The module validates the declared lineup against THIS machine's MemTotal at
    import (a deliberate fail-fast for `orchestrator_stack.py`). On a test box that
    leg can only fail: it measures the wrong machine. If the host-RAM leg is the
    ONLY failure, re-import with /proc/meminfo unreadable, which the module already
    reports as host leg UNGATED ("capacity unknown", not "capacity fine"). Every
    other failure — the GPU leg, role classification, declaration parity — is left
    to surface in the tests that import the module, exactly as before.
    """
    try:
        import scripts.server.stack_manifest  # noqa: F401
        return
    except ValueError as exc:
        message = str(exc)
        if "device host (CPU RAM) OVERSUBSCRIBED" not in message or "device ROCm0" in message:
            return
    except Exception:
        return

    real_read_text = Path.read_text

    def read_text_without_meminfo(self, *args, **kwargs):
        if str(self) == "/proc/meminfo":
            raise OSError("hidden by tests/conftest.py: this box is not the serving host")
        return real_read_text(self, *args, **kwargs)

    Path.read_text = read_text_without_meminfo
    try:
        import scripts.server.stack_manifest  # noqa: F401
    except Exception:
        pass
    finally:
        Path.read_text = real_read_text


_install_hermetic_kernel_store()
_import_stack_manifest_off_serving_host()

from src.api.state import AppState  # noqa: E402
from src.config import reset_config  # noqa: E402
from src.config.validation import reset_validation_caches  # noqa: E402

# Memory threshold in GB (fail if less available on production host with -n)
MEMORY_THRESHOLD_GB = 100

# Production host marker path (only enforce the 100 GB RAM guard on the serving host)
_PROD_HOST_SENTINEL = Path("/mnt/raid0/llm")

# Maximum safe parallel workers for this machine
MAX_SAFE_WORKERS = 8


def pytest_addoption(parser):
    """Add custom command-line options."""
    parser.addoption(
        "--run-server",
        action="store_true",
        default=False,
        help="Run tests that require a live llama-server instance",
    )
    parser.addoption(
        "--run-ocr-server",
        action="store_true",
        default=False,
        help="Run tests that require a live OCR server",
    )
    parser.addoption(
        "--run-materialized-trace",
        action="store_true",
        default=False,
        help="Read the host's materialized trace database in the smoke test",
    )
    parser.addoption(
        "--run-live-models",
        action="store_true",
        default=False,
        help="Run tests against live models (requires orchestrator)",
    )


def pytest_configure(config):
    """Check memory and register custom markers before running tests."""
    # Register custom markers
    config.addinivalue_line("markers", "heavy: marks tests that load models (may need more memory)")
    config.addinivalue_line("markers", "real_mode: marks tests that require real inference servers")
    config.addinivalue_line(
        "markers", "requires_server: marks tests that require a live llama-server"
    )
    config.addinivalue_line(
        "markers", "requires_live_models: marks tests that require live orchestrator models"
    )
    config.addinivalue_line("markers", "integration: marks integration tests")
    config.addinivalue_line("markers", "requires_materialized_trace: reads host trace data")
    config.addinivalue_line(
        "markers", "host_paths(path): marks tests requiring specific host filesystem paths"
    )
    config.addinivalue_line(
        "markers", "perf_benchmark: marks timing-sensitive performance benchmarks"
    )
    config.addinivalue_line(
        "markers",
        "real_inference_lock_state: opt out of the hermetic "
        "inference-lock/contention-gate fixture and exercise the real "
        "env-derived lock path / gate host reads.",
    )
    config.addinivalue_line(
        "markers",
        "real_kv_slot_io: opt out of the hermetic KV-slot fixture "
        "(real llama-server slot HTTP helpers + real kv_slots directory).",
    )
    config.addinivalue_line(
        "markers",
        "real_inference_tap: opt out of the hermetic inference-tap "
        "fixture (real INFERENCE_TAP_* env + real on-disk tap sentinel).",
    )
    config.addinivalue_line(
        "markers",
        "repl_in_process: the test needs in-process REPL internals that the opt-in contained child lane "
        "(ORCHESTRATOR_REPL_CHILD_LANE) legitimately replaces (SIGALRM / the in-process deadline handler, mocks of "
        "the in-process executor, unencodable injected globals, validator message text); pin the lane and the "
        "validation flag OFF. Not for tool coverage: the lane brokers the full tool surface, so tool tests run in it.",
    )

    # Check available memory only on the production host (not on dev/CI boxes).
    # Downgrade to a warning when running without pytest-xdist (-n).
    is_prod_host = (
        _PROD_HOST_SENTINEL.is_dir() or os.environ.get("ORCHESTRATOR_PROD_HOST") == "1"
    )
    if is_prod_host and os.environ.get("ORCHESTRATOR_MOCK_MODE") != "true":
        try:
            import psutil

            free_gb = psutil.virtual_memory().available / (1024**3)
            num_workers = getattr(config.option, "numprocesses", None)

            if free_gb < MEMORY_THRESHOLD_GB:
                if num_workers:
                    # Hard fail when spawning parallel workers under critically low RAM
                    pytest.exit(
                        f"DANGER: Only {free_gb:.0f}GB free RAM with -n {num_workers}. "
                        f"Need {MEMORY_THRESHOLD_GB}GB+ for safe parallel testing.\n"
                        "This machine can crash if tests load too many models.\n"
                        "Free up memory or wait for other processes to complete.",
                        returncode=1,
                    )
                else:
                    warnings.warn(
                        f"Low memory: {free_gb:.0f}GB free (threshold {MEMORY_THRESHOLD_GB}GB). "
                        "Running serially without -n.",
                        UserWarning,
                    )
            elif free_gb < MEMORY_THRESHOLD_GB * 2:
                # Warn if memory is getting low
                warnings.warn(
                    f"Low memory: {free_gb:.0f}GB free. Tests may be slow. Consider freeing memory.",
                    UserWarning,
                )
        except ImportError:
            warnings.warn(
                "psutil not installed - cannot check memory. Install with: pip install psutil",
                UserWarning,
            )


_REPO_ROOT = Path(__file__).resolve().parents[1]
_CHECKOUT_LEAK_EXEMPT = (
    "*__pycache__/*",
    ".pytest_cache/*",
    ".hypothesis/*",
    ".coverage*",  # tool caches
    # Leaks seen in a full run with no fix yet; shrink this list, never grow it.
    "logs/.bg_cleanup.lock",
    "logs/dispatch/*",
    "logs/progress/*",
    "logs/serving_calls/*",
    "logs/tool_call_audit.jsonl",
    "orchestration/procedures/state/test_*.json",
    "orchestration/repl_memory/sessions/*",
)


def _checkout_untracked() -> set[str] | None:
    """Untracked and ignored paths in this checkout; None when git cannot say."""
    try:
        out = subprocess.run(
            [
                "git",
                "-C",
                str(_REPO_ROOT),
                "status",
                "--porcelain",
                "--ignored",
                "--untracked-files=all",
                "-z",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    paths = {entry[3:] for entry in out.split("\0") if entry[:2] in ("??", "!!")}
    return {p for p in paths if not any(fnmatch.fnmatch(p, pat) for pat in _CHECKOUT_LEAK_EXEMPT)}


def pytest_sessionstart(session):
    # Leak guard (A6-02): a test that writes into the checkout fails the run. --ignored
    # matters: every leak seen so far (MagicMock/, data/trace, logs/) is gitignored.
    if not hasattr(session.config, "workerinput"):
        session.config._checkout_before = _checkout_untracked()


def pytest_sessionfinish(session, exitstatus):
    before = getattr(session.config, "_checkout_before", None)
    after = _checkout_untracked() if before is not None else None
    leaked = sorted(after - before) if after is not None else []
    if leaked:
        listing = "\n  ".join(leaked[:50])
        session.config.get_terminal_writer().line(
            f"\nTests wrote {len(leaked)} new path(s) into the checkout {_REPO_ROOT}; "
            f"write under tmp_path instead:\n  {listing}",
            red=True,
        )
        if session.exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(scope="session", autouse=True)
def _restore_progress_log_override_after_suite():
    """Keep every default ProgressLogger inside this pytest run's temp directory."""
    yield _TEST_PROGRESS_LOG_TEMP.name
    if _PREVIOUS_PROGRESS_LOG_DIR is None:
        os.environ.pop(_PROGRESS_LOG_DIR_ENV, None)
    else:
        os.environ[_PROGRESS_LOG_DIR_ENV] = _PREVIOUS_PROGRESS_LOG_DIR


@pytest.fixture(scope="session", autouse=True)
def _restore_runtime_store_overrides_after_suite():
    yield
    for key, previous in _PREVIOUS_RUNTIME_STORE_ENVS.items():
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


@pytest.fixture(autouse=True)
def _isolate_trace_store(tmp_path_factory):
    """Redirect default trace APIs, including aliases bound during collection.

    The path is captured in Python argument defaults, so patching the module
    constant alone cannot isolate emit() or ReviewTracingProcessor. Patch the
    callable objects themselves; explicit db_path arguments still work normally.
    A private MonkeyPatch keeps teardown independent of tests' config patches.
    """
    from src.trace import store
    from src.trace.emit import ReviewTracingProcessor, emit

    # Load the navigation surface before rebinding keyword-only defaults too.
    importlib.import_module("src.trace.navigation")
    production_db = store.DEFAULT_DB_PATH
    private_db = tmp_path_factory.mktemp("trace_store") / "events.sqlite"
    _TEST_TRACE_DB_PATHS.add(private_db)
    modules = [
        module
        for name, module in tuple(sys.modules.items())
        if name == "src.trace" or name.startswith("src.trace.")
    ]
    functions = {ReviewTracingProcessor.__init__, emit}
    for module in modules:
        functions.update(
            value
            for value in vars(module).values()
            if inspect.isfunction(value) and value.__module__.startswith("src.trace")
        )

    def redirect(value):
        # A module imported mid-test may retain that test's private default after
        # teardown. Recognize only our own prior paths when the next test begins.
        if isinstance(value, Path) and (value == production_db or value in _TEST_TRACE_DB_PATHS):
            return private_db
        return value

    with pytest.MonkeyPatch.context() as mp:
        # Children must pass this path explicitly via db_path= or CLI --db;
        # Python argument rebinding is local to this pytest worker process.
        mp.setenv("ORCHESTRATOR_TEST_TRACE_DB", str(private_db))
        # Includes CLI/package aliases loaded at collection. Later imports bind
        # the already-private store constant, including the trace sink factories.
        for module in modules:
            current = getattr(module, "DEFAULT_DB_PATH", None)
            if redirect(current) is not current:
                mp.setattr(module, "DEFAULT_DB_PATH", private_db)
        for function in functions:
            defaults = function.__defaults__ or ()
            if any(redirect(value) is not value for value in defaults):
                mp.setattr(function, "__defaults__", tuple(map(redirect, defaults)))
            if function.__kwdefaults__ and any(
                redirect(value) is not value for value in function.__kwdefaults__.values()
            ):
                mp.setattr(
                    function,
                    "__kwdefaults__",
                    {key: redirect(value) for key, value in function.__kwdefaults__.items()},
                )
        yield private_db


@pytest.fixture(scope="session", autouse=True)
def _pin_runtime_feature_flags(tmp_path_factory):
    """Pin the runtime feature-flag file so the suite is REPRODUCIBLE.

    `src.features.runtime_flags_path()` reads
    `orchestration/runtime_flags.json` — a gitignored file the RUNNING API
    rewrites at will (`set_by: api:127.0.0.1`). So unit results depended on
    whatever the live orchestrator last toggled, and could change *mid-run*:
    during a 2026-08-02 attribution pass the `memrl` flag flipped while the
    suite was executing.

    The cost of that was not hypothetical. Comparing a clean-worktree baseline
    against the working tree produced 18 apparent regressions; 17 of them were
    this file, because the worktree never had the live flags. `structured_tool_
    output: true` alone rewrites tool returns into a `ToolOutput` wrapper and
    fails four `test_tool_registry` cases that pass with flags neutral. Any
    attribution done without this pin is measuring operator toggles, not code.

    Pinned to an EMPTY flag set, so every test sees each feature at its declared
    default rather than at whatever production happens to be running. A test
    that specifically exercises flag loading should monkeypatch
    `ORCHESTRATOR_RUNTIME_FLAGS_PATH` to its own fixture; that still works,
    because this only sets the ambient default.
    """
    from src.features import RUNTIME_FLAGS_ENV

    previous = os.environ.get(RUNTIME_FLAGS_ENV)
    neutral = tmp_path_factory.mktemp("runtime_flags") / "runtime_flags.json"
    neutral.write_text(json.dumps({"flags": {}, "version": 1}), encoding="utf-8")
    os.environ[RUNTIME_FLAGS_ENV] = str(neutral)
    try:
        yield neutral
    finally:
        if previous is None:
            os.environ.pop(RUNTIME_FLAGS_ENV, None)
        else:
            os.environ[RUNTIME_FLAGS_ENV] = previous


@pytest.fixture(scope="session", autouse=True)
def _disable_live_telemetry_env():
    """Keep the suite off live host state by forcing each env var to ``"off"``.

    Previous values are restored at session teardown. Tests that exercise one of
    these seams monkeypatch the env var to their own tmp path.
    """
    from src.backends.context_limits import LIVE_ENV as CONTEXT_LIMITS_LIVE_ENV
    from src.backends.serving_calls import LOG_ENV as SERVING_CALLS_LOG_ENV
    from src.retrieval.kb_rag_query_telemetry import LOG_ENV as KB_RAG_LOG_ENV
    from src.runtime.gpu_window import PATH_ENV as GPU_WINDOW_PATH_ENV

    env_vars = (
        # H2: kb_rag.query() would append synthetic queries to the live
        # data/kb_rag/telemetry/query_lengths.jsonl observation.
        KB_RAG_LOG_ENV,
        # Every LlamaServerBackend call writes a record to logs/serving_calls;
        # mocked calls must not mix into the production log.
        SERVING_CALLS_LOG_ENV,
        # A real holder=autokernel MI210 window would refuse every test call to
        # a parked role.
        GPU_WINDOW_PATH_ENV,
        # ContextLimitResolver would read n_ctx from the live llama-server
        # (GET /props); tests must resolve from the registry/injected resolver.
        CONTEXT_LIMITS_LIVE_ENV,
    )
    previous = {name: os.environ.get(name) for name in env_vars}
    for name in env_vars:
        os.environ[name] = "off"
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@pytest.fixture(autouse=True)
def _reset_context_limit_resolver():
    """Drop the process-wide context-limit cache between tests."""
    from src.backends.context_limits import set_context_limit_resolver

    set_context_limit_resolver(None)
    yield
    set_context_limit_resolver(None)


@pytest.fixture(autouse=True)
def _hermetic_long_prefill_lease(tmp_path_factory):
    """Keep tests off the HOST-WIDE long-prefill lease (KVU-15a).

    The lease is an flock on ``{tmp_dir}/kv_prefill_lease.{host}_{port}.lock`` —
    by default ``/mnt/raid0/llm/tmp``, where the LIVE API workers take it. A test
    that admits a long request on ``localhost:8083`` would otherwise hold the
    production lease (and stall real long prefills) for as long as the test
    holds it. Each test gets its own directory, so a lease a test never releases
    cannot leak into the next one either. Only this module's resolver is
    patched, never ``ORCHESTRATOR_TMP_DIR`` (see the
    ``_hermetic_inference_lock_and_contention_gate`` fixture in this file for why
    a global tmp-dir override is the wrong seam).

    Uses a PRIVATE ``MonkeyPatch``, not the ``monkeypatch`` fixture: requesting
    that fixture from an autouse fixture declared before
    ``_reset_config_between_tests`` sets it up earlier and so tears it down
    LATER, i.e. a test's ``monkeypatch.setattr("src.config.get_config", ...)``
    would still be in place when ``reset_config()`` calls
    ``get_config.cache_clear()`` (AttributeError at teardown).
    """
    from src.runtime import long_prefill_lease

    lease_dir = tmp_path_factory.mktemp("hermetic_prefill_lease")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(long_prefill_lease, "lease_dir", lambda: lease_dir)
        yield lease_dir


@pytest.fixture(autouse=True)
def _reset_prefix_history():
    """Fresh KVU-15c prefix history per test: a prefix one test served must not
    credit another's request (its host-wide file already lives in the per-test
    lease dir above)."""
    from src.scheduling.prefix_history import set_prefix_history

    set_prefix_history(None)
    yield
    set_prefix_history(None)


@pytest.fixture(autouse=True)
def _reset_config_between_tests():
    """Ensure config cache and feature flags are clean between tests.

    Prevents env var and feature-flag leaks from one test affecting another.
    Uses reset_config() which clears the lru_cache on get_config().

    reset_config() deliberately leaves ``_REGISTRY_TIMEOUTS_CACHE`` alone, so a test that loaded timeouts from a
    temp/absent registry (or hit the load-failure ``{}`` fallback) poisoned every later ``_registry_timeout`` with
    the hardcoded fallback (frontdoor 90 instead of 180). Reset the validation caches too.
    """
    from src.features import reset_features

    reset_validation_caches()
    reset_config()
    reset_features()
    yield
    reset_features()
    reset_validation_caches()
    reset_config()


@pytest.fixture
def features_override():
    """Typed feature-flag override using ``dataclasses.replace(Features(), **flags)``.

    Raises ``TypeError`` on unknown flag names (unlike unspecced MagicMock patches).
    Cleaned up automatically by ``_reset_config_between_tests``.
    """
    from src.features import Features, set_features

    def _override(**flags):
        feat = dataclasses.replace(Features(), **flags)
        set_features(feat)
        return feat

    return _override


@pytest.fixture
def config_override(monkeypatch):
    """Typed config override using ``dataclasses.replace`` on the real ``get_config()``.

    Accepts section kwargs as either dataclass instances or dicts of field overrides
    (e.g. ``config_override(paths={"tmp_dir": tmp_path})``). Raises ``TypeError`` on
    unknown section or field names.
    """
    from src.config import get_config

    def _override(**sections):
        cfg = get_config()
        updates = {}
        for name, value in sections.items():
            if not hasattr(cfg, name):
                raise TypeError(f"Unknown config section: {name!r}")
            if isinstance(value, dict):
                current_section = getattr(cfg, name)
                updates[name] = dataclasses.replace(current_section, **value)
            else:
                updates[name] = value
        new_cfg = dataclasses.replace(cfg, **updates)
        monkeypatch.setattr("src.config.get_config", lambda: new_cfg)
        return new_cfg

    return _override


def pytest_collection_modifyitems(config, items):
    """Add markers and warnings for parallel execution."""
    # Check if pytest-xdist is being used with too many workers
    try:
        num_workers = config.option.numprocesses
        if num_workers is not None:
            if num_workers == "auto":
                warnings.warn(
                    f"DANGER: pytest -n auto on 192-thread machine will spawn ~192 workers!\n"
                    f"Each worker may load models, causing memory exhaustion.\n"
                    f"Use: pytest -n {MAX_SAFE_WORKERS} instead.",
                    UserWarning,
                )
            elif isinstance(num_workers, int) and num_workers > MAX_SAFE_WORKERS:
                warnings.warn(
                    f"High parallelism: {num_workers} workers requested.\n"
                    f"Recommended max: {MAX_SAFE_WORKERS}. May cause memory issues.",
                    UserWarning,
                )
    except (AttributeError, TypeError):
        # pytest-xdist not installed or not using -n flag
        pass

    if not config.getoption("--run-materialized-trace"):
        skip_trace = pytest.mark.skip(reason="Need --run-materialized-trace to read host trace data")
        for item in items:
            if "requires_materialized_trace" in item.keywords:
                item.add_marker(skip_trace)

    if not config.getoption("--run-live-models"):
        skip_live_models = pytest.mark.skip(reason="Need --run-live-models to run live model tests")
        for item in items:
            if "requires_live_models" in item.keywords:
                item.add_marker(skip_live_models)

    if not config.getoption("--run-server"):
        skip_server = pytest.mark.skip(reason="Need --run-server to run live server tests")
        for item in items:
            if "requires_server" in item.keywords:
                item.add_marker(skip_server)

    for item in items:
        for marker in item.iter_markers(name="host_paths"):
            missing = [str(p) for p in marker.args if not Path(p).exists()]
            if missing:
                item.add_marker(
                    pytest.mark.skip(
                        reason=f"Required host path(s) absent: {', '.join(missing)}"
                    )
                )
                break


@pytest.fixture
def mock_registry():
    """Shared registry mock fixture for chat pipeline tests."""
    registry = MagicMock()
    registry.routing_hints = {}
    return registry


@pytest.fixture
def mock_app_state(mock_registry):
    """Shared AppState mock fixture with common attributes used by route tests."""
    state = MagicMock(spec=AppState)
    state.progress_logger = MagicMock()
    state.hybrid_router = None
    state.tool_registry = MagicMock()
    state.script_registry = MagicMock()
    state.registry = mock_registry
    state.health_tracker = MagicMock()
    state.admission = MagicMock()
    state.increment_active = MagicMock()
    state.decrement_active = MagicMock()
    state.increment_request = MagicMock()
    return state


@pytest.fixture
def mock_llm_primitives():
    """Shared LLM primitives mock fixture with common telemetry fields."""
    primitives = MagicMock()
    primitives._backends = True
    primitives.total_tokens_generated = 100
    primitives.total_prompt_eval_ms = 50
    primitives.total_generation_ms = 200
    primitives._last_predicted_tps = 25.0
    primitives.total_http_overhead_ms = 10
    primitives.get_cache_stats.return_value = {"hits": 5, "misses": 2}
    primitives.llm_call.return_value = "Test response"
    return primitives


@pytest.fixture(autouse=True)
def _isolate_seeding_batch_telemetry(monkeypatch, tmp_path):
    """No test may write the live seeding telemetry (LOOP-SAFETY-C3 / D-B1).

    ``_BATCH_HISTORY_PATH`` is read from the environment at IMPORT, so setting the env
    alone is not enough once ``seeding_telemetry`` is already in ``sys.modules``: patch the
    module attribute under every import spelling too."""
    import sys as _sys

    path = str(tmp_path / "seeding_batch_telemetry.jsonl")
    monkeypatch.setenv("SEEDING_BATCH_TELEMETRY_PATH", path)
    for name, module in list(_sys.modules.items()):
        if name.rsplit(".", 1)[-1] == "seeding_telemetry" and hasattr(
            module, "_BATCH_HISTORY_PATH"
        ):
            monkeypatch.setattr(module, "_BATCH_HISTORY_PATH", path)
    yield


@pytest.fixture(autouse=True)
def _repl_in_process_pin(request, monkeypatch):
    if request.node.get_closest_marker("repl_in_process") is not None:
        monkeypatch.setenv("ORCHESTRATOR_REPL_CHILD_LANE", "0")
        monkeypatch.setenv("ORCHESTRATOR_REPL_TOOL_ARG_VALIDATION", "0")  # also: validator/schema text differs
    yield


@pytest.fixture(autouse=True)
def _hermetic_scout_reserve_dir(tmp_path, monkeypatch):
    """Scout slot reservations are a shared on-disk store; never touch the live one."""
    monkeypatch.setenv("EPYC_SCOUT_RESERVE_DIR", str(tmp_path / "scout-reserve"))
    # Same for the host-wide KV-pool token/queue reservations (kv_pool_admission).
    monkeypatch.setenv("EPYC_KVPOOL_RESERVE_DIR", str(tmp_path / "kvpool-reserve"))
    yield


@pytest.fixture(scope="session")
def _hermetic_inference_tap_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("hermetic_inference_tap")


@pytest.fixture(autouse=True)
def _hermetic_inference_tap(request, monkeypatch, _hermetic_inference_tap_dir):
    """Keep tests out of the LIVE production inference tap.

    `src.runtime.inference_tap.is_active()` is true when EITHER the
    `INFERENCE_TAP_FILE` env var is set OR the on-disk sentinel
    (`<paths.tmp_dir>/.inference_tap_active`, written by the autopilot TUI and
    left in place on this host) names a tap file. A test that drives the
    real `LLMPrimitives._real_call()` with mocked backends therefore appended
    fake sections to the live tap log / `inference_tap_events.jsonl` (the files
    the dashboard reads as live traffic). This fixture clears the env keys and
    points the module's cached sentinel path at a file that never exists, so the
    tap is OFF by default. A test that exercises the tap sets `INFERENCE_TAP_FILE`
    (or its own `_SENTINEL`) itself; its monkeypatch applies after this one.
    """
    if request.node.get_closest_marker("real_inference_tap") is not None:
        yield
        return
    import src.runtime.inference_tap as tap_mod

    monkeypatch.delenv("INFERENCE_TAP_FILE", raising=False)
    monkeypatch.delenv("INFERENCE_TAP_EVENTS_FILE", raising=False)
    monkeypatch.setattr(
        tap_mod, "_SENTINEL", str(_hermetic_inference_tap_dir / ".inference_tap_active")
    )
    monkeypatch.setattr(tap_mod, "_sentinel_cache", ("", 0.0))
    yield


@pytest.fixture(autouse=True)
def _hermetic_kv_slot_io(request, monkeypatch):
    """Keep tests off the LIVE llama-servers' slot API and slot directory.

    `ConcurrencyAwareBackend` tests build backends on `http://localhost:8070`
    (+ 8080/8180), the live frontdoor servers on this host. Any test that reached
    `_migrate_kv` without stubbing the slot helpers made the live :8070 server
    write/restore/erase real KV slot files (disk-leak audit item 3). The helpers
    are replaced with offline doubles that fail closed, and the slot-dir resolver
    returns nothing so no backend lists or sweeps the real directory. A test that
    stubs the helpers itself overrides these (its monkeypatch applies after this).
    """
    if request.node.get_closest_marker("real_kv_slot_io") is not None:
        yield
        return
    import src.backends.concurrency_aware as ca_mod
    import src.backends.kv_slot_files as ks_mod

    monkeypatch.setattr(ca_mod, "_slot_save", lambda *a, **k: None)
    monkeypatch.setattr(ca_mod, "_slot_restore", lambda *a, **k: None)
    monkeypatch.setattr(ca_mod, "_slot_erase", lambda *a, **k: False)
    monkeypatch.setattr(ks_mod, "default_slot_save_dirs", lambda *roles: [])
    yield


@pytest.fixture(autouse=True)
def _hermetic_inference_lock_and_contention_gate(request, tmp_path_factory, monkeypatch):
    """Keep tests off the host's real inference lock and contention-gate state (TD-21).

    A real `LLMPrimitives._real_call()` with mocked backends still reaches the
    cross-role contention gate (reads host `/proc/locks` / region-lock files when
    ORCHESTRATOR_PER_REGION_LOCKS is truthy) and the host-wide fcntl inference lock
    (`<paths.tmp_dir>/heavy_model.lock`, blocks up to 180s on real sessions).

    Surgical seam, NOT an env override: patches ONLY the `get_config` name binding
    inside `src.runtime.inference_lock` (`paths.tmp_dir` -> private dir) and swaps
    the `get_gate()` singleton for one with `active_holders_fn=lambda: {}`. A global
    env/`reset_config()` override rippled into unrelated `get_config()` consumers
    and broke `tmp_path` listings, `test_all_paths_on_raid`, etc. Opt out with
    ``@pytest.mark.real_inference_lock_state``.
    """
    if request.node.get_closest_marker("real_inference_lock_state") is not None:
        yield
        return

    import src.runtime.inference_lock as rt_lock
    from src.scheduling import contention_gate as gate_mod

    # A dedicated tmp dir OUTSIDE this test's own `tmp_path`, so a test that
    # asserts an exact directory listing / file count on its own `tmp_path`
    # never sees this fixture's scratch directory as a surprise extra entry.
    lock_dir = tmp_path_factory.mktemp("hermetic_inference_lock")

    real_get_config = rt_lock.get_config

    def _patched_get_config():
        cfg = real_get_config()
        patched_paths = dataclasses.replace(cfg.paths, tmp_dir=lock_dir)
        return dataclasses.replace(cfg, paths=patched_paths)

    monkeypatch.setattr(rt_lock, "get_config", _patched_get_config)

    previous_gate = gate_mod._GATE_SINGLETON
    with gate_mod._GATE_SINGLETON_LOCK:
        gate_mod._GATE_SINGLETON = gate_mod.ContentionGate(active_holders_fn=lambda: {})

    try:
        yield lock_dir
    finally:
        with gate_mod._GATE_SINGLETON_LOCK:
            gate_mod._GATE_SINGLETON = previous_gate
