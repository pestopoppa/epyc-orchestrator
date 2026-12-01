"""TD-21 & LOOP-62: concurrent cold-import safety of all 16 `src.*` compat aliases.

`src/inference_lock.py` and 15 sibling top-level modules under `src/` are
backward-compatible aliases for canonical modules under `src.runtime`,
`src.orchestration`, `src.inference`, and `src.registry`.

Three CPython import-machinery hazards must be closed together:
1. Abandoned-placeholder swap race (TD-21): a shim that runs
   ``sys.modules[__name__] = _real`` without first populating its placeholder
   causes concurrent ``from <alias> import X`` callers waiting on
   ``_lock_unlock_module`` to inspect the abandoned empty placeholder and raise
   ``ImportError`` (~1% under same-alias 24-way concurrency; 100% under mixed
   16-alias cold import on baseline ``main``).
2. Parent-init bypass window (LOOP-62 / RESUME-7): CPython's
   ``importlib._bootstrap._find_and_load_unlocked`` checks
   ``if parent not in sys.modules:`` without waiting for
   ``parent.__spec__._initializing`` to clear. When 24 threads concurrently
   import *different* aliases on a cold interpreter, threads racing past
   ``src/__init__.py`` bypass ``_CompatAliasFinder`` and execute the on-disk
   ``src/<alias>.py`` shims. ``src/__init__.py`` therefore installs
   ``_CompatAliasFinder`` with zero non-builtin imports *and* every on-disk
   shim implements the same pre-populate -> bind-parent -> publish protocol.
3. Canonical ``__spec__`` clobbering race: returning ``target`` directly from
   ``Loader.create_module()`` causes ``_init_module_attrs()`` to transiently
   overwrite ``target.__spec__ = alias_spec`` before ``exec_module()`` can
   restore it. Returning a pre-populated staging module keeps canonical
   ``__spec__`` and ``__name__`` strictly immutable.
"""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

# tests/unit/test_inference_lock_concurrent_import.py -> tests/unit -> tests -> repo root
REPO_ROOT = Path(__file__).resolve().parents[2]
ORCH_SRC = REPO_ROOT / "src"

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

_CANONICAL_SYMBOLS = {
    "src.concurrency": "is_small_worker_role",
    "src.delegation_cache": "DelegationCache",
    "src.delegation_reports": "store_report",
    "src.dispatcher": "DispatchResult",
    "src.escalation": "EscalationPolicy",
    "src.executor": "Executor",
    "src.inference_lock": "inference_lock",
    "src.inference_tap": "is_active",
    "src.llm_cache": "ContentAddressableCache",
    "src.model_server": "InferenceRequest",
    "src.prefix_cache": "PrefixRouter",
    "src.registry_loader": "RegistryLoader",
    "src.script_registry": "ScriptRegistry",
    "src.task_ir": "canonicalize_task_ir",
    "src.tool_loader": "ToolPluginLoader",
    "src.tool_registry": "ToolRegistry",
}

_WORKER_SCRIPT = textwrap.dedent(
    """
    import sys, threading, traceback
    sys.path.insert(0, {repo_root!r})
    sys.setswitchinterval(0.000005)

    errors = []
    N = 24
    barrier = threading.Barrier(N)

    def worker():
        try:
            barrier.wait()
            from src.inference_lock import inference_lock  # noqa: F401
        except BaseException:
            errors.append(traceback.format_exc())

    threads = [threading.Thread(target=worker) for _ in range(N)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if errors:
        sys.stderr.write(errors[0])
        print("FAILED", len(errors))
        sys.exit(1)
    print("OK")
    """
)


def _run_trials(repo_root: Path, trials: int, workers: int = 48) -> int:
    """Run the concurrent-import reproducer ``trials`` times, each a FRESH
    interpreter subprocess rooted at ``repo_root``. Returns how many trials
    raised ImportError under 24-way concurrent first import.
    """
    script = _WORKER_SCRIPT.format(repo_root=str(repo_root))

    def _one(_i: int) -> bool:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return proc.returncode != 0

    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for failed in ex.map(_one, range(trials)):
            if failed:
                failures += 1
    return failures


def test_inference_lock_concurrent_first_import_is_safe():
    """Regression guard: 24 threads racing
    ``from src.inference_lock import inference_lock`` on a fresh interpreter
    must never raise ImportError against the current (fixed) tree.
    """
    failures = _run_trials(ORCH_SRC.parent, trials=120)
    assert failures == 0, (
        f"{failures}/120 concurrent first-import trials raised ImportError; "
        "src.inference_lock is not safe under concurrent import"
    )


_OLD_UNSAFE_SHIM = textwrap.dedent(
    """
    # Backward-compatible shim -- actual module at src/runtime/inference_lock.py
    import importlib as _il
    import sys as _sys
    _real = _il.import_module("src.runtime.inference_lock")
    _real.__name__ = __name__
    _sys.modules[__name__] = _real
    """
)

_OLD_INIT_NO_ALIAS_FINDER = (
    '"""Hierarchical Local-Agent Orchestration (test fixture: pre-TD-21 __init__, '
    'no alias finder installed).\n"""\n'
)


def test_reproducer_catches_the_pre_fix_shim(tmp_path):
    """Self-check: point the exact same harness at a reconstructed pre-fix
    tree (old shim body in src/inference_lock.py, src/__init__.py without
    the alias MetaPathFinder) and confirm it reliably reproduces the
    concurrent-import ImportError. This demonstrates that
    ``test_inference_lock_concurrent_first_import_is_safe`` would have
    failed before the TD-21 fix, and passes after it.
    """
    broken_root = tmp_path / "orch_old"
    shutil.copytree(
        ORCH_SRC,
        broken_root / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (broken_root / "src" / "inference_lock.py").write_text(_OLD_UNSAFE_SHIM, encoding="utf-8")
    (broken_root / "src" / "__init__.py").write_text(_OLD_INIT_NO_ALIAS_FINDER, encoding="utf-8")

    # The race is probabilistic (~1% per trial at this concurrency in the
    # reference environment); run enough trials that a false "no failure"
    # result is vanishingly unlikely (~0.99^700 < 0.1%).
    failures = _run_trials(broken_root, trials=700, workers=64)
    assert failures > 0, (
        "expected the reconstructed pre-fix shim to reproduce the "
        "concurrent-import ImportError at least once in 700 trials; "
        "the harness or fixture is stale"
    )


def test_compat_aliases_match_package_registry():
    """The test alias inventory must match ``src._COMPAT_ALIASES`` exactly."""
    import src

    assert src._COMPAT_ALIASES == _COMPAT_ALIASES
    assert set(_CANONICAL_SYMBOLS) == set(_COMPAT_ALIASES)


@pytest.mark.parametrize(("alias", "target"), sorted(_COMPAT_ALIASES.items()))
def test_compat_alias_is_the_unrenamed_target_module(alias, target):
    """Every compat alias must resolve to the exact, unrenamed canonical target
    module and expose identical (``is``) functions/classes/locks.
    """
    import src

    module = importlib.import_module(alias)
    canonical = importlib.import_module(target)
    attr = alias.rpartition(".")[2]

    assert module is canonical
    assert module is sys.modules[target]
    assert module is sys.modules[alias]
    assert getattr(src, attr) is canonical
    assert module.__name__ == target
    assert module.__spec__ is not None
    assert module.__spec__.name == target

    sym = _CANONICAL_SYMBOLS[alias]
    from_mod = __import__(alias, fromlist=[sym])
    assert getattr(from_mod, sym) is getattr(canonical, sym)

    public_names = [k for k in canonical.__dict__ if not k.startswith("_")]
    assert public_names, f"expected at least one public attribute on {target}"
    for name in public_names:
        assert getattr(module, name) is getattr(canonical, name)


def _zip_compat_aliases():
    """Return positional argument streams for one clean-process race per alias."""
    pairs = sorted(_COMPAT_ALIASES.items())
    return tuple(tuple(pair[index] for pair in pairs) for index in range(2))


def test_each_compat_alias_same_alias_24_thread_cold_import_is_safe():
    """Same-alias 24-thread cold-import race across every one of the 16 aliases."""

    def _one(alias: str, target: str) -> str:
        sym = _CANONICAL_SYMBOLS[alias]
        script = textwrap.dedent(
            f"""
            import importlib, sys, threading
            sys.path.insert(0, {str(REPO_ROOT)!r})
            sys.setswitchinterval(0.000005)
            alias, target, sym = {alias!r}, {target!r}, {sym!r}
            errors = []
            modules = []
            symbols = []
            barrier = threading.Barrier(24)

            def worker():
                barrier.wait()
                try:
                    modules.append(importlib.import_module(alias))
                    from_mod = __import__(alias, fromlist=[sym])
                    symbols.append(getattr(from_mod, sym))
                except BaseException as exc:
                    errors.append(f"{{alias}}: {{exc!r}}")

            threads = [threading.Thread(target=worker) for _ in range(24)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            canonical = importlib.import_module(target)
            canonical_sym = getattr(canonical, sym)
            if len(modules) != 24 or any(m is not canonical for m in modules):
                errors.append(f"{{alias}} did not resolve to one canonical module")
            if len(symbols) != 24 or any(s is not canonical_sym for s in symbols):
                errors.append(f"{{alias}}.{{sym}} did not resolve to canonical object")
            if canonical.__name__ != target or canonical.__spec__.name != target:
                errors.append(f"{{alias}} changed canonical module identity or spec")
            sys.exit(f"FAILED {{errors[:3]}}" if errors else 0)
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return proc.stderr[-500:] if proc.returncode else ""

    with ThreadPoolExecutor(max_workers=4) as ex:
        failures = [err for err in ex.map(_one, *_zip_compat_aliases()) if err]
    assert not failures, failures[0]


def _run_mixed_16_alias_cold_trials(repo_root: Path, seeds: list[int]) -> list[str]:
    """Run randomized 16-alias 24-thread cold-import stress in fresh subprocesses."""

    def _one(seed: int) -> str:
        script = textwrap.dedent(
            f"""
            import importlib, random, sys, threading
            sys.path.insert(0, {str(repo_root)!r})
            sys.setswitchinterval(0.000005)
            aliases = {_COMPAT_ALIASES!r}
            symbols = {_CANONICAL_SYMBOLS!r}
            seed = {seed!r}
            errors = []
            barrier = threading.Barrier(24)

            def worker(tid: int):
                rng = random.Random(seed * 31 + tid)
                order = list(aliases.items())
                rng.shuffle(order)
                barrier.wait()
                for alias, target in order:
                    try:
                        if tid % 2 == 0:
                            a = importlib.import_module(alias)
                            t = importlib.import_module(target)
                        else:
                            t = importlib.import_module(target)
                            a = importlib.import_module(alias)
                        if a is not t:
                            errors.append(f"seed={{seed}} T{{tid}} identity mismatch {{alias}}")
                        if a.__name__ != target or a.__spec__.name != target:
                            errors.append(
                                f"seed={{seed}} T{{tid}} metadata mismatch {{alias}}: "
                                f"name={{a.__name__!r}} spec={{a.__spec__.name!r}}"
                            )
                        sym = symbols[alias]
                        from_mod = __import__(alias, fromlist=[sym])
                        if getattr(from_mod, sym) is not getattr(t, sym):
                            errors.append(f"seed={{seed}} T{{tid}} symbol mismatch {{alias}}.{{sym}}")
                        attr = alias.rpartition(".")[2]
                        pkg = __import__("src", fromlist=[attr])
                        if getattr(pkg, attr) is not t:
                            errors.append(f"seed={{seed}} T{{tid}} parent attr mismatch src.{{attr}}")
                    except BaseException as exc:
                        errors.append(f"seed={{seed}} T{{tid}} {{alias}}: {{exc!r}}")

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(24)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            sys.exit(f"FAILED {{errors[:3]}}" if errors else 0)
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return proc.stderr[-500:] if proc.returncode else ""

    with ThreadPoolExecutor(max_workers=4) as ex:
        return [err for err in ex.map(_one, seeds) if err]


def test_all_compat_aliases_concurrent_first_import_is_safe():
    """LOOP-62 / RESUME-7 primary regression guard: 24 threads racing all 16
    compat aliases in randomized order across 24 fresh cold interpreters
    (distinct deterministic seeds) must never raise ImportError or break
    canonical module / symbol identity.
    """
    seeds = list(range(1000, 1024))
    failures = _run_mixed_16_alias_cold_trials(REPO_ROOT, seeds)
    assert not failures, f"{len(failures)}/{len(seeds)} mixed-alias trials failed: {failures[0]}"


def test_alias_import_never_mutates_canonical_target_spec():
    """Regression guard: importing compat aliases concurrently must never
    transiently overwrite any canonical target module's ``__spec__`` or
    ``__name__`` while reader threads inspect those attributes.
    """

    def _one(seed: int) -> str:
        script = textwrap.dedent(
            f"""
            import importlib, random, sys, threading
            sys.path.insert(0, {str(REPO_ROOT)!r})
            sys.setswitchinterval(0.000005)
            aliases = {_COMPAT_ALIASES!r}
            mods = {{t: importlib.import_module(t) for t in aliases.values()}}
            errors = []
            stop = threading.Event()
            barrier = threading.Barrier(24)

            def reader():
                barrier.wait()
                while not stop.is_set():
                    for target, mod in mods.items():
                        spec = mod.__spec__
                        if spec is None or spec.name != target or mod.__name__ != target:
                            errors.append(
                                f"SPEC_CORRUPT {{target}}: name={{mod.__name__!r}} "
                                f"spec={{spec.name if spec else None!r}}"
                            )
                            stop.set()
                            return

            def importer(tid: int):
                rng = random.Random({seed!r} * 31 + tid)
                order = list(aliases.keys())
                rng.shuffle(order)
                barrier.wait()
                for alias in order:
                    mod = importlib.import_module(alias)
                    if mod is not mods[aliases[alias]]:
                        errors.append(f"MISMATCH {{alias}}")

            readers = [threading.Thread(target=reader) for _ in range(12)]
            importers = [threading.Thread(target=importer, args=(i,)) for i in range(12)]
            for t in readers + importers:
                t.start()
            for t in importers:
                t.join()
            stop.set()
            for t in readers:
                t.join()
            sys.exit(f"FAILED {{errors[:3]}}" if errors else 0)
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return proc.stderr[-500:] if proc.returncode else ""

    seeds = list(range(2000, 2012))
    with ThreadPoolExecutor(max_workers=4) as ex:
        failures = [err for err in ex.map(_one, seeds) if err]
    assert not failures, f"{len(failures)}/{len(seeds)} spec-immutability trials failed: {failures[0]}"


def test_compat_alias_shims_fallback_survive_mixed_24_thread_cold_import(tmp_path):
    """Layer-2 defense-in-depth proof: even if ``src/__init__.py`` has no
    ``_CompatAliasFinder`` installed (simulating CPython's parent-init bypass
    window where concurrent cold imports resolve directly to ``src/<alias>.py``
    on disk), all 16 on-disk shims must survive 24-thread randomized cold
    import cleanly with canonical module & symbol identity intact.
    """
    fallback_root = tmp_path / "orch_shims_only"
    shutil.copytree(
        ORCH_SRC,
        fallback_root / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (fallback_root / "src" / "__init__.py").write_text(
        _OLD_INIT_NO_ALIAS_FINDER, encoding="utf-8"
    )
    seeds = list(range(3000, 3012))
    failures = _run_mixed_16_alias_cold_trials(fallback_root, seeds)
    assert not failures, (
        f"{len(failures)}/{len(seeds)} shims-only fallback trials failed: {failures[0]}"
    )
