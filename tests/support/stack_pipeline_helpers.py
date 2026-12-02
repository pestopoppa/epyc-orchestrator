"""Shared stack-change pipeline test helpers (LOOP-89 A6-14).

Fixtures here are disposable synthetic helpers; test modules that need an
autouse fixture import it by name so pytest registers it in their namespace.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from scripts.registry import stack_change_pipeline as pipeline
from scripts.registry.stack_change_pipeline import StackChangePipelineConfig

REL = "orchestration/model_registry.yaml"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), "-c", "user.email=t@t", "-c", "user.name=t", *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def _make_origin_and_clone(tmp_path: Path) -> tuple[Path, Path]:
    origin = tmp_path / "origin.git"
    seed = tmp_path / "seed"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(seed)], check=True)
    (seed / "orchestration").mkdir()
    (seed / REL).write_text("models: {a: {ctx_checkpoints: 32}}\n")
    _git(seed, "add", REL)
    _git(seed, "commit", "-q", "-m", "v1")
    _git(seed, "remote", "add", "origin", str(origin))
    _git(seed, "push", "-q", "origin", "main")
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(origin), str(clone)], check=True)
    # A later commit lands on origin; the clone does not have it (stale).
    (seed / REL).write_text("models: {a: {ctx_checkpoints: 32}, b: {}}\n")
    _git(seed, "commit", "-q", "-am", "v2")
    _git(seed, "push", "-q", "origin", "main")
    return clone, seed


def _cfg(tmp_path: Path, registry: Path, **kw) -> StackChangePipelineConfig:
    return StackChangePipelineConfig(
        mode="check", repo_root=tmp_path, research_registry=registry, **kw
    )


@pytest.fixture(autouse=True)
def _clean_runtime_attestation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "_runtime_attestation_warnings", lambda: [])
    # Unit tests never read the live /proc: pin the declared-env attestation to a clean result.
    from scripts.server.env_attestation import EnvAttestation

    monkeypatch.setattr(
        pipeline,
        "_declared_env_attestation_result",
        lambda: EnvAttestation(compared=["fixture:0 pid 0 (fixture, 0 declared keys)"]),
    )


@pytest.fixture(autouse=True)
def _pin_realized_compile_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """ESC-8 Fix 6: the update/check compile now resolves the NUMA mode from the
    realized fleet (a bare TCP probe) or refuses when nothing is listening. Pin
    it deterministically to the launcher ``full`` default so these simulated
    fixtures stay hermetic (no live sockets) and keep prior expectations.
    The guard's launch-view probe is pinned to no-signal for the same reason
    (env fallback governs, matching the fixtures)."""
    from scripts.validate import stack_change_guard
    from src.registry import stack_priors

    # The promotion gate inherits the caller's environment. These simulated
    # fixtures define a full-topology launch view, so prevent a live quarter
    # selector from changing their data-only compile fallback.
    monkeypatch.setenv("ORCHESTRATOR_STACK_NUMA_MODE", "full")
    monkeypatch.setattr(stack_priors, "_realized_compile_numa_mode", lambda **_kw: "full")
    monkeypatch.setattr(stack_change_guard, "_realized_launch_numa_mode", lambda: None)


@pytest.fixture
def _synthetic_stack_manifest_inputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Make the two launch-helper controls independent of host RAM/kernel paths.

    stack_manifest reads /proc/meminfo once at import time. The captured GitHub
    runner has 15.61 GiB while the production capacity contract reserves 64 GiB,
    so these pure helper tests need a synthetic import-only value. The launch
    preview also resolves backend directories; empty synthetic backend directories
    keep that lookup independent of this runner's absent production kernel store.
    No binary is created or executed. The fixture primes the exact module under a
    narrowly patched Path.read_text, then removes its cached module/package
    attribute at teardown so synthetic inputs cannot leak to later tests. Every
    other path read delegates unchanged. The recipe separately records the
    runner's physical /proc/meminfo as context.
    """
    import importlib

    from src.registry import kernel_paths

    production_root = tmp_path / "synthetic-kernel-store" / "production"
    for backend in ("cpu", "gpu", "stt", "tts"):
        (production_root / backend).mkdir(parents=True)
    monkeypatch.setattr(kernel_paths, "PRODUCTION_ROOT", production_root)

    module_name = "scripts.server.stack_manifest"
    missing = object()
    cached_module = sys.modules.pop(module_name, missing)
    server_package = sys.modules.get("scripts.server")
    cached_attribute = (
        getattr(server_package, "stack_manifest", missing)
        if server_package is not None
        else missing
    )
    if server_package is not None and cached_attribute is not missing:
        delattr(server_package, "stack_manifest")

    original_read_text = Path.read_text

    def synthetic_meminfo(path: Path, *args, **kwargs) -> str:
        if path == Path("/proc/meminfo"):
            return "MemTotal: 1073741824 kB\n"
        return original_read_text(path, *args, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_text", synthetic_meminfo)
            importlib.import_module(module_name)
        yield
    finally:
        sys.modules.pop(module_name, None)
        current_package = sys.modules.get("scripts.server")
        if current_package is not None and hasattr(current_package, "stack_manifest"):
            delattr(current_package, "stack_manifest")
        if server_package is not None and cached_attribute is not missing:
            setattr(server_package, "stack_manifest", cached_attribute)
        if cached_module is not missing:
            sys.modules[module_name] = cached_module
