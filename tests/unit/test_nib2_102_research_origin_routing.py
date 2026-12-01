"""NIB2-102: route all default research master registry readers through research_origin.

Verifies that:
- `stack_commands.cmd_start` / `_start_registry_prelude`
- `src/registry/registry_compiler.py` (`compile_lean`, `load_or_compile`, `_main`)
- `src/registry/registry_loader.py` (`RegistryLoader` config-unavailable fallback)
- `src/registry/model_descriptors.py` (`compile_model_descriptors`, `write_model_descriptors`, `main`)
- `scripts/validate/stack_change_guard.py` (`derive_retired_live_roles`, `retired_live_roles`)

all resolve via `src/registry/research_origin.py` (`origin/main`) rather than a stale
shared research clone working copy when no explicit override is given, while preserving
explicit path / env overrides and failing closed when `origin/main` is unavailable.
"""

from __future__ import annotations

import argparse
import builtins
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts.server import stack_commands
from scripts.validate import stack_change_guard
from src.registry import (
    model_descriptors,
    registry_compiler,
    registry_loader,
    registry_validator,
    research_origin as ro,
)

REL = ro.REGISTRY_RELPATH


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), "-c", "user.email=test@test", "-c", "user.name=test", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _make_origin_and_stale_clone(
    tmp_path: Path,
    *,
    stale_yaml: str,
    origin_yaml: str,
) -> tuple[Path, Path]:
    """Create a bare origin + behind-origin clone pair."""
    origin = tmp_path / "origin.git"
    seed = tmp_path / "seed"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(seed)], check=True)
    (seed / "orchestration").mkdir(parents=True, exist_ok=True)
    (seed / REL).write_text(stale_yaml, encoding="utf-8")
    _git(seed, "add", REL)
    _git(seed, "commit", "-q", "-m", "v1-stale")
    _git(seed, "remote", "add", "origin", str(origin))
    _git(seed, "push", "-q", "origin", "main")

    clone = tmp_path / "research-clone"
    subprocess.run(["git", "clone", "-q", str(origin), str(clone)], check=True)

    (seed / REL).write_text(origin_yaml, encoding="utf-8")
    _git(seed, "commit", "-q", "-am", "v2-origin")
    _git(seed, "push", "-q", "origin", "main")
    return clone, seed


def _minimal_master_yaml(*, role_name: str = "frontdoor", ctx_checkpoints: int | None = None, max_context: int | None = None, retired_role: str | None = None) -> str:
    roles: dict[str, object] = {
        role_name: {
            "tier": "A",
            "description": "Test frontdoor role",
            "model": {
                "name": "Qwen3.6-35B-A3B-Q8_0",
                "path": "Qwen_Qwen3.6-35B-A3B-Q8_0.gguf",
                "quant": "Q8_0",
                "architecture": "qwen35moe",
                "size_gb": 37,
                **({"max_context": max_context} if max_context is not None else {}),
            },
            "acceleration": {"type": "none", "lookup": False},
            "performance": {"quality_pct": 93, "baseline_tps": 24.3},
            "memory": {"residency": "hot", "pinned": True},
        }
    }
    if retired_role:
        roles[retired_role] = {
            "deprecated": True,
            "deprecated_reason": "retired on origin/main",
        }
    server_entry: dict[str, object] = {
        "port": 8070,
        "model": "Qwen_Qwen3.6-35B-A3B-Q8_0.gguf",
        "model_path": "/models/Qwen_Qwen3.6-35B-A3B-Q8_0.gguf",
        "model_role": role_name,
        "memory_gb": 37,
        "throughput": 24.3,
        "benchmark_score": "170/183 (92.9%)",
        "chat_template_kwargs": {"enable_thinking": False},
        "numa_instances": 1,
    }
    if ctx_checkpoints is not None:
        server_entry["ctx_checkpoints"] = ctx_checkpoints
    doc = {
        "runtime_defaults": {
            "model_base_path": "/models",
            "threads": 96,
            "context_length": 8192,
        },
        "roles": roles,
        "server_mode": {role_name: server_entry},
    }
    return yaml.safe_dump(doc, sort_keys=False)


def _write_minimal_topology(path: Path) -> Path:
    path.write_text(yaml.safe_dump({"drafter_selection": {}}, sort_keys=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. cmd_start & _start_registry_prelude
# ---------------------------------------------------------------------------


def test_cmd_start_compiles_lean_and_descriptors_from_origin_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale_yaml = _minimal_master_yaml(ctx_checkpoints=8, max_context=32768)
    origin_yaml = _minimal_master_yaml(ctx_checkpoints=32, max_context=262144)
    clone, _ = _make_origin_and_stale_clone(
        tmp_path, stale_yaml=stale_yaml, origin_yaml=origin_yaml
    )
    topology = _write_minimal_topology(tmp_path / "stack_topology.yaml")

    monkeypatch.setattr(ro, "RESEARCH_REPO", clone)
    monkeypatch.delenv(ro.RESEARCH_REGISTRY_ENV, raising=False)
    monkeypatch.delenv("ORCHESTRATOR_REGISTRY_NO_COMPILE", raising=False)

    # Wire cmd_start up to _start_registry_prelude and halt right after via launch gate.
    fake_repo = tmp_path / "orch_repo"
    (fake_repo / "orchestration").mkdir(parents=True)
    monkeypatch.setattr(stack_commands, "_validate_active_template_for_launch", lambda _a: True)
    monkeypatch.setattr(stack_commands, "_capacity_launch_gate", lambda: True)
    monkeypatch.setattr(stack_commands, "ROLE_LAUNCH_META", {"frontdoor": {"tier": "hot"}})
    monkeypatch.setattr(stack_commands, "_descriptor_active_roles", lambda: {"frontdoor"})
    monkeypatch.setattr(registry_validator, "validate_or_raise", lambda _p: None)

    orig_load_or_compile = registry_compiler.load_or_compile
    monkeypatch.setattr(
        registry_compiler,
        "load_or_compile",
        lambda master_path, active_roles, output_path, cache_key_path, topology_path=None: (
            orig_load_or_compile(
                master_path,
                active_roles,
                output_path,
                cache_key_path,
                topology_path=topology,
            )
        ),
    )

    seen_paths: dict[str, Path] = {}
    orig_prelude = stack_commands._start_registry_prelude

    def fake_prelude(args, *, registry_yaml, descriptor_yaml, cache_key_path):
        seen_paths["registry_yaml"] = fake_repo / "orchestration" / "model_registry.yaml"
        seen_paths["descriptor_yaml"] = fake_repo / "orchestration" / "model_descriptors.yaml"
        return orig_prelude(
            args,
            registry_yaml=seen_paths["registry_yaml"],
            descriptor_yaml=seen_paths["descriptor_yaml"],
            cache_key_path=fake_repo / "orchestration" / ".lean_cache_key",
        )

    monkeypatch.setattr(stack_commands, "_start_registry_prelude", fake_prelude)
    monkeypatch.setattr(stack_commands, "_run_stack_change_launch_gate", lambda _a: False)

    args = argparse.Namespace(
        migrate_to=None,
        validate_only=False,
        allow_during_bench=False,
        compile_registry=True,
        compile_descriptors=True,
        allow_incomplete_descriptors=False,
        research_registry=None,
        numa_mode=None,
    )
    rc = stack_commands.cmd_start(args)
    assert rc == 2  # halted cleanly at mocked launch gate AFTER prelude ran

    lean = yaml.safe_load(seen_paths["registry_yaml"].read_text(encoding="utf-8"))
    assert lean["server_mode"]["frontdoor"]["ctx_checkpoints"] == 32
    assert "origin/main:" in seen_paths["registry_yaml"].read_text(encoding="utf-8")

    desc = yaml.safe_load(seen_paths["descriptor_yaml"].read_text(encoding="utf-8"))
    assert desc["models"][0]["ctx_max"] == 262144
    assert desc["source_registries"]["research"]["path"] == f"origin/main:{REL}"
    assert desc["source_registries"]["research"]["repo_commit"] == _git(
        clone, "rev-parse", "--short", "origin/main"
    )
    # Shared clone working copy remains untouched.
    assert yaml.safe_load((clone / REL).read_text(encoding="utf-8"))["server_mode"]["frontdoor"]["ctx_checkpoints"] == 8


# ---------------------------------------------------------------------------
# 2. registry_compiler (Python API + CLI)
# ---------------------------------------------------------------------------


def test_registry_compiler_python_api_defaults_to_origin_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale_yaml = _minimal_master_yaml(ctx_checkpoints=8)
    origin_yaml = _minimal_master_yaml(ctx_checkpoints=32)
    clone, _ = _make_origin_and_stale_clone(
        tmp_path, stale_yaml=stale_yaml, origin_yaml=origin_yaml
    )
    topology = _write_minimal_topology(tmp_path / "topology.yaml")

    monkeypatch.setattr(ro, "RESEARCH_REPO", clone)
    monkeypatch.delenv(ro.RESEARCH_REGISTRY_ENV, raising=False)
    monkeypatch.delenv("ORCHESTRATOR_REGISTRY_NO_COMPILE", raising=False)

    lean = registry_compiler.compile_lean(None, {"frontdoor"}, topology_path=topology)
    assert lean["server_mode"]["frontdoor"]["ctx_checkpoints"] == 32

    out_path = tmp_path / "out" / "model_registry.yaml"
    cache_path = tmp_path / "out" / ".lean_cache_key"
    compiled = registry_compiler.load_or_compile(
        None,
        {"frontdoor"},
        out_path,
        cache_path,
        topology_path=topology,
    )
    assert compiled["server_mode"]["frontdoor"]["ctx_checkpoints"] == 32
    banner_text = out_path.read_text(encoding="utf-8")
    assert f"# master registry materialized from research origin/main:{REL}" in banner_text


def test_registry_compiler_explicit_override_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    explicit = tmp_path / "explicit_master.yaml"
    explicit.write_text(_minimal_master_yaml(ctx_checkpoints=64), encoding="utf-8")
    topology = _write_minimal_topology(tmp_path / "topology.yaml")

    monkeypatch.setattr(
        ro, "materialize_research_registry", lambda **_: pytest.fail("must not materialize")
    )
    lean = registry_compiler.compile_lean(explicit, {"frontdoor"}, topology_path=topology)
    assert lean["server_mode"]["frontdoor"]["ctx_checkpoints"] == 64

    out_path = tmp_path / "lean.yaml"
    cache_path = tmp_path / ".lean_cache_key"
    rc = registry_compiler._main(
        [
            "--master",
            str(explicit),
            "--output",
            str(out_path),
            "--cache-key",
            str(cache_path),
            "--topology",
            str(topology),
            "--roles",
            "frontdoor",
        ]
    )
    assert rc == 0
    assert yaml.safe_load(out_path.read_text(encoding="utf-8"))["server_mode"]["frontdoor"]["ctx_checkpoints"] == 64

    # When origin/main is unavailable and no explicit override is passed, fail closed.
    monkeypatch.delenv(ro.RESEARCH_REGISTRY_ENV, raising=False)
    nogit = tmp_path / "no-git"
    nogit.mkdir()
    monkeypatch.setenv("PATH", str(nogit))

    def _boom(**_k):
        raise ro.ResearchOriginError("git is unavailable")

    monkeypatch.setattr(ro, "materialize_research_registry", _boom)
    with pytest.raises(ro.ResearchOriginError):
        registry_compiler.compile_lean(None, {"frontdoor"}, topology_path=topology)


# ---------------------------------------------------------------------------
# 3. registry_loader (config-unavailable fallback + explicit override)
# ---------------------------------------------------------------------------


def test_registry_loader_config_unavailable_fallback_routes_via_origin_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale_yaml = _minimal_master_yaml(ctx_checkpoints=8, max_context=16384)
    origin_yaml = _minimal_master_yaml(ctx_checkpoints=32, max_context=262144)
    clone, _ = _make_origin_and_stale_clone(
        tmp_path, stale_yaml=stale_yaml, origin_yaml=origin_yaml
    )

    monkeypatch.setattr(ro, "RESEARCH_REPO", clone)
    monkeypatch.delenv(ro.RESEARCH_REGISTRY_ENV, raising=False)
    monkeypatch.setenv("ORCHESTRATOR_REGISTRY_MODE", "full")

    # Force config import inside RegistryLoader.__init__ to fail so the fallback triggers.
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "src.config":
            raise RuntimeError("synthetic config unavailable")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    loader = registry_loader.RegistryLoader(validate_paths=False)
    assert loader.registry_origin is not None
    assert loader.registry_origin.startswith(f"origin/main:{REL} @ ")
    assert loader._raw["server_mode"]["frontdoor"]["ctx_checkpoints"] == 32
    # Temp directory materialized from origin/main must be cleaned up after load.
    assert not loader.registry_path.exists()
    # Stale clone working copy was never modified or read.
    assert yaml.safe_load((clone / REL).read_text(encoding="utf-8"))["server_mode"]["frontdoor"]["ctx_checkpoints"] == 8


def test_registry_loader_fallback_env_override_explicit_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    explicit = tmp_path / "override.yaml"
    explicit.write_text(_minimal_master_yaml(ctx_checkpoints=128), encoding="utf-8")

    monkeypatch.setattr(
        ro, "materialize_research_registry", lambda **_: pytest.fail("must not materialize")
    )

    # 1) Explicit registry_path bypasses config and research_origin completely.
    explicit_loader = registry_loader.RegistryLoader(explicit, validate_paths=False)
    assert explicit_loader.registry_path == explicit
    assert explicit_loader._raw["server_mode"]["frontdoor"]["ctx_checkpoints"] == 128

    # 2) Config unavailable + EPYC_RESEARCH_MASTER_REGISTRY override uses env path.
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "src.config":
            raise RuntimeError("synthetic config unavailable")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setenv("ORCHESTRATOR_REGISTRY_MODE", "full")
    monkeypatch.setenv(ro.RESEARCH_REGISTRY_ENV, str(explicit))

    env_loader = registry_loader.RegistryLoader(validate_paths=False)
    assert env_loader.registry_path == explicit
    assert env_loader._raw["server_mode"]["frontdoor"]["ctx_checkpoints"] == 128

    # 3) Config unavailable + no env + origin/main unavailable -> fail closed (unless allow_missing).
    empty = tmp_path / "empty-repo"
    subprocess.run(["git", "init", "-q", str(empty)], check=True)
    monkeypatch.undo()
    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setenv("ORCHESTRATOR_REGISTRY_MODE", "full")
    monkeypatch.delenv(ro.RESEARCH_REGISTRY_ENV, raising=False)
    monkeypatch.setattr(ro, "RESEARCH_REPO", empty)

    with pytest.raises(registry_loader.RegistryError, match="origin/main"):
        registry_loader.RegistryLoader(validate_paths=False)

    empty_allowed = registry_loader.RegistryLoader(validate_paths=False, allow_missing=True)
    assert empty_allowed.roles == {}


# ---------------------------------------------------------------------------
# 4. model_descriptors (Python API + CLI)
# ---------------------------------------------------------------------------


def test_model_descriptors_python_api_and_cli_default_to_origin_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale_yaml = _minimal_master_yaml(max_context=32768)
    origin_yaml = _minimal_master_yaml(max_context=262144)
    clone, _ = _make_origin_and_stale_clone(
        tmp_path, stale_yaml=stale_yaml, origin_yaml=origin_yaml
    )
    lean_path = tmp_path / "lean.yaml"
    lean_path.write_text(_minimal_master_yaml(), encoding="utf-8")

    monkeypatch.setattr(ro, "RESEARCH_REPO", clone)
    monkeypatch.delenv(ro.RESEARCH_REGISTRY_ENV, raising=False)

    descriptors = model_descriptors.compile_model_descriptors(
        lean_registry_path=lean_path,
        active_roles={"frontdoor"},
    )
    assert descriptors["models"][0]["ctx_max"] == 262144
    assert descriptors["source_registries"]["research"]["path"] == f"origin/main:{REL}"
    assert descriptors["source_registries"]["research"]["repo_commit"] == _git(
        clone, "rev-parse", "--short", "origin/main"
    )

    out_path = tmp_path / "model_descriptors.yaml"
    rc = model_descriptors.main(
        [
            "--lean",
            str(lean_path),
            "--output",
            str(out_path),
            "--roles",
            "frontdoor",
        ]
    )
    assert rc == 0
    written = yaml.safe_load(out_path.read_text(encoding="utf-8"))
    assert written["models"][0]["ctx_max"] == 262144
    assert written["source_registries"]["research"]["path"] == f"origin/main:{REL}"


def test_model_descriptors_explicit_override_and_none_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lean_path = tmp_path / "lean.yaml"
    lean_path.write_text(_minimal_master_yaml(), encoding="utf-8")
    explicit = tmp_path / "explicit_research.yaml"
    explicit.write_text(_minimal_master_yaml(max_context=65536), encoding="utf-8")

    monkeypatch.setattr(
        ro, "materialize_research_registry", lambda **_: pytest.fail("must not materialize")
    )

    with_override = model_descriptors.compile_model_descriptors(
        lean_registry_path=lean_path,
        research_registry_path=explicit,
        active_roles={"frontdoor"},
    )
    assert with_override["models"][0]["ctx_max"] == 65536
    assert with_override["source_registries"]["research"]["path"] == str(explicit)

    without_research = model_descriptors.compile_model_descriptors(
        lean_registry_path=lean_path,
        research_registry_path=None,
        active_roles={"frontdoor"},
        allow_incomplete=True,
    )
    assert "research" not in without_research["source_registries"]


# ---------------------------------------------------------------------------
# 5. stack_change_guard (standalone retired-role derivation)
# ---------------------------------------------------------------------------


def test_stack_change_guard_standalone_derivation_routes_via_origin_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale_yaml = _minimal_master_yaml(retired_role="stale_retired_only")
    origin_yaml = _minimal_master_yaml(retired_role="origin_retired_role")
    clone, _ = _make_origin_and_stale_clone(
        tmp_path, stale_yaml=stale_yaml, origin_yaml=origin_yaml
    )
    lean_path = tmp_path / "lean.yaml"
    lean_path.write_text(_minimal_master_yaml(), encoding="utf-8")

    monkeypatch.setattr(ro, "RESEARCH_REPO", clone)
    monkeypatch.delenv(ro.RESEARCH_REGISTRY_ENV, raising=False)

    derived = stack_change_guard.derive_retired_live_roles(lean_registry_path=lean_path)
    assert "origin_retired_role" in derived
    assert "stale_retired_only" not in derived

    # Explicit override still wins without touching git.
    explicit = tmp_path / "explicit_guard_master.yaml"
    explicit.write_text(_minimal_master_yaml(retired_role="explicit_retired"), encoding="utf-8")
    monkeypatch.setattr(
        ro, "materialize_research_registry", lambda **_: pytest.fail("must not materialize")
    )
    derived_explicit = stack_change_guard.derive_retired_live_roles(
        master_registry_path=explicit,
        lean_registry_path=lean_path,
    )
    assert "explicit_retired" in derived_explicit
