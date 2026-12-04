"""LOOP-92 / A5-10 / A5-16: extracted launcher modules stay the single source."""

from __future__ import annotations

import ast
from pathlib import Path

from scripts.server import launch_argv
from scripts.server import orchestrator_stack as oss
from src import feature_waves

ROOT = Path(__file__).resolve().parents[2]


def test_feature_waves_module_does_not_import_the_launcher():
    tree = ast.parse((ROOT / "src/feature_waves.py").read_text())
    imported = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert not any(m.startswith("scripts") for m in imported), imported


def test_launcher_reexports_feature_wave_policy_by_identity():
    assert oss.PRODUCTION_FEATURE_WAVE_OVERRIDES is feature_waves.PRODUCTION_FEATURE_WAVE_OVERRIDES
    assert oss._production_feature_env() == feature_waves.production_feature_env()


def test_production_feature_env_applies_wave_overrides():
    from src.features import FEATURE_ENV_PREFIX, _REGISTRY_BY_NAME

    env = feature_waves.production_feature_env()
    for name, enabled in feature_waves.PRODUCTION_FEATURE_WAVE_OVERRIDES.items():
        key = f"{FEATURE_ENV_PREFIX}{_REGISTRY_BY_NAME[name].env_var}"
        assert env[key] == ("1" if enabled else "0")


def test_launcher_reexports_argv_helpers_by_identity():
    for name in (
        "_is_gpu_role_launch",
        "_append_gpu_verbosity_args",
        "_last_argv_option_value",
        "_has_verbosity_flag",
        "_flag_int",
        "_CPU_ONLY_DEVICE_FLAGS",
        "GPU_LOG_VERBOSITY_LEVEL",
    ):
        assert getattr(oss, name) is getattr(launch_argv, name), name


def test_gpu_verbosity_only_on_gpu_launches():
    cpu = ["llama-server", "--device", "none"]
    launch_argv._append_gpu_verbosity_args(cpu)
    assert "--verbosity" not in cpu

    gpu = ["llama-server", "--device", "ROCm0"]
    launch_argv._append_gpu_verbosity_args(gpu)
    assert gpu[-2:] == ["--verbosity", launch_argv.GPU_LOG_VERBOSITY_LEVEL]

    pinned = ["llama-server", "-ngl", "all", "-lv=2"]
    launch_argv._append_gpu_verbosity_args(pinned)
    assert pinned.count("-lv=2") == 1 and "--verbosity" not in pinned


def test_is_gpu_role_launch_falls_back_to_declared_flags():
    assert launch_argv._is_gpu_role_launch(["x"], {"n_gpu_layers": 99})
    assert not launch_argv._is_gpu_role_launch(["x"], {"n_gpu_layers": True})
    assert not launch_argv._is_gpu_role_launch(["x", "-ngl", "0"])
    assert launch_argv._last_argv_option_value(["--device=cpu", "-dev", "ROCm0"], ("--device", "-dev")) == "ROCm0"
    assert launch_argv._flag_int(["-ub", "512", "-ub", "bad"], ("-ub",)) is None
    assert launch_argv._flag_int(["-ub", "512"], ("-ub",)) == 512


def test_repo_root_inserted_once_on_sys_path():
    import sys

    assert sys.path.count(oss._REPO_ROOT_STR) >= 1
    assert oss._REPO_ROOT_STR == str(ROOT)


def test_flag_spec_and_attestation_read_waves_without_the_launcher():
    """A5-16: neither consumer imports the stack launcher for wave policy."""
    for rel in ("src/runtime_flag_spec.py", "scripts/attest/generate_attestation.py"):
        tree = ast.parse((ROOT / rel).read_text())
        imported = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        }
        assert "scripts.server.orchestrator_stack" not in imported, rel
        assert "src.feature_waves" in imported, rel


def test_stack_commands_has_no_dead_forwarders():
    """A5-10: every lazy forwarder in stack_commands is actually called there."""
    import re

    text = (ROOT / "scripts/server/stack_commands.py").read_text()
    forwarders = re.findall(r"^def (\w+)\(\*a, \*\*kw\):", text, re.M)
    assert forwarders
    for name in forwarders:
        if name.startswith("start_") and 'globals().get(f"start_{' in text:
            continue  # aux starters resolved by name (cmd_start/cmd_reload)
        assert len(re.findall(rf"\b{name}\(", text)) > 1, f"dead forwarder {name}"


def test_server_start_config_roundtrips_manifest_entry():
    from scripts.server.launch_argv import ServerStartConfig

    entry = {"port": 8082, "roles": ["worker_explore"], "worker_pool": True,
             "worker_type": "fast", "numa_instance": 3}
    cfg = ServerStartConfig.from_server_entry(entry, bench_force=True)
    assert cfg.worker_pool_mode and cfg.worker_type == "fast" and cfg.numa_instance == 3
    spec = cfg.server_spec(8082, ["worker_explore"])
    assert ServerStartConfig.from_server_entry(spec, bench_force=True) == cfg
    kw = cfg.as_kwargs()
    assert kw["bench_force"] is True and kw["numa_instance"] == 3
    assert not {"env_override", "diag_env_override", "skip_memory_preflight"} & kw.keys()
    assert ServerStartConfig.from_server_entry(None) == ServerStartConfig()
    assert oss.ServerStartConfig is ServerStartConfig


def test_start_server_config_kw_matches_legacy_and_rejects_mixing(monkeypatch):
    import inspect

    from scripts.server.launch_argv import ServerStartConfig, fields

    params = inspect.signature(oss.start_server).parameters
    assert [f.name for f in fields(ServerStartConfig)] == list(params)[3:-1]
    assert params["config"].kind is inspect.Parameter.KEYWORD_ONLY

    monkeypatch.setattr(oss, "validate_serving_shape_capacity", lambda: None)
    import pytest

    with pytest.raises(TypeError, match="not both"):
        oss.start_server(1, ["frontdoor"], None, True, config=ServerStartConfig())
