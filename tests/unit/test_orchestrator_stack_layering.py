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
