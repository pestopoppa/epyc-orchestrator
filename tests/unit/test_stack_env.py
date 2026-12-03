"""Tests for orchestrator stack launch-env composition."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scripts.server.stack_env import (
    _CANONICAL_OMP_ENV,
    _LLVM20_LIBDIR,
    _ROLE_ENV_BLOCKS,
    _role_env_overrides,
    build_launch_env,
    champion_kernel_profile_env_for,
)


def test_canonical_omp_env_applied_to_every_role() -> None:
    env = build_launch_env("frontdoor", base_env={})
    for key, value in _CANONICAL_OMP_ENV.items():
        assert env[key] == value


def test_launch_preservation_default_is_scoped_to_supported_templates() -> None:
    key = "LLAMA_ARG_CHAT_TEMPLATE_KWARGS"
    ambient = {key: '{"preserve_thinking":false}'}
    for role in ("frontdoor", "architect_critic", "architect_general"):
        assert json.loads(build_launch_env(role, ambient)[key]) == {"preserve_thinking": True}
    for role in ("worker", "worker_vision", "embedder"):
        assert key not in build_launch_env(role, ambient)


def test_launch_recipe_can_override_preservation(monkeypatch) -> None:
    key = "LLAMA_ARG_CHAT_TEMPLATE_KWARGS"
    for kwargs, expected in (
        ({"enable_thinking": False}, {"enable_thinking": False, "preserve_thinking": True}),
        ({"preserve_thinking": False}, {"preserve_thinking": False}),
        ({"preserve_reasoning": False}, {"preserve_reasoning": False}),
    ):
        monkeypatch.setattr(
            "scripts.server.stack_env.recipe_env_for", lambda role: {key: json.dumps(kwargs)}
        )
        assert json.loads(build_launch_env("frontdoor")[key]) == expected


def test_llvm20_libdir_prepended_when_missing() -> None:
    env = build_launch_env("worker", base_env={"LD_LIBRARY_PATH": "/opt/foo/lib"})
    assert env["LD_LIBRARY_PATH"] == f"{_LLVM20_LIBDIR}:/opt/foo/lib"


def test_llvm20_libdir_set_when_ld_library_path_unset() -> None:
    env = build_launch_env("worker", base_env={})
    assert env["LD_LIBRARY_PATH"] == _LLVM20_LIBDIR


def test_llvm20_libdir_idempotent_when_already_present() -> None:
    initial = f"{_LLVM20_LIBDIR}:/opt/foo/lib"
    env = build_launch_env("worker", base_env={"LD_LIBRARY_PATH": initial})
    assert env["LD_LIBRARY_PATH"] == initial


def test_worker_role_gets_v6_iqk_without_vestigial_ccd_stack() -> None:
    env = build_launch_env("worker", base_env={})
    assert env["GGML_IQK"] == "1"
    assert "GGML_CCD_POOLS" not in env
    assert "GGML_CCD_WORK_DIST" not in env
    assert "GGML_BARRIER_LOCAL_BETWEEN_OPS" not in env


def test_frontdoor_role_gets_v11_ggml_env_only() -> None:
    env = build_launch_env("frontdoor", base_env={})
    assert env["GGML_IQK"] == "1"
    assert env["GGML_NOHUGEPAGE_PROCESS"] == "1"
    for key in env:
        if key in {"GGML_IQK", "GGML_NOHUGEPAGE_PROCESS"}:
            continue
        assert not key.startswith("GGML_"), f"frontdoor must not set unexpected {key}"


def test_explicit_iqk_override_survives_canonical_default() -> None:
    env = build_launch_env("worker_general", base_env={"GGML_IQK": "0"})
    assert env["GGML_IQK"] == "0"


def test_arch_alias_fallthrough_worker_summarize_inherits_frontdoor() -> None:
    direct = _role_env_overrides("frontdoor")
    aliased = _role_env_overrides("worker_summarize")
    assert direct == aliased == {}


def test_arch_alias_fallthrough_toolrunner_inherits_worker() -> None:
    aliased = _role_env_overrides("toolrunner")
    expected = _ROLE_ENV_BLOCKS["worker_general"]
    assert aliased == expected


def test_worker_explore_alias_inherits_worker() -> None:
    aliased = _role_env_overrides("worker_explore")
    expected = _ROLE_ENV_BLOCKS["worker_general"]
    assert aliased == expected


def test_worker_general_role_gets_v6_iqk_directly() -> None:
    env = build_launch_env("worker_general", base_env={})
    assert env["GGML_IQK"] == "1"
    assert "GGML_CCD_POOLS" not in env
    assert "GGML_CCD_WORK_DIST" not in env
    assert "GGML_BARRIER_LOCAL_BETWEEN_OPS" not in env


def test_unknown_role_returns_empty_overrides() -> None:
    assert _role_env_overrides("nonexistent_role_xyz") == {}


def test_unknown_role_still_gets_canonical_omp_and_libdir() -> None:
    env = build_launch_env("nonexistent_role_xyz", base_env={})
    for key, value in _CANONICAL_OMP_ENV.items():
        assert env[key] == value
    assert env["LD_LIBRARY_PATH"] == _LLVM20_LIBDIR


def test_base_env_preserved() -> None:
    env = build_launch_env("worker", base_env={"USER": "tester", "HOME": "/home/tester"})
    assert env["USER"] == "tester"
    assert env["HOME"] == "/home/tester"


def test_role_overrides_returns_independent_dict_copies() -> None:
    first = _role_env_overrides("worker")
    first["MUTATED_KEY"] = "MUTATED"
    second = _role_env_overrides("worker")
    assert "MUTATED_KEY" not in second


def test_dead_numa_repack_interleave_knob_is_not_emitted() -> None:
    """GGML_NUMA_REPACK_INTERLEAVE is a dead knob and must not come back.

    Removed 2026-09-26: the env var is not compiled into production v10
    (ffc1bac82eec) or the AutoKernel champion. `git grep` finds no NUMA_REPACK in
    either tree, `strings libggml-cpu.so` finds 0 hits in both builds, and the
    feature (a7b0e9644 / kill-switch b1dec7ae9) survives only on the v5 lineage.
    Emitting it would claim a tuning the binary never applies. Re-porting the
    interleave is tracked as AutoKernel hypothesis AK-H-NRI-1.
    """
    registry = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "orchestration" / "model_registry.yaml").read_text()
    )["server_mode"]
    for role in registry:
        env = build_launch_env(role, base_env={})
        assert "GGML_NUMA_REPACK_INTERLEAVE" not in env, role

    # ...and the ROCm guard still holds for the GPU architect (the MI210 27B,
    # architect_critic since the 2026-09-27 ARCHITECT SWAP).
    assert registry["architect_critic"]["device"] == "ROCm0"
    gpu_env = build_launch_env("architect_critic", base_env={})
    assert "GGML_NUMA_REPACK_INTERLEAVE" not in gpu_env


_C27 = "c27_r5_20261201"


def _non_iqk_ggml(env: dict[str, str]) -> list[str]:
    return [k for k in env if k.startswith("GGML_") and k != "GGML_IQK"]


def test_kernel_profile_unset_keeps_v11_frontdoor_to_declared_recipe(monkeypatch) -> None:
    for var in ("EPYC_KERNEL_PROFILE", "EPYC_KERNEL_PROFILE_ROLE", "EPYC_KERNEL_SURFACE"):
        monkeypatch.delenv(var, raising=False)
    assert champion_kernel_profile_env_for("frontdoor") == {}
    assert _non_iqk_ggml(build_launch_env("frontdoor", base_env={})) == ["GGML_NOHUGEPAGE_PROCESS"]
    gpu_env = build_launch_env("architect_critic", base_env={})
    assert gpu_env["LLAMA_KV_HEAD_MAJOR"] == "1"
    assert gpu_env["GGML_HIP_I8PC"] == "1"
    assert "GGML_NOHUGEPAGE_PROCESS" not in gpu_env


def test_kernel_profile_ignores_surface_when_profile_unset(monkeypatch) -> None:
    monkeypatch.delenv("EPYC_KERNEL_PROFILE", raising=False)
    assert champion_kernel_profile_env_for("frontdoor", surface="MI210_100PCT_VRAM") == {}


def test_c27_architect_critic_is_rocm_env() -> None:
    env = champion_kernel_profile_env_for("architect_critic", _C27)
    assert env["GGML_HIP_Q8_MF"] == "6"
    assert env["LLAMA_DFLASH_DEV_INJECT"] == "1"
    doc = yaml.safe_load(Path("orchestration/model_registry.yaml").read_text())
    entry = doc["champion_kernel_profiles"]["profiles"][_C27]["roles"]["architect_critic"]
    assert entry["device"] == "ROCm0"


def test_c27_frontdoor_cpu_default_has_no_hip_env() -> None:
    env = champion_kernel_profile_env_for("frontdoor", _C27)
    assert env and not any(k.startswith(("GGML_HIP_", "GGML_CUDA_")) for k in env)


@pytest.mark.parametrize("surface", ["MI210_100PCT_VRAM", "gpu", "mi210"])
def test_c27_frontdoor_gpu_surface_selects_mi210_vram(surface: str) -> None:
    env = champion_kernel_profile_env_for("frontdoor", _C27, surface=surface)
    assert env["GGML_HIP_GRAPHS"] == "1"
    assert env["GGML_HIP_Q8_MF"] == "6"
    explicit = champion_kernel_profile_env_for(
        "frontdoor", _C27, profile_role="frontdoor_mi210_vram"
    )
    assert env == explicit


def test_c27_surface_via_env_and_build_launch_env(monkeypatch) -> None:
    monkeypatch.setenv("EPYC_KERNEL_SURFACE", "gpu")
    monkeypatch.setenv("EPYC_KERNEL_PROFILE", _C27)
    env = build_launch_env("frontdoor", base_env={})
    assert env["GGML_HIP_Q8_MF"] == "6"
    # Explicit base_env wins over os.environ for passthrough.
    env2 = build_launch_env(
        "frontdoor", base_env={"EPYC_KERNEL_PROFILE": _C27, "EPYC_KERNEL_SURFACE": "cpu_nomatch"}
    )
    assert "GGML_HIP_Q8_MF" not in env2


def test_c27_architect_general_cpu_and_hybrid_surface() -> None:
    cpu = champion_kernel_profile_env_for("architect_general", _C27)
    hyb = champion_kernel_profile_env_for("architect_general", _C27, surface="hybrid")
    assert cpu["GGML_IQK_FA"] == "0" and "GGML_HIP_GRAPHS" not in cpu
    assert hyb["GGML_HIP_GRAPHS"] == "1"
    assert hyb == champion_kernel_profile_env_for(
        "architect_general", _C27, profile_role="architect_general_hybrid"
    )


def test_profile_role_env_var_and_unknown_profile_role(monkeypatch) -> None:
    monkeypatch.setenv("EPYC_KERNEL_PROFILE_ROLE", "frontdoor_mi210_vram")
    assert champion_kernel_profile_env_for("frontdoor", _C27)["GGML_HIP_Q8_MF"] == "6"
    with pytest.raises(ValueError, match="unknown profile_role"):
        champion_kernel_profile_env_for("frontdoor", _C27, profile_role="nope")


def test_c27_architect_general_env_notes_not_emitted() -> None:
    env = champion_kernel_profile_env_for("architect_general", _C27)
    assert "env_notes" not in env and all(k == k.upper() for k in env)


def _write_registry(tmp_path: Path, profiles: dict) -> Path:
    path = tmp_path / "reg.yaml"
    path.write_text(yaml.safe_dump({"champion_kernel_profiles": {"profiles": profiles}}))
    return path


def test_env_normalization_strips_wave_notes_and_metadata(tmp_path: Path) -> None:
    reg = _write_registry(
        tmp_path,
        {
            "c27_r6_fake": {
                "roles": {
                    "frontdoor": {
                        "env": {
                            "GGML_A": "1 (Wave 4)",
                            "GGML_B": True,
                            "GGML_C": False,
                            "GGML_D": 7,
                            "GGML_E": 0.5,
                            "env_notes": {"GGML_A": "x"},
                            "note": "n",
                            "comment": "c",
                            "source": "s",
                            "_private": "1",
                            "lower_case": "1",
                            "GGML_NONE": None,
                            "GGML_NESTED": {"a": 1},
                        }
                    }
                }
            }
        },
    )
    env = champion_kernel_profile_env_for("frontdoor", "c27_r6_fake", registry_path=reg)
    assert env == {
        "GGML_A": "1",
        "GGML_B": "1",
        "GGML_C": "0",
        "GGML_D": "7",
        "GGML_E": "0.5",
    }


def test_future_r6_profile_with_surface_entry(tmp_path: Path) -> None:
    reg = _write_registry(
        tmp_path,
        {
            "c27_r6_x": {
                "roles": {
                    "frontdoor": {"env": {"GGML_IQK": "1"}},
                    "frontdoor_mi210_vram": {
                        "surface": "MI210_100PCT_VRAM",
                        "env": {"GGML_HIP_GRAPHS": "1 (Wave 6)"},
                    },
                    "worker_general": {"alias_of": "frontdoor"},
                }
            }
        },
    )
    kw = {"registry_path": reg}
    assert champion_kernel_profile_env_for("frontdoor", "c27_r6_x", **kw) == {"GGML_IQK": "1"}
    assert champion_kernel_profile_env_for("frontdoor", "c27_r6_x", surface="gpu", **kw) == {
        "GGML_HIP_GRAPHS": "1"
    }
    # Unmatched surface falls back to the default entry.
    assert champion_kernel_profile_env_for("frontdoor", "c27_r6_x", surface="hybrid", **kw) == {
        "GGML_IQK": "1"
    }
    assert champion_kernel_profile_env_for("worker_general", "c27_r6_x", **kw) == {"GGML_IQK": "1"}


def test_unknown_kernel_profile_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="unknown champion kernel profile"):
        champion_kernel_profile_env_for("frontdoor", "no_such_profile")
