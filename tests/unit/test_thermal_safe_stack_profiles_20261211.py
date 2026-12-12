"""Thermal-safe production stack (2026-12-11): dry-run command assertions only."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.server import orchestrator_stack as oss
from scripts.server import stack_commands as sc
from scripts.server import stack_manifest as sm
from scripts.server import stack_numa as numa
from scripts.server import stack_prewarm
from scripts.server.stack_env import build_launch_env

_CANDIDATES = (
    sc.DEFAULT_RESEARCH_REGISTRY,
    Path("/mnt/raid0/llm/tmp/wt-s3-eir-ref/orchestration/model_registry.yaml"),
)
_API = ["numactl", "--cpunodebind=0", "--membind=0", "--", "taskset", "-c", "16-23"]


def _registry() -> Path:
    for path in _CANDIDATES:
        if path.is_file() and "thermal_safe_profiles" in path.read_text():
            return path
    pytest.skip("no research registry with thermal_safe_profiles on this host")


def test_architect_general_is_confined_to_cool_nodes() -> None:
    prefix = numa._numa_prefix("architect_general")
    assert prefix == [
        "numactl", "--cpunodebind=2,3", "--interleave=2,3", "--",
        "taskset", "-c", "48-95",
    ]
    cpus = numa._parse_cpus(prefix[-1])
    assert len(cpus) == 48
    assert not cpus & set(range(0, 48))
    assert numa.instance_shape_class("architect_general") == "half"
    env = build_launch_env("architect_general", {})
    assert env["OMP_NUM_THREADS"] == "48"
    assert env["HIP_VISIBLE_DEVICES"] == "-1"


def test_other_policies_gain_no_cpunodebind() -> None:
    assert numa.numactl_args_for_policy("interleave=all") == ["--interleave=all"]
    assert numa.numactl_args_for_policy("interleave=0,1") == ["--interleave=0,1"]


def test_prewarm_never_interleaves_a_cool_role_onto_hot_nodes() -> None:
    assert stack_prewarm._numa_args_for_roles({"architect_general"}) == (
        "--cpunodebind=2,3",
        "--interleave=2,3",
    )
    assert stack_prewarm._numa_args_for_roles({"frontdoor"}) == ("--interleave=all",)


def test_api_lane_prefix_is_node0() -> None:
    assert numa.api_lane_prefix() == _API


def test_start_orchestrator_spawns_on_the_api_lane(monkeypatch, tmp_path: Path) -> None:
    seen: dict = {}

    class _FakePopen:
        pid = 4242

        def __init__(self, argv, **kwargs):
            seen.update(argv=argv, env=kwargs["env"])

    monkeypatch.setattr(oss.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(oss, "LOG_DIR", tmp_path)
    monkeypatch.setattr(oss, "enforce_placement", lambda *_a, **_k: None)
    monkeypatch.setattr(oss, "_pids_on_port", lambda _p: [])
    monkeypatch.setattr(oss, "wait_for_health", lambda *_a, **_k: True)
    monkeypatch.setattr(oss, "_write_orchestrator_marker", lambda **_k: tmp_path / "m")
    monkeypatch.setattr(oss, "_set_oom_protection", lambda *_a: None)
    monkeypatch.setattr(oss, "_child_pids", lambda _p: [])
    assert oss.start_orchestrator() is not None
    assert seen["argv"][: len(_API)] == _API
    assert seen["env"]["HIP_VISIBLE_DEVICES"] == "-1"


def test_single_bge_embedder_on_node0() -> None:
    assert sm.EMBEDDER_PORTS == [8090]
    placement = sm.EMBEDDING_PLACEMENT[8090]
    assert (placement.cpuset, placement.numa_node) == ("16-23", 0)
    assert oss._embedding_spawn_prefix(8090, placement, bench_force=False) == _API
    cmd = oss._build_embedding_command(8090)
    assert cmd[cmd.index("-t") + 1] == "2"
    assert cmd[cmd.index("-m") + 1].endswith("bge-large-en-v1.5-f16.gguf")
    assert build_launch_env("embedder", {})["HIP_VISIBLE_DEVICES"] == "-1"


def _flag(argv: tuple[str, ...], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_rocm1_moe_cache_command() -> None:
    cmd = sc.build_rocm1_dynamic_moe_cache_command(research_registry=_registry())
    assert cmd.argv[:7] == (
        "numactl", "--cpunodebind=2,3", "--interleave=2,3", "--", "taskset", "-c", "48-71",
    )
    assert cmd.env["HIP_VISIBLE_DEVICES"] == "1"
    assert _flag(cmd.argv, "--device") == "ROCm0"
    assert _flag(cmd.argv, "--moe-cache-mib") == "46080"
    smaller = sc.build_rocm1_dynamic_moe_cache_command(
        moe_cache_mib=40000, research_registry=_registry()
    )
    assert _flag(smaller.argv, "--moe-cache-mib") == "40000"
    with pytest.raises(ValueError):
        sc.build_rocm1_dynamic_moe_cache_command(
            moe_cache_mib=50000, research_registry=_registry()
        )


@pytest.mark.parametrize(
    ("mode", "ctv", "allreduce"), [("layer", "q8_0", None), ("tensor", "q4_0", "internal")]
)
def test_dual_mi210_commands(mode: str, ctv: str, allreduce: str | None) -> None:
    cmd = sc.build_dual_mi210_command(mode, research_registry=_registry())
    assert cmd.argv[:7] == (
        "numactl", "--cpunodebind=2", "--membind=2,3", "--", "taskset", "-c", "48-71",
    )
    assert _flag(cmd.argv, "-sm") == mode
    assert _flag(cmd.argv, "-ctv") == ctv
    assert _flag(cmd.argv, "--device") == "ROCm0,ROCm1"
    assert cmd.env["HIP_VISIBLE_DEVICES"] == "0,1"
    assert cmd.env.get("GGML_CUDA_ALLREDUCE") == allreduce
    assert "-md" in cmd.argv
    assert "-md" not in sc.build_dual_mi210_command(
        mode, mtp=False, research_registry=_registry()
    ).argv


def test_v13_light_services_zero_overlap_with_ds41f() -> None:
    from scripts.server.placement_feasibility import fold_physical, parse_cpus

    ds41f = parse_cpus(numa.V13_DS41F_CPUSET)
    assert ds41f == set(range(48, 96))
    assert numa.V13_LIGHT_SERVICE_CPUSETS.keys() == {8000, 8090, 9000, 9002}
    driver = parse_cpus(numa.V13_GPU0_DRIVER_CORES)
    for port, spec in numa.V13_LIGHT_SERVICE_CPUSETS.items():
        cores = parse_cpus(spec)
        assert cores <= set(range(16, 48)), port
        assert not fold_physical(cores) & fold_physical(ds41f), port
        assert not fold_physical(cores) & driver, port
    assert sm.EMBEDDING_PLACEMENT[8090].cpuset == numa.V13_API_LANE[0]
    assert sm.AUX_SERVICES["whisper"].cpuset == numa.V13_WHISPER_LANE[0]
    assert sm.AUX_SERVICES["tts"].cpuset == numa.V13_TTS_LANE[0]
    assert numa.API_LANE_CPUSET == numa.V13_API_LANE[0]


def test_placement_feasibility_clean_for_v13() -> None:
    from scripts.server import placement_feasibility as pf

    art = pf.build_artifact()
    assert len(art["topology_hash"]) == 64
    assert art["role_instance_cpusets"]["architect_general"] == ["48-95"]
    verdict = pf.pair_verdict(numa.V13_API_LANE[0], numa.V13_DS41F_CPUSET)
    assert verdict["may_co_run"] and verdict["shared_physical_cores"] == 0
