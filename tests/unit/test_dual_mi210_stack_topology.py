"""Offline regression coverage for the operator-authorized dual MI210 stack."""

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from scripts.server import stack_numa as numa
from scripts.server.stack_env import build_launch_env

ROOT = Path(__file__).resolve().parents[2]


def registry():
    return yaml.safe_load((ROOT / "orchestration/model_registry.yaml").read_text())


def test_frontdoor_resident_gpu0():
    doc = registry()
    row = doc["server_mode"]["frontdoor"]
    assert "Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf" in row["model_path"]
    assert "/tmp/" not in row["model_path"]
    assert row["serving_shape"]["kv_unified"] is False
    assert row["device"] == "ROCm0"
    assert row["gpu_device"] == 0
    assert numa.NUMA_CONFIG["frontdoor"]["instances"] == [("40-47,136-143", 8070, 8)]
    assert numa.NUMA_CONFIG["frontdoor"]["numactl_policy"] == "membind=1"
    assert not numa.NUMA_CONFIG["frontdoor"].get("mlock")
    assert not numa.NUMA_CONFIG["frontdoor"].get("numa_pre_evict_gib")
    assert build_launch_env("frontdoor", {})["HIP_VISIBLE_DEVICES"] == "0"
    model_role = doc["roles"][row["model_role"]]
    draft = model_role["drafters"]["mtp"]
    assert draft["draft_model"].endswith("mtp-Qwen4-35B-A3B-Q8_0-20261207.gguf")
    assert draft["spec_type"] == "draft-mtp"
    assert draft["device_draft"] == "ROCm0"
    for key, expected in dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0).items():
        assert doc["roles"]["frontdoor"]["generation_defaults"][key] == expected
    assert doc["roles"]["frontdoor"]["generation_defaults"]["presence_penalty"] == 0.0
    assert "worker_general" in row["shared_with"]


@pytest.mark.parametrize("role", ["architect_critic", "worker_vision"])
def test_dynamic_gpu1_placement_and_hip_remapping(role):
    row = registry()["server_mode"][role]
    assert row["device"] == "ROCm1"
    assert row["gpu_device"] == 1
    assert numa.NUMA_INSTANCE_SHAPES[role] == ("GPU_Q2_LANE",)
    assert numa.NUMA_CONFIG[role]["numactl_policy"] == "membind=2"
    assert build_launch_env(role, {"HIP_VISIBLE_DEVICES": "-1"})["HIP_VISIBLE_DEVICES"] == "1"
    cmd = ["llama-server", "--device", "ROCm1", "--device-draft", "ROCm1"]
    assert numa.localize_gpu_devices(cmd, role) == [
        "llama-server",
        "--device",
        "ROCm0",
        "--device-draft",
        "ROCm0",
    ]
    assert cmd[2] == "ROCm1"
    assert set(numa.gpu1_slot_roles()) == {"architect_critic", "worker_vision"}


@pytest.mark.parametrize("alias", ["coder_escalation", "ingest_long_context", "vision_escalation"])
def test_gpu1_alias_env(alias):
    assert build_launch_env(alias, {})["HIP_VISIBLE_DEVICES"] == "1"


def test_cpu_architect_target_only():
    doc = registry()
    row = doc["server_mode"]["architect_general"]
    assert "DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf" in row["model_path"]
    assert row["chat_template_file"].endswith("60aced6fb4e8fe488eb1f2ba2454e6c815e3a58208611d541586f9adc6477e13.jinja")
    assert row["device"] == "none"
    assert numa.NUMA_INSTANCE_SHAPES["architect_general"] == ("CPU_48T_COOL_NODES23",)
    cfg = numa.NUMA_CONFIG["architect_general"]
    assert cfg["numactl_policy"] == "interleave=2,3"
    assert cfg["mlock"] is False and cfg["numa_pre_evict_gib"] == 40
    env = build_launch_env("architect_general", {})
    assert env["HIP_VISIBLE_DEVICES"] == "-1"
    assert env["LLAMA_DSV41_SPARSE"] == "1"
    assert env["GGML_IQK_MXFP4_ZMM"] == "1"
    assert env["GGML_IQK_MXFP4_FUSE_UPGATE"] == "1"
    for key in (
        "GGML_FA_MQA512",
        "GGML_MOE_WSUM_FOLD",
        "GGML_IQK_SLAB_WEIGHTED_ALL",
        "GGML_NOHUGEPAGE_PROCESS",
        "LLAMA_DSV41_FUSED_INDEXER",
        "LLAMA_DSV41_CAND_COMPACT",
    ):
        assert env[key] == "1"
    assert env["OMP_NUM_THREADS"] == "48"
    assert env["OMP_PROC_BIND"] == "close"
    assert env["OMP_PLACES"] == "cores"
    assert env["GGML_IQK"] == env["GGML_IQK_MXFP4"] == env["GGML_IQK_MXFP4_NY1_ROWS"] == "1"
    assert row["serving_shape"]["kv_quant"] == {"k": "q8_0", "v": "q8_0"}
    assert row["serving_shape"]["kv_unified"] is False
    topology = yaml.safe_load((ROOT / "orchestration/stack_topology.yaml").read_text())
    assert topology["drafter_selection"]["architect_general"] == "none"
    numa._assert_instance_invariants()


def test_swap_only_stops_gpu1_hosts(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_WINDOW_STACK_STOP_FILE", str(tmp_path / "stop.json"))
    from scripts.server import stack_commands as commands

    with (
        patch.object(commands, "cmd_stop", return_value=0) as stop,
        patch.object(commands, "cmd_reload", return_value=0) as reload,
        patch.object(commands, "_pids_on_port", return_value=[]),
    ):
        assert commands.cmd_swap_gpu1("worker_vision", numa.gpu1_slot_roles()) == 0
        args = stop.call_args.args[0]
        assert set(args.components) == {"server_8083", "server_8086"}
        assert args.all is False
        assert reload.call_args.args[0].components == ["server_8086"]
        stop.reset_mock()
        assert commands.cmd_swap_gpu1("frontdoor", numa.gpu1_slot_roles()) == 2
        stop.assert_not_called()


def test_gpu1_release_does_not_reload(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_WINDOW_STACK_STOP_FILE", str(tmp_path / "stop.json"))
    from scripts.server import stack_commands as commands

    with (
        patch.object(commands, "cmd_stop", return_value=0),
        patch.object(commands, "cmd_reload") as reload,
        patch.object(commands, "_pids_on_port", return_value=[]),
    ):
        assert commands.cmd_swap_gpu1("release", numa.gpu1_slot_roles()) == 0
        reload.assert_not_called()


def test_gpu_capacity_is_per_card_with_exclusive_gpu1_tenants():
    from scripts.server.stack_manifest import serving_shape_capacity_report

    devices = serving_shape_capacity_report()["gpu"]["per_device"]
    assert set(devices) == {"ROCm0", "ROCm1"}
    assert set(devices["ROCm0"].per_role) == {"frontdoor"}
    assert len(devices["ROCm1"].per_role) == 1
    assert all(fit.ok for fit in devices.values())


def test_flash_next_research_fallback_survives():
    # The isolated research SSOT is a sibling worktree in this rollout.
    research = (
        ROOT.parent
        / (ROOT.name[:-5] + "-eir" if ROOT.name.endswith("-orch") else "epyc-inference-research")
        / "orchestration/model_registry.yaml"
    )
    if not research.exists():
        pytest.skip("Research SSOT is not checked out beside this repository")
    doc = yaml.safe_load(research.read_text())
    fallback = doc["roles"]["qwen38_flash_next_ud_iq4xs_local"]
    assert "Qwen3.8-Flash-Next" in fallback["model"]["path"]
    assert "/mnt/raid0/llm/tmp/" not in research.read_text()


def test_stop_gpu1_alias_preserves_gpu0_state():
    from argparse import Namespace
    from scripts.server import stack_commands as commands
    from scripts.server.stack_state import ProcessInfo

    def info(role, pid, port):
        return ProcessInfo(
            role=role,
            pid=pid,
            port=port,
            started_at="2026-12-10T00:00:00",
            model_path="/models/mock.gguf",
            log_file="mock.log",
        )

    state = {
        "server_8070": info("frontdoor", 1, 8070),
        "server_8083": info("architect_critic", 2, 8083),
    }
    with (
        patch.object(commands, "load_state", return_value=state),
        patch.object(commands, "save_state") as save,
        patch.object(commands, "_verify_state_pid", return_value=(True, "matched")),
        patch.object(commands, "kill_process", return_value=True) as kill,
        patch.object(commands, "_refresh_runtime_facts_manifest"),
        patch.object(commands, "realized_stack_numa_mode_from_state", return_value="both"),
    ):
        assert commands.cmd_stop(Namespace(all=False, components=["coder_escalation"])) == 0
        kill.assert_called_once_with(2)
        assert set(save.call_args.args[0]) == {"server_8070"}


def test_runtime_attestation_resolves_gpu1_local_ordinal(monkeypatch):
    from types import SimpleNamespace
    from scripts.server import stack_commands as commands, env_attestation

    info = SimpleNamespace(pid=123, port=8083, role="architect_critic")
    cmd = [
        "llama-server",
        "--device",
        "ROCm0",
        "--device-draft",
        "ROCm0",
        "--spec-type",
        "draft-mtp",
    ]
    contract = {
        "requirements": {},
        "runtime": {
            "flags": {
                "device": "ROCm1",
                "device_draft": "ROCm1",
                "spec": {"enabled": True, "type": "draft-mtp"},
            }
        },
    }
    monkeypatch.setattr(env_attestation, "read_environ", lambda pid: {"HIP_VISIBLE_DEVICES": "1"})
    assert commands._runtime_attestation_warnings("server_8083", info, cmd, contract) == []
    monkeypatch.setattr(env_attestation, "read_environ", lambda pid: {"HIP_VISIBLE_DEVICES": "0"})
    errors = commands._runtime_attestation_warnings("server_8083", info, cmd, contract)
    assert any("device" in error for error in errors)
