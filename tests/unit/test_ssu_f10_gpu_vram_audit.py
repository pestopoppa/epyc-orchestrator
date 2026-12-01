"""Unit tests for SSU-F10: GPU VRAM per-buffer log verbosity and decomposition parser."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts.server import orchestrator_stack as oss
from scripts.server.vram_audit import (
    audit_role_log,
    check_vram_budget,
    declared_role_vram_budget_gib,
    parse_gpu_vram_breakdown,
)


def _flag_value(cmd: list[str], flag: str) -> str | None:
    for i, tok in enumerate(cmd):
        if tok == flag and i + 1 < len(cmd):
            return cmd[i + 1]
    return None


# ---------------------------------------------------------------------------
# 1. GPU role verbosity emission vs CPU-only invariance
# ---------------------------------------------------------------------------


def test_gpu_role_architect_critic_emits_verbosity_4_without_touching_gpu(tmp_path) -> None:
    """Live stack-prior GPU role (architect_critic) gets --verbosity 4 in build_server_command."""
    from src.registry.registry_loader import RegistryLoader

    rc = RegistryLoader().get_role("architect_critic")
    assert rc is not None
    cmd = oss.build_server_command(rc, 8083, prepare_runtime_dirs=False)
    assert _flag_value(cmd, "--device") == "ROCm0"
    assert _flag_value(cmd, "--verbosity") == "4"


def test_cpu_role_frontdoor_does_not_emit_verbosity_flag() -> None:
    """CPU-only roles keep their exact argv without --verbosity."""
    from src.registry.registry_loader import RegistryLoader

    rc = RegistryLoader().get_role("frontdoor")
    assert rc is not None
    cmd = oss.build_server_command(rc, 8070, prepare_runtime_dirs=False)
    assert _flag_value(cmd, "--device") == "none"
    assert "--verbosity" not in cmd
    assert "-lv" not in cmd
    assert "-v" not in cmd


@pytest.mark.parametrize(
    ("kwargs", "expected_device"),
    [
        ({"embedding_mode": True}, "none"),
        ({"eval_batch_frontdoor_mode": True}, "none"),
        ({"dev_mode": True}, "none"),
        ({"worker_pool_mode": True, "worker_type": "fast"}, "none"),
        ({"worker_pool_mode": True, "worker_type": "explore"}, "none"),
        ({"vision_mode": True, "vision_type": "worker"}, "none"),
    ],
)
def test_non_gpu_launch_modes_do_not_emit_verbosity(kwargs: dict, expected_device: str) -> None:
    cmd = oss.build_server_command(None, 8099, **kwargs)
    assert _flag_value(cmd, "--device") == expected_device
    assert "--verbosity" not in cmd


def test_gpu_shadow_lane_mode_emits_verbosity_4(monkeypatch) -> None:
    monkeypatch.setattr(
        oss,
        "_stack_prior_launch",
        lambda _role: (
            {"model_path": "/models/qwen38-27b.gguf"},
            {
                "binary_path": "/opt/llama-hip/bin/llama-server",
                "cache": {"context_tokens": 65536, "slots": 8, "kv_type_k": "f16", "kv_type_v": "f16"},
                "flags": {"device": "ROCm0", "n_gpu_layers": "all", "reasoning": "off"},
            },
        ),
    )
    monkeypatch.setattr(oss, "_resolve_thread_count", lambda _role, _idx: "8")
    monkeypatch.setattr(oss, "_verify_artifact_integrity", lambda cmd, *_a, **_kw: cmd)

    cmd = oss.build_server_command(None, 18100, gpu_shadow_lane_mode=True)
    assert _flag_value(cmd, "--device") == "ROCm0"
    assert _flag_value(cmd, "--verbosity") == "4"


def test_gpu_role_does_not_duplicate_existing_verbosity_flag(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(oss, "SLOT_SAVE_DIR", tmp_path)
    monkeypatch.setattr(oss, "_resolve_thread_count", lambda _role, _idx: "8")
    monkeypatch.setattr(oss, "_verify_artifact_integrity", lambda cmd, *_a, **_kw: cmd)
    monkeypatch.setattr(
        oss,
        "_build_role_command",
        lambda *_a, **_kw: [
            "/opt/llama/bin/llama-server",
            "-m",
            "/m/gpu.gguf",
            "--device",
            "ROCm0",
            "-lv",
            "5",
        ],
    )
    monkeypatch.setattr(
        oss,
        "_stack_prior_launch",
        lambda _role: ({}, {"flags": {"device": "ROCm0", "n_gpu_layers": "all"}}),
    )
    fake_role = SimpleNamespace(name="architect_critic")
    cmd = oss.build_server_command(fake_role, 8083)
    assert "--verbosity" not in cmd
    assert _flag_value(cmd, "-lv") == "5"


def test_gpu_launch_triggered_by_ngl_without_cpu_device_override() -> None:
    cmd = ["/opt/llama/bin/llama-server", "-m", "/m/x.gguf", "-ngl", "99"]
    oss._append_gpu_verbosity_args(cmd, {"n_gpu_layers": 99})
    assert _flag_value(cmd, "--verbosity") == "4"


# ---------------------------------------------------------------------------
# 2. parse_gpu_vram_breakdown & check_vram_budget
# ---------------------------------------------------------------------------

_SAMPLE_V4_LOG = """
0.00.056.431 I cmn  common_param: common_params_print_info: verbosity = 4 (adjust with the `-lv N` CLI arg)
0.01.073.194 I load_tensors:        ROCm0 model buffer size = 26402.70 MiB
0.01.073.195 I load_tensors:    ROCm_Host model buffer size =  1288.28 MiB
0.02.451.128 I llama_context: constructing llama_context
0.03.290.768 I llama_kv_cache:      ROCm0 KV buffer size =  6528.00 MiB
0.03.299.962 I llama_memory_recurrent:      ROCm0 RS buffer size =  2992.50 MiB
0.03.358.390 I sched_reserve:      ROCm0 compute buffer size =  1856.33 MiB
0.03.358.396 I sched_reserve:  ROCm_Host compute buffer size =   848.34 MiB
0.03.438.338 I llama_context: constructing llama_context
0.03.439.508 I llama_kv_cache:      ROCm0 KV buffer size =   768.00 MiB
0.03.496.483 I sched_reserve:      ROCm0 compute buffer size =  1040.06 MiB
0.03.496.490 I sched_reserve:  ROCm_Host compute buffer size =   848.07 MiB
0.03.572.208 I sched_reserve: reserving ...
0.03.625.729 I sched_reserve:      ROCm0 compute buffer size =  1040.06 MiB
0.03.625.735 I sched_reserve:  ROCm_Host compute buffer size =   848.07 MiB
"""

_SAMPLE_V3_SUPPRESSED_LOG = """
0.00.056.455 I cmn  common_param: common_params_print_info: verbosity = 3 (adjust with the `-lv N` CLI arg)
0.00.057.980 I srv    load_model: loading model '/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf'
0.04.208.923 I srv  llama_server: model loaded
0.04.208.927 I srv  llama_server: listening on http://127.0.0.1:8083
"""


def test_parse_gpu_vram_breakdown_extracts_all_four_buffer_classes() -> None:
    bd = parse_gpu_vram_breakdown(_SAMPLE_V4_LOG)
    assert bd.verbosity_seen == 4
    assert bd.devices == ("ROCm0",)
    assert bd.present_classes == (
        "load_tensors",
        "llama_kv_cache",
        "llama_memory_recurrent",
        "sched_reserve",
    )
    assert bd.load_tensors_mib == pytest.approx(26402.70)
    # Target (6528.00) + MTP draft (768.00)
    assert bd.llama_kv_cache_mib == pytest.approx(7296.00)
    assert bd.llama_memory_recurrent_mib == pytest.approx(2992.50)
    # Context 1 (1856.33) + Context 2 deduplicated re-reserve (1040.06)
    assert bd.sched_reserve_mib == pytest.approx(2896.39)
    # Host-side pinned buffers are isolated from GPU VRAM totals
    assert bd.host_buffers_mib["load_tensors:ROCm_Host"] == pytest.approx(1288.28)
    assert bd.total_gpu_mib == pytest.approx(39587.59)
    assert bd.total_gpu_gib == pytest.approx(39587.59 / 1024.0, rel=1e-4)


def test_parse_gpu_vram_breakdown_uses_latest_launch_when_log_appended() -> None:
    combined = (
        _SAMPLE_V3_SUPPRESSED_LOG
        + "\n"
        + _SAMPLE_V4_LOG
        + "\n0.00.010.000 I cmn  common_param: common_params_print_info: verbosity = 4\n"
        + "0.01.000.000 I load_tensors:        ROCm0 model buffer size = 10000.00 MiB\n"
        + "0.02.000.000 I llama_kv_cache:      ROCm0 KV buffer size =  2048.00 MiB\n"
        + "0.03.000.000 I sched_reserve:      ROCm0 compute buffer size =  512.00 MiB\n"
    )
    bd = parse_gpu_vram_breakdown(combined)
    assert bd.load_tensors_mib == pytest.approx(10000.00)
    assert bd.llama_kv_cache_mib == pytest.approx(2048.00)
    assert bd.llama_memory_recurrent_mib == pytest.approx(0.0)
    assert bd.sched_reserve_mib == pytest.approx(512.00)


def test_parse_gpu_vram_breakdown_detects_suppressed_verbosity_3() -> None:
    bd = parse_gpu_vram_breakdown(_SAMPLE_V3_SUPPRESSED_LOG)
    assert bd.verbosity_seen == 3
    assert bd.present_classes == ()
    assert bd.total_gpu_mib == 0.0

    check = check_vram_budget(bd, declared_budget_gib=38.5, role="architect_critic")
    assert not check.ok
    assert check.status == "missing_breakdown"
    assert "verbosity=3" in check.summary


def test_check_vram_budget_detects_ok_overrun_and_under_budget_discrepancy() -> None:
    bd = parse_gpu_vram_breakdown(_SAMPLE_V4_LOG)
    measured = bd.total_gpu_gib  # ~38.6598 GiB

    ok_res = check_vram_budget(bd, declared_budget_gib=measured + 0.25, tolerance_gib=1.0, role="architect_critic")
    assert ok_res.ok
    assert ok_res.status == "ok"
    assert not ok_res.over_budget

    over_res = check_vram_budget(bd, declared_budget_gib=35.0, tolerance_gib=1.0, role="architect_critic")
    assert not over_res.ok
    assert over_res.status == "over_budget"
    assert over_res.over_budget

    under_res = check_vram_budget(bd, declared_budget_gib=45.0, tolerance_gib=1.0, role="architect_critic")
    assert not under_res.ok
    assert under_res.status == "under_budget_discrepancy"
    assert not under_res.over_budget


def test_declared_role_vram_budget_gib_resolves_architect_critic() -> None:
    budget = declared_role_vram_budget_gib("architect_critic")
    assert budget is not None and budget > 20.0
    check = audit_role_log("architect_critic", _SAMPLE_V4_LOG, tolerance_gib=3.0)
    assert check.ok
    assert check.role == "architect_critic"
