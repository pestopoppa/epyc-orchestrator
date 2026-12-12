"""Post-v13 staged profiles (2026-12-12): dry-run argv/env assertions only."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from scripts.server import stack_commands as sc

_RESEARCH = Path("/mnt/raid0/llm/epyc-inference-research")
_V13_BIN = "/mnt/raid0/llm/worktrees-cow/worktrees/s1-v13-x/build-hip/bin/llama-server"


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> Path:
    try:
        text = subprocess.run(
            ["git", "-C", str(_RESEARCH), "show", "origin/main:orchestration/model_registry.yaml"],
            check=True, capture_output=True, text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("epyc-inference-research origin/main registry unavailable")
    if "exl3_3p05bpw_dflash2_rocm1" not in text:
        pytest.skip("origin/main registry predates bfa80991c")
    path = tmp_path_factory.mktemp("reg") / "model_registry.yaml"
    path.write_text(text)
    return path


def test_exl3_profile_exact_argv(registry: Path) -> None:
    cmd = sc.build_exl3_3p05bpw_dflash2_rocm1_command(v13_binary=_V13_BIN, research_registry=registry)
    assert cmd.requires_v13_promoted_binary is True
    assert cmd.port == 8083
    assert cmd.env == {"HIP_VISIBLE_DEVICES": "1"}
    a = list(cmd.argv)
    assert a[0] == _V13_BIN
    assert a[a.index("-m") + 1].endswith("Qwen3.8-Flash-Next-EXL3-3.05bpw/model-00001-of-00002.gguf")
    assert a[a.index("-md") + 1].endswith("Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf")
    assert a[a.index("--port") + 1] == "8083"
    assert a[a.index("--device") + 1] == "ROCm0"
    assert a[a.index("-ot") + 1] == "per_layer_token_embd=CPU"
    assert (a[a.index("-ctk") + 1], a[a.index("-ctv") + 1]) == ("q8_0", "q4_0")
    assert "--kv-unified" not in a
    tail = "-ngl 99 -ot per_layer_token_embd=CPU -fa on -ctk q8_0 -ctv q4_0 -b 2048 -ub 2048 --cache-ram 0 --reasoning off --fit off"
    assert " ".join(a).endswith(tail)
    assert cmd == sc.build_exl3_3p05bpw_dflash2_rocm1_command(v13_binary=_V13_BIN, research_registry=registry)


@pytest.mark.parametrize("binary", [None, "", "/opt/build-hip/bin/llama-server"])
def test_exl3_profile_refuses_without_v13_binary(registry: Path, binary: str | None) -> None:
    with pytest.raises(ValueError):
        sc.build_exl3_3p05bpw_dflash2_rocm1_command(v13_binary=binary, research_registry=registry)


def test_cpu_48t_half_b_nodes23(registry: Path) -> None:
    cmd = sc.build_cpu_48t_half_b_nodes23_command(research_registry=registry)
    a = list(cmd.argv)
    assert a[:7] == ["numactl", "--cpunodebind=2,3", "--interleave=2,3", "--", "taskset", "-c", "48-95"]
    assert cmd.env == {"HIP_VISIBLE_DEVICES": "-1", "LLAMA_DSV41_SPARSE": "1", "OMP_NUM_THREADS": "48"}
    assert a[a.index("-m") + 1].endswith("DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf")
    assert (a[a.index("-t") + 1], a[a.index("-tb") + 1]) == ("48", "48")
    assert cmd.requires_v13_promoted_binary is False
    lo, hi = (int(x) for x in a[6].split("-"))
    assert (lo, hi) == (48, 95) and hi - lo + 1 == 48  # nothing on Node 0/1 (0-47)


def test_v12_primaries_untouched(registry: Path) -> None:
    reg = yaml.safe_load(registry.read_text())
    assert "v12" in reg["server_mode"]["architect_general"]["runtime_requirements"]["binary_dir"]
