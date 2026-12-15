"""Post-v13 staged profiles (2026-12-12): dry-run argv/env assertions only."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts.server import stack_commands as sc

_RESEARCH = Path("/mnt/raid0/llm/epyc-inference-research")
_V13_BIN = "/mnt/raid0/llm/worktrees-cow/worktrees/s1-v13-x/build-hip/bin/llama-server"


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> Path:
    override = os.environ.get("POST_V13_REGISTRY")
    if override:
        path = Path(override)
        if not path.exists():
            pytest.skip("POST_V13_REGISTRY path unavailable")
        return path
    try:
        text = subprocess.run(
            ["git", "-C", str(_RESEARCH), "show", "origin/main:orchestration/model_registry.yaml"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("epyc-inference-research origin/main registry unavailable")
    if "post_v13_gpu0_qwen4" not in text or "cpu_40t_cool_disjoint_nodes23" not in text:
        pytest.skip("origin/main registry predates post-v13 profiles")
    path = tmp_path_factory.mktemp("reg") / "model_registry.yaml"
    path.write_text(text)
    return path


def test_exl3_profile_exact_argv(registry: Path) -> None:
    cmd = sc.build_exl3_3p05bpw_dflash2_rocm1_command(v13_binary=_V13_BIN, research_registry=registry)
    assert cmd.requires_v13_promoted_binary is True
    assert cmd.port == 8083
    assert cmd.env == {"HIP_VISIBLE_DEVICES": "1", "LLAMA_DFLASH_NP4_NMAX": "3"}
    a = list(cmd.argv)
    assert a[0] == _V13_BIN
    assert a[a.index("-m") + 1].endswith("Qwen3.8-Flash-Next-EXL3-3.05bpw/model-00001-of-00002.gguf")
    assert a[a.index("-md") + 1].endswith("Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf")
    assert a[a.index("--port") + 1] == "8083"
    assert a[a.index("--device") + 1] == "ROCm0"
    assert a[a.index("-ot") + 1] == "per_layer_token_embd=CPU"
    assert (a[a.index("-ctk") + 1], a[a.index("-ctv") + 1]) == ("q8_0", "q4_0")
    assert "--kv-unified" in a and "--reasoning" not in a and "--jinja" in a
    tail = "-ngl 99 -ot per_layer_token_embd=CPU -ngld 99 --spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-p-min 0.0 -fa on -ctk q8_0 -ctv q4_0 --kv-unified --no-mmap -np 4 -c 268288 -b 2048 -ub 1024 --ctx-checkpoints 8 --checkpoint-min-step 8192 --checkpoint-after-gen --no-cache-idle-slots --cache-ram 0 --jinja --fit off"
    assert " ".join(a).endswith(tail)
    assert cmd == sc.build_exl3_3p05bpw_dflash2_rocm1_command(v13_binary=_V13_BIN, research_registry=registry)


@pytest.mark.parametrize("binary", [None, "", "/opt/build-hip/bin/llama-server"])
def test_exl3_profile_refuses_without_v13_binary(registry: Path, binary: str | None) -> None:
    with pytest.raises(ValueError):
        sc.build_exl3_3p05bpw_dflash2_rocm1_command(v13_binary=binary, research_registry=registry)


def test_cpu_40t_cool_disjoint_nodes23(registry: Path) -> None:
    cmd = sc.build_cpu_40t_cool_disjoint_nodes23_command(registry)
    assert cmd == sc.build_cpu_48t_half_b_nodes23_command(research_registry=registry)
    a = list(cmd.argv)
    assert cmd.port == 8074 and a[a.index("--port") + 1] == "8074"
    assert a[:7] == ["numactl", "--cpunodebind=2,3", "--interleave=2,3", "--", "taskset", "-c", "48-95"]
    assert cmd.env == {"HIP_VISIBLE_DEVICES": "-1", "LLAMA_DSV41_SPARSE": "1", "OMP_NUM_THREADS": "48"}
    assert a[a.index("-m") + 1] == yaml.safe_load(registry.read_text())["server_mode"]["architect_general"]["model_path"]
    assert (a[a.index("-t") + 1], a[a.index("-tb") + 1]) == ("48", "48")
    assert cmd.requires_v13_promoted_binary is False
    j = " ".join(a)
    for flag in ("-fa on", "-ctk q8_0", "-ctv q8_0", "--no-kv-unified", "--no-mmap", "-np 2",
                 "-c 131072", "-b 2048", "-ub 2048", "--jinja", "--cache-ram 32768", "--ctx-checkpoints 32"):
        assert flag in j
    assert a[a.index("--chat-template-file") + 1] == "/mnt/raid0/llm/models/chat-templates/deepseek-v41-flash-epyc-v1.jinja"
    cores = {c for p in a[6].split(",") for c in range(int(p.split("-")[0]), int(p.split("-")[-1]) + 1)}
    assert len(cores) == 48
    assert not cores & set(range(0, 48))  # nothing on Node 0/1 (incl. :8000/:8090/:9000/:9002)
    assert cores == set(range(48, 96))  # full clean 48T cool Nodes 2+3


def test_cpu_48t_cool_nodes23_v13(registry: Path) -> None:
    cmd = sc.build_cpu_48t_cool_nodes23_command(registry)
    a = list(cmd.argv)
    assert a[:7] == ["numactl", "--cpunodebind=2,3", "--interleave=2,3", "--", "taskset", "-c", "48-95"]
    assert (a[a.index("-t") + 1], a[a.index("-tb") + 1]) == ("48", "48")
    assert cmd.env["OMP_NUM_THREADS"] == "48" and cmd.env["HIP_VISIBLE_DEVICES"] == "-1"
    assert a[a.index("--port") + 1] == "8074"
    cores = set(range(48, 96))
    for spec in sc_numa().V13_LIGHT_SERVICE_CPUSETS.values():
        light = {c for p in spec.split(",") for c in range(int(p.split("-")[0]), int(p.split("-")[-1]) + 1)}
        assert not light & cores and not {c % 96 for c in light} & cores
    with pytest.raises(ValueError):
        sc.build_cpu_48t_cool_nodes23_command(registry, v13_binary=_V12_BIN)
    ok = sc.build_cpu_48t_cool_nodes23_command(registry, v13_binary=_V13_BIN)
    assert ok.argv[7] == _V13_BIN


def sc_numa():
    from scripts.server import stack_numa

    return stack_numa


_Q4KM = "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
_V12_BIN = "/mnt/raid0/llm/kernels/builds/gpu-20261210-fdfabc802-v12/bin/llama-server"


def test_qwen4_q4km_v13(registry: Path) -> None:
    cmd = sc.build_post_v13_gpu0_qwen4_q4km_command(_V13_BIN, registry_path=registry)
    a = list(cmd.argv)
    assert a[0] == _V13_BIN and a[a.index("-m") + 1].endswith(_Q4KM)
    assert (a[a.index("-ctk") + 1], a[a.index("-ctv") + 1]) == ("q8_0", "q8_0")
    assert a[a.index("--port") + 1] == "8070" and cmd.port == 8070
    assert "--no-kv-unified" in a and "--kv-unified" not in a
    assert cmd.env == {"HIP_VISIBLE_DEVICES": "0", "LLAMA_PLE_PINNED": "1"}
    assert cmd.requires_v13_promoted_binary is True
    assert "-md" not in a and "--reasoning" not in a
    for flag in ("-np 4", "-c 1048576", "--no-mmap", "--jinja", "--fit off", "-fa on"):
        assert flag in " ".join(a)
    assert {"worker", "worker_math", "toolrunner"} <= set(cmd.worker_aliases_shared)


@pytest.mark.parametrize("binary", [None, "", _V12_BIN])
def test_qwen4_q4km_rejects_non_v13(registry: Path, binary: str | None) -> None:
    with pytest.raises(ValueError):
        sc.build_post_v13_gpu0_qwen4_q4km_command(binary, registry_path=registry)


def test_qwen4_q4km_v12_fallback(registry: Path) -> None:
    cmd = sc.build_post_v13_gpu0_qwen4_q4km_command(_V12_BIN, v12_fallback=True, registry_path=registry)
    a = list(cmd.argv)
    assert "--no-kv-unified" in a and "--kv-unified" not in a
    assert a[a.index("-m") + 1].endswith(_Q4KM)
    assert (a[a.index("-ctk") + 1], a[a.index("-ctv") + 1]) == ("q8_0", "q8_0")
    assert cmd.env == {"HIP_VISIBLE_DEVICES": "0", "LLAMA_PLE_PINNED": "1"}
    assert a[a.index("--port") + 1] == "8070"


def test_v12_primaries_untouched(registry: Path) -> None:
    reg = yaml.safe_load(registry.read_text())
    assert "v13" in reg["server_mode"]["architect_general"]["runtime_requirements"]["binary_dir"]


_V131_BIN = "/mnt/raid0/llm/kernels/builds/cpu-20261213-b50185a54-v13.1/bin/llama-server"


def test_cpu_48t_lora_default(registry: Path) -> None:
    a = list(sc.build_cpu_48t_cool_nodes23_command(registry).argv)
    assert a[a.index("--lora") + 1] == (
        "/mnt/raid0/llm/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/"
        "lora/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf"
    )
    assert "--lora-scaled" not in a


def test_cpu_48t_lora_scaled(registry: Path) -> None:
    a = list(sc.build_cpu_48t_cool_nodes23_command(registry, lora_scale=0.8).argv)
    assert a[a.index("--lora-scaled") + 1] == f"{sc.DS41F_HERETIC_LORA_PATH}:0.8"
    assert "--lora" not in a


@pytest.mark.parametrize("path", [None, ""])
def test_cpu_48t_lora_opt_out(registry: Path, path: str | None) -> None:
    a = list(sc.build_cpu_48t_cool_nodes23_command(registry, lora_path=path).argv)
    assert "--lora" not in a and "--lora-scaled" not in a


@pytest.mark.parametrize("scale", [0, -1.0, float("nan"), float("inf")])
def test_cpu_48t_lora_invalid_scale(registry: Path, scale: float) -> None:
    with pytest.raises(ValueError):
        sc.build_cpu_48t_cool_nodes23_command(registry, lora_scale=scale)


def test_cpu_48t_accepts_v131_binary(registry: Path) -> None:
    cmd = sc.build_cpu_48t_cool_nodes23_command(registry, v13_binary=_V131_BIN)
    assert cmd.argv[7] == _V131_BIN


def test_is_v13_binary_resolves_symlink(tmp_path: Path) -> None:
    real = tmp_path / "gpu-20261213-b50185a54-v13.1" / "bin"
    real.mkdir(parents=True)
    (real / "llama-server").write_text("")
    link = tmp_path / "production" / "llama-server"
    link.parent.mkdir()
    link.symlink_to(real / "llama-server")
    assert sc._is_v13_binary(link)
    assert not sc._is_v13_binary("/opt/nonexistent/llama-server")
