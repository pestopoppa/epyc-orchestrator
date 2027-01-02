import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

from scripts.server import v14_cutover_flags as m

SCRIPT = Path(m.__file__)


def test_default_off_identity(monkeypatch):
    monkeypatch.delenv(m.ENV_FLAG, raising=False)
    monkeypatch.setenv(m.DS41F_GPU_MOE_SPLIT_ENV, "2,2")
    a = ["x", "--cache-ram", "0"]
    env = {"LLAMA_DSV41_CED_TAIL": "512", "OTHER": "value"}
    for port in (8074, 8070, 8072, 8083, 8102):
        r = m.apply_v14(a, port)
        assert r == a and r is not a
        copied_env = m.apply_v14_env(env, port)
        assert type(copied_env) is dict
        assert copied_env == env and copied_env is not env


def test_env_enables(monkeypatch):
    monkeypatch.setenv(m.ENV_FLAG, "1")
    assert "--spec-draft-n-max" in m.apply_v14(["x"], 8072)
    assert m.apply_v14_env({}, 8074)["LLAMA_DSV41_CED_TAIL"] == "2688"
    assert m.apply_v14_env({}, 8074, enabled=False) == {}


@pytest.mark.parametrize("port", [8070, 8083, 8074, 8072, 8102])
def test_prefill_budget(port):
    flag = "--prefill-budget-target-ms"
    base = ["server"]
    assert m.apply_v14(base, port, enabled=False) == base
    after = m.apply_v14(base, port, enabled=True)
    if port in (8070, 8083):
        assert flag not in after
        assert m.apply_v14([*base, flag, "50", f"{flag}=75"], port, enabled=True) == after
    else:
        assert flag not in after
    if port == 8074:
        assert m.apply_v14([*base, flag, "50", f"{flag}=75"], port, enabled=True) == after
    if port == 8102:
        assert after == [*base, "--device", "ROCm0"]


def test_8074_replaces():
    a = [
        "s",
        "-b",
        "2048",
        "--batch-size=4096",
        "-ub=256",
        "--ubatch-size",
        "128",
        "--cache-ram",
        "0",
        "--ctx-checkpoints=2",
        "--chat-template-file",
        "old.jinja",
        "-tb=32",
        "--threads-batch",
        "20",
        "--threads-http=16",
        "--threads-http",
        "12",
    ]
    assert m.apply_v14(a, 8074, enabled=True) == [
        "s",
        "-b",
        "36864",
        "-ub",
        "512",
        "--cache-ram",
        "16384",
        "--ctx-checkpoints",
        "8",
        "--chat-template-file",
        m.DS41F_TEMPLATE,
        "--metrics",
        "--no-mmap",
        "-tb",
        "48",
        "--threads-http",
        "8",
    ]
    assert m.DS41F_DEFAULT_GPU_MOE_SPLIT == (0, 0)
    assert m.DS41F_TEMPLATE.startswith("/mnt/raid0/llm/models/chat-templates/sha256/")
    assert Path(m.DS41F_TEMPLATE).stem == m.DS41F_TEMPLATE_SHA256


@pytest.mark.parametrize(
    ("port", "overrides"),
    [
        (8072, {}),
        (
            8074,
            {
                "LLAMA_DSV41_CED_TAIL": "2688",
                "GGML_CUDA_NO_PINNED": "1",
                "LLAMA_SHARE_COMPUTE_BUFFERS": "1",
                "LLAMA_SNAPSLOT_CKPT": "1",
                "GGML_IQK_MXFP4": "1",
                "GGML_IQK_MXFP4_ZMM": "1",
                "GGML_IQK_MXFP4_FUSE_UPGATE": "1",
            },
        ),
        (
            8070,
            {
                "GGML_CUDA_AK_TF2_G7": "1",
                "GGML_HIP_TOPK_SELF_SAMPLE": "1",
                "LLAMA_GDN_KVBUFFER": "1",
                "LLAMA_SHARE_COMPUTE_BUFFERS": "1",
            },
        ),
        (
            8083,
            {
                "GGML_HIP_TOPK_SELF_SAMPLE": "1",
                "LLAMA_SHARE_COMPUTE_BUFFERS": "1",
            },
        ),
        (8102, {"HIP_VISIBLE_DEVICES": "1", "LLAMA_SNAPSLOT_CKPT": "1"}),
    ],
)
def test_enabled_env_copy(port, overrides, monkeypatch, tmp_path):
    monkeypatch.delenv(m.ENABLE_GATESIGHT_8083_ENV, raising=False)
    monkeypatch.delenv(m.GATESIGHT_8083_MODEL_ENV, raising=False)
    monkeypatch.setattr(m, "SPECIALIST_27B_GATESIGHT_MODEL", str(tmp_path / "missing.bin"))
    base = {"LLAMA_DSV41_CED_TAIL": "512", "OTHER": "value"}
    omp = {"OMP_PROC_BIND": "close", "OMP_WAIT_POLICY": "active", "OMP_PLACES": "cores"}
    held_off = {
        "LLAMA_DFLASH_COMPACT_VOCAB": "1",
        "LLAMA_MOER_EXTRACT": "prefill",
        "LLAMA_DFLASH_NP4_NMAX": "4",
    }
    assert set(m.OPT_IN_HELD_OFF_ENVS) == held_off.keys()
    env = MappingProxyType({**base, **held_off, **omp})
    after = m.apply_v14_env(env, port, enabled=True)
    assert type(after) is dict
    assert after == {**base, **overrides, **({} if port == 8074 else omp)}
    assert env == {**base, **held_off, **omp}


@pytest.mark.parametrize("gpu_layers", [6, 7])
def test_8074_optional_gpu_split_and_drafter(tmp_path, gpu_layers):
    template = tmp_path / "template.jinja"
    draft = tmp_path / "ds41f_dflash2_drafter_q8_0.gguf"
    template.touch()
    draft.touch()
    base = [
        "server",
        "--device",
        "ROCm0",
        "--gpu-layers=0",
        "--n-cpu-moe",
        "40",
        "-ot",
        "^other=CPU",
        "--spec-draft-model",
        "old.gguf",
        "--spec-type",
        "draft-mtp",
    ]
    opts = {
        "enabled": True,
        "verify_paths": True,
        "template_path": str(template),
        "gpu_moe_layers": gpu_layers,
        "ds41f_draft_path": str(draft),
    }
    argv = m.apply_v14(base, 8074, **opts)
    assert argv[argv.index("-ngl") + 1] == str(1 + gpu_layers)
    pattern, device = argv[argv.index("-ot") + 1].split("=")
    assert device == "CPU"
    assert [i for i in range(40) if re.search(pattern, f"blk.{i}.ffn_up_exps.weight")] == list(
        range(40 - gpu_layers)
    )
    assert "^other=CPU" in argv
    assert argv[-8:-4] == ["-md", str(draft), "--spec-type", "draft-dflash"]
    assert "--spec-draft-model" not in argv and "--gpu-layers=0" not in argv
    assert m.apply_v14(argv, 8074, **opts) == argv
    assert m.apply_v14(base, 8074, **{**opts, "enabled": False}) == base
    draft.unlink()
    with pytest.raises(m.V14CutoverError, match="DS41F drafter"):
        m.apply_v14(base, 8074, **opts)


@pytest.mark.parametrize("split", [(0, 0), (2, 2), (2, 3), (0, 40), (40, 0)])
def test_8074_multi_gpu_split(monkeypatch, split):
    base = [
        "server",
        "-ngl",
        "0",
        "--gpu-layers=1",
        "--n-gpu-layers",
        "2",
        "-ncmoe",
        "40",
        "--n-cpu-moe=30",
        "-cmoe",
        "--cpu-moe",
        "-sm",
        "none",
        "--split-mode=none",
        "-ts",
        "1,0",
        "--tensor-split=1,0",
        "--device",
        "none",
        "-ot",
        r"^blk\.(0|1)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU",
        r"--override-tensor=per_layer_token_embd\.weight=CPU,^other=CPU",
    ]
    argv = m.apply_v14(base, 8074, enabled=True, gpu_moe_split=split)
    assert argv == m.apply_v14(["server", "--override-tensor=^other=CPU"], 8074, enabled=True)[
        :-4
    ] + [
        "-sm",
        "layer",
        "-ts",
        "0.45,0.55",
        "-ngl",
        "99",
        *m.build_ds41f_multi_gpu_ot_args(*split),
        "-tb",
        "48",
        "--threads-http",
        "8",
    ]
    overrides = dict(item.split("=") for item in argv[argv.index("-ot") + 1].split(","))
    assert overrides.pop(r"per_layer_token_embd\.weight") == "CPU"
    n0, n1 = split
    expected = ["ROCm0"] * n0 + ["ROCm1"] * n1 + ["CPU"] * (40 - n0 - n1)
    for i, device in enumerate(expected):
        assert [
            target
            for pattern, target in overrides.items()
            if re.fullmatch(pattern, f"blk.{i}.ffn_up_exps.weight")
        ] == [device]

    monkeypatch.setenv(m.DS41F_GPU_MOE_SPLIT_ENV, f"{n0},{n1}")
    assert m.apply_v14(base, 8074, enabled=True) == argv
    assert m.apply_v14(argv, 8074, enabled=True) == argv
    assert "-sm" not in m.apply_v14(["server"], 8074, enabled=True, gpu_moe_layers=2)
    env = {"HIP_VISIBLE_DEVICES": "-1"}
    assert (
        m.apply_v14_env(env, 8074, enabled=True)
        == m.apply_v14_env(env, 8074, enabled=True, gpu_moe_split=split)
        == {
            **m.PORT_KERNEL_ENV[8074],
            "HIP_VISIBLE_DEVICES": "0,1",
            "GGML_IQK": "1",
            "GGML_IQK_MXFP4": "1",
            "GGML_IQK_MXFP4_NY1_ROWS": "1",
            "GGML_IQK_MXFP4_FUSE_UPGATE": "1",
            "LLAMA_DSV41_ZERO_CONCAT": "1",
        }
    )


@pytest.mark.parametrize("value", ["2", "2,one", "2,2,2", "-1,2", "20,21"])
def test_8074_rejects_invalid_gpu_split(monkeypatch, value):
    monkeypatch.setenv(m.DS41F_GPU_MOE_SPLIT_ENV, value)
    with pytest.raises(m.V14CutoverError, match=m.DS41F_GPU_MOE_SPLIT_ENV):
        m.apply_v14(["server"], 8074, enabled=True)
    with pytest.raises(m.V14CutoverError, match=m.DS41F_GPU_MOE_SPLIT_ENV):
        m.apply_v14_env({}, 8074, enabled=True)


def test_8070_dedup():
    a = [
        "s",
        "--reasoning",
        "off",
        "--reasoning=off",
        "-ot",
        "per_layer_token_embd=GPU",
        "--override-tensor=per_layer_token_embd=GPU",
        "-ot",
        "other=CPU",
        "--ple",
        "old.gguf",
        "--ple=other.gguf",
        "--lora=old.gguf",
        "--lora-init-without-apply",
        "-md",
        "old.gguf",
        "--model-draft=another.gguf",
        "--spec-draft-model",
        "third.gguf",
        "--spec-type=nextn",
        "--draft-max",
        "3",
        "--spec-draft-n-max=5",
    ]
    assert m.apply_v14(a, 8070, enabled=True, verify_paths=True) == [
        "s",
        "-ot",
        "other=CPU",
        "-ot",
        "per_layer_token_embd=CPU",
        "--ple",
        m.PLE_QUANT,
        "--lora",
        m.FRONTDOOR_CDOPD_LORA,
        "--lora-init-without-apply",
        "-md",
        m.FRONTDOOR_DF2_FT1_W4_DRAFT,
        "--spec-type",
        "draft-dflash",
        "--spec-draft-n-max",
        "7",
    ]
    assert Path(m.FRONTDOOR_CDOPD_LORA).name == "cdopd-qwen4-w5-pure-e23-r32-seed44-f16.gguf"
    assert Path(m.FRONTDOOR_DF2_FT1_W4_DRAFT).name == "df2-ft1-w4-scaleup-H-Q8_0.gguf"


def test_8070_explicit_gguf(tmp_path):
    gguf = tmp_path / "custom.gguf"
    gguf.touch()
    assert m.apply_v14([], 8070, enabled=True, verify_paths=True, ple_path=gguf)[:4] == [
        "-ot",
        "per_layer_token_embd=CPU",
        "--ple",
        str(gguf),
    ]


def test_8072_draft():
    r = m.apply_v14(["s", "--spec-draft-n-max", "5", "--draft-max", "6"], 8072, enabled=True)
    assert r == ["s", "--spec-draft-n-max", "3"]


def test_other_ports_untouched():
    a = ["s", "--draft-max", "9"]
    assert m.apply_v14(a, 8199, enabled=True) == a


def test_8083_swap(monkeypatch):
    a = [
        "s",
        "--port",
        "8083",
        "-m",
        "old.gguf",
        "--model=other.gguf",
        "-md=old-draft.gguf",
        "--model-draft",
        "other-draft.gguf",
        "--spec-type=nextn",
        "--spec-draft-n-max",
        "5",
        "--draft-max=9",
    ]
    monkeypatch.delenv(m.ENV_FLAG, raising=False)
    assert m.apply_v14(a, 8083, verify_paths=True) == a
    monkeypatch.setenv(m.ENV_FLAG, "1")
    assert m.apply_v14(a, 8083, enabled=False, verify_paths=True) == a
    assert m.apply_v14(a, 8083) == [
        "s",
        "--port",
        "8083",
        "-m",
        m.SPECIALIST_27B_MODEL,
        "-md",
        "/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf",
        "--spec-type",
        "draft-dflash",
        "--spec-draft-n-max",
        "7",
        "--cache-ram",
        "0",
        "--stopharm-probe",
        m.SPECIALIST_27B_STOPHARM_PROBE,
        "--stopharm-manifest",
        m.SPECIALIST_27B_STOPHARM_MANIFEST,
        "--stopharm-alpha",
        "0.05",
        "--stopharm-mode",
        "off",
    ]


@pytest.mark.parametrize("missing", ["model", "draft", "stopharm_probe", "stopharm_manifest", None])
def test_8083_verify_paths(monkeypatch, tmp_path, missing):
    for kind in ("model", "draft", "stopharm_probe", "stopharm_manifest"):
        path = tmp_path / f"{kind}.bin"
        monkeypatch.setattr(m, f"SPECIALIST_27B_{kind.upper()}", str(path))
        if kind != missing:
            path.touch()
    if missing:
        label = missing.replace("_", " ")
        with pytest.raises(m.V14CutoverError, match=f"specialist {label} missing"):
            m.apply_v14([], 8083, enabled=True, verify_paths=True)
    else:
        assert m.apply_v14([], 8083, enabled=True, verify_paths=True) == m.apply_v14(
            [], 8083, enabled=True
        )


def test_fail_closed(tmp_path):
    with pytest.raises(m.V14CutoverError):
        m.apply_v14([], 8070, enabled=True, verify_paths=True, ple_path=tmp_path / "missing.gguf")
    with pytest.raises(m.V14CutoverError):
        m.apply_v14([], 8070, enabled=True, ple_path="")
    with pytest.raises(m.V14CutoverError):
        m.apply_v14([], 8074, enabled=True, verify_paths=True, template_path=str(tmp_path / "no"))


@pytest.mark.parametrize("port", [8074, 8070, 8072, 8083])
def test_idempotent(port):
    once = m.apply_v14(["s"], port, enabled=True)
    assert m.apply_v14(once, port, enabled=True) == once


def test_dry_run():
    d = m.dry_run()
    assert d["enabled_default"] is False
    assert set(d["ports"]) == {"8074", "8070", "8072", "8083", "8102"}
    assert d["provenance"]["KS-G0"] == "EIR@ad46ec4bf"
    assert d["provenance"]["QWEN4-PLE"] == "EIR@6703c3028 (-10.68 GiB VRAM, -34.54% KLD)"
    assert d["provenance"]["DS41-CED.2"] == (
        "EIR@683964e86 (LLAMA_DSV41_CED_TAIL=2688 -b 36864 -ub 512, bit-exact +50.6% prefill)"
    )
    assert "+6.28% warm / +13.34% ABBA" in d["provenance"]["Q38FN-MTP-DEPTH"]
    assert d["provenance"]["SPECIALIST-SHOWDOWN-4WAY"] == (
        "EIR@7f1aba0ca (Qwen3.8-27B-Q8_0 + DFlash2-Q8_0, "
        "30.5 GiB, 107/118, 0.8028 SSU-F16, 12/12 @ 128 t/s)"
    )
    specialist = d["ports"]["8083"]
    assert specialist["role"] == "coder_escalation"
    assert "Qwen3.8-Flash-Next-EXL3-3.05bpw" in specialist["before"][4]
    assert specialist["after"] == m.apply_v14(specialist["before"], 8083, enabled=True)
    assert specialist["rollback"].startswith(f"unset {m.ENV_FLAG} GGML_HIP_TOPK_SELF_SAMPLE")
    assert d["ports"]["8072"]["env_after"] == {}
    assert "520ffdbe4" in d["provenance"]["DS41F-CACHE-HYDRATION"]
    architect = d["ports"]["8074"]
    assert architect["env_before"] == {}
    assert architect["env_after"]["LLAMA_DSV41_CED_TAIL"] == "2688"
    assert architect["rollback"].startswith(
        "unset ORCHESTRATOR_V14_CUTOVER_PRESET LLAMA_DSV41_CED_TAIL "
    )


@pytest.mark.parametrize(
    "args", [["--dry-run-json"], ["--enable-v14"], ["--dry-run-json", "--enable-v14"]]
)
def test_cli_dry_run(monkeypatch, args):
    monkeypatch.delenv(m.ENV_FLAG, raising=False)
    out = subprocess.run(
        [sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=True
    ).stdout
    assert json.loads(out) == m.dry_run(enabled="--enable-v14" in args)


@pytest.mark.parametrize("activation", [None, "env", "cli"])
def test_launch_descriptor_cli(monkeypatch, activation):
    from scripts.server import compile_descriptors

    monkeypatch.delenv(m.ENV_FLAG, raising=False)
    if activation == "env":
        monkeypatch.setenv(m.ENV_FLAG, "1")
    args = ["--enable-v14"] if activation == "cli" else []
    raw = b'{ "port": 8074, "argv": ["llama-server", "--cache-ram", "0"], "env": {} }\n'
    out = subprocess.run(
        [sys.executable, compile_descriptors.__file__, *args],
        input=raw,
        capture_output=True,
        check=True,
    ).stdout
    if activation is None:
        assert out == raw
    else:
        assert json.loads(out) == {
            "port": 8074,
            "argv": m.apply_v14(json.loads(raw)["argv"], 8074, enabled=True),
            "env": m.apply_v14_env({}, 8074, enabled=True),
        }


@pytest.mark.parametrize(("enabled", "split"), [(False, None), (True, None), (True, "2,3")])
def test_stack_managed_launch(monkeypatch, tmp_path, enabled, split):
    from scripts.server import orchestrator_stack as stack
    from src.registry import kernel_paths

    monkeypatch.delenv(m.ENV_FLAG, raising=False)
    monkeypatch.delenv(m.DS41F_GPU_MOE_SPLIT_ENV, raising=False)
    if enabled:
        monkeypatch.setenv(m.ENV_FLAG, "1")
    gpu_binary = tmp_path / "gpu" / "llama-server"
    if split:
        monkeypatch.setenv(m.DS41F_GPU_MOE_SPLIT_ENV, split)
        monkeypatch.setattr(kernel_paths, "PRODUCTION_ROOT", tmp_path)
        gpu_binary.parent.mkdir()
        gpu_binary.touch()
    role = SimpleNamespace(
        name="architect_general", model=SimpleNamespace(name="DS41F", full_path="model.gguf")
    )
    base_argv = ["llama-server", "-m", "model.gguf", "--cache-ram", "0"]
    base_env = {
        "HIP_VISIBLE_DEVICES": "-1",
        "OTHER": "value",
        "OMP_PROC_BIND": "close",
        "OMP_WAIT_POLICY": "active",
        "OMP_PLACES": "cores",
    }
    observed = {}

    def fake_popen(argv, *, env, **kwargs):
        observed.update(argv=argv, env=env)
        raise StopAtSpawn

    class StopAtSpawn(Exception):
        pass

    monkeypatch.setattr(stack.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(stack, "validate_serving_shape_capacity", lambda: None)
    monkeypatch.setattr(stack, "enforce_placement", lambda *a, **k: None)
    monkeypatch.setattr(stack, "pre_evict_gib_for_role", lambda *a: 0)
    monkeypatch.setattr(stack, "LOG_DIR", tmp_path)
    monkeypatch.setattr(stack, "_write_llama_marker", lambda *a, **k: None)
    monkeypatch.setattr(stack, "_build_role_command", lambda *a, **k: base_argv.copy())
    monkeypatch.setattr(stack, "_stack_prior_launch", lambda *a: ({}, {}))
    monkeypatch.setattr(stack, "build_launch_env", lambda *a: base_env.copy())
    registry = SimpleNamespace(get_role=lambda name: role)

    with pytest.raises(StopAtSpawn):
        stack.start_server(8074, [role.name], registry, skip_memory_preflight=True)

    prefix = ["numactl", "--cpunodebind=2,3", "--interleave=2,3", "--", "taskset", "-c", "48-95"]
    expected_argv = m.apply_v14(base_argv, 8074, enabled=enabled)
    expected_env = m.apply_v14_env(base_env, 8074, enabled=enabled)
    if enabled:
        assert not {"OMP_PROC_BIND", "OMP_WAIT_POLICY", "OMP_PLACES"} & observed["env"].keys()
    expected_env["HSA_OVERRIDE_CPU_AFFINITY_DEBUG"] = "0"
    if split:
        expected_argv[0] = str(gpu_binary)
        expected_argv += ["--device", "ROCm0,ROCm1", "--verbosity", "4"]
        expected_env["KMP_BLOCKTIME"] = "10"
        expected_env["LD_LIBRARY_PATH"] = ":".join(kernel_paths.backend_ld_library_path("gpu"))
    else:
        expected_argv += ["--device", "none"]
    assert observed == {
        "argv": [*prefix, *expected_argv],
        "env": expected_env,
    }


def test_stack_cli_enables_preset(monkeypatch):
    from scripts.server import orchestrator_stack as stack
    from scripts.server import stack_commands

    monkeypatch.setenv(m.ENV_FLAG, "0")
    monkeypatch.setattr(sys, "argv", ["orchestrator_stack", "swap-gpu1", "release", "--enable-v14"])
    monkeypatch.setattr(stack, "guard_against_running_bench", lambda *a: True)

    def fake_swap(*args):
        assert os.environ[m.ENV_FLAG] == "1"
        return 0

    monkeypatch.setattr(stack_commands, "cmd_swap_gpu1", fake_swap)
    assert stack.main() == 0
    assert os.environ[m.ENV_FLAG] == "0"


def test_managed_8198_dm_lora_pin(monkeypatch, tmp_path):
    from scripts.server import orchestrator_stack as stack

    service = stack.AUX_SERVICES["routing_decider_priority"]._replace(backend=None)
    monkeypatch.setitem(stack._PATHS, "models_dir", tmp_path)
    expected_init = [a.format(models_dir=str(tmp_path)) for a in service.argv]
    assert stack._resolve_aux_launch(service)[0] == expected_init
    profile = "ORCHESTRATOR_DM_LORA_PROFILE"
    monkeypatch.delenv(profile, raising=False)
    assert profile not in stack._build_aux_env(service, [])
    adapter = tmp_path / "lora/KnowLine-4B-Gen5.5-dm-counterfactual-v3-r16-f16.gguf"
    adapter.parent.mkdir()
    adapter.touch()
    base_argv = m._strip(service.argv, ("--lora",))
    service = service._replace(argv=(*base_argv, "--lora=old.gguf"))
    assert stack._resolve_aux_launch(service)[0] == [*base_argv, "--lora", str(adapter)]
    assert stack._resolve_aux_launch(service._replace(port=8197))[0] == list(service.argv)
    assert stack._build_aux_env(service, [])[profile] == "v3"
    assert profile not in stack._build_aux_env(service._replace(port=8197), [])
    v4 = adapter.with_name(adapter.name.replace("-v3-", "-v4-"))
    v4.touch()
    assert stack._resolve_aux_launch(service)[0] == [*base_argv, "--lora", str(v4)]
    assert stack._build_aux_env(service, [])[profile] == "v4"
    monkeypatch.setenv(profile, "v3")
    assert stack._resolve_aux_launch(service)[0] == [*base_argv, "--lora", str(adapter)]
    assert stack._build_aux_env(service, [])[profile] == "v3"
    adapter.unlink()
    with pytest.raises(FileNotFoundError, match="Requested DM-LoRA v3"):
        stack._resolve_aux_launch(service)


def test_permanent_paths_only():
    assert "/tmp/colab_results/" not in SCRIPT.read_text()
    assert m.FRONTDOOR_CDOPD_LORA.startswith("/mnt/raid0/llm/models/lora/")
    assert m.FRONTDOOR_DF2_FT1_W4_DRAFT.startswith("/mnt/raid0/llm/models/gufo-org/")


@pytest.mark.parametrize("port", [8083, 8070, 8072, 8074, 8102, 9000])
@pytest.mark.parametrize("setting", [None, "0", "1"])
def test_gatesight_model_env(port, setting, monkeypatch, tmp_path):
    model = tmp_path / "gatesight.bin"
    model.touch()
    monkeypatch.delenv(m.ENABLE_GATESIGHT_8083_ENV, raising=False)
    monkeypatch.delenv(m.GATESIGHT_8083_MODEL_ENV, raising=False)
    monkeypatch.setattr(m, "SPECIALIST_27B_GATESIGHT_MODEL", str(model))
    if setting is not None:
        monkeypatch.setenv(m.ENABLE_GATESIGHT_8083_ENV, setting)
    env = m.apply_v14_env({"LLAMA_GATESIGHT_MODEL": "inherited"}, port, enabled=True)
    if port == 8083 and setting != "0":
        assert env["LLAMA_GATESIGHT_MODEL"] == str(model)
    else:
        assert "LLAMA_GATESIGHT_MODEL" not in env


@pytest.mark.parametrize(
    "conflict",
    [{}, {"LLAMA_MMAP_EVICT_LAST_USE": "1"}, {"LLAMA_DUMP_POST_ROPE_KQ_DIR": "/dump"}],
)
def test_gatesight_override_and_conflicts(conflict, monkeypatch, tmp_path):
    override = str(tmp_path / "unprobed.bin")
    monkeypatch.setenv(m.GATESIGHT_8083_MODEL_ENV, override)
    env = m.apply_v14_env({**conflict, m.ENABLE_GATESIGHT_8083_ENV: "1"}, 8083, enabled=True)
    assert env.get("LLAMA_GATESIGHT_MODEL") == (None if conflict else override)


def test_8198_mobius_projection():
    a = ["llama-server", "--port", "8198", "-m", "k", "--lora", "l", "-c", "16384", "-b", "2048", "-ub", "2048"]
    r = m.apply_v14(a, 8198, enabled=True)
    assert r == ["llama-server", "--port", "8198", "-m", m.MOBIUS_8198_MODEL, "--lora",
                 m.MOBIUS_8198_LORA, "--alias", "mobius-1-flash", "-c", "4096"]
    assert m.apply_v14(a, 8198, enabled=False) == a
