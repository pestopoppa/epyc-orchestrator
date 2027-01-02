#!/usr/bin/env python3
"""v14 cutover launch preset (default OFF).

Pure argv and environment transformers. Enabled by
ORCHESTRATOR_V14_CUTOVER_PRESET=1 or enabled=True.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path

ENV_FLAG = "ORCHESTRATOR_V14_CUTOVER_PRESET"
DS41F_UNSET_OMP_ENV = ("OMP_PROC_BIND", "OMP_WAIT_POLICY", "OMP_PLACES")
DS41F_GPU_MOE_SPLIT_ENV = "ORCHESTRATOR_V14_DS41F_GPU_MOE_SPLIT"
DS41F_DEFAULT_GPU_MOE_SPLIT = (0, 0)  # Live 2026-12-26 rocm-smi: 1 routed MoE block is ~6.6 GiB; (0,0) keeps all dense/attn+KV on ROCm0+ROCm1 with ~6.9/9.5 GiB free (>=4.5 GiB policy)
DS41F_TEMPLATE = (
    "/mnt/raid0/llm/models/chat-templates/sha256/60aced6fb4e8fe488eb1f2ba2454e6c815e3a58208611d541586f9adc6477e13.jinja"
)
DS41F_CED_TAIL = "2688"
DS41F_CACHE_RAM = "16384"
DS41F_MOE_LAYERS = 40
DS41F_TEMPLATE_SHA256 = "60aced6fb4e8fe488eb1f2ba2454e6c815e3a58208611d541586f9adc6477e13"
DS41F_BATCH_SIZE = "36864"
DS41F_UBATCH_SIZE = "512"
DS41F_CED_TAIL_ENV = "LLAMA_DSV41_CED_TAIL"
PLE_QUANT = "/mnt/raid0/llm/models/AtomicChat/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
FRONTDOOR_CDOPD_LORA = "/mnt/raid0/llm/models/lora/cdopd-qwen4-w5-pure-e23-r32-seed44-f16.gguf"
FRONTDOOR_DF2_FT1_W4_DRAFT = (
    "/mnt/raid0/llm/models/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/df2-ft1-w4-scaleup-H-Q8_0.gguf"
)
SPECIALIST_27B_MODEL = (
    "/mnt/raid0/llm/models/bartowski/orcarouter_Qwen3.8-27B-Uncensored-GGUF/"
    "orcarouter_Qwen3.8-27B-Uncensored-Q8_0.gguf"
)
MOBIUS_8198_MODEL = "/mnt/raid0/llm/models/mobius_1_flash/gguf/mobius-1-flash-BF16.gguf"
MOBIUS_8198_LORA = "/mnt/raid0/llm/models/mobius_1_flash/gguf/mobius-1-flash-dm-v5-lora-f16.gguf"
SPECIALIST_27B_DRAFT = "/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf"
SPECIALIST_27B_STOPHARM_PROBE = (
    "/mnt/raid0/llm/artifacts/stopharm_predictor_27b_v1/stopharm_predictor.safetensors"
)
SPECIALIST_27B_STOPHARM_MANIFEST = (
    "/mnt/raid0/llm/artifacts/stopharm_predictor_27b_v1/stopharm_threshold_manifest.json"
)
SPECIALIST_27B_STOPHARM_ALPHA = "0.02"
SPECIALIST_27B_STOPHARM_MODE = "off"
SPECIALIST_27B_GATESIGHT_MODEL = (
    "/mnt/raid0/llm/models/adapters/gatesight_qwen38_27b/gatesight_qwen38_27b.bin"
)
ENABLE_GATESIGHT_8083_ENV = "ORCHESTRATOR_V14_ENABLE_GATESIGHT_8083"
GATESIGHT_8083_MODEL_ENV = "ORCHESTRATOR_V14_GATESIGHT_8083_MODEL"
DRAFT_MODEL_FLAGS = ("-md", "--model-draft", "--spec-draft-model")
_TENSOR_OVERRIDE_FLAGS = ("-ot", "--override-tensor")
_EXPERT_TENSOR_PATTERN = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps"
_DS41F_CPU_OVERRIDE_PATTERN = re.compile(
    re.escape(r"^blk\.(") + r"[0-9|]+" + re.escape(")" + _EXPERT_TENSOR_PATTERN + "=CPU")
)
OPT_IN_HELD_OFF_ENVS = {
    "LLAMA_DFLASH_COMPACT_VOCAB": "awaiting vocab-map ingestion",
    "LLAMA_MOER_EXTRACT": "awaiting router ingestion",
    "LLAMA_DFLASH_NP4_NMAX": "do NOT set on dense :8083 Qwen3.8-27B — DFlash2 dense guard",
}
PORT_KERNEL_ENV = {
    8070: {
        "GGML_CUDA_AK_TF2_G7": "1",
        "GGML_HIP_TOPK_SELF_SAMPLE": "1",
        "LLAMA_GDN_KVBUFFER": "1",
        "LLAMA_SHARE_COMPUTE_BUFFERS": "1",
    },
    # Qwen3.8-27B reports qwen35 in GGUF. The GDN KVBuffer implementation
    # is CPU-only, and llama-memory-recurrent.cpp requires an empty device
    # list and F32 state. The requested 8070 setting is inert on MI210 too.
    8083: {
        "GGML_HIP_TOPK_SELF_SAMPLE": "1",
        "LLAMA_SHARE_COMPUTE_BUFFERS": "1",
    },
    8072: {},  # CPU/MTP lane. The registry marks HIP top-k and TF2 G7 MI210-only.
    8074: {
        DS41F_CED_TAIL_ENV: DS41F_CED_TAIL,
        "GGML_CUDA_NO_PINNED": "1",
        "LLAMA_SHARE_COMPUTE_BUFFERS": "1",
        "LLAMA_SNAPSLOT_CKPT": "1",
        "GGML_IQK_MXFP4": "1",
        "GGML_IQK_MXFP4_ZMM": "1",
        "GGML_IQK_MXFP4_FUSE_UPGATE": "1",
    },
    8102: {"HIP_VISIBLE_DEVICES": "1", "LLAMA_SNAPSLOT_CKPT": "1"},
}
PROVENANCE = {
    "KS-G0": "EIR@ad46ec4bf",
    "DS41-CED.2": "EIR@683964e86 (LLAMA_DSV41_CED_TAIL=2688 -b 36864 -ub 512, bit-exact +50.6% prefill)",
    "DS41F-CACHE-HYDRATION": "EIR@520ffdbe4 (--cache-ram 16384, 1,166x warm hydration)",
    "V14-KERNEL-ENV": (
        "v14.1@3c53936fc (ggml-lever-registry.def and llama-gdn-kvbuffer.cpp). "
        "Qwen3.8-27B GGUF is qwen35, an accepted GDN architecture, but "
        "llama-memory-recurrent.cpp requires CPU-only placement and F32 state. "
        "KVBuffer is omitted on :8083 and the requested :8070 setting is inert on MI210. "
        ":8072 is CPU/MTP and receives no MI210 levers."
    ),
    "V14-HELD-OFF": OPT_IN_HELD_OFF_ENVS,
    "KVU-16g": "EIR@3dbeac926 (--prefill-budget-target-ms 150, 18x better p95 ITL, bit-exact)",
    "KPF-64": "EIR@7dbd3a3c5 (LLAMA_SNAPSLOT_CKPT=1, +10.27% prefill, 96/96 exact)",
    "FRONTDOOR-CDOPD-LORA": (
        "Promoted live Dec 21 (726020297): -73.5% tokens, -44% wall time, 113.96 t/s at B=4"
    ),
    "FRONTDOOR-DF2-FT1-W4": (
        "EIR@d980deb0f (DF2-FT1 W4_n7, GO_MI210_ONLY, 188.85 vs 167.92 t/s, +12.5%)"
    ),
    "QWEN4-PLE": "EIR@6703c3028 (-10.68 GiB VRAM, -34.54% KLD)",
    "Q38FN-MTP-DEPTH": "spec-draft-n-max 3 (+6.28% warm / +13.34% ABBA, Q38FN-MTP-DEPTH-SAMPLED-RECHECK-1)",
    "SPECIALIST-SHOWDOWN-4WAY": (
        "EIR@7f1aba0ca (Qwen3.8-27B-Q8_0 + DFlash2-Q8_0, "
        "30.5 GiB, 107/118, 0.8028 SSU-F16, 12/12 @ 128 t/s)"
    ),
}
PORT_ROLES = {
    8074: "architect_general",
    8070: "frontdoor",
    8072: "q38fn_specialist",
    8083: "coder_escalation",  # Shared with architect_critic.
    8102: "worker_fast",
}


class V14CutoverError(ValueError):
    pass


def _env_enabled() -> bool:
    return os.environ.get(ENV_FLAG, "") == "1"


def ds41f_gpu_moe_split_from_env(
    port: int, *, enabled: bool | None = None, env: Mapping[str, str] | None = None
) -> tuple[int, int] | None:
    if enabled is None:
        enabled = _env_enabled()
    if not enabled or port != 8074:
        return None
    raw = (env or {}).get(DS41F_GPU_MOE_SPLIT_ENV, os.environ.get(DS41F_GPU_MOE_SPLIT_ENV, ""))
    if not raw.strip():
        return None
    try:
        n0, n1 = map(int, raw.split(","))
    except ValueError as exc:
        raise V14CutoverError(
            f"{DS41F_GPU_MOE_SPLIT_ENV} must be two comma-separated integers"
        ) from exc
    _validate_ds41f_gpu_moe_split(n0, n1)
    return n0, n1


def _validate_ds41f_gpu_moe_split(n0: int, n1: int) -> None:
    if (
        type(n0) is not int
        or type(n1) is not int
        or min(n0, n1) < 0
        or not 0 <= n0 + n1 <= DS41F_MOE_LAYERS
    ):
        raise V14CutoverError(
            f"{DS41F_GPU_MOE_SPLIT_ENV}: gpu_moe_split must have nonnegative integer counts "
            f"totaling 0 to {DS41F_MOE_LAYERS}"
        )


def build_ds41f_multi_gpu_ot_args(n0: int, n1: int) -> list[str]:
    """Pin expert blocks and Engram using the single Stage-3 tensor override."""
    _validate_ds41f_gpu_moe_split(n0, n1)
    overrides = [r"per_layer_token_embd\.weight=CPU"]
    for start, stop, device in (
        (0, n0, "ROCm0"),
        (n0, n0 + n1, "ROCm1"),
        (n0 + n1, DS41F_MOE_LAYERS, "CPU"),
    ):
        if start < stop:
            blocks = "|".join(map(str, range(start, stop)))
            overrides.append(rf"blk\.({blocks})\.ffn_.*_exps\.weight={device}")
    return ["-ot", ",".join(overrides)]


def _strip_ds41f_tensor_overrides(argv: list[str]) -> list[str]:
    out = []
    args = iter(argv)
    for arg in args:
        name, eq, value = arg.partition("=")
        if name not in _TENSOR_OVERRIDE_FLAGS:
            out.append(arg)
            continue
        if not eq:
            value = next(args, "")
        remaining = [
            item
            for item in value.split(",")
            if "per_layer_token_embd" not in item and not ("ffn_" in item and "exps" in item)
        ]
        if remaining:
            value = ",".join(remaining)
            out.extend([f"{name}={value}"] if eq else [name, value])
    return out


def _strip(argv, flags, pair_value=None, *, value_pattern=None):
    """Remove flag/value pairs, optionally filtering the value by prefix or pattern."""
    out, i = [], 0
    while i < len(argv):
        a = argv[i]
        name, eq, val = a.partition("=")
        if name in flags:
            v = val if eq else (argv[i + 1] if i + 1 < len(argv) else None)
            if (pair_value is None or (v or "").startswith(pair_value)) and (
                value_pattern is None or value_pattern.fullmatch(v or "")
            ):
                i += 1 if eq else 2
                continue
        out.append(a)
        i += 1
    return out


def apply_v14(
    argv,
    port,
    *,
    enabled=None,
    verify_paths=False,
    template_path=DS41F_TEMPLATE,
    ple_path=PLE_QUANT,
    gpu_moe_layers: int | None = None,
    gpu_moe_split: tuple[int, int] | None = None,
    ds41f_draft_path: str | None = None,
):
    """Return new argv; unchanged copy when disabled or port not covered."""
    out = list(argv)
    if enabled is None:
        enabled = _env_enabled()
    if enabled and port == 8198:
        # Mirror orchestrator_stack._resolve_aux_launch mobius branch (no -b/-ub: n_ubatch=n_ctx=4096).
        out = _strip(
            out,
            ("-m", "--model", "--lora", "--lora-scaled", "--alias", "-c", "--ctx-size",
             "--ctx-checkpoints", "--checkpoint-min-step", "-b", "--batch-size", "-ub", "--ubatch-size"),
        )
        return out + ["-m", MOBIUS_8198_MODEL, "--lora", MOBIUS_8198_LORA,
                      "--alias", "mobius-1-flash", "-c", "4096"]
    if not enabled or port not in PORT_ROLES:
        return out
    if port == 8074:
        if verify_paths and (not template_path or not Path(template_path).is_file()):
            raise V14CutoverError(f"chat template missing: {template_path!r}")
        out = [arg for arg in out if arg not in ("--metrics", "--mmap", "--no-mmap")]
        out = _strip(out, ("--cache-ram", "--ctx-checkpoints", "--chat-template-file"))
        out = _strip(out, ("-b", "--batch-size", "-ub", "--ubatch-size"))
        out += [
            "-b",
            DS41F_BATCH_SIZE,
            "-ub",
            DS41F_UBATCH_SIZE,
            "--cache-ram",
            DS41F_CACHE_RAM,
            "--ctx-checkpoints",
            "8",
            "--chat-template-file",
            str(template_path),
            "--metrics",
            "--no-mmap",
        ]
        if gpu_moe_split is None and gpu_moe_layers is None:
            gpu_moe_split = ds41f_gpu_moe_split_from_env(port, enabled=enabled)
        if gpu_moe_split is not None:
            out = _strip(
                out,
                (
                    "-ngl",
                    "--gpu-layers",
                    "--n-gpu-layers",
                    "-ncmoe",
                    "--n-cpu-moe",
                    "-sm",
                    "--split-mode",
                    "-ts",
                    "--tensor-split",
                    "-dev",
                    "--device",
                ),
            )
            out = [arg for arg in out if arg.partition("=")[0] not in ("-cmoe", "--cpu-moe")]
            out = _strip_ds41f_tensor_overrides(out)
            out += [
                "-sm",
                "layer",
                "-ts",
                "0.45,0.55",
                "-ngl",
                "99",
                *build_ds41f_multi_gpu_ot_args(*gpu_moe_split),
            ]
        elif gpu_moe_layers is not None:
            if type(gpu_moe_layers) is not int or not 0 <= gpu_moe_layers <= DS41F_MOE_LAYERS:
                raise V14CutoverError(
                    f"gpu_moe_layers must be an integer in [0, {DS41F_MOE_LAYERS}]"
                )
            out = _strip(out, ("-ngl", "--gpu-layers", "--n-gpu-layers", "-ncmoe", "--n-cpu-moe"))
            out = [arg for arg in out if arg not in ("-cmoe", "--cpu-moe")]
            out = _strip(out, _TENSOR_OVERRIDE_FLAGS, value_pattern=_DS41F_CPU_OVERRIDE_PATTERN)
            # The audited loader counts the output layer in -ngl. Keep the
            # earlier blocks' experts on CPU and use the caller's GPU device.
            out += ["-ngl", str(gpu_moe_layers + 1 if gpu_moe_layers else 0)]
            cpu_blocks = "|".join(map(str, range(DS41F_MOE_LAYERS - gpu_moe_layers)))
            if cpu_blocks:
                cpu_override = rf"^blk\.({cpu_blocks}){_EXPERT_TENSOR_PATTERN}=CPU"
                # Put this override first because the loader uses the first match.
                index = next(
                    (
                        i
                        for i, arg in enumerate(out)
                        if arg.partition("=")[0] in _TENSOR_OVERRIDE_FLAGS
                    ),
                    len(out),
                )
                out[index:index] = ["-ot", cpu_override]
        if ds41f_draft_path is not None:
            # LLAMA_SNAPSLOT_CKPT is for non-DFlash2 ports. Omit it from
            # the launch environment when using this optional DFlash2 draft.
            if not ds41f_draft_path or (verify_paths and not Path(ds41f_draft_path).is_file()):
                raise V14CutoverError(f"DS41F drafter missing/empty: {ds41f_draft_path!r}")
            out = _strip(out, (*DRAFT_MODEL_FLAGS, "--spec-type"))
            out += ["-md", str(ds41f_draft_path), "--spec-type", "draft-dflash"]
    elif port == 8070:
        out = _strip(out, ("--reasoning",), value_pattern=re.compile("off"))
        quant_token = isinstance(ple_path, str) and re.fullmatch(
            r"(?:I?Q[0-9]+(?:_[A-Z0-9]+)+|BF16|F16|F32)", ple_path, re.IGNORECASE
        )
        if not ple_path or (verify_paths and not quant_token and not Path(ple_path).is_file()):
            raise V14CutoverError(f"--ple GGUF missing/empty: {ple_path!r}")
        if verify_paths:
            for label, path in (
                ("frontdoor CDOPD LoRA", FRONTDOOR_CDOPD_LORA),
                ("frontdoor DF2-FT1 W4 draft", FRONTDOOR_DF2_FT1_W4_DRAFT),
            ):
                if not Path(path).is_file():
                    raise V14CutoverError(f"{label} missing: {path!r}")
        out = [arg for arg in out if arg.partition("=")[0] != "--lora-init-without-apply"]
        out = _strip(
            out,
            (
                "--ple",
                "--lora",
                *DRAFT_MODEL_FLAGS,
                "--spec-type",
                "--spec-draft-n-max",
                "--draft-max",
            ),
        )
        out = _strip(out, ("-ot", "--override-tensor"), "per_layer_token_embd=")
        out += [
            "-ot",
            "per_layer_token_embd=CPU",
            "--ple",
            str(ple_path),
            "--lora",
            FRONTDOOR_CDOPD_LORA,
            "--lora-init-without-apply",
            "-md",
            FRONTDOOR_DF2_FT1_W4_DRAFT,
            "--spec-type",
            "draft-dflash",
            "--spec-draft-n-max",
            "7",
        ]
    elif port == 8072:
        out = _strip(out, ("--draft-max", "--spec-draft-n-max"))
        out += ["--spec-draft-n-max", "3"]
    elif port == 8083:
        if verify_paths:
            if not Path(SPECIALIST_27B_MODEL).is_file():
                raise V14CutoverError(f"specialist model missing: {SPECIALIST_27B_MODEL!r}")
            if not Path(SPECIALIST_27B_DRAFT).is_file():
                raise V14CutoverError(f"specialist draft missing: {SPECIALIST_27B_DRAFT!r}")
            if not Path(SPECIALIST_27B_STOPHARM_PROBE).is_file():
                raise V14CutoverError(
                    f"specialist stopharm probe missing: {SPECIALIST_27B_STOPHARM_PROBE!r}"
                )
            if not Path(SPECIALIST_27B_STOPHARM_MANIFEST).is_file():
                raise V14CutoverError(
                    f"specialist stopharm manifest missing: {SPECIALIST_27B_STOPHARM_MANIFEST!r}"
                )
        out = _strip(
            out,
            (
                "-m",
                "--model",
                *DRAFT_MODEL_FLAGS,
                "--spec-type",
                "--spec-draft-n-max",
                "--draft-max",
                "--cache-ram",
                "--stopharm-probe",
                "--stopharm-manifest",
                "--stopharm-alpha",
                "--stopharm-mode",
            ),
        )
        out += [
            "-m",
            SPECIALIST_27B_MODEL,
            "-md",
            SPECIALIST_27B_DRAFT,
            "--spec-type",
            "draft-dflash",
            "--spec-draft-n-max",
            "7",
            "--cache-ram",
            "0",
            "--stopharm-probe",
            SPECIALIST_27B_STOPHARM_PROBE,
            "--stopharm-manifest",
            SPECIALIST_27B_STOPHARM_MANIFEST,
            "--stopharm-alpha",
            SPECIALIST_27B_STOPHARM_ALPHA,
            "--stopharm-mode",
            SPECIALIST_27B_STOPHARM_MODE,
        ]
    elif port == 8102:
        out = _strip(out, ("--device", "-dev"))
        out += ["--device", "ROCm0"]
    if port == 8074:
        out = _strip(out, ("--prefill-budget-target-ms", "-tb", "--threads-batch", "--threads-http"))
        out += ["-tb", "48", "--threads-http", "8"]
    elif port in (8070, 8083):
        # server-context.cpp divides total mixed-iteration time (decode + DFlash2, ~165 ms) by
        # prompt_tokens, so any ms budget collapses prefill to the 64-tok floor; never pass it.
        out = _strip(out, ("--prefill-budget-target-ms",))
    return out


def apply_v14_env(
    env: Mapping[str, str],
    port: int,
    *,
    enabled: bool | None = None,
    gpu_moe_split: tuple[int, int] | None = None,
) -> dict[str, str]:
    """Return a copy with the opted-in port's v14 kernel environment."""
    out = dict(env)
    out.pop("LLAMA_GATESIGHT_MODEL", None)
    if enabled is None:
        enabled = _env_enabled()
    if enabled and port in PORT_KERNEL_ENV:
        for key in OPT_IN_HELD_OFF_ENVS:
            out.pop(key, None)
        out.update(PORT_KERNEL_ENV[port])
        # v14.2.1@afb3717a1 HIP-graph-safe capture PASS: DFlash2 with GateSight
        # reached 106.91 t/s, 512/512 bit-exact, and +26.3% @ 32k.
        if (
            port == 8083
            and env.get(ENABLE_GATESIGHT_8083_ENV, os.environ.get(ENABLE_GATESIGHT_8083_ENV, "1"))
            == "1"
            and out.get("LLAMA_MMAP_EVICT_LAST_USE") != "1"
            and "LLAMA_DUMP_POST_ROPE_KQ_DIR" not in out
        ):
            override = env.get(GATESIGHT_8083_MODEL_ENV, os.environ.get(GATESIGHT_8083_MODEL_ENV))
            path = override or SPECIALIST_27B_GATESIGHT_MODEL
            if override or Path(path).is_file():
                out["LLAMA_GATESIGHT_MODEL"] = path
        if port == 8074:
            for key in DS41F_UNSET_OMP_ENV:
                out.pop(key, None)
            if gpu_moe_split is None:
                gpu_moe_split = ds41f_gpu_moe_split_from_env(port, enabled=enabled, env=env)
            if gpu_moe_split is not None:
                _validate_ds41f_gpu_moe_split(*gpu_moe_split)
                out.update(
                    HIP_VISIBLE_DEVICES="0,1",
                    GGML_IQK="1",
                    GGML_IQK_MXFP4="1",
                    GGML_IQK_MXFP4_NY1_ROWS="1",
                    GGML_IQK_MXFP4_FUSE_UPGATE="1",
                    LLAMA_DSV41_ZERO_CONCAT="1",
                )
    return out


def dry_run(sample=None, *, enabled=True):
    sample = sample or {
        8102: ["llama-server", "--port", "8102"],
        8074: ["llama-server", "--port", "8074", "--cache-ram", "0", "--ctx-checkpoints", "4"],
        8070: ["llama-server", "--port", "8070", "-ot", "per_layer_token_embd=GPU"],
        8072: ["llama-server", "--port", "8072", "--spec-draft-n-max", "5"],
        8083: [
            "llama-server",
            "--port",
            "8083",
            "-m",
            "/mnt/raid0/llm/models/exl3-gguf/Qwen3.8-Flash-Next-EXL3-3.05bpw/model-00001-of-00002.gguf",
            "-md",
            "/mnt/raid0/llm/models/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf",
            "--spec-type",
            "draft-dflash",
            "--spec-draft-n-max",
            "7",
        ],
    }
    ports = {}
    for port, before in sample.items():
        env_before = {}
        rollback_vars = " ".join((ENV_FLAG, *PORT_KERNEL_ENV[port]))
        ports[str(port)] = {
            "role": PORT_ROLES[port],
            "before": before,
            "after": apply_v14(before, port, enabled=enabled),
            "env_before": env_before,
            "env_after": apply_v14_env(env_before, port, enabled=enabled),
            "rollback": f"unset {rollback_vars}; relaunch :{port} with the 'before' argv",
        }
    return {"enabled_default": False, "enabled": enabled, "provenance": PROVENANCE, "ports": ports}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run-json", action="store_true")
    p.add_argument("--enable-v14", action="store_true")
    args = p.parse_args(argv)
    enabled = args.enable_v14 or _env_enabled()
    if args.dry_run_json or enabled:
        print(json.dumps(dry_run(enabled=enabled), indent=2))
        return 0
    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
