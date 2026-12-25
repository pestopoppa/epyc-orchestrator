#!/usr/bin/env python3
"""v14 cutover launch-flag readiness helper (default OFF, never wired in).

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
DS41F_TEMPLATE = (
    "/mnt/raid0/llm/tmp/autopilot-e23-runtime/orchestration/templates/ds41f_1214_candidate_v2.jinja"
)
DS41F_CED_TAIL = "2688"
DS41F_BATCH_SIZE = "36864"
DS41F_UBATCH_SIZE = "512"
DS41F_CED_TAIL_ENV = "LLAMA_DSV41_CED_TAIL"
PLE_QUANT = "Q8_0"
SPECIALIST_27B_MODEL = "/mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf"
SPECIALIST_27B_DRAFT = "/mnt/raid0/llm/models/Qwen3.8-27B-DFlash2-Q8_0.gguf"
PROVENANCE = {
    "KS-G0": "EIR@ad46ec4bf",
    "DS41-CED.2": "EIR@683964e86 (LLAMA_DSV41_CED_TAIL=2688 -b 36864 -ub 512, bit-exact +50.6% prefill)",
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
}


class V14CutoverError(ValueError):
    pass


def _env_enabled() -> bool:
    return os.environ.get(ENV_FLAG, "") == "1"


def _strip(argv, flags, pair_value=None):
    """Remove `flag value` pairs (and flag=value) for flags; optionally only when value matches."""
    out, i = [], 0
    while i < len(argv):
        a = argv[i]
        name, eq, val = a.partition("=")
        if name in flags:
            v = val if eq else (argv[i + 1] if i + 1 < len(argv) else None)
            if pair_value is None or (v or "").startswith(pair_value):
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
):
    """Return new argv; unchanged copy when disabled or port not covered."""
    out = list(argv)
    if enabled is None:
        enabled = _env_enabled()
    if not enabled or port not in PORT_ROLES:
        return out
    if port == 8074:
        if verify_paths and (not template_path or not Path(template_path).is_file()):
            raise V14CutoverError(f"chat template missing: {template_path!r}")
        out = _strip(out, ("--cache-ram", "--ctx-checkpoints", "--chat-template-file"))
        out = _strip(out, ("-b", "--batch-size", "-ub", "--ubatch-size"))
        out += [
            "-b",
            DS41F_BATCH_SIZE,
            "-ub",
            DS41F_UBATCH_SIZE,
            "--cache-ram",
            "8192",
            "--ctx-checkpoints",
            "8",
            "--chat-template-file",
            str(template_path),
        ]
    elif port == 8070:
        quant_token = isinstance(ple_path, str) and re.fullmatch(
            r"(?:I?Q[0-9]+(?:_[A-Z0-9]+)+|BF16|F16|F32)", ple_path, re.IGNORECASE
        )
        if not ple_path or (verify_paths and not quant_token and not Path(ple_path).is_file()):
            raise V14CutoverError(f"--ple GGUF missing/empty: {ple_path!r}")
        out = _strip(out, ("--ple",))
        out = _strip(out, ("-ot", "--override-tensor"), "per_layer_token_embd=")
        out += ["-ot", "per_layer_token_embd=CPU", "--ple", str(ple_path)]
    elif port == 8072:
        out = _strip(out, ("--draft-max", "--spec-draft-n-max"))
        out += ["--spec-draft-n-max", "3"]
    else:  # 8083
        if verify_paths:
            if not Path(SPECIALIST_27B_MODEL).is_file():
                raise V14CutoverError(f"specialist model missing: {SPECIALIST_27B_MODEL!r}")
            if not Path(SPECIALIST_27B_DRAFT).is_file():
                raise V14CutoverError(f"specialist draft missing: {SPECIALIST_27B_DRAFT!r}")
        out = _strip(
            out,
            (
                "-m",
                "--model",
                "-md",
                "--model-draft",
                "--spec-type",
                "--spec-draft-n-max",
                "--draft-max",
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
        ]
    return out


def apply_v14_env(
    env: Mapping[str, str], port: int, *, enabled: bool | None = None
) -> dict[str, str]:
    """Return a copy with the staged environment override for port 8074."""
    out = dict(env)
    if enabled is None:
        enabled = _env_enabled()
    if enabled and port == 8074:
        out[DS41F_CED_TAIL_ENV] = DS41F_CED_TAIL
    return out


def dry_run(sample=None):
    sample = sample or {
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
        rollback_vars = f"{ENV_FLAG} {DS41F_CED_TAIL_ENV}" if port == 8074 else ENV_FLAG
        ports[str(port)] = {
            "role": PORT_ROLES[port],
            "before": before,
            "after": apply_v14(before, port, enabled=True),
            "env_before": env_before,
            "env_after": apply_v14_env(env_before, port, enabled=True),
            "rollback": f"unset {rollback_vars}; relaunch :{port} with the 'before' argv",
        }
    return {"enabled_default": False, "provenance": PROVENANCE, "ports": ports}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run-json", action="store_true")
    p.add_argument("--enable-v14", action="store_true")
    args = p.parse_args(argv)
    if args.dry_run_json:
        print(json.dumps(dry_run(), indent=2))
        return 0
    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
