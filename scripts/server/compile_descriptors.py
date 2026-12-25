#!/usr/bin/env python3
"""Compile a JSON launch descriptor with port, argv and env fields."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.server.v14_cutover_flags import ENV_FLAG, apply_v14, apply_v14_env


def compile_launch_descriptor(
    descriptor: dict,
    *,
    enabled: bool | None = None,
    gpu_moe_layers: int | None = None,
    ds41f_draft_path: str | None = None,
) -> dict:
    """Apply the preset to a launch description without spawning a server."""
    port = descriptor["port"]
    return {
        **descriptor,
        "argv": apply_v14(
            descriptor["argv"],
            port,
            enabled=enabled,
            gpu_moe_layers=gpu_moe_layers,
            ds41f_draft_path=ds41f_draft_path,
        ),
        "env": apply_v14_env(descriptor["env"], port, enabled=enabled),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "descriptor",
        type=argparse.FileType("rb"),
        nargs="?",
        default=None,
        help="JSON descriptor file (default: stdin)",
    )
    parser.add_argument("--enable-v14", action="store_true", help=f"Equivalent to {ENV_FLAG}=1")
    parser.add_argument(
        "--gpu-moe-layers", type=int, help="DS41F offload on a GPU-capable launcher"
    )
    parser.add_argument("--ds41f-draft-path", help="Optional DS41F DFlash drafter GGUF")
    args = parser.parse_args(argv)
    if args.descriptor is None:
        raw = sys.stdin.buffer.read()
    else:
        with args.descriptor:
            raw = args.descriptor.read()
    try:
        descriptor = json.loads(raw)
        compiled = compile_launch_descriptor(
            descriptor,
            enabled=args.enable_v14 or os.environ.get(ENV_FLAG) == "1",
            gpu_moe_layers=args.gpu_moe_layers,
            ds41f_draft_path=args.ds41f_draft_path,
        )
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(f"invalid launch descriptor: {exc}")
    sys.stdout.buffer.write(
        raw if compiled == descriptor else (json.dumps(compiled, indent=2) + "\n").encode()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
