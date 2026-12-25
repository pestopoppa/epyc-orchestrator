#!/usr/bin/env python3
"""v14 cutover launch-flag readiness helper (default OFF, never wired in).

Pure argv transformer. Enabled only by ORCHESTRATOR_V14_CUTOVER_PRESET=1,
--enable-v14, or enabled=True. Disabled => returns a plain list copy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ENV_FLAG = "ORCHESTRATOR_V14_CUTOVER_PRESET"
DS41F_TEMPLATE = '/mnt/raid0/llm/tmp/autopilot-e23-runtime/orchestration/templates/ds41f_1214_candidate_v2.jinja'
PLE_GGUF = '/mnt/raid0/llm/models/AtomicChat/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf'
PROVENANCE = {
    "KS-G0": "EIR@ad46ec4bf",
    "QWEN4-PLE": "EIR@6703c3028",
    "Q38FN-MTP-DEPTH": "spec-draft-n-max 3 (Q38FN-MTP-DEPTH-SAMPLED-RECHECK-1)",
}
PORT_ROLES = {8074: "architect_general", 8070: "frontdoor", 8072: "q38fn_specialist"}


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


def apply_v14(argv, port, *, enabled=None, verify_paths=False,
              template_path=DS41F_TEMPLATE, ple_path=PLE_GGUF):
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
        out += ["--cache-ram", "8192", "--ctx-checkpoints", "8",
                "--chat-template-file", str(template_path)]
    elif port == 8070:
        if not ple_path or (verify_paths and not Path(ple_path).is_file()):
            raise V14CutoverError(f"--ple GGUF missing/empty: {ple_path!r}")
        out = _strip(out, ("--ple",))
        out = _strip(out, ("-ot", "--override-tensor"), "per_layer_token_embd=")
        out += ["-ot", "per_layer_token_embd=CPU", "--ple", str(ple_path)]
    else:  # 8072
        out = _strip(out, ("--draft-max", "--spec-draft-n-max"))
        out += ["--spec-draft-n-max", "3"]
    return out


def dry_run(sample=None):
    sample = sample or {
        8074: ["llama-server", "--port", "8074", "--cache-ram", "0", "--ctx-checkpoints", "4"],
        8070: ["llama-server", "--port", "8070", "-ot", "per_layer_token_embd=GPU"],
        8072: ["llama-server", "--port", "8072", "--spec-draft-n-max", "5"],
    }
    ports = {}
    for port, before in sample.items():
        ports[str(port)] = {
            "role": PORT_ROLES[port], "before": before,
            "after": apply_v14(before, port, enabled=True),
            "rollback": f"unset {ENV_FLAG}; relaunch :{port} with the 'before' argv",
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
