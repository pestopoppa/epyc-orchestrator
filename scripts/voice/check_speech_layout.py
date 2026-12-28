#!/usr/bin/env python3
"""Check the speech aux services' declared CPU layout against scripts/voice/speech_layouts.yaml.

Check CPU STT and TTS against the measured layouts. GPU STT is exempt from the
whisper.cpp CPU checks. An explicit CPU STT rollback must have a measured solo layout.
Read-only: parses the launch manifest, starts nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
LAYOUTS = REPO / "scripts" / "voice" / "speech_layouts.yaml"
MANIFEST = REPO / "orchestration" / "launch_manifest.yaml"


def _threads(entry: dict, name: str) -> int | None:
    argv = [str(t) for t in entry.get("argv", [])]
    if name == "whisper":
        return int(argv[argv.index("-t") + 1]) if "-t" in argv else None
    if "--threads" in argv:
        return int(argv[argv.index("--threads") + 1])
    flag = entry.get("tts_thread_flag")
    if isinstance(flag, dict):
        return flag.get("threads")
    nprocs = (entry.get("env") or {}).get("SHIM_NPROCS")
    return int(nprocs) // 2 if nprocs else None  # qwentts uses hardware_concurrency()/2


def declared_layouts(manifest: Path = MANIFEST) -> dict[str, dict]:
    services = {s["name"]: s for s in yaml.safe_load(manifest.read_text())["aux_services"]}
    out = {}
    for name in ("whisper", "tts"):
        entry = services.get(name) or {}
        if name == "whisper":
            rollback = entry.get("rollback_spec")
            if rollback:
                out["whisper_rollback"] = {
                    "threads": _threads(rollback, name),
                    "cpuset": str(rollback.get("cpuset", "")),
                }
            if str((entry.get("env") or {}).get("HIP_VISIBLE_DEVICES", "-1")) != "-1":
                continue
        if entry.get("cpuset"):
            out[name] = {"threads": _threads(entry, name), "cpuset": str(entry["cpuset"])}
    return out


def check(manifest: Path = MANIFEST, layouts: Path = LAYOUTS) -> list[str]:
    table = yaml.safe_load(layouts.read_text())
    decl = declared_layouts(manifest)
    problems: list[str] = []
    stt, tts = decl.get("whisper"), decl.get("tts")
    rollback = decl.get("whisper_rollback")
    if rollback:
        if rollback in table.get("stt_known_bad", []):
            problems.append(f"whisper rollback {rollback} is a KNOWN-BAD layout (encode hangs)")
        elif rollback not in table.get("stt_solo_ok", []):
            problems.append(f"whisper rollback {rollback} is not a measured stt_solo_ok layout")
    if stt and stt in table.get("stt_known_bad", []):
        problems.append(f"whisper {stt} is a KNOWN-BAD layout (encode hangs)")
    if stt and tts:
        if not any(p["stt"] == stt and p["tts"] == tts for p in table.get("concurrent_ok", [])):
            problems.append(f"whisper {stt} + tts {tts} is not a measured concurrent_ok pair")
    elif stt:
        if stt not in table.get("stt_solo_ok", []):
            problems.append(f"whisper {stt} is not a measured stt_solo_ok layout")
    elif tts:
        if not any(p["tts"] == tts for p in table.get("concurrent_ok", [])):
            problems.append(f"tts {tts} has no measured layout")
    return problems


if __name__ == "__main__":
    issues = check()
    for issue in issues:
        print(f"REFUSING: {issue}", file=sys.stderr)
    print("speech layout OK" if not issues else "speech layout NOT measured-safe")
    sys.exit(1 if issues else 0)
