#!/usr/bin/env python3
"""Compare local llama-server argv and API feature flags with tracked origin/main."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

import yaml

ROOT = Path(__file__).resolve().parents[2]
FLAG_ALIASES = {
    "--port": "--port",
    "-m": "-m",
    "--model": "-m",
    "-md": "-md",
    "--model-draft": "-md",
    "--spec-draft-model": "-md",
    "--draft": "-md",
    "--lora": "--lora",
    "--lora-scaled": "--lora",
    "--cache-ram": "--cache-ram",
    "--prefill-budget-target-ms": "--prefill-budget-target-ms",
    "-tb": "-tb",
    "--threads-batch": "-tb",
    "--threads-http": "--threads-http",
}
WATCHED = ("-m", "-md", "--lora", "--cache-ram", "--prefill-budget-target-ms")
ProcessProvider = Callable[[], Mapping[int, Sequence[str]]]
ConfigProvider = Callable[[str], Mapping | None]
BaselineProvider = Callable[[Path, bool], tuple[dict[int, list[str]], dict[str, bool]]]


def launch_options(argv: Sequence[str]) -> dict[str, str | list[str]]:
    """Preserve duplicate options and accept alternate spellings and equals syntax."""
    values: dict[str, list[str]] = {}
    index = 1
    while index < len(argv):
        arg, equals, value = argv[index].partition("=")
        index += 1
        if arg not in FLAG_ALIASES:
            continue
        if not equals:
            if index == len(argv) or (
                argv[index].startswith("-") and re.fullmatch(r"-\d+(?:\.\d+)?", argv[index]) is None
            ):
                raise ValueError(f"{arg} has no value")
            value = argv[index]
            index += 1
        if not value:
            raise ValueError(f"{arg} has an empty value")
        if arg == "--lora-scaled" and index < len(argv):
            scale = argv[index]
            if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", scale):
                value = f"{value}:{scale}"
                index += 1
        values.setdefault(FLAG_ALIASES[arg], []).append(value)
    return {flag: entries[0] if len(entries) == 1 else entries for flag, entries in values.items()}


def projected_commands(manifest: dict, registry: dict, topology: dict, paths: Mapping) -> dict:
    """Project the watched options from tracked model and launch declarations."""

    def expand(token: str) -> str:
        for key, path in paths.items():
            token = token.replace(f"{{{key}}}", str(path))
        return token

    def command(
        port: int,
        row: dict,
        model: str | None,
        draft: str | None = None,
        role_row: dict | None = None,
    ) -> list[str]:
        if not model:
            raise ValueError(f":{port} is missing the tracked model path")
        argv = ["llama-server", "--port", str(port), "-m", expand(model)]
        if draft and draft != model:
            argv += ["-md", expand(draft)]
        for field, flag in (
            ("cache_ram", "--cache-ram"),
            ("prefill_budget_target_ms", "--prefill-budget-target-ms"),
            ("lora_adapter", "--lora"),
        ):
            sources = (
                block
                for cfg in (row, role_row or {})
                for block in (
                    cfg.get("serving_shape"),
                    cfg,
                    cfg.get("server"),
                    cfg.get("serving"),
                    cfg.get("launch"),
                )
                if isinstance(block, dict)
            )
            value = next((block[field] for block in sources if block.get(field) is not None), None)
            if value is not None:
                argv += [flag, expand(str(value))]
        return argv

    ports = manifest["port_map"]
    models = manifest["models"]
    registry_rows = registry["server_mode"]
    instances = topology.get("numa_config", {})
    commands = {}
    for role, meta in manifest["role_launch_meta"].items():
        mode = meta["mode"]
        if mode == "embedding":
            continue  # Pool and extra recipes are handled below.
        row = registry_rows.get(role, {})
        port = meta.get("port", ports.get(role, row.get("port")))
        draft = None
        if mode == "worker_pool":
            model = models["worker_pool"][meta["worker_type"]]
            if meta["worker_type"] == "explore":
                draft = models.get("explore_draft_model")
        elif mode == "vision":
            vision = manifest["vision"][meta["vision_type"]]
            row = {**vision, **row}
            model = vision.get("model", manifest["vision"]["worker"]["model"])
        elif mode in {"default", "eval_batch_frontdoor"}:
            row = registry_rows["frontdoor"] if mode == "eval_batch_frontdoor" else row
            model = row.get("model_path") or row.get("model")
            if mode == "default":
                accel = row.get("acceleration") or {}
                draft = (
                    accel.get("draft_model")
                    or row.get("draft_model")
                    or row.get("draft_model_path")
                )
        else:
            raise ValueError(f"unsupported tracked launch mode {mode!r} for {role}")
        if port is None:
            raise ValueError(f"{role} has no tracked port")
        prior_role = "frontdoor" if mode == "eval_batch_frontdoor" else role
        role_row = registry.get("roles", {}).get(prior_role)
        for instance in instances.get(role, {}).get("instances") or [{"port": port}]:
            instance_port = int(instance["port"])
            commands[instance_port] = command(instance_port, row, model, draft, role_row)

    embedding = manifest.get("embedding", {})
    for port in embedding.get("pool_ports", []):
        commands[port] = command(
            port, embedding.get("pool_recipe", {}), models["embedding_model_path"]
        )
    for port, recipe in embedding.get("extra_recipes", {}).items():
        commands[port] = command(port, recipe, recipe["model_path"])
    for service in manifest.get("aux_services", []):
        argv = [expand(str(token)) for token in service["argv"]]
        if Path(argv[0]).name == "llama-server":
            commands[int(service["port"])] = argv
    return commands


def load_baseline(root: Path, v14: bool) -> tuple[dict[int, list[str]], dict[str, bool]]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.ci.check_runtime_wiring import MANIFEST, REGISTRY, TOPOLOGY, V14, WAVES
    from scripts.ci.check_runtime_wiring import assignments, read_yaml
    from src.config import get_config

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, timeout=5
        )
        if result.returncode:
            raise ValueError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
        return result.stdout

    revision = git("rev-parse", "--verify", "origin/main^{commit}").strip()

    def tracked(path: str) -> str:
        return git("show", f"{revision}:{path}")

    paths = get_config().paths
    tokens = {
        key: getattr(paths, key)
        for key in ("models_dir", "model_base", "project_root", "cache_dir", "llm_root", "tmp_dir")
    }
    commands = projected_commands(
        read_yaml(tracked(MANIFEST)),
        read_yaml(tracked(REGISTRY)),
        read_yaml(tracked(TOPOLOGY)),
        tokens,
    )
    if v14:
        namespace = {"__name__": "_tracked_v14"}
        exec(compile(tracked(V14), f"origin/main:{V14}", "exec"), namespace)
        commands = {
            port: namespace["apply_v14"](argv, port, enabled=True)
            for port, argv in commands.items()
        }
    flags = ast.literal_eval(
        assignments(ast.parse(tracked(WAVES)))["PRODUCTION_FEATURE_WAVE_OVERRIDES"]
    )
    return commands, flags


def live_processes() -> dict[int, list[str]]:
    """Use ps to select PIDs and /proc for lossless, NUL-delimited arguments."""
    result = subprocess.run(
        ["ps", "-C", "llama-server", "-o", "pid="], capture_output=True, text=True, timeout=5
    )
    if result.returncode and (result.returncode != 1 or result.stderr.strip()):
        raise ValueError(f"ps failed: {result.stderr.strip()}")
    processes = {}
    for pid in map(int, result.stdout.split()):
        try:
            raw = (Path("/proc") / str(pid) / "cmdline").read_bytes()
        except (FileNotFoundError, ProcessLookupError):
            continue  # It exited after ps took its snapshot.
        if raw:
            processes[pid] = [os.fsdecode(arg) for arg in raw.removesuffix(b"\0").split(b"\0")]
    return processes


def live_config(base_url: str) -> Mapping | None:
    for endpoint in ("/config", "/config/attest", "/props"):
        try:
            with urlopen(f"{base_url.rstrip('/')}{endpoint}", timeout=2) as response:
                payload = json.load(response)
        except (URLError, TimeoutError, ValueError):
            continue
        if isinstance(payload, dict) and any(
            isinstance(payload.get(key), dict) for key in ("features", "flags")
        ):
            return payload
        if (
            isinstance(payload, dict)
            and payload
            and all(type(value) is bool for value in payload.values())
        ):
            return payload
    return None


def compare_processes(
    processes: Mapping[int, Sequence[str]], commands: dict[int, list[str]]
) -> list:
    expected = {port: launch_options(argv) for port, argv in commands.items()}
    drift = []
    for pid, argv in sorted(processes.items()):
        try:
            actual = launch_options(argv)
            port_value = actual.get("--port")
            if not isinstance(port_value, str):
                raise ValueError("expected exactly one --port")
            port = int(port_value)
        except ValueError as exc:
            drift.append({"pid": pid, "port": None, "error": str(exc)})
            continue
        if port not in expected:
            drift.append({"pid": pid, "port": port, "error": "no tracked launch declaration"})
            continue
        thread_flags = ("-tb", "--threads-http")
        for flag in (*WATCHED, *(flag for flag in thread_flags if flag in expected[port])):
            wanted, observed = expected[port].get(flag), actual.get(flag)
            if wanted != observed:
                drift.append(
                    {"pid": pid, "port": port, "flag": flag, "expected": wanted, "actual": observed}
                )
    return sorted(drift, key=lambda row: (row["port"] or 0, row["pid"], row.get("flag", "")))


def compare_features(payload: Mapping, expected: dict[str, bool], port: int) -> list:
    actual = payload.get("features", payload.get("flags", payload))
    if not isinstance(actual, Mapping):
        raise ValueError("live feature flags must be a mapping")
    return [
        {"port": port, "flag": key, "expected": value, "actual": actual.get(key)}
        for key, value in sorted(expected.items())
        if type(actual.get(key)) is not bool or actual[key] != value
    ]


def main(
    argv: list[str] | None = None,
    *,
    process_provider: ProcessProvider = live_processes,
    config_provider: ConfigProvider = live_config,
    baseline_provider: BaselineProvider = load_baseline,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--v14", action="store_true", help="apply the tracked v14 cutover preset")
    parser.add_argument(
        "--no-live-ok", action="store_true", help="allow an empty local server fleet"
    )
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument(
        "--config-url", default="http://127.0.0.1:8000", help="orchestrator API base URL"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--argv-only", action="store_true", help="check only llama-server command lines"
    )
    modes.add_argument("--config-only", action="store_true", help="check only API feature flags")
    args = parser.parse_args(argv)
    errors: list[str] = []
    report = {
        "baseline": "origin/main",
        "v14": args.v14,
        "live_process_count": None,
        "argv_drift": [],
        "feature_drift": [],
        "errors": errors,
    }
    try:
        commands, flags = baseline_provider(args.repo_root, args.v14)
        if not args.config_only:
            processes = process_provider()
            report["live_process_count"] = len(processes)
            if not processes and not args.no_live_ok:
                errors.append("no live llama-server processes")
            report["argv_drift"] = compare_processes(processes, commands)
        if not args.argv_only:
            payload = config_provider(args.config_url)
            if payload is not None:
                endpoint = urlsplit(args.config_url)
                port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
                report["feature_drift"] = compare_features(payload, flags, port)
            elif args.config_only or report["live_process_count"] or not args.no_live_ok:
                errors.append(f"live feature configuration unavailable at {args.config_url}")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        SyntaxError,
        yaml.YAMLError,
        subprocess.SubprocessError,
    ) as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    ok = not (errors or report["argv_drift"] or report["feature_drift"])
    report["ok"] = ok
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"{'PASS' if ok else 'FAIL'} stack drift check (origin/main)")
        for error in errors:
            print(f"  {error}")
        for row in report["argv_drift"] + report["feature_drift"]:
            print(f"  {json.dumps(row, sort_keys=True)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
