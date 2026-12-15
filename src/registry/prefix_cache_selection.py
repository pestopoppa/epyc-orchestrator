"""Evaluate topology prefix-cache declarations against model cost facts.

Each selected server supplies ``workload`` and ``cap_mib`` in topology; its
model role supplies an ``EntryCost`` declaration in ``prefix_cache``. Evaluation
is diagnostic until the caller explicitly projects the recommendations.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from src.registry.drafter_selection import DEFAULT_TOPOLOGY_PATH
from src.registry.prefix_cache_policy import EntryCost, PrefixCachePolicyError, PrefixWorkload, recommend


def load_selection(path: Path | None = None) -> dict[str, Any]:
    path = path or DEFAULT_TOPOLOGY_PATH
    topology = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(topology, dict):
        raise PrefixCachePolicyError("topology must be a mapping")
    selection = topology.get("prefix_cache_selection", {})
    if not isinstance(selection, dict):
        raise PrefixCachePolicyError("prefix_cache_selection must be a mapping")
    return selection


def evaluate(master: dict[str, Any], selection: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return serializable policy diagnostics for each declared server."""
    servers = master.get("server_mode") or {}
    roles = master.get("roles") or {}
    report = {}
    for server, config in selection.items():
        if server not in servers or not isinstance(servers[server], dict):
            raise PrefixCachePolicyError(f"{server}: unknown server")
        if not isinstance(config, dict):
            raise PrefixCachePolicyError(f"{server}: selection must be a mapping")
        role = servers[server].get("model_role", server)
        model = roles.get(role, {})
        try:
            cost = EntryCost(**model["prefix_cache"])
            workload = PrefixWorkload(**config["workload"])
            recommendation = recommend(
                server, cost, workload, cap_mib=config["cap_mib"],
                current_mib=servers[server].get("cache_ram"),
            )
        except (KeyError, TypeError) as exc:
            raise PrefixCachePolicyError(f"{server}: invalid prefix-cache declaration: {exc}") from exc
        row = asdict(recommendation)
        if "cache_idle_slots" in config:
            if not isinstance(config["cache_idle_slots"], bool):
                raise PrefixCachePolicyError(f"{server}: cache_idle_slots must be boolean")
            row["cache_idle_slots"] = config["cache_idle_slots"]
        row["flags"] = ["--cache-ram", str(row["cache_ram_mib"])]
        if row["cache_reuse"]:
            row["flags"] += ["--cache-reuse", str(row["cache_reuse"])]
        if not row["cache_idle_slots"]:
            row["flags"].append("--no-cache-idle-slots")
        report[server] = row
    return report


def project(output: dict[str, Any], report: dict[str, dict[str, Any]]) -> None:
    """Apply evaluated settings to servers present in a compiled view."""
    for server, row in report.items():
        if server in output.get("server_mode", {}):
            output["server_mode"][server].update(
                cache_ram=row["cache_ram_mib"], cache_reuse=row["cache_reuse"],
                cache_idle_slots=row["cache_idle_slots"],
            )
