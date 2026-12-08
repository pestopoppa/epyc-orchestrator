"""Pure projections of server_mode.shared_with for stack-change consumers.

Alias routing is a property of the host process. Neither a launch manifest nor
an alias role needs to repeat it. Explicit legacy declarations may still be
checked for drift, but are never inputs to these projections.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def alias_hosts(registry: dict[str, Any]) -> dict[str, str]:
    """Resolve aliases, refusing ambiguous or chained process ownership."""
    hosts: dict[str, str] = {}
    for host, cfg in (registry.get("server_mode") or {}).items():
        if not isinstance(cfg, dict):
            continue
        shared = cfg.get("shared_with", [])
        if shared is None:
            shared = []
        if not isinstance(shared, list) or any(not isinstance(a, str) or not a for a in shared):
            raise ValueError(f"server_mode.{host}.shared_with must be a list of role names")
        for alias in shared:
            if alias == host or alias in hosts:
                raise ValueError(f"shared_with alias {alias!r} has ambiguous host ownership")
            hosts[alias] = host
    if set(hosts) & set(hosts.values()):
        raise ValueError("shared_with hosts cannot themselves be aliases")
    return hosts


def validate_alias_numa(registry: dict[str, Any], numa_config: dict[str, Any]) -> None:
    """Reject alias placement before lean compilation, including cache hits."""
    for alias, host in alias_hosts(registry).items():
        if alias in numa_config:
            raise ValueError(
                f"numa_config.{alias}: shared_with alias of {host!r} must have no NUMA wiring"
            )
        for section in ("server_mode", "roles"):
            if "numa_config" in ((registry.get(section) or {}).get(alias) or {}):
                raise ValueError(f"{section}.{alias}.numa_config: alias placement is forbidden")


def derive_launch_manifest(registry: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    """Project alias ports and launch ownership without changing either input.

    Non-alias process policy (tier, mode, launcher-only extras, alias instance
    count) remains in the manifest. An alias cannot launch a separate process.
    """
    out = deepcopy(manifest)
    owners = alias_hosts(registry)
    servers = registry.get("server_mode") or {}
    ports = out.setdefault("port_map", {})
    meta = out.setdefault("role_launch_meta", {})
    for alias, host in owners.items():
        port = servers[host].get("port")
        if not isinstance(port, int) or isinstance(port, bool):
            raise ValueError(f"server_mode.{host}.port is required for alias {alias!r}")
        ports[alias] = port
        meta.pop(alias, None)
    for role, cfg in meta.items():
        if "shared_with_first_n" in cfg:
            raise ValueError(f"role_launch_meta.{role}.shared_with_first_n must be derived")
        extras = cfg.pop("launcher_only_aliases", []) or []
        # model_role binds process names to launcher names in older registries.
        host = (
            role
            if role in servers
            else next(
                (
                    h
                    for h, row in servers.items()
                    if isinstance(row, dict) and row.get("model_role") == role
                ),
                role,
            )
        )
        aliases = list(extras)
        for alias, owner in owners.items():
            if owner == host and alias not in aliases:
                aliases.append(alias)
        if aliases:
            cfg["shared_with_first_n"] = aliases
    return out


def project_alias_models(registry: dict[str, Any]) -> None:
    """Fill omitted alias model metadata from its host, preserving legacy rows.

    Existing per-role annotations remain intact. Explicit conflicting legacy
    models are diagnosed by the derivation checker; omitted models require no
    alias restatement at all.
    """
    roles = registry.get("roles") or {}
    servers = registry.get("server_mode") or {}
    for alias, host in alias_hosts(registry).items():
        role = roles.get(alias)
        if not isinstance(role, dict) or role.get("model") is not None:
            continue
        cfg = servers[host]
        model = (roles.get(host) or {}).get("model")
        if model is None:
            model = (roles.get(cfg.get("model_role")) or {}).get("model")
        if model is None:
            model = cfg.get("model")
        if model is None:
            raise ValueError(f"shared_with host {host!r} has no model for alias {alias!r}")
        role["model"] = deepcopy(model)
