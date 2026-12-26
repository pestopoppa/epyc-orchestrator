#!/usr/bin/env python3
"""Shared MCP client for tool and script registries.

Provides configuration loading and a synchronous wrapper around the
async MCP client SDK. Both ToolRegistry._invoke_mcp() and
ScriptRegistry._execute_mcp() delegate here.

Usage:
    from src.mcp_client import load_server_configs, call_mcp_tool

    configs = load_server_configs("orchestration/mcp_servers.yaml")
    result = call_mcp_tool(configs["orchestrator"], "list_roles", {})
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import yaml

from src.config import _registry_timeout
from src.cua.linux_sandbox_harness import (
    ForbiddenCuaToolError,
    find_plaintext_http,
    validate_cua_tool_call,
)

logger = logging.getLogger(__name__)

# SEC-CONTROL-PLANE-HARDEN-1: Never inherit full parent os.environ (which carries
# HF_TOKEN, *_API_KEY, AWS_*, ANTHROPIC_*, OPENAI_*, GEMINI_*, etc.) into MCP
# server child processes. Only pass minimal runtime environment variables unless
# explicitly configured in the server's YAML `env:` block.
SAFE_INHERITED_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TMPDIR",
        "TEMP",
        "TMP",
        "TERM",
        "TZ",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "NODE_EXTRA_CA_CERTS",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_RUNTIME_DIR",
        "VIRTUAL_ENV",
        "PYTHONPATH",
    }
)

_SENSITIVE_ENV_EXACT: frozenset[str] = frozenset(
    {
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "GH_TOKEN",
        "NPM_TOKEN",
        "ORCHESTRATOR_CONFIG_TOKEN",
    }
)

_SENSITIVE_ENV_PREFIXES: tuple[str, ...] = (
    "HF_",
    "AWS_",
    "ANTHROPIC_",
    "OPENAI_",
    "GEMINI_",
    "GOOGLE_API_",
    "GITHUB_",
    "PYPI_",
)

_SENSITIVE_ENV_SUFFIXES: tuple[str, ...] = (
    "_API_KEY",
    "_TOKEN",
    "_SECRET",
    "_PASSWORD",
    "_PASSWD",
    "_CREDENTIAL",
    "_CREDENTIALS",
    "_PRIVATE_KEY",
)

# Exact semver pin required for npx/pnpx/bunx package arguments (no floating tags
# like @latest/@next or ranges like ^1.0.0 / ~1.0.0).
_PINNED_NPM_SPEC_RE = re.compile(
    r"^(?:@[a-z0-9._-]+/)?[a-z0-9._-]+@\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)
_NPX_RUNNERS: frozenset[str] = frozenset({"npx", "pnpx", "bunx"})


def is_sensitive_env_key(key: str) -> bool:
    """Return True if an environment variable name looks like a secret/credential."""
    upper = key.strip().upper()
    if upper in _SENSITIVE_ENV_EXACT:
        return True
    if any(upper.startswith(prefix) for prefix in _SENSITIVE_ENV_PREFIXES):
        return True
    if any(upper.endswith(suffix) for suffix in _SENSITIVE_ENV_SUFFIXES):
        return True
    return False


def build_mcp_subprocess_env(
    config_env: Mapping[str, str] | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a scrubbed environment dict for a spawned MCP child process.

    Inherits only ``SAFE_INHERITED_ENV_KEYS`` (further gated by
    ``is_sensitive_env_key``) from ``base_env`` (defaults to ``os.environ``),
    then overlays explicit per-server ``config_env`` keys.
    """
    source = os.environ if base_env is None else base_env
    env: dict[str, str] = {
        k: v
        for k, v in source.items()
        if k in SAFE_INHERITED_ENV_KEYS and not is_sensitive_env_key(k)
    }
    if config_env:
        env.update(config_env)
    return env


def validate_server_command(config: "MCPServerConfig") -> None:
    """Refuse unpinned floating npx/pnpx/bunx MCP server launches.

    Prevents supply-chain auto-install of arbitrary latest npm packages via
    ``npx -y <unpinned-pkg>`` (SEC-CONTROL-PLANE-HARDEN-1).
    """
    # UFH-LINUX-CUA-SANDBOX-HARNESS-1: fail closed on plaintext http:// / forbidden drivers.
    if find_plaintext_http([*(config.args or []), *(config.env or {}).values()]):
        raise ForbiddenCuaToolError(f"MCP server '{config.name}' uses plaintext http:// endpoint")
    validate_cua_tool_call("", server_name=config.name)
    exe = Path(config.command).name.lower() if config.command else ""
    if exe not in _NPX_RUNNERS:
        return

    args = list(config.args or [])
    if "-y" in args or "--yes" in args:
        raise ValueError(
            f"MCP server '{config.name}' uses floating auto-install flag (-y/--yes) "
            f"with {exe}; pin an exact package version and remove -y/--yes"
        )

    package_args: list[str] = []
    skip_next = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if arg in ("-p", "--package", "-c", "--call"):
            if arg in ("-p", "--package"):
                skip_next = False
                continue
            skip_next = True
            continue
        if arg.startswith("-"):
            continue
        package_args.append(arg)
        break

    if not package_args:
        raise ValueError(
            f"MCP server '{config.name}' invokes {exe} without an explicit version-pinned package"
        )
    spec = package_args[0]
    if not _PINNED_NPM_SPEC_RE.match(spec):
        raise ValueError(
            f"MCP server '{config.name}' invokes {exe} with unpinned package spec {spec!r}; "
            "require exact semver pin (e.g. '@scope/pkg@1.2.3')"
        )


@dataclass
class MCPServerConfig:
    """Configuration for launching an MCP server subprocess.

    Timeout default from model_registry.yaml (runtime_defaults.timeouts.external.mcp_client).
    """

    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None
    timeout: int = field(
        default_factory=lambda: int(_registry_timeout("external", "mcp_client", 30))
    )


def load_server_configs(yaml_path: str | Path) -> dict[str, MCPServerConfig]:
    """Parse mcp_servers.yaml into a dict of server configs.

    Args:
        yaml_path: Path to the YAML config file.

    Returns:
        Mapping of server identifier to MCPServerConfig.
        Returns empty dict if the file doesn't exist.
    """
    path = Path(yaml_path)
    if not path.exists():
        logger.warning(f"MCP server config not found: {path}")
        return {}

    with open(path) as f:
        data = yaml.safe_load(f)

    if not data or "servers" not in data:
        return {}

    configs: dict[str, MCPServerConfig] = {}
    for server_id, spec in data["servers"].items():
        configs[server_id] = MCPServerConfig(
            name=server_id,
            command=spec.get("command", ""),
            args=spec.get("args", []),
            env=spec.get("env"),
            cwd=spec.get("cwd"),
            timeout=spec.get("timeout", 30),
        )

    logger.debug(f"Loaded {len(configs)} MCP server configs from {path}")
    return configs


def _extract_text(content: list[Any]) -> str:
    """Extract text from MCP CallToolResult content blocks.

    Args:
        content: List of content objects from CallToolResult.

    Returns:
        Concatenated text from TextContent blocks.
    """
    from mcp.types import TextContent

    parts = []
    for block in content:
        if isinstance(block, TextContent):
            parts.append(block.text)
    return "\n".join(parts)


async def _call_async(
    config: MCPServerConfig,
    tool_name: str,
    args: dict[str, Any] | None,
) -> str:
    """Async implementation of MCP tool call.

    Spawns the MCP server as a subprocess, initializes a session,
    calls the tool, and returns the text result.
    """
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    validate_server_command(config)
    validate_cua_tool_call(tool_name, server_name=config.name)

    # Build scrubbed environment: minimal safe allowlist + explicit config env only
    env = build_mcp_subprocess_env(config.env)

    params = StdioServerParameters(
        command=config.command,
        args=config.args,
        env=env,
        cwd=config.cwd,
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            result = await session.call_tool(
                name=tool_name,
                arguments=args,
                read_timeout_seconds=timedelta(seconds=config.timeout),
            )

            if result.isError:
                text = _extract_text(result.content) if result.content else "Unknown error"
                raise RuntimeError(f"MCP tool '{tool_name}' returned error: {text}")

            return _extract_text(result.content) if result.content else ""


def call_mcp_tool(
    config: MCPServerConfig,
    tool_name: str,
    args: dict[str, Any] | None = None,
) -> str:
    """Call an MCP tool synchronously.

    Handles the sync/async bridge: uses asyncio.run() when no event loop
    is running, or a ThreadPoolExecutor when called from within an
    existing event loop (e.g., FastAPI).

    Args:
        config: Server configuration.
        tool_name: Name of the tool to call on the MCP server.
        args: Arguments to pass to the tool.

    Returns:
        Text result from the tool.

    Raises:
        RuntimeError: If the tool returns an error or the server can't be reached.
        FileNotFoundError: If the server command is not found.
    """
    try:
        asyncio.get_running_loop()
        # Already in async context — run in a separate thread
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(asyncio.run, _call_async(config, tool_name, args))
            return future.result(timeout=config.timeout + 5)
    except RuntimeError:
        # No event loop running — safe to use asyncio.run()
        return asyncio.run(_call_async(config, tool_name, args))
