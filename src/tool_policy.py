"""Cascading tool policy resolution.

Implements a layered policy chain where each layer can only narrow —
never expand — the allowed tool set. Deny always wins at every layer.

Policy chain: Global → Role → Task → Delegation
Each layer is a PolicyLayer with allow/deny sets that support group:
prefixes for common tool bundles.

Guarded by features().cascading_tool_policy (default: False — opt-in).

Usage:
    from src.tool_policy import PolicyLayer, resolve_policy_chain

    chain = [
        PolicyLayer(name="global", deny=frozenset({"raw_exec"})),
        PolicyLayer(name="role:worker", allow=frozenset({"group:read"})),
        PolicyLayer(name="task:readonly", deny=frozenset({"group:write"})),
    ]
    allowed = resolve_policy_chain(chain, all_tools)
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Sequence

logger = logging.getLogger(__name__)

# Tool group expansion — shorthand for common tool sets.
# Group names use "group:" prefix in allow/deny sets.
# "group:all" is special: expands to the full tool universe at resolution time.
TOOL_GROUPS: dict[str, frozenset[str]] = {
    "group:read": frozenset({
        "list_dir", "read_file", "search_files", "web_fetch",
    }),
    "group:write": frozenset({
        "write_file", "edit_file", "run_shell",
    }),
    "group:code": frozenset({
        "list_dir", "read_file", "search_files",
        "write_file", "edit_file", "run_shell",
    }),
    "group:data": frozenset({
        "query_db", "read_file", "search_files",
    }),
    "group:web": frozenset({
        "web_fetch", "web_search", "web_research",
    }),
    "group:math": frozenset({
        "calculate", "deterministic_compute", "plot",
    }),
    "group:all": frozenset(),  # Special: expanded to all_tools at resolution time
}

# Task types where web tools hurt accuracy (Package B Phase 4 Omega finding).
# Models web-search instead of reasoning on these domains, degrading REPL accuracy.
# Used to set no_web=True in tool context for these task types.
# Explicitly excluded: long_context, agentic (permanently 0.00 — web search is EXPLORE).
# coder removed: with compute-first prompt priority, web search helps for API/library refs.
# instruction_precision removed: format/convention questions benefit from web lookup at T1 depth.
NO_WEB_TASK_TYPES: frozenset[str] = frozenset({
    "math", "thinking",
})


def tool_context_for(task_type: str | None) -> dict[str, bool]:
    """REPL ``tool_context`` for a request's task type: no web for NO_WEB_TASK_TYPES."""
    return {"no_web": True} if str(task_type) in NO_WEB_TASK_TYPES else {}


class PolicyWideningError(ValueError):
    """A child requested authority beyond its parent's effective policy."""


@dataclass(frozen=True)
class PolicyLayer:
    """A single layer in the cascading policy chain.

    Rules:
    - ``allow`` intersects with the current set (can only narrow).
    - ``deny`` always removes, regardless of allow.
    - Empty allow = "inherit everything from previous layer" (no narrowing).
    - Both allow and deny can use ``group:`` prefixes.
    """

    name: str
    allow: frozenset[str] = field(default_factory=frozenset)
    deny: frozenset[str] = field(default_factory=frozenset)
    deny_actions: frozenset[str] = field(default_factory=frozenset)
    deny_paths: frozenset[str] = field(default_factory=frozenset)
    budget_caps: Mapping[str, int] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        for attr in ("allow", "deny", "deny_actions", "deny_paths"):
            object.__setattr__(self, attr, frozenset(getattr(self, attr)))
        caps = dict(self.budget_caps)
        if any(type(value) is not int or value < 0 for value in caps.values()):
            raise ValueError("budget caps must be nonnegative integers")
        object.__setattr__(self, "budget_caps", MappingProxyType(caps))

    def allows_action(self, action: str) -> bool:
        """Action denials are exact identifiers and always win."""
        return action not in self.deny_actions

    def allows_path(self, path: str | Path) -> bool:
        """Deny a canonical path and every descendant, including symlink aliases."""
        target = Path(path).expanduser().resolve()
        return not any(
            target.is_relative_to(Path(denied).expanduser().resolve())
            for denied in self.deny_paths
        )

    def expand_groups(
        self, all_tools: frozenset[str],
    ) -> tuple[frozenset[str], frozenset[str]]:
        """Expand group: prefixes in allow/deny sets.

        Args:
            all_tools: Universe of all registered tool names.

        Returns:
            Tuple of (expanded_allow, expanded_deny).
        """
        expanded_allow: set[str] = set()
        for item in self.allow:
            if item.startswith("group:"):
                if item == "group:all":
                    expanded_allow.update(all_tools)
                else:
                    group = TOOL_GROUPS.get(item, frozenset())
                    if not group and item != "group:all":
                        logger.debug("Unknown tool group: %s", item)
                    expanded_allow.update(group)
            else:
                expanded_allow.add(item)

        expanded_deny: set[str] = set()
        for item in self.deny:
            if item.startswith("group:"):
                if item == "group:all":
                    expanded_deny.update(all_tools)
                    continue
                group = TOOL_GROUPS.get(item, frozenset())
                if not group:
                    logger.debug("Unknown tool group in deny: %s", item)
                expanded_deny.update(group)
            else:
                expanded_deny.add(item)

        return frozenset(expanded_allow), frozenset(expanded_deny)


def resolve_policy_chain(
    layers: Sequence[PolicyLayer],
    all_tools: frozenset[str],
) -> frozenset[str]:
    """Resolve a chain of policy layers into a final allowed tool set.

    Each layer narrows (never expands beyond) the previous result.
    Deny always wins at every layer.

    Args:
        layers: Ordered policy layers (outermost first).
        all_tools: Universe of all registered tool names.

    Returns:
        Final set of allowed tool names.
    """
    current = all_tools

    for layer in layers:
        expanded_allow, expanded_deny = layer.expand_groups(all_tools)

        # Apply allow (intersect — can only narrow)
        if layer.allow:
            current = current & expanded_allow

        # Apply deny (always removes)
        current = current - expanded_deny

    return current


def narrow_for_child(
    parent: PolicyLayer, child: PolicyLayer, all_tools: frozenset[str]
) -> PolicyLayer:
    """Derive a standalone child policy, rejecting explicit widening requests.

    Empty child allow inherits; nonempty allow must be a subset of the parent's
    effective tools (even if also denied by the child). Denials for tools,
    actions and path subtrees accumulate. Missing caps inherit; larger caps
    raise with the offending budget name. Zero tools remains deny-all rather
    than the legacy empty-allow/inherit meaning. Pass the derived policy as the
    parent for further delegation; action/path/cap checks use its stored rules.
    """
    parent_tools = resolve_policy_chain([parent], all_tools)
    requested, _ = child.expand_groups(all_tools)
    if child.allow and requested - parent_tools:
        raise PolicyWideningError(
            f"Child {child.name!r} widens allowed tools: {sorted(requested - parent_tools)}"
        )
    caps = dict(parent.budget_caps)
    for name, value in child.budget_caps.items():
        if name in caps and value > caps[name]:
            raise PolicyWideningError(f"Child {child.name!r} widens budget {name!r}")
        caps[name] = value
    allowed = resolve_policy_chain([parent, child], all_tools)
    return PolicyLayer(
        name=child.name,
        allow=allowed,
        deny=parent.deny | child.deny | (frozenset({"group:all"}) if not allowed else frozenset()),
        deny_actions=parent.deny_actions | child.deny_actions,
        deny_paths=parent.deny_paths | child.deny_paths,
        budget_caps=caps,
    )


def permissions_to_policy(
    name: str,
    permissions: "ToolPermissions",  # noqa: F821 — forward ref to avoid circular import
    all_tools: dict[str, "Tool"],  # noqa: F821
) -> PolicyLayer:
    """Convert a legacy ToolPermissions instance to a PolicyLayer.

    This adapter allows existing model_registry.yaml tool_permissions
    to work with the cascading policy system without YAML changes.

    Args:
        name: Layer name (typically "role:{role_name}").
        permissions: Legacy ToolPermissions instance.
        all_tools: Dict of tool_name -> Tool for category resolution.

    Returns:
        Equivalent PolicyLayer.
    """
    allow: set[str] = set()
    deny: set[str] = set(permissions.forbidden_tools)

    # Explicit allow list
    if permissions.allowed_tools:
        allow.update(permissions.allowed_tools)

    # Category-based allows: resolve to concrete tool names
    if permissions.allowed_categories:
        from src.tool_registry import ToolCategory

        for tool_name, tool in all_tools.items():
            if tool.category in permissions.allowed_categories:
                # Web tools require web_access
                if tool.category == ToolCategory.WEB and not permissions.web_access:
                    continue
                allow.add(tool_name)

    return PolicyLayer(
        name=name,
        allow=frozenset(allow) if allow else frozenset(),
        deny=frozenset(deny),
    )
