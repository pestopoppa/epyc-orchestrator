"""UFH14-TOOLS-1: Opt-in per-role tool surface counter, token estimator, and cap enforcer.

Measures and enforces the model-visible tool surface across three layers:
1. Registry tools exposed via ``ToolRegistry.list_tools(role=...)`` (behind ``TOOL``/``CALL``).
2. REPL-provided globals exposed by ``REPLEnvironment`` (``tool_broker.exposed_surface``).
3. Static prompt tool blocks in ``src/prompt_builders/`` (``DEFAULT_ROOT_LM_TOOLS``,
   ``COMPACT_ROOT_LM_TOOLS``, ``VERBOSE_ROOT_LM_TOOLS``, ``V2_TOOLS``).

All enforcement is strictly opt-in: when ``enforce=False`` (or ``enforce=None`` while
``features().tool_surface_cap`` is False), ``enforce_surface_cap`` returns the full
input surface untouched while still computing exact counts, byte/token footprints, and
overflow diagnostics.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "ufh14.tool_surface_cap.v1"
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


class OverflowPolicy(str, Enum):
    """Behavior when a role's tool surface exceeds its configured cap."""

    PRUNE = "prune"
    FAIL_LOUD = "fail_loud"


@dataclass(frozen=True)
class RoleSurfaceCap:
    """Per-role surface budget and deterministic priority configuration."""

    role: str
    max_tools: int | None
    max_tokens: int | None = None
    max_repl_globals: int | None = None
    priority_tools: tuple[str, ...] = ()
    overflow_policy: OverflowPolicy = OverflowPolicy.PRUNE

    def __post_init__(self) -> None:
        if not self.role or not isinstance(self.role, str):
            raise ValueError("RoleSurfaceCap.role must be a non-empty string")
        if self.max_tools is not None and self.max_tools < 0:
            raise ValueError(f"max_tools must be >= 0 for role {self.role!r}, got {self.max_tools}")
        if self.max_tokens is not None and self.max_tokens < 0:
            raise ValueError(f"max_tokens must be >= 0 for role {self.role!r}, got {self.max_tokens}")
        if self.max_repl_globals is not None and self.max_repl_globals < 0:
            raise ValueError(
                f"max_repl_globals must be >= 0 for role {self.role!r}, got {self.max_repl_globals}"
            )
        if not isinstance(self.overflow_policy, OverflowPolicy):
            object.__setattr__(self, "overflow_policy", OverflowPolicy(str(self.overflow_policy)))


@dataclass(frozen=True)
class ToolFootprint:
    """Canonical schema footprint for a single tool entry."""

    name: str
    category: str
    param_count: int
    json_bytes: int
    utf8_bytes: int
    estimated_tokens: int
    schema_sha256: str


@dataclass(frozen=True)
class RoleSurfaceMetrics:
    """Measured model-visible tool surface for a role."""

    role: str
    has_explicit_permissions: bool
    n_registry_tools: int
    registry_json_bytes: int
    registry_estimated_tokens: int
    registry_surface_sha256: str
    n_repl_globals: int
    repl_globals: tuple[str, ...]
    repl_globals_bytes: int
    repl_globals_estimated_tokens: int
    n_surface_total: int
    total_estimated_tokens: int
    categories: dict[str, int]
    registry_tools: tuple[ToolFootprint, ...]

    def to_dict(self, *, include_tool_details: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "role": self.role,
            "has_explicit_permissions": self.has_explicit_permissions,
            "n_registry_tools": self.n_registry_tools,
            "registry_json_bytes": self.registry_json_bytes,
            "registry_estimated_tokens": self.registry_estimated_tokens,
            "registry_surface_sha256": self.registry_surface_sha256,
            "n_repl_globals": self.n_repl_globals,
            "repl_globals": list(self.repl_globals),
            "repl_globals_bytes": self.repl_globals_bytes,
            "repl_globals_estimated_tokens": self.repl_globals_estimated_tokens,
            "n_surface_total": self.n_surface_total,
            "total_estimated_tokens": self.total_estimated_tokens,
            "categories": dict(self.categories),
            "registry_tool_names": [t.name for t in self.registry_tools],
        }
        if include_tool_details:
            payload["registry_tools"] = [asdict(t) for t in self.registry_tools]
        return payload


@dataclass(frozen=True)
class CapEnforcementResult:
    """Result of enforcing (or dry-run evaluating) a RoleSurfaceCap."""

    role: str
    enforced: bool
    overflow_policy: OverflowPolicy
    cap: RoleSurfaceCap
    visible_tools: tuple[dict[str, Any], ...]
    deferred_tools: tuple[dict[str, Any], ...]
    deferred_reasons: dict[str, str]
    uncapped_count: int
    uncapped_tokens: int
    visible_count: int
    visible_tokens: int
    deferred_count: int
    deferred_tokens: int
    would_exceed_count: bool
    would_exceed_tokens: bool
    would_exceed_repl_globals: bool
    overflow_tools: tuple[str, ...]
    uncapped_surface_sha256: str
    visible_surface_sha256: str
    n_repl_globals: int | None
    pruned: bool

    def to_summary_dict(self) -> dict[str, Any]:
        count_reduction_pct = (
            round((self.uncapped_count - self.visible_count) / self.uncapped_count * 100.0, 4)
            if self.uncapped_count > 0
            else 0.0
        )
        token_reduction_pct = (
            round((self.uncapped_tokens - self.visible_tokens) / self.uncapped_tokens * 100.0, 4)
            if self.uncapped_tokens > 0
            else 0.0
        )
        return {
            "role": self.role,
            "enforced": self.enforced,
            "overflow_policy": self.overflow_policy.value,
            "cap": {
                "max_tools": self.cap.max_tools,
                "max_tokens": self.cap.max_tokens,
                "max_repl_globals": self.cap.max_repl_globals,
                "priority_tools": list(self.cap.priority_tools),
            },
            "uncapped_count": self.uncapped_count,
            "uncapped_tokens": self.uncapped_tokens,
            "visible_count": self.visible_count,
            "visible_tokens": self.visible_tokens,
            "deferred_count": self.deferred_count,
            "deferred_tokens": self.deferred_tokens,
            "would_exceed_count": self.would_exceed_count,
            "would_exceed_tokens": self.would_exceed_tokens,
            "would_exceed_repl_globals": self.would_exceed_repl_globals,
            "overflow_tools": list(self.overflow_tools),
            "visible_tool_names": [_tool_name(t) for t in self.visible_tools],
            "deferred_tool_names": [_tool_name(t) for t in self.deferred_tools],
            "deferred_reasons": dict(self.deferred_reasons),
            "uncapped_surface_sha256": self.uncapped_surface_sha256,
            "visible_surface_sha256": self.visible_surface_sha256,
            "n_repl_globals": self.n_repl_globals,
            "pruned": self.pruned,
            "count_reduction_pct": count_reduction_pct,
            "token_reduction_pct": token_reduction_pct,
        }


class ToolSurfaceCapExceededError(RuntimeError):
    """Raised when ``OverflowPolicy.FAIL_LOUD`` rejects an oversized tool surface."""

    def __init__(self, message: str, report: CapEnforcementResult) -> None:
        super().__init__(message)
        self.report = report


DEFAULT_ROLE_CAPS: dict[str, RoleSurfaceCap] = {
    "frontdoor": RoleSurfaceCap(
        role="frontdoor",
        max_tools=12,
        max_tokens=1600,
        max_repl_globals=24,
        priority_tools=(
            "web_research",
            "web_search",
            "search_wikipedia",
            "read_file",
            "list_files",
            "search_files",
            "read_json",
            "write_json",
            "deterministic_compute",
            "get_time",
            "user_conclude",
            "user_context",
        ),
    ),
    "worker_general": RoleSurfaceCap(
        role="worker_general",
        max_tools=10,
        max_tokens=1200,
        max_repl_globals=20,
        priority_tools=(
            "read_file",
            "list_files",
            "search_files",
            "read_json",
            "write_json",
            "deterministic_compute",
            "json_query",
            "csv_to_json",
            "task_list",
            "get_time",
        ),
    ),
    "coder_escalation": RoleSurfaceCap(
        role="coder_escalation",
        max_tools=6,
        max_tokens=1000,
        max_repl_globals=18,
        priority_tools=(
            "deterministic_compute",
            "read_file",
            "list_files",
            "search_files",
            "lint_python",
            "run_tests",
        ),
    ),
    "architect_general": RoleSurfaceCap(
        role="architect_general",
        max_tools=8,
        max_tokens=1200,
        max_repl_globals=20,
        priority_tools=(
            "deterministic_compute",
            "read_file",
            "list_files",
            "search_files",
            "read_json",
            "lint_python",
            "run_tests",
            "git_status",
        ),
    ),
    "architect_critic": RoleSurfaceCap(
        role="architect_critic",
        max_tools=8,
        max_tokens=1200,
        max_repl_globals=20,
        priority_tools=(
            "deterministic_compute",
            "read_file",
            "list_files",
            "search_files",
            "read_json",
            "lint_python",
            "run_tests",
            "git_status",
        ),
    ),
    "ingest_long_context": RoleSurfaceCap(
        role="ingest_long_context",
        max_tools=6,
        max_tokens=1000,
        max_repl_globals=16,
        priority_tools=(
            "deterministic_compute",
            "read_file",
            "list_files",
            "search_files",
            "read_json",
            "json_query",
        ),
    ),
    "worker_math": RoleSurfaceCap(
        role="worker_math",
        max_tools=4,
        max_tokens=800,
        max_repl_globals=12,
        priority_tools=(
            "deterministic_compute",
            "calculate",
            "symbolic_solve",
            "statistics",
        ),
    ),
    "worker_vision": RoleSurfaceCap(
        role="worker_vision",
        max_tools=4,
        max_tokens=800,
        max_repl_globals=12,
        priority_tools=(
            "deterministic_compute",
            "ocr_extract",
            "vision_analyze",
            "vision_search",
        ),
    ),
    "vision_escalation": RoleSurfaceCap(
        role="vision_escalation",
        max_tools=4,
        max_tokens=800,
        max_repl_globals=12,
        priority_tools=(
            "deterministic_compute",
            "ocr_extract",
            "vision_analyze",
            "vision_search",
        ),
    ),
    "worker_summarize": RoleSurfaceCap(
        role="worker_summarize",
        max_tools=4,
        max_tokens=800,
        max_repl_globals=12,
        priority_tools=(
            "deterministic_compute",
            "read_file",
            "read_json",
            "json_query",
        ),
    ),
    "toolrunner": RoleSurfaceCap(
        role="toolrunner",
        max_tools=8,
        max_tokens=1200,
        max_repl_globals=16,
        priority_tools=(
            "deterministic_compute",
            "read_file",
            "list_files",
            "search_files",
            "lint_python",
            "run_tests",
            "run_shell",
            "git_status",
        ),
    ),
}

DEFAULT_FALLBACK_CAP = RoleSurfaceCap(
    role="*",
    max_tools=12,
    max_tokens=1500,
    max_repl_globals=24,
    priority_tools=(
        "deterministic_compute",
        "read_file",
        "list_files",
        "search_files",
        "web_research",
        "web_search",
    ),
)


def estimate_tokens(text: str) -> int:
    """Ceiling char/4 token estimate, matching ``reusable_blocks.estimate_tokens``."""
    return -(-len(text) // 4) if text else 0


def _tool_name(tool: Mapping[str, Any] | Any) -> str:
    if isinstance(tool, Mapping):
        name = tool.get("name")
    else:
        name = getattr(tool, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Tool entry missing non-empty 'name': {tool!r}")
    return name


def canonical_tool_payload(tool: Mapping[str, Any] | Any) -> dict[str, Any]:
    """Normalize a registry tool dict or ``Tool`` object to canonical schema dict."""
    if isinstance(tool, Mapping):
        name = _tool_name(tool)
        cat = tool.get("category", "specialized")
        if hasattr(cat, "value"):
            cat = cat.value
        payload: dict[str, Any] = {
            "name": name,
            "description": str(tool.get("description") or ""),
            "category": str(cat),
            "parameters": dict(tool.get("parameters") or {}),
            "mcp_backed": bool(tool.get("mcp_backed", bool(tool.get("mcp_server")))),
        }
        if tool.get("side_effects"):
            payload["side_effects"] = list(tool["side_effects"])
        if tool.get("destructive"):
            payload["destructive"] = True
        return payload

    name = _tool_name(tool)
    cat = getattr(tool, "category", "specialized")
    if hasattr(cat, "value"):
        cat = cat.value
    payload = {
        "name": name,
        "description": str(getattr(tool, "description", "") or ""),
        "category": str(cat),
        "parameters": dict(getattr(tool, "parameters", None) or {}),
        "mcp_backed": bool(getattr(tool, "mcp_server", None) is not None),
    }
    side_effects = getattr(tool, "side_effects", None)
    if side_effects:
        payload["side_effects"] = list(side_effects)
    if getattr(tool, "destructive", False):
        payload["destructive"] = True
    return payload


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def surface_digest(tools: Iterable[Mapping[str, Any] | Any]) -> str:
    """Order-free SHA-256 over sorted ``[{name, parameters}]`` (compatible with hil_ab_sidecar)."""
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for t in tools:
        payload = canonical_tool_payload(t)
        name = payload["name"]
        if name in seen:
            raise ValueError(f"Duplicate tool name in surface: {name!r}")
        seen.add(name)
        items.append({"name": name, "parameters": payload["parameters"]})
    items.sort(key=lambda item: item["name"])
    raw = json.dumps(items, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def measure_tool(tool: Mapping[str, Any] | Any) -> ToolFootprint:
    """Measure canonical byte and token footprint of a single tool."""
    payload = canonical_tool_payload(tool)
    pretty_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    compact_schema = _canonical_json({"name": payload["name"], "parameters": payload["parameters"]})
    return ToolFootprint(
        name=payload["name"],
        category=payload["category"],
        param_count=len(payload["parameters"]),
        json_bytes=len(pretty_json),
        utf8_bytes=len(pretty_json.encode("utf-8")),
        estimated_tokens=estimate_tokens(pretty_json),
        schema_sha256=hashlib.sha256(compact_schema.encode("utf-8")).hexdigest(),
    )


def get_role_cap(
    role: str,
    overrides: Mapping[str, RoleSurfaceCap] | None = None,
) -> RoleSurfaceCap:
    """Resolve explicit ``RoleSurfaceCap`` for ``role``, falling back to ``DEFAULT_FALLBACK_CAP``."""
    if not role or not isinstance(role, str):
        raise ValueError("role must be a non-empty string")
    if overrides and role in overrides:
        return overrides[role]
    if role in DEFAULT_ROLE_CAPS:
        return DEFAULT_ROLE_CAPS[role]
    return RoleSurfaceCap(
        role=role,
        max_tools=DEFAULT_FALLBACK_CAP.max_tools,
        max_tokens=DEFAULT_FALLBACK_CAP.max_tokens,
        max_repl_globals=DEFAULT_FALLBACK_CAP.max_repl_globals,
        priority_tools=DEFAULT_FALLBACK_CAP.priority_tools,
        overflow_policy=DEFAULT_FALLBACK_CAP.overflow_policy,
    )


def _surface_cap_flag_enabled() -> bool:
    try:
        from src.features import features

        return bool(getattr(features(), "tool_surface_cap", False))
    except Exception:  # noqa: BLE001
        return False


def count_role_surface(
    role: str,
    tools: Sequence[Mapping[str, Any] | Any],
    *,
    repl_globals: Sequence[str] | None = None,
    has_explicit_permissions: bool = True,
) -> RoleSurfaceMetrics:
    """Count and footprint-estimate the full model-visible surface for ``role``."""
    if not role or not isinstance(role, str):
        raise ValueError("role must be a non-empty string")
    normalized = [canonical_tool_payload(t) for t in tools]
    normalized.sort(key=lambda item: item["name"])
    footprints = tuple(measure_tool(t) for t in normalized)
    digest = surface_digest(normalized)

    registry_json_str = json.dumps(normalized, sort_keys=True, ensure_ascii=False)
    registry_json_bytes = len(registry_json_str.encode("utf-8"))
    registry_estimated_tokens = sum(fp.estimated_tokens for fp in footprints)

    sorted_globals = tuple(sorted({str(g) for g in (repl_globals or ())}))
    globals_text = "\n".join(sorted_globals)
    globals_bytes = len(globals_text.encode("utf-8"))
    globals_tokens = estimate_tokens(globals_text)

    cats = dict(sorted(Counter(fp.category for fp in footprints).items()))
    return RoleSurfaceMetrics(
        role=role,
        has_explicit_permissions=has_explicit_permissions,
        n_registry_tools=len(footprints),
        registry_json_bytes=registry_json_bytes,
        registry_estimated_tokens=registry_estimated_tokens,
        registry_surface_sha256=digest,
        n_repl_globals=len(sorted_globals),
        repl_globals=sorted_globals,
        repl_globals_bytes=globals_bytes,
        repl_globals_estimated_tokens=globals_tokens,
        n_surface_total=len(footprints) + len(sorted_globals),
        total_estimated_tokens=registry_estimated_tokens + globals_tokens,
        categories=cats,
        registry_tools=footprints,
    )


def _priority_order(
    normalized_tools: Sequence[dict[str, Any]],
    priority_tools: Sequence[str],
    allowlist: Sequence[str] | frozenset[str] | set[str] | None,
) -> list[dict[str, Any]]:
    """Order tools deterministically: explicit allowlist -> cap priority -> remaining alphabetical."""
    by_name = {t["name"]: t for t in normalized_tools}
    ordered: list[dict[str, Any]] = []
    picked: set[str] = set()

    if allowlist is not None:
        allow_seq = list(allowlist) if isinstance(allowlist, Sequence) and not isinstance(allowlist, (str, bytes)) else sorted(allowlist)
        for name in allow_seq:
            if name in by_name and name not in picked:
                ordered.append(by_name[name])
                picked.add(name)

    for name in priority_tools:
        if name in by_name and name not in picked:
            ordered.append(by_name[name])
            picked.add(name)

    for name in sorted(by_name):
        if name not in picked:
            ordered.append(by_name[name])
            picked.add(name)

    return ordered


def enforce_surface_cap(
    role: str,
    tools: Sequence[Mapping[str, Any] | Any],
    *,
    cap: RoleSurfaceCap | None = None,
    allowlist: Sequence[str] | frozenset[str] | set[str] | None = None,
    enforce: bool | None = None,
    overflow_policy: OverflowPolicy | str | None = None,
    repl_globals: Sequence[str] | None = None,
    strict_unique: bool = True,
) -> CapEnforcementResult:
    """Evaluate and optionally enforce a per-role tool surface cap.

    Args:
        role: Serving role identifier.
        tools: Tool descriptors (dicts or ``Tool`` objects).
        cap: Optional explicit ``RoleSurfaceCap``; defaults to ``get_role_cap(role)``.
        allowlist: Optional prioritized tool names (list preserves preference order; set sorts).
        enforce: Opt-in control. ``None`` reads ``features().tool_surface_cap`` (default off).
            When False, returns all tools untouched while reporting dry-run overflow diagnostics.
        overflow_policy: Override ``cap.overflow_policy`` (``"prune"`` or ``"fail_loud"``).
        repl_globals: Optional REPL global names to check against ``cap.max_repl_globals``.
        strict_unique: When True (default), duplicate tool names raise ``ValueError``.

    Raises:
        ValueError: On invalid arguments or duplicate tool names (when ``strict_unique=True``).
        ToolSurfaceCapExceededError: When ``enforce`` is active, policy is ``fail_loud``,
            and count, token budget, or REPL global cap is exceeded.
    """
    resolved_cap = cap or get_role_cap(role)
    policy = (
        overflow_policy
        if isinstance(overflow_policy, OverflowPolicy)
        else OverflowPolicy(str(overflow_policy))
        if overflow_policy is not None
        else resolved_cap.overflow_policy
    )
    active = _surface_cap_flag_enabled() if enforce is None else bool(enforce)

    normalized: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for raw_tool in tools:
        payload = canonical_tool_payload(raw_tool)
        name = payload["name"]
        if name in seen_names:
            if strict_unique:
                raise ValueError(f"Duplicate tool name in surface for role {role!r}: {name!r}")
            continue
        seen_names.add(name)
        normalized.append(payload)

    footprints = {t["name"]: measure_tool(t) for t in normalized}
    ordered = _priority_order(normalized, resolved_cap.priority_tools, allowlist)
    uncapped_count = len(ordered)
    uncapped_tokens = sum(footprints[t["name"]].estimated_tokens for t in ordered)
    uncapped_digest = surface_digest(ordered)

    # Dry-run selection to compute exact overflow even when enforce=False.
    simulated_visible: list[dict[str, Any]] = []
    simulated_deferred: list[dict[str, Any]] = []
    deferred_reasons: dict[str, str] = {}
    used_tokens = 0
    for t in ordered:
        name = t["name"]
        tok = footprints[name].estimated_tokens
        over_count = resolved_cap.max_tools is not None and len(simulated_visible) >= resolved_cap.max_tools
        over_tokens = resolved_cap.max_tokens is not None and (used_tokens + tok) > resolved_cap.max_tokens
        if over_count or over_tokens:
            simulated_deferred.append(t)
            deferred_reasons[name] = "count_cap" if over_count else "token_budget"
        else:
            simulated_visible.append(t)
            used_tokens += tok

    would_exceed_count = (
        resolved_cap.max_tools is not None and uncapped_count > resolved_cap.max_tools
    )
    would_exceed_tokens = (
        resolved_cap.max_tokens is not None and uncapped_tokens > resolved_cap.max_tokens
    )
    n_repl_globals = len({str(g) for g in repl_globals}) if repl_globals is not None else None
    would_exceed_repl = (
        n_repl_globals is not None
        and resolved_cap.max_repl_globals is not None
        and n_repl_globals > resolved_cap.max_repl_globals
    )
    overflow_names = tuple(t["name"] for t in simulated_deferred)

    if not active:
        return CapEnforcementResult(
            role=role,
            enforced=False,
            overflow_policy=policy,
            cap=resolved_cap,
            visible_tools=tuple(ordered),
            deferred_tools=(),
            deferred_reasons={},
            uncapped_count=uncapped_count,
            uncapped_tokens=uncapped_tokens,
            visible_count=uncapped_count,
            visible_tokens=uncapped_tokens,
            deferred_count=0,
            deferred_tokens=0,
            would_exceed_count=would_exceed_count,
            would_exceed_tokens=would_exceed_tokens,
            would_exceed_repl_globals=would_exceed_repl,
            overflow_tools=overflow_names,
            uncapped_surface_sha256=uncapped_digest,
            visible_surface_sha256=uncapped_digest,
            n_repl_globals=n_repl_globals,
            pruned=False,
        )

    visible_tuple = tuple(simulated_visible)
    deferred_tuple = tuple(simulated_deferred)
    visible_tokens = sum(footprints[t["name"]].estimated_tokens for t in visible_tuple)
    deferred_tokens = sum(footprints[t["name"]].estimated_tokens for t in deferred_tuple)
    visible_digest = surface_digest(visible_tuple)

    result = CapEnforcementResult(
        role=role,
        enforced=True,
        overflow_policy=policy,
        cap=resolved_cap,
        visible_tools=visible_tuple,
        deferred_tools=deferred_tuple,
        deferred_reasons=deferred_reasons,
        uncapped_count=uncapped_count,
        uncapped_tokens=uncapped_tokens,
        visible_count=len(visible_tuple),
        visible_tokens=visible_tokens,
        deferred_count=len(deferred_tuple),
        deferred_tokens=deferred_tokens,
        would_exceed_count=would_exceed_count,
        would_exceed_tokens=would_exceed_tokens,
        would_exceed_repl_globals=would_exceed_repl,
        overflow_tools=overflow_names,
        uncapped_surface_sha256=uncapped_digest,
        visible_surface_sha256=visible_digest,
        n_repl_globals=n_repl_globals,
        pruned=len(deferred_tuple) > 0,
    )

    if policy == OverflowPolicy.FAIL_LOUD and (
        would_exceed_count or would_exceed_tokens or would_exceed_repl
    ):
        breaches: list[str] = []
        if would_exceed_count:
            breaches.append(f"tools={uncapped_count}>{resolved_cap.max_tools}")
        if would_exceed_tokens:
            breaches.append(f"tokens={uncapped_tokens}>{resolved_cap.max_tokens}")
        if would_exceed_repl:
            breaches.append(f"repl_globals={n_repl_globals}>{resolved_cap.max_repl_globals}")
        raise ToolSurfaceCapExceededError(
            f"Tool surface cap exceeded for role {role!r} ({', '.join(breaches)}); "
            f"overflow={list(overflow_names)}",
            result,
        )

    return result


# ── Offline Repo Surface Enumeration (Zero Inference / Zero Live Servers) ────

def build_repo_tool_registry(repo_root: Path | None = None) -> Any:
    """Build the production-equivalent ``ToolRegistry`` offline from repo files."""
    from src.builtin_tools import register_builtin_tools
    from src.registry.tool_registry import ToolRegistry, load_from_yaml

    root = (repo_root or _DEFAULT_REPO_ROOT).resolve()
    registry = ToolRegistry()
    tool_yaml = root / "orchestration" / "tool_registry.yaml"
    model_yaml = root / "orchestration" / "model_registry.yaml"

    load_from_yaml(registry, tool_yaml)
    registry.load_permissions_from_registry(model_yaml)
    try:
        register_builtin_tools(registry)
    except ValueError:
        pass
    return registry


def enumerate_serving_roles(
    repo_root: Path | None = None,
    registry: Any | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Return ``(serving_roles, alias_permission_roles, local_model_entries)``."""
    import yaml

    from src.roles import Role

    root = (repo_root or _DEFAULT_REPO_ROOT).resolve()
    model_yaml = root / "orchestration" / "model_registry.yaml"
    data = yaml.safe_load(model_yaml.read_text(encoding="utf-8")) or {}
    roles_cfg = data.get("roles") or {}

    serving_roles: list[str] = []
    local_model_entries: list[str] = []
    for name, cfg in roles_cfg.items():
        if isinstance(cfg, Mapping) and cfg.get("deprecated"):
            continue
        if Role.is_valid(name):
            serving_roles.append(name)
        else:
            local_model_entries.append(name)

    alias_roles: list[str] = []
    if registry is not None:
        serving_set = set(serving_roles)
        alias_roles = sorted(r for r in getattr(registry, "_permissions", {}) if r not in serving_set)

    return serving_roles, alias_roles, local_model_entries


def enumerate_repl_surface(
    role: str,
    registry: Any,
    *,
    include_scripts: bool = False,
) -> dict[str, Any]:
    """Enumerate exact REPL-provided globals exposed to ``role`` (zero inference)."""
    from src.repl_environment import REPLConfig, REPLEnvironment
    from src.repl_environment.tool_broker import CONTROL, EXCLUDED, bridged_tools, exposed_surface

    script_reg = None
    if include_scripts:
        from src.features import Features
        from src.registry.production import build_script_registry

        script_reg = build_script_registry(registry, Features(tools=True, scripts=True))

    repl = REPLEnvironment(
        context="",
        config=REPLConfig(),
        role=role,
        tool_registry=registry,
        script_registry=script_reg,
    )
    exposed = sorted(exposed_surface(repl))
    bridged = sorted(bridged_tools(repl).keys())
    return {
        "exposed_globals": exposed,
        "n_exposed_globals": len(exposed),
        "bridged_callable_tools": bridged,
        "n_bridged_callable_tools": len(bridged),
        "control_signals": sorted(CONTROL.keys()),
        "excluded_modules": sorted(EXCLUDED.keys()),
    }


def measure_prompt_tool_blocks() -> dict[str, dict[str, Any]]:
    """Measure char/byte/token footprint of static prompt tool blocks in ``src/prompt_builders``."""
    from src.prompt_builders.codemode_prompt import V2_TOOLS
    from src.prompt_builders.constants import (
        COMPACT_ROOT_LM_TOOLS,
        DEFAULT_ROOT_LM_TOOLS,
        VERBOSE_ROOT_LM_TOOLS,
    )

    blocks = {
        "VERBOSE_ROOT_LM_TOOLS": VERBOSE_ROOT_LM_TOOLS,
        "DEFAULT_ROOT_LM_TOOLS": DEFAULT_ROOT_LM_TOOLS,
        "COMPACT_ROOT_LM_TOOLS": COMPACT_ROOT_LM_TOOLS,
        "V2_TOOLS": V2_TOOLS,
    }
    report: dict[str, dict[str, Any]] = {}
    for label, text in blocks.items():
        utf8_bytes = len(text.encode("utf-8"))
        report[label] = {
            "chars": len(text),
            "utf8_bytes": utf8_bytes,
            "estimated_tokens": estimate_tokens(text),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
    return report


def audit_repo_tool_surface(
    repo_root: Path | None = None,
    *,
    include_scripts: bool = False,
    include_alias_roles: bool = True,
    include_tool_details: bool = False,
    cap_overrides: Mapping[str, RoleSurfaceCap] | None = None,
) -> dict[str, Any]:
    """Run full offline audit of the repository's real model-visible tool surface."""
    import logging

    root = (repo_root or _DEFAULT_REPO_ROOT).resolve()
    registry = build_repo_tool_registry(root)
    serving_roles, alias_roles, local_entries = enumerate_serving_roles(root, registry=registry)
    all_tools = registry.list_tools(role=None)
    prompt_blocks = measure_prompt_tool_blocks()

    # Silence per-tool "Unknown role ... denying access" warning spam during offline audit;
    # exact permission state is recorded explicitly in `has_explicit_permissions`.
    reg_logger = logging.getLogger("src.registry.tool_registry")
    prev_level = reg_logger.level
    reg_logger.setLevel(logging.ERROR)
    try:
        roles_to_audit = list(serving_roles)
        if include_alias_roles:
            roles_to_audit.extend(r for r in alias_roles if r not in roles_to_audit)

        per_role: dict[str, dict[str, Any]] = {}
        proposed_allowlist: dict[str, list[str]] = {}
        for role in roles_to_audit:
            role_tools = registry.list_tools(role=role)
            repl_info = enumerate_repl_surface(role, registry, include_scripts=include_scripts)
            metrics = count_role_surface(
                role,
                role_tools,
                repl_globals=repl_info["exposed_globals"],
                has_explicit_permissions=role in getattr(registry, "_permissions", {}),
            )
            cap = get_role_cap(role, overrides=cap_overrides)
            dry_run = enforce_surface_cap(
                role,
                role_tools,
                cap=cap,
                enforce=False,
                repl_globals=repl_info["exposed_globals"],
            )
            enforced_preview = enforce_surface_cap(
                role,
                role_tools,
                cap=cap,
                enforce=True,
                overflow_policy=OverflowPolicy.PRUNE,
                repl_globals=repl_info["exposed_globals"],
            )

            role_dict = metrics.to_dict(include_tool_details=include_tool_details)
            role_dict["role_kind"] = "serving_role" if role in serving_roles else "permission_alias"
            role_dict["repl_breakdown"] = {
                "n_exposed_globals": repl_info["n_exposed_globals"],
                "n_bridged_callable_tools": repl_info["n_bridged_callable_tools"],
                "control_signals": repl_info["control_signals"],
                "excluded_modules": repl_info["excluded_modules"],
            }
            role_dict["cap_dry_run"] = dry_run.to_summary_dict()
            role_dict["cap_enforced_preview"] = enforced_preview.to_summary_dict()
            per_role[role] = role_dict
            if enforced_preview.visible_count > 0:
                proposed_allowlist[role] = [_tool_name(t) for t in enforced_preview.visible_tools]
    finally:
        reg_logger.setLevel(prev_level)

    global_metrics = count_role_surface(
        "__all__",
        all_tools,
        repl_globals=(),
        has_explicit_permissions=False,
    )

    return {
        "schema": SCHEMA_VERSION,
        "task_id": "UFH14-TOOLS-1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "offline_only": True,
        "zero_live_inference": True,
        "include_scripts": include_scripts,
        "serving_roles": serving_roles,
        "alias_permission_roles": alias_roles,
        "local_model_entries_excluded": local_entries,
        "global_registry": {
            "n_total_tools": global_metrics.n_registry_tools,
            "json_bytes": global_metrics.registry_json_bytes,
            "estimated_tokens": global_metrics.registry_estimated_tokens,
            "surface_sha256": global_metrics.registry_surface_sha256,
            "categories": global_metrics.categories,
            "tool_names": [t.name for t in global_metrics.registry_tools],
        },
        "prompt_tool_blocks": prompt_blocks,
        "per_role": per_role,
        "proposed_allowlist_roles": proposed_allowlist,
    }
