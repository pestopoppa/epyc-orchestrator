#!/usr/bin/env python3
"""UFH14-TOOLS-1: Offline audit CLI for per-role model-visible tool surface.

Enumerates every serving role's real tool surface from ``orchestration/tool_registry.yaml``,
``orchestration/model_registry.yaml``, ``src/builtin_tools.py``, ``REPLEnvironment`` globals,
and ``src/prompt_builders`` static tool blocks, then emits a hygiene-clean JSON report.

Zero inference and zero live server calls.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.tools.surface_cap import (  # noqa: E402
    OverflowPolicy,
    ToolSurfaceCapExceededError,
    audit_repo_tool_surface,
    build_repo_tool_registry,
    enforce_surface_cap,
    enumerate_repl_surface,
)

_TMP_RE = re.compile(r"/tmp/")
_LONG_DIGITS_RE = re.compile(r"\b\d{12,19}\b")
_BELIEF_RE = re.compile(r"\[(?:no-)?belief:", re.IGNORECASE)


def find_hygiene_violations(payload: Any) -> list[str]:
    """Validate receipt hygiene: no /tmp/, no 12-19 digit tokens, floats <= 6 decimals, no belief tags."""
    violations: list[str] = []

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                _walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(node, float):
            if round(node, 6) != node:
                violations.append(f"float > 6 decimals at {path}: {node!r}")
        elif isinstance(node, int) and not isinstance(node, bool):
            if 10**11 <= abs(node) < 10**19:
                violations.append(f"12-19 digit integer at {path}: {node}")
        elif isinstance(node, str):
            if _TMP_RE.search(node):
                violations.append(f"forbidden /tmp/ path at {path}")
            if _LONG_DIGITS_RE.search(node):
                violations.append(f"12-19 digit token in string at {path}")
            if _BELIEF_RE.search(node):
                violations.append(f"Vidya belief tag at {path}")

    _walk(payload, "$")
    return violations


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline UFH14-TOOLS-1 per-role tool surface audit.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_REPO_ROOT,
        help="Repository root containing orchestration/ and src/ (defaults to repo root).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Optional path to write the JSON report instead of stdout only.",
    )
    parser.add_argument(
        "--include-scripts",
        action="store_true",
        help="Include ScriptRegistry REPL globals (SCRIPT, find_scripts) in enumeration.",
    )
    parser.add_argument(
        "--include-tool-details",
        action="store_true",
        help="Include per-tool byte/token/sha256 breakdown inside each role entry.",
    )
    parser.add_argument(
        "--no-aliases",
        action="store_true",
        help="Audit only canonical serving roles from model_registry.yaml.",
    )
    parser.add_argument(
        "--fail-on-overflow",
        action="store_true",
        help="Exit non-zero with fail_loud enforcement if any serving role exceeds default caps.",
    )
    parser.add_argument(
        "--skip-hygiene-check",
        action="store_true",
        help="Skip output hygiene validation (not recommended).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = audit_repo_tool_surface(
        repo_root=args.repo_root,
        include_scripts=args.include_scripts,
        include_alias_roles=not args.no_aliases,
        include_tool_details=args.include_tool_details,
    )

    if not args.skip_hygiene_check:
        violations = find_hygiene_violations(report)
        if violations:
            print(
                json.dumps({"error": "hygiene_check_failed", "violations": violations}, indent=2),
                file=sys.stderr,
            )
            return 2

    if args.fail_on_overflow:
        registry = build_repo_tool_registry(args.repo_root)
        overflow_failures: list[dict[str, Any]] = []
        for role in report["serving_roles"]:
            tools = registry.list_tools(role=role)
            repl_info = enumerate_repl_surface(
                role, registry, include_scripts=args.include_scripts
            )
            try:
                enforce_surface_cap(
                    role,
                    tools,
                    enforce=True,
                    overflow_policy=OverflowPolicy.FAIL_LOUD,
                    repl_globals=repl_info["exposed_globals"],
                )
            except ToolSurfaceCapExceededError as exc:
                overflow_failures.append({"error": str(exc), "summary": exc.report.to_summary_dict()})
        if overflow_failures:
            print(
                json.dumps(
                    {"error": "tool_surface_cap_exceeded", "failures": overflow_failures},
                    indent=2,
                ),
                file=sys.stderr,
            )
            return 1

    rendered = json.dumps(report, indent=2, sort_keys=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
