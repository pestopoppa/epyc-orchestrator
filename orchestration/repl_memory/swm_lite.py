"""SWM-lite helpers: default-OFF executable skills + restricted sandbox.

Gated by ``ORCHESTRATOR_SWM_LITE_EXECUTABLE_SKILLS=1`` (default OFF).
Skill code defines ``pre(ctx)`` and/or ``post(ctx, result)`` returning truthy to pass.
"""

from __future__ import annotations

import ast
import os
import sys
import threading
from typing import Any, Dict, Optional, Tuple

FLAG_ENV = "ORCHESTRATOR_SWM_LITE_EXECUTABLE_SKILLS"
EXECUTABLE_SKILL_TYPE = "executable"
MAX_CODE_BYTES = 8192
MAX_TRACE_EVENTS = 200_000

_SAFE_BUILTIN_NAMES = (
    "abs all any bool dict enumerate float int isinstance len list max min range "
    "reversed round set sorted str sum tuple zip True False None ValueError TypeError "
    "KeyError IndexError Exception"
).split()


class SandboxError(RuntimeError):
    """Raised when skill code is rejected or fails inside the sandbox."""


def executable_skills_enabled() -> bool:
    return os.environ.get(FLAG_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _safe_builtins() -> Dict[str, Any]:
    import builtins

    return {n: getattr(builtins, n) for n in _SAFE_BUILTIN_NAMES if hasattr(builtins, n)}


def validate_code(code: str) -> ast.AST:
    """Static gate: size cap, no imports, no dunder access, no exec-ish names."""
    if len(code.encode("utf-8")) > MAX_CODE_BYTES:
        raise SandboxError("skill code exceeds byte budget")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SandboxError(f"syntax error: {exc}") from exc
    banned = {"exec", "eval", "compile", "open", "__import__", "globals", "locals",
              "getattr", "setattr", "delattr", "vars", "input", "breakpoint"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise SandboxError("imports/global statements are not allowed")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise SandboxError(f"private/dunder attribute '{node.attr}' not allowed")
        if isinstance(node, ast.Name) and (node.id in banned or node.id.startswith("__")):
            raise SandboxError(f"name '{node.id}' not allowed")
    return tree


def _call_with_budget(fn, args: Tuple[Any, ...]) -> Any:
    """Run fn with a trace-based step budget (aborts runaway loops)."""
    count = [0]

    def tracer(frame, event, arg):
        count[0] += 1
        if count[0] > MAX_TRACE_EVENTS:
            raise SandboxError("step budget exceeded")
        return tracer

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        return fn(*args)
    finally:
        sys.settrace(old)


def run_skill_hook(code: str, hook: str, *args: Any, enabled: Optional[bool] = None) -> Any:
    """Execute ``hook`` ('pre'|'post') from skill ``code`` in the restricted sandbox.

    Refuses (SandboxError) unless the feature flag is on. Returns the hook's value;
    a missing hook returns True (vacuous pass).
    """
    if not (executable_skills_enabled() if enabled is None else enabled):
        raise SandboxError("executable skills disabled (flag off)")
    if hook not in ("pre", "post"):
        raise SandboxError(f"unknown hook {hook!r}")
    tree = validate_code(code)
    ns: Dict[str, Any] = {"__builtins__": _safe_builtins()}
    try:
        exec(compile(tree, "<swm_skill>", "exec"), ns)  # noqa: S102 - restricted globals, AST-gated
        fn = ns.get(hook)
        if fn is None:
            return True
        box: Dict[str, Any] = {}

        def _run() -> None:
            try:
                box["v"] = _call_with_budget(fn, args)
            except BaseException as e:  # noqa: BLE001
                box["e"] = e

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        t.join(5.0)
        if t.is_alive():
            raise SandboxError("hook timed out")
        if "e" in box:
            raise box["e"]
        return box["v"]
    except SandboxError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise SandboxError(f"hook {hook} failed: {exc}") from exc


def make_memap_verifier(code: str, enabled: Optional[bool] = None):
    """Wrap a skill's ``pre`` hook as a MemAP verify-stage callable.

    Returns None when the flag is off (caller keeps its default behaviour).
    Sandbox errors fail closed (candidate rejected, never executed).
    """
    if not (executable_skills_enabled() if enabled is None else enabled):
        return None

    def _verify(action: str, ctx: Any) -> bool:
        try:
            return bool(run_skill_hook(code, "pre", {"action": action, "context": ctx}, enabled=True))
        except SandboxError:
            return False

    return _verify
