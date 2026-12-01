"""D-c1 paired resume-preamble sizing and post-resume re-derivation telemetry.

Zero-inference measurement helper for evaluating D-c / D-c1
(``handoffs/active/repl-session-memory-maturity.md`` / ``memory-program.md``):

1. Paired rendered-preamble sizing:
   (a) current prose summary preamble chars / tokens_est, vs
   (b) counterfactual code-log preamble chars / tokens_est (``delta_tokens``, ``ratio``).
2. Post-resume re-derivation attribution:
   (c) repeat ``grep`` / ``read_file`` / ``peek`` / symbol-inspection actions
       targeting paths, patterns, or symbols already present in the pre-resume
       ``code_log`` and dropped by the prose summary (vs genuinely new work or
       targets still visible in the prose summary).
3. Durable append-only JSONL emission (``schema: epyc.session.dc1_resume_telemetry.v1``),
   strictly gated behind default-``False`` ``features().dc1_resume_preamble_telemetry``.
4. Read-only ``summarize_dc1_telemetry(...)`` evaluator implementing the exact
   D-c1 decision rule: ``re_derivation_cost > code_log_preamble_cost`` ->
   ``DESIGN_DC_CODE_LOG_RESUME`` vs ``CLOSE_DC_NEGLIGIBLE``.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import posixpath
import re
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

logger = logging.getLogger(__name__)

DC1_TELEMETRY_SCHEMA = "epyc.session.dc1_resume_telemetry.v1"
DC1_TELEMETRY_PATH_ENV = "ORCHESTRATOR_DC1_RESUME_TELEMETRY_PATH"
DEFAULT_TOKEN_CHARS = 4

DECISION_DESIGN_CODE_LOG = "DESIGN_DC_CODE_LOG_RESUME"
DECISION_CLOSE_NEGLIGIBLE = "CLOSE_DC_NEGLIGIBLE"

_WRITE_LOCK = threading.Lock()

_READ_FILE_FUNCS = frozenset({"read_file", "peek", "file_info", "list_dir", "archive_file", "open"})
_GREP_FUNCS = frozenset({"grep", "peek_grep", "grep_history", "archive_search"})
_SYMBOL_INSPECT_FUNCS = frozenset(
    {"code_search", "doc_search", "dir", "help", "vars", "type", "getattr", "hasattr", "callable"}
)

_IGNORED_SYMBOLS = frozenset(
    {
        "True",
        "False",
        "None",
        "len",
        "str",
        "int",
        "float",
        "bool",
        "list",
        "dict",
        "set",
        "tuple",
        "range",
        "enumerate",
        "zip",
        "sorted",
        "sum",
        "min",
        "max",
        "any",
        "all",
        "print",
        "repr",
        "isinstance",
        "issubclass",
        "open",
        "dir",
        "help",
        "vars",
        "type",
        "getattr",
        "hasattr",
        "callable",
        "peek",
        "read_file",
        "grep",
        "peek_grep",
        "grep_history",
        "file_info",
        "list_dir",
        "code_search",
        "doc_search",
        "archive_file",
        "archive_search",
        "FINAL",
        "FINAL_VAR",
        "STUCK",
        "remember",
        "context",
        "artifacts",
    }
)

_PATH_EXT_RE = re.compile(
    r"(?:^|/)[A-Za-z0-9_.\-/]+\.(?:py|pyi|md|txt|json|jsonl|yaml|yml|toml|cfg|ini|sh|cpp|c|h|hpp|ts|tsx|js|jsx|rs|go|sql|csv|log)$"
)
_IDENT_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
_CALL_FALLBACK_RE = re.compile(
    r"\b(read_file|peek_grep|peek|grep_history|grep|file_info|list_dir|code_search|doc_search|dir|help|getattr|hasattr|vars|type)\s*\(([^)\n]*)\)?"
)
_QUOTED_STR_RE = re.compile(r"""(['"])((?:\\.|(?!\1).)+)\1""")


def _est_tokens(chars: int) -> int:
    return max(0, int(chars)) // DEFAULT_TOKEN_CHARS


def _est_step_tokens(code: str) -> int:
    stripped = (code or "").strip()
    if not stripped:
        return 0
    return max(1, len(stripped) // DEFAULT_TOKEN_CHARS)


def _normalize_path(raw: str) -> str:
    value = raw.strip().strip("\"'")
    if not value:
        return ""
    norm = posixpath.normpath(value.replace("\\", "/"))
    if norm == ".":
        return ""
    return norm


def _looks_like_path(text: str) -> bool:
    if not text or len(text) > 512 or "\n" in text or " " in text.strip():
        return False
    cleaned = text.strip()
    if "/" in cleaned and not cleaned.startswith(("http://", "https://")):
        return True
    return bool(_PATH_EXT_RE.search(cleaned))


def _paths_match(candidate: str, target: str) -> bool:
    c = _normalize_path(candidate)
    t = _normalize_path(target)
    if not c or not t:
        return False
    if c == t:
        return True
    # Match relative subpaths (e.g. src/session/models.py vs /repo/src/session/models.py)
    if "/" in c and t.endswith("/" + c):
        return True
    if "/" in t and c.endswith("/" + t):
        return True
    return False


def _symbol_tokens_from_pattern(pattern: str) -> set[str]:
    out: set[str] = set()
    for tok in _IDENT_TOKEN_RE.findall(pattern or ""):
        if tok not in _IGNORED_SYMBOLS and not tok.startswith("_"):
            out.add(tok)
    return out


def _string_literal(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _kwarg_map(call: ast.Call) -> dict[str, ast.AST]:
    return {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}


def _symbol_from_expr(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


@dataclass(frozen=True)
class PairedPreambleSizing:
    """Paired rendered-preamble measurement comparing prose vs code_log."""

    prose_chars: int
    prose_tokens_est: int
    code_log_chars: int
    code_log_tokens_est: int
    delta_chars: int
    delta_tokens: int
    ratio: float | None
    code_log_steps: int
    code_log_steps_ok: int
    code_log_steps_failed: int
    code_log_steps_elided: int
    code_log_raw_chars: int
    code_log_metrics_rendered_chars: int
    code_log_metrics_rendered_tokens_est: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CodeInventory:
    """Paths, search patterns, and symbols observed in a code_log."""

    paths: frozenset[str] = frozenset()
    patterns: frozenset[str] = frozenset()
    symbols: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ExtractedAction:
    """One inspection action extracted from a code_log step."""

    step: int
    kind: str  # "read_file" | "grep" | "symbol_inspect"
    tool: str
    code: str
    paths: tuple[str, ...] = ()
    patterns: tuple[str, ...] = ()
    symbols: tuple[str, ...] = ()
    result_tokens_est: int = 0


@dataclass(frozen=True)
class ReDerivationAttributionItem:
    """Attribution verdict for one post-resume inspection action."""

    step: int
    kind: str
    tool: str
    targets: list[str]
    matched_pre_targets: list[str]
    visible_in_prose: bool
    dropped_by_prose: bool
    is_rederivation: bool
    attribution: str  # "dropped_by_prose" | "present_in_prose_still_rechecked" | "new_work"
    code_tokens_est: int
    result_tokens_est: int
    total_tokens_est: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PostResumeAttribution:
    """Aggregated post-resume re-derivation attribution for one resumed session turn."""

    post_steps_count: int
    post_inspection_actions_count: int
    re_derivation_actions_count: int
    re_derivation_visible_repeat_count: int
    re_derivation_new_actions_count: int
    re_derivation_code_tokens_est: int
    re_derivation_result_tokens_est: int
    re_derivation_tokens_est: int
    re_derivation_visible_repeat_tokens_est: int
    pre_paths_count: int
    pre_symbols_count: int
    dropped_paths_count: int
    dropped_symbols_count: int
    attributions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_dc1_telemetry_path(explicit_path: Path | str | None = None) -> Path:
    """Resolve the append-only JSONL telemetry path for D-c1."""
    if explicit_path is not None:
        return Path(explicit_path)
    override = os.environ.get(DC1_TELEMETRY_PATH_ENV, "").strip()
    if override:
        return Path(override)
    try:
        from src.config import get_config

        return get_config().paths.log_dir / "dc1_resume_telemetry.jsonl"
    except Exception:
        return Path("logs/dc1_resume_telemetry.jsonl")


def render_code_log_preamble(
    code_log: Sequence[Mapping[str, Any]] | None,
    *,
    code_log_metrics: Mapping[str, Any] | None = None,
) -> str:
    """Render the counterfactual code-log preamble (measurement only, never injected)."""
    entries = list(code_log or [])
    if not entries:
        return ""
    metrics = dict(code_log_metrics or {})
    elided = int(metrics.get("steps_elided", 0) or 0)
    header = "## Previous REPL Code Log"
    if elided > 0:
        header += f" ({elided} earlier steps elided)"
    lines = [header]
    for entry in entries:
        code = str(entry.get("code", "") or "")
        if entry.get("ok", True):
            if code:
                lines.append(code)
        else:
            first = code.splitlines()[0] if code else ""
            step_num = entry.get("step", "?")
            lines.append(f"# [failed step {step_num}] {first}")
    return "\n".join(lines)


def _derive_code_log_metrics(
    code_log: Sequence[Mapping[str, Any]] | None,
    provided_metrics: Mapping[str, Any] | None,
) -> dict[str, int]:
    entries = list(code_log or [])
    if provided_metrics:
        return {
            "steps": int(provided_metrics.get("steps", len(entries)) or 0),
            "steps_ok": int(
                provided_metrics.get("steps_ok", sum(1 for e in entries if e.get("ok"))) or 0
            ),
            "steps_failed": int(
                provided_metrics.get("steps_failed", sum(1 for e in entries if not e.get("ok")))
                or 0
            ),
            "steps_elided": int(provided_metrics.get("steps_elided", 0) or 0),
            "raw_chars": int(
                provided_metrics.get("raw_chars", sum(int(e.get("chars", 0) or 0) for e in entries))
                or 0
            ),
            "rendered_chars": int(provided_metrics.get("rendered_chars", 0) or 0),
            "rendered_tokens_est": int(provided_metrics.get("rendered_tokens_est", 0) or 0),
        }
    ok_steps = [e for e in entries if e.get("ok")]
    failed_steps = [e for e in entries if not e.get("ok")]
    rendered = sum(len(str(e.get("code", "") or "")) for e in ok_steps)
    rendered += sum(len(str(e.get("code", "") or "")) + 24 for e in failed_steps)
    return {
        "steps": len(entries),
        "steps_ok": len(ok_steps),
        "steps_failed": len(failed_steps),
        "steps_elided": 0,
        "raw_chars": sum(int(e.get("chars", len(str(e.get("code", "") or ""))) or 0) for e in entries),
        "rendered_chars": rendered,
        "rendered_tokens_est": _est_tokens(rendered),
    }


def compute_paired_preamble_sizing(
    prose_preamble: str,
    code_log: Sequence[Mapping[str, Any]] | None,
    *,
    code_log_metrics: Mapping[str, Any] | None = None,
) -> PairedPreambleSizing:
    """Compute paired rendered-preamble sizes for prose vs counterfactual code_log."""
    prose_text = prose_preamble or ""
    prose_chars = len(prose_text)
    prose_tokens = _est_tokens(prose_chars)

    metrics = _derive_code_log_metrics(code_log, code_log_metrics)
    rendered = render_code_log_preamble(code_log, code_log_metrics=metrics)
    code_log_chars = len(rendered)
    if code_log_chars == 0 and metrics["steps"] > 0 and metrics["rendered_chars"] > 0:
        code_log_chars = metrics["rendered_chars"]
    code_log_tokens = _est_tokens(code_log_chars)

    delta_chars = code_log_chars - prose_chars
    delta_tokens = code_log_tokens - prose_tokens
    if prose_tokens > 0:
        ratio: float | None = round(code_log_tokens / prose_tokens, 4)
    elif code_log_tokens == 0:
        ratio = 1.0
    else:
        ratio = None

    return PairedPreambleSizing(
        prose_chars=prose_chars,
        prose_tokens_est=prose_tokens,
        code_log_chars=code_log_chars,
        code_log_tokens_est=code_log_tokens,
        delta_chars=delta_chars,
        delta_tokens=delta_tokens,
        ratio=ratio,
        code_log_steps=metrics["steps"],
        code_log_steps_ok=metrics["steps_ok"],
        code_log_steps_failed=metrics["steps_failed"],
        code_log_steps_elided=metrics["steps_elided"],
        code_log_raw_chars=metrics["raw_chars"],
        code_log_metrics_rendered_chars=metrics["rendered_chars"],
        code_log_metrics_rendered_tokens_est=metrics["rendered_tokens_est"],
    )


def _extract_call_action(
    call: ast.Call,
    *,
    step_num: int,
    code: str,
    result_tokens_est: int = 0,
) -> ExtractedAction | None:
    callee = _symbol_from_expr(call.func)
    if not callee:
        return None
    full_callee = callee
    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
        if call.func.value.id == "inspect":
            full_callee = f"inspect.{callee}"

    kwargs = _kwarg_map(call)
    paths: list[str] = []
    patterns: list[str] = []
    symbols: list[str] = []

    if full_callee.startswith("inspect.") or callee in _SYMBOL_INSPECT_FUNCS:
        kind = "symbol_inspect"
        if callee in ("code_search", "doc_search"):
            q_node = kwargs.get("query") or (call.args[0] if call.args else None)
            q_val = _string_literal(q_node)
            if q_val:
                patterns.append(q_val)
                symbols.extend(sorted(_symbol_tokens_from_pattern(q_val)))
        else:
            if call.args:
                sym = _symbol_from_expr(call.args[0])
                if sym and sym not in _IGNORED_SYMBOLS and not sym.startswith("_"):
                    symbols.append(sym)
            if callee in ("getattr", "hasattr") and len(call.args) >= 2:
                attr_val = _string_literal(call.args[1])
                if attr_val and attr_val not in _IGNORED_SYMBOLS:
                    symbols.append(attr_val)
            for key in ("name", "attr", "symbol"):
                lit = _string_literal(kwargs.get(key))
                if lit:
                    symbols.append(lit)
        return ExtractedAction(
            step=step_num,
            kind=kind,
            tool=full_callee,
            code=code,
            paths=tuple(dict.fromkeys(paths)),
            patterns=tuple(dict.fromkeys(patterns)),
            symbols=tuple(dict.fromkeys(symbols)),
            result_tokens_est=result_tokens_est,
        )

    if callee in _GREP_FUNCS:
        kind = "grep"
        if callee == "peek_grep":
            p_node = kwargs.get("file_path") or kwargs.get("path") or (
                call.args[0] if len(call.args) >= 1 else None
            )
            pat_node = kwargs.get("pattern") or (call.args[1] if len(call.args) >= 2 else None)
        else:
            pat_node = kwargs.get("pattern") or (call.args[0] if len(call.args) >= 1 else None)
            p_node = kwargs.get("file_path") or kwargs.get("path") or (
                call.args[1] if len(call.args) >= 2 else None
            )
        pat_val = _string_literal(pat_node)
        if pat_val:
            patterns.append(pat_val)
            symbols.extend(sorted(_symbol_tokens_from_pattern(pat_val)))
        p_val = _string_literal(p_node)
        if p_val:
            norm = _normalize_path(p_val)
            if norm:
                paths.append(norm)
        return ExtractedAction(
            step=step_num,
            kind=kind,
            tool=callee,
            code=code,
            paths=tuple(dict.fromkeys(paths)),
            patterns=tuple(dict.fromkeys(patterns)),
            symbols=tuple(dict.fromkeys(symbols)),
            result_tokens_est=result_tokens_est,
        )

    if callee in _READ_FILE_FUNCS:
        kind = "read_file"
        p_node = kwargs.get("file_path") or kwargs.get("path")
        if p_node is None:
            if callee == "peek":
                if call.args and _string_literal(call.args[0]) is not None:
                    p_node = call.args[0]
                elif len(call.args) >= 2 and _string_literal(call.args[1]) is not None:
                    p_node = call.args[1]
            elif call.args:
                p_node = call.args[0]
        p_val = _string_literal(p_node)
        if p_val:
            norm = _normalize_path(p_val)
            if norm:
                paths.append(norm)
        return ExtractedAction(
            step=step_num,
            kind=kind,
            tool=callee,
            code=code,
            paths=tuple(dict.fromkeys(paths)),
            patterns=(),
            symbols=(),
            result_tokens_est=result_tokens_est,
        )

    return None


def _extract_actions_regex_fallback(
    code: str,
    *,
    step_num: int,
    result_tokens_est: int = 0,
) -> list[ExtractedAction]:
    actions: list[ExtractedAction] = []
    for match in _CALL_FALLBACK_RE.finditer(code or ""):
        tool = match.group(1)
        arg_text = match.group(2)
        quoted = [m.group(2) for m in _QUOTED_STR_RE.finditer(arg_text)]
        paths = tuple(_normalize_path(q) for q in quoted if _looks_like_path(q))
        if tool in _GREP_FUNCS:
            patterns = tuple(q for q in quoted if not _looks_like_path(q))
            symbols = tuple(
                sorted({tok for pat in patterns for tok in _symbol_tokens_from_pattern(pat)})
            )
            actions.append(
                ExtractedAction(
                    step=step_num,
                    kind="grep",
                    tool=tool,
                    code=code,
                    paths=paths,
                    patterns=patterns,
                    symbols=symbols,
                    result_tokens_est=result_tokens_est,
                )
            )
        elif tool in _READ_FILE_FUNCS:
            if not paths and quoted:
                norm = _normalize_path(quoted[0])
                paths = (norm,) if norm else ()
            actions.append(
                ExtractedAction(
                    step=step_num,
                    kind="read_file",
                    tool=tool,
                    code=code,
                    paths=paths,
                    result_tokens_est=result_tokens_est,
                )
            )
        else:
            symbols = tuple(
                tok
                for tok in _IDENT_TOKEN_RE.findall(arg_text)
                if tok not in _IGNORED_SYMBOLS and not tok.startswith("_")
            )
            patterns = tuple(quoted)
            actions.append(
                ExtractedAction(
                    step=step_num,
                    kind="symbol_inspect",
                    tool=tool,
                    code=code,
                    paths=paths,
                    patterns=patterns,
                    symbols=symbols,
                    result_tokens_est=result_tokens_est,
                )
            )
    return actions


def extract_step_actions(entry: Mapping[str, Any]) -> list[ExtractedAction]:
    """Extract read_file / grep / symbol-inspection actions from one code_log entry."""
    code = str(entry.get("code", "") or "")
    if not code.strip():
        return []
    step_num = int(entry.get("step", 0) or 0)
    result_tokens = int(entry.get("result_tokens_est", 0) or 0)
    if result_tokens == 0 and entry.get("result_chars"):
        result_tokens = _est_tokens(int(entry.get("result_chars", 0) or 0))

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return _extract_actions_regex_fallback(
            code, step_num=step_num, result_tokens_est=result_tokens
        )

    actions: list[ExtractedAction] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            act = _extract_call_action(
                node, step_num=step_num, code=code, result_tokens_est=result_tokens
            )
            if act is not None and (act.paths or act.patterns or act.symbols):
                actions.append(act)
    return actions


def extract_code_inventory(code_log: Sequence[Mapping[str, Any]] | None) -> CodeInventory:
    """Extract all pre-resume file paths, grep patterns, and defined/inspected symbols."""
    paths: set[str] = set()
    patterns: set[str] = set()
    symbols: set[str] = set()

    for entry in code_log or []:
        code = str(entry.get("code", "") or "")
        if not code.strip():
            continue
        for act in extract_step_actions(entry):
            paths.update(act.paths)
            patterns.update(act.patterns)
            symbols.update(act.symbols)

        try:
            tree = ast.parse(code)
        except SyntaxError:
            for m in _QUOTED_STR_RE.finditer(code):
                if _looks_like_path(m.group(2)):
                    norm = _normalize_path(m.group(2))
                    if norm:
                        paths.add(norm)
            continue

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not node.name.startswith("_") and node.name not in _IGNORED_SYMBOLS:
                    symbols.add(node.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        if not target.id.startswith("_") and target.id not in _IGNORED_SYMBOLS:
                            symbols.add(target.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if not node.target.id.startswith("_") and node.target.id not in _IGNORED_SYMBOLS:
                    symbols.add(node.target.id)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if _looks_like_path(node.value):
                    norm = _normalize_path(node.value)
                    if norm:
                        paths.add(norm)

    return CodeInventory(
        paths=frozenset(p for p in paths if p),
        patterns=frozenset(p for p in patterns if p),
        symbols=frozenset(s for s in symbols if s),
    )


def _is_target_visible_in_prose(target: str, *, kind: str, prose_preamble: str) -> bool:
    if not prose_preamble or not target:
        return False
    if kind == "path":
        norm = _normalize_path(target)
        if norm and norm in prose_preamble:
            return True
        for m in _QUOTED_STR_RE.finditer(prose_preamble):
            if _paths_match(m.group(2), target):
                return True
        # Also check whitespace-delimited path tokens in prose (e.g. "- src/foo.py (10 pages)")
        for tok in prose_preamble.split():
            cleaned = tok.strip(".,:;()[]`\"'")
            if ("/" in cleaned or "." in cleaned) and _paths_match(cleaned, target):
                return True
        return False
    if kind == "symbol":
        if f"`{target}`" in prose_preamble:
            return True
        return bool(re.search(rf"\b{re.escape(target)}\b", prose_preamble))
    # pattern
    return target in prose_preamble


def split_post_resume_code_log(
    pre_code_log: Sequence[Mapping[str, Any]] | None,
    current_code_log: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Return only steps executed AFTER resume, surviving CODE_LOG_MAX_STEPS elision."""
    pre = list(pre_code_log or [])
    cur = [dict(e) for e in (current_code_log or [])]
    if not pre:
        return cur
    pre_steps = [int(e["step"]) for e in pre if isinstance(e.get("step"), int)]
    cur_steps = [e.get("step") for e in cur]
    if pre_steps and all(isinstance(s, int) for s in cur_steps):
        max_pre_step = max(pre_steps)
        # Normal monotonic step progression: steps > max_pre_step are post-resume.
        if any(int(s) > max_pre_step for s in cur_steps):
            return [e for e in cur if int(e["step"]) > max_pre_step]
    # Fallback when step numbers were omitted or equal: slice past pre length.
    if len(cur) >= len(pre):
        return cur[len(pre) :]
    return cur


def _match_exploration_event_tokens(
    action: ExtractedAction,
    exploration_events: Sequence[Any] | None,
) -> int:
    if action.result_tokens_est > 0:
        return action.result_tokens_est
    if not exploration_events:
        return 0
    matched_tokens = 0
    for ev in exploration_events:
        if isinstance(ev, Mapping):
            fn = str(ev.get("function", "") or "")
            args = ev.get("args") or {}
            tok_est = int(ev.get("token_estimate", 0) or 0)
            res_size = int(ev.get("result_size", 0) or 0)
        else:
            fn = str(getattr(ev, "function", "") or "")
            args = getattr(ev, "args", {}) or {}
            tok_est = int(getattr(ev, "token_estimate", 0) or 0)
            res_size = int(getattr(ev, "result_size", 0) or 0)
        if fn != action.tool:
            continue
        ev_path = str(args.get("file_path", "") or "")
        ev_pat = str(args.get("pattern", "") or "")
        path_ok = bool(ev_path and any(_paths_match(ev_path, p) for p in action.paths))
        pat_ok = bool(ev_pat and ev_pat in action.patterns)
        if path_ok or pat_ok:
            matched_tokens = max(matched_tokens, tok_est or _est_tokens(res_size))
    return matched_tokens


def attribute_post_resume_rederivation(
    prose_preamble: str,
    pre_code_log: Sequence[Mapping[str, Any]] | None,
    post_code_log: Sequence[Mapping[str, Any]] | None,
    *,
    post_exploration_events: Sequence[Any] | None = None,
    max_items: int = 50,
) -> PostResumeAttribution:
    """Attribute post-resume inspection actions against pre-resume code_log vs prose."""
    inv = extract_code_inventory(pre_code_log)
    dropped_paths = {
        p for p in inv.paths if not _is_target_visible_in_prose(p, kind="path", prose_preamble=prose_preamble)
    }
    dropped_symbols = {
        s
        for s in inv.symbols
        if not _is_target_visible_in_prose(s, kind="symbol", prose_preamble=prose_preamble)
    }

    post_steps = list(post_code_log or [])
    items: list[ReDerivationAttributionItem] = []
    rederiv_dropped_count = 0
    rederiv_visible_count = 0
    new_actions_count = 0
    rederiv_code_tokens = 0
    rederiv_result_tokens = 0
    rederiv_visible_tokens = 0

    for entry in post_steps:
        actions = extract_step_actions(entry)
        for act in actions:
            targets: list[str] = []
            matched_pre: list[str] = []
            any_dropped = False
            any_visible = False

            for p in act.paths:
                targets.append(p)
                if any(_paths_match(p, pre_p) for pre_p in inv.paths):
                    matched_pre.append(p)
                    if _is_target_visible_in_prose(p, kind="path", prose_preamble=prose_preamble):
                        any_visible = True
                    else:
                        any_dropped = True

            for pat in act.patterns:
                targets.append(pat)
                if pat in inv.patterns or pat in inv.symbols:
                    matched_pre.append(pat)
                    kind = "symbol" if pat in inv.symbols else "pattern"
                    if _is_target_visible_in_prose(pat, kind=kind, prose_preamble=prose_preamble):
                        any_visible = True
                    else:
                        any_dropped = True

            for sym in act.symbols:
                if sym not in targets:
                    targets.append(sym)
                if sym in inv.symbols and sym not in matched_pre:
                    matched_pre.append(sym)
                    if _is_target_visible_in_prose(sym, kind="symbol", prose_preamble=prose_preamble):
                        any_visible = True
                    else:
                        any_dropped = True

            code_tokens = _est_step_tokens(act.code)
            res_tokens = _match_exploration_event_tokens(act, post_exploration_events)
            total_tokens = code_tokens + res_tokens

            if matched_pre and any_dropped:
                is_rederivation = True
                attribution = "dropped_by_prose"
                rederiv_dropped_count += 1
                rederiv_code_tokens += code_tokens
                rederiv_result_tokens += res_tokens
            elif matched_pre:
                is_rederivation = True
                attribution = "present_in_prose_still_rechecked"
                rederiv_visible_count += 1
                rederiv_visible_tokens += total_tokens
            else:
                is_rederivation = False
                attribution = "new_work"
                new_actions_count += 1

            items.append(
                ReDerivationAttributionItem(
                    step=act.step,
                    kind=act.kind,
                    tool=act.tool,
                    targets=list(dict.fromkeys(targets)),
                    matched_pre_targets=list(dict.fromkeys(matched_pre)),
                    visible_in_prose=bool(matched_pre and any_visible and not any_dropped),
                    dropped_by_prose=bool(matched_pre and any_dropped),
                    is_rederivation=is_rederivation,
                    attribution=attribution,
                    code_tokens_est=code_tokens,
                    result_tokens_est=res_tokens,
                    total_tokens_est=total_tokens,
                )
            )

    return PostResumeAttribution(
        post_steps_count=len(post_steps),
        post_inspection_actions_count=len(items),
        re_derivation_actions_count=rederiv_dropped_count,
        re_derivation_visible_repeat_count=rederiv_visible_count,
        re_derivation_new_actions_count=new_actions_count,
        re_derivation_code_tokens_est=rederiv_code_tokens,
        re_derivation_result_tokens_est=rederiv_result_tokens,
        re_derivation_tokens_est=rederiv_code_tokens + rederiv_result_tokens,
        re_derivation_visible_repeat_tokens_est=rederiv_visible_tokens,
        pre_paths_count=len(inv.paths),
        pre_symbols_count=len(inv.symbols),
        dropped_paths_count=len(dropped_paths),
        dropped_symbols_count=len(dropped_symbols),
        attributions=[item.to_dict() for item in items[:max_items]],
    )


def _telemetry_enabled() -> bool:
    try:
        from src.features import features

        return bool(features().dc1_resume_preamble_telemetry)
    except Exception:
        return False


def emit_dc1_telemetry_record(
    record: Mapping[str, Any],
    *,
    jsonl_path: Path | str | None = None,
) -> bool:
    """Append one schema-stamped telemetry record if dc1_resume_preamble_telemetry is ON.

    Returns True if written, False if gated OFF or skipped on error.
    """
    if not _telemetry_enabled():
        return False

    path = get_dc1_telemetry_path(jsonl_path)
    payload = dict(record)
    payload.setdefault("schema", DC1_TELEMETRY_SCHEMA)
    payload.setdefault("ts", datetime.now(timezone.utc).isoformat())

    try:
        line = json.dumps(payload, sort_keys=True, default=str) + "\n"
        with _WRITE_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
        return True
    except Exception as exc:
        logger.debug("D-c1 telemetry write skipped (%s): %s", path, exc)
        return False


def record_resume_preamble_event(
    resume_context: Any,
    *,
    jsonl_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Measure paired prose-vs-code-log preamble sizes at resume and emit JSONL when ON."""
    if not _telemetry_enabled():
        return None

    checkpoint = getattr(resume_context, "checkpoint", None)
    prose_preamble = str(getattr(resume_context, "context_summary", "") or "")
    code_log = list(getattr(checkpoint, "code_log", []) or []) if checkpoint else []
    code_log_metrics = dict(getattr(checkpoint, "code_log_metrics", {}) or {}) if checkpoint else {}
    sizing = compute_paired_preamble_sizing(
        prose_preamble, code_log, code_log_metrics=code_log_metrics
    )
    inv = extract_code_inventory(code_log)
    dropped_paths = [
        p for p in inv.paths if not _is_target_visible_in_prose(p, kind="path", prose_preamble=prose_preamble)
    ]
    dropped_symbols = [
        s for s in inv.symbols if not _is_target_visible_in_prose(s, kind="symbol", prose_preamble=prose_preamble)
    ]

    session = getattr(resume_context, "session", None)
    record: dict[str, Any] = {
        "schema": DC1_TELEMETRY_SCHEMA,
        "event_type": "resume_preamble",
        "ts": datetime.now(timezone.utc).isoformat(),
        "session_id": getattr(session, "id", None),
        "checkpoint_id": getattr(checkpoint, "id", None),
        **sizing.to_dict(),
        "pre_paths_count": len(inv.paths),
        "pre_symbols_count": len(inv.symbols),
        "dropped_paths_count": len(dropped_paths),
        "dropped_symbols_count": len(dropped_symbols),
    }
    emit_dc1_telemetry_record(record, jsonl_path=jsonl_path)
    return record


def record_post_resume_attribution(
    *,
    session_id: str,
    prose_preamble: str,
    pre_code_log: Sequence[Mapping[str, Any]] | None,
    post_code_log: Sequence[Mapping[str, Any]] | None,
    pre_code_log_metrics: Mapping[str, Any] | None = None,
    post_exploration_events: Sequence[Any] | None = None,
    checkpoint_id: str | None = None,
    task_id: str | None = None,
    jsonl_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Compute paired sizing + post-resume re-derivation attribution and emit JSONL when ON."""
    if not _telemetry_enabled():
        return None

    sizing = compute_paired_preamble_sizing(
        prose_preamble, pre_code_log, code_log_metrics=pre_code_log_metrics
    )
    attribution = attribute_post_resume_rederivation(
        prose_preamble,
        pre_code_log,
        post_code_log,
        post_exploration_events=post_exploration_events,
    )
    record: dict[str, Any] = {
        "schema": DC1_TELEMETRY_SCHEMA,
        "event_type": "post_resume_attribution",
        "ts": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "task_id": task_id,
        "checkpoint_id": checkpoint_id,
        **sizing.to_dict(),
        **attribution.to_dict(),
    }
    emit_dc1_telemetry_record(record, jsonl_path=jsonl_path)
    return record


def build_prose_preamble_for_checkpoint(
    session_store: Any,
    session_id: str,
    checkpoint: Any,
) -> str:
    """Render current prose resume summary without mutating state or hashing files."""
    if session_store is not None and hasattr(session_store, "get_session"):
        try:
            session = session_store.get_session(session_id)
        except Exception:
            session = None
        if session is not None:
            from src.session.models import ResumeContext

            try:
                documents = session_store.get_documents(session_id)
            except Exception:
                documents = []
            try:
                findings = session_store.get_findings(session_id)
            except Exception:
                findings = []
            ctx = ResumeContext(
                session=session,
                documents=list(documents or []),
                findings=list(findings or []),
                document_changes=[],
                warnings=[],
                context_summary="",
                checkpoint=checkpoint,
            )
            return ctx.format_for_injection()
    return ""


def _read_dc1_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("schema") == DC1_TELEMETRY_SCHEMA:
                records.append(obj)
    return records


def summarize_dc1_telemetry(
    jsonl_path: Path | str | None = None,
    *,
    records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Read-only D-c1 evaluator implementing the exact D-c1 decision rule.

    Decision rule (``memory-program.md:211-224``):
      ``re_derivation_cost > code_log_preamble_cost`` -> ``DESIGN_DC_CODE_LOG_RESUME``
      otherwise -> ``CLOSE_DC_NEGLIGIBLE``
    """
    rows = (
        [dict(r) for r in records if isinstance(r, Mapping)]
        if records is not None
        else _read_dc1_jsonl(get_dc1_telemetry_path(jsonl_path))
    )

    preamble_rows = [r for r in rows if r.get("event_type") == "resume_preamble"]
    attribution_rows = [
        r for r in rows if r.get("event_type") in ("post_resume_attribution", "resume_cycle")
    ]
    sizing_rows = attribution_rows if attribution_rows else preamble_rows

    total_prose_tokens = sum(int(r.get("prose_tokens_est", 0) or 0) for r in sizing_rows)
    code_log_preamble_cost = sum(int(r.get("code_log_tokens_est", 0) or 0) for r in sizing_rows)
    re_derivation_cost = sum(int(r.get("re_derivation_tokens_est", 0) or 0) for r in attribution_rows)
    visible_repeat_cost = sum(
        int(r.get("re_derivation_visible_repeat_tokens_est", 0) or 0) for r in attribution_rows
    )

    ratios = [
        float(r["ratio"])
        for r in sizing_rows
        if r.get("ratio") is not None and isinstance(r.get("ratio"), (int, float))
    ]
    deltas = [int(r.get("delta_tokens", 0) or 0) for r in sizing_rows]

    decision = (
        DECISION_DESIGN_CODE_LOG
        if re_derivation_cost > code_log_preamble_cost
        else DECISION_CLOSE_NEGLIGIBLE
    )

    return {
        "schema": DC1_TELEMETRY_SCHEMA,
        "record_count": len(rows),
        "resume_preamble_events": len(preamble_rows),
        "attribution_events": len(attribution_rows),
        "has_attribution_samples": len(attribution_rows) > 0,
        "total_prose_tokens_est": total_prose_tokens,
        "code_log_preamble_cost": code_log_preamble_cost,
        "re_derivation_cost": re_derivation_cost,
        "re_derivation_visible_repeat_cost": visible_repeat_cost,
        "net_savings_if_code_log_tokens": re_derivation_cost - code_log_preamble_cost,
        "total_re_derivation_actions": sum(
            int(r.get("re_derivation_actions_count", 0) or 0) for r in attribution_rows
        ),
        "total_visible_repeat_actions": sum(
            int(r.get("re_derivation_visible_repeat_count", 0) or 0) for r in attribution_rows
        ),
        "total_new_inspection_actions": sum(
            int(r.get("re_derivation_new_actions_count", 0) or 0) for r in attribution_rows
        ),
        "mean_preamble_delta_tokens": (
            round(sum(deltas) / len(deltas), 2) if deltas else 0.0
        ),
        "mean_preamble_ratio": round(sum(ratios) / len(ratios), 4) if ratios else None,
        "decision": decision,
    }
