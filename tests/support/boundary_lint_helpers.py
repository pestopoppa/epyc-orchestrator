"""Shared boundary-laundering lint helpers (extracted from test_boundary_laundering_lint.py)."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

# --- untrusted-source vocabulary -------------------------------------------
# Matched against whole identifiers (case-insensitive) of leaf Names/attributes.
_UNTRUSTED_RE = re.compile(
    r"""(
        tool_?(output|result|response|return)s?
      | worker_?(output|result|response|answer|report)s?
      | specialist_?(output|result|response|report|answer)s?
      | delegate_?(output|result|response|report)s?
      | (repl|exec|execution)_?(output|result)s?$
      | (^|_)(stdout|stderr)$
      | (last|prev|previous)_?(turn_?)?(output|error|result)s?$
      | (^|_)tool_?(out|outs)$
      | observation s?
      | doc(ument)?s?(_?text|_?content|_?body)?$
      | doc_?(text|content|excerpt)s?
      | (retrieved|retrieval)\w*
      | chunks?$|_chunks?$
      | reports?$|_reports?$
      | web_?(page|content|text|result)s?
      | search_?results?
      | file_?(content|text)s?
      | ocr_?text
    )""",
    re.I | re.X,
)

# Calls whose first positional (or ``prompt=``/``brief=``) arg is the instruction.
_LLM_SINKS = re.compile(r"^llm_call\w*$")
_DELEGATE_SINKS = {"_delegate", "_delegate_single", "_delegate_parallel", "_delegate_single_item"}


_COUNT_PREFIX = re.compile(r"^(n|num|max|min|len|count)_", re.I)
# Prompt-builder helpers: the call site is elsewhere, so the helper's *return* is
# treated as the instruction text handed to a child role.
_BUILDER_RE = re.compile(r"^_?build_\w*prompt\w*$")


# AEI-LAUNDER-FIX-1 flag awareness.
_FLAG_FN = "delegation_untrusted_data_field"
_DATA_FIELD_RE = re.compile(r"data_field")  # sanctioned carrier: the untrusted text rides in a data block
_DATA_FIELD_BUILDERS = {"build_root_lm_prompt", "build_root_lm_prompt_local", "_build_compact_specialist_prompt"}  # carriers when the flag is on


def _is_flag_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _callee_name(node) == _FLAG_FN


def _prune_flag(tree: ast.AST, flag_on: bool) -> ast.AST:
    """Keep only the branches live for ``flag_on`` of every ``if [not] delegation_untrusted_data_field():``."""

    class _P(ast.NodeTransformer):
        def visit_If(self, node: ast.If):
            node = self.generic_visit(node)  # type: ignore[assignment]
            t = node.test
            if _is_flag_call(t):
                keep = node.body if flag_on else node.orelse
            elif isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not) and _is_flag_call(t.operand):
                keep = node.orelse if flag_on else node.body
            else:
                return node
            return keep or ast.Pass()

    out = _P().visit(tree)
    return ast.fix_missing_locations(out)


def _is_untrusted_name(name: str) -> bool:
    if _COUNT_PREFIX.match(name):  # n_chunks, max_reports: counts, not content
        return False
    return bool(_UNTRUSTED_RE.search(name))


@dataclass(frozen=True)
class Site:
    file: str
    func: str
    callee: str
    line: int
    ordinal: int  # n-th sink of this callee inside the function (stable vs line drift)
    verdict: str  # "clean" | "violation" | "forwarder"
    tainted: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.file}::{self.func}::{self.callee}#{self.ordinal}"


# --- analysis ----------------------------------------------------------------
class _FuncAnalyzer:
    def __init__(self, fn: ast.AST, flag_on: bool | None = None):
        self.flag_on = flag_on
        self.assigns: dict[str, list[ast.AST]] = {}
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name):
                            self.assigns.setdefault(n.id, []).append(node.value)
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)) and node.value is not None:
                if isinstance(node.target, ast.Name):
                    self.assigns.setdefault(node.target.id, []).append(node.value)
            elif isinstance(node, (ast.For, ast.comprehension)):
                for n in ast.walk(node.target):
                    if isinstance(n, ast.Name):
                        self.assigns.setdefault(n.id, []).append(node.iter)

    def taint(self, expr: ast.AST, seen: frozenset[str] = frozenset()) -> list[str]:
        """Untrusted leaf names that flow into the string built by ``expr``."""
        out: list[str] = []
        if expr is None or isinstance(expr, ast.Constant):
            return out
        if isinstance(expr, ast.Name):
            if _is_untrusted_name(expr.id):
                out.append(expr.id)
            elif expr.id not in seen:
                for rhs in self.assigns.get(expr.id, []):
                    out += self.taint(rhs, seen | {expr.id})
            return out
        if isinstance(expr, ast.Attribute):
            if _is_untrusted_name(expr.attr):
                out.append(expr.attr)
            else:
                out += self.taint(expr.value, seen)
            return out
        if isinstance(expr, ast.Subscript):
            return self.taint(expr.value, seen) + self.taint(expr.slice, seen)
        if isinstance(expr, ast.Call):
            _cn = _callee_name(expr) or ""
            if _DATA_FIELD_RE.search(_cn) or (self.flag_on and _cn in _DATA_FIELD_BUILDERS):
                return out  # untrusted text is carried in a labelled data block (AEI-LAUNDER-FIX-1)
            for a in expr.args:
                out += self.taint(a.value if isinstance(a, ast.Starred) else a, seen)
            for k in expr.keywords:
                out += self.taint(k.value, seen)
            if isinstance(expr.func, ast.Attribute):  # "{}".format(x), sep.join(x), x.strip()
                out += self.taint(expr.func.value, seen)
            return out
        for child in ast.iter_child_nodes(expr):
            out += self.taint(child, seen)
        return out


def _callee_name(call: ast.Call) -> str | None:
    f = call.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return None


def _is_sink(call: ast.Call) -> bool:
    name = _callee_name(call)
    if name is None:
        return False
    if _LLM_SINKS.match(name):
        # child-role call: explicit role= kwarg, or forwards *args/**kwargs
        return any(k.arg == "role" or k.arg is None for k in call.keywords) or any(
            isinstance(a, ast.Starred) for a in call.args
        ) or len(call.args) >= 3
    return name in _DELEGATE_SINKS and isinstance(call.func, ast.Attribute)


def _instruction_arg(call: ast.Call) -> ast.AST | None:
    for k in call.keywords:
        if k.arg in ("prompt", "brief"):
            return k.value
    return call.args[0] if call.args else None


def _iter_functions(tree: ast.AST):
    """Yield (qualname, node) for every function, plus the module body."""

    def rec(node: ast.AST, prefix: str):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = f"{prefix}{child.name}"
                yield q, child
                yield from rec(child, q + ".")
            elif isinstance(child, ast.ClassDef):
                yield from rec(child, f"{prefix}{child.name}.")
            else:
                yield from rec(child, prefix)

    yield "<module>", tree
    yield from rec(tree, "")


def _own_calls(fn: ast.AST):
    """Calls belonging to ``fn`` itself, not to nested function definitions."""
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(n, ast.Call):
            yield n
        stack.extend(ast.iter_child_nodes(n))


def analyze_source(source: str, rel: str, flag_on: bool | None = None) -> list[Site]:
    tree = ast.parse(source)
    if flag_on is not None:
        tree = _prune_flag(tree, flag_on)
    sites: list[Site] = []
    for qual, fn in _iter_functions(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and _BUILDER_RE.match(fn.name):
            an = _FuncAnalyzer(fn, flag_on)
            rets = [
                n
                for n in ast.walk(fn)
                if isinstance(n, ast.Return) and n.value is not None
            ]
            for i, r in enumerate(sorted(rets, key=lambda n: n.lineno), 1):
                taint = sorted(set(an.taint(r.value)))
                sites.append(
                    Site(rel, qual, "return", r.lineno, i, "violation" if taint else "clean", tuple(taint))
                )
        calls = sorted(
            (c for c in _own_calls(fn) if _is_sink(c)), key=lambda c: (c.lineno, c.col_offset)
        )
        if not calls:
            continue
        an = _FuncAnalyzer(fn, flag_on)
        counts: dict[str, int] = {}
        for c in calls:
            callee = _callee_name(c) or "?"
            counts[callee] = counts.get(callee, 0) + 1
            instr = _instruction_arg(c)
            if instr is None or isinstance(instr, ast.Starred):
                verdict, taint = "forwarder", []
            else:
                taint = sorted(set(an.taint(instr)))
                verdict = "violation" if taint else "clean"
            sites.append(
                Site(rel, qual, callee, c.lineno, counts[callee], verdict, tuple(taint))
            )
    return sites
