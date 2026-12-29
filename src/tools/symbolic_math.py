"""Deterministic, sandboxed symbolic-math tools for worker_fast (:8102).

Four tools (math_eval, symbolic_solve, symbolic_transform, python_math), each
AST-validated and executed in a forked, resource-limited child process with a
strict parent wall-clock timeout (SIGKILL on overrun). Nothing here raises to
the caller: ``dispatch_symbolic_tool`` is fail-closed and always returns
``{ok, tool, result, exact, error, elapsed_ms}``.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import os
import re
import select
import signal
import time
from typing import Any, Callable

_MAX_OUT = 2000
_MAX_EXP = 10000
_MAX_CONST_BITS = 100_000
_SYMPY_TIMEOUT_MS = 3000
_MEM_BYTES = 2 * 1024**3

_PY_IMPORT_ALLOW = {"sympy", "mpmath", "math", "fractions", "decimal", "numpy", "itertools", "functools"}
_PY_BANNED_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "breakpoint", "input", "memoryview", "help", "exit", "quit",
}
_PY_BANNED_ATTRS = {
    "os", "sys", "subprocess", "socket", "builtins", "importlib", "shutil", "pathlib", "ctypes",
    "load", "loads", "save", "savez", "savetxt", "loadtxt", "genfromtxt", "fromfile", "tofile",
    "memmap", "fromregex", "sympify", "parse_expr", "lambdify", "eval", "exec", "system", "popen",
    "format", "format_map", "gi_frame", "gi_code", "f_globals", "f_locals", "f_builtins", "f_back",
    "tb_frame", "cr_frame", "ag_frame", "func_globals", "mro", "ctypeslib", "testing", "f2py",
    "distutils", "lib", "core", "_core", "__dict__",
}
_PY_SAFE_BUILTINS = (
    "abs all any bin bool chr divmod enumerate filter float format frozenset hex int isinstance "
    "iter len list map max min next oct ord pow print range repr reversed round set slice sorted "
    "str sum tuple zip complex bytes dict type ValueError TypeError ZeroDivisionError "
    "ArithmeticError OverflowError Exception StopIteration KeyError IndexError True False None"
).split()

_SYMPY_FUNCS = (
    "sqrt cbrt root exp log ln sin cos tan cot sec csc asin acos atan sinh cosh tanh factorial "
    "binomial gcd lcm Abs floor ceiling sign pi E I oo Rational Integer Float Symbol Eq Matrix "
    "isprime prime primerange totient divisors factorint mod_inverse simplify expand factor "
    "Min Max re im conjugate Sum Product summation product diff integrate limit series "
    "fibonacci lucas catalan bell harmonic gamma erf atan2 asinh acosh atanh Piecewise zeta"
).split()
_SYMPY_ALIASES = {"ln": "log", "cbrt": "cbrt", "ceiling": "ceiling"}

_HAVE_PREIMPORT = False


def _preimport() -> None:
    global _HAVE_PREIMPORT
    if _HAVE_PREIMPORT:
        return
    import decimal  # noqa: F401
    import fractions  # noqa: F401
    import mpmath  # noqa: F401
    import numpy  # noqa: F401
    import sympy  # noqa: F401
    import sympy.parsing  # noqa: F401

    _HAVE_PREIMPORT = True


class SymbolicToolError(Exception):
    pass


# --------------------------------------------------------------------------- AST helpers
def _const_int(node: ast.AST) -> int | None:
    """Bounded constant-fold of pure-integer expressions; None when not constant."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _const_int(node.operand)
        return None if v is None else (-v if isinstance(node.op, ast.USub) else v)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Pow)):
        a, b = _const_int(node.left), _const_int(node.right)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Pow):
            if b > _MAX_EXP or (b > 0 and abs(a).bit_length() * b > _MAX_CONST_BITS):
                raise SymbolicToolError("exponent_too_large")
            return a**b if b >= 0 else None
        if isinstance(node.op, ast.Mult):
            if abs(a).bit_length() + abs(b).bit_length() > _MAX_CONST_BITS:
                raise SymbolicToolError("constant_too_large")
            return a * b
        return a + b if isinstance(node.op, ast.Add) else a - b
    return None


def _guard_pow(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value.bit_length() > _MAX_CONST_BITS:
            raise SymbolicToolError("constant_too_large")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            e = _const_int(node.right)  # raises on huge
            if e is not None and e > _MAX_EXP:
                raise SymbolicToolError("exponent_too_large")
            _const_int(node)


class _Wrap(ast.NodeTransformer):
    """Wrap numeric literals so '/' stays exact (Integer(1)/Integer(3) == 1/3)."""

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        v = node.value
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return node
        if isinstance(v, int):
            call = ast.Call(ast.Name("Integer", ast.Load()), [ast.Constant(str(v))], [])
        else:
            call = ast.Call(ast.Name("Rational", ast.Load()), [ast.Constant(repr(v))], [])
        return ast.copy_location(call, node)


_SYM_OK_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant, ast.Load,
    ast.Tuple, ast.List, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv,
    ast.USub, ast.UAdd, ast.keyword,
)


def _parse_sympy(text: str, extra_names: dict[str, Any] | None = None) -> Any:
    import sympy

    if not isinstance(text, str) or not text.strip():
        raise SymbolicToolError("empty_expression")
    if len(text) > 1000:
        raise SymbolicToolError("expression_too_long")
    src = text.strip().replace("^", "**")
    src = re.sub(r"(?<=\d)\s*(?=[a-zA-Z(])(?<![a-zA-Z_])", "*", src) if re.search(r"\d\s*[a-zA-Z(]", src) and "e" not in src.lower() else src
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as exc:
        raise SymbolicToolError(f"syntax_error:{exc.msg}") from exc
    ns: dict[str, Any] = {}
    for name in _SYMPY_FUNCS:
        if hasattr(sympy, name):
            ns[name] = getattr(sympy, name)
    ns["ln"] = sympy.log
    ns["Abs"] = sympy.Abs
    ns["abs"] = sympy.Abs
    ns["ceil"] = sympy.ceiling
    ns["max"] = sympy.Max
    ns["min"] = sympy.Min
    ns.update(extra_names or {})
    for node in ast.walk(tree):
        if not isinstance(node, _SYM_OK_NODES):
            raise SymbolicToolError(f"disallowed_syntax:{type(node).__name__}")
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id.endswith("__"):
                raise SymbolicToolError("dunder_name")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ns:
                raise SymbolicToolError("disallowed_call")
    _guard_pow(tree)
    tree = ast.fix_missing_locations(_Wrap().visit(tree))
    free = {
        n.id for n in ast.walk(tree)
        if isinstance(n, ast.Name) and n.id not in ns and not isinstance(getattr(n, "ctx", None), ast.Store)
    }
    local = dict(ns)
    for name in free:
        local[name] = sympy.Symbol(name)
    # Sum/Product/diff etc. receive their own Names; Integer/Rational are in ns.
    try:
        return eval(compile(tree, "<sym>", "eval"), {"__builtins__": {}}, local)  # noqa: S307 - AST-allowlisted
    except SymbolicToolError:
        raise
    except Exception as exc:
        raise SymbolicToolError(f"eval_error:{type(exc).__name__}:{str(exc)[:200]}") from exc


def _fmt(obj: Any) -> str:
    s = str(obj)
    return s if len(s) <= _MAX_OUT else s[:_MAX_OUT] + "...[truncated]"


def _approx(obj: Any) -> float | None:
    try:
        import sympy

        if isinstance(obj, sympy.Basic) and obj.is_number and obj.is_real is not False:
            f = float(obj.evalf(30))
            return f if math.isfinite(f) else None
    except Exception:
        return None
    return None


# --------------------------------------------------------------------------- isolation
def _child_limits(timeout_ms: int, keep_fds: bool = True) -> None:
    import resource

    cpu = max(1, int(math.ceil(timeout_ms / 1000.0)) + 1)
    for res, val in (
        (resource.RLIMIT_AS, _MEM_BYTES),
        (resource.RLIMIT_CPU, cpu),
        (resource.RLIMIT_FSIZE, 0),
        (resource.RLIMIT_CORE, 0),
    ):
        with contextlib.suppress(Exception):
            resource.setrlimit(res, (val, val))
    with contextlib.suppress(Exception):
        fds = [int(f) for f in os.listdir("/proc/self/fd")]
        n = max(fds) + 1
        resource.setrlimit(resource.RLIMIT_NOFILE, (n, n))
    with contextlib.suppress(Exception):
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    with contextlib.suppress(Exception):
        import sys

        sys.set_int_max_str_digits(4300)


def _run_isolated(fn: Callable[[], dict[str, Any]], timeout_ms: int) -> dict[str, Any]:
    """Run ``fn`` in a forked child; parent enforces wall-clock with SIGKILL."""
    _preimport()
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:  # child
        code = 0
        try:
            os.close(r)
            os.setsid()
            _child_limits(timeout_ms)
            try:
                payload = {"ok": True, "data": fn()}
            except SymbolicToolError as exc:
                payload = {"ok": False, "error": str(exc)}
            except BaseException as exc:  # noqa: BLE001
                payload = {"ok": False, "error": f"{type(exc).__name__}:{str(exc)[:200]}"}
            blob = json.dumps(payload, default=str).encode()
            os.write(w, blob)
            os.close(w)
        except BaseException:  # noqa: BLE001
            code = 1
        finally:
            os._exit(code)
    os.close(w)
    deadline = time.monotonic() + max(timeout_ms, 1) / 1000.0
    chunks: list[bytes] = []
    total = 0
    timed_out = False
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                timed_out = True
                break
            ready, _, _ = select.select([r], [], [], left)
            if not ready:
                timed_out = True
                break
            buf = os.read(r, 65536)
            if not buf:
                break
            chunks.append(buf)
            total += len(buf)
            if total > 1_000_000:
                timed_out = True
                break
    finally:
        if timed_out:
            with contextlib.suppress(Exception):
                os.killpg(pid, signal.SIGKILL)
            with contextlib.suppress(Exception):
                os.kill(pid, signal.SIGKILL)
        os.close(r)
        with contextlib.suppress(Exception):
            os.waitpid(pid, 0)
    if timed_out:
        raise SymbolicToolError("timeout")
    if not chunks:
        raise SymbolicToolError("child_died")
    try:
        payload = json.loads(b"".join(chunks))
    except ValueError as exc:
        raise SymbolicToolError("child_bad_output") from exc
    if not payload.get("ok"):
        raise SymbolicToolError(str(payload.get("error") or "child_error"))
    return payload["data"]


# --------------------------------------------------------------------------- tools
def math_eval(expr: str) -> dict[str, Any]:
    """Exact rational/symbolic evaluation; returns {exact, approx}."""

    def work() -> dict[str, Any]:
        val = _parse_sympy(expr)
        if hasattr(val, "doit"):
            val = val.doit()
        return {"exact": _fmt(val), "approx": _approx(val)}

    return _run_isolated(work, _SYMPY_TIMEOUT_MS)


def _split_equation(text: str) -> tuple[str, str | None]:
    t = text.strip()
    if "==" in t:
        a, b = t.split("==", 1)
        return a, b
    m = re.search(r"(?<![<>!=])=(?!=)", t)
    if m:
        return t[: m.start()], t[m.end():]
    return t, None


def symbolic_solve(equations: str | list[str], symbols: str | list[str] | None = None) -> dict[str, Any]:
    """Solve an equation or system (``lhs = rhs`` or ``expr`` meaning ``expr = 0``)."""

    def work() -> dict[str, Any]:
        import sympy

        eq_list = [equations] if isinstance(equations, str) else list(equations or [])
        if not eq_list or len(eq_list) > 8:
            raise SymbolicToolError("bad_equation_count")
        exprs = []
        for e in eq_list:
            if not isinstance(e, str):
                raise SymbolicToolError("equation_not_string")
            lhs, rhs = _split_equation(e)
            left = _parse_sympy(lhs)
            exprs.append(left - _parse_sympy(rhs) if rhs is not None else left)
        if symbols is None:
            syms = sorted(set().union(*[x.free_symbols for x in exprs]), key=lambda s: s.name)
        else:
            names = [symbols] if isinstance(symbols, str) else list(symbols)
            names = [n.strip() for part in names for n in str(part).split(",") if n.strip()]
            syms = [sympy.Symbol(n) for n in names]
        if not syms:
            raise SymbolicToolError("no_symbols")
        if len(exprs) > 1 and all(sympy.Poly(x, *syms).total_degree() <= 1 for x in exprs):
            sol: Any = sympy.linsolve(exprs, syms)
            res = [dict(zip(syms, tup)) for tup in sol] if sol != sympy.S.EmptySet else []
        elif len(exprs) > 1:
            sol = sympy.nonlinsolve(exprs, syms)
            res = [dict(zip(syms, tup)) for tup in sol] if sol != sympy.S.EmptySet else []
        else:
            res = sympy.solve(exprs[0], syms, dict=True)
        out = [{str(k): _fmt(v) for k, v in d.items()} for d in res]
        return {"solutions": out, "exact": _fmt(out)}

    return _run_isolated(work, _SYMPY_TIMEOUT_MS)


_TRANSFORM_OPS = ("simplify", "expand", "factor", "diff", "integrate", "limit", "series", "gcd", "lcm", "factorint", "binomial")


def symbolic_transform(
    expr: str,
    op: str,
    var: str | None = None,
    point: str | None = None,
    order: int | None = None,
    arg2: str | None = None,
) -> dict[str, Any]:
    """Allowlisted symbolic transform. For integrate, point/arg2 are lower/upper bounds."""
    if op not in _TRANSFORM_OPS:
        raise SymbolicToolError(f"unknown_op:{op}")

    def work() -> dict[str, Any]:
        import sympy

        e = _parse_sympy(expr)
        v = sympy.Symbol(var) if var else None
        if v is None and op in {"diff", "integrate", "limit", "series"}:
            fs = sorted(getattr(e, "free_symbols", set()), key=lambda s: s.name)
            if len(fs) != 1:
                raise SymbolicToolError("var_required")
            v = fs[0]
        if op == "simplify":
            r = sympy.simplify(e)
        elif op == "expand":
            r = sympy.expand(e)
        elif op == "factor":
            r = sympy.factor(e)
        elif op == "diff":
            n = int(order or 1)
            if not 1 <= n <= 20:
                raise SymbolicToolError("bad_order")
            r = sympy.diff(e, v, n)
        elif op == "integrate":
            if point is not None and arg2 is not None:
                r = sympy.integrate(e, (v, _parse_sympy(point), _parse_sympy(arg2)))
            else:
                r = sympy.integrate(e, v)
        elif op == "limit":
            if point is None:
                raise SymbolicToolError("point_required")
            r = sympy.limit(e, v, _parse_sympy(point))
        elif op == "series":
            n = int(order or 6)
            if not 1 <= n <= 30:
                raise SymbolicToolError("bad_order")
            r = sympy.series(e, v, _parse_sympy(point) if point is not None else 0, n).removeO()
        elif op in {"gcd", "lcm"}:
            if arg2 is None:
                raise SymbolicToolError("arg2_required")
            r = getattr(sympy, op)(e, _parse_sympy(arg2))
        elif op == "factorint":
            if not (isinstance(e, sympy.Integer) and e > 0):
                raise SymbolicToolError("positive_integer_required")
            if int(e).bit_length() > 80:
                raise SymbolicToolError("integer_too_large")
            r = {str(k): int(x) for k, x in sympy.factorint(int(e)).items()}
        else:  # binomial
            if arg2 is None:
                raise SymbolicToolError("arg2_required")
            r = sympy.binomial(e, _parse_sympy(arg2))
        if hasattr(r, "doit") and not isinstance(r, dict):
            r = r.doit()
        return {"exact": _fmt(r), "approx": None if isinstance(r, dict) else _approx(r)}

    return _run_isolated(work, _SYMPY_TIMEOUT_MS)


def _validate_python(code: str) -> ast.Module:
    if not isinstance(code, str) or not code.strip():
        raise SymbolicToolError("empty_code")
    if len(code) > 8000:
        raise SymbolicToolError("code_too_long")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SymbolicToolError(f"syntax_error:{exc.msg}") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in _PY_IMPORT_ALLOW or a.name.split(".")[0] in _PY_BANNED_ATTRS:
                    raise SymbolicToolError(f"import_not_allowed:{a.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module or node.module.split(".")[0] not in _PY_IMPORT_ALLOW:
                raise SymbolicToolError(f"import_not_allowed:{node.module}")
            for a in node.names:
                if a.name in _PY_BANNED_ATTRS or a.name.startswith("_") or a.name == "*":
                    raise SymbolicToolError(f"import_name_not_allowed:{a.name}")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id.endswith("__") or "__" in node.id:
                raise SymbolicToolError(f"dunder_name:{node.id}")
            if node.id in _PY_BANNED_NAMES:
                raise SymbolicToolError(f"banned_name:{node.id}")
        elif isinstance(node, ast.Attribute):
            if "__" in node.attr:
                raise SymbolicToolError(f"dunder_attribute:{node.attr}")
            if node.attr in _PY_BANNED_ATTRS or node.attr in _PY_BANNED_NAMES:
                raise SymbolicToolError(f"banned_attribute:{node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            raise SymbolicToolError("dunder_string")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom)):
            raise SymbolicToolError(f"disallowed_syntax:{type(node).__name__}")
    _guard_pow(tree)
    return tree


def python_math(code: str, timeout_ms: int = 250) -> dict[str, Any]:
    """Run validated math-only Python in an isolated child. Returns {result, stdout}."""
    tree = _validate_python(code)
    timeout_ms = max(50, min(int(timeout_ms), 5000))

    def work() -> dict[str, Any]:
        import builtins

        def safe_import(name: str, globals_=None, locals_=None, fromlist=(), level=0):  # noqa: A002
            if level or name.split(".")[0] not in _PY_IMPORT_ALLOW:
                raise ImportError(f"import_not_allowed:{name}")
            return builtins.__import__(name, globals_, locals_, fromlist, level)

        safe = {n: getattr(builtins, n) for n in _PY_SAFE_BUILTINS if hasattr(builtins, n)}
        safe["__import__"] = safe_import
        env: dict[str, Any] = {"__builtins__": safe, "__name__": "sandbox"}
        body = list(tree.body)
        last_expr = None
        if body and isinstance(body[-1], ast.Expr):
            last_expr = ast.Expression(body.pop().value)
        buf = io.StringIO()
        value: Any = None
        with contextlib.redirect_stdout(buf):
            exec(compile(ast.Module(body, []), "<py>", "exec"), env)  # noqa: S102 - AST-validated
            if last_expr is not None:
                value = eval(compile(last_expr, "<py>", "eval"), env)  # noqa: S307
            elif "result" in env:
                value = env["result"]
        out = buf.getvalue()[:_MAX_OUT]
        if value is None and not out.strip():
            raise SymbolicToolError("no_result")
        return {"result": _fmt(value) if value is not None else out.strip(), "stdout": out}

    data = _run_isolated(work, timeout_ms)
    return {"exact": data["result"], **data}


# --------------------------------------------------------------------------- schemas/dispatch
def _fn(name: str, desc: str, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


SYMBOLIC_TOOL_SCHEMAS: list[dict[str, Any]] = [
    _fn(
        "math_eval",
        "Exactly evaluate an arithmetic/symbolic expression with SymPy (rationals stay exact). Use ** for powers.",
        {"expr": {"type": "string", "description": "Expression, e.g. '1/3 + 2/7' or 'binomial(10,3)'"}},
        ["expr"],
    ),
    _fn(
        "symbolic_solve",
        "Solve an algebraic equation or system exactly. Write equations as 'lhs = rhs' or 'expr' (meaning expr = 0).",
        {
            "equations": {"type": "array", "items": {"type": "string"}, "description": "One or more equations"},
            "symbols": {"type": "array", "items": {"type": "string"}, "description": "Unknowns (optional)"},
        },
        ["equations"],
    ),
    _fn(
        "symbolic_transform",
        "Apply a SymPy operation: " + ", ".join(_TRANSFORM_OPS) + ". For integrate, point/arg2 are lower/upper bounds; gcd/lcm/binomial use arg2 as second operand.",
        {
            "expr": {"type": "string"},
            "op": {"type": "string", "enum": list(_TRANSFORM_OPS)},
            "var": {"type": "string"},
            "point": {"type": "string"},
            "order": {"type": "integer"},
            "arg2": {"type": "string"},
        },
        ["expr", "op"],
    ),
    _fn(
        "python_math",
        "Run short math-only Python (sympy, mpmath, math, fractions, decimal, numpy, itertools, functools). "
        "Last expression, a variable named 'result', or print output is returned. No file/network access.",
        {"code": {"type": "string"}},
        ["code"],
    ),
]

_TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "math_eval": math_eval,
    "symbolic_solve": symbolic_solve,
    "symbolic_transform": symbolic_transform,
    "python_math": python_math,
}
_ALLOWED_ARGS = {
    "math_eval": {"expr"},
    "symbolic_solve": {"equations", "symbols"},
    "symbolic_transform": {"expr", "op", "var", "point", "order", "arg2"},
    "python_math": {"code", "timeout_ms"},
}


def dispatch_symbolic_tool(name: str, arguments: str | dict[str, Any]) -> dict[str, Any]:
    """Fail-closed dispatcher. Never raises."""
    t0 = time.perf_counter()

    def done(ok: bool, result: Any = None, exact: Any = None, error: str | None = None) -> dict[str, Any]:
        return {
            "ok": ok, "tool": name, "result": result, "exact": exact, "error": error,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    try:
        fn = _TOOLS.get(name)
        if fn is None:
            return done(False, error=f"unknown_tool:{name}")
        args = json.loads(arguments) if isinstance(arguments, str) else arguments
        if not isinstance(args, dict):
            return done(False, error="arguments_not_object")
        extra = set(args) - _ALLOWED_ARGS[name]
        if extra:
            return done(False, error=f"unexpected_arguments:{sorted(extra)}")
        if "order" in args and args["order"] is not None:
            args["order"] = int(args["order"])
        res = fn(**args)
        exact = res.get("exact")
        if exact in (None, "", "[]", "{}"):
            return done(False, result=res, error="empty_result")
        return done(True, result=res, exact=exact)
    except SymbolicToolError as exc:
        return done(False, error=str(exc))
    except (ValueError, TypeError) as exc:
        return done(False, error=f"bad_arguments:{type(exc).__name__}:{str(exc)[:200]}")
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return done(False, error=f"{type(exc).__name__}:{str(exc)[:200]}")
