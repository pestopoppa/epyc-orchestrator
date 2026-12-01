#!/usr/bin/env python3
"""Deterministic, strictly AST-sandboxed numeric computation tool.

Provides a zero-``eval()`` numeric expression evaluator designed so small
worker models route arithmetic and numeric calculations to deterministic
execution instead of model recall.

Security model (fail-closed):
- Parses strictly with ``ast.parse(expression, mode="eval")``; never calls
  ``eval()``, ``exec()``, ``compile()``, or ``getattr()``.
- Whitelists only safe numeric AST nodes, operators, constants, and pure math
  functions. Rejects all attribute access, subscripts, imports, lambdas,
  comprehensions, dunder/private names, keyword/starred arguments, booleans,
  and non-numeric literals (string literals are permitted solely as strictly
  validated numeric/rational arguments to ``Decimal(...)`` / ``Fraction(...)``).
- Enforces hard resource bounds on expression length, raw parenthesis/bracket
  nesting depth, AST depth, AST node count, sequence length, exponent
  magnitude, factorial/combinatorial bounds, and integer/rational bit-length
  BEFORE allocating oversized results.
"""

from __future__ import annotations

import ast
import decimal
import logging
import math
import re
from decimal import Decimal
from fractions import Fraction
from typing import Any, Sequence

from src.tool_registry import SideEffect, Tool, ToolCategory, ToolPermissions, ToolRegistry

logger = logging.getLogger(__name__)

TOOL_NAME = "deterministic_compute"

# Roles permitted to invoke deterministic_compute by default.
# Least-privilege: roles without broader tool_permissions receive ONLY this
# read-only compute tool; existing roles retain their existing restrictions
# (and any explicit forbidden_tools entry always wins).
WORKER_COMPUTE_ROLES: tuple[str, ...] = (
    "worker_general",
    "worker_math",
    "worker_explore",
    "worker_summarize",
    "worker_vision",
    "worker_fast",
    "toolrunner",
    "worker",
    "frontdoor",
    "coder_escalation",
    "architect_general",
    "architect_critic",
    "ingest_long_context",
)

# Hard sandbox / anti-DoS caps.
MAX_EXPRESSION_LENGTH = 2048
MAX_PAREN_DEPTH = 32
MAX_AST_DEPTH = 32
MAX_AST_NODES = 256
MAX_EXPONENT = 1000
MAX_FACTORIAL = 170
MAX_COMBINATORIAL_N = 1000
MAX_INT_BITS = 4096
MAX_SEQUENCE_LEN = 256
MAX_DECIMAL_STRING_LEN = 64
MAX_ROUND_DIGITS = 50
MAX_VARIADIC_ARGS = 64
DECIMAL_PRECISION = 50
DEFAULT_NONTERMINATING_SIGFIGS = 16

_DECIMAL_LITERAL_RE = re.compile(
    r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$"
)
_FRACTION_LITERAL_RE = re.compile(
    r"^[+-]?\d+(?:/[+-]?\d+)?$"
)

NumericValue = int | float | Decimal | Fraction

_TRIG_FUNCS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
}

SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

SAFE_FUNCTION_NAMES: frozenset[str] = frozenset(
    {
        "abs",
        "round",
        "min",
        "max",
        "sum",
        "pow",
        "sqrt",
        "log",
        "log10",
        "log2",
        "exp",
        "sin",
        "cos",
        "tan",
        "floor",
        "ceil",
        "factorial",
        "gcd",
        "lcm",
        "comb",
        "perm",
        "Decimal",
        "Fraction",
    }
)


class ComputeError(ValueError):
    """Base error raised for invalid or failed deterministic computations."""

    error_type: str = "math_error"


class SandboxViolation(ComputeError):
    """Raised when an expression violates sandbox safety or resource bounds."""

    error_type: str = "sandbox_violation"


class ExpressionSyntaxError(ComputeError):
    """Raised when an expression cannot be parsed as a single expression."""

    error_type: str = "syntax_error"


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_numeric(value: Any) -> bool:
    return isinstance(value, (int, float, Decimal, Fraction)) and not isinstance(value, bool)


def _check_int_bits(value: int, label: str = "integer") -> int:
    if value.bit_length() > MAX_INT_BITS:
        raise SandboxViolation(
            f"{label} exceeds maximum bit-length limit ({MAX_INT_BITS} bits)"
        )
    return value


def _check_fraction_bounds(value: Fraction) -> Fraction:
    _check_int_bits(value.numerator, "rational numerator")
    _check_int_bits(value.denominator, "rational denominator")
    return value


def _check_decimal_bounds(value: Decimal) -> Decimal:
    if not value.is_finite():
        raise ComputeError("Non-finite Decimal result is not permitted")
    if value != 0 and abs(value.adjusted()) > MAX_EXPONENT:
        raise SandboxViolation(
            f"Decimal magnitude exceeds exponent limit (|exp| <= {MAX_EXPONENT})"
        )
    return value


def _check_float_finite(value: float) -> float:
    if not math.isfinite(value):
        raise ComputeError("Non-finite floating-point result (NaN or Inf)")
    return 0.0 if value == 0.0 else value


def _simplify_rational(value: Fraction) -> int | Fraction:
    _check_fraction_bounds(value)
    if value.denominator == 1:
        return int(value.numerator)
    return value


def _check_result_bounds(value: NumericValue) -> NumericValue:
    if _is_real_int(value):
        return _check_int_bits(value)
    if isinstance(value, Fraction):
        return _simplify_rational(value)
    if isinstance(value, Decimal):
        return _check_decimal_bounds(value)
    if isinstance(value, float):
        return _check_float_finite(value)
    raise SandboxViolation(f"Unsupported value type: {type(value).__name__}")


def _to_float_checked(value: NumericValue) -> float:
    try:
        out = float(value)
    except OverflowError as exc:
        raise ComputeError("Numeric value overflows IEEE-754 float range") from exc
    return _check_float_finite(out)


def _fraction_to_decimal(value: Fraction) -> Decimal:
    with decimal.localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        ctx.rounding = decimal.ROUND_HALF_EVEN
        result = Decimal(value.numerator) / Decimal(value.denominator)
    return _check_decimal_bounds(result)


def _to_decimal_checked(value: NumericValue) -> Decimal:
    if isinstance(value, Decimal):
        return _check_decimal_bounds(value)
    if _is_real_int(value):
        _check_int_bits(value)
        return _check_decimal_bounds(Decimal(value))
    if isinstance(value, Fraction):
        return _fraction_to_decimal(value)
    if isinstance(value, float):
        _check_float_finite(value)
        return _check_decimal_bounds(Decimal(str(value)))
    raise SandboxViolation(f"Cannot convert {type(value).__name__} to Decimal")


def _coerce_pair(a: NumericValue, b: NumericValue) -> tuple[NumericValue, NumericValue]:
    """Promote a pair of numeric operands without unexpected Python TypeErrors."""
    if not (_is_numeric(a) and _is_numeric(b)):
        raise SandboxViolation("Arithmetic operators require strictly numeric operands")

    if isinstance(a, float) or isinstance(b, float):
        return _to_float_checked(a), _to_float_checked(b)
    if isinstance(a, Decimal) or isinstance(b, Decimal):
        return _to_decimal_checked(a), _to_decimal_checked(b)
    if isinstance(a, Fraction) or isinstance(b, Fraction):
        fa = a if isinstance(a, Fraction) else Fraction(a)
        fb = b if isinstance(b, Fraction) else Fraction(b)
        return _check_fraction_bounds(fa), _check_fraction_bounds(fb)
    return _check_int_bits(a), _check_int_bits(b)


def _safe_add(a: NumericValue, b: NumericValue) -> NumericValue:
    ca, cb = _coerce_pair(a, b)
    if isinstance(ca, Decimal) and isinstance(cb, Decimal):
        with decimal.localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            ctx.rounding = decimal.ROUND_HALF_EVEN
            try:
                return _check_decimal_bounds(ca + cb)
            except decimal.DecimalException as exc:
                raise ComputeError(f"Decimal arithmetic error: {exc}") from exc
    return _check_result_bounds(ca + cb)  # type: ignore[operator]


def _safe_sub(a: NumericValue, b: NumericValue) -> NumericValue:
    ca, cb = _coerce_pair(a, b)
    if isinstance(ca, Decimal) and isinstance(cb, Decimal):
        with decimal.localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            ctx.rounding = decimal.ROUND_HALF_EVEN
            try:
                return _check_decimal_bounds(ca - cb)
            except decimal.DecimalException as exc:
                raise ComputeError(f"Decimal arithmetic error: {exc}") from exc
    return _check_result_bounds(ca - cb)  # type: ignore[operator]


def _safe_mul(a: NumericValue, b: NumericValue) -> NumericValue:
    ca, cb = _coerce_pair(a, b)
    if _is_real_int(ca) and _is_real_int(cb):
        if ca != 0 and cb != 0 and (ca.bit_length() + cb.bit_length() - 1) > MAX_INT_BITS:
            raise SandboxViolation(
                f"Integer product exceeds maximum bit-length limit ({MAX_INT_BITS} bits)"
            )
        return _check_int_bits(ca * cb)
    if isinstance(ca, Fraction) and isinstance(cb, Fraction):
        num_bits = ca.numerator.bit_length() + cb.numerator.bit_length()
        den_bits = ca.denominator.bit_length() + cb.denominator.bit_length()
        # Allow minor common-factor cancellation only within 2x headroom;
        # guard pre-allocation against explosive products.
        if num_bits > MAX_INT_BITS * 2 or den_bits > MAX_INT_BITS * 2:
            raise SandboxViolation(
                f"Rational product exceeds maximum bit-length limit ({MAX_INT_BITS} bits)"
            )
        return _simplify_rational(ca * cb)
    if isinstance(ca, Decimal) and isinstance(cb, Decimal):
        with decimal.localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            ctx.rounding = decimal.ROUND_HALF_EVEN
            try:
                return _check_decimal_bounds(ca * cb)
            except decimal.DecimalException as exc:
                raise ComputeError(f"Decimal arithmetic error: {exc}") from exc
    return _check_result_bounds(ca * cb)  # type: ignore[operator]


def _safe_div(a: NumericValue, b: NumericValue) -> NumericValue:
    ca, cb = _coerce_pair(a, b)
    if cb == 0:
        raise ComputeError("Division by zero")
    if _is_real_int(ca) and _is_real_int(cb):
        return _simplify_rational(Fraction(ca, cb))
    if isinstance(ca, Fraction) and isinstance(cb, Fraction):
        return _simplify_rational(ca / cb)
    if isinstance(ca, Decimal) and isinstance(cb, Decimal):
        with decimal.localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            ctx.rounding = decimal.ROUND_HALF_EVEN
            try:
                return _check_decimal_bounds(ca / cb)
            except decimal.DecimalException as exc:
                raise ComputeError(f"Decimal division error: {exc}") from exc
    try:
        return _check_float_finite(float(ca) / float(cb))
    except ZeroDivisionError as exc:
        raise ComputeError("Division by zero") from exc
    except OverflowError as exc:
        raise ComputeError("Floating-point overflow in division") from exc


def _safe_floordiv(a: NumericValue, b: NumericValue) -> NumericValue:
    ca, cb = _coerce_pair(a, b)
    if cb == 0:
        raise ComputeError("Division by zero")
    if isinstance(ca, Decimal) and isinstance(cb, Decimal):
        with decimal.localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            ctx.rounding = decimal.ROUND_HALF_EVEN
            try:
                return _check_decimal_bounds(ca // cb)
            except decimal.DecimalException as exc:
                raise ComputeError(f"Decimal floor-division error: {exc}") from exc
    try:
        return _check_result_bounds(ca // cb)  # type: ignore[operator]
    except ZeroDivisionError as exc:
        raise ComputeError("Division by zero") from exc


def _safe_mod(a: NumericValue, b: NumericValue) -> NumericValue:
    ca, cb = _coerce_pair(a, b)
    if cb == 0:
        raise ComputeError("Modulo by zero")
    if isinstance(ca, Decimal) and isinstance(cb, Decimal):
        with decimal.localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            ctx.rounding = decimal.ROUND_HALF_EVEN
            try:
                return _check_decimal_bounds(ca % cb)
            except decimal.DecimalException as exc:
                raise ComputeError(f"Decimal modulo error: {exc}") from exc
    try:
        return _check_result_bounds(ca % cb)  # type: ignore[operator]
    except ZeroDivisionError as exc:
        raise ComputeError("Modulo by zero") from exc


def _check_power_int_bits(base_abs: int, exp_abs: int) -> None:
    if base_abs <= 1 or exp_abs == 0:
        return
    # Exact upper bound: (bit_length(base_abs) - 1) * exp_abs + 1 <= result.bit_length()
    min_bits = (base_abs.bit_length() - 1) * exp_abs + 1
    if min_bits > MAX_INT_BITS:
        raise SandboxViolation(
            f"Exponentiation result exceeds maximum bit-length limit ({MAX_INT_BITS} bits)"
        )


def _safe_pow(a: NumericValue, b: NumericValue) -> NumericValue:
    if not (_is_numeric(a) and _is_numeric(b)):
        raise SandboxViolation("Exponentiation requires strictly numeric operands")

    # Enforce |exp| <= MAX_EXPONENT up front (prevents 9**9**9 DoS).
    try:
        exp_abs_val = abs(b)
        if exp_abs_val > MAX_EXPONENT:
            raise SandboxViolation(
                f"Exponent magnitude exceeds sandbox limit (|exp| <= {MAX_EXPONENT})"
            )
    except OverflowError as exc:
        raise SandboxViolation(
            f"Exponent magnitude exceeds sandbox limit (|exp| <= {MAX_EXPONENT})"
        ) from exc

    if _is_real_int(a) and _is_real_int(b):
        _check_int_bits(a)
        if b == 0:
            return 1
        if a == 0 and b < 0:
            raise ComputeError("Zero cannot be raised to a negative power")
        _check_power_int_bits(abs(a), abs(b))
        if b > 0:
            return _check_int_bits(a ** b)
        return _simplify_rational(Fraction(1, a ** (-b)))

    if isinstance(a, Fraction) and _is_real_int(b):
        _check_fraction_bounds(a)
        if b == 0:
            return 1
        if a == 0 and b < 0:
            raise ComputeError("Zero cannot be raised to a negative power")
        _check_power_int_bits(abs(a.numerator), abs(b))
        _check_power_int_bits(abs(a.denominator), abs(b))
        return _simplify_rational(a ** b)

    if isinstance(a, Decimal) and _is_real_int(b):
        if a == 0 and b < 0:
            raise ComputeError("Zero cannot be raised to a negative power")
        with decimal.localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            ctx.rounding = decimal.ROUND_HALF_EVEN
            try:
                return _check_decimal_bounds(a ** b)
            except decimal.DecimalException as exc:
                raise ComputeError(f"Decimal exponentiation error: {exc}") from exc

    # Non-integer exponent or float base -> IEEE-754 float via math.pow
    fa = _to_float_checked(a)
    fb = _to_float_checked(b)
    if fa == 0.0 and fb < 0.0:
        raise ComputeError("Zero cannot be raised to a negative power")
    if fa < 0.0 and not fb.is_integer():
        raise ComputeError("Negative base raised to non-integer exponent produces complex value")
    try:
        return _check_float_finite(math.pow(fa, fb))
    except OverflowError as exc:
        raise ComputeError("Floating-point overflow in exponentiation") from exc
    except ValueError as exc:
        raise ComputeError(f"Math domain error in exponentiation: {exc}") from exc


def _check_raw_nesting(expression: str) -> None:
    """Reject deeply nested brackets/parentheses BEFORE ast.parse."""
    depth = 0
    in_quote: str | None = None
    escaped = False
    for ch in expression:
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
        elif ch in "([{":
            depth += 1
            if depth > MAX_PAREN_DEPTH:
                raise SandboxViolation(
                    f"Parenthesis/bracket nesting exceeds limit ({MAX_PAREN_DEPTH})"
                )
        elif ch in ")]}":
            depth = max(0, depth - 1)


def _validate_ast_limits(tree: ast.AST) -> None:
    """Validate AST node count and recursion depth before evaluating."""
    node_count = 0

    def _walk(node: ast.AST, depth: int) -> None:
        nonlocal node_count
        node_count += 1
        if node_count > MAX_AST_NODES:
            raise SandboxViolation(
                f"Expression exceeds maximum AST node count ({MAX_AST_NODES})"
            )
        if depth > MAX_AST_DEPTH:
            raise SandboxViolation(
                f"Expression exceeds maximum AST depth ({MAX_AST_DEPTH})"
            )
        for child in ast.iter_child_nodes(node):
            _walk(child, depth + 1)

    _walk(tree, 0)


def _parse_decimal_ctor(raw: Any) -> Decimal:
    if isinstance(raw, Decimal):
        return _check_decimal_bounds(raw)
    if _is_real_int(raw):
        _check_int_bits(raw)
        return _check_decimal_bounds(Decimal(raw))
    if isinstance(raw, float):
        _check_float_finite(raw)
        return _check_decimal_bounds(Decimal(str(raw)))
    if isinstance(raw, Fraction):
        return _fraction_to_decimal(raw)
    if isinstance(raw, str):
        s = raw.strip()
        if not s or len(s) > MAX_DECIMAL_STRING_LEN or not _DECIMAL_LITERAL_RE.match(s):
            raise SandboxViolation(
                "Decimal() string argument must be a valid finite numeric literal "
                f"(length <= {MAX_DECIMAL_STRING_LEN})"
            )
        try:
            d = Decimal(s)
        except decimal.DecimalException as exc:
            raise ComputeError(f"Invalid Decimal literal: {exc}") from exc
        return _check_decimal_bounds(d)
    raise SandboxViolation(f"Unsupported argument type for Decimal(): {type(raw).__name__}")


def _parse_fraction_ctor(args: list[Any]) -> int | Fraction:
    if len(args) == 1:
        raw = args[0]
        if isinstance(raw, Fraction):
            return _simplify_rational(raw)
        if _is_real_int(raw):
            _check_int_bits(raw)
            return int(raw)
        if isinstance(raw, Decimal):
            _check_decimal_bounds(raw)
            return _simplify_rational(Fraction(raw))
        if isinstance(raw, float):
            _check_float_finite(raw)
            return _simplify_rational(Fraction(str(raw)))
        if isinstance(raw, str):
            s = raw.strip()
            if not s or len(s) > MAX_DECIMAL_STRING_LEN:
                raise SandboxViolation(
                    f"Fraction() string argument must be <= {MAX_DECIMAL_STRING_LEN} chars"
                )
            if not (_FRACTION_LITERAL_RE.match(s) or _DECIMAL_LITERAL_RE.match(s)):
                raise SandboxViolation(
                    "Fraction() string argument must be a valid rational or decimal literal"
                )
            try:
                f = Fraction(s)
            except ZeroDivisionError as exc:
                raise ComputeError("Division by zero in Fraction()") from exc
            except ValueError as exc:
                raise ComputeError(f"Invalid Fraction literal: {exc}") from exc
            return _simplify_rational(f)
        raise SandboxViolation(
            f"Unsupported argument type for Fraction(): {type(raw).__name__}"
        )

    if len(args) == 2:
        num, den = args
        if not (
            (_is_real_int(num) or isinstance(num, Fraction))
            and (_is_real_int(den) or isinstance(den, Fraction))
        ):
            raise SandboxViolation(
                "Two-argument Fraction(num, den) requires exact integer or Fraction arguments"
            )
        if den == 0:
            raise ComputeError("Division by zero in Fraction()")
        if _is_real_int(num):
            _check_int_bits(num)
        else:
            _check_fraction_bounds(num)
        if _is_real_int(den):
            _check_int_bits(den)
        else:
            _check_fraction_bounds(den)
        return _simplify_rational(Fraction(num, den))

    raise ComputeError("Fraction() expects 1 or 2 arguments")


def _compare_key(value: NumericValue) -> tuple[int, Fraction | float]:
    """Total comparison key across int, Fraction, Decimal, and finite float."""
    if _is_real_int(value):
        return (0, Fraction(value))
    if isinstance(value, Fraction):
        return (0, value)
    if isinstance(value, Decimal):
        return (0, Fraction(value))
    return (0, Fraction(value))


def _flatten_variadic_numbers(
    name: str, args: list[Any], *, allow_single_sequence: bool = True
) -> list[NumericValue]:
    if not args:
        raise ComputeError(f"{name}() requires at least 1 argument")
    if allow_single_sequence and len(args) == 1 and isinstance(args[0], tuple):
        items = list(args[0])
        if not items:
            raise ComputeError(f"{name}() sequence argument must not be empty")
        return items
    if len(args) > MAX_VARIADIC_ARGS:
        raise SandboxViolation(
            f"{name}() exceeds maximum argument count ({MAX_VARIADIC_ARGS})"
        )
    for item in args:
        if not _is_numeric(item):
            raise SandboxViolation(f"{name}() requires numeric arguments")
    return args


def _require_exact_int(value: Any, name: str) -> int:
    if not _is_real_int(value):
        raise ComputeError(f"{name}() requires exact integer arguments")
    return _check_int_bits(value)


def _eval_function_call(
    func_name: str,
    arg_nodes: list[ast.expr],
    *,
    exact_floats: bool,
) -> NumericValue:
    if func_name not in SAFE_FUNCTION_NAMES:
        raise SandboxViolation(f"Function '{func_name}' is not allowed")

    # Decimal(...) and Fraction(...) uniquely allow strictly validated numeric string literals.
    if func_name == "Decimal":
        if len(arg_nodes) != 1:
            raise ComputeError("Decimal() expects exactly 1 argument")
        arg = _eval_node(arg_nodes[0], exact_floats=exact_floats, allow_numeric_str=True)
        return _parse_decimal_ctor(arg)

    if func_name == "Fraction":
        if len(arg_nodes) not in (1, 2):
            raise ComputeError("Fraction() expects 1 or 2 arguments")
        allow_str = len(arg_nodes) == 1
        vals = [
            _eval_node(a, exact_floats=exact_floats, allow_numeric_str=allow_str)
            for a in arg_nodes
        ]
        return _parse_fraction_ctor(vals)

    allow_seq = func_name in ("sum", "min", "max")
    args = [
        _eval_node(a, exact_floats=exact_floats, allow_sequence=allow_seq)
        for a in arg_nodes
    ]

    if func_name == "abs":
        if len(args) != 1 or not _is_numeric(args[0]):
            raise ComputeError("abs() expects 1 numeric argument")
        return _check_result_bounds(abs(args[0]))

    if func_name == "round":
        if len(args) == 1:
            if not _is_numeric(args[0]):
                raise ComputeError("round() expects a numeric argument")
            return _check_int_bits(round(args[0]))
        if len(args) == 2:
            if not _is_numeric(args[0]):
                raise ComputeError("round() first argument must be numeric")
            ndigits = _require_exact_int(args[1], "round")
            if abs(ndigits) > MAX_ROUND_DIGITS:
                raise SandboxViolation(
                    f"round() ndigits exceeds limit (|ndigits| <= {MAX_ROUND_DIGITS})"
                )
            if isinstance(args[0], Decimal):
                with decimal.localcontext() as ctx:
                    ctx.prec = DECIMAL_PRECISION
                    ctx.rounding = decimal.ROUND_HALF_EVEN
                    return _check_decimal_bounds(round(args[0], ndigits))
            return _check_result_bounds(round(args[0], ndigits))
        raise ComputeError("round() expects 1 or 2 arguments")

    if func_name == "min":
        items = _flatten_variadic_numbers("min", args)
        return min(items, key=_compare_key)

    if func_name == "max":
        items = _flatten_variadic_numbers("max", args)
        return max(items, key=_compare_key)

    if func_name == "sum":
        if len(args) == 1 and isinstance(args[0], tuple):
            acc: NumericValue = 0
            for item in args[0]:
                acc = _safe_add(acc, item)
            return acc
        if len(args) == 2 and isinstance(args[0], tuple) and _is_numeric(args[1]):
            acc = args[1]
            for item in args[0]:
                acc = _safe_add(acc, item)
            return acc
        items = _flatten_variadic_numbers("sum", args, allow_single_sequence=False)
        acc = items[0]
        for item in items[1:]:
            acc = _safe_add(acc, item)
        return acc

    if func_name == "pow":
        if len(args) == 2:
            return _safe_pow(args[0], args[1])
        if len(args) == 3:
            base = _require_exact_int(args[0], "pow")
            exp = _require_exact_int(args[1], "pow")
            mod = _require_exact_int(args[2], "pow")
            if mod == 0:
                raise ComputeError("pow() modulus must not be zero")
            if abs(exp) > MAX_EXPONENT:
                raise SandboxViolation(
                    f"pow() exponent magnitude exceeds limit (|exp| <= {MAX_EXPONENT})"
                )
            try:
                return _check_int_bits(pow(base, exp, mod))
            except ValueError as exc:
                raise ComputeError(f"pow() error: {exc}") from exc
        raise ComputeError("pow() expects 2 or 3 arguments")

    if func_name == "sqrt":
        if len(args) != 1 or not _is_numeric(args[0]):
            raise ComputeError("sqrt() expects 1 numeric argument")
        x = args[0]
        if x < 0:
            raise ComputeError("sqrt() domain error: negative input")
        if isinstance(x, Decimal):
            with decimal.localcontext() as ctx:
                ctx.prec = DECIMAL_PRECISION
                ctx.rounding = decimal.ROUND_HALF_EVEN
                return _check_decimal_bounds(x.sqrt())
        return _check_float_finite(math.sqrt(_to_float_checked(x)))

    if func_name == "log":
        if len(args) == 1 and _is_numeric(args[0]):
            fx = _to_float_checked(args[0])
            if fx <= 0.0:
                raise ComputeError("log() domain error: argument must be positive")
            return _check_float_finite(math.log(fx))
        if len(args) == 2 and _is_numeric(args[0]) and _is_numeric(args[1]):
            fx = _to_float_checked(args[0])
            fb = _to_float_checked(args[1])
            if fx <= 0.0 or fb <= 0.0 or fb == 1.0:
                raise ComputeError("log() domain error: invalid argument or base")
            return _check_float_finite(math.log(fx, fb))
        raise ComputeError("log() expects 1 or 2 numeric arguments")

    if func_name == "log10":
        if len(args) != 1 or not _is_numeric(args[0]):
            raise ComputeError("log10() expects 1 numeric argument")
        fx = _to_float_checked(args[0])
        if fx <= 0.0:
            raise ComputeError("log10() domain error: argument must be positive")
        return _check_float_finite(math.log10(fx))

    if func_name == "log2":
        if len(args) != 1 or not _is_numeric(args[0]):
            raise ComputeError("log2() expects 1 numeric argument")
        fx = _to_float_checked(args[0])
        if fx <= 0.0:
            raise ComputeError("log2() domain error: argument must be positive")
        return _check_float_finite(math.log2(fx))

    if func_name == "exp":
        if len(args) != 1 or not _is_numeric(args[0]):
            raise ComputeError("exp() expects 1 numeric argument")
        fx = _to_float_checked(args[0])
        try:
            return _check_float_finite(math.exp(fx))
        except OverflowError as exc:
            raise ComputeError("exp() overflow") from exc

    if func_name in _TRIG_FUNCS:
        if len(args) != 1 or not _is_numeric(args[0]):
            raise ComputeError(f"{func_name}() expects 1 numeric argument")
        fx = _to_float_checked(args[0])
        return _check_float_finite(_TRIG_FUNCS[func_name](fx))

    if func_name == "floor":
        if len(args) != 1 or not _is_numeric(args[0]):
            raise ComputeError("floor() expects 1 numeric argument")
        return _check_int_bits(math.floor(args[0]))

    if func_name == "ceil":
        if len(args) != 1 or not _is_numeric(args[0]):
            raise ComputeError("ceil() expects 1 numeric argument")
        return _check_int_bits(math.ceil(args[0]))

    if func_name == "factorial":
        if len(args) != 1:
            raise ComputeError("factorial() expects 1 integer argument")
        n = _require_exact_int(args[0], "factorial")
        if n < 0:
            raise ComputeError("factorial() not defined for negative values")
        if n > MAX_FACTORIAL:
            raise SandboxViolation(
                f"factorial() argument exceeds sandbox limit (n <= {MAX_FACTORIAL})"
            )
        return _check_int_bits(math.factorial(n))

    if func_name == "gcd":
        if not args:
            raise ComputeError("gcd() expects at least 1 integer argument")
        if len(args) > MAX_VARIADIC_ARGS:
            raise SandboxViolation(
                f"gcd() exceeds maximum argument count ({MAX_VARIADIC_ARGS})"
            )
        ints = [_require_exact_int(a, "gcd") for a in args]
        return _check_int_bits(math.gcd(*ints))

    if func_name == "lcm":
        if not args:
            raise ComputeError("lcm() expects at least 1 integer argument")
        if len(args) > MAX_VARIADIC_ARGS:
            raise SandboxViolation(
                f"lcm() exceeds maximum argument count ({MAX_VARIADIC_ARGS})"
            )
        ints = [_require_exact_int(a, "lcm") for a in args]
        acc_lcm = abs(ints[0])
        for v in ints[1:]:
            if acc_lcm == 0 or v == 0:
                acc_lcm = 0
                break
            g = math.gcd(acc_lcm, abs(v))
            quot = abs(v) // g
            if acc_lcm.bit_length() + quot.bit_length() - 1 > MAX_INT_BITS:
                raise SandboxViolation(
                    f"lcm() result exceeds maximum bit-length limit ({MAX_INT_BITS} bits)"
                )
            acc_lcm = _check_int_bits(acc_lcm * quot)
        return acc_lcm

    if func_name == "comb":
        if len(args) != 2:
            raise ComputeError("comb() expects 2 integer arguments (n, k)")
        n = _require_exact_int(args[0], "comb")
        k = _require_exact_int(args[1], "comb")
        if n < 0 or k < 0:
            raise ComputeError("comb() requires non-negative integers")
        if n > MAX_COMBINATORIAL_N or k > MAX_COMBINATORIAL_N:
            raise SandboxViolation(
                f"comb() arguments exceed sandbox limit (<= {MAX_COMBINATORIAL_N})"
            )
        return _check_int_bits(math.comb(n, k))

    if func_name == "perm":
        if len(args) not in (1, 2):
            raise ComputeError("perm() expects 1 or 2 integer arguments (n[, k])")
        n = _require_exact_int(args[0], "perm")
        if n < 0:
            raise ComputeError("perm() requires non-negative integers")
        if n > MAX_COMBINATORIAL_N:
            raise SandboxViolation(
                f"perm() argument exceeds sandbox limit (n <= {MAX_COMBINATORIAL_N})"
            )
        if len(args) == 1:
            if n > MAX_FACTORIAL:
                raise SandboxViolation(
                    f"perm(n) without k exceeds factorial limit (n <= {MAX_FACTORIAL})"
                )
            return _check_int_bits(math.perm(n))
        k = _require_exact_int(args[1], "perm")
        if k < 0:
            raise ComputeError("perm() requires non-negative integers")
        if k > MAX_COMBINATORIAL_N:
            raise SandboxViolation(
                f"perm() k argument exceeds sandbox limit (k <= {MAX_COMBINATORIAL_N})"
            )
        if k > n:
            return 0
        # Guard bit-length before computing large permutations.
        est_bits = k * max(1, n.bit_length())
        if est_bits > MAX_INT_BITS * 2:
            raise SandboxViolation(
                f"perm() result exceeds maximum bit-length limit ({MAX_INT_BITS} bits)"
            )
        return _check_int_bits(math.perm(n, k))

    raise SandboxViolation(f"Function '{func_name}' is not allowed")


def _eval_node(
    node: ast.AST,
    *,
    exact_floats: bool = False,
    allow_numeric_str: bool = False,
    allow_sequence: bool = False,
) -> Any:
    """Recursively evaluate a whitelisted AST node (fail-closed)."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, exact_floats=exact_floats)

    if isinstance(node, ast.Constant):
        val = node.value
        if isinstance(val, bool):
            raise SandboxViolation("Boolean literals are not permitted in numeric expressions")
        if isinstance(val, int):
            return _check_int_bits(val)
        if isinstance(val, float):
            _check_float_finite(val)
            if exact_floats:
                return _check_decimal_bounds(Decimal(str(val)))
            return val
        if isinstance(val, str) and allow_numeric_str:
            return val
        raise SandboxViolation(
            f"Literal of type '{type(val).__name__}' is not permitted in numeric expressions"
        )

    if isinstance(node, ast.Name):
        if not isinstance(node.ctx, ast.Load):
            raise SandboxViolation("Only read-only identifier loads are permitted")
        name = node.id
        if name.startswith("_") or name.endswith("_") or "__" in name:
            raise SandboxViolation(f"Dunder/private identifier '{name}' is forbidden")
        if name in SAFE_CONSTANTS:
            val_const = SAFE_CONSTANTS[name]
            return Decimal(str(val_const)) if exact_floats else val_const
        raise SandboxViolation(f"Unknown or disallowed identifier: '{name}'")

    if isinstance(node, (ast.List, ast.Tuple)):
        if not allow_sequence:
            raise SandboxViolation(
                "Sequences are only permitted as arguments to sum(), min(), or max()"
            )
        if len(node.elts) > MAX_SEQUENCE_LEN:
            raise SandboxViolation(
                f"Sequence exceeds maximum length ({MAX_SEQUENCE_LEN})"
            )
        items = tuple(
            _eval_node(elt, exact_floats=exact_floats) for elt in node.elts
        )
        for item in items:
            if not _is_numeric(item):
                raise SandboxViolation("Sequence elements must be numeric")
        return items

    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand, exact_floats=exact_floats)
        if not _is_numeric(operand):
            raise SandboxViolation("Unary operators require a numeric operand")
        if isinstance(node.op, ast.UAdd):
            return _check_result_bounds(+operand)
        if isinstance(node.op, ast.USub):
            return _check_result_bounds(-operand)
        raise SandboxViolation(f"Unary operator '{type(node.op).__name__}' is not allowed")

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, exact_floats=exact_floats)
        right = _eval_node(node.right, exact_floats=exact_floats)
        op = node.op
        if isinstance(op, ast.Add):
            return _safe_add(left, right)
        if isinstance(op, ast.Sub):
            return _safe_sub(left, right)
        if isinstance(op, ast.Mult):
            return _safe_mul(left, right)
        if isinstance(op, ast.Div):
            return _safe_div(left, right)
        if isinstance(op, ast.FloorDiv):
            return _safe_floordiv(left, right)
        if isinstance(op, ast.Mod):
            return _safe_mod(left, right)
        if isinstance(op, ast.Pow):
            return _safe_pow(left, right)
        raise SandboxViolation(f"Binary operator '{type(op).__name__}' is not allowed")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise SandboxViolation(
                "Only direct calls to whitelisted math functions are permitted "
                "(attribute calls and chained calls are forbidden)"
            )
        if node.keywords:
            raise SandboxViolation("Keyword arguments are not permitted in numeric expressions")
        for arg_node in node.args:
            if isinstance(arg_node, ast.Starred):
                raise SandboxViolation("Starred argument unpacking is not permitted")
        func_name = node.func.id
        if func_name.startswith("_") or func_name.endswith("_") or "__" in func_name:
            raise SandboxViolation(f"Dunder/private call '{func_name}' is forbidden")
        return _eval_function_call(func_name, list(node.args), exact_floats=exact_floats)

    # Explicitly fail closed on every other AST construct (Attribute, Subscript,
    # Lambda, comprehensions, Import, NamedExpr, Compare, BoolOp, JoinedStr, etc.).
    raise SandboxViolation(
        f"AST construct '{type(node).__name__}' is not permitted in numeric expressions"
    )


def _is_terminating_decimal_denominator(den: int) -> bool:
    d = abs(den)
    if d == 0:
        return False
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    return d == 1


def _format_decimal_plain(d: Decimal) -> str:
    """Format a finite Decimal deterministically without spurious trailing zeros."""
    if d == 0:
        return "0"
    adj = d.adjusted()
    if -15 <= adj <= 30:
        s = format(d, "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s
    # Large or tiny magnitudes: deterministic normalized scientific notation.
    return format(d.normalize(), "g")


def _format_result(
    value: NumericValue, *, decimal_places: int | None = None
) -> tuple[int | float, str, str, str]:
    """Return ``(json_value, exact_str, decimal_str, result_type)``."""
    if decimal_places is not None:
        if not _is_real_int(decimal_places) or not (0 <= decimal_places <= MAX_ROUND_DIGITS):
            raise SandboxViolation(
                f"decimal_places must be an integer between 0 and {MAX_ROUND_DIGITS}"
            )

    if _is_real_int(value):
        result_type = "int"
        exact_str = str(value)
        json_val: int | float = int(value)
        if decimal_places is None:
            decimal_str = exact_str
        else:
            q = Decimal(10) ** (-decimal_places)
            with decimal.localcontext() as ctx:
                ctx.prec = max(DECIMAL_PRECISION, len(exact_str) + decimal_places + 4)
                ctx.rounding = decimal.ROUND_HALF_EVEN
                decimal_str = format(Decimal(value).quantize(q), "f")
        return json_val, exact_str, decimal_str, result_type

    if isinstance(value, Fraction):
        result_type = "fraction"
        exact_str = f"{value.numerator}/{value.denominator}"
        json_val = _to_float_checked(value)
        if decimal_places is not None:
            q = Decimal(10) ** (-decimal_places)
            with decimal.localcontext() as ctx:
                ctx.prec = max(DECIMAL_PRECISION, decimal_places + 16)
                ctx.rounding = decimal.ROUND_HALF_EVEN
                d = (Decimal(value.numerator) / Decimal(value.denominator)).quantize(q)
                decimal_str = format(d, "f")
        elif _is_terminating_decimal_denominator(value.denominator):
            d = _fraction_to_decimal(value)
            decimal_str = _format_decimal_plain(d)
        else:
            with decimal.localcontext() as ctx:
                ctx.prec = DEFAULT_NONTERMINATING_SIGFIGS
                ctx.rounding = decimal.ROUND_HALF_EVEN
                d = Decimal(value.numerator) / Decimal(value.denominator)
                decimal_str = _format_decimal_plain(d)
        return json_val, exact_str, decimal_str, result_type

    if isinstance(value, Decimal):
        result_type = "decimal"
        exact_str = _format_decimal_plain(value)
        json_val = _to_float_checked(value)
        if decimal_places is None:
            decimal_str = exact_str
        else:
            q = Decimal(10) ** (-decimal_places)
            with decimal.localcontext() as ctx:
                ctx.prec = max(DECIMAL_PRECISION, decimal_places + 16)
                ctx.rounding = decimal.ROUND_HALF_EVEN
                decimal_str = format(value.quantize(q), "f")
        return json_val, exact_str, decimal_str, result_type

    # IEEE-754 float
    fval = _check_float_finite(float(value))
    result_type = "float"
    exact_str = repr(fval)
    json_val = fval
    if decimal_places is None:
        decimal_str = _format_decimal_plain(Decimal(repr(fval)))
    else:
        q = Decimal(10) ** (-decimal_places)
        with decimal.localcontext() as ctx:
            ctx.prec = max(DECIMAL_PRECISION, decimal_places + 16)
            ctx.rounding = decimal.ROUND_HALF_EVEN
            decimal_str = format(Decimal(repr(fval)).quantize(q), "f")
    return json_val, exact_str, decimal_str, result_type


def evaluate_numeric_expression(
    expression: str,
    *,
    exact_floats: bool = False,
) -> NumericValue:
    """Parse and deterministically evaluate a numeric expression without ``eval()``.

    Args:
        expression: Single Python-syntax numeric expression.
        exact_floats: If True, interpret float literals as exact base-10 ``Decimal``.

    Returns:
        Evaluated numeric value (``int``, ``Fraction``, ``Decimal``, or finite ``float``).

    Raises:
        SandboxViolation: On any disallowed syntax/AST node or resource limit breach.
        ExpressionSyntaxError: On invalid syntax or empty input.
        ComputeError: On arithmetic domain errors (e.g., division by zero).
    """
    if not isinstance(expression, str):
        raise SandboxViolation("expression must be a string")
    if "\x00" in expression:
        raise SandboxViolation("Null bytes are not permitted in expressions")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise SandboxViolation(
            f"Expression length ({len(expression)}) exceeds limit ({MAX_EXPRESSION_LENGTH})"
        )
    stripped = expression.strip()
    if not stripped:
        raise ExpressionSyntaxError("Expression must not be empty")

    _check_raw_nesting(stripped)

    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError as exc:
        raise ExpressionSyntaxError(f"Invalid numeric expression syntax: {exc.msg}") from exc
    except RecursionError as exc:
        raise SandboxViolation(
            f"Expression nesting exceeds limit ({MAX_AST_DEPTH})"
        ) from exc

    _validate_ast_limits(tree)
    result = _eval_node(tree, exact_floats=exact_floats)
    if not _is_numeric(result):
        raise SandboxViolation("Expression must evaluate to a single numeric value")
    return _check_result_bounds(result)


def deterministic_compute(
    expression: str,
    decimal_places: int | None = None,
    exact_floats: bool = False,
) -> dict[str, Any]:
    """Evaluate a numeric expression deterministically in a strict AST sandbox.

    Args:
        expression: Numeric/mathematical expression (e.g. ``"17 * 23"``,
            ``"3 * 4 * 6"``, ``"Fraction(1, 3) + Fraction(2, 3)"``).
        decimal_places: Optional integer (0..50) to round the ``decimal`` output.
        exact_floats: If True, parse float literals as exact ``Decimal`` values.

    Returns:
        Structured dictionary with ``success``, ``value``, ``exact``, ``decimal``,
        ``result_type``, ``expression``, and ``error``.
    """
    expr_str = expression if isinstance(expression, str) else ""
    try:
        if not isinstance(exact_floats, bool):
            raise SandboxViolation("exact_floats must be a boolean")
        if decimal_places is not None and (
            not _is_real_int(decimal_places)
            or not (0 <= decimal_places <= MAX_ROUND_DIGITS)
        ):
            raise SandboxViolation(
                f"decimal_places must be an integer between 0 and {MAX_ROUND_DIGITS}"
            )
        raw_val = evaluate_numeric_expression(expression, exact_floats=exact_floats)
        json_val, exact_str, decimal_str, result_type = _format_result(
            raw_val, decimal_places=decimal_places
        )
        return {
            "success": True,
            "expression": expression,
            "value": json_val,
            "exact": exact_str,
            "decimal": decimal_str,
            "result_type": result_type,
            "error": None,
        }
    except ComputeError as exc:
        return {
            "success": False,
            "expression": expr_str,
            "value": None,
            "exact": None,
            "decimal": None,
            "result_type": None,
            "error": str(exc),
            "error_type": exc.error_type,
        }


def grant_compute_permissions(
    registry: ToolRegistry,
    roles: Sequence[str] | None = None,
    *,
    tool_name: str = TOOL_NAME,
) -> list[str]:
    """Ensure worker and orchestrator roles can invoke ``deterministic_compute``.

    Least-privilege invariant:
    - If a role already has permissions in ``registry._permissions``:
      - If ``tool_name`` is explicitly in ``forbidden_tools``, leave it denied.
      - Otherwise append ``tool_name`` to ``allowed_tools`` without widening
        ``allowed_categories`` or ``web_access``.
    - If a role has no permissions entry yet:
      - Register ``ToolPermissions(web_access=False, allowed_tools=[tool_name])``
        so the role receives ONLY the sandboxed compute tool.

    Returns:
        List of role names that now have access to ``tool_name``.
    """
    target_roles = tuple(roles) if roles is not None else WORKER_COMPUTE_ROLES
    granted: list[str] = []
    for role in target_roles:
        existing = registry._permissions.get(role)  # noqa: SLF001
        if existing is not None:
            if tool_name in existing.forbidden_tools:
                continue
            if tool_name not in existing.allowed_tools:
                existing.allowed_tools.append(tool_name)
            granted.append(role)
        else:
            registry.set_role_permissions(
                role,
                ToolPermissions(
                    web_access=False,
                    allowed_categories=[],
                    allowed_tools=[tool_name],
                    forbidden_tools=[],
                ),
            )
            granted.append(role)
    return granted


def build_compute_tool() -> Tool:
    """Construct the ``Tool`` descriptor for ``deterministic_compute``."""
    return Tool(
        name=TOOL_NAME,
        description=(
            "Evaluate a numeric or mathematical expression deterministically in a "
            "strict zero-eval AST sandbox (exact integer/Fraction/Decimal and "
            "IEEE-754 float arithmetic plus whitelisted pure math functions)."
        ),
        category=ToolCategory.MATH,
        parameters={
            "expression": {
                "type": "string",
                "description": (
                    "Numeric/math expression to evaluate "
                    "(e.g. '17 * 23', '3 * 4 * 6', 'Fraction(1, 3) + Fraction(2, 3)')"
                ),
                "required": True,
            },
            "decimal_places": {
                "type": "integer",
                "description": "Optional decimal places (0-50) for deterministic rounding",
                "required": False,
            },
            "exact_floats": {
                "type": "boolean",
                "description": "If true, parse float literals as exact base-10 Decimal values",
                "required": False,
            },
        },
        handler=deterministic_compute,
        side_effects=[SideEffect.READ_ONLY.value],
        destructive=False,
        allowed_callers=["direct", "chain"],
    )


def register_compute_tools(
    registry: ToolRegistry,
    *,
    grant_permissions: bool = True,
    roles: Sequence[str] | None = None,
    update: bool = True,
) -> int:
    """Register the deterministic compute tool (and optionally worker permissions).

    Args:
        registry: ToolRegistry to register with.
        grant_permissions: When True (default), grant least-privilege compute
            tool access to worker and orchestrator roles.
        roles: Optional custom role list (defaults to ``WORKER_COMPUTE_ROLES``).
        update: Whether to overwrite an existing registration.

    Returns:
        Number of tools registered (1).
    """
    registry.register_tool(build_compute_tool(), update=update)
    if grant_permissions:
        grant_compute_permissions(registry, roles=roles)
    return 1
