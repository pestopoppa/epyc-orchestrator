"""Static draft checks for worker_fast and frontdoor escalation boundaries."""

from __future__ import annotations

import ast
import json
import operator
import os
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from fractions import Fraction
from time import perf_counter

_MAX_TEXT = 16_384
_MAX_BUDGET_MS = 10.0


class CascadeDecision(StrEnum):
    ACCEPT = "ACCEPT"
    ESCALATE = "ESCALATE"
    NEURAL_FALLBACK = "NEURAL_FALLBACK"


class CheckResult(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    SKIP = "skip"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CascadeVerdict:
    decision: CascadeDecision
    checks_run: tuple[str, ...]
    failed_checks: tuple[str, ...]
    latency_ms: float
    supervision_label: int | None


@dataclass(frozen=True)
class DeterministicCheck:
    """Trusted, read-only callback. Callbacks must perform no I/O and return promptly."""

    name: str
    run: Callable[[str, str, dict | None], CheckResult]
    network: bool = False


def deterministic_cascade_enabled(features: object | None = None) -> bool:
    """Honor an explicit environment override or an optional Features attribute."""
    value = os.getenv("ORCHESTRATOR_FEATURE_DET_VERIFIER_CASCADE")
    if value is not None:
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return getattr(features, "det_verifier_cascade", False) is True


_JSON_ONLY = re.compile(
    r"\b(?:json[- ]only|only (?:valid )?json|json (?:output )?only|"
    r"(?:return|output|respond with) (?:a )?(?:valid )?json (?:object|array))\b",
    re.I,
)
_JSON_TYPES = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "integer": (int, Decimal),
    "number": (int, Decimal),
    "boolean": (bool,),
    "null": (type(None),),
}


def _validate_schema_subset(schema: dict, remaining: Iterator[int], depth: int = 0) -> None:
    if (
        next(remaining, None) is None
        or depth > 12
        or not isinstance(schema, dict)
        or schema.keys()
        - {
            "type",
            "required",
            "properties",
            "items",
            "additionalProperties",
            "title",
            "description",
        }
    ):
        raise ValueError("unsupported schema")
    kind = schema.get("type")
    if "type" in schema and (not isinstance(kind, str) or kind not in _JSON_TYPES):
        raise ValueError("unsupported schema type")
    required = schema.get("required", [])
    properties = schema.get("properties", {})
    if (
        not isinstance(required, list)
        or not all(isinstance(key, str) for key in required)
        or not isinstance(properties, dict)
        or type(schema.get("additionalProperties", True)) is not bool
    ):
        raise ValueError("invalid schema")
    for child in properties.values():
        _validate_schema_subset(child, remaining, depth + 1)
    if "items" in schema:
        _validate_schema_subset(schema["items"], remaining, depth + 1)


def _matches_schema(value: object, schema: dict) -> bool:
    kind = schema.get("type")
    if kind is not None and type(value) not in _JSON_TYPES[kind]:
        return False
    if kind == "integer" and isinstance(value, Decimal) and value != value.to_integral_value():
        return False
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        return (
            all(key in value for key in schema.get("required", ()))
            and (schema.get("additionalProperties", True) or value.keys() <= properties.keys())
            and all(
                _matches_schema(value[key], child)
                for key, child in properties.items()
                if key in value
            )
        )
    if isinstance(value, list) and "items" in schema:
        return all(_matches_schema(item, schema["items"]) for item in value)
    return True


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def json_schema_check(prompt: str, draft: str, output_schema: dict | None) -> CheckResult:
    if output_schema is None and not _JSON_ONLY.search(prompt):
        return CheckResult.SKIP
    try:
        value = json.loads(
            draft,
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
            parse_float=Decimal,
        )
    except ValueError:
        return CheckResult.FAIL
    if output_schema is not None:
        try:
            _validate_schema_subset(output_schema, iter(range(256)))
        except ValueError:
            return CheckResult.UNKNOWN
        if not _matches_schema(value, output_schema):
            return CheckResult.FAIL
    elif re.search(r"\bjson object\b", prompt, re.I) and not isinstance(value, dict):
        return CheckResult.FAIL
    elif re.search(r"\bjson array\b", prompt, re.I) and not isinstance(value, list):
        return CheckResult.FAIL
    return CheckResult.PASS


_PYTHON_ONLY = re.compile(
    r"\b(?:only (?:the )?python(?: (?:code|source))?|python[- ]code[- ]only|"
    r"python (?:code|source) only|only (?:the )?code in python|python only)\b",
    re.I,
)
_PYTHON_FENCE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.I | re.S)


def python_ast_check(prompt: str, draft: str, output_schema: dict | None) -> CheckResult:
    if not _PYTHON_ONLY.search(prompt):
        return CheckResult.SKIP
    draft = draft.strip()
    match = _PYTHON_FENCE.fullmatch(draft)
    try:
        tree = ast.parse(match[1] if match else draft)
    except SyntaxError:
        return CheckResult.FAIL
    return CheckResult.PASS if tree.body else CheckResult.FAIL


_NUMBER = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,2})?"
_EXPRESSION = re.compile(r"[0-9eE+*/%(). \t-]+")
_OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def _arithmetic(node: ast.AST, source: str) -> Fraction:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        literal = ast.get_source_segment(source, node)
        if literal is not None and re.fullmatch(_NUMBER, literal):
            return Fraction(literal)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _arithmetic(node.operand, source)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left = _arithmetic(node.left, source)
        right = _arithmetic(node.right, source)
        if isinstance(node.op, ast.Pow) and right.denominator == 1 and abs(right) <= 16:
            result = left ** int(right)
        elif type(node.op) in _OPERATIONS:
            result = Fraction(_OPERATIONS[type(node.op)](left, right))
        else:
            raise ValueError("unsupported operation")
        if max(result.numerator.bit_length(), result.denominator.bit_length()) <= 1024:
            return result
    raise ValueError("unsupported expression")


def arithmetic_consistency_check(
    prompt: str, draft: str, output_schema: dict | None
) -> CheckResult:
    expression = (
        re.sub(r"^(?:what is|calculate|compute|evaluate|solve)\s+", "", prompt.strip(), flags=re.I)
        .rstrip("?=")
        .strip()
    )
    if not expression or len(expression) > 128 or not _EXPRESSION.fullmatch(expression):
        return CheckResult.SKIP
    answer = draft.strip()
    if len(answer) > 128 or not re.fullmatch(rf"[+-]?{_NUMBER}", answer):
        return CheckResult.UNKNOWN
    try:
        expected = _arithmetic(ast.parse(expression, mode="eval").body, expression)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return CheckResult.UNKNOWN
    if Fraction(answer) == expected:
        return CheckResult.PASS
    # A finite decimal cannot express a repeating rational exactly.
    denominator = expected.denominator
    for factor in (2, 5):
        while denominator % factor == 0:
            denominator //= factor
    return CheckResult.FAIL if denominator == 1 else CheckResult.UNKNOWN


_MCQ = re.compile(
    r"\b(?:answer|reply|respond|return|output)\s+(?:with\s+)?(?:only\s+)?"
    r"(?:a single|one|the option|the correct|a)\s+letter\b",
    re.I,
)
_OPTION = re.compile(r"^[ \t]*([A-Z])[.)\]:][ \t]+", re.M)
_NON_EMPTY = re.compile(
    r"\b(?:non[- ]?empty\s+(?:answer|response|output)|do not leave (?:it|the answer) blank)\b", re.I
)
_LEAKAGE = re.compile(r"<tool_call\b|^\s*Traceback \(most recent call last\):", re.I | re.M)


def format_constraint_check(prompt: str, draft: str, output_schema: dict | None) -> CheckResult:
    answer = draft.strip()
    if not answer or _LEAKAGE.search(answer):
        return CheckResult.FAIL
    if _MCQ.search(prompt):
        options = set(_OPTION.findall(prompt))
        if not re.fullmatch(r"[A-Za-z]", answer) or (options and answer.upper() not in options):
            return CheckResult.FAIL
        return CheckResult.PASS
    return CheckResult.PASS if _NON_EMPTY.search(prompt) else CheckResult.SKIP


DEFAULT_CHECKS = (
    DeterministicCheck("format_constraint_check", format_constraint_check),
    DeterministicCheck("json_schema_check", json_schema_check),
    DeterministicCheck("python_ast_check", python_ast_check),
    DeterministicCheck("arithmetic_consistency_check", arithmetic_consistency_check),
)


def verify_deterministic_cascade(
    prompt: str,
    draft: str,
    *,
    output_schema: dict | None = None,
    features: object | None = None,
    checks: Iterable[DeterministicCheck] = DEFAULT_CHECKS,
    budget_ms: float = _MAX_BUDGET_MS,
) -> CascadeVerdict:
    """Call before a neural critic. Labels describe deterministic constraints only.

    The deadline is cooperative. A late callback's result is discarded, and no
    subsequent callback is started. Only register bounded, trusted callbacks.
    """
    started = perf_counter()
    ran: list[str] = []
    failed: list[str] = []
    decision = CascadeDecision.NEURAL_FALLBACK
    if (
        deterministic_cascade_enabled(features)
        and 0 < budget_ms <= _MAX_BUDGET_MS
        and isinstance(prompt, str)
        and isinstance(draft, str)
        and len(prompt) <= _MAX_TEXT
        and len(draft) <= _MAX_TEXT
    ):
        passed = unknown = aborted = False
        try:
            for check in checks:
                if check.network or (perf_counter() - started) * 1000 >= budget_ms:
                    aborted = True
                    break
                result = check.run(prompt, draft, output_schema)
                if result is not CheckResult.SKIP:
                    ran.append(check.name)
                if (perf_counter() - started) * 1000 >= budget_ms:
                    aborted = True
                    break
                if result is CheckResult.FAIL:
                    failed.append(check.name)
                elif result is CheckResult.PASS:
                    passed = True
                elif result is not CheckResult.SKIP:
                    unknown = True
        except Exception:
            aborted = True
        if not aborted and (perf_counter() - started) * 1000 < budget_ms:
            if failed:
                decision = CascadeDecision.ESCALATE
            elif passed and not unknown:
                decision = CascadeDecision.ACCEPT
    label = {CascadeDecision.ACCEPT: 1, CascadeDecision.ESCALATE: 0}.get(decision)
    return CascadeVerdict(
        decision, tuple(ran), tuple(failed), (perf_counter() - started) * 1000, label
    )
