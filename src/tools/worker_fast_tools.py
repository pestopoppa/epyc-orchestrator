"""Bounded deterministic function tools for worker_fast."""

from __future__ import annotations

import inspect
import json
import math
import multiprocessing
import re
from collections.abc import Callable, Iterable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from fractions import Fraction
from importlib import import_module
from mmap import mmap
from threading import Lock
from time import monotonic
from typing import Any, get_origin
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_MAX_TEXT = 20_000
_MAX_JSON_BYTES = 200 * 1024
_MAX_ARGUMENT_BYTES = 6 * _MAX_JSON_BYTES + _MAX_TEXT
_MAX_PATTERN = 256
_MAX_MATCHES = 50
_WORKER_BUFFER = 4 + 4 * (_MAX_TEXT + 512)
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def _bounded_json(value: Any, limit: int, *, byte_limit: bool = False) -> str:
    pieces = []
    remaining = limit
    encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for piece in encoder.iterencode(value):
        remaining -= len(piece)
        if byte_limit and remaining >= 0 and not piece.isascii():
            remaining += len(piece) - len(piece.encode("utf-8", "surrogatepass"))
        if remaining < 0:
            raise ValueError(
                f"JSON exceeds the {limit:,} {'byte' if byte_limit else 'character'} limit"
            )
        pieces.append(piece)
    return "".join(pieces)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Nonfinite JSON number: {value}")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        _reject_json_constant(value)
    return number


def _load_json(value: str, limit: int = _MAX_JSON_BYTES) -> Any:
    if len(value) > limit or len(value.encode("utf-8", "surrogatepass")) > limit:
        raise ValueError(f"JSON exceeds the {limit:,} byte limit")
    return json.loads(value, parse_constant=_reject_json_constant, parse_float=_finite_float)


def _invoke(buffer: mmap, fn: Callable[..., dict[str, Any]], arguments: dict[str, Any]) -> None:
    try:
        result = fn(**arguments)
        if not isinstance(result, dict):
            raise TypeError("Tool must return a dictionary")
        encoded = '{"result":' + _bounded_json(result, _MAX_TEXT) + "}"
    except BaseException as exc:
        encoded = json.dumps({"error": f"{type(exc).__name__}: {exc}"[:400]}, ensure_ascii=False)

    payload = encoded.encode("utf-8", "surrogatepass")
    buffer[4 : 4 + len(payload)] = payload
    buffer[:4] = len(payload).to_bytes(4, "big")


def _run_bounded(
    fn: Callable[..., dict[str, Any]],
    arguments: dict[str, Any],
    deadline: float,
    timeout_ms: int,
) -> dict[str, Any]:
    timeout_error = f"Tool timed out after {timeout_ms} ms"
    if monotonic() >= deadline:
        raise TimeoutError(timeout_error)

    # The Linux worker uses fork so registered Python callables can include closures.
    # Shared memory keeps results bounded without blocking on a pipe during cleanup.
    with mmap(-1, _WORKER_BUFFER) as buffer:
        worker = multiprocessing.get_context("fork").Process(
            target=_invoke, args=(buffer, fn, arguments), daemon=True
        )
        worker.start()
        try:
            worker.join(max(0, deadline - monotonic()))
            if worker.is_alive() or monotonic() > deadline:
                raise TimeoutError(timeout_error)
            length = int.from_bytes(buffer[:4], "big")
            if worker.exitcode != 0 or not length:
                raise RuntimeError("Tool worker exited without a result")
            response = json.loads(buffer[4 : 4 + length].decode("utf-8", "surrogatepass"))
            if "error" in response:
                raise ValueError(response["error"])
            return response["result"]
        finally:
            if worker.is_alive():
                worker.kill()
                worker.join()
            worker.close()


@dataclass(frozen=True)
class DeterministicToolSpec:
    name: str
    description: str
    schema: dict[str, Any]
    fn: Callable[..., dict[str, Any]]
    timeout_ms: int = 250
    network: bool = False
    pack: str = "core"

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": deepcopy(self.schema),
            },
        }


class DeterministicToolRegistry:
    """Register trusted implementations with JSON inputs, outputs, and a hard deadline.

    Implementations must be deterministic and side-effect-free. The network flag
    declares a capability and requires explicit registry opt-in.
    """

    def __init__(self, *, allow_network: bool = False) -> None:
        self._allow_network = allow_network
        self._specs: dict[str, DeterministicToolSpec] = {}
        self._lock = Lock()

    def register(self, spec: DeterministicToolSpec) -> None:
        self.register_pack((spec,))

    def register_pack(self, specs: Iterable[DeterministicToolSpec]) -> None:
        pending: dict[str, DeterministicToolSpec] = {}
        for spec in specs:
            if spec.name in pending:
                raise ValueError(f"Duplicate tool: {spec.name}")
            if spec.network and not self._allow_network:
                raise ValueError(f"Network tool is disallowed: {spec.name}")
            if type(spec.timeout_ms) is not int or spec.timeout_ms <= 0:
                raise ValueError("Tool timeout must be a positive integer in milliseconds")
            if not spec.name or not spec.pack or not callable(spec.fn):
                raise ValueError("Tool needs a name, pack, and callable")
            pending[spec.name] = spec
        with self._lock:
            for name in pending:
                if name in self._specs:
                    raise ValueError(f"Duplicate tool: {name}")
            self._specs.update(pending)

    def list_specs(self, packs: Sequence[str] | None = None) -> list[DeterministicToolSpec]:
        with self._lock:
            registered = tuple(self._specs.values())
        return [spec for spec in registered if packs is None or spec.pack in packs]

    def openai_schemas(self, packs: Sequence[str] | None = None) -> list[dict[str, Any]]:
        return [spec.to_openai_schema() for spec in self.list_specs(packs)]

    def dispatch(self, name: str, arguments: str | dict[str, Any]) -> dict[str, Any]:
        started = monotonic()
        result = None
        pack = None
        exact = False
        error = None
        try:
            with self._lock:
                spec = self._specs.get(name) if isinstance(name, str) else None
            if spec is None:
                raise ValueError("Unknown tool")
            pack = spec.pack
            # An embedded JSON document can grow when escaped inside this envelope.
            if isinstance(arguments, str):
                kwargs = _load_json(arguments, _MAX_ARGUMENT_BYTES)
            else:
                kwargs = arguments
            if not isinstance(kwargs, dict) or any(not isinstance(key, str) for key in kwargs):
                raise ValueError("Tool arguments must be a JSON object")
            if not isinstance(arguments, str):
                encoded = _bounded_json(kwargs, _MAX_ARGUMENT_BYTES, byte_limit=True)
                kwargs = _load_json(encoded, _MAX_ARGUMENT_BYTES)
            result = _run_bounded(
                spec.fn, kwargs, started + spec.timeout_ms / 1000, spec.timeout_ms
            )
            if result.get("ok") is False:
                error = str(result.get("error") or "Tool reported failure")[:400]
                result = None
            else:
                exact = result.get("exact", True) is True
        except Exception as exc:
            error = str(exc)[:400] or type(exc).__name__
        return {
            "ok": error is None,
            "tool": name,
            "pack": pack,
            "result": result,
            "exact": exact,
            "error": error,
            "elapsed_ms": (monotonic() - started) * 1000,
        }


def _check_text(value: str, label: str, limit: int = _MAX_TEXT) -> None:
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError(f"{label} must be a string of at most {limit:,} characters")


def _check_regex(pattern: str, flags: int) -> None:
    # Use the same parsed structure as re.compile so escapes, character classes,
    # noncapturing groups and inline modifiers receive the regex engine's semantics.
    from re import _parser

    repeats = {_parser.MAX_REPEAT, _parser.MIN_REPEAT, _parser.POSSESSIVE_REPEAT}

    def check(nodes: Any, repeated: bool = False) -> None:
        for op, argument in nodes:
            if op in repeats:
                lower, upper, children = argument
                if repeated and lower != upper:
                    raise ValueError("Nested regex quantifiers are disallowed")
                check(children, repeated or upper > 1)
            elif op is _parser.SUBPATTERN:
                check(argument[-1], repeated)
            elif op is _parser.BRANCH:
                for branch in argument[1]:
                    check(branch, repeated)
            elif op in {_parser.ASSERT, _parser.ASSERT_NOT}:
                check(argument[1], repeated)
            elif op is _parser.ATOMIC_GROUP:
                check(argument, repeated)
            elif op is _parser.GROUPREF_EXISTS:
                for branch in argument[1:]:
                    if branch is not None:
                        check(branch, repeated)

    check(_parser.parse(pattern, flags))


def _text_stats_regex(
    text: str,
    pattern: str | None = None,
    char: str | None = None,
    substring: str | None = None,
    case_sensitive: bool = True,
) -> dict[str, Any]:
    _check_text(text, "text")
    if type(case_sensitive) is not bool:
        raise ValueError("case_sensitive must be a boolean")
    result = {
        "char_count": len(text),
        "non_whitespace_chars": sum(not char.isspace() for char in text),
        "word_count": len(re.findall(r"\b\w+(?:['’]\w+)*\b", text)),
        "line_count": len(text.splitlines()),
        "sentence_count": len(re.findall(r"[^.!?\s][^.!?]*", text)),
    }
    if char is not None:
        _check_text(char, "char", 1)
        if not char:
            raise ValueError("char must contain one character")
        folded_char = char.casefold()
        result["char_occurrences"] = (
            text.count(char)
            if case_sensitive
            else sum(letter.casefold() == folded_char for letter in text)
        )
    if substring is not None:
        _check_text(substring, "substring")
        if not substring:
            raise ValueError("substring must be nonempty")
        result["substring_occurrences"] = (
            text.count(substring) if case_sensitive else text.casefold().count(substring.casefold())
        )
    if pattern is not None:
        _check_text(pattern, "pattern", _MAX_PATTERN)
        flags = 0 if case_sensitive else re.IGNORECASE
        _check_regex(pattern, flags)
        matches: list[str] = []
        remaining = _MAX_TEXT - 512
        match_count = 0
        for match_count, match in enumerate(re.finditer(pattern, text, flags), start=1):
            if match_count <= _MAX_MATCHES and remaining > 0:
                value = match.group()
                remaining -= len(json.dumps(value, ensure_ascii=False)) + 1
                if remaining >= 0:
                    matches.append(value)
        result.update(
            match_count=match_count, matches=matches, matches_truncated=match_count > len(matches)
        )
    return result


def text_stats_regex(
    text: str,
    pattern: str | None = None,
    char: str | None = None,
    substring: str | None = None,
    case_sensitive: bool = True,
) -> dict[str, Any]:
    """Count Unicode characters, words, lines and punctuation-delimited sentences.

    Substring matches are nonoverlapping. Regex matches are whole matches in order.
    """
    if pattern is None:
        return _text_stats_regex(text, pattern, char, substring, case_sensitive)
    arguments = dict(
        text=text, pattern=pattern, char=char, substring=substring, case_sensitive=case_sensitive
    )
    return _run_bounded(_text_stats_regex, arguments, monotonic() + 0.250, 250)


def _parse_datetime(value: str, label: str) -> datetime:
    _check_text(value, label, 64)
    return datetime.fromisoformat(value)


def _get_zone(name: str | None, label: str) -> ZoneInfo:
    _check_text(name, label, 255)
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown timezone: {name}") from exc


def _localize(value: datetime, zone: ZoneInfo) -> datetime:
    instants = set()
    for fold in (0, 1):
        instant = value.replace(tzinfo=zone, fold=fold).astimezone(timezone.utc)
        if instant.astimezone(zone).replace(tzinfo=None) == value:
            instants.add(instant)
    if len(instants) != 1:
        raise ValueError("Local time is ambiguous or nonexistent; provide an explicit UTC offset")
    return instants.pop()


def datetime_calc(
    op: str,
    date1: str,
    date2: str | None = None,
    days: int | None = None,
    weeks: int | None = None,
    hours: int | None = None,
    tz_from: str | None = None,
    tz_to: str | None = None,
) -> dict[str, Any]:
    """Compute ISO date operations, using date2 as the end date for diff and age."""
    _check_text(op, "op", 32)
    first = _parse_datetime(date1, "date1")
    if op == "weekday":
        return {"weekday": _WEEKDAYS[first.weekday()]}
    if op == "day_of_year":
        return {"day_of_year": first.timetuple().tm_yday}
    if op == "is_leap_year":
        from calendar import isleap

        return {"is_leap_year": isleap(first.year)}
    if op in ("diff", "age_years"):
        second = _parse_datetime(date2, "date2")
        if op == "diff":
            delta = second - first
            seconds = delta.total_seconds()
            return {"days": delta.days, "seconds": seconds if delta.microseconds else int(seconds)}
        if second.date() < first.date():
            raise ValueError("date2 must be on or after date1 for age_years")
        had_birthday = (second.month, second.day) >= (first.month, first.day)
        return {"age_years": second.year - first.year - int(not had_birthday)}
    if op == "add":
        if any(value is not None and type(value) is not int for value in (days, weeks, hours)):
            raise ValueError("days, weeks and hours must be integers")
        result = first + timedelta(days=days or 0, weeks=weeks or 0, hours=hours or 0)
        try:
            date.fromisoformat(date1)
            date_only = True
        except ValueError:
            date_only = False
        return {
            "date": result.date().isoformat() if date_only and not hours else result.isoformat()
        }
    if op == "convert_tz":
        destination = _get_zone(tz_to, "tz_to")
        if first.tzinfo is None:
            first = _localize(first, _get_zone(tz_from, "tz_from"))
        elif tz_from is not None:
            first = first.astimezone(_get_zone(tz_from, "tz_from"))
        return {"datetime": first.astimezone(destination).isoformat()}
    raise ValueError(f"Unknown datetime operation: {op}")


_PATH_TOKEN = re.compile(r"(?:\[(\d+)\]|\.?([^.[\]]+))")


def _extract_path(value: Any, path: str) -> Any:
    if path == "$":
        return value
    if path.startswith(("$.", "$[")):
        path = path[1:]
    pos = 0
    while pos < len(path):
        match = _PATH_TOKEN.match(path, pos)
        if match is None or (pos and path[pos] not in ".["):
            raise ValueError(f"Invalid JSON path near {path[pos : pos + 32]!r}")
        index, key = match.groups()
        token = index or key
        if index is None and isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and token.isascii() and token.isdigit():
            offset = int(token)
            if offset >= len(value):
                raise ValueError(f"JSON path index out of range: {offset}")
            value = value[offset]
        else:
            raise ValueError(f"JSON path component not found: {token}")
        pos = match.end()
    return value


def _json_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return type(left) in (int, float) and type(right) in (int, float) and left == right
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    return left == right


def _distinct_key(value: Any) -> Any:
    if isinstance(value, dict):
        return ("object", frozenset((key, _distinct_key(item)) for key, item in value.items()))
    if isinstance(value, list):
        return ("array", tuple(map(_distinct_key, value)))
    if type(value) in (int, float):
        return ("number", value)
    return (type(value), value)


def _aggregate(values: list[Any], operation: str, field: str | None) -> Any:
    if operation == "count":
        return len(values) if field is None else sum(value is not None for value in values)
    if operation == "distinct":
        distinct = {}
        for value in values:
            distinct.setdefault(_distinct_key(value), value)
        return list(distinct.values())
    if operation in ("sum", "mean"):
        if any(type(value) not in (int, float) for value in values):
            raise ValueError("sum and mean require numbers")
        if operation == "sum" and all(type(value) is int for value in values):
            return sum(values)
        if not values:
            raise ValueError("mean requires at least one value")
        total = sum(Fraction(str(value)) for value in values)
        return float(total / len(values) if operation == "mean" else total)
    if operation == "min":
        return min(values)
    if operation == "max":
        return max(values)
    raise ValueError(f"Unknown JSON aggregate: {operation}")


_JQ_HINT = (
    "json_query args: data (JSON text|list|dict, required), path, filter "
    "(dict or 'k == \"a\"' / 'x > 1'), filter_key, filter_eq, sort_by, descending, "
    "aggregate (count|sum|mean|min|max|distinct), field"
)
_JQ_ALIASES = {
    "op": "aggregate",
    "agg": "aggregate",
    "key": "field",
    "where": "filter",
    "query": "path",
    "json_path": "path",
}
_JQ_CMP = re.compile(r"^\s*([A-Za-z_][\w.\-]*)\s*(==|!=|>=|<=|=|>|<)\s*(.+?)\s*$")
_JQ_OPS = {
    "==": lambda a, b: _json_equal(a, b),
    "=": lambda a, b: _json_equal(a, b),
    "!=": lambda a, b: not _json_equal(a, b),
    ">": lambda a, b: a > b,
    "<": lambda a, b: a < b,
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
}


def _jq_literal(text: str) -> Any:
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    try:
        return json.loads(text)
    except ValueError:
        return text


def _jq_conditions(spec: Any) -> list[tuple[str, str, Any]]:
    """Parse a dict or simple comparison string into (key, op, value); never evals."""
    if isinstance(spec, str):
        match = _JQ_CMP.match(spec)
        if not match:
            raise ValueError("bad filter")
        return [(match[1], match[2], _jq_literal(match[3]))]
    if isinstance(spec, dict) and spec:
        out = []
        for key, cond in spec.items():
            if isinstance(cond, dict) and cond and all(op in _JQ_OPS for op in cond):
                out.extend((key, op, val) for op, val in cond.items())
            else:
                out.append((key, "==", cond))
        return out
    raise ValueError("bad filter")


def _jq_match(row: dict, conditions: list[tuple[str, str, Any]]) -> bool:
    for key, op, want in conditions:
        if key not in row:
            return False
        have = row[key]
        if op in (">", "<", ">=", "<="):
            if any(type(v) not in (int, float) for v in (have, want)):
                return False
        if not _JQ_OPS[op](have, want):
            return False
    return True


def json_query(
    data: str | dict | list,
    path: str | None = None,
    filter_key: str | None = None,
    filter_eq: Any = None,
    sort_by: str | None = None,
    descending: bool = False,
    aggregate: str | None = None,
    field: str | None = None,
    filter: Any = None,  # noqa: A002 - model-facing parameter name
    **aliases: Any,
) -> dict[str, Any]:
    """Select a path, filter and sort rows, then optionally aggregate selected values."""
    local = {"path": path, "aggregate": aggregate, "field": field, "filter": filter}
    for name, value in aliases.items():
        target = _JQ_ALIASES.get(name)
        if target is None:
            raise ValueError(f"Unknown argument '{name}'. {_JQ_HINT}")
        if local[target] is None:
            local[target] = value
    path, aggregate, field, filter = (local[k] for k in ("path", "aggregate", "field", "filter"))
    try:
        return _json_query(
            data, path, filter_key, filter_eq, sort_by, descending, aggregate, field, filter
        )
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"{str(exc)[:160]}. {_JQ_HINT}") from None


def _json_query(data, path, filter_key, filter_eq, sort_by, descending, aggregate, field, flt):
    if isinstance(data, (dict, list)):
        data = _bounded_json(data, _MAX_JSON_BYTES, byte_limit=True)
    if not isinstance(data, str):
        raise ValueError("data must be JSON text, an object or an array")
    value = _load_json(data)
    for label, parameter in (
        ("path", path),
        ("filter_key", filter_key),
        ("sort_by", sort_by),
        ("aggregate", aggregate),
        ("field", field),
    ):
        if parameter is not None:
            _check_text(parameter, label)
    if type(descending) is not bool:
        raise ValueError("descending must be a boolean")
    if path:
        value = _extract_path(value, path)
    conditions = _jq_conditions(flt) if flt is not None else []
    if filter_key is not None or sort_by is not None or conditions:
        if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
            raise ValueError("Filtering and sorting require an array of objects")
        if filter_key is not None:
            value = [
                row
                for row in value
                if filter_key in row and _json_equal(row[filter_key], filter_eq)
            ]
        if conditions:
            value = [row for row in value if _jq_match(row, conditions)]
        if sort_by is not None:
            value = sorted(value, key=lambda row: row[sort_by], reverse=descending)
    if aggregate is not None:
        if not isinstance(value, list):
            raise ValueError("Aggregation requires an array")
        if field is not None:
            value = [row[field] for row in value]
        value = _aggregate(value, aggregate, field)
    result = {"value": value}
    _bounded_json(result, _MAX_TEXT)
    return result


def _schema(properties: dict[str, Any], *required: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


def _symbolic_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    types = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        dict: "object",
        list: "array",
        tuple: "array",
    }
    annotations = inspect.get_annotations(fn, eval_str=True)
    properties = {}
    required = []
    for parameter in inspect.signature(fn).parameters.values():
        if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
            continue
        annotation = annotations.get(parameter.name, str)
        json_type = types.get(get_origin(annotation) or annotation)
        properties[parameter.name] = {"type": json_type} if json_type else {}
        if parameter.default is inspect.Parameter.empty:
            required.append(parameter.name)
    return _schema(properties, *required)


def build_default_worker_fast_registry(include_symbolic: bool = True) -> DeterministicToolRegistry:
    registry = DeterministicToolRegistry()
    string = {"type": "string"}
    boolean = {"type": "boolean"}
    integer = {"type": "integer"}
    registry.register_pack(
        (
            DeterministicToolSpec(
                "text_stats_regex",
                "Count characters, words, lines, sentences, substrings or regex matches.",
                _schema(
                    {
                        "text": string,
                        "pattern": {"type": "string", "maxLength": _MAX_PATTERN},
                        "char": {"type": "string", "minLength": 1, "maxLength": 1},
                        "substring": string,
                        "case_sensitive": boolean,
                    },
                    "text",
                ),
                _text_stats_regex,
                pack="text_structure",
            ),
            DeterministicToolSpec(
                "datetime_calc",
                "Compute exact calendar/timezone math. Use op='add' with days/weeks/hours to shift date1; op='diff' with date1 and date2 for days between dates; op='weekday', 'day_of_year', 'is_leap_year', 'convert_tz', or 'age_years'.",
                _schema(
                    {
                        "op": {
                            "enum": [
                                "weekday",
                                "diff",
                                "add",
                                "is_leap_year",
                                "day_of_year",
                                "convert_tz",
                                "age_years",
                            ]
                        },
                        "date1": string,
                        "date2": string,
                        "days": integer,
                        "weeks": integer,
                        "hours": integer,
                        "tz_from": string,
                        "tz_to": string,
                    },
                    "op",
                    "date1",
                ),
                datetime_calc,
                pack="datetime",
            ),
            DeterministicToolSpec(
                "json_query",
                "Query JSON: data (text/list/dict), optional path, filter, sort_by, aggregate (+field). Example: data='[{\"k\":\"a\",\"v\":3}]', filter='k == \"a\"', aggregate='sum', field='v'. filter is a dict ({k: v} or {k: {\">\": 1}}) or 'x > 1'. Aggregates on object lists need field.",
                _schema(
                    {
                        "data": {"type": ["string", "object", "array"]},
                        "path": string,
                        "filter": {"type": ["string", "object"]},
                        "filter_key": string,
                        "filter_eq": {},
                        "sort_by": string,
                        "descending": boolean,
                        "aggregate": {"enum": ["count", "sum", "mean", "min", "max", "distinct"]},
                        "field": string,
                    },
                    "data",
                ),
                json_query,
                pack="json_data",
            ),
        )
    )
    if include_symbolic:
        module_name = "src.tools.symbolic_math"
        try:
            symbolic = import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name != module_name:
                raise
        else:
            for name in ("math_eval", "symbolic_solve", "symbolic_transform", "python_math"):
                fn = getattr(symbolic, name, None)
                if callable(fn):
                    registry.register(
                        DeterministicToolSpec(
                            name,
                            inspect.getdoc(fn) or name,
                            _symbolic_schema(fn),
                            fn,
                            timeout_ms=1000,
                            pack="symbolic",
                        )
                    )
    return registry


_SYMBOLIC_PROMPT = re.compile(
    r"\b(?:solve\b.*(?:equation|\bfor\b|=)|equations?|polynomial|factorize|factorise|"
    r"derivative|integral|differentiate|antiderivative|square root|factorial|"
    r"(?:evaluate|simplify|expand|factor)\b.*(?:expression|\d|\bx\b))"
    r"|\\(?:frac|sqrt|sum|prod|binom|int)\b"
)
_MATH_WORD_PROMPT = re.compile(
    r"\b(?:how many ways|how much\b|total\s+(?:cost|earnings|revenue|number|sum)|"
    r"probability|remainder|divisible|prime\s+number|gcd|lcm|binomial|"
    r"perimeter|area\s+of|volume\s+of|average\s+of|percent|%)\b|####|\\boxed"
)
_ARITHMETIC_PROMPT = re.compile(
    r"\b(?:calculate|compute|what is)\b.*\d\s*[-+*/^×÷]\s*-?\d"
    r"|(?:^|\s)\d+\s*[-+*/^×÷]\s*-?\d+\s*\??$"
)
_ISO_DATE_PROMPT = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_TEXT_PROMPT = re.compile(
    r"\b(?:regex|regular expressions?|text stats|word count|line count|character count|"
    r"count\b.*\b(?:words?|lines?|sentences?|letters?|characters?|substrings?|occurrences?)\b|"
    r"how many\s+(?:times\b.*\b(?:letter|character|word|substring)|"
    r"words?|lines?|sentences?|letters?|characters?|occurrences?)\b|"
    r"(?:how many|count(?: the)?)\s+['\"]?\w['\"]?s?(?!\w)"
    r"(?:\s+(?:are\s+(?:there\s+)?)?in\b|[?]|$))"
)
_DATETIME_PROMPT = re.compile(
    r"\b(?:weekdays?|day of (?:the )?(?:week|year)|leap years?|time ?zones?|"
    r"how old|age in years|date (?:difference|arithmetic)|"
    r"(?:days?|weeks?|hours?)\s+(?:are\s+)?(?:between|until|after|before|from)\b|"
    r"(?:add|subtract)\b.*\b(?:days?|weeks?|hours?)\b|"
    r"(?:convert|time in)\b.*\b(?:utc|gmt|est|edt|pst|pdt)\b)"
)
_JSON_PROMPT = re.compile(
    r"\b(?:query|extract|filter|sort|aggregate|count|sum|mean|min|max|distinct|average|"
    r"select|lookup|look up)\b"
)
_JSON_CONTEXT = re.compile(r"\bjson\b|(?:^|\s)[{\[]\s*(?:\{|\x22)")
_CREATIVE_PROMPT = re.compile(
    r"^\s*(?:please\s+)?(?:write|draft|compose|tell|create|continue)\b"
    r"[^.!?\n]{0,40}\b(?:story|poem|novel|scene|dialogue|essay|song)\b"
)


def select_packs_for_prompt(prompt: str, context: str = "") -> tuple[str, ...]:
    """Select packs from task cues without consulting a model or loading a tool."""
    prompt_lower = prompt.lower()
    if _CREATIVE_PROMPT.search(prompt_lower):
        return ()
    packs: list[str] = []
    no_dates = _ISO_DATE_PROMPT.sub("", prompt_lower)
    explicit_symbolic = bool(
        _SYMBOLIC_PROMPT.search(prompt_lower) or _ARITHMETIC_PROMPT.search(no_dates)
    )
    for pack, pattern in (
        ("text_structure", _TEXT_PROMPT),
        ("datetime", _DATETIME_PROMPT),
    ):
        if pattern.search(prompt_lower):
            packs.append(pack)
    if _JSON_PROMPT.search(prompt_lower) and (
        _JSON_CONTEXT.search(prompt_lower) or _JSON_CONTEXT.search(context.lower())
    ):
        packs.append("json_data")
    if explicit_symbolic or (
        not packs
        and _MATH_WORD_PROMPT.search(prompt_lower)
        and len(re.findall(r"\d+", no_dates)) >= 2
    ):
        packs.insert(0, "symbolic")
    return tuple(packs)


_PACK_CATEGORY = {"symbolic": "MATH", "text_structure": "DATA", "datetime": "DATA", "json_data": "DATA"}


def _make_registry_handler(det: DeterministicToolRegistry, name: str) -> Callable[..., Any]:
    def handler(**kwargs: Any) -> Any:
        out = det.dispatch(name, kwargs)
        if not out.get("ok"):
            raise ValueError(out.get("error") or "deterministic tool failed")
        return out["result"]

    handler.__name__ = f"deterministic_{name}"
    return handler


def register_deterministic_tools(
    registry: Any, det_registry: DeterministicToolRegistry | None = None
) -> int:
    """Register Pack 1 + Pack 2 deterministic tools as read-only ToolRegistry tools.

    Idempotent: names already registered are skipped. Grants least-privilege
    access (this tool only) to the shared worker/orchestrator role set.
    Returns the number of newly registered tools.
    """
    from src.tool_registry import SideEffect, Tool, ToolCategory
    from src.tools.compute import WORKER_COMPUTE_ROLES, grant_compute_permissions

    det = det_registry or build_default_worker_fast_registry(include_symbolic=True)
    count = 0
    for spec in det.list_specs():
        if spec.network:
            continue
        if spec.name not in registry._tools:  # noqa: SLF001
            props = spec.schema.get("properties", {}) or {}
            required = set(spec.schema.get("required", []) or [])
            params = {
                k: {**(v if isinstance(v, dict) else {}), "required": k in required}
                for k, v in props.items()
            }
            registry.register_tool(
                Tool(
                    name=spec.name,
                    description=spec.description,
                    category=getattr(ToolCategory, _PACK_CATEGORY.get(spec.pack, "DATA")),
                    parameters=params,
                    handler=_make_registry_handler(det, spec.name),
                    side_effects=[SideEffect.READ_ONLY.value],
                    destructive=False,
                    allowed_callers=["direct", "chain"],
                ),
                update=True,
            )
            count += 1
        grant_compute_permissions(
            registry, roles=(*WORKER_COMPUTE_ROLES, "worker_coder"), tool_name=spec.name
        )
    return count


_HINT_USAGE = {
    "math_eval": "exact arithmetic expression",
    "symbolic_solve": "solve equations exactly",
    "symbolic_transform": "simplify/expand/factor/diff/integrate",
    "python_math": "exact number theory/combinatorics",
    "text_stats_regex": "exact char/word/line/regex counts",
    "datetime_calc": "exact date/weekday/timezone math",
    "json_query": "query/aggregate JSON data",
}


def build_deterministic_tool_prompt_hint(
    prompt: str,
    context: str = "",
    *,
    packs: Iterable[str] | None = None,
    dm_decision: str | None = None,
    registry: DeterministicToolRegistry | None = None,
) -> str:
    """Compact hint naming ONLY tools of matching packs; "" when nothing matches."""
    selected = select_packs_for_prompt(prompt or "", context or "")
    if packs is not None:
        allowed = set(packs)
        selected = tuple(p for p in selected if p in allowed)
    if not selected:
        return ""
    det = registry or build_default_worker_fast_registry(include_symbolic=True)
    lines = []
    for spec in det.list_specs(selected):
        lines.append(f"- {spec.name}: {_HINT_USAGE.get(spec.name, spec.description.split('.')[0])}")
    if not lines:
        return ""
    head = "Exact deterministic tools available; call them instead of computing by hand"
    if dm_decision:
        head += f" (DM: {dm_decision})"
    return head + ":\n" + "\n".join(lines)
