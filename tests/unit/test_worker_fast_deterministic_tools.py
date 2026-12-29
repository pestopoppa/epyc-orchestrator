import json
import sys
from dataclasses import replace
from types import ModuleType

import pytest

from src.tools.worker_fast_tools import (
    DeterministicToolRegistry,
    DeterministicToolSpec,
    build_default_worker_fast_registry,
    datetime_calc,
    json_query,
    select_packs_for_prompt,
    text_stats_regex,
)


@pytest.fixture
def registry():
    return build_default_worker_fast_registry(include_symbolic=False)


def test_plugin_registration_and_openai_schema():
    registry = DeterministicToolRegistry()
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    spec = DeterministicToolSpec("double", "Double an integer", schema, lambda n: {"value": n * 2})
    registry.register(spec)

    assert registry.list_specs(("core",)) == [spec]
    assert registry.list_specs(()) == []
    assert registry.openai_schemas() == [
        {
            "type": "function",
            "function": {"name": "double", "description": spec.description, "parameters": schema},
        }
    ]
    reply = registry.dispatch("double", '{"n":21}')
    assert reply == {
        "ok": True,
        "tool": "double",
        "pack": "core",
        "result": {"value": 42},
        "exact": True,
        "error": None,
        "elapsed_ms": reply["elapsed_ms"],
    }
    assert reply["elapsed_ms"] >= 0


def test_registration_rejects_duplicate_and_network_atomically():
    registry = DeterministicToolRegistry()
    spec = DeterministicToolSpec("local", "Local tool", {}, lambda: {})
    registry.register(spec)
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register(spec)
    network = replace(spec, name="remote", network=True)
    with pytest.raises(ValueError, match="Network"):
        registry.register_pack([replace(spec, name="other"), network])
    assert registry.list_specs() == [spec]
    opted_in = DeterministicToolRegistry(allow_network=True)
    opted_in.register(network)
    assert opted_in.list_specs() == [network]


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("missing", {}),
        ("text_stats_regex", "{"),
        ("text_stats_regex", '["text"]'),
        ("text_stats_regex", '{"text": NaN}'),
        ("text_stats_regex", '{"text": 1e999}'),
        ("text_stats_regex", {"text": "a", "unknown": True}),
    ],
)
def test_dispatch_fails_closed(registry, tool, arguments):
    reply = registry.dispatch(tool, arguments)
    assert reply["tool"] == tool
    assert reply["ok"] is False
    assert reply["exact"] is False
    assert reply["result"] is None
    assert reply["error"]


def test_dispatch_timeout_stops_cpu_bound_tool():
    def spin():
        while True:
            pass

    registry = DeterministicToolRegistry()
    registry.register(DeterministicToolSpec("spin", "Spin the CPU", {}, spin, timeout_ms=40))
    reply = registry.dispatch("spin", {})
    assert reply["ok"] is False
    assert "timed out" in reply["error"]
    assert reply["elapsed_ms"] < 1000


def test_default_registry_selects_packs_and_loads_optional_symbolic(monkeypatch, registry):
    assert [spec.pack for spec in registry.list_specs()] == [
        "text_structure",
        "datetime",
        "json_data",
    ]
    assert [item["function"]["name"] for item in registry.openai_schemas(("datetime",))] == [
        "datetime_calc"
    ]
    module_name = "src.tools.symbolic_math"
    monkeypatch.setitem(sys.modules, module_name, None)
    assert build_default_worker_fast_registry().list_specs(("symbolic",)) == []
    module = ModuleType(module_name)

    def evaluate(expression: str):
        return {"value": expression}

    for name in ("math_eval", "symbolic_solve", "symbolic_transform", "python_math"):
        setattr(module, name, evaluate)
    monkeypatch.setitem(sys.modules, module_name, module)
    symbolic = build_default_worker_fast_registry()
    assert [spec.name for spec in symbolic.list_specs(("symbolic",))] == [
        "math_eval",
        "symbolic_solve",
        "symbolic_transform",
        "python_math",
    ]
    assert symbolic.dispatch("math_eval", {"expression": "2 + 2"})["result"] == {"value": "2 + 2"}


def test_text_stats_and_counts():
    assert text_stats_regex("strawberry", char="r")["char_occurrences"] == 3
    assert text_stats_regex(
        "One two.\nThree four!\nFive?", char="e", substring="one", case_sensitive=False
    ) == {
        "char_count": 26,
        "non_whitespace_chars": 22,
        "word_count": 5,
        "line_count": 3,
        "sentence_count": 3,
        "char_occurrences": 4,
        "substring_occurrences": 1,
    }
    assert (
        text_stats_regex("AaAaA", substring="aa", case_sensitive=False)["substring_occurrences"]
        == 2
    )


def test_regex_extraction_and_match_limit(registry):
    reply = registry.dispatch(
        "text_stats_regex", {"text": "AB-42 ab-17", "pattern": r"ab-\d+", "case_sensitive": False}
    )
    assert reply["ok"] and reply["exact"]
    assert reply["result"]["matches"] == ["AB-42", "ab-17"]
    result = text_stats_regex("a " * 73, pattern="a")
    assert result["match_count"] == 73
    assert result["matches"] == ["a"] * 50
    assert result["matches_truncated"]


@pytest.mark.parametrize("pattern", ["(a+)+$", "(?:a{1,4}){20}$", "x" * 257, "["])
def test_regex_rejects_nested_quantifiers_and_invalid_patterns(registry, pattern):
    reply = registry.dispatch("text_stats_regex", {"text": "a" * 100 + "!", "pattern": pattern})
    assert reply["ok"] is False
    assert reply["result"] is None


def test_regex_timeout_for_ambiguous_alternatives(registry):
    reply = registry.dispatch("text_stats_regex", {"text": "a" * 100 + "!", "pattern": "(a|aa)+$"})
    assert reply["ok"] is False
    assert "timed out" in reply["error"]


@pytest.mark.parametrize(
    ("op", "arguments", "expected"),
    [
        ("weekday", {"date1": "2026-12-29"}, {"weekday": "Tuesday"}),
        ("weekday", {"date1": "2000-02-29"}, {"weekday": "Tuesday"}),
        ("is_leap_year", {"date1": "2000-02-29"}, {"is_leap_year": True}),
        ("is_leap_year", {"date1": "1900-02-28"}, {"is_leap_year": False}),
        ("day_of_year", {"date1": "2000-03-01"}, {"day_of_year": 61}),
        (
            "diff",
            {"date1": "1999-03-01", "date2": "2000-03-01"},
            {"days": 366, "seconds": 31_622_400},
        ),
        (
            "diff",
            {"date1": "2026-12-29T09:00:00-05:00", "date2": "2026-12-29T14:00:01Z"},
            {"days": 0, "seconds": 1},
        ),
        ("add", {"date1": "2000-02-22", "weeks": 1, "days": 1}, {"date": "2000-03-01"}),
        (
            "add",
            {"date1": "2000-02-29T18:00:00Z", "hours": 6},
            {"date": "2000-03-01T00:00:00+00:00"},
        ),
        ("age_years", {"date1": "2000-02-29", "date2": "2026-02-28"}, {"age_years": 25}),
    ],
)
def test_datetime_operations(op, arguments, expected):
    assert datetime_calc(op, **arguments) == expected


@pytest.mark.parametrize(
    ("date1", "tz_from", "tz_to", "expected"),
    [
        ("2026-12-29T12:00:00", "UTC", "America/New_York", "2026-12-29T07:00:00-05:00"),
        ("2026-07-01T08:00:00", "America/New_York", "UTC", "2026-07-01T12:00:00+00:00"),
        ("2026-11-01T01:30:00-05:00", "America/New_York", "UTC", "2026-11-01T06:30:00+00:00"),
    ],
)
def test_datetime_timezone_conversion(registry, date1, tz_from, tz_to, expected):
    reply = registry.dispatch(
        "datetime_calc", dict(op="convert_tz", date1=date1, tz_from=tz_from, tz_to=tz_to)
    )
    assert reply["ok"] and reply["exact"]
    assert reply["result"] == {"datetime": expected}


@pytest.mark.parametrize(
    ("date1", "tz_from"),
    [
        ("2026-12-29T12:00:00", "Invalid/Zone"),
        ("2026-11-01T01:30:00", "America/New_York"),
        ("2026-03-08T02:30:00", "America/New_York"),
    ],
)
def test_datetime_invalid_tz_fails_closed(registry, date1, tz_from):
    reply = registry.dispatch(
        "datetime_calc", dict(op="convert_tz", date1=date1, tz_from=tz_from, tz_to="UTC")
    )
    assert reply["ok"] is False
    assert reply["error"]


def test_json_nested_path_filter_and_sort(registry):
    low = {"active": True, "score": 2}
    high = {"active": True, "score": 10}
    rows = [low, {"active": 1, "score": 82}, high]
    assert json_query({"data": rows}, "$.data[2].score") == {"value": 10}
    assert json_query(rows, "0.score") == {"value": 2}
    reply = registry.dispatch(
        "json_query",
        json.dumps(
            dict(
                data={"rows": rows},
                path="rows",
                filter_key="active",
                filter_eq=True,
                sort_by="score",
                descending=True,
            )
        ),
    )
    assert reply["ok"] and reply["exact"]
    assert reply["result"] == {"value": [high, low]}


@pytest.mark.parametrize(
    ("aggregate", "expected"),
    [("sum", 12), ("mean", 4), ("min", 2), ("max", 8), ("count", 3), ("distinct", [2, 8])],
)
def test_json_aggregation(aggregate, expected):
    rows = [{"score": 2}, {"score": 8}, {"score": 2}]
    assert json_query(rows, aggregate=aggregate, field="score") == {"value": expected}


def test_json_decimal_sum_and_distinct_structures():
    assert json_query([0.1, 0.2], aggregate="sum") == {"value": 0.3}
    assert json_query([True, 1, 1.0, {"a": 1}, {"a": 1.0}], aggregate="distinct") == {
        "value": [True, 1, {"a": 1}]
    }


@pytest.mark.parametrize("data", ["{", "[NaN]", "[Infinity]", "[1e400]", ["x" * 204_801]])
def test_json_invalid_data_fails_closed(registry, data):
    reply = registry.dispatch("json_query", {"data": data})
    assert reply["ok"] is False
    assert reply["error"]


def test_input_and_output_caps(registry):
    assert not registry.dispatch("text_stats_regex", {"text": "a" * 20_001})["ok"]
    assert not registry.dispatch("json_query", {"data": ["a" * 20_000]})["ok"]
    assert registry.dispatch("json_query", {"data": ["a" * 150_000], "aggregate": "count"})[
        "result"
    ] == {"value": 1}
    data = ["é" * 102_398]
    assert registry.dispatch("json_query", {"data": data, "aggregate": "count"})["result"] == {
        "value": 1
    }
    assert not registry.dispatch("json_query", {"data": [data[0] + "é"], "aggregate": "count"})[
        "ok"
    ]


@pytest.mark.parametrize(
    ("prompt", "context", "expected"),
    [
        ("How many r in strawberry?", "", ("text_structure",)),
        ("Use regex to extract invoice IDs.", "", ("text_structure",)),
        ("What day of the week was 2000-02-29?", "", ("datetime",)),
        ("What is the weekday of 2026-12-29?", "", ("datetime",)),
        ("Convert 09:00 UTC to America/New_York.", "", ("datetime",)),
        ("Solve for x: x^2 = 4", "", ("symbolic",)),
        ("What is 23 * 42?", "", ("symbolic",)),
        ("Sort these rows by score.", 'JSON: [{"score": 1}]', ("json_data",)),
        ("Filter JSON by status.", "", ("json_data",)),
        (
            "Count the words, then give me the weekday of 2026-12-29.",
            "",
            ("text_structure", "datetime"),
        ),
        ("Write a poem about strawberries.", "", ()),
        ("Write a short story about time zones.", "", ()),
        ("Continue the story.", 'JSON: [{"text": "There once was an owl."}]', ()),
        ("Summarize this document.", "", ()),
    ],
)
def test_select_packs_for_prompt(prompt, context, expected):
    assert select_packs_for_prompt(prompt, context) == expected


# ---- integration: unified 7-tool registry + run_worker_fast_deterministic_tools ----
from types import SimpleNamespace  # noqa: E402

from src.api.routes.worker_fast_symbolic import run_worker_fast_deterministic_tools  # noqa: E402

_SEVEN = {
    "math_eval", "symbolic_solve", "symbolic_transform", "python_math",
    "text_stats_regex", "datetime_calc", "json_query",
}


def test_real_seven_tool_registry_dispatch():
    reg = build_default_worker_fast_registry(include_symbolic=True)
    assert {s.name for s in reg.list_specs()} == _SEVEN
    assert {s.name for s in reg.list_specs(("symbolic",))} == _SEVEN - {"text_stats_regex", "datetime_calc", "json_query"}
    calls = [
        ("math_eval", {"expr": "2+3*4"}, "exact", "14"),
        ("symbolic_solve", {"equations": "x**2-4=0"}, "solutions", [{"x": "-2"}, {"x": "2"}]),
        ("symbolic_transform", {"expr": "x**2", "op": "diff", "var": "x"}, "exact", "2*x"),
        ("python_math", {"code": "result = sum(range(5))"}, "result", "10"),
        ("text_stats_regex", {"text": "a b a", "char": "a"}, "char_occurrences", 2),
        ("datetime_calc", {"op": "weekday", "date1": "2024-01-01"}, "weekday", "Monday"),
        ("json_query", {"data": "[1,2]", "aggregate": "sum"}, "value", 3),
    ]
    for name, args, key, want in calls:
        out = reg.dispatch(name, args)
        assert out["ok"], (name, out)
        assert out["result"][key] == want


class _Prims:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def chat_completion_call(self, messages, **kw):
        self.calls.append(kw)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    def get_last_inference_meta(self):
        return {}


def _tc(name, args):
    return {"id": "c1", "type": "function", "function": {"name": name, "arguments": args}}


def _tool(*c):
    return {"content": "", "tool_calls": list(c), "finish_reason": "tool_calls"}


def _text(t):
    return {"content": t, "tool_calls": [], "finish_reason": "stop"}


@pytest.mark.parametrize(
    "prompt,context,call,pack,answer",
    [
        ("How many words are in 'a b c'?", "", _tc("text_stats_regex", {"text": "a b c"}), "text_structure", "3"),
        ("What weekday is 2024-01-01?", "", _tc("datetime_calc", {"op": "weekday", "date1": "2024-01-01"}), "datetime", "Monday"),
        ("Sum the values with json_query", '{"a": 1}', _tc("json_query", {"data": "[1,2]", "aggregate": "sum"}), "json_data", "3"),
        ("Calculate 2 + 3 * 4", "", _tc("math_eval", {"expr": "2+3*4"}), "symbolic", "14"),
    ],
)
def test_run_deterministic_one_turn(prompt, context, call, pack, answer):
    p = _Prims([_tool(call), _text(answer)])
    out = run_worker_fast_deterministic_tools(SimpleNamespace(prompt=prompt, context=context), p, "direct")
    assert out and out["answer"] == answer and out["tool_calls_used"] == 1
    names = {t["function"]["name"] for t in p.calls[0]["tools"]}
    reg = build_default_worker_fast_registry(include_symbolic=True)
    assert names == {s.name for s in reg.list_specs((pack,))}


def test_run_deterministic_no_pack_returns_none_without_model_call():
    p = _Prims([])
    assert run_worker_fast_deterministic_tools(SimpleNamespace(prompt="Tell me a joke", context=""), p, "direct") is None
    assert p.calls == []


def test_run_deterministic_fail_open_on_tool_error_and_wrong_pack_tool():
    req = SimpleNamespace(prompt="What weekday is 2024-01-01?", context="")
    bad = _tc("datetime_calc", {"op": "weekday", "date1": "not-a-date"})
    assert run_worker_fast_deterministic_tools(req, _Prims([_tool(bad)]), "direct") is None
    off_pack = _tc("math_eval", {"expr": "1+1"})  # not offered for a datetime prompt
    assert run_worker_fast_deterministic_tools(req, _Prims([_tool(off_pack)]), "direct") is None


ROWS = [{"k": "a", "v": 3, "x": 0}, {"k": "b", "v": 4, "x": 2}, {"k": "a", "v": 5, "x": 3}]


def test_json_query_dict_and_list_data_and_string_filters():
    import json as _json

    assert json_query(ROWS, filter="k == 'a'", aggregate="sum", field="v") == {"value": 8}
    assert json_query(_json.dumps(ROWS), filter="x > 1", aggregate="count") == {"value": 2}
    assert json_query(ROWS, filter="k=a", aggregate="count") == {"value": 2}
    assert json_query(ROWS, filter={"x": {">": 1}}, aggregate="count") == {"value": 2}
    assert json_query(ROWS, filter={"k": "b"}, aggregate="count") == {"value": 1}
    assert json_query({"d": ROWS}, path="d", filter="x >= 2", aggregate="count") == {"value": 2}


def test_json_query_alias_kwargs(registry):
    reply = registry.dispatch(
        "json_query", {"data": ROWS, "where": "k == 'a'", "op": "sum", "key": "v"}
    )
    assert reply["ok"] and reply["result"] == {"value": 8}
    assert json_query({"d": [1, 2]}, query="d", agg="count") == {"value": 2}


def test_json_query_crisp_error_hint(registry):
    reply = registry.dispatch("json_query", {"data": ROWS, "bogus": 1})
    assert reply["ok"] is False and "aggregate (count|sum" in reply["error"]
    reply = registry.dispatch("json_query", {"data": ROWS, "filter": "nonsense"})
    assert reply["ok"] is False and "json_query args:" in reply["error"]
