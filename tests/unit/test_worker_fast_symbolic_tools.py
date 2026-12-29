"""worker_fast_symbolic_tools: sandboxed SymPy/Python-math tools + fail-closed loop."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from src.api.routes.worker_fast_symbolic import is_symbolic_math_eligible, run_worker_fast_symbolic
from src.features import Features, features
from src.tools.symbolic_math import SYMBOLIC_TOOL_SCHEMAS, dispatch_symbolic_tool


def d(name, **kw):
    return dispatch_symbolic_tool(name, kw)


def test_math_eval_exact_no_float_drift():
    r = d("math_eval", expr="1/10 + 2/10")
    assert r["ok"] and r["exact"] == "3/10" and abs(r["result"]["approx"] - 0.3) < 1e-15
    assert d("math_eval", expr="2^100")["exact"] == str(2**100)
    assert d("math_eval", expr="sqrt(8)")["exact"] == "2*sqrt(2)"


def test_solve_linear_quadratic_system():
    assert d("symbolic_solve", equations="2*x + 3 = 11")["result"]["solutions"] == [{"x": "4"}]
    q = d("symbolic_solve", equations="x^2 - 5*x + 6")["result"]["solutions"]
    assert {s["x"] for s in q} == {"2", "3"}
    s = d("symbolic_solve", equations=["x + y = 3", "x - y = 1"], symbols=["x", "y"])
    assert s["result"]["solutions"] == [{"x": "2", "y": "1"}]
    n = d("symbolic_solve", equations=["x*y = 6", "x + y = 5"])
    assert n["ok"] and len(n["result"]["solutions"]) == 2


@pytest.mark.parametrize(
    "kw,expected",
    [
        (dict(expr="(x+1)**2 - x**2", op="simplify"), "2*x + 1"),
        (dict(expr="(x+1)**2", op="expand"), "x**2 + 2*x + 1"),
        (dict(expr="x**2 - 1", op="factor"), "(x - 1)*(x + 1)"),
        (dict(expr="x**3", op="diff", var="x", order=2), "6*x"),
        (dict(expr="2*x", op="integrate", var="x"), "x**2"),
        (dict(expr="x**2", op="integrate", var="x", point="0", arg2="3"), "9"),
        (dict(expr="sin(x)/x", op="limit", var="x", point="0"), "1"),
        (dict(expr="exp(x)", op="series", var="x", order=3), "x**2/2 + x + 1"),
        (dict(expr="12", op="gcd", arg2="18"), "6"),
        (dict(expr="4", op="lcm", arg2="6"), "12"),
        (dict(expr="360", op="factorint"), "{'2': 3, '3': 2, '5': 1}"),
        (dict(expr="10", op="binomial", arg2="3"), "120"),
    ],
)
def test_transform_all_ops(kw, expected):
    r = d("symbolic_transform", **kw)
    assert r["ok"], r
    assert r["exact"] == expected


def test_transform_unknown_op_fails_closed():
    assert not d("symbolic_transform", expr="x", op="eval")["ok"]


def test_python_math_basic():
    assert d("python_math", code="import math\nmath.factorial(10)")["exact"] == "3628800"
    assert d("python_math", code="from fractions import Fraction\nresult = Fraction(1,3)+Fraction(1,6)")["exact"] == "1/2"
    assert d("python_math", code="print(sum(range(101)))")["exact"] == "5050"
    assert d("python_math", code="import sympy\nsympy.isprime(97)")["exact"] == "True"


@pytest.mark.parametrize(
    "code",
    [
        "__import__('os')",
        "open('/etc/passwd').read()",
        "exec('1')",
        "eval('1')",
        "getattr(int, 'real')",
        "().__class__.__base__.__subclasses__()",
        "x = [].__class__.__mro__",
        "import os",
        "import subprocess",
        "import socket",
        "from os import system",
        "import numpy\nnumpy.load('x')",
        "import sympy\nsympy.os.system('id')",
        "'{0.__class__}'.format(1)",
        "globals()",
    ],
)
def test_python_math_rejects_escapes(code):
    r = d("python_math", code=code)
    assert not r["ok"] and r["error"]


def test_infinite_loop_killed_within_timeout():
    t0 = time.perf_counter()
    r = d("python_math", code="while True:\n    pass", timeout_ms=250)
    assert not r["ok"] and r["error"] == "timeout"
    assert time.perf_counter() - t0 < 1.5


def test_huge_exponent_rejected():
    assert d("python_math", code="10**(10**9)")["error"] == "exponent_too_large"
    assert d("math_eval", expr="10**(10**9)")["error"] == "exponent_too_large"
    assert d("math_eval", expr="2**20000")["error"] == "exponent_too_large"


def test_dispatcher_never_raises():
    assert not dispatch_symbolic_tool("nope", "{}")["ok"]
    assert not dispatch_symbolic_tool("math_eval", "{bad json")["ok"]
    assert not dispatch_symbolic_tool("math_eval", "[1]")["ok"]
    assert not dispatch_symbolic_tool("math_eval", {"expr": "1", "evil": 1})["ok"]
    assert not dispatch_symbolic_tool("math_eval", {})["ok"]


def test_schemas_cover_four_tools():
    names = {s["function"]["name"] for s in SYMBOLIC_TOOL_SCHEMAS}
    assert names == {"math_eval", "symbolic_solve", "symbolic_transform", "python_math"}
    json.dumps(SYMBOLIC_TOOL_SCHEMAS)


def test_eligibility_narrow():
    assert is_symbolic_math_eligible("Solve 2x + 3 = 11 for x")
    assert is_symbolic_math_eligible("What is the gcd of 84 and 36?")
    assert not is_symbolic_math_eligible("Summarize this article about cats")
    assert not is_symbolic_math_eligible("Write a function: def f(x): compute 3")
    assert not is_symbolic_math_eligible("")


# ---------------------------------------------------------------- loop
class FakePrims:
    def __init__(self, script, meta=None):
        self.script = list(script)
        self.calls = []
        self.meta = meta or {}

    def chat_completion_call(self, messages, **kw):
        self.calls.append((list(messages), kw))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    def get_last_inference_meta(self):
        return self.meta


def tc(name, args, cid="c1"):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


def tool_resp(*calls):
    return {"content": "", "tool_calls": list(calls), "finish_reason": "tool_calls"}


def text_resp(text, finish="stop"):
    return {"content": text, "tool_calls": [], "finish_reason": finish}


REQ = SimpleNamespace(prompt="Solve 2*x + 3 = 11", context="")


def run(prims, **kw):
    return run_worker_fast_symbolic(REQ, prims, "direct", **kw)


def test_one_turn_loop():
    p = FakePrims([tool_resp(tc("symbolic_solve", json.dumps({"equations": "2*x+3=11"}))), text_resp("x = 4")])
    out = run(p)
    assert out["answer"] == "x = 4" and out["tool_calls_used"] == 1
    assert out["routing_strategy"] == "direct:dm_fast_worker_symbolic_tools"
    assert [t["function"]["name"] for t in p.calls[0][1]["tools"]] == ["math_eval", "symbolic_solve", "symbolic_transform", "python_math"] and p.calls[0][1]["temperature"] == 0.0
    assert p.calls[1][0][-1]["role"] == "tool"


def test_two_turn_loop():
    p = FakePrims([
        tool_resp(tc("math_eval", {"expr": "2*4+3"})),
        tool_resp(tc("python_math", {"code": "result = 11"}, "c2")),
        text_resp("11"),
    ])
    out = run(p)
    assert out and out["tool_calls_used"] == 2


@pytest.mark.parametrize(
    "script",
    [
        [tool_resp(tc("math_eval", {"expr": "__import__(1)"}))],  # tool error
        [tool_resp(tc("rm_rf", {}))],  # unknown tool
        [tool_resp(tc("math_eval", "{bad json"))],  # parse error
        [tool_resp(tc("python_math", {"code": "while True: pass", "timeout_ms": 50}))],  # arg rejected
        [tool_resp(tc("symbolic_solve", {"equations": "x = x + 1"}))],  # empty result
        [tool_resp(tc("math_eval", {"expr": "1"}))] * 3,  # exceeds max turns
        [RuntimeError("boom")],
        [text_resp("4")],  # no tool used -> not a symbolic answer
        [tool_resp(tc("math_eval", {"expr": "1"})), text_resp("")],
    ],
)
def test_fail_closed_returns_none(script):
    p = FakePrims(script)
    out = run(p)
    assert out is None


def test_truncated_and_low_confidence_fall_back():
    call = tool_resp(tc("math_eval", {"expr": "2+2"}))
    assert run(FakePrims([call, text_resp("4", finish="length")])) is None
    assert run(FakePrims([call, text_resp("4")], meta={"completion_reason": "length"})) is None
    assert run(FakePrims([call, text_resp("4")], meta={"confidence": 0.01})) is None
    assert run(FakePrims([call, text_resp("4")], meta={"confidence": 0.99}))["answer"] == "4"


def test_primitives_without_chat_completion_call():
    assert run(SimpleNamespace()) is None


def test_flag_default_off_and_env(monkeypatch):
    assert Features().worker_fast_symbolic_tools is False
    monkeypatch.delenv("WORKER_FAST_SYMBOLIC_TOOLS", raising=False)
    assert features().worker_fast_symbolic_tools is False
