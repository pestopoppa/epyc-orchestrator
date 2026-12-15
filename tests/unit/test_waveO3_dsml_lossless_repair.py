import json

from src.backends.dsml_tool_repair import repair_dsml_tool_calls
from src.backends.llama_server import _repair_stream_tool_calls

U = "[UNK_BYTE_0xefbd9c｜DSML｜]"


def C(t):
    return f"</{U}DSML{U} {t}>"


def _tc(i, args, name="f"):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": args}}


def _bad(i):
    return _tc(i, "DSML garbage")


def test_repro_keeps_a_b_drops_c():
    out = repair_dsml_tool_calls([_tc("a", "{}"), _tc("b", "{}"), _bad("c")])
    assert [t["id"] for t in out] == ["a", "b"]


def test_garbage_dsml_failclosed():
    assert repair_dsml_tool_calls([_tc("c", "｜DSML｜ junk"), _tc("a", '{"x":1}')]) == [
        _tc("a", '{"x":1}')
    ]


def test_escapes_preserved():
    a = '{"t":"l1\\nl2 \\"q\\" é \\u00e9' + C("parameter") + C("invoke") + C("calls")
    out = repair_dsml_tool_calls([_tc("a", a)])
    assert json.loads(out[0]["function"]["arguments"])["t"] == 'l1\nl2 "q" é é'


def test_parallel_ids_stable():
    a = ('{"p":"1' + C("parameter") + C("invoke") + "<｜DSML｜ invoke name=\"g\">"
         + '<｜DSML｜ parameter name="q" string="true">2' + C("parameter") + C("invoke"))
    o1 = repair_dsml_tool_calls([_tc("a", a)])
    o2 = repair_dsml_tool_calls([_tc("a", a)])
    assert [t["id"] for t in o1] == [t["id"] for t in o2] == ["a", "a_1"]


def test_stream_equals_batch():
    calls = [_tc("a", "{}"), _tc("b", "{}"), _bad("c")]
    assert _repair_stream_tool_calls(calls) == repair_dsml_tool_calls(calls)
