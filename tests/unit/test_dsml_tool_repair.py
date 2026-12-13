import json

from src.backends.dsml_tool_repair import repair_dsml_tool_calls

U = "[UNK_BYTE_0xefbd9c｜DSML｜]"
C = lambda t: f"</{U}DSML{U} {t}>"  # noqa: E731
OP = lambda t, a="": f"<｜DSML｜ {t}{a}>"  # noqa: E731


def _tc(name, args, i="x"):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": args}}


def _args(tc):
    return json.loads(tc["function"]["arguments"])


def test_live_single_call():
    a = ('{"node":"node2' + C("parameter") + "\n" + OP("parameter", ' name="metric" string="true"')
         + "memory_free_gib" + C("parameter") + "\n" + C("invoke") + "\n" + C("calls")
         + '</think>\n\n' + OP("invoke", ' name="get_node_metrics"') + "...")
    out = repair_dsml_tool_calls([_tc("get_node_metrics", a, "1sb")])
    assert len(out) == 1 and out[0]["id"] == "1sb"
    assert _args(out[0]) == {"node": "node2", "metric": "memory_free_gib"}


def test_parallel_calls():
    a = ('{"path":"/etc/a.conf' + C("parameter") + "\n" + C("invoke") + "\n"
         + OP("invoke", ' name="check_port_health"') + "\n"
         + OP("parameter", ' name="port" string="false"') + "8070" + C("parameter") + "\n"
         + C("invoke") + "\n" + C("calls") + "trailing junk")
    out = repair_dsml_tool_calls([_tc("read_config", a)])
    assert [t["function"]["name"] for t in out] == ["read_config", "check_port_health"]
    assert _args(out[0]) == {"path": "/etc/a.conf"}
    assert _args(out[1]) == {"port": 8070}


def test_nested_json():
    meta = '{"author": "s3", "tags": ["v13.1", "quote\\"ok"]}'
    body = 'def f(x):\n    return {"k": "v"}'
    a = ('{"path":"a.py' + C("parameter") + "\n"
         + OP("parameter", ' name="metadata" string="false"') + meta + C("parameter") + "\n"
         + OP("parameter", ' name="body" string="true"') + body + C("parameter") + C("invoke") + C("calls"))
    out = repair_dsml_tool_calls([_tc("write_patch", a)])
    r = _args(out[0])
    assert r["metadata"] == {"author": "s3", "tags": ["v13.1", 'quote"ok']}
    assert r["body"] == body and r["path"] == "a.py"


def test_passthrough_identical():
    calls = [_tc("f", '{"a": 1}'), _tc("g", "{}")]
    assert repair_dsml_tool_calls(calls) is calls
