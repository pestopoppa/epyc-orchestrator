import sqlite3

import pytest

from src.hygiene import (
    HookContractError,
    build_clean_env,
    lint_parity_map,
    redact_params,
    redact_text,
    redact_value,
    run_overhead_benchmark,
    validate_hook_request,
    validate_hook_response,
)

GH = "ghp_" + "a" * 24
SK = "sk-" + "b" * 20


def test_overhead_benchmark_loopback():
    r = run_overhead_benchmark(5)
    assert r["loopback_port"] > 0
    for k in ("routing", "tool_dispatch", "json_serialization", "mock_roundtrip"):
        assert r[k]["mean_ms"] >= 0
    assert r["startup_ms"] >= 0


def test_parity_linter():
    ok = {"capabilities": [
        {"id": "a", "ported": True, "proof": "test:tests/unit/x.py::t"},
        {"id": "b", "ported": True, "proof": "receipt:/tmp/r.json"},
        {"id": "c", "ported": False, "state": "unported"},
    ]}
    assert lint_parity_map(ok) == []
    assert lint_parity_map({"capabilities": [{"id": "a", "ported": True}]})
    assert lint_parity_map({"capabilities": [{"id": "a", "ported": True, "proof": "trust me"}]})
    assert lint_parity_map({"capabilities": [{"id": "a", "ported": False}]})
    assert lint_parity_map({"capabilities": [{"id": "a", "ported": "yes"}]})
    assert lint_parity_map({})


def test_redact_strings():
    s = f"Authorization: Bearer abcdefgh12345 {SK} {GH} hf_{'c'*20} AKIA{'A'*16} https://u:pw@h/x"
    out = redact_text(s)
    for leak in ("abcdefgh12345", SK, GH, "pw@", "AKIAAAAA"):
        assert leak not in out
    pem = ("-----" + "BEGIN RSA PRIVATE KEY" + "-----\nMIIabc\n-----" + "END RSA PRIVATE KEY" + "-----")
    assert "MIIabc" not in redact_text(pem)


def test_redact_nested_and_sqlite():
    d = redact_value({"a": [SK, {"password": "hunter2"}], "n": 3})
    assert SK not in str(d) and "hunter2" not in str(d) and d["n"] == 3
    con = sqlite3.connect(":memory:")
    con.execute("create table t(x)")
    con.execute("insert into t values (?)", redact_params((f"tok {GH}",)))
    assert GH not in con.execute("select x from t").fetchone()[0]


def test_clean_env():
    env = build_clean_env({"PATH": "/bin", "OPENAI_API_KEY": SK, "HOME": "/h",
                           "FOO": "x", "LANG": SK})
    assert env == {"PATH": "/bin", "HOME": "/h"}


def test_hook_contract():
    assert validate_hook_request('{"schema_version":"1.0","hook":"pre","payload":{}}')
    assert validate_hook_response('{"schema_version":"1.0","ok":true,"result":{}}')
    assert validate_hook_response('{"schema_version":"1.0","ok":false,"error":"x"}')
    for bad in ('{"schema_version":"2.0","hook":"p","payload":{}}', "not json", "[]",
                '{"schema_version":"1.0","hook":"p","payload":1}'):
        with pytest.raises(HookContractError):
            validate_hook_request(bad)
    with pytest.raises(HookContractError):
        validate_hook_response('{"schema_version":"1.0","ok":false}')
