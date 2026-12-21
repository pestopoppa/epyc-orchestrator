"""Regression: REPL FINAL(dict/list) must emit valid JSON, not single-quoted Python repr."""

from __future__ import annotations

import json

from src.repl_environment import REPLEnvironment


def test_final_answer_text_serializes_dict_and_list_as_valid_json():
    repl = REPLEnvironment(context="sample context")
    payload = {"items": ["src/foo.py", "src/foo.py:bar"], "ok": True, "err": None}
    out = repl._final_answer_text(payload)
    assert json.loads(out) == payload
    assert '"items"' in out and "'items'" not in out

    arr = [{"task_id": "T1", "tier": "non-inference"}]
    assert json.loads(repl._final_answer_text(arr)) == arr


def test_final_answer_text_falls_back_to_str_on_non_json_object():
    repl = REPLEnvironment(context="sample context")
    out = repl._final_answer_text({"bad": {1, 2}})
    assert "bad" in out
    assert repl._final_answer_text("plain string") == "plain string"


# ── sandboxed child lane: _final_stub must JSON-serialize before IPC ──


def _stub_call(*args, **kwargs):
    from src.repl_environment import _repl_child_main as m

    calls = []

    class _Fake:
        def _call(self, name, a, kw, **_):
            calls.append((name, a, kw))

    m._Child._final_stub(_Fake(), *args, **kwargs)
    return calls[0]


def test_child_final_stub_dict_is_json():
    payload = {"items": ["a", "b"], "ok": True, "err": None}
    name, a, _ = _stub_call(payload)
    assert name == "FINAL"
    assert json.loads(a[0]) == payload and "'items'" not in a[0]


def test_child_final_stub_list_and_unicode():
    arr = [{"k": "héllo ✓", "n": [1, 2]}]
    _, a, _ = _stub_call(arr)
    assert json.loads(a[0]) == arr and "héllo ✓" in a[0]


def test_child_final_stub_unserializable_falls_back_to_str():
    for bad in ({"s": {1, 2}}, {object(): 1}):
        _, a, _ = _stub_call(bad)
        assert a[0] == str(bad)


def test_child_final_stub_kwargs_and_scalars():
    _, a, kw = _stub_call("plain", 5, data={"x": 1})
    assert a == ["plain", "5"] and kw == {"data": '{"x": 1}'}


def test_child_final_stub_rejects_callable():
    import pytest

    with pytest.raises(ValueError):
        _stub_call(lambda: 1)
