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
