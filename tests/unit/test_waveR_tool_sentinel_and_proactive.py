import json
import pytest

from src.proactive_delegation import classify_task_complexity, TaskComplexity


def _tower(monkeypatch, tmp_path, secrets):
    from scripts.autopilot import eval_tower as et
    p = tmp_path / "s.json"
    if secrets is not None:
        p.write_text(json.dumps(secrets))
    monkeypatch.setenv("EVAL_SECRETS_PATH", str(p))
    monkeypatch.setenv("AUTOPILOT_TOOL_SENTINELS", "1")
    return et


def test_secrets_fresh_reads_env_path(monkeypatch, tmp_path):
    et = _tower(monkeypatch, tmp_path, {"Alpha": "EVS-1"})
    assert et._read_eval_secrets_fresh() == {"alpha": "EVS-1"}


def test_secrets_missing_empty(monkeypatch, tmp_path):
    et = _tower(monkeypatch, tmp_path, None)
    assert et._read_eval_secrets_fresh() == {}


def test_loader_resolves_or_drops(monkeypatch, tmp_path):
    et = _tower(monkeypatch, tmp_path, {"alpha": "EVS-aa"})
    rows = et.EvalTower._load_tool_sentinels(object.__new__(et.EvalTower))
    assert rows and all(r["expected"] != "__resolved_at_runtime__" for r in rows)
    assert rows[0]["expected"] == "EVS-aa"
    et2 = _tower(monkeypatch, tmp_path / "x", None)
    assert et2.EvalTower._load_tool_sentinels(object.__new__(et2.EvalTower)) == []


@pytest.mark.parametrize("p", [
    "What is the best system design for a coin flip? Answer briefly.",
    "Which is true?\nA. foo\nB. bar\nC. baz\nD. qux\nWhich design is correct?",
    "Write a function that compares each pair of files names and returns the longest.",
    "Solve: evaluate the integral of x^2 over the system of equations given.",
])
def test_single_questions_not_complex(p):
    assert classify_task_complexity(p)[0] != TaskComplexity.COMPLEX


def test_multi_deliverable_complex():
    p = "Design the architecture:\n1. implement the API service\n2. write the database schema\n3. add tests"
    assert classify_task_complexity(p)[0] == TaskComplexity.COMPLEX


def test_explicit_trigger_complex():
    assert classify_task_complexity("/architect build x")[0] == TaskComplexity.COMPLEX
