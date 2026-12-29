from statistics import median
from types import SimpleNamespace

import pytest

from src.verification import deterministic_cascade as cascade
from src.verification.deterministic_cascade import (
    CascadeDecision,
    CheckResult,
    DeterministicCheck,
    deterministic_cascade_enabled,
    verify_deterministic_cascade,
)

_FLAG = "ORCHESTRATOR_FEATURE_DET_VERIFIER_CASCADE"


@pytest.fixture(autouse=True)
def enable_cascade(monkeypatch):
    monkeypatch.setenv(_FLAG, "1")


def test_feature_flag(monkeypatch):
    monkeypatch.delenv(_FLAG)
    assert not deterministic_cascade_enabled()
    features = SimpleNamespace(det_verifier_cascade=True)
    assert deterministic_cascade_enabled(features)
    monkeypatch.setenv(_FLAG, "0")
    verdict = verify_deterministic_cascade("Compute 1+2", "3", features=features)
    assert verdict.decision is CascadeDecision.NEURAL_FALLBACK
    assert verdict.checks_run == ()
    assert verdict.supervision_label is None


@pytest.mark.parametrize(
    ("prompt", "draft", "decision"),
    [
        ("Return JSON only.", '{"x": [1]}', "ACCEPT"),
        ("Return JSON only.", '{"x": NaN}', "ESCALATE"),
        ("Return JSON only.", '{"x": 1, "x": 2}', "ESCALATE"),
        ("Return JSON only.", "```json\n{}\n```", "ESCALATE"),
        ("Return a JSON object.", "[]", "ESCALATE"),
        ("Return only Python code.", "```python\nprint(1)\n```", "ACCEPT"),
        ("Python code only.", "raise RuntimeError('never executed')", "ACCEPT"),
        ("Python code only.", "def broken(", "ESCALATE"),
        ("Python code only.", "# comment only", "ESCALATE"),
        ("What is -2 ** 3 + 10?", "2", "ACCEPT"),
        ("Compute 0.1 + 0.2", "0.3", "ACCEPT"),
        ("Compute 2 * (3 + 4)", "15", "ESCALATE"),
        ("Compute 1/3", "0.333", "NEURAL_FALLBACK"),
        ("Compute 1/0", "0", "NEURAL_FALLBACK"),
        ("Compute 2**100000", "1", "NEURAL_FALLBACK"),
        ("What is 4+4?", "The answer is 8.", "NEURAL_FALLBACK"),
        ("Reply with a single letter.\nA. Yes\nB. No", "B", "ACCEPT"),
        ("Reply with a single letter.\nA. Yes\nB. No", "C", "ESCALATE"),
        ("Provide a non-empty answer.", "hello", "ACCEPT"),
        ("Discuss plants.", "  ", "ESCALATE"),
        ("Discuss plants.", "<tool_call>{}", "ESCALATE"),
        ("Discuss plants.", "header\nTraceback (most recent call last):", "ESCALATE"),
        ("Discuss plants.", "Plants photosynthesize.", "NEURAL_FALLBACK"),
    ],
)
def test_builtin_checks(prompt, draft, decision):
    verdict = verify_deterministic_cascade(prompt, draft)
    assert verdict.decision == decision
    assert verdict.supervision_label == {"ACCEPT": 1, "ESCALATE": 0}.get(decision)
    assert bool(verdict.failed_checks) == (decision == "ESCALATE")


@pytest.mark.parametrize(
    ("draft", "decision"),
    [
        ('{"items": [{"n": 2.0}]}', "ACCEPT"),
        ('{"items": [{"n": true}]}', "ESCALATE"),
        ('{"items": [{"n": 2.0000000000000000001}]}', "ESCALATE"),
        ('{"items": [{}]}', "ESCALATE"),
        ('{"items": [], "extra": true}', "ESCALATE"),
    ],
)
def test_nested_schema(draft, decision):
    schema = {
        "type": "object",
        "required": ["items"],
        "additionalProperties": False,
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["n"],
                    "properties": {"n": {"type": "integer"}},
                },
            },
        },
    }
    verdict = verify_deterministic_cascade("Respond.", draft, output_schema=schema)
    assert verdict.decision == decision
    assert verdict.checks_run == ("json_schema_check",)


def test_schema_ref_falls_back():
    verdict = verify_deterministic_cascade(
        "Respond.", "{}", output_schema={"$ref": "https://example.test/schema"}
    )
    assert verdict.decision is CascadeDecision.NEURAL_FALLBACK


@pytest.mark.parametrize("network", [True, False])
def test_unavailable_plugin_fails_open(network):
    calls = []

    def unavailable(*args):
        calls.append(args)
        raise RuntimeError("unavailable")

    verdict = verify_deterministic_cascade(
        "Prompt", "draft", checks=[DeterministicCheck("plugin", unavailable, network=network)]
    )
    assert len(calls) == (0 if network else 1)
    assert verdict.decision is CascadeDecision.NEURAL_FALLBACK
    assert verdict.supervision_label is None


def test_late_result_is_discarded(monkeypatch):
    times = iter([0.0, 0.001, 0.011, 0.011])
    monkeypatch.setattr(cascade, "perf_counter", lambda: next(times))
    checks = [
        DeterministicCheck("late", lambda *_: CheckResult.FAIL),
        DeterministicCheck("unused", lambda *_: pytest.fail("deadline already elapsed")),
    ]
    verdict = verify_deterministic_cascade("Prompt", "draft", checks=checks)
    assert verdict.decision is CascadeDecision.NEURAL_FALLBACK
    assert verdict.checks_run == ("late",)
    assert verdict.failed_checks == ()
    assert verdict.latency_ms == 11


def test_latency(record_property):
    verdicts = [
        verify_deterministic_cascade(prompt, draft)
        for _ in range(250)
        for prompt, draft in (
            ("Return JSON only.", '{"items": [1, 2, 3]}'),
            ("Return only Python code.", "def add(a, b):\n    return a + b"),
            ("Compute (12 + 30) / 2", "21"),
            ("Reply with a single letter.\nA. Yes\nB. No", "A"),
        )
    ]
    assert all(verdict.decision is CascadeDecision.ACCEPT for verdict in verdicts)
    median_ms = median(verdict.latency_ms for verdict in verdicts)
    record_property("median_latency_ms", median_ms)
    assert median_ms < 10
