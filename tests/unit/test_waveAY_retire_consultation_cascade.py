"""Wave AY-1: consultation_cascade is retired (off) by default."""

from src.proactive_delegation.consultation_cascade import (
    run_tier2_first_consultation,
    should_use_consultation_cascade,
)


def _gate():
    return should_use_consultation_cascade(
        "architect_general", "x" * 20000, real_mode=True, escalation_compression=True
    )


def test_retired_by_default(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_CONSULT_CASCADE", raising=False)
    assert _gate() is False


def test_opt_in(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_CONSULT_CASCADE", "1")
    assert _gate() is True


def test_tier3_fallback_params():
    calls = []

    def call(prompt, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("x")
        return "ok"

    run_tier2_first_consultation(call, "p")
    assert calls[-1]["max_tokens"] == 1024
    assert calls[-1]["reasoning_effort"] == 20
