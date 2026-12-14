"""Wave G: default thinking cap so a missing reasoning_budget_tokens is never unbounded."""
import pytest

from src.backends import repl_thinking_budget as m


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (m.DEFAULT_CAP_ENV, m.ARCHITECT_CAP_ENV, m.DEFAULT_CAP_ENABLED_ENV, m.ANSWER_FLOOR_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(m, "headroom_enabled", lambda: False)


def test_no_role_no_env_is_noop():
    p = {"max_tokens": 3072}
    m.clamp_payload_thinking_budget(p)
    assert p == {"max_tokens": 3072}


def test_architect_gets_1024():
    p = {"max_tokens": 3072}
    m.clamp_payload_thinking_budget(p, role_name="architect_general")
    assert p["reasoning_budget_tokens"] == 1024


def test_architect_env_and_ds41f_floor(monkeypatch):
    monkeypatch.setenv(m.ARCHITECT_CAP_ENV, "50")
    p = {"max_tokens": 3072}
    m.clamp_payload_thinking_budget(p, role_name="architect_general")
    assert p["reasoning_budget_tokens"] == m.DS41F_MIN_THINKING_BUDGET


def test_room_limits_budget():
    p = {"max_tokens": 600}
    m.clamp_payload_thinking_budget(p, role_name="coder_escalation")
    assert p["reasoning_budget_tokens"] == 600 - 256


def test_other_role_default():
    p = {"max_tokens": 8192}
    m.clamp_payload_thinking_budget(p, role_name="coder_escalation")
    assert p["reasoning_budget_tokens"] == 1536


@pytest.mark.parametrize("p,role", [
    ({"max_tokens": 3072, "chat_template_kwargs": {"enable_thinking": False}}, "architect_general"),
    ({"max_tokens": 200}, "architect_general"),
    ({"max_tokens": 3072, "reasoning_budget_tokens": 77}, "architect_general"),
    ({"max_tokens": 3072}, "frontdoor"),
])
def test_never_injects(p, role):
    before = dict(p)
    m.clamp_payload_thinking_budget(p, role_name=role)
    assert p == before


def test_env_opt_in_without_role(monkeypatch):
    monkeypatch.setenv(m.DEFAULT_CAP_ENV, "700")
    p = {"max_tokens": 3072}
    m.clamp_payload_thinking_budget(p)
    assert p["reasoning_budget_tokens"] == 700
