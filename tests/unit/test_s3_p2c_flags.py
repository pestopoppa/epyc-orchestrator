"""S3-P2c: DS41F min-budget guard and role-scoped compact C3 prompt promotion."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.backends import repl_thinking_budget as b
from src.features import get_features, reset_features, set_features
from src.prompt_builders.codemode_prompt import ENV_COMPACT, prompt_compact_enabled


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(b.ANSWER_FLOOR_ENV, raising=False)
    monkeypatch.delenv(ENV_COMPACT, raising=False)
    reset_features()
    yield
    reset_features()


def _set(**flags):
    set_features(get_features(override=flags))


def _payload(cap):
    return {"max_tokens": cap}


def test_ds41f_guard_long_call_keeps_thinking_on(monkeypatch):
    _set(repl_thinking_budget=True, thinking_budget_headroom=True)
    monkeypatch.setenv(b.ANSWER_FLOOR_ENV, "480")  # would leave room < MIN -> budget 0 without the guard
    p = _payload(512)
    b.apply_role_thinking_defaults(p, "architect_general", SimpleNamespace(extra={}))
    assert p["reasoning_budget_tokens"] >= b.DS41F_MIN_THINKING_BUDGET == 160
    assert "enable_thinking" not in (p.get("chat_template_kwargs") or {})


def test_ds41f_guard_default_floor_long_call():
    _set(repl_thinking_budget=True, thinking_budget_headroom=True)
    p = _payload(512)
    b.apply_role_thinking_defaults(p, "architect_general", SimpleNamespace(extra={}))
    assert p["reasoning_budget_tokens"] >= 160
    assert (p.get("chat_template_kwargs") or {}).get("enable_thinking") is not False


def test_ds41f_tight_call_budget_zero_thinking_off():
    _set(repl_thinking_budget=True, thinking_budget_headroom=True)
    p = _payload(256)
    b.apply_role_thinking_defaults(p, "architect_general", SimpleNamespace(extra={}))
    assert p["reasoning_budget_tokens"] == 0
    assert p["chat_template_kwargs"]["enable_thinking"] is False


def test_compact_scoped_to_frontdoor_when_env_unset():
    _set(codemode_prompt_compact=True)
    assert prompt_compact_enabled(role="frontdoor") is True
    assert prompt_compact_enabled(role="coder_escalation") is False


def test_compact_explicit_env_overrides_all_roles(monkeypatch):
    _set(codemode_prompt_compact=True)
    monkeypatch.setenv(ENV_COMPACT, "0")
    assert prompt_compact_enabled(role="frontdoor") is False
    assert prompt_compact_enabled(role="coder_escalation") is False
    monkeypatch.setenv(ENV_COMPACT, "1")
    assert prompt_compact_enabled(role="coder_escalation") is True
