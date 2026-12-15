"""Edge-case tests for the TD-34 ``(model, effort)`` reasoning action contract."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.routing.reasoning_action import (
    ReasoningAction,
    action_to_serving_kwargs,
    apply_reasoning_action_if_enabled,
    build_reasoning_action,
    select_reasoning_action,
)

M = "qwen3.8-27b-q8_0"


@pytest.mark.parametrize("effort", ["off", "none", "OFF", " None ", "l0", "l3"])
def test_off_efforts_disable_thinking_without_budget(effort):
    a = build_reasoning_action(M, effort)
    assert a.enable_thinking is False
    assert a.chat_template_kwargs == {"enable_thinking": False}
    assert "thinking_budget_tokens" not in action_to_serving_kwargs(a)


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", " High "])
def test_thinking_efforts_carry_reasoning_effort(effort):
    a = build_reasoning_action(M, effort)
    assert a.enable_thinking is True
    assert a.chat_template_kwargs["reasoning_effort"] == effort.strip().lower()


def test_ladder_l4_maps_to_medium():
    assert build_reasoning_action(M, "l4").effort == "medium"


@pytest.mark.parametrize("bad", ["", "turbo", None, 3])
def test_invalid_effort_rejected(bad):
    with pytest.raises(ValueError):
        build_reasoning_action(M, bad)


@pytest.mark.parametrize("bad", ["", "   "])
def test_empty_model_rejected(bad):
    with pytest.raises(ValueError):
        build_reasoning_action(bad, "off")


def test_model_id_stripped():
    assert build_reasoning_action(f"  {M} ", "low").model_id == M


def test_thinking_budget_tokens_in_kwargs_rejected():
    with pytest.raises(ValueError):
        build_reasoning_action(M, "off", extra_chat_template_kwargs={"thinking_budget_tokens": 0})


def test_direct_construction_invariants():
    with pytest.raises(ValueError):
        ReasoningAction(M, "off", True, {})
    with pytest.raises(ValueError):
        ReasoningAction(M, "high", False, {})
    with pytest.raises(ValueError):
        ReasoningAction(M, "high", True, {"reasoning_effort": "low"})
    with pytest.raises(ValueError):
        ReasoningAction(M, "off", False, {"enable_thinking": True})
    with pytest.raises(ValueError):
        ReasoningAction(M, "high", "yes", {})  # type: ignore[arg-type]


def test_action_is_frozen_and_equal_by_value():
    a = build_reasoning_action(M, "medium")
    assert a == build_reasoning_action(M, "medium")
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.effort = "high"  # type: ignore[misc]


def test_extra_kwargs_preserved_and_input_not_mutated():
    extra = {"foo": 1}
    a = build_reasoning_action(M, "high", extra_chat_template_kwargs=extra)
    assert a.chat_template_kwargs["foo"] == 1
    assert extra == {"foo": 1}


def test_serving_kwargs_is_a_copy():
    a = build_reasoning_action(M, "low")
    out = action_to_serving_kwargs(a)
    out["chat_template_kwargs"]["x"] = 1
    assert "x" not in a.chat_template_kwargs


def test_select_picks_highest_certified_at_or_below_band():
    cm = {M: ["off", "low", "high"]}
    assert select_reasoning_action(M, "medium", cm).effort == "low"
    assert select_reasoning_action(M, "high", cm).effort == "high"
    assert select_reasoning_action(M, "trivial", cm).effort == "off"
    assert select_reasoning_action(M, "HARD", cm).effort == "high"


def test_select_unknown_band_and_empty_cert_fail_closed():
    assert select_reasoning_action(M, "wat", {M: ["low", "high"]}).effort == "low"
    assert select_reasoning_action(M, "high", {M: []}).effort == "off"
    assert select_reasoning_action(M, "high", {}).enable_thinking is False


def test_select_rejects_role_names():
    with pytest.raises(ValueError):
        select_reasoning_action("frontdoor", "high", {})


def test_apply_flag_off_is_shallow_copy_no_mutation():
    req = {"temperature": 0.1, "chat_template_kwargs": {"a": 1}}
    out = apply_reasoning_action_if_enabled(req, model_id=M, enabled=False)
    assert out == req and out is not req


def test_apply_on_requires_model_or_action():
    with pytest.raises(ValueError):
        apply_reasoning_action_if_enabled({}, enabled=True)


def test_apply_on_merges_and_strips_budget():
    req = {
        "thinking_budget_tokens": 0,
        "chat_template_kwargs": {"keep": 1, "reasoning_effort": "high"},
    }
    out = apply_reasoning_action_if_enabled(
        req, action=build_reasoning_action(M, "off"), enabled=True
    )
    assert out["chat_template_kwargs"] == {"keep": 1, "enable_thinking": False}
    assert "thinking_budget_tokens" not in out
    assert "thinking_budget_tokens" in req  # input untouched


def test_apply_on_selects_from_band():
    out = apply_reasoning_action_if_enabled(
        None, model_id=M, complexity_band="high", certified_map={M: ["off", "high"]}, enabled=True
    )
    assert out["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "high"}


def test_dispatch_reasoning_action_wiring(monkeypatch):
    from src.features import Features, set_features
    from src.llm_primitives.inference import InferenceMixin
    import src.backends.repl_thinking_budget as budget
    import src.chat_completions_roles as chat_roles
    import src.model_server as model_server
    import src.routing.reasoning_action as actions

    captured = []

    class Captured(Exception):
        pass

    def capture(**kwargs):
        captured.append(kwargs)
        raise Captured

    monkeypatch.setattr(model_server, "InferenceRequest", capture)
    monkeypatch.setattr(chat_roles, "current_chat_template_kwargs_override", lambda: None)
    monkeypatch.setattr(budget, "current_budget", lambda: None)
    monkeypatch.setattr(budget, "current_thinking_controls", lambda: {})
    monkeypatch.setattr(
        actions, "load_physical_models", lambda: [SimpleNamespace(model_id=M, roles=("worker",))]
    )
    apply = MagicMock(return_value={"chat_template_kwargs": {"enable_thinking": False}})
    monkeypatch.setattr(actions, "apply_reasoning_action_if_enabled", apply)
    instance = MagicMock()
    instance.config.call_timeout = 30
    instance.phase_sampler = None

    def dispatch(role="worker"):
        with pytest.raises(Captured):
            InferenceMixin._call_caching_backend(instance, object(), "prompt", role)
        return captured[-1]

    try:
        set_features(Features())
        assert "chat_template_kwargs" not in dispatch()
        apply.assert_not_called()

        set_features(Features(reasoning_level_routing_action=True))
        assert dispatch()["chat_template_kwargs"] == {"enable_thinking": False}
        apply.assert_called_once_with({}, model_id=M, enabled=True)
        apply.reset_mock()

        assert "chat_template_kwargs" not in dispatch("unknown")
        monkeypatch.setattr(budget, "current_thinking_controls", lambda: {"enable_thinking": True})
        assert "chat_template_kwargs" not in dispatch()
        monkeypatch.setattr(
            chat_roles, "current_chat_template_kwargs_override", lambda: {"enable_thinking": True}
        )
        assert dispatch()["chat_template_kwargs"] == {"enable_thinking": True}
        apply.assert_not_called()
    finally:
        set_features(Features())
