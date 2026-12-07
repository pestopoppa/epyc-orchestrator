"""Qwen4 operational guards: card metadata, decode timeout, reasoning budget."""

import math

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import routing_decision as rd
from src.config.model_capability_cards import load_model_capability_cards
from src.llm_primitives.phase_sampler import apply_reasoning_budget_payload


def test_qwen4_card_measurements():
    card = load_model_capability_cards().models["Qwen4-35B-A3B"]
    assert card.per_shape_np_optima == {"mi210_np4": 4, "mi210_np8": 8}
    notes = "\n".join(card.policy_quirks)
    for needle in (
        "~60 t/s/slot",
        "~35 t/s/slot",
        "-np 8 wall-clock timeout trap",
        "--no-mmap --cache-ram 0",
        "PFXC-SAVE-2",
        "4096-8192 interactive, 16384 architect",
    ):
        assert needle in notes


def test_decode_timeout_np4_vs_np8():
    np4 = rd.derive_decode_timeout_s(30001, 60.0)
    np8 = rd.derive_decode_timeout_s(30001, 35.0)
    assert np4 == pytest.approx(30001 / 60 * 1.25)
    assert np8 == pytest.approx(30001 / 35 * 1.25)
    assert 30001 / 60 < 600 < 30001 / 35
    assert np8 > np4 > 600


def test_decode_timeout_floor_and_factor():
    assert rd.derive_decode_timeout_s(100, 50.0, floor_s=90) == 90
    assert rd.derive_decode_timeout_s(100, 50.0, safety_factor=1.0) == 2.0
    assert rd.derive_decode_timeout_s(0, 50.0) == 0


@pytest.mark.parametrize(
    "args",
    [(-1, 60.0), (1, 0.0), (1, -1.0), (1, math.nan), (1, math.inf), (1, 60.0, 0, 0.0)],
)
def test_decode_timeout_rejects_bad_input(args):
    with pytest.raises(ValueError):
        rd.derive_decode_timeout_s(*args)


@pytest.fixture
def role_sla(monkeypatch):
    monkeypatch.setattr(rd, "role_timeout_for", lambda role: 600)
    monkeypatch.setattr(
        rd, "features", lambda: type("F", (), {"derived_prefill_timeout": False})()
    )


def _timeout(estimate=None, **fields):
    request = ChatRequest(prompt="hi", **fields)
    return rd.resolve_timeout(request, ["frontdoor"], decode_estimate=estimate)


def test_resolve_timeout_default_off(role_sla):
    assert rd.resolve_timeout(ChatRequest(prompt="hi"), ["frontdoor"]) == 600
    assert _timeout() == 600
    assert _timeout(timeout_s=900) == 600
    assert _timeout(timeout_s=30) == 30


def test_resolve_timeout_opt_in(role_sla):
    assert _timeout((30001, 60.0)) == math.ceil(30001 / 60 * 1.25)
    assert _timeout((30001, 35.0)) == math.ceil(30001 / 35 * 1.25)
    assert _timeout((100, 35.0)) == 600


def test_resolve_timeout_request_rules_still_apply(role_sla):
    assert _timeout((30001, 35.0), timeout_s=30) == 30
    assert _timeout((30001, 35.0), timeout_s=700, workload_class="eval_batch") == 700


def test_budget_default_is_noop():
    payload = {"max_tokens": 10}
    assert apply_reasoning_budget_payload(payload) is payload
    assert payload == {"max_tokens": 10}


@pytest.mark.parametrize("budget", [-1, 0, 8192])
def test_budget_injection_copies(budget):
    payload = {"max_tokens": 10}
    result = apply_reasoning_budget_payload(payload, budget, "wrap up")
    assert result == {
        "max_tokens": 10,
        "reasoning_budget_tokens": budget,
        "reasoning_budget_message": "wrap up",
    }
    assert payload == {"max_tokens": 10}


@pytest.mark.parametrize(
    "key", ["reasoning_budget", "reasoning_budget_tokens", "thinking_budget_tokens"]
)
@pytest.mark.parametrize("client", [-1, 0, 512])
def test_client_budget_wins(key, client):
    assert apply_reasoning_budget_payload({key: client}, 8192) == {key: client}


def test_client_message_wins_and_message_only():
    payload = {"reasoning_budget_message": "mine"}
    assert apply_reasoning_budget_payload(payload, budget_message="theirs") == payload
    assert apply_reasoning_budget_payload({}, budget_message="m") == {
        "reasoning_budget_message": "m"
    }


@pytest.mark.parametrize("bad", [-2, True, 1.5])
def test_budget_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        apply_reasoning_budget_payload({}, bad)
