"""TR-4.1 role-aware model composition tests (zero live LLM calls)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from src.api.routes.chat_pipeline.routing import _compose_role_model_metadata
from src.routing.role_model_composition import (
    DEFAULT_PHYSICAL_MODEL_ROLE_AFFINITY,
    ROLE_TEMPLATE_DIRECTIVES,
    apply_role_template_guidance,
    compose_role_and_model,
    evaluate_verifier_short_circuit,
    extract_prior_role_from_request,
    extract_prior_turn_role,
    role_template_mode,
    should_short_circuit_verifier_accept,
)

_SHARED = {"frontdoor": "m-shared", "coder_escalation": "m-shared", "other": "m-other"}


def _resolver(role: str) -> str:
    return _SHARED.get(role, role)


def test_softmaxes_normalised_and_independent():
    c = compose_role_and_model(
        assigned_role="thinker",
        selected_server_role="frontdoor",
        candidate_server_roles=["other"],
        resolver=_resolver,
    )
    assert math.isclose(sum(c.model_probs.values()), 1.0)
    assert math.isclose(sum(c.role_probs.values()), 1.0)
    assert set(c.role_probs) == {"thinker", "worker", "verifier"}
    assert c.template_mode == "planning"
    assert c.flag_enabled is True


def test_affinity_keyed_by_physical_model_shared_by_aliases():
    table = {"m-shared": {"verifier": 2.0}}
    a = compose_role_and_model(
        assigned_role="verifier",
        selected_server_role="frontdoor",
        candidate_server_roles=["other"],
        affinity=table,
        resolver=_resolver,
    )
    b = compose_role_and_model(
        assigned_role="verifier",
        selected_server_role="coder_escalation",
        candidate_server_roles=["other"],
        affinity=table,
        resolver=_resolver,
    )
    assert a.physical_model == b.physical_model == "m-shared"
    assert a.model_probs == b.model_probs
    assert a.model_probs["m-shared"] > a.model_probs["m-other"]
    assert not set(DEFAULT_PHYSICAL_MODEL_ROLE_AFFINITY) & {"frontdoor", "coder_escalation"}


def test_default_resolver_reads_descriptor_v3_physical_models():
    fd = compose_role_and_model(
        assigned_role="worker",
        selected_server_role="frontdoor",
        candidate_server_roles=["architect_general"],
    )
    wg = compose_role_and_model(
        assigned_role="worker",
        selected_server_role="worker_general",
        candidate_server_roles=["architect_general"],
    )
    ac = compose_role_and_model(
        assigned_role="verifier",
        selected_server_role="architect_critic",
        candidate_server_roles=["frontdoor"],
    )
    ce = compose_role_and_model(
        assigned_role="verifier",
        selected_server_role="coder_escalation",
        candidate_server_roles=["frontdoor"],
    )
    assert fd.physical_model == wg.physical_model == "qwen3.6-35b-a3b-mtp-q8_0"
    assert fd.model_probs == wg.model_probs
    assert ac.physical_model == ce.physical_model == "qwen3.8-27b-q8_0"
    assert ac.model_probs == ce.model_probs
    assert ac.physical_model in DEFAULT_PHYSICAL_MODEL_ROLE_AFFINITY


def test_prior_role_biases_role_head():
    base = compose_role_and_model(assigned_role="worker", selected_server_role="x")
    cont = compose_role_and_model(
        assigned_role="worker", selected_server_role="x", prior_role="Verifier"
    )
    assert cont.prior_role == "verifier"
    assert cont.role_probs["verifier"] > base.role_probs["verifier"]


def test_prior_role_extraction():
    assert extract_prior_turn_role({"assigned_role": "Verifier"}) == "verifier"
    assert extract_prior_turn_role([{"assigned_role": "thinker"}, {"assigned_role": "worker"}]) == (
        "worker"
    )
    assert extract_prior_turn_role([{"assigned_role": "thinker"}, {"content": "legacy"}]) == (
        "thinker"
    )
    assert extract_prior_turn_role([{"content": "legacy"}]) is None
    assert extract_prior_turn_role({"assigned_role": "bogus"}) is None
    assert extract_prior_turn_role(None) is None
    assert extract_prior_turn_role([]) is None


def test_template_modes():
    assert role_template_mode("thinker") == "planning"
    assert role_template_mode("worker") == "execution"
    assert role_template_mode("verifier") == "verification"
    assert role_template_mode("garbage") == "execution"


@pytest.mark.parametrize("text", ["ACCEPT", "Verdict: accept", "Looks right. ACCEPT."])
def test_verifier_accept_short_circuits(text):
    assert should_short_circuit_verifier_accept("verifier", text) == (True, "verifier_accept")


@pytest.mark.parametrize(
    "text",
    ["REJECT", "REVISE", "NEEDS_WORK", "DO NOT ACCEPT", "cannot accept this", "maybe fine", "", None],
)
def test_verifier_non_accept_fails_closed(text):
    assert should_short_circuit_verifier_accept("verifier", text) == (False, None)


@pytest.mark.parametrize("role", ["worker", "thinker", "", "other"])
def test_non_verifier_never_short_circuits(role):
    assert should_short_circuit_verifier_accept(role, "ACCEPT") == (False, None)


def test_compose_short_circuit_flag():
    c = compose_role_and_model(
        assigned_role="verifier", selected_server_role="x", verdict_text="ACCEPT"
    )
    assert c.short_circuit_dispatch and c.short_circuit_reason == "verifier_accept"


def test_routing_flag_off_returns_none(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_ROLE_AWARE_ROUTING", raising=False)
    req = SimpleNamespace(metadata={"assigned_role": "verifier"})
    assert _compose_role_model_metadata(req, ["frontdoor"], "verifier") is None


def test_routing_flag_on_attaches_composition(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_ROLE_AWARE_ROUTING", "1")
    req = SimpleNamespace(metadata={"assigned_role": "thinker"})
    out = _compose_role_model_metadata(req, ["frontdoor", "architect_general"], "verifier")
    assert out is not None
    assert out["assigned_role"] == "verifier"
    assert out["selected_server_role"] == "frontdoor"
    assert out["prior_role"] == "thinker"
    assert out["template_mode"] == "verification"
    assert out["short_circuit_dispatch"] is False
    assert _compose_role_model_metadata(req, [], "worker") is None


_ENV = "ORCHESTRATOR_ROLE_AWARE_ROUTING"


@pytest.mark.parametrize("mode", ["planning", "execution", "verification"])
def test_guidance_flag_off_byte_identical(monkeypatch, mode):
    monkeypatch.delenv(_ENV, raising=False)
    assert apply_role_template_guidance("hello", {"template_mode": mode}) == "hello"


@pytest.mark.parametrize("mode", ["planning", "execution", "verification"])
def test_guidance_flag_on_header_and_idempotent(monkeypatch, mode):
    monkeypatch.setenv(_ENV, "1")
    out = apply_role_template_guidance("hello", {"template_mode": mode})
    assert out.startswith(f"[ROLE:{mode}] {ROLE_TEMPLATE_DIRECTIVES[mode]}")
    assert out.endswith("hello")
    assert apply_role_template_guidance(out, {"template_mode": mode}) == out
    assert apply_role_template_guidance("hello", None) == "hello"


def test_short_circuit_helper_flag_gated(monkeypatch):
    comp = {"assigned_role": "verifier"}
    monkeypatch.delenv(_ENV, raising=False)
    assert evaluate_verifier_short_circuit(comp, "ACCEPT") == (False, None)
    monkeypatch.setenv(_ENV, "1")
    assert evaluate_verifier_short_circuit(comp, "ACCEPT") == (True, "verifier_accept")
    assert evaluate_verifier_short_circuit(comp, "REJECT") == (False, None)
    assert evaluate_verifier_short_circuit({"assigned_role": "worker"}, "ACCEPT") == (False, None)
    assert evaluate_verifier_short_circuit(None, "ACCEPT") == (False, None)


def test_extract_prior_role_from_request():
    meta = SimpleNamespace(metadata={"assigned_role": "thinker"})
    assert extract_prior_role_from_request(meta) == "thinker"
    msgs = SimpleNamespace(metadata={}, messages=[{"assigned_role": "worker"}, {"content": "x"}])
    assert extract_prior_role_from_request(msgs) == "worker"
    assert extract_prior_role_from_request(SimpleNamespace(metadata=None)) is None
    assert extract_prior_role_from_request(object()) is None
