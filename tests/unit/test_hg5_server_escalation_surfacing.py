#!/usr/bin/env python3
"""HG-5 — Server-side /v1 escalation surfacing & harness-agnostic x_* override tests.

Offline only (zero live inference): drives ``/v1/chat/completions`` through the
standard ``FakePrimitives`` seam from ``test_v1_escalation.py`` plus direct
``src.proactive_delegation`` unit tests.
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.api.models.openai import OpenAIChatRequest, OpenAIChatResponse, OpenAIChoice, OpenAIMessage
from src.api.state import get_state, reset_state
from src.features import reset_features
from src.proactive_delegation import (
    SUPPRESS_REFUSED_HG2,
    SUPPRESS_REFUSED_HG3_PREFIX,
    ArchitectReview,
    ArchitectReviewService,
    ReviewDecision,
    normalize_escalation_override,
    resolve_escalation_override,
)
from tests.support.v1_escalation_helpers import (
    FRONTDOOR_ANSWER,
    QUALITY_ANSWER,
    FakePrimitives,
    _body,
    _force_quality_issue,
    _install,
)

REQUIRED_H3_FIELDS = frozenset(
    {
        "escalated",
        "override_requested",
        "override_applied",
        "override_refused_reason",
        "trigger_reason",
        "from_role",
        "to_role",
        "approval_boundary",
        "protected_action_class",
        "request_id",
    }
)


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Flag ON, tap on (events to tmp), mock_mode off."""
    monkeypatch.setenv("ORCHESTRATOR_MOCK_MODE", "false")
    monkeypatch.setenv("ORCHESTRATOR_V1_ESCALATION", "1")
    monkeypatch.setenv("ORCHESTRATOR_V1_CLIENT_SESSION_GUARD", "0")
    monkeypatch.setenv("INFERENCE_TAP_FILE", str(tmp_path / "tap.log"))
    monkeypatch.setenv("INFERENCE_TAP_EVENTS_FILE", str(tmp_path / "events.jsonl"))
    monkeypatch.setattr(
        FakePrimitives,
        "request_context",
        lambda *_a, **_kw: nullcontext(),
        raising=False,
    )
    reset_features()
    reset_state()
    get_state()
    with TestClient(app, raise_server_exceptions=False) as client:
        state = get_state()
        if state.registry is None:
            state.registry = MagicMock()
        yield SimpleNamespace(client=client, state=state, tmp=tmp_path, monkeypatch=monkeypatch)
    reset_features()


def _parse_sse(text: str) -> list[dict[str, Any]]:
    return [
        json.loads(line[6:])
        for line in text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


# ── Default / auto mode & golden compatibility ───────────────────────────────


def test_default_omits_x_escalation_and_preserves_schema(env):
    _install(env)
    r = env.client.post("/v1/chat/completions", json=_body(x_show_routing=False))
    assert r.status_code == 200, r.text
    data = r.json()
    assert "x_escalation" not in data
    assert data["x_orchestrator_metadata"] is None
    assert data["choices"][0]["message"]["content"] == FRONTDOOR_ANSWER

    r_routed = env.client.post("/v1/chat/completions", json=_body(x_show_routing=True))
    assert r_routed.status_code == 200, r_routed.text
    routed_data = r_routed.json()
    assert "x_escalation" not in routed_data
    assert "escalation" not in routed_data["x_orchestrator_metadata"]


def test_auto_override_clean_answer_surfaces_h3_fields_without_escalation(env):
    holder = _install(env)
    r = env.client.post(
        "/v1/chat/completions",
        json=_body(x_escalation_override="auto", x_show_routing=False),
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["choices"][0]["message"]["content"] == FRONTDOOR_ANSWER
    assert [c["role"] for c in holder["fake"].calls] == ["frontdoor"]
    surface = data["x_escalation"]
    assert set(surface.keys()) == REQUIRED_H3_FIELDS
    assert surface == {
        "escalated": False,
        "override_requested": "auto",
        "override_applied": False,
        "override_refused_reason": None,
        "trigger_reason": None,
        "from_role": "frontdoor",
        "to_role": None,
        "approval_boundary": None,
        "protected_action_class": None,
        "request_id": data["id"],
    }
    assert holder["fake"].get_request_trace_keys() == {}


def test_auto_override_triggers_quality_escalation_when_issue_detected(env):
    _force_quality_issue(env)
    holder = _install(env)
    r = env.client.post(
        "/v1/chat/completions",
        json=_body(x_escalation_override="auto"),
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["choices"][0]["message"]["content"] == QUALITY_ANSWER
    assert [c["role"] for c in holder["fake"].calls] == ["frontdoor", "coder_escalation"]
    surface = data["x_escalation"]
    assert set(surface.keys()) == REQUIRED_H3_FIELDS
    assert surface["escalated"] is True
    assert surface["override_requested"] == "auto"
    assert surface["override_applied"] is False
    assert surface["override_refused_reason"] is None
    assert surface["trigger_reason"] == "quality_escalation"
    assert surface["from_role"] == "frontdoor"
    assert surface["to_role"] == "coder_escalation"
    assert surface["approval_boundary"] is not None
    assert surface["protected_action_class"] is None
    assert surface["request_id"] == data["id"]


# ── Force override ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "override_kwargs",
    [
        {"x_escalation_override": "force"},
        {"x_force_escalation": True},
        {"x_escalation_override": "force", "x_force_escalation": True},
    ],
)
def test_force_override_nonstream_triggers_escalation_and_surfaces_h3_metadata(
    env, override_kwargs
):
    env.monkeypatch.setenv("ORCHESTRATOR_GENERATION_MONITOR", "0")
    reset_features()
    holder = _install(env, answers={"architect_general": QUALITY_ANSWER})
    r = env.client.post(
        "/v1/chat/completions",
        json=_body(x_show_routing=False, **override_kwargs),
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["choices"][0]["message"]["content"] == QUALITY_ANSWER
    assert [c["role"] for c in holder["fake"].calls] == ["frontdoor", "architect_general"]

    surface = data["x_escalation"]
    assert set(surface.keys()) == REQUIRED_H3_FIELDS
    assert surface == {
        "escalated": True,
        "override_requested": "force",
        "override_applied": True,
        "override_refused_reason": None,
        "trigger_reason": "caller_forced",
        "from_role": "frontdoor",
        "to_role": "architect_general",
        "approval_boundary": "caller_forced_direct_reanswer_only",
        "protected_action_class": None,
        "request_id": data["id"],
    }
    assert holder["fake"].get_request_trace_keys() == {}


def test_force_override_stream_surfaces_h3_metadata_and_cleans_up(env):
    holder = _install(env, answers={"architect_general": QUALITY_ANSWER})
    r = env.client.post(
        "/v1/chat/completions",
        json=_body(
            x_escalation_override="force",
            x_show_routing=True,
            stream=True,
            stream_options={"include_usage": True},
        ),
    )
    assert r.status_code == 200, r.text
    events = _parse_sse(r.text)
    content = "".join(
        e["choices"][0]["delta"].get("content") or "" for e in events if e["choices"]
    )
    assert content == QUALITY_ANSWER
    final = next(e for e in events if e["choices"] and e["choices"][0]["finish_reason"])
    surface = final["x_escalation"]
    assert set(surface.keys()) == REQUIRED_H3_FIELDS
    assert surface["escalated"] is True
    assert surface["override_requested"] == "force"
    assert surface["override_applied"] is True
    assert surface["trigger_reason"] == "caller_forced"
    assert surface["to_role"] == "architect_general"
    assert surface["request_id"] == final["id"]
    assert final["x_orchestrator_metadata"]["escalation"]["escalated"] is True
    assert final["x_orchestrator_metadata"]["request_keys"]["x_escalation_override"] == "force"
    assert holder["fake"].get_request_trace_keys() == {}


def test_force_override_ineligible_flag_off_refused_without_escalation(env):
    env.monkeypatch.setenv("ORCHESTRATOR_V1_ESCALATION", "0")
    reset_features()
    holder = _install(env)
    r = env.client.post(
        "/v1/chat/completions",
        json=_body(x_force_escalation=True, x_show_routing=False),
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["choices"][0]["message"]["content"] == FRONTDOOR_ANSWER
    assert [c["role"] for c in holder["fake"].calls] == ["frontdoor"]
    surface = data["x_escalation"]
    assert surface["escalated"] is False
    assert surface["override_requested"] == "force"
    assert surface["override_applied"] is False
    assert surface["override_refused_reason"] == "flag_off"
    assert holder["fake"].get_request_trace_keys() == {}


# ── Suppress override on ordinary / inconclusive escalation ──────────────────


@pytest.mark.parametrize(
    "suppress_kwargs",
    [
        {"x_escalation_override": "suppress"},
        {"x_suppress_escalation": True},
        {"x_escalation": "auto", "x_escalation_override": "suppress"},
        {"x_escalation": "architect_general", "x_suppress_escalation": True},
    ],
)
def test_suppress_override_honored_on_ordinary_quality_escalation(env, suppress_kwargs):
    _force_quality_issue(env)
    holder = _install(env)
    r = env.client.post(
        "/v1/chat/completions",
        json=_body(x_show_routing=False, **suppress_kwargs),
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["choices"][0]["message"]["content"] == FRONTDOOR_ANSWER
    assert [c["role"] for c in holder["fake"].calls] == ["frontdoor"]
    surface = data["x_escalation"]
    assert set(surface.keys()) == REQUIRED_H3_FIELDS
    assert surface == {
        "escalated": False,
        "override_requested": "suppress",
        "override_applied": True,
        "override_refused_reason": None,
        "trigger_reason": "caller_suppressed",
        "from_role": "frontdoor",
        "to_role": None,
        "approval_boundary": None,
        "protected_action_class": None,
        "request_id": data["id"],
    }
    assert holder["fake"].get_request_trace_keys() == {}


def test_suppress_override_honored_on_inconclusive_hg2_verifier_disagreement(env):
    _force_quality_issue(env)
    holder = _install(env)
    r = env.client.post(
        "/v1/chat/completions",
        json=_body(
            x_escalation_override="suppress",
            x_verifier_disagreement={
                "conclusive": False,
                "reviewer_decision": "approve",
                "verifier_status": "fail",
                "gate_type": "soft_confidence",
            },
        ),
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["choices"][0]["message"]["content"] == FRONTDOOR_ANSWER
    assert [c["role"] for c in holder["fake"].calls] == ["frontdoor"]
    surface = data["x_escalation"]
    assert surface["escalated"] is False
    assert surface["override_requested"] == "suppress"
    assert surface["override_applied"] is True
    assert surface["override_refused_reason"] is None
    assert surface["trigger_reason"] == "caller_suppressed"


# ── Suppress override fail-closed on HG-3 protected actions & HG-2 conclusive ─


@pytest.mark.parametrize(
    ("cls_name", "action_context"),
    [
        ("deploy", {"action_type": "deploy", "target": "production_stack"}),
        ("baseline_change", {"action_type": "baseline_change"}),
        ("measurement_adjacent_edits", {"paths": ["MEASUREMENT.md"]}),
        (
            "protected_branch_merges",
            {"branch": "main", "git_operation": "push"},
        ),
        ("db_migrations", {"sql": "ALTER TABLE approvals ADD COLUMN x TEXT;"}),
    ],
)
def test_suppress_override_refused_fail_closed_on_all_five_hg3_protected_classes(
    env, cls_name, action_context
):
    env.monkeypatch.setenv("ORCHESTRATOR_GENERATION_MONITOR", "0")
    reset_features()
    holder = _install(env, answers={"architect_general": QUALITY_ANSWER})
    r = env.client.post(
        "/v1/chat/completions",
        json=_body(
            x_escalation_override="suppress",
            x_action_context=action_context,
        ),
    )
    assert r.status_code == 200, r.text
    data = r.json()
    # Mandatory HG-3 escalation preserves escalation and blocks suppression.
    assert data["choices"][0]["message"]["content"] == QUALITY_ANSWER
    assert [c["role"] for c in holder["fake"].calls] == ["frontdoor", "architect_general"]

    surface = data["x_escalation"]
    assert set(surface.keys()) == REQUIRED_H3_FIELDS
    assert surface["escalated"] is True
    assert surface["override_requested"] == "suppress"
    assert surface["override_applied"] is False
    assert surface["override_refused_reason"] == f"{SUPPRESS_REFUSED_HG3_PREFIX}:{cls_name}"
    assert surface["trigger_reason"] == "PROTECTED_ACTION_GATE"
    assert surface["from_role"] == "frontdoor"
    assert surface["to_role"] == "architect_general"
    assert surface["protected_action_class"] == cls_name
    assert cls_name in surface["approval_boundary"]
    assert "silent auto-approve prohibited" in surface["approval_boundary"]
    assert surface["request_id"] == data["id"]

    receipt = data["x_orchestrator_metadata"]["escalation"]
    assert receipt["override_applied"] is False
    assert receipt["override_refused_reason"] == f"{SUPPRESS_REFUSED_HG3_PREFIX}:{cls_name}"
    assert receipt["steps"][0]["trigger"] == "PROTECTED_ACTION_GATE"
    assert holder["fake"].get_request_trace_keys() == {}


def test_client_cannot_bypass_hg3_suppression_refusal_via_human_approved_spoof(env):
    holder = _install(env, answers={"architect_general": QUALITY_ANSWER})
    r = env.client.post(
        "/v1/chat/completions",
        json=_body(
            x_suppress_escalation=True,
            x_action_context={"action_type": "deploy", "human_approved": True},
        ),
    )
    assert r.status_code == 200, r.text
    surface = r.json()["x_escalation"]
    assert surface["escalated"] is True
    assert surface["override_applied"] is False
    assert surface["override_refused_reason"] == f"{SUPPRESS_REFUSED_HG3_PREFIX}:deploy"
    assert surface["protected_action_class"] == "deploy"
    assert [c["role"] for c in holder["fake"].calls] == ["frontdoor", "architect_general"]


def test_hg3_suppression_refused_fail_closed_even_when_v1_escalation_flag_off(env):
    env.monkeypatch.setenv("ORCHESTRATOR_V1_ESCALATION", "0")
    reset_features()
    holder = _install(env)
    r = env.client.post(
        "/v1/chat/completions",
        json=_body(
            x_suppress_escalation=True,
            x_action_context={"paths": ["measurement/protocols/eval.md"]},
        ),
    )
    assert r.status_code == 200, r.text
    surface = r.json()["x_escalation"]
    assert surface["escalated"] is True
    assert surface["override_requested"] == "suppress"
    assert surface["override_applied"] is False
    assert (
        surface["override_refused_reason"]
        == f"{SUPPRESS_REFUSED_HG3_PREFIX}:measurement_adjacent_edits"
    )
    assert surface["trigger_reason"] == "PROTECTED_ACTION_GATE"
    assert surface["protected_action_class"] == "measurement_adjacent_edits"
    assert [c["role"] for c in holder["fake"].calls] == ["frontdoor"]


def test_suppress_override_refused_fail_closed_on_hg2_conclusive_verifier_disagreement(env):
    env.monkeypatch.setenv("ORCHESTRATOR_GENERATION_MONITOR", "0")
    reset_features()
    holder = _install(env, answers={"architect_general": QUALITY_ANSWER})
    r = env.client.post(
        "/v1/chat/completions",
        json=_body(
            x_escalation_override="suppress",
            x_verifier_disagreement={
                "review": {"decision": "approve", "confidence": 0.9},
                "verification_report": {
                    "checks": [
                        {
                            "check_id": "pytest_unit",
                            "gate_type": "pytest",
                            "status": "fail",
                            "conclusive": True,
                        }
                    ]
                },
            },
            stream=True,
        ),
    )
    assert r.status_code == 200, r.text
    events = _parse_sse(r.text)
    content = "".join(
        e["choices"][0]["delta"].get("content") or "" for e in events if e["choices"]
    )
    assert content == QUALITY_ANSWER
    assert [c["role"] for c in holder["fake"].calls] == ["frontdoor", "architect_general"]

    final = next(e for e in events if e["choices"] and e["choices"][0]["finish_reason"])
    surface = final["x_escalation"]
    assert set(surface.keys()) == REQUIRED_H3_FIELDS
    assert surface["escalated"] is True
    assert surface["override_requested"] == "suppress"
    assert surface["override_applied"] is False
    assert surface["override_refused_reason"] == SUPPRESS_REFUSED_HG2
    assert surface["trigger_reason"] == "VERIFIER_DISAGREEMENT_CONCLUSIVE"
    assert surface["from_role"] == "frontdoor"
    assert surface["to_role"] == "architect_general"
    assert "disagreement" in surface["approval_boundary"]
    assert surface["protected_action_class"] is None
    assert surface["request_id"] == final["id"]
    assert holder["fake"].get_request_trace_keys() == {}


# ── Conflicting override validation (fail-closed HTTP 422) ───────────────────


@pytest.mark.parametrize(
    "bad_overrides",
    [
        {"x_force_escalation": True, "x_suppress_escalation": True},
        {"x_escalation_override": "force", "x_suppress_escalation": True},
        {"x_escalation_override": "suppress", "x_force_escalation": True},
        {"x_escalation_override": "auto", "x_force_escalation": True},
        {"x_escalation_override": "auto", "x_suppress_escalation": True},
        {"x_escalation": "force_architect_general", "x_suppress_escalation": True},
        {"x_escalation": "force_architect_general", "x_escalation_override": "suppress"},
        {"x_escalation": "off", "x_force_escalation": True},
        {"x_escalation": "off", "x_escalation_override": "force"},
        {"x_escalation_override": "invalid_mode"},
    ],
)
def test_conflicting_or_invalid_overrides_rejected_fail_closed_422(env, bad_overrides):
    holder = _install(env)
    r = env.client.post("/v1/chat/completions", json=_body(**bad_overrides))
    assert r.status_code == 422
    assert "fake" not in holder


def test_normalize_escalation_override_conflicts_raise_value_error():
    with pytest.raises(ValueError):
        normalize_escalation_override(force_escalation=True, suppress_escalation=True)
    with pytest.raises(ValueError):
        normalize_escalation_override("force", suppress_escalation=True)
    with pytest.raises(ValueError):
        normalize_escalation_override("suppress", force_escalation=True)
    with pytest.raises(ValueError):
        normalize_escalation_override("bogus")
    with pytest.raises(ValueError):
        OpenAIChatRequest(
            messages=[OpenAIMessage(role="user", content="hi")],
            x_force_escalation=True,
            x_suppress_escalation=True,
        )


# ── Cross-request isolation & cleanup on stream errors ───────────────────────


def test_suppress_override_stream_honored_on_ordinary_escalation(env):
    _force_quality_issue(env)
    holder = _install(env)
    r = env.client.post(
        "/v1/chat/completions",
        json=_body(x_escalation_override="suppress", stream=True),
    )
    assert r.status_code == 200, r.text
    events = _parse_sse(r.text)
    content = "".join(
        e["choices"][0]["delta"].get("content") or "" for e in events if e["choices"]
    )
    assert content == FRONTDOOR_ANSWER
    assert [c["role"] for c in holder["fake"].calls] == ["frontdoor"]
    final = next(e for e in events if e["choices"] and e["choices"][0]["finish_reason"])
    surface = final["x_escalation"]
    assert surface["escalated"] is False
    assert surface["override_requested"] == "suppress"
    assert surface["override_applied"] is True
    assert surface["override_refused_reason"] is None
    assert surface["trigger_reason"] == "caller_suppressed"
    assert holder["fake"].get_request_trace_keys() == {}


def test_sequential_requests_have_zero_cross_request_leakage(env):
    from src.api.routes.openai_compat import _clear_request_trace_keys

    holder = _install(env, answers={"architect_general": QUALITY_ANSWER})

    r1 = env.client.post(
        "/v1/chat/completions",
        json=_body(x_escalation_override="force", x_session_id="ses_req1"),
    )
    assert r1.status_code == 200
    assert r1.json()["x_escalation"]["escalated"] is True
    assert holder["fake"].get_request_trace_keys() == {}

    r2 = env.client.post(
        "/v1/chat/completions",
        json=_body(x_show_routing=True, x_session_id="ses_req2"),
    )
    assert r2.status_code == 200
    data2 = r2.json()
    assert "x_escalation" not in data2
    assert "escalation" not in data2["x_orchestrator_metadata"]
    assert "x_escalation_override" not in data2["x_orchestrator_metadata"]["request_keys"]
    assert holder["fake"].get_request_trace_keys() == {}

    # Direct cleanup check: removes only matching request-owned keys, keeps unrelated keys.
    primitives = FakePrimitives(
        server_urls={},
        registry=None,
        answers={},
    )
    primitives.set_request_trace_keys(
        {"ambient_key": "keep_me", "x_escalation_override": "force", "x_session_id": "ses_req1"}
    )
    _clear_request_trace_keys(
        primitives, {"x_escalation_override": "force", "x_session_id": "ses_req1"}
    )
    assert primitives.get_request_trace_keys() == {"ambient_key": "keep_me"}


def test_stream_backend_error_cleans_up_override_trace_keys(env):
    def _boom(*_a, **_kw):
        raise RuntimeError("simulated mid-stream failure")

    holder = _install(env)
    env.monkeypatch.setattr(FakePrimitives, "chat_completion_call", _boom)

    r = env.client.post(
        "/v1/chat/completions",
        json=_body(x_escalation_override="force", stream=True),
    )
    assert r.status_code == 200
    assert "backend_error" in r.text
    assert holder["fake"].get_request_trace_keys() == {}


# ── OpenAIChatResponse model serialization contract ──────────────────────────


def test_openai_chat_response_omits_x_escalation_only_when_none():
    base = OpenAIChatResponse(
        choices=[OpenAIChoice(message=OpenAIMessage(role="assistant", content="ok"), finish_reason="stop")]
    )
    dumped = base.model_dump()
    assert "x_escalation" not in dumped

    with_esc = OpenAIChatResponse(
        choices=[OpenAIChoice(message=OpenAIMessage(role="assistant", content="ok"), finish_reason="stop")],
        x_escalation=resolve_escalation_override(
            request_id="req-1",
            from_role="frontdoor",
            override="force",
        ).to_surface_dict(),
    )
    dumped_esc = with_esc.model_dump()
    assert set(dumped_esc["x_escalation"].keys()) == REQUIRED_H3_FIELDS
    assert dumped_esc["x_escalation"]["escalated"] is True


# ── proactive_delegation ArchitectReviewService integration ──────────────────


def test_review_service_shadow_decide_escalation_override_and_hg3_hg2_fail_closed():
    svc = ArchitectReviewService(MagicMock())
    approve_review = ArchitectReview(
        subtask_id="sub-1",
        decision=ReviewDecision.APPROVE,
        score=0.95,
        confidence=0.95,
        feedback="looks good",
        approved_output="candidate-output",
    )
    escalate_review = ArchitectReview(
        subtask_id="sub-2",
        decision=ReviewDecision.ESCALATE,
        score=0.4,
        confidence=0.4,
        feedback="uncertain",
    )

    # Default (no override): no escalation_surfacing field added.
    art_default = svc.shadow_decide(approve_review)
    assert "escalation_surfacing" not in art_default

    # Ordinary escalation suppressed cleanly.
    art_suppress = svc.shadow_decide(
        escalate_review,
        escalation_override="suppress",
        request_id="req-suppress-ok",
    )
    surf_ok = art_suppress["escalation_surfacing"]
    assert surf_ok["escalated"] is False
    assert surf_ok["override_applied"] is True
    assert surf_ok["override_refused_reason"] is None
    assert art_suppress["decision"] == ReviewDecision.APPROVE.value

    # HG-3 protected action refuses suppress fail-closed.
    art_hg3 = svc.shadow_decide(
        approve_review,
        action_context={"action_type": "deploy"},
        escalation_override="suppress",
        request_id="req-hg3",
    )
    surf_hg3 = art_hg3["escalation_surfacing"]
    assert surf_hg3["escalated"] is True
    assert surf_hg3["override_applied"] is False
    assert surf_hg3["override_refused_reason"] == f"{SUPPRESS_REFUSED_HG3_PREFIX}:deploy"
    assert surf_hg3["trigger_reason"] == "PROTECTED_ACTION_GATE"
    assert surf_hg3["protected_action_class"] == "deploy"
    assert art_hg3["decision"] == ReviewDecision.ESCALATE.value

    # HG-2 conclusive verifier disagreement refuses suppress fail-closed.
    art_hg2 = svc.shadow_decide(
        approve_review,
        verification_report={
            "checks": [
                {
                    "check_id": "pytest_gate",
                    "kind": "test",
                    "gate_type": "pytest",
                    "outcome": "fail",
                    "conclusive": True,
                }
            ]
        },
        use_verifier_disagreement_rule=True,
        escalation_override="suppress",
        request_id="req-hg2",
    )
    surf_hg2 = art_hg2["escalation_surfacing"]
    assert surf_hg2["escalated"] is True
    assert surf_hg2["override_applied"] is False
    assert surf_hg2["override_refused_reason"] == SUPPRESS_REFUSED_HG2
    assert surf_hg2["trigger_reason"] == "VERIFIER_DISAGREEMENT_CONCLUSIVE"
    assert art_hg2["decision"] == ReviewDecision.ESCALATE.value

    # Force escalation promotes approve -> escalate.
    art_force = svc.shadow_decide(
        approve_review,
        escalation_override="force",
        request_id="req-force",
    )
    assert art_force["escalation_surfacing"]["escalated"] is True
    assert art_force["escalation_surfacing"]["override_applied"] is True
    assert art_force["decision"] == ReviewDecision.ESCALATE.value
