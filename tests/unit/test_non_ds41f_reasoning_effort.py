"""Regression: Qwen4 (:8070) roles coerce 'medium' -> 'high' while Q38FN (:8083) keeps 'medium'."""

from __future__ import annotations

from src.backends.repl_thinking_budget import apply_thinking_controls, non_ds41f_reasoning_effort


def test_qwen4_roles_avoid_medium_while_q38fn_preserves_medium():
    # Qwen4 (:8070) rejects 'medium' with HTTP 400; supports xhigh, high, low, off
    for role in ("frontdoor", "ingest_long_context", "worker_general"):
        assert non_ds41f_reasoning_effort("medium", role=role) == "high"
        assert non_ds41f_reasoning_effort(50, role=role) == "high"
        assert non_ds41f_reasoning_effort("high", role=role) == "high"
        assert non_ds41f_reasoning_effort(20, role=role) == "low"
        assert non_ds41f_reasoning_effort(90, role=role) == "xhigh"

    # Q38FN (:8083) keeps native 'medium'
    assert non_ds41f_reasoning_effort("medium", role="architect_critic") == "medium"
    assert non_ds41f_reasoning_effort("medium", role="coder_escalation") == "medium"

    p_q4 = {"reasoning_effort": "medium", "chat_template_kwargs": {"reasoning_effort": 50}}
    apply_thinking_controls(p_q4, role="ingest_long_context")
    assert p_q4["reasoning_effort"] == "high"
    assert p_q4["chat_template_kwargs"]["reasoning_effort"] == "high"

    p_q38 = {"reasoning_effort": "medium", "chat_template_kwargs": {"reasoning_effort": "medium"}}
    apply_thinking_controls(p_q38, role="architect_critic")
    assert p_q38["reasoning_effort"] == "medium"
    assert p_q38["chat_template_kwargs"]["reasoning_effort"] == "medium"
