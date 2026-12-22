"""Wave CX: bounded answer-wrap for _aturn>0 GPU critic offload + decision validation."""

from unittest.mock import MagicMock

import pytest

from src.api.routes import chat_delegation
from src.api.routes.chat_delegation import (
    _is_valid_aturn_critic_decision as valid,
    _run_architect_decision,
)

CODE = "```python\nprint(6*7)\n```"


@pytest.fixture(autouse=True)
def _gpu_up(monkeypatch):
    monkeypatch.setattr(chat_delegation, "_gpu_fast_synthesis_available", lambda *a, **k: True)
    monkeypatch.delenv("ORCHESTRATOR_ARCHITECT_ATURN_CRITIC_OFFLOAD", raising=False)


def _prim(critic):
    calls = []

    def llm(prompt, **kw):
        calls.append({"prompt": prompt, **kw})
        if len(calls) == 1:
            return CODE
        if kw["role"] == "architect_critic":
            return critic
        return "D|42"

    prim = MagicMock()
    prim.llm_call.side_effect = llm
    prim.get_request_deadline_s.return_value = None
    prim._early_stop_check = None
    return prim, calls


def _run(prim, tel, role="architect_general"):
    return _run_architect_decision("ARCH PROMPT", "q?", prim, role, None, telemetry=tel)


@pytest.mark.parametrize(
    "raw",
    [
        "<answer>237</answer>",
        "D|237",
        '<delegate to="coder_escalation">fix it</delegate>',
        "I|brief:do x|to:coder_escalation",
        "<think>hm</think>\n<answer>5</answer>",
    ],
)
def test_valid_decisions(raw):
    assert valid(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "Let me work through this step by step...",
        "```python\nprint(1)\n```",
        "",
        "<think>still going",
        "<think>x</think>",
        "[ERROR: boom]",
        "<answer></answer>",
    ],
)
def test_invalid_decisions(raw):
    assert not valid(raw)


def test_offload_controls_and_prompt():
    prim, calls = _prim("<answer>42</answer>")
    tel: dict = {}
    out = _run(prim, tel)
    assert out[0] == "<answer>42</answer>"
    c = calls[1]
    assert c["role"] == "architect_critic"
    assert c["n_tokens"] == 1536
    assert "Do NOT write another Python code block" in c["prompt"]
    assert "Now make your decision" not in c["prompt"]
    assert "aturn_critic_offload_fallback" not in tel


@pytest.mark.parametrize(
    "bad", ["Let me work through this step by step...", CODE, "<think>unclosed"]
)
def test_non_decision_falls_back(bad):
    prim, calls = _prim(bad)
    tel: dict = {}
    out = _run(prim, tel)
    assert out[0] == "D|42"
    assert [c["role"] for c in calls[1:]] == ["architect_critic", "architect_general"]
    assert tel["aturn_critic_offload_fallback"] is True
    assert "Do NOT write another Python code block" not in calls[2]["prompt"]


def test_controls_for_direct_critic_floor(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_CRITIC_MIN_TOKENS", "3000")
    prim = MagicMock()
    prim.llm_call.return_value = "D|1"
    prim.get_request_deadline_s.return_value = None
    prim._early_stop_check = None
    _run(prim, {}, role="architect_critic")
    assert prim.llm_call.call_args.kwargs["n_tokens"] >= 3000
