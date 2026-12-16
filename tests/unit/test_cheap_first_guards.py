"""Wave AR S1: topology-aware _try_cheap_first guards + honest telemetry."""
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.api.models import ChatRequest
from src.api.routes import chat
from src.api.routes.chat import _try_cheap_first

ANSWER = "A sufficiently long cheap answer that passes the gate."
URLS = {
    "worker_general": "http://localhost:8070",
    "frontdoor": "http://localhost:8070",
    "coder_escalation": "http://localhost:8071",
    "architect_general": "http://localhost:8072",
}


def _routing(strategy="rules", skill_context="", skill_ids=()):
    return SimpleNamespace(
        task_id="t", factual_risk_band="low", routing_strategy=strategy,
        skill_context=skill_context, skill_ids=list(skill_ids),
    )


def _state():
    return SimpleNamespace(progress_logger=None, hybrid_router=None, registry=None)


def _prim():
    p = MagicMock()
    p.llm_call.return_value = ANSWER
    p.total_tokens_generated = 3
    p._server_urls = None
    p.server_urls = None
    return p


async def _run(initial="frontdoor", mode="direct", phase="A", routing=None, urls=None, prim=None):
    prim = prim or _prim()
    cfg = MagicMock()
    cfg.chat.try_cheap_first_enabled = True
    cfg.chat.try_cheap_first_phase = phase
    cfg.chat.try_cheap_first_role = "worker_general"
    cfg.chat.try_cheap_first_max_tokens = 64
    cfg.chat.try_cheap_first_q_threshold = 0.5
    cfg.server_urls.as_dict.return_value = URLS if urls is None else urls
    req = ChatRequest(prompt="write a haiku about the sea", real_mode=True)
    with patch.object(chat, "get_config", return_value=cfg), patch.object(
        chat, "_log_cheap_first_counter"
    ) as log, patch(
        "src.api.routes.chat_review._detect_output_quality_issue", return_value=None
    ):
        res = await _try_cheap_first(
            req, routing or _routing(), prim, _state(), time.perf_counter(), initial, mode
        )
    return res, log, prim


def _reasons(log):
    return [c.kwargs.get("reason") for c in log.call_args_list]


async def test_same_backend_skips():
    res, log, prim = await _run(initial="frontdoor")
    assert res is None
    assert "same_backend_as_initial" in _reasons(log)
    prim.llm_call.assert_not_called()


async def test_distinct_backend_runs_in_direct_mode():
    res, log, _ = await _run(initial="coder_escalation")
    assert res is not None and "passed" in _reasons(log)


@pytest.mark.parametrize("mode", ["repl", "react", "edit"])
async def test_tool_mode_guard(mode):
    res, log, _ = await _run(initial="coder_escalation", mode=mode)
    assert res is None
    c = [c for c in log.call_args_list if c.kwargs.get("reason") == "tool_mode_required"]
    assert c and c[0].kwargs["detail"] == mode


async def test_decision_model_specialist_skipped_phase_a():
    res, log, _ = await _run(
        initial="coder_escalation", routing=_routing("decision_model_pre_routing")
    )
    assert res is None and "decision_model_specialist" in _reasons(log)


async def test_phase_b_specialist_runs_when_q_passes():
    prim = _prim()
    mem = SimpleNamespace(memory=SimpleNamespace(metadata={"role": "worker_general"}), q_value=0.9)
    state_router = MagicMock()
    state_router.retriever.retrieve_for_routing.return_value = [mem]
    cfg = MagicMock()
    cfg.chat.try_cheap_first_enabled = True
    cfg.chat.try_cheap_first_phase = "B"
    cfg.chat.try_cheap_first_role = "worker_general"
    cfg.chat.try_cheap_first_max_tokens = 64
    cfg.chat.try_cheap_first_q_threshold = 0.5
    cfg.server_urls.as_dict.return_value = URLS
    state = SimpleNamespace(progress_logger=None, hybrid_router=state_router, registry=None)
    req = ChatRequest(prompt="write a haiku about the sea", real_mode=True)
    with patch.object(chat, "get_config", return_value=cfg), patch.object(
        chat, "episodic_lookups_enabled", return_value=True
    ), patch("src.api.routes.chat_review._detect_output_quality_issue", return_value=None):
        res = await _try_cheap_first(
            req, _routing("decision_model_pre_routing"), prim, state,
            time.perf_counter(), "coder_escalation", "direct",
        )
    assert res is not None


async def test_skill_context_injected_and_counted():
    res, _, prim = await _run(
        initial="coder_escalation",
        routing=_routing(skill_context="SKILL-TEXT", skill_ids=["s1"]),
    )
    assert "SKILL-TEXT" in prim.llm_call.call_args.args[0]
    assert prim.llm_call.call_args.args[0].index("SKILL-TEXT") < prim.llm_call.call_args.args[0].index("haiku")
    assert res.skills_retrieved == 1 and res.skill_ids == ["s1"]


async def test_empty_skill_context_zeroes_skills():
    res, _, _ = await _run(initial="coder_escalation", routing=_routing(skill_ids=["s1"]))
    assert res.skills_retrieved == 0 and res.skill_ids == []


async def test_rejected_attempt_logs_elapsed():
    prim = _prim()
    prim.llm_call.return_value = "short"
    res, log, _ = await _run(initial="coder_escalation", prim=prim)
    assert res is None
    c = [c for c in log.call_args_list if c.kwargs.get("reason") == "empty_or_short_answer"]
    assert c and c[0].kwargs["elapsed_seconds"] >= 0
