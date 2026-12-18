"""Long-context guard: embedded documents must not trigger architect decomposition."""
import asyncio
from unittest.mock import MagicMock, patch

from src.api.routes.chat_pipeline.proactive_stage import _execute_proactive
from src.proactive_delegation import TaskComplexity, classify_task_complexity

BODY = ("The system design of these files and services is described here. " * 200)[:10000]


def _req(prompt, context=None):
    r = MagicMock()
    r.prompt, r.context, r.real_mode = prompt, context, True
    r.task_root = None
    r.context_bundle = None
    r.force_role = None
    r.allow_delegation = None
    return r


def _run(req):
    with patch("src.api.routes.chat_pipeline.proactive_stage.features") as f, patch(
        "src.proactive_delegation.classify_task_complexity"
    ) as cls:
        f.return_value = MagicMock(parallel_execution=True)
        cls.return_value = (TaskComplexity.SIMPLE, MagicMock())
        routing = MagicMock()
        routing.routing_decision = ["frontdoor"]
        out = asyncio.run(_execute_proactive(req, routing, MagicMock(), None, 0.0))
        return out, cls


def test_long_reading_passage_not_complex():
    c, s = classify_task_complexity("Read this passage.\n" + BODY + "\nWhat is the answer?")
    assert c != TaskComplexity.COMPLEX
    assert s.question_type == "long_context_reading"


def test_long_prompt_with_trigger_still_complex():
    for t in ("/architect", "[PLAN]"):
        c, _ = classify_task_complexity(t + " do it\n" + BODY)
        assert c == TaskComplexity.COMPLEX
        c, _ = classify_task_complexity(BODY + "\n" + t)
        assert c == TaskComplexity.COMPLEX


def test_short_architecture_prompt_still_complex():
    c, _ = classify_task_complexity("Design a distributed microservice architecture across 4 files")
    assert c == TaskComplexity.COMPLEX


def test_stage_returns_none_for_long_prompt():
    out, cls = _run(_req(BODY))
    assert out is None
    cls.assert_not_called()


def test_stage_returns_none_for_long_context():
    out, cls = _run(_req("Answer the question.", BODY))
    assert out is None
    cls.assert_not_called()


def test_stage_long_prompt_with_trigger_not_blocked():
    _, cls = _run(_req("/architect plan\n" + BODY))
    cls.assert_called_once()
