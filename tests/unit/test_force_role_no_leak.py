"""Forced solo routing must not enter escalation or proactive delegation."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline.proactive_stage import _execute_proactive
from src.api.routes.chat_pipeline.repl_executor import _run_graph_with_schema_validation
from src.api.routes.chat_utils import RoutingResult
from src.graph.state import GraphConfig
from src.roles import Role


@pytest.mark.parametrize(
    ("force_role", "allow_delegation", "expected"),
    [("frontdoor", False, 0), ("frontdoor", None, 7), ("frontdoor", True, 7),
     (None, False, 7)],
)
async def test_graph_escalation_budget(force_role, allow_delegation, expected):
    request = ChatRequest(prompt="test", force_role=force_role, allow_delegation=allow_delegation)
    routing = RoutingResult(task_id="test", task_ir={}, use_mock=False,
                            routing_strategy="direct", formalization_applied=False,
                            document_result=None)
    config = GraphConfig(max_escalations=7)
    run = AsyncMock(side_effect=RuntimeError("reached graph"))
    with patch.object(GraphConfig, "from_config", return_value=config), \
         patch("src.api.routes.chat_pipeline.repl_executor.run_task", run):
        with pytest.raises(RuntimeError, match="reached graph"):
            await _run_graph_with_schema_validation(
                request, routing, MagicMock(), MagicMock(), MagicMock(), Role.FRONTDOOR,
                "test", "", 5, None, None, False, None, None,
            )
    assert run.await_args.args[1].config.max_escalations == expected


@pytest.mark.parametrize(
    ("force_role", "allow_delegation", "blocked"),
    [(None, False, True), ("frontdoor", None, True), (None, None, False),
     ("proactive_delegation", None, False), ("proactive_delegation", True, False),
     ("proactive_delegation", False, True)],
)
async def test_proactive_routing_gate(force_role, allow_delegation, blocked):
    request = ChatRequest(prompt="test", real_mode=True, force_role=force_role,
                          allow_delegation=allow_delegation)
    with patch("src.api.routes.chat_pipeline.proactive_stage.features",
               return_value=SimpleNamespace(parallel_execution=True)), \
         patch("src.proactive_delegation.classify_task_complexity") as classify:
        from src.proactive_delegation import TaskComplexity

        classify.return_value = (TaskComplexity.SIMPLE, None)
        assert await _execute_proactive(request, MagicMock(), MagicMock(), None, 0) is None
        assert classify.called is not blocked
