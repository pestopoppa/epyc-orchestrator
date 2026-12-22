from types import SimpleNamespace

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import routing_decision as routing
from src.graph.graph import run_task
from src.roles import Role
from tests.support.graph_helpers import MockREPLResult, make_deps, make_state

BASE_STRATEGY = "decision_model_pre_routing"
LONG_PROSE = "The committee discussed repairs and scheduled a follow-up meeting. " * 200
CAP_ENV = "ORCHESTRATOR_REPL_ESCALATED_ARCH_MAX_TURNS"


@pytest.fixture
def route(monkeypatch):
    monkeypatch.setattr(
        routing, "features", lambda: SimpleNamespace(decision_model_pre_routing=True)
    )
    monkeypatch.setattr(routing, "pandora_enabled", lambda: False)
    monkeypatch.setattr(routing, "LONG_CONTEXT_CONFIG", {"enabled": False})
    for key in (
        "ORCHESTRATOR_ARCHITECT_GPU_FIRST",
        "ORCHESTRATOR_FULL_REQUEST_SEMANTIC_FLOOR",
        "ORCHESTRATOR_LONG_DOC_FRONTDOOR_GUARD",
        "ORCHESTRATOR_LONG_DOC_MIN_CHARS",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setattr(
        "src.registry.stack_priors.live_stack_role_ids",
        lambda: {"frontdoor", "coder_escalation", "architect_general"},
    )
    monkeypatch.setattr(
        "src.typed_decisions.predispatch_classifier.run_pre_routing_gate",
        lambda *args, **kwargs: {
            "decision_model_used": True,
            "decision_model_gate": {
                "role": "architect_general",
                "catalogues": [{"route_tier": "uncertain"}],
            },
        },
    )

    def select(prompt):
        roles, strategy, _, _ = routing.select_initial_route(
            ChatRequest(prompt=prompt), SimpleNamespace(hybrid_router=None), {}, False, {}
        )
        return roles, strategy

    return select


@pytest.mark.parametrize("limits", [r"2 \le N \le 10^5", "0 <= N <= 100000", "Time limits"])
def test_algorithmic_limits_route_to_coder(route, limits):
    prompt = f"Read the list. Input format: integers. Output format: minimum. {limits}"
    assert route(prompt) == (["coder_escalation"], f"{BASE_STRATEGY}:semantic_algorithmic")


@pytest.mark.parametrize(
    "prompt",
    ["Write a Python solution", "The process reads from stdin", "Read from standard input"],
)
def test_code_requests_route_to_coder(route, prompt):
    assert route(prompt) == (["coder_escalation"], f"{BASE_STRATEGY}:architect_to_coder_gpu_first")


@pytest.mark.parametrize(
    "opening,expected_role,strategy_suffix",
    [
        ("Summarize these meeting notes.", "frontdoor", ":long_doc_frontdoor"),
        ("Prove that the sum of two odd integers is even.", "architect_general", ""),
        (
            "Write a Python solution that reads from stdin.",
            "coder_escalation",
            ":architect_to_coder_gpu_first",
        ),
        (
            r"Input format: integers. Output format: minimum. 2 \le N \le 10^5",
            "coder_escalation",
            ":semantic_algorithmic",
        ),
    ],
)
def test_long_architect_routes(route, opening, expected_role, strategy_suffix):
    assert route(f"{opening}\n{LONG_PROSE}") == (
        [expected_role],
        f"{BASE_STRATEGY}{strategy_suffix}",
    )


def test_long_doc_architect_guard_can_be_disabled(route, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_LONG_DOC_FRONTDOOR_GUARD", "0")
    assert route(f"Summarize these meeting notes.\n{LONG_PROSE}") == (
        ["coder_escalation"],
        f"{BASE_STRATEGY}:uncertain_gpu_first",
    )
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_GPU_FIRST", "0")
    assert route(f"Summarize these meeting notes.\n{LONG_PROSE}") == (
        ["architect_general"],
        BASE_STRATEGY,
    )


@pytest.mark.parametrize(
    "escalate,override,architect_turns,answer",
    [
        (True, None, 1, "41"),
        (True, "2", 2, "42"),
        (True, "0", 3, "Finished"),
        (True, "-1", 3, "Finished"),
        (False, None, 3, "Finished"),
    ],
)
async def test_escalated_architect_repl_turn_cap(
    monkeypatch, escalate, override, architect_turns, answer
):
    if override is None:
        monkeypatch.delenv(CAP_ENV, raising=False)
    else:
        monkeypatch.setenv(CAP_ENV, override)

    initial_role = Role.CODER_ESCALATION if escalate else Role.ARCHITECT_GENERAL
    state = make_state(current_role=initial_role, role_history=[str(initial_role)])
    replies = [MockREPLResult(error="Logic error")] * 2 if escalate else []
    replies.extend(
        [
            MockREPLResult(output="The answer is 41."),
            MockREPLResult(output="The answer is 42."),
            MockREPLResult(output="Finished", is_final=True),
        ]
    )
    deps = make_deps(repl_results=replies, llm_responses=["x = attempt()"] * len(replies))

    result = await run_task(state, deps)

    assert state.escalation_count == int(escalate)
    assert result.role_history[-1] == "architect_general"
    assert result.turns == (2 if escalate else 0) + architect_turns
    assert result.success
    assert result.answer == answer
