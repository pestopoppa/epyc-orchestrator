"""Direct-stage headroom, prompt classification, and tuning coverage."""

import time
from unittest.mock import patch

import pytest

from scripts.autopilot.config_applicator import ENV_PARAMS
from scripts.autopilot.species.numeric_swarm import SURFACES, _parse_preimage_numeric_value
from src.api.models import ChatRequest
from src.api.routes.chat_pipeline.direct_stage import _MCQ_RE, _concise_lookup_hint, _execute_direct
from src.api.routes.chat_utils import RoutingResult
from src.config import reset_config


@pytest.fixture(autouse=True)
def reset_configuration():
    reset_config()
    yield
    reset_config()


def run_direct(prompt, max_tokens, primitives, state):
    request = ChatRequest(prompt=prompt, real_mode=True, max_tokens=max_tokens)
    routing = RoutingResult(
        task_id="wave-ar", task_ir={}, use_mock=False,
        routing_decision=["frontdoor"], routing_strategy="deterministic",
    )
    primitives.llm_call.return_value = "answer"
    with (
        patch("src.api.routes.chat_pipeline.direct_stage._should_formalize", return_value=(False, None)),
        patch("src.api.routes.chat_pipeline.direct_stage._quality_escalate", side_effect=lambda a, p, pr, r, **kw: (a, r)),
        patch("src.api.routes.chat_pipeline.direct_stage.score_completed_task"),
        patch("src.proactive_delegation.consultation_cascade.should_use_consultation_cascade", return_value=False),
    ):
        _execute_direct(request, routing, primitives, state, time.perf_counter(), "frontdoor")
    return primitives.llm_call.call_args


@pytest.mark.parametrize("env,cap,expected", [(None, None, 4096), ("5000", None, 5000), ("100", None, 512), ("5000", 300, 300), ("1000", 2000, 1000)])
def test_direct_budget(monkeypatch, mock_llm_primitives, mock_app_state, env, cap, expected):
    monkeypatch.delenv("ORCHESTRATOR_CHAT_DIRECT_DEFAULT_MAX_TOKENS", raising=False)
    if env:
        monkeypatch.setenv("ORCHESTRATOR_CHAT_DIRECT_DEFAULT_MAX_TOKENS", env)
    call = run_direct("Explain the result", cap, mock_llm_primitives, mock_app_state)
    assert call.kwargs["n_tokens"] == expected


@pytest.mark.parametrize("prompt,matched", [
    ("Choose:\n" + "\n".join(f"{c}) option" for c in "ABCDEFGHIJ"), True),
    ("Choose:\n(A) one\n(B) two", True),
    ("List:\n(a) one\n(b) two", False),
])
def test_mcq_patterns(monkeypatch, prompt, matched):
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_CONCISE_LOOKUP", "1")
    assert bool(_MCQ_RE.search(prompt)) is matched
    assert bool(_concise_lookup_hint(prompt)) is matched


@pytest.mark.parametrize("language,python_prefix", [("C++", False), ("Java", False), ("Python", True)])
def test_code_prompt(language, python_prefix, mock_llm_primitives, mock_app_state):
    call = run_direct(f"Write a {language} function to add numbers", None, mock_llm_primitives, mock_app_state)
    assert call.kwargs["n_tokens"] == 4096
    assert ("Respond with ONLY valid Python code" in call.args[0]) is python_prefix


def test_autopilot_surface():
    assert ENV_PARAMS["chat"]["direct_default_max_tokens"] == "ORCHESTRATOR_CHAT_DIRECT_DEFAULT_MAX_TOKENS"
    spec = next(s for surface in SURFACES.values() for s in surface if s.name == "chat.direct_default_max_tokens")
    assert (spec.low, spec.high, spec.param_type) == (1024, 6144, "int")
    assert _parse_preimage_numeric_value("4096", spec) == 4096
    assert _parse_preimage_numeric_value("invalid", spec) is None
