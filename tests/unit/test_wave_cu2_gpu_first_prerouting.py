from types import SimpleNamespace

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline import routing_decision as routing
from src.classifiers.factual_risk import is_closed_book_niche_factual


BASE_STRATEGY = "decision_model_pre_routing"
FACTUAL_PROMPT = "Who played the lead role in the film Casablanca?"
PROOF_PROMPT = "Prove that the sum of two odd integers is even."
ALGORITHMIC_CONTEXT = "Input format: n integers. Output format: the minimum. Time limit: 1 s."


@pytest.fixture
def route(monkeypatch):
    monkeypatch.setattr(
        routing, "features", lambda: SimpleNamespace(decision_model_pre_routing=True)
    )
    monkeypatch.setattr(routing, "pandora_enabled", lambda: False)
    monkeypatch.setattr(routing, "LONG_CONTEXT_CONFIG", {"enabled": False})
    monkeypatch.delenv("ORCHESTRATOR_ARCHITECT_GPU_FIRST", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FULL_REQUEST_SEMANTIC_FLOOR", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_FACTUAL_PROMOTE_ARCHITECT", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_WAVE_AT_SPECIALIST_PROMOTION", raising=False)

    def select(prompt, context="", *, catalogues=(), coder_live=True, role="architect_general"):
        live_roles = {"frontdoor", "architect_general"}
        if coder_live:
            live_roles.add("coder_escalation")
        monkeypatch.setattr("src.registry.stack_priors.live_stack_role_ids", lambda: live_roles)
        monkeypatch.setattr(
            "src.typed_decisions.predispatch_classifier.run_pre_routing_gate",
            lambda *args, **kwargs: {
                "decision_model_used": True,
                "decision_model_gate": {"role": role, "catalogues": catalogues},
            },
        )
        request = ChatRequest(prompt=prompt, context=context)
        roles, strategy, _, _ = routing.select_initial_route(
            request, SimpleNamespace(hybrid_router=None), {}, False, {}
        )
        return roles, strategy

    return select


@pytest.mark.parametrize(
    "prompt,context,strategy_suffix",
    [
        ("Process the list.", ALGORITHMIC_CONTEXT, "semantic_algorithmic"),
        ("Predict the exact output of the program: ```print(2)```", "", "semantic_algorithmic"),
        ("Complete this snippet: ```x = 1```", "", "architect_to_coder_gpu_first"),
        ("Complete the snippet.", "def example():\n    pass", "architect_to_coder_gpu_first"),
        ("Write a script to archive old logs.", "", "architect_to_coder_gpu_first"),
        ("Fix only the bug in the parser.", "", "architect_to_coder_gpu_first"),
        ("Use constraint satisfaction. ```x = 1```", "", "semantic_deduction"),
    ],
)
def test_code_uses_live_gpu_specialist(route, prompt, context, strategy_suffix):
    assert route(prompt, context) == (["coder_escalation"], f"{BASE_STRATEGY}:{strategy_suffix}")
    assert route(prompt, context, coder_live=False) == (["architect_general"], BASE_STRATEGY)


def test_explicit_proof_stays_on_architect_even_with_code_and_limits(route):
    assert route(f"{PROOF_PROMPT} ```n = 2```", ALGORITHMIC_CONTEXT) == (
        ["architect_general"],
        BASE_STRATEGY,
    )


@pytest.mark.parametrize("signal", [{"route_tier": "uncertain"}, {"abstention": "unknown"}])
def test_final_catalogue_uncertainty_uses_live_gpu_except_for_proof_and_facts(route, signal):
    catalogues = [{"route_tier": "architect_general"}, signal]
    prompt = "Help me decide how to organize these notes."
    assert route(prompt, catalogues=catalogues) == (
        ["coder_escalation"],
        f"{BASE_STRATEGY}:uncertain_gpu_first",
    )
    assert route(prompt, catalogues=catalogues, coder_live=False) == (
        ["architect_general"],
        BASE_STRATEGY,
    )
    assert route(prompt, catalogues=catalogues[::-1]) == (["architect_general"], BASE_STRATEGY)
    assert route(PROOF_PROMPT, catalogues=catalogues) == (["architect_general"], BASE_STRATEGY)
    assert route(FACTUAL_PROMPT, catalogues=catalogues) == (
        ["architect_general"],
        f"{BASE_STRATEGY}:closed_book_factual",
    )


@pytest.mark.parametrize("coder_live", [True, False])
def test_short_factual_prompt_is_tagged_when_already_on_architect(route, coder_live):
    assert route(FACTUAL_PROMPT, coder_live=coder_live) == (
        ["architect_general"],
        f"{BASE_STRATEGY}:closed_book_factual",
    )
    assert route(FACTUAL_PROMPT, role="frontdoor") == (["frontdoor"], BASE_STRATEGY)


def test_gpu_first_can_be_disabled(route, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_ARCHITECT_GPU_FIRST", "0")
    assert route("Process the list.", ALGORITHMIC_CONTEXT) == (["architect_general"], BASE_STRATEGY)
    assert route("Complete this snippet: ```x = 1```") == (["architect_general"], BASE_STRATEGY)
    assert route("Help me sort these notes.", catalogues=[{"abstention": "unknown"}]) == (
        ["architect_general"],
        BASE_STRATEGY,
    )
    assert route(FACTUAL_PROMPT) == (["architect_general"], f"{BASE_STRATEGY}:closed_book_factual")


@pytest.mark.parametrize(
    "prompt",
    [
        FACTUAL_PROMPT,
        "In which country is Lake Titicaca located?",
        "What was the maiden name of Marie Curie?",
        "Which river flows through Vienna?",
        "Who directed the movie Parasite?",
        "What year did the Berlin Wall fall?",
        "Which team won the first Super Bowl?",
        "Who composed The Planets",
        "On which month and year did the expedition reach the South Pole?",
        "During which years did the dynasty rule?",
        "What is the fifth track on the album Abbey Road?",
        "In which episode of The Twilight Zone does the gremlin appear?",
        "Who won the prize in 1921? If you do not know the answer, say I don't know.",
    ],
)
def test_short_factual_questions(prompt):
    assert is_closed_book_niche_factual(prompt)


@pytest.mark.parametrize(
    "prompt",
    [
        "Who proved the theorem in 1994?",
        "What was the exact value of the eigenvalue?",
        "In what year was the quantum interpretation proposed?",
        "Which voltage drives the circuit?",
        "What is the exact molarity of the solution?",
        "What is the exact date of the first publication on asymptotic complexity?",
        "What year was this C++ program released?",
        "Debug the following code and give the exact date it prints.",
        "Explain why the prize was awarded in 1994.",
        "What happened in 1994?",
        "Compare the two regulations.",
        "Which team won the first Super Bowl and who coached it?",
        "Which team won the first Super Bowl? Who coached it?",
        "Start with a guess. Who directed the movie Parasite?",
    ],
)
def test_non_factual_or_multi_step_questions(prompt):
    assert not is_closed_book_niche_factual(prompt)


def test_fenced_context_is_excluded_from_closed_book_recall():
    assert not is_closed_book_niche_factual(FACTUAL_PROMPT, "```source text```")


@pytest.mark.parametrize("override,expected", [(None, "2.12"), ("1.85", "1.85")])
def test_stack_passes_temperature_default_or_override(monkeypatch, tmp_path, override, expected):
    from scripts.server import orchestrator_stack as stack

    key = "ORCHESTRATOR_DM_LORA_TEMPERATURE"
    if override is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, override)
    launched_env = {}

    def fake_popen(*args, env, **kwargs):
        launched_env.update(env)
        return SimpleNamespace(pid=4321)

    monkeypatch.setattr(stack.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(stack, "LOG_DIR", tmp_path)
    monkeypatch.setattr(stack, "validate_serving_shape_capacity", lambda: None)
    monkeypatch.setattr(stack, "enforce_placement", lambda *args, **kwargs: None)
    monkeypatch.setattr(stack, "_pids_on_port", lambda port: [])
    monkeypatch.setattr(stack, "read_runtime_stack_numa_mode", lambda: None)
    monkeypatch.setattr("scripts.server.realized_fleet.derive_realized_numa_mode", lambda: None)
    monkeypatch.setattr(stack, "_repo_short_sha", lambda: "test")
    monkeypatch.setattr(stack, "_write_orchestrator_marker", lambda **kwargs: tmp_path / "marker")
    monkeypatch.setattr(stack, "wait_for_health", lambda *args, **kwargs: True)
    monkeypatch.setattr(stack, "_child_pids", lambda pid: [])
    monkeypatch.setattr(stack, "_set_oom_protection", lambda pids: None)

    assert stack.start_orchestrator() is not None
    assert launched_env[key] == expected
