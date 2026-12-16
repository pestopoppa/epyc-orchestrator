"""Wave AB handoff and synthesis regressions."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.routes import chat_delegation as delegation
from src.api.routes.chat_delegation_decision import _parse_architect_decision
from src.graph.answer_resolution import _PROSE_STOPWORDS, _extract_prose_answer
from src.llm_primitives import LLMPrimitives, LLMPrimitivesConfig
from src.prompt_builders.review import build_architect_investigate_prompt


@pytest.mark.parametrize("word", sorted(_PROSE_STOPWORDS))
def test_stopword_never_rescued(word):
    assert _extract_prose_answer(f"Therefore, {word} something follows.") is None
    if word != "a":
        assert _parse_architect_decision(f"D|{word}", strict=True) is None


@pytest.mark.parametrize("answer", ["42", "-3.5", "1e-6", "A", "H", "Paris"])
def test_concrete_answer(answer):
    assert _extract_prose_answer(f"The answer is {answer}.") == answer


@pytest.mark.parametrize("formula", ["the Verdet constant is $v = 2/x$", "$$v = 2/x$$", "v =\n2/x"])
def test_complete_formula(formula):
    assert _extract_prose_answer(f"Therefore, {formula}") == formula
    assert _parse_architect_decision(f"D|{formula}", strict=True)["answer"] == formula


def test_default_cap_and_explicit_override():
    code = "# implementation\n" * 1000 + "def solve():\n    print(42)\n"
    primitives = LLMPrimitives(mock_responses={"test": code})
    assert primitives.llm_call("test", role="coder_escalation") == code
    small = LLMPrimitives(config=LLMPrimitivesConfig(output_cap=100), mock_responses={"test": code})
    assert "[... truncated at 100 chars" in small.llm_call("test", role="coder_escalation")
    assert delegation._specialist_output_incomplete("code\n[... truncated at 8192 chars]", {})


def test_system_messages_reach_existing_transport_and_restore():
    primitives = LLMPrimitives()
    seen = []

    def generate(*args, **kwargs):
        seen.append(primitives.get_request_chat_payload())
        return "D|42"

    primitives._llm_call_impl = generate
    assert primitives.llm_call("question", system_prompt="instructions") == "D|42"
    assert seen == [
        {
            "messages": [
                {"role": "system", "content": "instructions"},
                {"role": "user", "content": "question"},
            ]
        }
    ]
    assert primitives.get_request_chat_payload() is None


def test_prompt_split_preserves_legacy_builder():
    legacy = build_architect_investigate_prompt("UNIQUE_QUESTION", "UNIQUE_EVIDENCE")
    system, user = build_architect_investigate_prompt(
        "UNIQUE_QUESTION", "UNIQUE_EVIDENCE", separate_system=True
    )
    assert isinstance(legacy, str)
    assert "UNIQUE_QUESTION" in legacy and "UNIQUE_EVIDENCE" in legacy
    assert "UNIQUE_QUESTION" not in system and "UNIQUE_EVIDENCE" not in system
    assert "UNIQUE_QUESTION" in user and "UNIQUE_EVIDENCE" in user
    assert "<delegate to=" in system


@pytest.mark.parametrize("recover", [True, False])
def test_coding_prose_requests_correction(monkeypatch, recover):
    from dataclasses import replace

    cfg = replace(
        delegation._delegation_config(),
        specialist_max_turns_repl=2,
        specialist_corpus_context=False,
        compact_specialist_prompt=True,
    )
    monkeypatch.setattr(delegation, "_delegation_config", lambda: cfg)
    repl = MagicMock()
    repl._tool_invocations = 0
    repl.execute.return_value = SimpleNamespace(
        is_final=True, final_answer="print(42)", output="", error=""
    )
    monkeypatch.setattr(delegation, "REPLEnvironment", MagicMock(return_value=repl))
    primitives = MagicMock()
    primitives._last_inference_meta = {}
    prose = "Let me work through this step by step, computing the answer."
    solution = "```python\nimport sys\ndef solve():\n    print(42)\nsolve()\n```"
    primitives.llm_call.side_effect = [prose, solution if recover else prose]
    result = delegation._run_specialist_loop(
        "Write a Python solution", "", "implement", "coder_escalation", "repl", primitives, None
    )
    assert primitives.llm_call.call_count == 2
    assert (
        "Your previous response contained no executable code"
        in primitives.llm_call.call_args.args[0]
    )
    assert result.report_rescued is recover
    assert result.report != prose
    if not recover:
        assert result.report.startswith("[ERROR:")
        repl.execute.assert_not_called()


@pytest.mark.parametrize("narrow", [True, False])
def test_architect_system_role_with_narrow_stub_fallback(monkeypatch, narrow):
    seen = []
    primitives = MagicMock()
    primitives.get_request_deadline_s.return_value = None
    primitives.total_tokens_generated = 0
    primitives._early_stop_check = None

    def generate(prompt, role, skip_suffix, n_tokens, **kwargs):
        seen.append((prompt, kwargs))
        return "D|42"

    def narrow_generate(prompt, role, skip_suffix, n_tokens):
        return generate(prompt, role, skip_suffix, n_tokens)

    primitives.llm_call = narrow_generate if narrow else generate
    repl = MagicMock()
    repl._tool_invocations = 0
    monkeypatch.setattr(delegation, "REPLEnvironment", MagicMock(return_value=repl))
    answer, _ = delegation._architect_delegated_answer(
        "UNIQUE_QUESTION",
        "UNIQUE_EVIDENCE",
        primitives,
        SimpleNamespace(tool_registry=None),
        max_loops=1,
    )
    assert answer == "42"
    prompt, kwargs = seen[0]
    assert "UNIQUE_QUESTION" in prompt
    if narrow:
        assert kwargs == {}
        assert "<delegate to=" in prompt
    else:
        assert "<delegate to=" in kwargs["system_prompt"]
        assert "UNIQUE_QUESTION" not in kwargs["system_prompt"]
        assert "<delegate to=" not in prompt


@pytest.mark.parametrize(
    "text,expected",
    [
        ("```python\nLet me explain this.\n```", False),
        ("Let me work for a moment.", False),
        ('FINAL("Let me explain this.")', False),
        ('FINAL("print(42)")', True),
        ("```python\nx = 42\n```", True),
        ("#include <iostream>\nint main() {}", True),
    ],
)
def test_solution_code_validation(text, expected):
    assert delegation._has_solution_code(text) is expected
