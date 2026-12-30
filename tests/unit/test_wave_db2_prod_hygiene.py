"""Regression coverage for patch, compaction, and code-impact prompt handling."""

from types import SimpleNamespace
import time

import pytest

from src.api.models import ChatRequest
from src.api.routes import chat_routing
from src.api.routes.chat_pipeline import direct_stage, routing_decision
from src.api.routes.chat_utils import RoutingResult
from src.backends.repl_thinking_budget import current_thinking_controls
from src.classifiers.code_prompt_intent import (
    _is_code_impact_audit_prompt,
    _is_inline_patch_prompt,
    _is_strict_budget_compaction_prompt,
)
from src.graph.helpers import normalize_unified_diff
from src.prompt_builders.builder import PromptBuilder

_PATCH = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x = 1\n+x = 2"
_PATCH_PROMPT = "Fix the bug in app.py and return a unified diff.\n```python\nx = 1\n```"
_COMPACTION = (
    "Compact the following command output to at most 60 tokens.\n"
    "```text\ngrep results: /workspace/src/app.py\ncommand exited with code 7\n```"
)
_AUDIT = (
    "Audit the following refactor. List affected files, symbols, and callers for the change. "
    "Return a JSON object with a callers field."
)


def test_normalizes_hunks_and_only_diff_fences():
    python = "```python\nprint('unchanged')\n```"
    diff = (
        "```python\n"
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n+++ b/app.py\n"
        "@@ -10,7 +11,8 @@ function_name\n"
        " context\n-old\n\\ No newline at end of file\n+new\n\n end\n"
        "@@ -30 +31 @@ another_function\n+one\n+two\n\n"
        "--- a/other.py\n+++ b/other.py\n"
        "@@ -0,0 +1 @@\n+other\n"
        "```"
    )
    answer = f"{python}\n\n{diff}\n\n{python}"
    expected = (
        f"{python}\n\n"
        + diff.replace("```python", "```diff", 1)
        .replace("-10,7 +11,8", "-10,4 +11,4")
        .replace("+new\n\n end", "+new\n \n end")
        .replace("-30 +31", "-30,0 +31,2")
        + f"\n\n{python}"
    )
    assert normalize_unified_diff(answer) == expected
    assert normalize_unified_diff(expected) == expected


@pytest.mark.parametrize("tag", ["", "text", "patch", "diff"])
def test_corrects_single_hunk_with_crlf(tag):
    answer = f"```{tag}\r\n" + _PATCH.replace("-1 +1", "-1,4 +1,5").replace("\n", "\r\n")
    answer += "\r\n```\r\n"
    expected = "```diff\r\n" + _PATCH.replace("-1 +1", "-1,1 +1,1").replace("\n", "\r\n")
    assert normalize_unified_diff(answer) == expected + "\r\n```\r\n"


@pytest.mark.parametrize(
    "answer",
    [
        "```python\nprint('@@ -1,2 +1,2 @@')\n```",
        "# Markdown\n--- file header\n+++ another header\nno hunk\n",
        "@@ -1,2 +2,3 @@\n-orphan\n+example\n",
        _PATCH,
        "--- a/doc.md\n+++ b/doc.md\n@@ -1 +1 @@\n--- deleted prose\n+++ added prose\n",
        "\n\n",
    ],
)
def test_preserves_other_answers(answer):
    assert normalize_unified_diff(answer) == answer


@pytest.fixture
def direct(monkeypatch, mock_llm_primitives, mock_app_state):
    monkeypatch.setattr(mock_app_state, "progress_logger", None)
    monkeypatch.setattr(direct_stage, "uncertainty_gate_mode", lambda: "off")
    monkeypatch.setattr(direct_stage, "get_strict_solo_role", lambda: None)
    monkeypatch.setattr(
        "src.proactive_delegation.consultation_cascade.should_use_consultation_cascade",
        lambda *args, **kwargs: False,
    )
    monkeypatch.delenv("ORCHESTRATOR_DIRECT_PATCH_MAX_TOKENS", raising=False)

    def run(prompt, role, replies, **request_kwargs):
        calls = []
        replies = iter(replies)
        metadata = {}

        def llm_call(text, **kwargs):
            calls.append((text, kwargs, current_thinking_controls()))
            answer, reason = next(replies)
            metadata["completion_reason"] = reason
            return answer

        mock_llm_primitives.llm_call.side_effect = llm_call
        mock_llm_primitives.get_last_inference_meta.side_effect = lambda: dict(metadata)
        mock_llm_primitives.get_request_deadline_s.return_value = None
        request = ChatRequest(prompt=prompt, real_mode=True, **request_kwargs)
        routing = RoutingResult(task_id="request", task_ir={}, use_mock=False)
        response = direct_stage._execute_direct(
            request, routing, mock_llm_primitives, mock_app_state, time.perf_counter(), role
        )
        return response, calls

    return run


@pytest.mark.parametrize("role", ["coder_escalation", "architect_critic"])
@pytest.mark.parametrize(
    "first_reply",
    [
        ("I will inspect the repository to locate the bug.", "stop"),
        ("The changes needed are", "length"),
    ],
)
def test_inline_patch_budget_and_same_role_retry(direct, role, first_reply):
    response, calls = direct(_PATCH_PROMPT, role, [first_reply, (_PATCH, "stop")])
    assert len(calls) == 2
    for prompt, kwargs, _controls in calls:
        assert kwargs["role"] == role
        assert kwargs["n_tokens"] == 6144
        assert "in a ```diff block" in prompt
        assert "ONLY valid Python code" not in prompt
    assert calls[0][2]["reasoning_budget_tokens"] == 2048
    assert calls[0][2]["reasoning_effort"] == "low"
    assert calls[1][2] == {"enable_thinking": False, "reasoning_budget_tokens": 0}
    assert "Output ONLY a valid ```diff block" in calls[1][0]
    assert response.answer == _PATCH


def test_inline_patch_respects_caps_and_skips_retry_in_solo(direct, monkeypatch):
    monkeypatch.setattr(direct_stage, "get_strict_solo_role", lambda: "coder_escalation")
    monkeypatch.setenv("ORCHESTRATOR_DIRECT_PATCH_MAX_TOKENS", "5000")
    for cap, expected in [(None, 5000), (1200, 1200)]:
        response, calls = direct(
            _PATCH_PROMPT,
            "coder_escalation",
            [("Let me check the code.", "length")],
            max_tokens=cap,
        )
        assert len(calls) == 1
        assert calls[0][1]["n_tokens"] == expected
        assert 0 < calls[0][2]["reasoning_budget_tokens"] < expected
        assert response.answer == "Let me check the code."


@pytest.mark.parametrize(
    "prompt,context,expected",
    [
        (_PATCH_PROMPT, None, True),
        ("Return a unified diff for app.py. Do not run tests.", "x = 1", True),
        ("Write a Python function to add two numbers.", None, False),
        ("Return a unified diff for the fix.", None, False),
        (_PATCH_PROMPT + "\nRun tests and inspect the repository.", None, False),
        (_AUDIT + "\n```diff\n" + _PATCH + "\n```", None, False),
    ],
)
def test_inline_patch_detection(prompt, context, expected):
    assert _is_inline_patch_prompt(prompt, context) is expected


@pytest.fixture
def route(monkeypatch):
    monkeypatch.setattr(routing_decision, "LONG_CONTEXT_CONFIG", {"enabled": False})
    monkeypatch.setattr(routing_decision, "pandora_enabled", lambda: False)
    monkeypatch.setattr(routing_decision, "bounded_direct_tool_request", lambda request: False)
    monkeypatch.setattr(routing_decision, "cheap_routing_scores", lambda *args: {})
    monkeypatch.setattr(
        routing_decision,
        "features",
        lambda: SimpleNamespace(decision_model_pre_routing=True),
    )
    monkeypatch.setattr(
        "src.registry.stack_priors.live_stack_role_ids",
        lambda: {"frontdoor", "coder_escalation"},
    )
    monkeypatch.delenv("ORCHESTRATOR_WAVE_AT_SPECIALIST_PROMOTION", raising=False)

    def select(prompt, gate_role):
        monkeypatch.setattr(
            "src.typed_decisions.predispatch_classifier.run_pre_routing_gate",
            lambda *args, **kwargs: {
                "decision_model_used": True,
                "decision_model_gate": {"role": gate_role},
            },
        )
        return routing_decision.select_initial_route(
            ChatRequest(prompt=prompt), SimpleNamespace(hybrid_router=None), {}, False, {}
        )[:2]

    return select


def test_compaction_routes_to_frontdoor_and_direct(direct, route):
    assert route(_COMPACTION, "coder_escalation") == (["frontdoor"], "strict_budget_compaction")
    assert chat_routing._should_use_direct(_COMPACTION, "log data\n" * 1000)
    _, calls = direct(
        _COMPACTION, "frontdoor", [("/workspace/src/app.py: command exited with code 7", "stop")]
    )
    assert len(calls) == 1
    text, _, controls = calls[0]
    assert "plain text lines only" in text
    assert "file paths verbatim" in text
    assert "hashes" in text and '"exited with code N" verbatim' in text
    assert "at most 192 characters" in text
    assert controls == {"enable_thinking": False, "reasoning_budget_tokens": 0}


@pytest.mark.parametrize(
    "prompt,expected",
    [
        (_COMPACTION, True),
        ("Summarize this log in <= 80 words.", True),
        ("Compress the tool output below to max 100 tokens.", True),
        ("Summarize the output.", False),
        ("Summarize this book in under 20 words.", False),
        ("Run the command and summarize its output in under 80 words.", False),
        ("Summarize the log under 40 tokens, fix the bug, and return a unified diff.", False),
        (_PATCH_PROMPT, False),
    ],
)
def test_compaction_detection(prompt, expected):
    assert _is_strict_budget_compaction_prompt(prompt) is expected


def test_audit_routing_and_completeness(direct, route):
    long_audit = _AUDIT + "\n" + "Reference material. " * 750
    assert _is_code_impact_audit_prompt(long_audit)
    assert not routing_decision._should_keep_long_doc_on_frontdoor(long_audit, "", {"frontdoor"})
    assert route(long_audit, "frontdoor") == (
        ["coder_escalation"],
        "decision_model_pre_routing:code_impact_audit",
    )
    assert not _is_code_impact_audit_prompt(_COMPACTION)
    assert not _is_code_impact_audit_prompt("List references for this article.")

    _, calls = direct(_AUDIT, "coder_escalation", [('{"callers": []}', "stop")])
    assert "production and test callers and files (including tests/)" in calls[0][0]
    assert "exact requested output schema verbatim" in calls[0][0]
    builder = PromptBuilder()
    first = builder.build_root_lm_prompt("", _AUDIT, turn=0)
    second = builder.build_root_lm_prompt("", _AUDIT, turn=1)
    assert "tests/" in first and "exact requested output schema verbatim" in first
    assert "exact requested output schema verbatim" not in second


def test_audit_promotes_fallback_frontdoor(route, monkeypatch):
    monkeypatch.setattr(
        routing_decision,
        "features",
        lambda: SimpleNamespace(decision_model_pre_routing=False, binding_routing=False),
    )
    result = routing_decision.select_initial_route(
        ChatRequest(prompt=_AUDIT),
        SimpleNamespace(hybrid_router=None),
        {},
        False,
        {},
        lambda *args, **kwargs: ("frontdoor", "rules"),
    )
    assert result[:2] == (["coder_escalation"], "rules:code_impact_audit")


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("Read this article.", True),
        ("Return a unified diff.", False),
        ("Review src/a.py, src/b.py, and tests/test_a.py.", False),
    ],
)
def test_long_document_guard_exempts_code(prompt, expected):
    assert (
        routing_decision._should_keep_long_doc_on_frontdoor(
            prompt, "Padded text. " * 1500, {"frontdoor"}
        )
        is expected
    )
