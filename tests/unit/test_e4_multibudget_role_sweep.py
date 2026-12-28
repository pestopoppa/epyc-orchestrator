import io
import json
from urllib.parse import urlparse

import pytest

from scripts.benchmark import e4_multibudget_role_sweep as sweep


@pytest.mark.parametrize(
    ("text", "gold", "correct"),
    [
        (r"Work \boxed{5}. Final \boxed{\frac{3}{2}}", "1.5", True),
        (r"\boxed{−1,250\text{ meters}}", -1250, True),
        (r"\boxed{1.5000001}", "1.5", True),
        (r"\boxed{0.12}", "12", False),
        (r"<think>\boxed{1}</think> no final answer", 1, False),
        (r"\boxed{1}\boxed{\frac{2}{3}", 1, False),
        (r"\boxed{\frac{1}{0}}", 1, False),
        (r"\boxed{NaN}", "NaN", False),
    ],
)
def test_numeric_scoring(text, gold, correct):
    assert sweep.numeric_correct(sweep.extract_answer(text), gold) is correct


@pytest.mark.parametrize(
    ("reason", "content", "truncated"),
    [
        ("length", r"\boxed{3}", True),
        ("stop", "<think>unfinished", True),
        ("stop", "<think>a</think><think>b", True),
        ("stop", "<think>finished</think>", False),
        ("stop", "</think>answer", False),
    ],
)
def test_truncation(reason, content, truncated):
    assert sweep.is_truncated(reason, content) is truncated


def test_rescues_are_paired_by_id_and_divided_by_previous_misses():
    previous = [{"id": i, "correct": correct} for i, correct in enumerate((True, False, False))]
    rows = [
        {"id": i, "correct": i == 1, "truncated": i == 2, "completion_tokens": i + 1}
        for i in (2, 1, 0)
    ]
    metrics = sweep.summarize(rows, previous)
    assert metrics["rescue_count"] == 1
    assert metrics["harm_count"] == 1
    assert metrics["rescue_rate_vs_prev_budget"] == 0.5
    assert metrics["overall_accuracy"] == pytest.approx(1 / 3)
    assert metrics["finished_only_accuracy"] == 0.5


@pytest.mark.parametrize("budgets", [[1, 2], [1, 1, 2], [0, 1, 2]])
def test_budget_refusal(budgets):
    with pytest.raises(ValueError, match="TB-MULTIBUDGET-1"):
        sweep.validate_budgets(budgets)


@pytest.mark.parametrize("top_truncations", [1, 2])
def test_mocked_http_sweep(monkeypatch, tmp_path, top_truncations):
    calls = []

    def fake_open(request, *, timeout):
        assert urlparse(request.full_url).path == "/v1/chat/completions"
        assert request.get_method() == "POST"
        assert timeout > 0
        payload = json.loads(request.data)
        budget = payload["max_tokens"]
        prompt = payload["messages"][0]["content"]
        item_id = int(prompt.splitlines()[0])
        thinking = payload["chat_template_kwargs"]["enable_thinking"]
        calls.append((item_id, budget, thinking))
        assert payload["seed"] == 42
        assert payload["model"] == "served-model"
        assert ("Think step by step briefly" in prompt) is not thinking
        truncated = thinking and budget == 300 and item_id < top_truncations
        response = {
            "choices": [
                {
                    "message": {"content": r"\boxed{1}", "reasoning_content": "work"},
                    "finish_reason": "length" if truncated else "stop",
                }
            ],
            "usage": {"completion_tokens": budget - item_id},
        }
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(sweep, "urlopen", fake_open)
    prompts = tmp_path / "prompts.json"
    out = tmp_path / "receipt.json"
    prompts.write_text(
        json.dumps([{"id": i, "prompt": str(i), "answer": 1 if i < 10 else 2} for i in range(20)])
    )
    sweep.main(
        [
            "--url",
            "http://localhost:8070/v1/chat/completions",
            "--role",
            "frontdoor",
            "--model",
            "served-model",
            "--prompts",
            str(prompts),
            "--out",
            str(out),
            "--budgets",
            "300",
            "100",
            "200",
            "--include-prompt-cot",
            "--seed",
            "42",
        ]
    )
    receipt = json.loads(out.read_text())
    assert sorted(calls) == sorted(
        (i, budget, thinking)
        for i in range(20)
        for budget, thinking in [(100, True), (200, True), (300, True), (300, False)]
    )
    top = receipt["curves"]["think@300"]
    assert top["truncation_rate"] == top_truncations / 20
    assert top["harm_count"] == top_truncations
    assert top["items"][0]["extracted_answer"] == "1"
    assert top["items"][0]["correct"] is False
    assert top["items"][0]["completion_tokens"] == 300
    assert receipt["curves"]["prompt_cot@300"]["rescue_count"] is None
    gate_pass = top_truncations == 1
    assert top["uncensored_top_gate_pass"] is gate_pass
    assert receipt["uncensored_top_gate_pass"] is gate_pass
    assert receipt["recommended"] == (
        {"model": "served-model", "level": "think", "budget_tokens": 100} if gate_pass else None
    )


def test_dry_run_uses_no_network(monkeypatch, capsys):
    def unexpected_request(*args, **kwargs):
        pytest.fail("dry run attempted a network request")

    monkeypatch.setattr(sweep, "urlopen", unexpected_request)
    sweep.main(["--dry-run"])
    assert "passed" in capsys.readouterr().out
