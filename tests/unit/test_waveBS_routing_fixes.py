"""Wave BS-3: routing fixes (task-semantic, no dataset names)."""

from src.api.routes.chat_pipeline import routing_decision as rd
from src.typed_decisions import predispatch_classifier as pc

LIVE = {"frontdoor", "architect_general", "coder_escalation"}


def test_factual_promotion_off_by_default(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_FACTUAL_PROMOTE_ARCHITECT", raising=False)
    import src.classifiers.factual_risk as fr

    monkeypatch.setattr(fr, "is_closed_book_niche_factual", lambda p, c: True)
    assert rd._promote_frontdoor_specialist_route("Who wrote X in 1923?", "", LIVE) is None
    monkeypatch.setenv("ORCHESTRATOR_FACTUAL_PROMOTE_ARCHITECT", "1")
    assert rd._promote_frontdoor_specialist_route("Who wrote X in 1923?", "", LIVE)[0] == (
        "architect_general"
    )


def test_prompt_preview_keeps_tail():
    text = "A" * 5000 + "FINAL QUESTION"
    out = pc._prompt_preview(text)
    assert out.endswith("FINAL QUESTION") and "\n...\n" in out and len(out) == 3005
    assert pc._prompt_preview("short") == "short"


def test_semantic_floor_escalates_hard_work():
    f = rd._full_request_semantic_floor
    assert f("Prove that for all n the sum is even.", "", LIVE)[0] == "architect_general"
    algo = "Read from standard input and write to standard output. Time limit 2 seconds."
    assert f(algo, "", LIVE)[0] == "coder_escalation"
    trace = "```python\ndef f(x):\n    return x*2\n```\nPredict the exact output of the function."
    assert f(trace, "", LIVE)[0] == "coder_escalation"
    assert f("Five people live in houses. Use the clues to solve this logic puzzle.", "", LIVE)[
        0
    ] == "architect_general"


def test_semantic_floor_keeps_simple_on_frontdoor():
    f = rd._full_request_semantic_floor
    for p in (
        "What is the capital of France?",
        "Summarize this paragraph in two sentences.",
        "Write a script that prints hello world.",
    ):
        assert f(p, "", LIVE) is None
    assert f("Prove that for all n", "", {"frontdoor"}) is None
