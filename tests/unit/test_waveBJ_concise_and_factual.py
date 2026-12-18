import pytest

from src.api.routes.chat_pipeline import direct_stage as ds
from src.classifiers.factual_risk import is_closed_book_niche_factual as f


def test_planning_prompt_excluded():
    assert not f("Plan a fact-checking workflow for the claim that X won the 2025 prize. "
                 "What steps would you take to verify or refute this?")


def test_call_excluded():
    assert not f('CALL("web_search", {"q": "winner of the 1991 Scandinavian Masters"})')


def test_short_factual_true():
    assert f("What was the name of the winner of the 1991 Scandinavian Masters golf tournament?")


def test_concise_hint():
    h = ds._CONCISE_HINT
    assert "markdown table" in h and "verbatim" in h and "prefixes" in h


@pytest.mark.parametrize("val,exp", [(None, 15), ("5", 5), ("0", 0), ("200", 200), ("bad", 15)])
def test_effort_env(monkeypatch, val, exp):
    if val is None:
        monkeypatch.delenv("ORCHESTRATOR_DS41F_CLOSED_BOOK_EFFORT", raising=False)
    else:
        monkeypatch.setenv("ORCHESTRATOR_DS41F_CLOSED_BOOK_EFFORT", val)
    assert ds._closed_book_effort() == exp
    assert min(100, ds._closed_book_effort()) <= 100
