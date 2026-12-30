"""Factual search fallback: abstention / low-confidence niche-factual answers."""

from unittest.mock import MagicMock, patch

import pytest

from src.api.models import ChatRequest
from src.api.routes.chat_pipeline.factual_search_fallback import (
    clean_search_query,
    maybe_search_fallback,
)
from src.classifiers.factual_risk import is_abstention_answer

NICHE = "Who was the first recipient of the Hugo Award for Best Novel? Put your final answer in <answer></answer> tags."
CODE = "Write a python function that returns the first recipient of the award in 1953?"
SEARCH = "src.tools.web.search.web_search"
HITS = {"results": [{"title": "Hugo", "snippet": "Alfred Bester won in 1953."}]}


def prim(conf=None, synth="Alfred Bester"):
    p = MagicMock()
    p.llm_call.return_value = synth
    p.get_last_inference_meta.return_value = {"confidence": conf} if conf is not None else {}
    return p


def req(prompt=NICHE, real=True):
    return ChatRequest(prompt=prompt, real_mode=real)


def run(r, answer, p, enabled=True):
    return maybe_search_fallback(r, answer, p, "frontdoor", enabled=enabled)


def test_abstention_triggers_search_and_tagged_synthesis():
    p = prim()
    with patch(SEARCH, return_value=HITS) as ws:
        out, fired = run(req(), "<answer>I don't know</answer>", p)
    assert fired and out == "<answer>Alfred Bester</answer>"
    assert ws.call_args.kwargs["max_results"] == 5
    kw = p.llm_call.call_args.kwargs
    assert kw["n_tokens"] == 256 and kw["temperature"] == 0.0 and kw["role"] == "frontdoor"


def test_low_confidence_triggers():
    with patch(SEARCH, return_value=HITS):
        out, fired = run(req(), "<answer>Robert Heinlein</answer>", prim(conf=0.2))
    assert fired and "Bester" in out


def test_confident_answer_no_search():
    with patch(SEARCH) as ws:
        out, fired = run(req(), "<answer>Robert Heinlein</answer>", prim(conf=0.9))
    assert not fired and out == "<answer>Robert Heinlein</answer>"
    ws.assert_not_called()


def test_no_confidence_no_abstention_no_search():
    with patch(SEARCH) as ws:
        _, fired = run(req(), "Heinlein", prim())
    assert not fired
    ws.assert_not_called()


def test_non_factual_never_triggers():
    with patch(SEARCH) as ws:
        _, fired = run(req(CODE), "I don't know", prim(conf=0.1))
    assert not fired
    ws.assert_not_called()


@pytest.mark.parametrize("real,enabled", [(False, True), (True, False)])
def test_mock_or_disabled_never_triggers(real, enabled):
    with patch(SEARCH) as ws:
        _, fired = run(req(real=real), "I don't know", prim(), enabled=enabled)
    assert not fired
    ws.assert_not_called()


def test_error_answer_never_triggers():
    with patch(SEARCH) as ws:
        _, fired = run(req(), "[ERROR: boom]", prim(conf=0.0))
    assert not fired
    ws.assert_not_called()


def test_search_exception_and_empty_keep_answer():
    a = "<answer>unknown</answer>"
    with patch(SEARCH, side_effect=RuntimeError("net")):
        assert run(req(), a, prim()) == (a, False)
    with patch(SEARCH, return_value={"results": []}):
        assert run(req(), a, prim()) == (a, False)


@pytest.mark.parametrize("synth", ["", "[ERROR: x]", "I don't know"])
def test_bad_synthesis_keeps_answer(synth):
    a = "<answer>unknown</answer>"
    with patch(SEARCH, return_value=HITS):
        assert run(req(), a, prim(synth=synth)) == (a, False)


def test_synthesis_exception_keeps_answer():
    p = prim()
    p.llm_call.side_effect = RuntimeError("down")
    a = "I don't know"
    with patch(SEARCH, return_value=HITS):
        assert run(req(), a, p) == (a, False)


def test_query_cleanup_strips_answer_boilerplate():
    q = clean_search_query(NICHE)
    assert "<answer>" not in q and "tags" not in q
    assert q.startswith("Who was the first recipient")


def test_is_abstention_answer():
    assert is_abstention_answer("<answer>I don't know</answer>")
    assert is_abstention_answer("Unable to verify this.")
    assert not is_abstention_answer("<answer>Alfred Bester</answer>")
    assert not is_abstention_answer("[ERROR: unknown]")
