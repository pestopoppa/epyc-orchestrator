"""TD-14 (EIR@7a6a0264f) option_descriptions adoption in routing callers."""

from __future__ import annotations

from src.typed_decisions import QuestionKind
from src.typed_decisions import conversation_shadow as conv
from src.typed_decisions import predispatch_classifier as pre
from src.typed_decisions import shadow
from src.typed_decisions.native import build_native_prompt
from src.typed_decisions.runner import _build_prompt
from src.typed_decisions.schema import build_response_schema


def _predispatch_questions(monkeypatch):
    import src.typed_decisions.runner as runner

    captured = {}

    def fake(primitives, **kw):
        captured["q"] = kw["questions"]
        raise RuntimeError("stop")

    monkeypatch.setattr(runner, "run_typed_decisions", fake)
    clf = pre.PreDispatchClassifier()
    try:
        clf._classify_via_typed_decisions(
            primitives=object(), prompt="p", context="", tools=None
        )
    except RuntimeError:
        pass
    return captured["q"]


def _all_questions():
    qs = list(shadow.route_questions(["frontdoor"]))
    qs.append(conv.build_conversation_question())
    return qs


def _check(qs):
    choices = [q for q in qs if q.kind is QuestionKind.CHOICE]
    assert choices
    for q in choices:
        assert len(q.option_descriptions) == len(q.options)
        assert all(d and "\n" not in d for d in q.option_descriptions)
    assert build_native_prompt("state", qs)
    assert _build_prompt("state", tuple(qs), build_response_schema(tuple(qs)))


def test_shadow_and_conversation_choice_descriptions():
    _check(_all_questions())


def test_unknown_role_falls_back_without_error():
    qs = shadow.route_questions(["custom_a", "custom_b"])
    role = qs[0]
    assert role.options[:2] == ("custom_a", "custom_b")
    assert role.option_descriptions == ()


def test_predispatch_choice_descriptions(monkeypatch):
    qs = _predispatch_questions(monkeypatch)
    assert [q.id for q in qs] == ["risk", "intent"]
    _check(list(qs))
