from src.api.routes.chat_delegation import _answer_linked_check
from src.api.routes.chat_pipeline.adoption import adopt_upgrade, is_adoptable_answer


def test_predicate():
    for bad in (None, "", "  ", "[ERROR: x]", "[Max turns reached]", "[Delegation timeout]"):
        assert not is_adoptable_answer(bad)
    for good in ("42", "Error: division by zero", "[1, 2"):
        assert is_adoptable_answer(good)


def test_adopt_keeps_prior():
    assert adopt_upgrade("good", "a", "[ERROR: boom]", "b") == ("good", "a", False)
    assert adopt_upgrade("good", "a", " better ", "b") == ("better", "b", True)


def test_answer_linked_check():
    assert _answer_linked_check("q", "42")
    assert not _answer_linked_check("q", "[ERROR: x]")
    assert not _answer_linked_check("Return JSON only.", "not valid json")
    assert _answer_linked_check("Return JSON only.", '{"ok": true}')
