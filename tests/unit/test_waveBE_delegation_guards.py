from types import SimpleNamespace

from src.api.routes import chat_delegation as cd
from src.api.routes.chat_delegation_config import (
    _sanitize_delegate_role,
    _valid_delegate_roles,
)


def test_include_vision_false_omits_vision():
    r = _valid_delegate_roles(include_vision=False)
    assert "worker_vision" not in r and "vision_escalation" not in r
    assert r


def test_text_only_coerced():
    for v in ("vision_escalation", "worker_vision"):
        assert _sanitize_delegate_role(v, has_image=False) == "coder_escalation"


def test_unserved_coerced_and_served_preserved():
    assert (
        _sanitize_delegate_role("vision_escalation", has_image=True, available_roles={"worker_general"})
        == "coder_escalation"
    )
    assert (
        _sanitize_delegate_role(
            "vision_escalation", has_image=True, available_roles={"vision_escalation"}
        )
        == "vision_escalation"
    )
    assert _sanitize_delegate_role("vision_escalation", has_image=True) == "vision_escalation"


def test_non_vision_untouched():
    for r in ("coder_escalation", "worker_general", "worker_math", "worker_summarize"):
        assert _sanitize_delegate_role(r, has_image=False, available_roles={"x"}) == r


def test_has_image_detection():
    assert not cd._delegation_has_image(SimpleNamespace(), None, "")
    assert cd._delegation_has_image(SimpleNamespace(), {"has_image": True}, "")
    assert cd._delegation_has_image(SimpleNamespace(image_path="/a.png"), None, "")


def test_clean_report_preferred():
    assert cd._latest_clean_report(["good answer", "[ERROR: timeout]"]) == "good answer"
    assert cd._latest_clean_report(["[ERROR: only error]"]) is None
    assert cd._latest_clean_report([]) is None
