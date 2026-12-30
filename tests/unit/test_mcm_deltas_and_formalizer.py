from unittest.mock import MagicMock, patch

from src.api.routes.chat_utils import _formalize_output, _satisfies_format_spec
from src.api.routes.v1_escalation import build_escalation_delta_envelope
from src.graph.state import TaskState
from src.graph.workspace import record_obs2act


def test_envelope_bounded_and_keeps_prompt():
    out = build_escalation_delta_envelope(
        "Q?", attempted_role="frontdoor", failure_reason="quality", prior_answer="x" * 2000, observation="y" * 2000
    )
    head, _, tail = out.partition("[/Prior attempt delta]")
    assert len(head) <= 640 and tail.strip() == "Q?" and "quality" in head


def test_record_obs2act_idempotent(monkeypatch):
    monkeypatch.setenv("ORCH_OBS2ACT_HANDOFF", "1")
    st = TaskState(prompt="p")
    assert record_obs2act(st, "g", observations=["o"]) is True
    assert record_obs2act(st, "g", observations=["o"]) is False
    assert len(st.workspace_state["obs2act_records"]) == 1


def test_satisfies_spec():
    assert _satisfies_format_spec('{"a": 1}', "JSON format")
    assert not _satisfies_format_spec("nope", "JSON format")
    assert _satisfies_format_spec("one two three", "exactly 3 words")
    assert _satisfies_format_spec("1. a\n2. b", "numbered list")
    assert not _satisfies_format_spec("hi", "table format")


def test_valid_answer_skips_llm():
    prim = MagicMock()
    assert _formalize_output('{"a": 1}', "p", "JSON format", prim) == '{"a": 1}'
    prim.llm_call.assert_not_called()


def test_bad_rewrite_rejected():
    prim = MagicMock()
    prim.llm_call.return_value = "one two three four five"
    with patch("src.api.routes.chat_utils.build_formalizer_prompt", return_value="f"):
        assert _formalize_output("alpha beta gamma delta epsilon zeta", "p", "exactly 3 words", prim).startswith("alpha")


def test_rewrite_dropping_numbers_rejected():
    prim = MagicMock()
    prim.llm_call.return_value = "- the total is large indeed"
    with patch("src.api.routes.chat_utils.build_formalizer_prompt", return_value="f"):
        assert _formalize_output("total is 42 units", "p", "bullet list", prim) == "total is 42 units"
