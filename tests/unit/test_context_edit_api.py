import copy

import pytest

from src.context_edit_api import (
    ContextEditError,
    ContextEditOp,
    apply_context_edits,
)


def _hist():
    return [
        {"role": "system", "content": "sys"},  # 0
        {"role": "user", "content": "hello"},  # 1
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},  # 2
        {"role": "tool", "content": "X" * 100, "tool_call_id": "1"},  # 3
        {"role": "assistant", "content": "done"},  # 4
        {"role": "user", "content": "thanks"},  # 5
    ]


def test_replace_tool_output():
    h = _hist()
    r = apply_context_edits(h, [ContextEditOp.replace_tool_output(3, "short")])
    assert r.edited_messages[3]["content"] == "short"
    assert r.edited_messages[3]["tool_call_id"] == "1"
    assert len(r.edited_messages) == 6
    assert r.invalidated_from_index == 3
    assert r.preserved_prefix_messages == 3
    assert r.preserved_prefix_chars == len("sys") + len("hello")
    assert r.suffix_reusable_messages == 2
    assert r.estimated_saved_chars == 95


def test_drop_span():
    r = apply_context_edits(_hist(), [ContextEditOp.drop_span(2, 4)])
    assert [m["role"] for m in r.edited_messages] == ["system", "user", "assistant", "user"]
    assert r.invalidated_from_index == 2
    assert r.suffix_reusable_messages == 2
    assert r.estimated_saved_chars == 100


def test_fold_span():
    r = apply_context_edits(_hist(), [ContextEditOp.fold_span(1, 4, "sum")])
    assert r.edited_messages[1] == {"role": "assistant", "content": "sum"}
    assert len(r.edited_messages) == 4
    assert r.invalidated_from_index == 1
    assert r.suffix_reusable_messages == 2
    assert r.estimated_saved_chars == 5 + 100 - 3


def test_multiple_ops_order_independent():
    ops = [ContextEditOp.drop_span(4, 5), ContextEditOp.replace_tool_output(3, "s")]
    r = apply_context_edits(_hist(), ops)
    assert r.invalidated_from_index == 3
    assert r.suffix_reusable_messages == 1
    assert len(r.edited_messages) == 5
    assert r.edited_messages[3]["content"] == "s"
    assert r.estimated_saved_chars == 99 + 4


def test_immutability():
    h = _hist()
    snap = copy.deepcopy(h)
    r = apply_context_edits(h, [ContextEditOp.replace_tool_output(3, "z")])
    assert h == snap
    r.edited_messages[0]["content"] = "changed"
    assert h == snap


def test_no_ops_and_noop_edit():
    h = _hist()
    r = apply_context_edits(h, [])
    assert r.edited_messages == h and r.edited_messages is not h
    assert r.invalidated_from_index == 6
    assert r.preserved_prefix_messages == 6
    assert r.suffix_reusable_messages == 0
    assert r.estimated_saved_chars == 0
    r2 = apply_context_edits(h, [ContextEditOp.replace_tool_output(3, "X" * 100)])
    assert r2.invalidated_from_index == 6


def test_empty_history():
    r = apply_context_edits([], [])
    assert r.edited_messages == [] and r.invalidated_from_index == 0


def test_edit_at_tail_has_no_suffix():
    r = apply_context_edits(_hist(), [ContextEditOp.drop_span(5, 6)])
    assert r.suffix_reusable_messages == 0
    assert r.preserved_prefix_messages == 5


def test_growth_clamps_saved():
    r = apply_context_edits(_hist(), [ContextEditOp.replace_tool_output(3, "Y" * 500)])
    assert r.estimated_saved_chars == 0


@pytest.mark.parametrize(
    "op",
    [
        ContextEditOp.drop_span(-1, 2),
        ContextEditOp.drop_span(2, 99),
        ContextEditOp.drop_span(4, 2),
        ContextEditOp.replace_tool_output(1, "x"),  # not a tool
        ContextEditOp.replace_tool_output(6, "x"),
        ContextEditOp.fold_span(2, 2, "x"),
        ContextEditOp("bogus", 0, 1),
    ],
)
def test_invalid_ops(op):
    with pytest.raises(ContextEditError):
        apply_context_edits(_hist(), [op])


def test_overlap_rejected():
    with pytest.raises(ContextEditError):
        apply_context_edits(_hist(), [ContextEditOp.drop_span(1, 4), ContextEditOp.fold_span(3, 5, "s")])


def test_non_string_content_counted():
    h = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}, {"role": "tool", "content": "t"}]
    r = apply_context_edits(h, [ContextEditOp.replace_tool_output(1, "u")])
    assert r.preserved_prefix_chars > 0
