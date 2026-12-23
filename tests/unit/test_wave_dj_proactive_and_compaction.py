"""Wave DJ: single-subtask aggregation fidelity and compaction anchors."""

from types import SimpleNamespace

from src.classifiers.compaction_entities import (
    extract_compaction_anchors,
    format_compaction_hint,
)
from src.proactive_delegation.review_service import AggregationService
from src.proactive_delegation.types import SubtaskResult
from tests.unit.test_wave_db2_prod_hygiene import direct  # noqa: F401


def _r(i, out, ok=True):
    return SubtaskResult(subtask_id=i, role="coder", output=out, success=ok)


def _agg(results):
    return AggregationService._aggregate_concatenate(SimpleNamespace(), results)


def test_single_subtask_is_raw():
    assert _agg([_r("S1", '{"a": 1}'), _r("S2", "x", ok=False)]) == '{"a": 1}'


def test_two_subtasks_keep_headers():
    out = _agg([_r("S1", "a"), _r("S2", "b")])
    assert out == "## S1 (coder)\n\na\n\n---\n\n## S2 (coder)\n\nb"


def test_no_usable():
    assert _agg([_r("S1", "a", ok=False), _r("S2", "")]) == ""


_TEXT = (
    "step failed: command exited with code 7 rc=2\n"
    "see https://example.com/a/b.html, and /workspace/src/app.py plus src/pkg/mod.py\n"
    "commit a1b2c3d4 deadbeef 12345678 abcdefabc loss=0.25 acc = 93%\n"
    "date 2024/01/05"
)


def test_anchors_extracted():
    a = extract_compaction_anchors(_TEXT)
    for want in (
        "exited with code 7",
        "rc=2",
        "https://example.com/a/b.html",
        "/workspace/src/app.py",
        "src/pkg/mod.py",
        "a1b2c3d4",
        "loss=0.25",
        "acc = 93%",
    ):
        assert want in a, want
    assert "deadbeef" not in a and "12345678" not in a and "abcdefabc" not in a
    assert "2024/01/05" not in a


def test_anchor_limits_and_empty():
    assert extract_compaction_anchors("") == []
    assert len(extract_compaction_anchors(_TEXT, max_items=3)) == 3
    a = extract_compaction_anchors(_TEXT, max_chars=40)
    assert sum(len(i) + 2 for i in a) <= 40


def test_hint():
    h = format_compaction_hint(60, "token", _TEXT)
    assert "150 characters" in h and "60 tokens" in h
    assert "Key verbatim literals" in h and "/workspace/src/app.py" in h
    assert "within 40 words" in format_compaction_hint(40, "word", "")
    assert "Key verbatim" not in format_compaction_hint(40, "word", "")


def test_direct_injects_anchors(direct):  # noqa: F811
    prompt = (
        "Compact the following command output to at most 60 tokens.\n"
        "```text\nopen /workspace/src/app.py\ncommand exited with code 7\n```"
    )
    _, calls = direct(prompt, "frontdoor", [("exited with code 7", "stop")])
    text, _, controls = calls[0]
    assert "/workspace/src/app.py" in text.split("Key verbatim literals")[-1]
    assert controls["enable_thinking"] is False
