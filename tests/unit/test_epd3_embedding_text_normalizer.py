"""EPD-3: canonical embedding-text normalizer + writer-path leakage detector."""

from __future__ import annotations

import random

import pytest

from src.routing.embedding_text_normalizer import (
    EMBED_TEXT_MAX_CHARS,
    WriterConvention,
    WriterPathLeakageError,
    assert_no_writer_path_leakage,
    canonical_text,
    detect_convention,
    detect_writer_path_leakage,
    is_canonical,
    is_idempotent,
    normalize_embedding_text,
    normalize_rows,
    parse_embedding_text,
    structural_signature,
)

TASK = "type:code | objective:write a parser | priority:high"
CHAT = "type:chat | objective:what is the capital of France?"
RAW = "what is the capital of France?"


# --- parsing / convention detection -----------------------------------------


@pytest.mark.parametrize(
    ("text", "conv"),
    [
        (TASK, WriterConvention.TASK_WITH_PRIORITY),
        (CHAT, WriterConvention.CANONICAL),
        ("objective:x", WriterConvention.CANONICAL),
        (RAW, WriterConvention.RAW_TEXT),
        ("type:t | objective:o | constraints:c", WriterConvention.DRIFTED_SEGMENTS),
        ("type:t | objective:o | priority:p | input_types:a", WriterConvention.DRIFTED_SEGMENTS),
        ("[repair] hello", WriterConvention.MARKED),
        ("[seed] type:t | objective:o", WriterConvention.MARKED),
        ("", WriterConvention.EMPTY),
        ("   ", WriterConvention.EMPTY),
        (None, WriterConvention.EMPTY),
    ],
)
def test_detect_convention(text, conv):
    assert detect_convention(text) is conv


def test_parse_task_with_priority():
    p = parse_embedding_text(TASK)
    assert (p.task_type, p.objective, p.dropped_segments) == ("code", "write a parser", ("priority",))


def test_parse_objective_with_literal_pipe_is_kept():
    p = parse_embedding_text("type:t | objective:a | b | c | priority:low")
    assert p.objective == "a | b | c"
    assert p.dropped_segments == ("priority",)


def test_parse_priority_before_objective():
    p = parse_embedding_text("type:t | priority:high | objective:o")
    assert (p.task_type, p.objective) == ("t", "o")


def test_parse_unknown_key_prefix_is_raw_text():
    p = parse_embedding_text("note: remember to call mom")
    assert p.convention is WriterConvention.RAW_TEXT
    assert p.objective == "note: remember to call mom"


def test_unknown_bracket_is_not_stripped():
    p = parse_embedding_text("[1] first item")
    assert p.stripped_markers == ()
    assert p.objective == "[1] first item"


def test_multiple_markers_stripped_case_insensitive():
    p = parse_embedding_text("[REPAIR][faiss]  type:x | objective:y")
    assert p.stripped_markers == ("repair", "faiss")
    assert (p.task_type, p.objective) == ("x", "y")


def test_multiline_objective_preserved():
    p = parse_embedding_text("objective:line1\nline2 | priority:p")
    assert p.objective == "line1\nline2"


# --- normalization ------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (TASK, "type:code | objective:write a parser"),
        (CHAT, CHAT),
        (RAW, "objective:" + RAW),
        ("  [repair]  " + RAW + "  ", "objective:" + RAW),
        ("type:  | objective:o", "objective:o"),
        ("type:t | objective:o | constraints:c | input_types:i", "type:t | objective:o"),
        ("", "objective:"),
    ],
)
def test_normalize_basic(text, expected):
    assert normalize_embedding_text(text) == expected


def test_normalize_never_contains_priority_or_markers():
    for t in (TASK, "[seed] " + TASK, "type:a | priority:b | objective:c"):
        out = normalize_embedding_text(t)
        assert "priority:" not in out and "[seed]" not in out
        assert is_canonical(out)


def test_default_vs_override_task_type():
    assert normalize_embedding_text(RAW, default_task_type="chat") == "type:chat | objective:" + RAW
    assert normalize_embedding_text(TASK, default_task_type="chat").startswith("type:code |")
    assert normalize_embedding_text(TASK, override_task_type="z").startswith("type:z |")


def test_writer_marker_types_dropped_then_defaulted():
    out = normalize_embedding_text(CHAT, writer_marker_types={"CHAT"}, default_task_type="general")
    assert out == "type:general | objective:what is the capital of France?"


def test_objective_max_chars_and_total_cap():
    long_obj = "x" * 500
    assert normalize_embedding_text(long_obj, objective_max_chars=200) == "objective:" + "x" * 200
    huge = "y" * (EMBED_TEXT_MAX_CHARS + 100)
    assert len(normalize_embedding_text(huge)) == EMBED_TEXT_MAX_CHARS


@pytest.mark.parametrize("text", [TASK, CHAT, RAW, "[repair] " + TASK, "", "type:t | objective:a | b"])
def test_idempotent(text):
    assert is_idempotent(text)
    assert is_idempotent(text, default_task_type="d", objective_max_chars=10)


def test_all_writer_conventions_converge():
    obj = "summarize the report"
    variants = [
        f"type:general | objective:{obj} | priority:normal",
        f"type:general | objective:{obj}",
        f"[repair] {obj}",
        obj,
        f"type:general | objective:{obj} | constraints:none",
    ]
    outs = {normalize_embedding_text(v, default_task_type="general") for v in variants}
    assert outs == {f"type:general | objective:{obj}"}


def test_is_canonical():
    assert is_canonical("type:t | objective:o")
    assert is_canonical("objective:o")
    assert not is_canonical(TASK)
    assert not is_canonical(RAW)
    assert not is_canonical("[seed] objective:o")
    assert not is_canonical("")
    assert not is_canonical(None)


def test_canonical_text_matches_memory_record():
    mr = pytest.importorskip("orchestration.repl_memory.memory_record")
    cases = [("o", "t"), ("  o  ", None), ("o", "  "), ("", "t"), ("a | b", "t"), ("z" * 3000, "t")]
    for obj, tt in cases:
        assert canonical_text(obj, tt) == mr.canonical_embedding_text(obj, tt, "high")
    for text in (TASK, CHAT, "[repair] " + RAW):
        out = normalize_embedding_text(text)
        assert mr.verify_single_convention([out])["ok"]


def test_canonical_text_none_inputs():
    assert canonical_text(None, None) == "objective:"


# --- leakage detector ---------------------------------------------------------


def _legacy_mixed_store(n: int = 60, seed: int = 0) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    rows: list[tuple[str, str]] = []
    for i in range(n):
        obj = f"question {i} " + "w" * rng.randint(5, 600)
        rows.append((f"type:general | objective:{obj[:200]} | priority:normal", "task_writer"))
        rows.append((f"type:chat | objective:{obj[:200]}", "chat_writer"))
        rows.append((obj[:450], "faiss_repair"))
    return rows


def test_legacy_store_leaks_writer_path():
    report = detect_writer_path_leakage(_legacy_mixed_store())
    assert report.leaks
    assert report.max_auc > 0.9
    assert set(report.writer_paths) == {"task_writer", "chat_writer", "faiss_repair"}
    assert report.convention_counts["task_writer"] == {"task_with_priority": 60}
    with pytest.raises(WriterPathLeakageError):
        assert_no_writer_path_leakage(_legacy_mixed_store())


def test_normalized_store_does_not_leak():
    rows = normalize_rows(
        _legacy_mixed_store(),
        writer_marker_types={"chat"},
        default_task_type="general",
        objective_max_chars=200,
    )
    report = assert_no_writer_path_leakage(rows)
    assert not report.leaks
    assert report.max_auc == pytest.approx(0.5)
    assert all(is_canonical(t) for t, _ in rows)


def test_partial_normalization_still_leaks_via_type_presence():
    # Without a default type, raw rows lack type:, which alone identifies the repair path.
    rows = normalize_rows(_legacy_mixed_store(), objective_max_chars=200)
    report = detect_writer_path_leakage(rows)
    assert report.leaks
    assert report.per_path_auc["faiss_repair"] == pytest.approx(1.0)


def test_truncation_length_leak_detected():
    rows = [("objective:" + "a" * 200, "legacy")] * 10 + [("objective:" + "a" * 300, "new")] * 10
    assert detect_writer_path_leakage(rows).leaks


def test_single_path_and_empty_inputs():
    assert detect_writer_path_leakage([]).max_auc == 0.5
    rep = detect_writer_path_leakage([(TASK, "only")] * 5)
    assert not rep.leaks and rep.per_path_auc == {}


def test_threshold_validation_and_to_dict():
    with pytest.raises(ValueError):
        detect_writer_path_leakage([], threshold=0.3)
    d = detect_writer_path_leakage(_legacy_mixed_store(10)).to_dict()
    assert d["leaks"] is True and d["n_rows"] == 30
    assert set(d) >= {"per_path_auc", "max_auc", "threshold", "convention_counts"}


def test_structural_signature_is_content_free():
    assert structural_signature("objective:apples") == structural_signature("objective:oranges")
    assert structural_signature(TASK) != structural_signature(normalize_embedding_text(TASK))
