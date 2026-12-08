"""Shape detection and verification for extractive spill summaries."""

import json
from unittest.mock import MagicMock

import pytest

from src.features import reset_features
from src.repl_environment import REPLConfig, REPLEnvironment
from src.repl_environment.spill_extract import (
    detect_spill_shape_header,
    extractive_summary,
    verify_spill_quotes,
)


@pytest.mark.parametrize(
    ("text", "parts"),
    [
        ('{"alpha": 1, "beta": []}', ("JSON object", "2 keys", "alpha", "beta")),
        ('[{"a": 1}, {"a": 2}]', ("JSON array", "2 items")),
        ("name,value\na,1\nb,2\n", ("CSV", "name", "value", "2 rows")),
        ("name\tvalue\na\t1\n", ("TSV", "1 rows")),
        ("class Foo:\n    def bar(self): pass\n", ("Python", "Foo", "bar")),
        (
            "FAILED test_a.py::test_x - AssertionError\n=== 1 failed, 2 passed ===",
            ("1 failed", "FAILED"),
        ),
    ],
)
def test_shapes(text, parts):
    header = detect_spill_shape_header(text)
    assert header and all(part in header for part in parts)


def test_ambiguous_and_edit_content():
    assert detect_spill_shape_header("ordinary unstructured prose") is None
    assert detect_spill_shape_header("diff --git a/x b/x\n+def f(): pass") is None
    assert detect_spill_shape_header('{"incomplete":') is None


def test_symbol_cap():
    text = "\n".join(f"def f{i}(): pass" for i in range(12))
    header = detect_spill_shape_header(text)
    assert "f9" in header and "f10" not in header and "..." in header


def test_shape_integrated_and_summary_shorter():
    text = json.dumps({"items": list(range(1000))})
    result = extractive_summary(text, "missing", head_chars=100, tail_chars=80)
    assert "JSON object" in result and text[:100] in result and result.endswith(text[-80:])
    assert len(result) < len(text)
    assert len(extractive_summary("x" * 101, "", head_chars=50, tail_chars=50)) < 101


def test_quote_verification():
    text = "start café\nFAILED test_one\nend"
    good = verify_spill_quotes(
        text, ["café", "FAILED test_one"], exit_status=1, summary_text="short"
    )
    assert good == {
        "ok": True,
        "verified_quotes": ["café", "FAILED test_one"],
        "reasons": [],
        "fallback_required": False,
    }
    bad = verify_spill_quotes(text, ["cafe", "FAILED test_one"], summary_text=text)
    assert not bad["ok"] and bad["fallback_required"] and len(bad["reasons"]) == 2
    assert bad["verified_quotes"] == ["FAILED test_one"]
    assert verify_spill_quotes(text, ["start"], exit_status=2)["fallback_required"]
    assert verify_spill_quotes(text, ["start"], summary_text="  ")["fallback_required"]
    assert verify_spill_quotes(text, [""], summary_text="short")["fallback_required"]


def test_flag_off_worker_invariance(tmp_path, monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_SPILL_EXTRACTIVE_SUMMARY", raising=False)
    reset_features()
    worker = MagicMock()
    worker.llm_call.return_value = "WORKER SUMMARY"
    repl = REPLEnvironment(
        context="x",
        config=REPLConfig(output_cap=100, spill_dir=str(tmp_path)),
        llm_primitives=worker,
    )
    result = repl._spill_output(json.dumps({"items": list(range(200))}))
    worker.llm_call.assert_called_once()
    assert "WORKER SUMMARY" in result and "[Shape:" not in result
    reset_features()
