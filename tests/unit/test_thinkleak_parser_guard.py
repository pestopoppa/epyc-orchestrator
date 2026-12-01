"""Unit tests for P13 EV-THINKLEAK-PARSER-GUARD-1 (<think> parser guard + MIT telemetry)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "benchmark"))

from debug_scorer import (  # noqa: E402
    THINK_LEAK_MARKERS,
    reset_think_leak_stats,
    score_answer,
    strip_think_blocks,
    strip_think_blocks_with_telemetry,
    summarize_think_leakage,
    think_leak_stats,
    think_leak_text_stats,
)


@pytest.fixture(autouse=True)
def _clean_think_leak_buckets():
    reset_think_leak_stats()
    reset_think_leak_stats("arm_a")
    reset_think_leak_stats("arm_b")
    yield
    reset_think_leak_stats()
    reset_think_leak_stats("arm_a")
    reset_think_leak_stats("arm_b")


class TestStripThinkBlocks:
    def test_clean_output_unchanged(self) -> None:
        res = strip_think_blocks_with_telemetry("  <answer>42</answer>  ")
        assert res.text == "<answer>42</answer>"
        assert res.has_think_open is False
        assert res.has_think_close is False
        assert res.has_stray_think_close is False
        assert res.has_think_close_no_open is False
        assert res.has_unclosed_think is False
        assert res.nested_depth_max == 0
        assert res.matched_blocks == 0

    def test_matched_single_and_multiple_blocks(self) -> None:
        raw = "<think>draft 1</think>\n<think>draft 2</think>\n<answer>99</answer>"
        res = strip_think_blocks_with_telemetry(raw)
        assert res.text == "<answer>99</answer>"
        assert res.has_think_open is True
        assert res.has_think_close is True
        assert res.has_stray_think_close is False
        assert res.has_unclosed_think is False
        assert res.nested_depth_max == 1
        assert res.matched_blocks == 2

    def test_nested_think_blocks_fully_stripped(self) -> None:
        raw = "prefix <think>outer <think>inner <think>deep</think> mid</think> tail</think> final"
        res = strip_think_blocks_with_telemetry(raw)
        assert res.text == "prefix  final"
        assert res.has_think_open is True
        assert res.has_think_close is True
        assert res.has_stray_think_close is False
        assert res.has_unclosed_think is False
        assert res.nested_depth_max == 3
        assert res.matched_blocks == 1

    def test_stray_think_close_strips_pre_close_leakage(self) -> None:
        raw = "Wait, maybe B? Actually let me double-check C.\n</think>\nAnswer: A"
        res = strip_think_blocks_with_telemetry(raw)
        assert res.text == "Answer: A"
        assert res.has_think_open is False
        assert res.has_think_close is True
        assert res.has_stray_think_close is True
        assert res.has_think_close_no_open is True
        assert res.has_unclosed_think is False

    def test_stray_think_close_after_matched_block_or_followed_by_matched(self) -> None:
        raw1 = "<think>ok</think>leaked pre-close </think> <answer>7</answer>"
        res1 = strip_think_blocks_with_telemetry(raw1)
        assert res1.text == "<answer>7</answer>"
        assert res1.has_stray_think_close is True

        raw2 = "leaked reasoning</think><think>more</think>42"
        res2 = strip_think_blocks_with_telemetry(raw2)
        assert res2.text == "42"
        assert res2.has_stray_think_close is True

    def test_unclosed_think_strips_to_eof(self) -> None:
        raw_no_prefix = "<think>Wait, let me verify this step by step..."
        res1 = strip_think_blocks_with_telemetry(raw_no_prefix)
        assert res1.text == ""
        assert res1.has_think_open is True
        assert res1.has_think_close is False
        assert res1.has_unclosed_think is True
        assert res1.has_stray_think_close is False

        raw_with_prefix = "42\n<think>Wait, let me check again"
        res2 = strip_think_blocks_with_telemetry(raw_with_prefix)
        assert res2.text == "42"
        assert res2.has_unclosed_think is True

    def test_case_insensitive_and_non_think_tags_preserved(self) -> None:
        raw = "<THINK>secret</Think><thinking>keep</thinking>"
        res = strip_think_blocks_with_telemetry(raw)
        assert res.text == "<thinking>keep</thinking>"
        assert res.has_think_open is True
        assert res.has_think_close is True
        assert res.has_stray_think_close is False
        assert res.has_unclosed_think is False


class TestScoreAnswerThinkLeakGuard:
    def test_stray_think_close_does_not_pollute_multiple_choice(self) -> None:
        # Old re.sub("<think>.*?</think>") left "Answer: B\n</think>\nA" intact,
        # causing _extract_multiple_choice_letter or text matching to see the leak.
        leaked = "Wait, initially I thought Answer: B.\n</think>\nAnswer: A"
        assert score_answer(leaked, "A", "multiple_choice") is True

        leaked_text = "Maybe wrong_choice?\n</think>\nright_choice"
        assert (
            score_answer(
                leaked_text,
                "right_choice",
                "multiple_choice",
                {"choices": ["wrong_choice", "right_choice"]},
            )
            is True
        )
        assert strip_think_blocks("leaked choice</think>right_choice") == "right_choice"

    def test_stray_think_close_does_not_pollute_exact_match_or_substring(self) -> None:
        leaked_em = "Wait, is it <answer>99</answer>? No, let me verify.\n</think>\n<answer>42</answer>"
        # Without stripping pre-</think>, contradictory structured finals would fail!
        assert score_answer(leaked_em, "42", "exact_match") is True

        leaked_sub = "The distractor cat appears in reasoning</think>dog"
        assert score_answer(leaked_sub, "cat", "substring") is False
        assert score_answer(leaked_sub, "dog", "substring") is True

    def test_unclosed_think_only_scores_false_on_empty_post_strip(self) -> None:
        # Unclosed <think> containing the expected string must NOT accidentally pass!
        unclosed = "<think>I think the answer is 42, wait let me double check..."
        assert score_answer(unclosed, "42", "substring") is False
        assert score_answer(unclosed, "42", "exact_match") is False

    def test_nested_think_does_not_leak_inner_tail(self) -> None:
        nested = "<think>outer <think>inner</think> <answer>99</answer></think><answer>42</answer>"
        assert score_answer(nested, "42", "exact_match") is True


class TestThinkLeakMarkersAndTelemetry:
    def test_all_mit_markers_detected(self) -> None:
        assert set(THINK_LEAK_MARKERS) == {
            "wait",
            "hmm",
            "alternatively",
            "let_me_re",
            "no_comma",
            "but_wait",
            "actually",
        }
        sample = (
            "Wait, hmmm actually let me double-check. "
            "Alternatively. No, but wait let me verify."
        )
        stats = think_leak_text_stats(sample, n_tok=100)
        assert stats["m_wait"] >= 1
        assert stats["m_hmm"] == 1
        assert stats["m_alternatively"] == 1
        assert stats["m_let_me_re"] == 2
        assert stats["m_no_comma"] == 1
        assert stats["m_but_wait"] == 1
        assert stats["m_actually"] == 1
        assert stats["has_marker"] is True
        assert 0.0 <= stats["first_marker_relpos"] < 0.2

    def test_clean_text_has_zero_markers(self) -> None:
        stats = think_leak_text_stats("The capital of France is Paris.", n_tok=10)
        assert stats["n_markers"] == 0
        assert stats["has_marker"] is False
        assert stats["first_marker_relpos"] is None

    def test_arm_bucketed_thinking_off_telemetry(self) -> None:
        score_answer(
            "Wait, let me verify.\n</think>\n42",
            "42",
            "exact_match",
            {"_eval_batch_id": "arm_a", "thinking_off": True, "_completion_tokens": 50},
        )
        score_answer(
            "<think>unclosed reasoning",
            "42",
            "exact_match",
            {"_eval_batch_id": "arm_a", "thinking_off": True, "_completion_tokens": 50},
        )
        score_answer(
            "42",
            "42",
            "exact_match",
            {"_eval_batch_id": "arm_b", "enable_thinking": False, "_completion_tokens": 20},
        )

        a_stats = think_leak_stats("arm_a")
        assert a_stats["n_samples"] == 2
        assert a_stats["thinking_off_n_samples"] == 2
        assert a_stats["frac_think_close_no_open"] == pytest.approx(0.5)
        assert a_stats["frac_unclosed_think"] == pytest.approx(0.5)
        assert a_stats["frac_with_marker"] == pytest.approx(0.5)
        assert a_stats["markers_per_sample"] == pytest.approx(1.0)
        assert a_stats["markers_per_1k"] == pytest.approx(20.0)

        b_stats = think_leak_stats("arm_b")
        assert b_stats["n_samples"] == 1
        assert b_stats["frac_think_close_no_open"] == 0.0
        assert b_stats["frac_with_marker"] == 0.0

    def test_summarize_think_leakage_empty_is_honest_none(self) -> None:
        s = summarize_think_leakage([])
        assert s["n_samples"] == 0
        assert s["frac_think_close_no_open"] is None
        assert s["frac_with_marker"] is None
        assert s["markers_per_1k"] is None

    def test_j12_think_loop_probe_records_mit_telemetry(self, tmp_path: Path) -> None:
        mod_path = REPO_ROOT / "scripts" / "benchmark" / "j12_think_loop_probe.py"
        spec = importlib.util.spec_from_file_location("j12_probe_p13", mod_path)
        assert spec is not None and spec.loader is not None
        probe = importlib.util.module_from_spec(spec)
        sys.modules["j12_probe_p13"] = probe
        spec.loader.exec_module(probe)

        rows = [
            probe._row_from_response(
                stamp="t",
                role="frontdoor",
                port=8070,
                task=probe.TASKS[0],
                http_status=200,
                response={
                    "choices": [{"message": {"content": "Wait, let me verify</think>391"}}],
                    "usage": {"completion_tokens": 40},
                },
                error_text=None,
                elapsed_s=0.1,
            ),
            probe._row_from_response(
                stamp="t",
                role="frontdoor",
                port=8070,
                task=probe.TASKS[1],
                http_status=200,
                response={
                    "choices": [{"message": {"content": "3/4"}}],
                    "usage": {"completion_tokens": 10},
                },
                error_text=None,
                elapsed_s=0.1,
            ),
        ]
        summary = probe.summarize(rows, stamp="t", artifact_jsonl=tmp_path / "r.jsonl")
        tl = summary["roles"]["frontdoor"]["think_leak_telemetry"]
        assert tl["frac_think_close_no_open"] == pytest.approx(0.5)
        assert tl["frac_with_marker"] == pytest.approx(0.5)
        assert tl["markers_per_1k"] == pytest.approx(40.0)
