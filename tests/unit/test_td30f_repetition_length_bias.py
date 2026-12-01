"""TD-30f: runtime repetition guards must not be length-biased on coherent text.

Zero inference. Replays coherent text of growing length through the three
runtime repetition guards and checks genuine loops are still caught:
  * quality_detector.detect_output_quality_issue (20-word trigram unique ratio)
  * pipeline_monitor.anomaly.detect_repetition_loop (trigram unique ratio)
  * llm_primitives.inference._detect_streaming_repetition (3-line block x3)
"""

from __future__ import annotations

import glob
import random
from pathlib import Path

import pytest

from src.classifiers.quality_detector import detect_output_quality_issue
from src.llm_primitives.inference import _detect_streaming_repetition
from src.pipeline_monitor.anomaly import detect_repetition_loop

_RESCORE_DIR = Path(
    "/mnt/raid0/llm/epyc-root/artifacts/gpu-block-27b-20261004/analysis/q38t7-rescore"
)
_LENGTH_BINS = [(0, 200), (200, 1000), (1000, 5000), (5000, 20000), (20000, 10**9)]


def _quality_flags_repetition(text: str) -> bool:
    issue = detect_output_quality_issue(text)
    return bool(issue) and issue.startswith("high_repetition")


GUARDS = {
    "quality_detector": _quality_flags_repetition,
    "anomaly": detect_repetition_loop,
    "streaming": _detect_streaming_repetition,
}


def _coherent_prose(n_words: int, seed: int = 7) -> str:
    """Coherent-ish prose from a large vocabulary with natural function-word reuse."""
    rng = random.Random(seed)
    function_words = "the of and to in is that for it with as on are by this be from or".split()
    content = [f"concept{i}" for i in range(3000)]
    out: list[str] = []
    while len(out) < n_words:
        sent = [
            rng.choice(function_words) if rng.random() < 0.45 else rng.choice(content)
            for _ in range(rng.randint(8, 20))
        ]
        out.append(" ".join(sent) + ".")
        out.extend([])
    return "\n".join(" ".join(out[i : i + 5]) for i in range(0, len(out), 5))


def _coherent_code(n_lines: int) -> str:
    parts = []
    for i in range(n_lines // 4 + 1):
        parts.append(
            f"def handler_{i}(request_{i}, ctx):\n"
            f"    value_{i} = ctx.lookup('key_{i}') + {i}\n"
            f"    if value_{i} > {i * 3}:\n"
            f"        return transform_{i}(value_{i}, request_{i})\n"
        )
    return "\n".join(parts)


def _markdown_with_tables(n_tables: int) -> str:
    parts = []
    for i in range(n_tables):
        parts.append(
            f"## Section {i}\n\nDiscussion of experiment {i} and its outcome.\n\n"
            "| Key | Label | Description | Related Chapters |\n"
            "|-----|-------|-------------|------------------|\n"
            f"| k{i} | label {i} | description of item {i} | ch{i} |\n"
        )
    return "\n".join(parts)


@pytest.mark.parametrize("guard", sorted(GUARDS))
@pytest.mark.parametrize("n_words", [30, 100, 300, 1000, 3000, 10000, 30000])
def test_coherent_prose_never_flagged_at_any_length(guard, n_words):
    assert not GUARDS[guard](_coherent_prose(n_words))


@pytest.mark.parametrize("guard", sorted(GUARDS))
@pytest.mark.parametrize("n_lines", [20, 200, 2000, 8000])
def test_coherent_code_never_flagged_at_any_length(guard, n_lines):
    assert not GUARDS[guard](_coherent_code(n_lines))


@pytest.mark.parametrize("guard", sorted(GUARDS))
@pytest.mark.parametrize("n_tables", [1, 3, 6, 40])
def test_repeated_markdown_table_headers_not_a_loop(guard, n_tables):
    """Regression: the streaming guard flagged 3+ tables sharing a header/separator."""
    assert not GUARDS[guard](_markdown_with_tables(n_tables))


@pytest.mark.parametrize("guard", ["quality_detector", "anomaly"])
@pytest.mark.parametrize("reps", [8, 50, 400])
def test_unique_ratio_guards_catch_word_and_sentence_loops(guard, reps):
    assert GUARDS[guard]("the cat sat on the mat. " * reps)
    assert GUARDS[guard]("foo bar baz " * (reps * 2))
    assert GUARDS[guard](_coherent_prose(300) + " We need to check the config again. " * reps * 3)


@pytest.mark.parametrize("reps", [4, 10, 100])
def test_streaming_guard_catches_paragraph_loop(reps):
    para = (
        "This is a long paragraph line that repeats verbatim in the output.\n"
        "Second line of the repeated paragraph block here too.\n"
        "Third line closes the repeated paragraph block now.\n"
    )
    assert _detect_streaming_repetition(_coherent_prose(500) + "\n" + para * reps)


def test_streaming_guard_still_catches_loop_of_table_rows():
    row = "| same | row | content | repeated forever and ever in a degenerate loop |\n"
    assert _detect_streaming_repetition(row * 30)


def test_replay_summary_fpr_by_length_bin_is_zero():
    fprs = {}
    for lo, hi in _LENGTH_BINS:
        texts = [
            _coherent_prose(n, seed=s)
            for n in (lo + 50, (lo + min(hi, 40000)) // 2)
            for s in range(3)
            if lo <= n < hi
        ]
        assert texts
        for name, guard in GUARDS.items():
            fprs[(name, lo)] = sum(map(guard, texts)) / len(texts)
    assert all(v == 0.0 for v in fprs.values()), fprs


def _corpus_texts() -> list[str]:
    files = sorted(glob.glob("/workspace/handoffs/active/*.md") + glob.glob("/workspace/wiki/*.md"))
    return [Path(f).read_text(errors="ignore") for f in files]


@pytest.mark.skipif(not _RESCORE_DIR.is_dir(), reason="q38t7-rescore corpus not present")
def test_q38t7_rescore_corpora_zero_fpr_by_length_bin():
    texts = _corpus_texts()
    if not texts:
        pytest.skip("rescore source corpora (/workspace handoffs/wiki) not present")
    samples: list[tuple[int, str]] = []
    for t in texts:
        words = t.split()
        for n in (30, 100, 300, 1000, 3000, 10000, 30000):
            if len(words) >= n:
                samples.append((n, t[: len(" ".join(words[:n]))]))
        samples.append((len(words), t))
    for lo, hi in _LENGTH_BINS:
        bin_texts = [t for n, t in samples if lo <= n < hi]
        for name, guard in GUARDS.items():
            flagged = sum(map(guard, bin_texts))
            assert flagged == 0, f"{name} FPR {flagged}/{len(bin_texts)} in words[{lo},{hi})"
