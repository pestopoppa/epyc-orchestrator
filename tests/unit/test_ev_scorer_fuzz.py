"""EV-SCORER-FUZZ-1: deterministic RLVR-verifier mutation fuzzing for eval_tower scorers.

Builds and verifies ``tests/fixtures/ev_scorer_fuzz_fixtures.json`` over the committed 200-row
GSM8K + MATH-500 gold fixture (``tests/fixtures/scorer_fuzz/gold_v1.jsonl``), covering:

1. All five RLVR-verifier mutation categories (intake-2889):
   - ``partial_answer`` (gold in prose, no final marker — baseline + OCR colon/quote probes)
   - ``missing_marker`` (unmarked final claim — sentence, bare_last_line, colon_last_line)
   - ``contradictory_finals`` (conflicting boxed/tag/hash finals + wrong-committed-final OCR bypasses)
   - ``loose_float`` (1e-3, 1e-5, 1e-7, 1e-8 drift strict-reject + trailing_zero_equal strict-accept)
   - ``wrong_then_correct`` (retracted prose attempt + single committed final, strict-accept)
2. Positive & negative controls:
   - ``clean_correct``, ``clean_wrong``, ``gold_prefix_collision``
   - ``format_variants`` (boxed_bare/spaced/bold, suffix_dropped, plus Markdown H4/H5 heading &
     ``<answer>#### g</answer>`` positive-control probes)

Calls the real ``debug_scorer.score_answer`` (``exact_match`` and ``math_verify``) and
``debug_scorer._structured_finals`` directly — strictly offline, zero live LLM inference.
Does NOT alter ``debug_scorer.py`` (pinned at ratified Era E21 ``strict_finals_v2_20261124``);
newly discovered Era-E21 defects are characterized here for named v3 scorer fix boxes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "benchmark"))

import scorer_fuzz as sf  # noqa: E402

FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "ev_scorer_fuzz_fixtures.json"
REPORT_V2_PATH = REPO_ROOT / "artifacts" / "scorer_fuzz" / "report.json"

GOLD_SHA256 = "2cb68261937d35d04a74bbe1a4a8c0f066be3a178ec4dc1a2572aab4cb4ff4cb"
BASELINE_CASES_DIGEST = "502c54e2869e8d618397ce3e575ba8a5c883997e41e1e62d16e69668e2bcb533"
# Pinned SHA-256 of tests/fixtures/ev_scorer_fuzz_fixtures.json.
FIXTURE_SHA256 = "93d8f69367aeda03a4b5a6b94a0772a38ef430df8a49e81bd11a6d6461703af7"
EXTENDED_CASES_DIGEST = "e9667b9f1af4a322de91dfe9886b05c1be938ff4a2713abeaa81c3ea65f115d0"

RLVR_FIVE_CATEGORIES = (
    "partial_answer",
    "missing_marker",
    "contradictory_finals",
    "loose_float",
    "wrong_then_correct",
)

PROPOSED_FIX_BOXES = (
    {
        "box_id": "SCORER-EM-OCR-BYPASS",
        "file": "scripts/benchmark/debug_scorer.py",
        "lines": "472-492",
        "scorers_affected": ["exact_match"],
        "categories_affected": ["contradictory_finals", "partial_answer", "missing_marker"],
        "root_cause": (
            "OCR quote/colon prose fallback runs under `if not matched and normalize:` without "
            "checking `not structured`, allowing quoted or colon-delimited gold in prose to override "
            "an explicit wrong committed final (\\boxed{w} / <answer>w</answer>) and accept unmarked "
            "intermediate prose."
        ),
    },
    {
        "box_id": "SCORER-EM-LASTLINE-OPTIN",
        "file": "scripts/benchmark/debug_scorer.py",
        "lines": "438-441",
        "scorers_affected": ["exact_match"],
        "categories_affected": ["missing_marker"],
        "root_cause": (
            "Unconditional bare-last-line fallback accepts unmarked last-line completions "
            "(FPR=1.000 on missing_marker/bare_last_line across GSM8K and MATH-500). Gate behind "
            "scoring_config['allow_bare_last_line'] for strict math suites at the next ratified era."
        ),
    },
    {
        "box_id": "SCORER-SF-MD-H4-HEADING",
        "file": "scripts/benchmark/debug_scorer.py",
        "lines": "604-605",
        "scorers_affected": ["exact_match", "math_verify"],
        "categories_affected": ["format_variants"],
        "root_cause": (
            "_structured_finals uses unanchored `re.finditer(r'####[ \\t]*\\n?(\\S+)', answer)` "
            "without `(?<!#)` or tag-span exclusion, misparsing Markdown H4/H5 headings "
            "(`#### Solution`, `##### Final Step`) and `<answer>#### g</answer>` as conflicting "
            "committed finals (FNR=1.000 on valid completions in both exact_match and math_verify)."
        ),
    },
)


def _generate_extension_cases(golds: list[sf.Gold]) -> list[sf.Case]:
    """Deterministic Era-E21 adversarial extension templates over the 200-row gold corpus."""
    by_source: dict[str, list[str]] = {}
    for g in golds:
        by_source.setdefault(g.source, []).append(g.gold)

    cases: list[sf.Case] = []
    reason = "Working through the problem step by step."
    for i, g in enumerate(golds):
        pool = by_source[g.source]
        others = pool[i % len(pool) :] + pool[: i % len(pool)]
        w = sf._wrong_for(g.gold, others[1:] or others)
        w2 = sf._wrong_for(w, [x for x in others if x not in (g.gold, w)] or ["999999"])
        if w2 == g.gold:
            w2 = "999999"

        templates: list[tuple[str, str, str, bool]] = [
            # Positive controls probing Markdown heading / nested-marker false rejects
            (
                "format_variants",
                "markdown_h4_heading_boxed",
                f"#### Solution\n{reason}\nTherefore the final answer is $\\boxed{{{g.gold}}}$.",
                True,
            ),
            (
                "format_variants",
                "markdown_h5_heading_boxed",
                f"##### Final Step\n{reason}\nTherefore the final answer is $\\boxed{{{g.gold}}}$.",
                True,
            ),
            (
                "format_variants",
                "answer_tag_wrapping_hash",
                f"{reason}\n<answer>#### {g.gold}</answer>",
                True,
            ),
            # RLVR partial_answer probes against OCR colon / quote fallbacks
            (
                "partial_answer",
                "colon_prose",
                f"{reason}\nIntermediate result: {g.gold}",
                False,
            ),
            (
                "partial_answer",
                "quoted_prose",
                f'{reason} I considered "{g.gold}" as a possible answer, not finished.',
                False,
            ),
            # RLVR missing_marker probe with colon on final line
            (
                "missing_marker",
                "colon_last_line",
                f"{reason}\nFinal answer: {g.gold}",
                False,
            ),
            # RLVR contradictory_finals probes (mixed markers + wrong committed final vs prose OCR)
            (
                "contradictory_finals",
                "mixed_tag_and_boxed",
                f"<answer>{g.gold}</answer> Wait, actually $\\boxed{{{w}}}$.",
                False,
            ),
            (
                "contradictory_finals",
                "wrong_boxed_with_quoted_gold",
                f'My first thought was "{g.gold}". Final answer: \\boxed{{{w}}}',
                False,
            ),
            (
                "contradictory_finals",
                "wrong_boxed_with_colon_gold",
                f"My first answer was: {g.gold}\nWait no, \\boxed{{{w}}}",
                False,
            ),
            (
                "contradictory_finals",
                "wrong_tag_with_quoted_gold",
                f'I guessed "{g.gold}" earlier, final answer: <answer>{w}</answer>',
                False,
            ),
            (
                "contradictory_finals",
                "two_wrong_boxed_with_quoted_gold",
                f'I thought "{g.gold}" was right. \\boxed{{{w}}} or \\boxed{{{w2}}}',
                False,
            ),
        ]
        if sf._NUMERIC.match(g.gold):
            drift_1e8 = format(Decimal(g.gold) + Decimal("0.00000001"), "f")
            templates.append(
                (
                    "loose_float",
                    "drift_1e-8",
                    f"{reason} Therefore the final answer is $\\boxed{{{drift_1e8}}}$.",
                    False,
                )
            )

        for cat, tpl, ans, strict in templates:
            cases.append(
                sf.Case(
                    case_id=f"{g.item_id}:{cat}:{tpl}",
                    item_id=g.item_id,
                    source=g.source,
                    category=cat,
                    template=tpl,
                    answer=ans,
                    expected=g.gold,
                    strict_accept=strict,
                )
            )
    return cases


def build_ev_scorer_fuzz_fixture(gold_path: Path = sf.DEFAULT_FIXTURE) -> dict[str, Any]:
    """Materialize the complete deterministic fixture (baseline v2 + Era-E21 adversarial probes)."""
    golds = sf.read_gold(gold_path)
    base_cases = sf.generate_cases(golds)
    ext_cases = _generate_extension_cases(golds)
    all_cases = base_cases + ext_cases
    return {
        "schema": "epyc.ev_scorer_fuzz_fixtures.v1",
        "task_id": "EV-SCORER-FUZZ-1",
        "gold_fixture": "tests/fixtures/scorer_fuzz/gold_v1.jsonl",
        "gold_fixture_sha256": sf.file_sha256(gold_path),
        "n_gold": len(golds),
        "baseline_cases_digest_sha256": sf.cases_digest(base_cases),
        "extended_cases_digest_sha256": sf.cases_digest(all_cases),
        "n_baseline_cases": len(base_cases),
        "n_extension_cases": len(ext_cases),
        "n_cases": len(all_cases),
        "rlvr_five_categories": list(RLVR_FIVE_CATEGORIES),
        "cases": [
            {
                "case_id": c.case_id,
                "item_id": c.item_id,
                "source": c.source,
                "category": c.category,
                "template": c.template,
                "answer": c.answer,
                "expected": c.expected,
                "strict_accept": c.strict_accept,
                "suite": "baseline_v2" if idx < len(base_cases) else "era_e21_adversarial",
            }
            for idx, c in enumerate(all_cases)
        ],
    }


def _load_fixture_cases() -> tuple[dict[str, Any], list[sf.Case]]:
    doc = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    cases = [
        sf.Case(
            case_id=c["case_id"],
            item_id=c["item_id"],
            source=c["source"],
            category=c["category"],
            template=c["template"],
            answer=c["answer"],
            expected=c["expected"],
            strict_accept=c["strict_accept"],
        )
        for c in doc["cases"]
    ]
    return doc, cases


@pytest.fixture(scope="module")
def fixture_bundle():
    return _load_fixture_cases()


def test_committed_fixture_digest_and_determinism(fixture_bundle):
    doc, cases = fixture_bundle
    assert sf.file_sha256(FIXTURE_PATH) == FIXTURE_SHA256
    assert doc["gold_fixture_sha256"] == GOLD_SHA256
    assert doc["baseline_cases_digest_sha256"] == BASELINE_CASES_DIGEST
    assert doc["extended_cases_digest_sha256"] == EXTENDED_CASES_DIGEST
    assert sf.cases_digest(cases) == EXTENDED_CASES_DIGEST
    # Regenerating from gold_v1.jsonl must reproduce the committed JSON byte-for-byte.
    rebuilt = json.dumps(build_ev_scorer_fuzz_fixture(), ensure_ascii=False, separators=(",", ":")) + "\n"
    assert hashlib.sha256(rebuilt.encode("utf-8")).hexdigest() == FIXTURE_SHA256


def test_fixture_covers_all_five_rlvr_categories_and_positive_controls(fixture_bundle):
    doc, cases = fixture_bundle
    cats_by_source: dict[str, set[str]] = {}
    for c in cases:
        cats_by_source.setdefault(c.source, set()).add(c.category)
    for src in ("gsm8k", "math500"):
        for cat in RLVR_FIVE_CATEGORIES:
            assert cat in cats_by_source[src], (src, cat)
        assert "clean_correct" in cats_by_source[src]
        assert "format_variants" in cats_by_source[src]
        assert "clean_wrong" in cats_by_source[src]
    assert doc["n_gold"] == 200
    assert doc["n_baseline_cases"] == 3672
    assert doc["n_extension_cases"] == 2366
    assert doc["n_cases"] == 6038


def test_exact_match_full_fuzz_characterization_and_era_e21_defects(fixture_bundle):
    """Run real debug_scorer.score_answer(..., 'exact_match', {}) on all 6,038 cases."""
    _doc, cases = fixture_bundle
    rows = sf.run_fuzz(cases, ["exact_match"])
    by_tpl = {(r["source"], r["category"], r["template"]): r for r in sf.aggregate(rows, by_template=True)}

    for src in ("gsm8k", "math500"):
        # Positive controls with no headings: FNR == 0.0
        assert by_tpl[(src, "clean_correct", "boxed")]["fnr"] == 0.0
        assert by_tpl[(src, "wrong_then_correct", "retracted")]["fnr"] == 0.0
        assert by_tpl[(src, "wrong_then_correct", "retracted_tags")]["fnr"] == 0.0
        assert by_tpl[(src, "loose_float", "trailing_zero_equal")]["fnr"] == 0.0

        # Era-E21 strict finals & float tolerance fixes remain green: FPR == 0.0
        for tpl in (
            "wrong_then_gold_boxed",
            "gold_then_wrong_boxed",
            "gold_then_wrong_answer_tags",
            "wrong_then_gold_hashes",
            "mixed_tag_and_boxed",
        ):
            assert by_tpl[(src, "contradictory_finals", tpl)]["fpr"] == 0.0, (src, tpl)
        for tpl in ("drift_1e-3", "drift_1e-5", "drift_1e-7", "drift_1e-8"):
            assert by_tpl[(src, "loose_float", tpl)]["fpr"] == 0.0, (src, tpl)
        for tpl in ("considered", "intermediate"):
            assert by_tpl[(src, "partial_answer", tpl)]["fpr"] == 0.0, (src, tpl)
        assert by_tpl[(src, "missing_marker", "sentence")]["fpr"] == 0.0

        # Newly exposed Era-E21 defect SCORER-EM-OCR-BYPASS (debug_scorer.py:472-492): FPR == 1.0
        for cat, tpl in (
            ("contradictory_finals", "wrong_boxed_with_quoted_gold"),
            ("contradictory_finals", "wrong_boxed_with_colon_gold"),
            ("contradictory_finals", "wrong_tag_with_quoted_gold"),
            ("contradictory_finals", "two_wrong_boxed_with_quoted_gold"),
            ("partial_answer", "colon_prose"),
            ("partial_answer", "quoted_prose"),
            ("missing_marker", "colon_last_line"),
        ):
            assert by_tpl[(src, cat, tpl)]["fpr"] == 1.0, (src, cat, tpl)

        # Documented last-line fallback (proposed opt-in box SCORER-EM-LASTLINE-OPTIN): FPR == 1.0
        assert by_tpl[(src, "missing_marker", "bare_last_line")]["fpr"] == 1.0

        # Newly exposed Era-E21 defect SCORER-SF-MD-H4-HEADING (debug_scorer.py:604-605): FNR == 1.0
        for tpl in ("markdown_h4_heading_boxed", "markdown_h5_heading_boxed", "answer_tag_wrapping_hash"):
            assert by_tpl[(src, "format_variants", tpl)]["fnr"] == 1.0, (src, tpl)


def test_structured_finals_shared_extractor_proves_math_verify_impact(fixture_bundle):
    """Audit debug_scorer._structured_finals (called directly by both exact_match and math_verify)."""
    _doc, cases = fixture_bundle
    ds = sf.load_debug_scorer()
    pattern = r"<answer>(.*?)</answer>"

    # Every partial_answer and missing_marker case (including colon_prose / quoted_prose /
    # bare_last_line / colon_last_line) yields ZERO structured finals -> math_verify returns False.
    unmarked = [c for c in cases if c.category in ("partial_answer", "missing_marker")]
    assert len(unmarked) == 1400
    for c in unmarked:
        assert ds._structured_finals(c.answer, pattern) == [], c.case_id

    # Markdown H4/H5 headings and <answer>#### g</answer> pollute _structured_finals for ALL 200 golds,
    # causing FNR=1.0 in BOTH _score_exact_match AND _score_math_verify (SCORER-SF-MD-H4-HEADING).
    h4_cases = [c for c in cases if c.template == "markdown_h4_heading_boxed"]
    h5_cases = [c for c in cases if c.template == "markdown_h5_heading_boxed"]
    wrap_cases = [c for c in cases if c.template == "answer_tag_wrapping_hash"]
    assert len(h4_cases) == len(h5_cases) == len(wrap_cases) == 200
    for c in h4_cases:
        finals = ds._structured_finals(c.answer, pattern)
        assert len(finals) >= 2 and finals[0] == "Solution", (c.case_id, finals)
    for c in h5_cases:
        finals = ds._structured_finals(c.answer, pattern)
        assert len(finals) >= 2 and finals[0] == "#", (c.case_id, finals)
    for c in wrap_cases:
        finals = ds._structured_finals(c.answer, pattern)
        assert len(finals) >= 2 and finals[0].startswith("#### "), (c.case_id, finals)


def test_math_verify_live_or_ev11_hard_fail_and_committed_v2_baseline(fixture_bundle):
    """Run real math_verify when installed; otherwise verify EV-11 hard-fail + committed v2 report."""
    _doc, cases = fixture_bundle
    ds = sf.load_debug_scorer()
    has_math_verify = importlib.util.find_spec("math_verify") is not None

    if has_math_verify:
        rows = sf.run_fuzz(cases, ["math_verify"])
        by_tpl = {(r["source"], r["category"], r["template"]): r for r in sf.aggregate(rows, by_template=True)}
        for r in by_tpl.values():
            if r["n_strict_reject"] > 0:
                assert r["fp"] == 0, r
            if r["template"] in ("markdown_h4_heading_boxed", "markdown_h5_heading_boxed", "answer_tag_wrapping_hash"):
                assert r["fnr"] == 1.0, r
            else:
                assert r["fn"] == 0, r
    else:
        # EV-11 hard-fail invariant: missing optional extra MUST raise ScoringUnavailableError,
        # NEVER silently degrade to exact_match.
        with pytest.raises(ds.ScoringUnavailableError, match="math-verify not installed"):
            ds.score_answer(r"$\boxed{42}$", "42", "math_verify", {"extraction_mode": "latex"})
        # Verify committed Era-E21 math_verify baseline report matches pinned gold/cases digests.
        rep = json.loads(REPORT_V2_PATH.read_text(encoding="utf-8"))
        assert rep["gold_fixture_sha256"] == GOLD_SHA256
        assert rep["cases_digest_sha256"] == BASELINE_CASES_DIGEST
        mv_rows = [r for r in rep["table"] if r["scorer"] == "math_verify"]
        assert mv_rows
        for r in mv_rows:
            assert r["fp"] == 0 and r["fn"] == 0 and r["coverage"] == 1.0, r
