"""Offline calibration and end-to-end checks for the MemDelta ProvGauge audit."""

import hashlib
import json
import re
from dataclasses import asdict, replace

import pytest

from scripts.autopilot import memdelta_controlled_matrix as matrix
from scripts.autopilot import memdelta_provgauge as audit


def word_tokens(text):
    return len(text.split())


def local_reader(question, evidence):
    first = evidence.split("\n\n", 1)[0].split()
    if question.startswith("Known") and not first:
        return "gold"
    return first[1] if len(first) > 1 else "unknown"


def exact_judge(question, references, answer):
    return answer in references


def phrase_judge(question, references, answer):
    return bool(set(references).intersection(answer.split()))


ADAPTERS = audit.Adapters(
    "local-fixture-reader/v1",
    "local-word-tokenizer/v1",
    word_tokens,
    local_reader,
    (
        audit.Judge("local-exact", "exact/v1", exact_judge),
        audit.Judge("local-phrase", "phrase/v1", phrase_judge),
    ),
)


# Paired synthetic analogues of the paper's 120-question calibration grid
# (paper/main.tex, Table 1 at ProvSight/ProvGauge@5fb7ffa3). Counts are chosen
# from the reported rounded accuracies. Pair identities and yields are synthetic.
CALIBRATION = (
    ("pmc-sonnet", "oracle", 119, 85, 86, 0, audit.WIN),
    ("pmc-sonnet", "distractor", 0, 71, 71, 0, audit.LOSS),
    ("pmc-sonnet", "bm25", 98, 96, 96, 0, audit.UNRESOLVED),
    ("pmc-sol", "oracle", 120, 91, 91, 0, audit.WIN),
    ("pmc-sol", "distractor", 1, 76, 78, 0, audit.LOSS),
    ("pmc-sol", "bm25", 100, 100, 100, 0, audit.EQUIVALENT),
    ("locomo-sonnet", "oracle", 101, 32, 31, 0, audit.WIN),
    ("locomo-sonnet", "distractor", 0, 41, 43, 0, audit.LOSS),
    ("locomo-sonnet", "bm25", 60, 58, 60, 0, audit.UNRESOLVED),
    ("locomo-sol", "oracle", 107, 50, 49, 0, audit.WIN),
    ("locomo-sol", "distractor", 0, 44, 44, 0, audit.LOSS),
    ("locomo-sol", "bm25", 62, 61, 61, 1, audit.UNRESOLVED),
)


def calibration_case(client_type, client_hits, bm25_hits, doc_hits, swaps, prefix):
    def token(correct):
        return "gold" if correct else "invalid"

    corpora = {}
    cases = []
    for i in range(120):
        scope = f"{prefix}-{i:03}"
        first = f"aside {token(i < doc_hits)}"
        second = f"needle {token(i < bm25_hits)}"
        corpora[scope] = [first, second]
        correct = swaps <= i < client_hits + swaps
        if client_type == "bm25":
            evidence = f"{second}\n\n{first}"
            saved = token(correct)
        else:
            evidence = f"memo {token(correct)}\n\nextra xx"
            saved = None
        cases.append(audit.Case(scope, "needle", ("gold",), scope, evidence, saved))
    return cases, corpora


def test_synthetic_calibration_verdict_grid(capsys):
    results = []
    wrong_direction = 0
    intended_matches = 0
    for cell, kind, client, bm25, doc_order, swaps, expected in CALIBRATION:
        cases, corpora = calibration_case(kind, client, bm25, doc_order, swaps, cell)
        report = audit.run_audit(cases, corpora, adapters=ADAPTERS)
        verdict = report["lift"]["evidence"]["verdict"]
        intended = {"oracle": audit.WIN, "distractor": audit.LOSS, "bm25": audit.EQUIVALENT}[kind]
        intended_matches += verdict == intended
        wrong_direction += verdict in (audit.WIN, audit.LOSS) and verdict != intended
        results.append((cell, kind, verdict))
        for arm, correct in (
            ("client", client),
            ("evidence/bm25", bm25),
            ("evidence/doc_order", doc_order),
        ):
            assert report["grader_audit"]["arms"][arm]["accuracy"]["exact/v1"] == correct / 120

    expected_grid = [(cell, kind, expected) for cell, kind, *_, expected in CALIBRATION]
    matches = sum(
        actual == expected for actual, expected in zip(results, expected_grid, strict=True)
    )
    with capsys.disabled():
        print(
            f"Calibration: {matches}/12 published verdicts, {intended_matches}/12 intended, {wrong_direction} wrong-direction"
        )
    assert results == expected_grid
    assert intended_matches >= 9
    assert wrong_direction == 0


@pytest.mark.parametrize(
    ("correct", "label", "uncertain"),
    [
        (0, "floor", False),
        (14, "floor", True),
        (15, "mid", True),
        (30, "mid", False),
        (50, "ceiling", True),
        (100, "ceiling", False),
    ],
)
def test_closed_book_wilson_regimes(correct, label, uncertain):
    report = audit.closed_book_regime([True] * correct + [False] * (100 - correct))
    assert (report["label"], report["uncertain"]) == (label, uncertain)
    if correct == 0:
        assert report["ci95"] == pytest.approx([0.0, 0.0369935])


def test_bm25_relevance_length_normalization_and_document_order():
    passages = ("key with many extra terms", "key", "unrelated", "key")
    assert audit.BM25(passages).rank("KEY?") == [1, 3, 0, 2]
    ranked, document = audit._pack(passages, [1, 0, 2, 3], 3, word_tokens, document_order=True)
    assert ranked.startswith("key\n\n")
    assert document.endswith("\n\nkey")
    assert word_tokens(ranked) == word_tokens(document) == 3


def test_exact_budget_uses_final_blocks_and_question_scope():
    seen = []

    def punctuation_tokens(text):
        return len(re.findall(r"\w+|[^\w\s]", text))

    def reader(question, evidence):
        seen.append((question, evidence))
        return local_reader(question, evidence)

    adapters = replace(ADAPTERS, count_tokens=punctuation_tokens, read=reader)
    cases = [
        audit.Case("a", "needle", ("gold",), "one", "gold!!!!"),
        audit.Case("b", "needle", ("gold",), "two", "x?"),
        audit.Case("c", "needle", ("gold",), "two", ""),
    ]
    corpora = {"one": ["aside gold", "needle one gold!"], "two": ["needle second", "aside two"]}
    report = audit.run_audit(cases, corpora, adapters=adapters, seed=7)
    for row, budget in zip(report["rows"], [5, 2, 0], strict=True):
        assert [
            result["evidence_tokens"]
            for name, result in row["arms"].items()
            if name != "closed_book"
        ] == [budget] * 4
    for offset, budget in ((0, 5), (5, 2), (10, 0)):
        blocks = [evidence for _, evidence in seen[offset : offset + 5]]
        assert [punctuation_tokens(block) for block in blocks] == [
            budget,
            0,
            budget,
            budget,
            budget,
        ]
    assert all("second" not in evidence for _, evidence in seen[:5])
    assert all("gold" not in evidence for _, evidence in seen[5:])

    # The final document-order block has a different tokenizer boundary.
    def order_sensitive(text):
        return word_tokens(text) + int(text.startswith("a") and "\n\n" in text)

    with pytest.raises(ValueError, match="exactly 3"):
        audit._pack(("aside", "needle end"), [1, 0], 3, order_sensitive, document_order=True)
    with pytest.raises(ValueError, match="a/evidence.*exactly 5"):
        audit.run_audit(cases, {"one": ["short"], "two": corpora["two"]}, adapters=adapters)


def test_ingest_cost_penalty_can_reverse_lift_and_charges_remainder():
    # The client solves 80 items from two-token memories. Flat retrieval needs
    # a third token to read the key and can then solve every item.
    def reader(question, evidence):
        return "gold" if "gold" in evidence.split() else "unknown"

    cases = [
        audit.Case(
            f"q{i:03}", "needle", ("gold",), "shared", "memo gold" if i < 80 else "memo fail"
        )
        for i in range(100)
    ]
    costs = {
        "shared": audit.IngestCost(
            extraction_tokens=68, summarization_tokens=35, reuse_questions=100
        )
    }
    report = audit.run_audit(
        cases,
        {"shared": ["needle padding gold tail"]},
        adapters=replace(ADAPTERS, read=reader),
        ingest=costs,
    )
    assert report["lift"]["evidence"]["verdict"] == audit.WIN
    assert report["lift"]["total_amortized"]["verdict"] == audit.LOSS
    assert report["accounting"]["charged_ingest_tokens"] == 103
    assert [row["amortized_ingest_tokens"] for row in report["rows"]] == [2] * 3 + [1] * 97
    assert report["accounting"]["evidence_tokens_by_arm"]["client"] == 200
    assert report["accounting"]["evidence_tokens_by_arm"]["total_amortized/bm25"] == 303
    with pytest.raises(ValueError, match="ingest attribution"):
        audit.run_audit(
            cases, {"shared": ["needle padding gold tail"]}, adapters=ADAPTERS, ingest={}
        )

    cases[0] = replace(cases[0], query_tokens=1)
    report = audit.run_audit(
        cases,
        {"shared": ["needle padding gold tail spare"]},
        adapters=replace(ADAPTERS, read=reader),
        ingest=costs,
    )
    assert report["rows"][0]["arms"]["total_amortized/bm25"]["evidence_tokens"] == 5


def test_mcnemar_score_and_holm_family_across_tiers():
    assert audit.exact_mcnemar(0, 0) == 1
    assert audit.exact_mcnemar(9, 1) == audit.exact_mcnemar(1, 9) == 22 / 1024
    assert audit.exact_mcnemar(0, 1000) == 2**-999
    half_width = audit.Z**2 / (120 + audit.Z**2)
    assert audit.paired_score_ci(0, 0, 120) == pytest.approx((-half_width, half_width))
    # The paper's sparse 2-to-0 example must leave a five-point gain open.
    lower, upper = audit.paired_score_ci(2, 0, 120)
    assert lower < 0 < 0.05 < upper
    assert audit.paired_score_ci(0, 2, 120) == pytest.approx((-upper, -lower))
    assert audit.paired_score_ci(120, 0, 120) == pytest.approx(
        ((120 - audit.Z**2) / (120 + audit.Z**2), 1)
    )
    assert audit.holm([0.03, 0.001, 0.02, 0.04]) == pytest.approx([0.06, 0.004, 0.06, 0.06])

    client = [True] * 120
    six_wins = [False] * 6 + client[6:]
    grades = dict.fromkeys(audit.BASELINES, six_wins)
    evidence = audit.lift_decisions(client, {"evidence": grades})["evidence"]
    assert evidence["verdict"] == audit.UNRESOLVED
    assert evidence["comparisons"]["bm25"]["mcnemar_p"] == 0.03125
    assert evidence["comparisons"]["bm25"]["holm_p"] == 0.0625

    seven_wins = [False] * 7 + client[7:]
    grades = dict.fromkeys(audit.BASELINES, seven_wins)
    assert audit.lift_decisions(client, {"evidence": grades})["evidence"]["verdict"] == audit.WIN
    both = audit.lift_decisions(client, {"evidence": grades, "total_amortized": grades})
    assert both["evidence"]["comparisons"]["bm25"]["holm_p"] == 0.0625
    assert both["evidence"]["verdict"] == audit.UNRESOLVED

    one_open = {"bm25": client, "doc_order": [False] * 2 + client[2:], "random": [False] * 120}
    assert (
        audit.lift_decisions(client, {"evidence": one_open})["evidence"]["verdict"]
        == audit.UNRESOLVED
    )
    all_clear = dict.fromkeys(("bm25", "doc_order", "random"), client)
    all_clear["random"] = [False] * 120
    assert (
        audit.lift_decisions(client, {"evidence": all_clear})["evidence"]["verdict"]
        == audit.EQUIVALENT
    )
    short = dict.fromkeys(audit.BASELINES, [False] * 99)
    assert (
        audit.lift_decisions(client[:99], {"evidence": short})["evidence"]["verdict"]
        == audit.UNRESOLVED
    )


def test_grader_kappa_arm_skew_and_degenerate_agreement():
    def grades(pairs):
        return [{"strict": a, "lenient": b} for a, b in pairs]

    report = audit.grader_audit(
        {
            "client": grades([(True, True), (False, True), (False, True), (False, False)]),
            "bm25": grades([(True, True), (True, True), (True, False), (False, False)]),
        },
        ("strict", "lenient"),
    )
    assert report["pairs"][0]["kappa"] == pytest.approx(0.25)
    assert report["arms"]["client"]["panel_disagreements"] == 2
    assert report["arms"]["client"]["pairs"][0]["skew"] == -0.5
    assert report["arms"]["bm25"]["pairs"][0]["skew"] == 0.25
    degenerate = audit.grader_audit({"client": grades([(True, True)])}, ("strict", "lenient"))
    assert degenerate["pairs"][0]["kappa"] is None


def test_duplicate_questions_and_non_exact_adapters_fail_closed():
    case = audit.Case("q", "question", ("gold",), "scope", "x")
    corpora = {"scope": ["x"]}
    with pytest.raises(ValueError, match="unique question IDs"):
        audit.run_audit([case, case], corpora, adapters=ADAPTERS)
    with pytest.raises(ValueError, match="tokenizer must return"):
        audit.run_audit([case], corpora, adapters=replace(ADAPTERS, count_tokens=lambda _: 1.0))
    broken = replace(ADAPTERS.judges[0], grade=lambda *_: None)
    with pytest.raises(ValueError, match="binary grades"):
        audit.run_audit(
            [case], corpora, adapters=replace(ADAPTERS, judges=(broken, ADAPTERS.judges[1]))
        )


def test_cpu_local_judge_100_question_checksummed_reports(tmp_path, capsys):
    cases = [
        audit.Case(
            f"q{i:03}",
            "Known needle" if i < 20 else "needle",
            ("gold",),
            "smoke",
            "memo gold",
            "gold because" if i < 25 else "gold",
        )
        for i in range(100)
    ]
    export = {
        "cases": [asdict(case) for case in cases],
        "corpora": {"smoke": ["needle wrong", "aside gold", "filler end"]},
        "ingest": {"smoke": asdict(audit.IngestCost(60, 40, 100))},
        "seed": 12,
    }
    source = tmp_path / "input.json"
    source.write_text(json.dumps(export), encoding="utf-8")
    output = tmp_path / "audit.json"
    args = [
        "--provgauge-input",
        str(source),
        "--provgauge-adapter",
        f"{__name__}:ADAPTERS",
        "--out",
        str(output),
    ]
    assert matrix.main(args) == 0
    checksums = json.loads(capsys.readouterr().out)
    first = {s: output.with_suffix(s).read_bytes() for s in (".json", ".md", ".sha256")}
    assert matrix.main(args) == 0
    assert json.loads(capsys.readouterr().out) == checksums
    for suffix, data in first.items():
        artifact = output.with_suffix(suffix)
        assert artifact.read_bytes() == data
        if suffix != ".sha256":
            assert hashlib.sha256(data).hexdigest() == checksums[artifact.name]
            assert f"{checksums[artifact.name]}  {artifact.name}" in first[".sha256"].decode()

    report = json.loads(first[".json"])
    assert report["n"] == len(report["rows"]) == 100
    assert report["closed_book"]["label"] == "mid"
    assert report["grader_audit"]["multiple_providers"] is True
    assert report["grader_audit"]["arms"]["client"]["pairs"][0]["skew"] == -0.25
    inputs = {**export, "settings": report["settings"]}
    del inputs["seed"]
    assert report["input_sha256"]["export_file"] == hashlib.sha256(source.read_bytes()).hexdigest()
    for field in inputs:
        checksum = report["input_sha256"][field]
        canonical = json.dumps(inputs[field], indent=2, sort_keys=True, allow_nan=False) + "\n"
        assert hashlib.sha256(canonical.encode()).hexdigest() == checksum
    assert all(checksum in first[".md"].decode() for checksum in report["input_sha256"].values())
    with capsys.disabled():
        print(
            "Smoke SHA-256",
            json.dumps({"outputs": checksums, "inputs": report["input_sha256"]}, sort_keys=True),
        )
