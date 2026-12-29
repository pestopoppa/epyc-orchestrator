"""Offline ProvGauge-style audit for exported reader-visible memory evidence.

The matrix CLI reads a JSON object with `cases` (Case fields), `corpora`
(scope IDs mapped to passages in document order), optional `ingest` (scope
IDs mapped to IngestCost fields), and optional integer `seed`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import NormalDist

SCHEMA = "epyc.memdelta.provgauge.v1"
BASELINES = ("bm25", "doc_order")
ALPHA = 0.05
MARGIN = 0.05
MIN_QUESTIONS = 100
Z = NormalDist().inv_cdf(1 - ALPHA / 2)
K1, B = 1.2, 0.75
WIN = "system beats flat retrieval"
LOSS = "flat retrieval beats the system"
EQUIVALENT = "no measurable advantage"
UNRESOLVED = "difference not resolved"
_WORDS = re.compile(r"\w+")


@dataclass(frozen=True)
class Case:
    question_id: str
    question: str
    references: tuple[str, ...]
    corpus_id: str
    evidence: str
    client_answer: str | None = None
    query_tokens: int = 0


@dataclass(frozen=True)
class IngestCost:
    extraction_tokens: int
    summarization_tokens: int
    reuse_questions: int


@dataclass(frozen=True)
class Judge:
    provider: str
    judge_id: str
    grade: Callable[[str, tuple[str, ...], str], bool]


@dataclass(frozen=True)
class Adapters:
    """Pin reader, prompt, tokenizer and judge versions in the supplied IDs.

    count_tokens counts the complete evidence block without special tokens.
    It must raise on tokenization failure and must never fall back to estimates.
    read receives that block unchanged. The first judge supplies the Lift grades.
    """

    reader_id: str
    tokenizer_id: str
    count_tokens: Callable[[str], int]
    read: Callable[[str, str], str]
    judges: tuple[Judge, ...]


class BM25:
    """Rank within one corpus scope. Index ties preserve corpus order."""

    def __init__(self, passages: Sequence[str]):
        self.terms = [Counter(_WORDS.findall(passage.casefold())) for passage in passages]
        self.lengths = [sum(counts.values()) for counts in self.terms]
        average = sum(self.lengths) / max(1, len(passages))
        self.norms = [K1 * (1 - B + B * length / (average or 1)) for length in self.lengths]
        frequencies = Counter(term for counts in self.terms for term in counts)
        self.idf = {
            term: math.log1p((len(passages) - count + 0.5) / (count + 0.5))
            for term, count in frequencies.items()
        }

    def rank(self, question: str) -> list[int]:
        query = sorted(set(_WORDS.findall(question.casefold())))

        def score(index: int) -> float:
            counts = self.terms[index]
            return sum(
                self.idf[term] * (K1 + 1) * counts[term] / (counts[term] + self.norms[index])
                for term in query
                if term in counts
            )

        return sorted(range(len(self.terms)), key=score, reverse=True)


def _token_count(count_tokens: Callable[[str], int], text: str) -> int:
    count = count_tokens(text)
    if type(count) is not int or count < 0:
        raise ValueError("reader tokenizer must return a nonnegative integer")
    return count


def _pack(
    passages: Sequence[str],
    order: Sequence[int],
    budget: int,
    count_tokens: Callable[[str], int],
    *,
    document_order: bool = False,
) -> tuple[str, str]:
    """Pack in rank order, slicing the boundary passage when needed.

    Count both fully rendered blocks because separators and passage order can
    affect the tokenizer. BM25 and doc_order use identical passage slices.
    """
    if budget == 0:
        return "", ""

    selected: list[tuple[int, str]] = []

    def render(index: int, passage: str) -> tuple[str, str]:
        pieces = [*selected, (index, passage)]
        ranked = "\n\n".join(text for _, text in pieces)
        ordered = "\n\n".join(text for _, text in sorted(pieces)) if document_order else ranked
        return ranked, ordered

    for index in order:
        passage = passages[index]
        if not passage:
            continue
        ranked, ordered = render(index, passage)
        counts = (_token_count(count_tokens, ranked), _token_count(count_tokens, ordered))
        if counts == (budget, budget):
            return ranked, ordered
        if max(counts) < budget:
            selected.append((index, passage))
            continue
        # Token counts need not be monotone over text prefixes.
        for stop in range(len(passage) - 1, 0, -1):
            ranked, ordered = render(index, passage[:stop])
            if (
                _token_count(count_tokens, ranked) == budget
                and _token_count(count_tokens, ordered) == budget
            ):
                return ranked, ordered
        break
    raise ValueError(f"cannot pack exactly {budget} reader evidence tokens from this corpus")


def closed_book_regime(grades: Sequence[bool]) -> dict:
    n = len(grades)
    if not n:
        raise ValueError("the closed-book regime requires grades")
    accuracy = sum(grades) / n
    denominator = 1 + Z**2 / n
    center = (accuracy + Z**2 / (2 * n)) / denominator
    radius = Z * math.sqrt(accuracy * (1 - accuracy) / n + Z**2 / (4 * n**2)) / denominator
    low, high = max(0.0, center - radius), min(1.0, center + radius)
    label = "floor" if accuracy < 0.15 else "mid" if accuracy < 0.50 else "ceiling"
    return {
        "n": n,
        "accuracy": accuracy,
        "ci95": [low, high],
        "label": label,
        "uncertain": any(low <= threshold <= high for threshold in (0.15, 0.50)),
    }


def exact_mcnemar(wins: int, losses: int) -> float:
    """Two-sided conditional binomial test on the discordant pairs."""
    n = wins + losses
    tail = term = 1
    for k in range(1, min(wins, losses) + 1):
        term = term * (n - k + 1) // k
        tail += term
    return min(1.0, (2 * tail) / (1 << n))


def paired_score_ci(wins: int, losses: int, n: int) -> tuple[float, float]:
    """Invert the paired score test (Tango) for the difference in proportions."""
    delta = (wins - losses) / n
    concordant = n - wins - losses

    def accepted(null: float) -> bool:
        # Maximize the trinomial likelihood under delta=null over total discordance.
        left, right = abs(null), 1.0
        for _ in range(48):
            q = (left + right) / 2
            if q in (left, right):
                break
            derivative = wins / (q + null) + losses / (q - null) - concordant / (1 - q)
            if derivative > 0:
                left = q
            else:
                right = q
        q = (left + right) / 2
        return n * (delta - null) ** 2 <= Z**2 * max(0.0, q - null**2)

    def limit(outside: float) -> float:
        inside = delta
        for _ in range(48):
            midpoint = (inside + outside) / 2
            if accepted(midpoint):
                inside = midpoint
            else:
                outside = midpoint
        return inside

    return limit(-1.0), limit(1.0)


def holm(p_values: Sequence[float]) -> list[float]:
    adjusted = [0.0] * len(p_values)
    largest = 0.0
    for rank, index in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        largest = max(largest, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = largest
    return adjusted


def lift_decisions(
    client: Sequence[bool], tiers: Mapping[str, Mapping[str, Sequence[bool]]]
) -> dict:
    """Adjust across tiers. Random and closed-book are diagnostic controls."""
    comparisons = []
    results = {}
    n = len(client)
    if not n:
        raise ValueError("Lift requires paired grades")
    for tier, grades in tiers.items():
        results[tier] = {"n": n, "comparisons": {}}
        for baseline in BASELINES:
            paired = Counter(zip(client, grades[baseline], strict=True))
            wins, losses = paired[True, False], paired[False, True]
            row = {
                "client_only_correct": wins,
                "baseline_only_correct": losses,
                "delta": (wins - losses) / n,
                "ci95": list(paired_score_ci(wins, losses, n)),
                "mcnemar_p": exact_mcnemar(wins, losses),
            }
            results[tier]["comparisons"][baseline] = row
            comparisons.append(row)

    for row, adjusted in zip(
        comparisons, holm([row["mcnemar_p"] for row in comparisons]), strict=True
    ):
        row["holm_p"] = adjusted

    for result in results.values():
        rows = result["comparisons"].values()
        verdict = UNRESOLVED
        if n >= MIN_QUESTIONS:
            if any(row["holm_p"] <= ALPHA and row["delta"] < 0 for row in rows):
                verdict = LOSS
            elif all(row["holm_p"] <= ALPHA and row["delta"] > 0 for row in rows):
                verdict = WIN
            elif all(row["ci95"][1] < MARGIN for row in rows):
                verdict = EQUIVALENT
        result["verdict"] = verdict
    return results


def grader_audit(arms: Mapping[str, Sequence[Mapping[str, bool]]], judges: Sequence[str]) -> dict:
    """Compare judge labels on the same saved answers, with signed skew (A minus B)."""
    by_arm = {}
    pooled = [grade for grades in arms.values() for grade in grades]
    for arm, grades in arms.items():
        by_arm[arm] = {
            "n": len(grades),
            "panel_disagreements": sum(len(set(row.values())) > 1 for row in grades),
            "accuracy": {
                judge: sum(row[judge] for row in grades) / len(grades) for judge in judges
            },
            "pairs": [],
        }

    pairs = []
    for judge_a, judge_b in combinations(judges, 2):
        names = {"judge_a": judge_a, "judge_b": judge_b}
        counts = Counter((row[judge_a], row[judge_b]) for row in pooled)
        n = len(pooled)
        a_only, b_only = counts[True, False], counts[False, True]
        a_yes, b_yes = counts[True, True] + a_only, counts[True, True] + b_only
        # Use integer agreement numerators to detect a degenerate kappa exactly.
        chance = a_yes * b_yes + (n - a_yes) * (n - b_yes)
        kappa = ((n - a_only - b_only) * n - chance) / (n * n - chance) if chance != n * n else None
        pairs.append({**names, "n": n, "kappa": kappa})

        for arm, grades in arms.items():
            a_only = sum(row[judge_a] and not row[judge_b] for row in grades)
            b_only = sum(row[judge_b] and not row[judge_a] for row in grades)
            by_arm[arm]["pairs"].append(
                {
                    **names,
                    "disagreements": a_only + b_only,
                    "a_only_correct": a_only,
                    "b_only_correct": b_only,
                    "skew": (a_only - b_only) / len(grades),
                }
            )
    return {"pairs": pairs, "arms": by_arm}


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_inputs(
    cases: Sequence[Case],
    corpora: Mapping[str, Sequence[str]],
    adapters: Adapters,
    ingest: Mapping[str, IngestCost] | None,
) -> None:
    ids = {case.question_id for case in cases}
    if not ids or "" in ids or len(ids) != len(cases):
        raise ValueError("audit requires nonempty, unique question IDs")
    scopes = Counter(case.corpus_id for case in cases)
    if scopes.keys() - corpora.keys():
        raise ValueError("each question requires its own declared corpus scope")
    if any(
        isinstance(corpus, str) or any(not isinstance(p, str) for p in corpus)
        for corpus in corpora.values()
    ):
        raise ValueError("corpora must contain ordered sequences of passages")
    if (
        not adapters.reader_id
        or not adapters.tokenizer_id
        or _token_count(adapters.count_tokens, "") != 0
    ):
        raise ValueError(
            "pin the reader and tokenizer IDs and require zero tokens for empty evidence"
        )
    if len(adapters.judges) < 2 or len({judge.judge_id for judge in adapters.judges}) != len(
        adapters.judges
    ):
        raise ValueError("provide at least two judges with distinct IDs")
    if any(not judge.provider or not judge.judge_id for judge in adapters.judges):
        raise ValueError("each judge needs a provider and a pinned ID")
    for case in cases:
        if not case.question or not case.references or not all(case.references):
            raise ValueError("each case requires a question and reference answers")
        if type(case.query_tokens) is not int or case.query_tokens < 0:
            raise ValueError("query_tokens must be a nonnegative integer")
    if ingest is not None:
        if ingest.keys() != scopes.keys():
            raise ValueError("ingest attribution must cover exactly the evaluated corpus scopes")
        for scope, cost in ingest.items():
            if any(type(value) is not int or value < 0 for value in asdict(cost).values()):
                raise ValueError("ingest costs and reuse must be nonnegative integers")
            if cost.reuse_questions < scopes[scope]:
                raise ValueError("ingest reuse must cover all evaluated questions in its scope")


def run_audit(
    cases: Sequence[Case],
    corpora: Mapping[str, Sequence[str]],
    *,
    adapters: Adapters,
    ingest: Mapping[str, IngestCost] | None = None,
    seed: int = 0,
) -> dict:
    """Audit frozen exports without consulting memory stores.

    Ingest costs are measured model input plus output tokens. Allocate remainder
    tokens to the first questions in sorted ID order within each reuse cohort.
    The total tier gives every comparator the evidence, query and attributed
    ingest tokens while leaving the client's evidence unchanged.
    """
    _validate_inputs(cases, corpora, adapters, ingest)
    judges = [judge.judge_id for judge in adapters.judges]
    settings = {
        "seed": seed,
        "reader_id": adapters.reader_id,
        "tokenizer_id": adapters.tokenizer_id,
        "judges": [{"provider": judge.provider, "id": judge.judge_id} for judge in adapters.judges],
        "primary_judge": judges[0],
        "alpha": ALPHA,
        "margin": MARGIN,
        "min_questions": MIN_QUESTIONS,
        "bm25": {"k1": K1, "b": B},
    }
    inputs = {
        "cases": [asdict(case) for case in cases],
        "corpora": corpora,
        "ingest": None
        if ingest is None
        else {scope: asdict(cost) for scope, cost in ingest.items()},
        "settings": settings,
    }
    input_hashes = {label: _sha(_json_bytes(value)) for label, value in inputs.items()}
    offsets: Counter[str] = Counter()
    indexes = {scope: BM25(passages) for scope, passages in corpora.items()}
    rows = []
    grades_by_arm: dict[str, list[dict[str, bool]]] = {}
    tier_names = ("evidence",) if ingest is None else ("evidence", "total_amortized")
    if type(seed) is not int:
        raise ValueError("the audit seed must be an integer")

    for case in sorted(cases, key=lambda item: item.question_id):
        passages = corpora[case.corpus_id]
        budget = _token_count(adapters.count_tokens, case.evidence)
        ingest_tokens = None
        if ingest is not None:
            cost = ingest[case.corpus_id]
            quotient, remainder = divmod(
                cost.extraction_tokens + cost.summarization_tokens, cost.reuse_questions
            )
            ingest_tokens = quotient + int(offsets[case.corpus_id] < remainder)
            offsets[case.corpus_id] += 1
        ranked = indexes[case.corpus_id].rank(case.question)
        shuffled = list(range(len(passages)))
        Random(f"{seed}:{case.question_id}").shuffle(shuffled)
        results = {}

        def record(arm: str, context: str, tokens: int, answer: str | None = None) -> None:
            if answer is None:
                answer = adapters.read(case.question, context)
            if not isinstance(answer, str):
                raise ValueError(f"{case.question_id}/{arm}: reader returned no text")
            grades = {
                judge.judge_id: judge.grade(case.question, tuple(case.references), answer)
                for judge in adapters.judges
            }
            if any(type(grade) is not bool for grade in grades.values()):
                raise ValueError(f"{case.question_id}/{arm}: judges must return binary grades")
            grades_by_arm.setdefault(arm, []).append(grades)
            results[arm] = {
                "evidence_tokens": tokens,
                "evidence_sha256": _sha(context.encode()),
                "answer": answer,
                "grades": grades,
            }

        record("client", case.evidence, budget, case.client_answer)
        record("closed_book", "", 0)
        budgets = {"evidence": budget}
        if ingest_tokens is not None:
            budgets["total_amortized"] = budget + case.query_tokens + ingest_tokens
        for tier, tier_budget in budgets.items():
            if tier == "total_amortized" and tier_budget == budget:
                for name in (*BASELINES, "random"):
                    arm = f"{tier}/{name}"
                    results[arm] = results[f"evidence/{name}"]
                    grades_by_arm.setdefault(arm, []).append(results[arm]["grades"])
                continue
            try:
                bm25, doc_order = _pack(
                    passages, ranked, tier_budget, adapters.count_tokens, document_order=True
                )
                random, _ = _pack(passages, shuffled, tier_budget, adapters.count_tokens)
            except ValueError as exc:
                raise ValueError(f"{case.question_id}/{tier}: {exc}") from exc
            for name, context in (("bm25", bm25), ("doc_order", doc_order), ("random", random)):
                record(f"{tier}/{name}", context, tier_budget)

        rows.append(
            {
                "question_id": case.question_id,
                "query_tokens": case.query_tokens,
                "amortized_ingest_tokens": ingest_tokens,
                "arms": results,
            }
        )

    primary = {arm: [grade[judges[0]] for grade in grades] for arm, grades in grades_by_arm.items()}
    tier_grades = {
        tier: {name: primary[f"{tier}/{name}"] for name in BASELINES} for tier in tier_names
    }
    panel = grader_audit(grades_by_arm, judges)
    panel["multiple_providers"] = len({judge.provider for judge in adapters.judges}) > 1
    return {
        "schema": SCHEMA,
        "n": len(cases),
        "settings": settings,
        "input_sha256": input_hashes,
        "closed_book": closed_book_regime(primary["closed_book"]),
        "lift": lift_decisions(primary["client"], tier_grades),
        "grader_audit": panel,
        "accounting": {
            "ingest": inputs["ingest"],
            "charged_ingest_tokens": None
            if ingest is None
            else sum(row["amortized_ingest_tokens"] for row in rows),
            "query_tokens": sum(case.query_tokens for case in cases),
            "evidence_tokens_by_arm": {
                arm: sum(row["arms"][arm]["evidence_tokens"] for row in rows) for arm in primary
            },
        },
        "rows": rows,
    }


def audit_export(path: Path, adapters: Adapters) -> dict:
    data = path.read_bytes()
    export = json.loads(data)
    ingest = export.get("ingest")
    report = run_audit(
        [Case(**case) for case in export["cases"]],
        export["corpora"],
        adapters=adapters,
        ingest=None
        if ingest is None
        else {key: IngestCost(**cost) for key, cost in ingest.items()},
        seed=export.get("seed", 0),
    )
    report["input_sha256"]["export_file"] = _sha(data)
    return report


def write_reports(report: dict, json_path: Path) -> dict[str, str]:
    """Emit canonical JSON, Markdown summary and a sha256sum-compatible manifest."""
    if json_path.suffix != ".json":
        raise ValueError("audit output must have a .json suffix")
    json_bytes = _json_bytes(report)
    md_path = json_path.with_suffix(".md")
    regime = report["closed_book"]
    low, high = regime["ci95"]
    certainty = " (uncertain)" if regime["uncertain"] else ""
    lines = [
        "# Memory evaluation audit",
        "",
        f"{report['n']} paired questions.",
        f"Closed book **{regime['label']}**{certainty}, {regime['accuracy']:.1%} "
        f"(95% Wilson CI {low:.1%} to {high:.1%}).",
        "",
        "## Lift",
        "",
        "| Tier | Verdict |",
        "| --- | --- |",
        *(f"| {tier} | {result['verdict']} |" for tier, result in report["lift"].items()),
        "",
        "| Tier | Comparator | Client lift | Paired 95% CI | McNemar p | Holm p |",
        "| --- | --- | ---: | --- | ---: | ---: |",
    ]
    for tier, result in report["lift"].items():
        for baseline, row in result["comparisons"].items():
            low, high = row["ci95"]
            lines.append(
                f"| {tier} | {baseline} | {row['delta']:+.1%} | {low:+.1%} to {high:+.1%} | "
                f"{row['mcnemar_p']:.3g} | {row['holm_p']:.3g} |"
            )
    lines.extend(
        [
            "",
            "## Token accounting",
            "",
            f"Charged ingest tokens · {report['accounting']['charged_ingest_tokens']}",
            f"Query tokens · {report['accounting']['query_tokens']}",
            "",
            "| Arm | Evidence tokens |",
            "| --- | ---: |",
            *(
                f"| {arm} | {tokens} |"
                for arm, tokens in report["accounting"]["evidence_tokens_by_arm"].items()
            ),
            "",
            "## Grader audit",
            "",
            "| Judge A | Judge B | Cohen's kappa |",
            "| --- | --- | ---: |",
        ]
    )
    for pair in report["grader_audit"]["pairs"]:
        kappa = "undefined" if pair["kappa"] is None else f"{pair['kappa']:.3f}"
        lines.append(f"| {pair['judge_a']} | {pair['judge_b']} | {kappa} |")
    lines.extend(
        [
            "",
            "| Arm | Judge A | Judge B | Disagreements | A only | B only | Skew (A − B) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for arm, stats in report["grader_audit"]["arms"].items():
        for pair in stats["pairs"]:
            lines.append(
                f"| {arm} | {pair['judge_a']} | {pair['judge_b']} | {pair['disagreements']} | "
                f"{pair['a_only_correct']} | {pair['b_only_correct']} | {pair['skew']:+.1%} |"
            )
    lines.extend(["", "## Input SHA-256", ""])
    lines.extend(f"- {label} `{digest}`" for label, digest in report["input_sha256"].items())
    lines.extend(["", f"JSON SHA-256 `{_sha(json_bytes)}`", ""])
    md_bytes = "\n".join(lines).encode()
    checksums = {json_path.name: _sha(json_bytes), md_path.name: _sha(md_bytes)}
    json_path.write_bytes(json_bytes)
    md_path.write_bytes(md_bytes)
    json_path.with_suffix(".sha256").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in checksums.items()), encoding="utf-8"
    )
    return checksums
