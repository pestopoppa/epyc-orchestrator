#!/usr/bin/env python3
"""Offline memory evaluation. Run from the repository root with python -m."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from itertools import islice
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

PACK2_ARTIFACT = Path(
    "/workspace/repos/epyc-inference-research/data/s4-colab-wave6-pack2-v3/"
    "GATE2-MEMORYAGENTBENCH-V3.json"
)
PARITY_RECEIPT = Path("/mnt/raid0/llm/tmp/mem_pack2_v3_parity_20261228.json")
PACK2_SOURCES = {
    "Conflict_Resolution": ("factconsolidation_sh_6k", "factconsolidation_mh_6k"),
    "Accurate_Retrieval": ("eventqa_65536",),
    "Test_Time_Learning": ("icl_banking77_5900shot_balance", "icl_trec_coarse_6600shot_balance"),
    "Long_Range_Understanding": ("detective_qa", "infbench_sum_eng_shots2"),
}
ARMS = ("baseline", "deltamem")
PAPER_RATIO = 1.31
PAPER_TOLERANCE = 0.20


def _within_paper_tolerance(ratio):
    return abs(ratio / PAPER_RATIO - 1) <= PAPER_TOLERANCE


def memoryagentbench_parity(artifact: Path) -> dict:
    """Verify Pack 2 v3 aggregate arithmetic from its paired source scores."""
    raw = artifact.read_bytes()
    data = json.loads(raw)
    if data["schema"] != "wave6.pack2.gate2.v3":
        raise ValueError("Expected a Pack 2 v3 Gate 2 artifact")
    expected = {f"{split}/{source}" for split, names in PACK2_SOURCES.items() for source in names}
    if set(data["per_source"]) != expected or set(data["per_split"]) != set(PACK2_SOURCES):
        raise ValueError("Expected the seven Pack 2 sources across four splits")

    def check(value, reported):
        if not isclose(value, reported, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("Pack 2 aggregate mismatch")

    def summary(n, scores, degenerate, reported):
        ratio = scores["deltamem"] / scores["baseline"]
        within_tol = _within_paper_tolerance(ratio)
        if n != reported["n_paired"] or within_tol != reported["within_tol"]:
            raise ValueError("Pack 2 pairing count or tolerance mismatch")
        check(ratio, reported["ratio"])
        for arm in ARMS:
            if reported[arm]["n"] != n:
                raise ValueError("Pack 2 arm counts must be strictly paired")
            check(scores[arm], reported[arm]["quality"])
            check(degenerate[arm], reported[arm]["degenerate_rate"])
        return {
            "n_paired": n,
            "quality": scores,
            "degenerate_rate": degenerate,
            "ratio": ratio,
            "within_tol": within_tol,
        }

    sources = {}
    splits = {}
    for split, names in PACK2_SOURCES.items():
        group = []
        for source in names:
            key = f"{split}/{source}"
            reported = data["per_source"][key]
            n = reported["n_paired"]
            scores = {arm: reported[arm]["quality"] for arm in ARMS}
            degenerate = {arm: reported[arm]["degenerate_rate"] for arm in ARMS}
            if (
                type(n) is not int
                or n <= 0
                or scores["baseline"] <= 0
                or any(not 0 <= value <= 1 for value in (*scores.values(), *degenerate.values()))
            ):
                raise ValueError("Invalid Pack 2 source scores")
            sources[key] = summary(n, scores, degenerate, reported)
            group.append(sources[key])

        n = sum(row["n_paired"] for row in group)

        def weighted(field):
            return {
                arm: sum(row[field][arm] * row["n_paired"] for row in group) / n for arm in ARMS
            }

        splits[split] = summary(
            n, weighted("quality"), weighted("degenerate_rate"), data["per_split"][split]
        )

    ratio = mean(row["ratio"] for row in splits.values())
    within_tol = _within_paper_tolerance(ratio)
    check(ratio, data["mean_ratio"])
    check(PAPER_RATIO, data["paper_ratio"])
    if data["splits_paired"] != len(splits) or data["within_20pct_of_paper"] != within_tol:
        raise ValueError("Pack 2 overall parity mismatch")
    return {
        "schema": "memoryagentbench.pack2.v3.parity",
        "artifact_sha256": hashlib.sha256(raw).hexdigest(),
        "parity": True,
        "sources_paired": len(sources),
        "splits_paired": len(splits),
        "n_paired": sum(row["n_paired"] for row in splits.values()),
        "mean_ratio": ratio,
        "paper_ratio": PAPER_RATIO,
        "within_20pct_of_paper": within_tol,
        "per_source": sources,
        "per_split": splits,
    }


def _fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def _recall(ranked: Iterable, gold: set, k: int) -> float | None:
    return _fraction(len(set(islice(ranked, k)) & gold), len(gold))


def consolidation_ab(
    observations: Sequence[tuple[str, str, int]],
    *,
    idle_seconds: float,
    min_idle_seconds: float,
    byte_budget: int = 4096,
    k: int = 3,
) -> dict:
    """Compare raw latest facts against offline consolidation under the same probes.

    Single-observation keys form the long-tail cohort. Each probe must recover
    both the key and its full latest text, so truncation counts as a miss.
    """
    if any(not isfinite(value) or value < 0 for value in (idle_seconds, min_idle_seconds)):
        raise ValueError("Idle durations must be finite and nonnegative")
    if k <= 0 or byte_budget <= 0:
        raise ValueError("k and byte budget must be positive")
    ordered = sorted(observations, key=lambda row: row[2])
    latest = {key: value for key, value, _ in ordered}
    frequency = Counter(key for key, _, _ in ordered)
    gold = set(latest.items())
    outliers = {fact for fact in gold if frequency[fact[0]] == 1}

    def measure(facts, probes):
        scores = []
        for key, value in sorted(probes):
            query = set(re.findall(r"\w+", key.lower()))
            ranked = sorted(
                facts,
                key=lambda fact: -len(query & set(re.findall(r"\w+", fact[0].lower()))),
            )
            scores.append(_recall(ranked, {(key, value)}, k))
        return mean(scores) if scores else None

    def metrics(facts):
        return {
            "recall_at_k": measure(facts, gold),
            "outlier_recall_at_k": measure(facts, outliers),
            "live_facts": len(facts),
        }

    before = metrics(list(latest.items()))
    result = {"k": k, "outlier_probes": len(outliers), "before": before, "after": None}
    if idle_seconds >= min_idle_seconds:
        from orchestration.repl_memory.skill_evolution import EvolutionMonitor

        store = EvolutionMonitor(skill_bank=None).consolidate(
            ordered, byte_budget=byte_budget, force=True
        )
        after = metrics(
            [(entry.key, entry.text) for entry in store.entries if entry.superseded_by is None]
        )
        result["after"] = after
        baseline = before["outlier_recall_at_k"]
        result["outlier_retention"] = (
            _fraction(after["outlier_recall_at_k"], baseline) if baseline else None
        )
    return result


def _normalize(text) -> str:
    return " ".join(re.findall(r"\w+", str(text).casefold())) if text is not None else ""


def _matches(predicted, gold) -> bool:
    answers = gold if isinstance(gold, (list, tuple)) else [gold]
    return bool(_normalize(predicted)) and any(
        _normalize(predicted) == _normalize(answer) for answer in answers
    )


def _abstains(prediction: Mapping) -> bool:
    return prediction.get("abstain") is True or _normalize(prediction.get("hypothesis")) in {
        "i don t know",
        "unknown",
        "insufficient information",
    }


def _date(value: str) -> datetime:
    try:
        date = datetime.fromisoformat(value)
    except ValueError:
        date = datetime.strptime(value, "%Y/%m/%d (%a) %H:%M")
    return date.replace(tzinfo=date.tzinfo or timezone.utc)


def longmemeval_candidate(item: Mapping) -> dict:
    """Build the chronological candidate input for conversational LongMemEval."""
    cutoff = _date(item["question_date"])
    sessions = sorted(
        zip(
            item["haystack_dates"],
            item["haystack_session_ids"],
            item["haystack_sessions"],
            strict=True,
        ),
        key=lambda row: _date(row[0]),
    )
    return {
        "question": item["question"],
        "as_of": item["question_date"],
        "sessions": [
            {
                "id": sid,
                "date": date,
                "turns": [{"role": turn["role"], "content": turn["content"]} for turn in turns],
            }
            for date, sid, turns in sessions
            if _date(date) <= cutoff
        ],
    }


def longmemeval_v2_candidate(
    item: Mapping, haystack: Sequence[str], trajectories: Mapping[str, Sequence[Mapping]]
) -> dict:
    """Adapt local trajectory records and typed text/image context for a V2 backend.

    A haystack contains selected trajectory IDs for one tier. Image items carry
    local path references and are passed through as paths.
    """

    def context_item(entry):
        kind = entry["type"]
        field = {"text": "text", "image": "path"}[kind]
        return {"type": kind, field: entry[field]}

    return {
        "question": item["question"],
        "screenshot": item.get("screenshot"),
        "as_of": item.get("question_date"),
        "trajectories": [
            {
                "id": tid,
                "items": [context_item(entry) for entry in trajectories[tid]],
            }
            for tid in haystack
        ],
    }


def score_longmemeval(
    items: Iterable[Mapping],
    predictions: Mapping[str, Mapping],
    *,
    k: int = 5,
    version: int = 1,
) -> dict:
    """Local normalized-answer accuracy and evidence recall by question type.

    V1 predictions can supply ranked session IDs and (session ID, turn index)
    pairs. The local V2 schema uses ranked trajectory IDs and a gold ID list.
    """
    if version not in (1, 2) or k <= 0:
        raise ValueError("Expected version 1 or 2 and a positive k")
    groups = defaultdict(list)
    for item in items:
        qid = item["question_id"]
        prediction = predictions.get(qid, {})
        split = item["question_type"]
        abstention = qid.endswith("_abs") or split == "abstention"
        correct = (
            _abstains(prediction)
            if abstention
            else _matches(prediction.get("hypothesis"), item["answer"])
            and not _abstains(prediction)
        )
        unit_recall = turn_recall = None
        if not abstention:
            if version == 1:
                gold_units = set(item["answer_session_ids"])
                gold_turns = {
                    (sid, index)
                    for sid, turns in zip(
                        item["haystack_session_ids"], item["haystack_sessions"], strict=True
                    )
                    for index, turn in enumerate(turns)
                    if turn.get("has_answer") is True
                }
                turn_recall = _recall(
                    map(tuple, prediction.get("retrieved_turn_ids", ())), gold_turns, k
                )
                ranked = prediction.get("retrieved_session_ids", ())
            else:
                gold_units = set(item.get("answer_trajectory_ids", ()))
                ranked = prediction.get("retrieved_trajectory_ids", ())
            unit_recall = _recall(ranked, gold_units, k)
        groups["abstention" if abstention else split].append(
            (
                correct,
                not bool(_normalize(prediction.get("hypothesis")) or _abstains(prediction)),
                unit_recall,
                turn_recall,
            )
        )

    def summarize(rows):
        correct, missing, unit, turn = zip(*rows)
        unit, turn = [x for x in unit if x is not None], [x for x in turn if x is not None]
        return {
            "n": len(rows),
            "accuracy": mean(correct),
            "missing": sum(missing),
            "session_recall_at_k" if version == 1 else "trajectory_recall_at_k": mean(unit)
            if unit
            else None,
            "turn_recall_at_k": mean(turn) if turn else None,
        }

    return {"k": k, "by_split": {split: summarize(rows) for split, rows in groups.items()}}


def halumem_candidate(user: Mapping) -> list[dict]:
    """Expose chronological dialogue and candidate-facing questions only."""
    return [
        {
            "dialogue": [
                {key: turn[key] for key in ("role", "content", "timestamp") if key in turn}
                for turn in session["dialogue"]
            ],
            "questions": [item["question"] for item in session["questions"]],
        }
        for session in sorted(user["sessions"], key=lambda item: _date(item["start_time"]))
    ]


def _memory_text(entries: Iterable) -> set[str]:
    return {
        value
        for entry in entries
        if (value := _normalize(entry["memory_content"] if isinstance(entry, Mapping) else entry))
    }


def _outcomes(counts: Counter, options: Sequence[str]) -> dict:
    n = sum(counts.values())
    return {"n": n, **{option: _fraction(counts[option], n) for option in options}}


def score_halumem(users: Iterable[Mapping]) -> dict:
    """Score local HaluMem records enriched with candidate operation outputs.

    Extraction matches normalized memory text. Update checks the gold replacement
    and stale originals in memories_from_system. QA matches system_response
    against normalized reference answers. All intended updates are counted.
    """
    totals = Counter()
    updates = Counter()
    qa = Counter()
    qa_types = defaultdict(Counter)
    labels = ("correct", "hallucination", "omission")
    for user in users:
        for session in user["sessions"]:
            points = session["memory_points"]
            extracted = _memory_text(session.get("extracted_memories") or ())
            target = {}
            for point in points:
                if point["memory_source"] == "primary":
                    key = _normalize(point["memory_content"])
                    target[key] = max(target.get(key, 0), point.get("importance", 1))
            legitimate = _memory_text(
                point for point in points if point["memory_source"] in {"primary", "secondary"}
            )
            distractors = (
                _memory_text(point for point in points if point["memory_source"] == "interference")
                - legitimate
            )
            hits = extracted & target.keys()
            totals.update(
                {
                    "target": len(target),
                    "target_hits": len(hits),
                    "weight": sum(target.values()),
                    "weighted_hits": sum(target[hit] for hit in hits),
                    "extracted": len(extracted),
                    "accurate": len(extracted & legitimate),
                    "distractors": len(distractors),
                    "resisted": len(distractors - extracted),
                    "missing_extraction_sessions": int("extracted_memories" not in session),
                }
            )

            for point in points:
                if point.get("is_update") not in (True, "True"):
                    continue
                retrieved = _memory_text(point.get("memories_from_system") or ())
                new = _normalize(point["memory_content"])
                originals = _memory_text(point.get("original_memories") or ()) - {new}
                if not retrieved:
                    updates["omission"] += 1
                elif new in retrieved and not originals & retrieved:
                    updates["correct"] += 1
                else:
                    updates["hallucination"] += 1

            for question in session["questions"]:
                response = question.get("system_response")
                if _matches(response, question["answer"]):
                    outcome = "correct"
                elif not _normalize(response) or _abstains({"hypothesis": response}):
                    outcome = "omission"
                else:
                    outcome = "hallucination"
                qa[outcome] += 1
                qa_types[question["question_type"]][outcome] += 1

    recall = _fraction(totals["target_hits"], totals["target"])
    precision = _fraction(totals["target_hits"], totals["extracted"])
    f1 = None
    if recall is not None:
        f1 = 2 * recall * precision / (recall + precision) if recall and precision else 0.0
    return {
        "scorer": "local_normalized_match",
        "extraction": {
            "recall": recall,
            "importance_weighted_recall": _fraction(totals["weighted_hits"], totals["weight"]),
            "target_precision": precision,
            "accuracy": _fraction(totals["accurate"], totals["extracted"]),
            "false_memory_resistance": _fraction(totals["resisted"], totals["distractors"]),
            "f1": f1,
            "n_target": totals["target"],
            "n_extracted": totals["extracted"],
            "n_distractors": totals["distractors"],
            "missing_extraction_sessions": totals["missing_extraction_sessions"],
        },
        "update": {**_outcomes(updates, labels), "empty_retrieval": updates["omission"]},
        "qa": {
            **_outcomes(qa, labels),
            "by_type": {key: _outcomes(value, labels) for key, value in qa_types.items()},
        },
    }


def _local_records(path: Path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as lines:
            return [json.loads(line) for line in lines if line.strip()]
    return json.loads(path.read_text(encoding="utf-8"))


def _receipt_precision(value):
    """Round published metrics after checking the original aggregate values."""
    if isinstance(value, dict):
        return {key: _receipt_precision(item) for key, item in value.items()}
    return round(value, 9) if isinstance(value, float) else value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    parity = commands.add_parser("parity", help="Write an aggregate-only Pack 2 parity receipt")
    parity.add_argument("--artifact", type=Path, default=PACK2_ARTIFACT)
    parity.add_argument("--output", type=Path, default=PARITY_RECEIPT)
    ab = commands.add_parser("consolidation", help="Probe local observation triples")
    ab.add_argument("observations", type=Path)
    ab.add_argument("--idle-seconds", type=float, required=True)
    ab.add_argument("--min-idle-seconds", type=float, required=True)
    ab.add_argument("--byte-budget", type=int, default=4096)
    ab.add_argument("-k", type=int, default=3)
    longmem = commands.add_parser("longmemeval", help="Score local questions and predictions")
    longmem.add_argument("questions", type=Path)
    longmem.add_argument("predictions", type=Path)
    longmem.add_argument("--version", type=int, choices=(1, 2), default=1)
    longmem.add_argument("-k", type=int, default=5)
    halumem = commands.add_parser("halumem", help="Score local enriched HaluMem records")
    halumem.add_argument("users", type=Path)
    args = parser.parse_args(argv)
    if args.command == "parity":
        result = memoryagentbench_parity(args.artifact)
        args.output.write_text(
            json.dumps(_receipt_precision(result), separators=(",", ":"), sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return 0
    if args.command == "consolidation":
        result = consolidation_ab(
            _local_records(args.observations),
            idle_seconds=args.idle_seconds,
            min_idle_seconds=args.min_idle_seconds,
            byte_budget=args.byte_budget,
            k=args.k,
        )
    elif args.command == "longmemeval":
        predictions = {row["question_id"]: row for row in _local_records(args.predictions)}
        result = score_longmemeval(
            _local_records(args.questions), predictions, version=args.version, k=args.k
        )
    else:
        result = score_halumem(_local_records(args.users))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
