#!/usr/bin/env python3
"""V141 paired retrieval evaluation.

Replay JSON contains predictor weights (w0/b0/w2/b2) and queries. Each query
has id, gold_ids, query_embedding, candidates (id and embedding), boolean
success_by_context (an empty-string key for empty context), and wall_clock_ms
by arm. Replay latencies and outcomes are frozen observations.

Live JSONL rows have id, gold_ids and a request object. A warm-stack adapter
at /benchmark/jepa-swm-retrieval must accept {arm, query_id, request} and
return {arm, retrieved_ids, task_success, error_count}. The adapter must
apply the requested arm and grade the task before returning.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.request import Request, urlopen

ARMS = ("no_memory", "baseline_cosine", "jepa_reranker")
SCHEMA = "v141.jepa_swm_retrieval_ab_flip.v1"
FLAG = "ORCHESTRATOR_JEPA_SWM_RETRIEVAL"
METRICS = ("task_success_rate", "precision_at_1", "recall_at_1")


def replay_fixture():
    return {
        "predictor": {
            "w0": [[0, 0, 0, 0]] * 2,
            "b0": [0, 0],
            "w2": [[0, 0]] * 2,
            "b2": [0.8, 0.6],
        },
        "queries": [
            {
                "id": f"trajectory-{i}",
                "gold_ids": ["right"],
                "query_embedding": [1, 0],
                "candidates": [
                    {"id": "distractor", "embedding": [1, 0]},
                    {"id": "right", "embedding": [0.8, 0.6]},
                ],
                "success_by_context": {"": False, "distractor": False, "right": True},
                "wall_clock_ms": dict(zip(ARMS, (1, 2, 4), strict=True)),
            }
            for i in range(8)
        ],
    }


class ReplayIndex:
    """Supply frozen embeddings to the same SkillBank index interface as FAISS."""

    def __init__(self, candidates):
        import numpy as np

        self.ids = [candidate["id"] for candidate in candidates]
        self.count = len(self.ids)
        self.embeddings = np.asarray([candidate["embedding"] for candidate in candidates])

    def search(self, query, k):
        from orchestration.repl_memory.swm_lite import rerank_candidates_jepa_swm

        return rerank_candidates_jepa_swm(
            self.ids, query_embedding=query, candidate_embeddings=self.embeddings, enabled=False
        )[:k]

    def get_index(self, skill_id):
        return self.ids.index(skill_id)

    def get_embedding(self, index):
        return self.embeddings[index]


def offline_runner(predictor, directory):
    import numpy as np

    from orchestration.repl_memory import skill_bank, swm_lite
    from src.features import get_features

    ranker = swm_lite.JepaSwmReranker(
        *(np.asarray(predictor[key], dtype=np.float32) for key in ("w0", "b0", "w2", "b2"))
    )

    def run(query, arm):
        ids = []
        if arm != "no_memory":
            embedding = np.asarray(query["query_embedding"], dtype=np.float32)
            index = ReplayIndex(query["candidates"])
            bank = skill_bank.SkillBank(Path(":memory:"), Path(directory), embedding.size)
            try:
                for skill_id in index.ids:
                    bank.store(skill_bank.Skill(skill_id, skill_id, "general", "", ""))
                enabled = arm == "jepa_reranker"
                with (
                    patch.dict(os.environ, {FLAG: str(int(enabled))}),
                    patch.object(skill_bank, "features", get_features),
                    patch.object(bank, "_get_embedding_store", return_value=index),
                    patch.object(swm_lite.JepaSwmReranker, "from_checkpoint", return_value=ranker),
                    patch.object(swm_lite.logger, "warning") as fallback,
                ):
                    if get_features().jepa_swm_retrieval != enabled:
                        raise ValueError(f"{FLAG} is overridden for {arm}")
                    ids = [skill.id for skill, _ in bank.search_by_embedding(embedding, k=1)]
                    if fallback.called:
                        raise ValueError("JEPA scoring fell back to cosine")
            finally:
                bank.close()
        return {
            "retrieved_ids": ids,
            "task_success": query["success_by_context"][ids[0] if ids else ""],
            "wall_clock_ms": query["wall_clock_ms"][arm],
            "error_count": 0,
        }

    return run


def request_live(url, payload):
    request = Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def live_runner(base_url, transport=None):
    if transport is None:
        transport = request_live
    url = base_url.rstrip("/") + "/benchmark/jepa-swm-retrieval"

    def run(query, arm):
        start = time.perf_counter_ns()
        outcome = transport(url, {"arm": arm, "query_id": query["id"], "request": query["request"]})
        if outcome["arm"] != arm:
            raise ValueError("Warm-stack response reported a different arm")
        return {**outcome, "wall_clock_ms": (time.perf_counter_ns() - start) / 1e6}

    return run


def exact_paired_binary(a, b):
    """Inverse-CDF percentiles of all n**n ordered paired resamples."""
    differences = [left - right for left, right in zip(a, b, strict=True)]
    n = len(differences)
    losses, ties, wins = (differences.count(value) for value in (-1, 0, 1))

    # Integer masses are coefficients of (losses + ties*x + wins*x**2)**n.
    # Strip leading zero coefficients, then derive each coefficient from the
    # derivative of that power and the preceding two coefficients.
    weights = [losses, ties, wins]
    first = next(i for i, weight in enumerate(weights) if weight)
    constant, linear, quadratic = (weights[first:] + [0, 0])[:3]
    previous, current = 0, constant**n
    total = n**n
    cumulative = current
    bounds = []
    order = 0
    for threshold in (total, 39 * total):
        while 40 * cumulative < threshold:
            order += 1
            previous, current = (
                current,
                (linear * (n - order + 1) * current + quadratic * (2 * n - order + 2) * previous)
                // (constant * order),
            )
            cumulative += current
        bounds.append((first * n + order - n) / n)
    return {
        "delta": (wins - losses) / n,
        "ci95": bounds,
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def evaluate(queries, run, *, seed=0, max_overhead_ms=25.0, mode="offline_replay"):
    import numpy as np

    from scripts.benchmark.repl_emb_stats import paired_bootstrap

    if not queries or len({query["id"] for query in queries}) != len(queries):
        raise ValueError("Expected nonempty queries with unique IDs")
    if not math.isfinite(max_overhead_ms) or max_overhead_ms < 0 or seed < 0:
        raise ValueError("Expected a finite nonnegative overhead cap and nonnegative seed")

    rows = {arm: [] for arm in ARMS}
    for query in queries:
        gold_ids = set(query["gold_ids"])
        for arm in ARMS:
            try:
                outcome = run(query, arm)
                ids = outcome["retrieved_ids"]
                success = outcome["task_success"]
                latency = outcome["wall_clock_ms"]
                count = outcome["error_count"]
                if (
                    not isinstance(ids, list)
                    or not all(isinstance(item, str) for item in ids)
                    or (arm == "no_memory" and ids)
                    or type(success) is not bool
                    or type(count) is not int
                    or count < 0
                    or not math.isfinite(latency)
                    or latency < 0
                ):
                    raise ValueError("Invalid arm outcome")
                error = None
            except Exception as exc:
                ids, success, latency, count = [], False, None, 1
                error = f"{type(exc).__name__}: {exc}"
            hit = int(bool(ids) and ids[0] in gold_ids)
            rows[arm].append(
                {
                    "query_id": query["id"],
                    "retrieved_ids": ids,
                    "task_success_rate": int(success),
                    "precision_at_1": hit,
                    "recall_at_1": hit / len(gold_ids) if gold_ids else 0.0,
                    "wall_clock_ms": latency,
                    "error_count": count,
                    "error": error,
                }
            )

    def series(arm, metric):
        return [row[metric] for row in rows[arm]]

    arms = {}
    for arm in ARMS:
        latencies = [value for value in series(arm, "wall_clock_ms") if value is not None]
        arms[arm] = {
            **{metric: float(np.mean(series(arm, metric))) for metric in METRICS},
            "wall_clock_ms": {
                "p50": float(np.percentile(latencies, 50)) if latencies else None,
                "p95": float(np.percentile(latencies, 95)) if latencies else None,
                "mean": float(np.mean(latencies)) if latencies else None,
            },
            "error_count": sum(series(arm, "error_count")),
            "queries": rows[arm],
        }

    comparisons = {}
    for candidate, reference in (
        ("baseline_cosine", "no_memory"),
        ("jepa_reranker", "no_memory"),
        ("jepa_reranker", "baseline_cosine"),
    ):
        comparison = {
            metric: exact_paired_binary(series(candidate, metric), series(reference, metric))
            for metric in METRICS[:2]
        }
        recall = paired_bootstrap(
            series(candidate, "recall_at_1"), series(reference, "recall_at_1"), seed=seed
        )
        comparison["recall_at_1"] = {
            "delta": recall["mean_diff"],
            "ci95": [recall["ci_lo"], recall["ci_hi"]],
        }
        candidate_ms = arms[candidate]["wall_clock_ms"]
        reference_ms = arms[reference]["wall_clock_ms"]
        comparison["wall_clock_ms"] = {
            key: candidate_ms[key] - reference_ms[key]
            if candidate_ms[key] is not None and reference_ms[key] is not None
            else None
            for key in candidate_ms
        }
        comparisons[f"{candidate}_minus_{reference}"] = comparison

    control = comparisons["jepa_reranker_minus_no_memory"]["task_success_rate"]
    cosine = comparisons["jepa_reranker_minus_baseline_cosine"]
    success = cosine["task_success_rate"]
    overhead = cosine["wall_clock_ms"]["p95"]
    error_count = sum(arm["error_count"] for arm in arms.values())
    gates = {
        "jepa_beats_no_memory": control["delta"] > 0 and control["ci95"][0] >= 0,
        "jepa_beats_or_matches_cosine": success["delta"] >= 0
        and any(
            cosine[metric]["ci95"][0] > 0 or cosine[metric]["delta"] > 0 for metric in METRICS[:2]
        ),
        "overhead_within_cap": overhead is not None and overhead <= max_overhead_ms,
        "zero_errors": error_count == 0,
    }
    return {
        "schema": SCHEMA,
        "experiment": "V141-JEPA-SWM-RETRIEVAL-AB-FLIP-1",
        "mode": mode,
        "seed": seed,
        "max_overhead_ms": max_overhead_ms,
        "task_success_ci_method": "exact paired percentile bootstrap",
        "arms": arms,
        "paired_deltas": comparisons,
        "error_count": error_count,
        "gate_checks": gates,
        "verdict": "PROMOTE_DEFAULT_ON" if all(gates.values()) else "KEEP_OFF",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--offline-replay", type=Path)
    modes.add_argument("--self-test", action="store_true")
    modes.add_argument("--live-url")
    parser.add_argument("--queries", type=Path, help="Live query JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-overhead-ms", type=float, default=25.0)
    args = parser.parse_args(argv)
    if bool(args.live_url) != bool(args.queries):
        parser.error("--live-url and --queries must be supplied together")

    options = {"seed": args.seed, "max_overhead_ms": args.max_overhead_ms}
    try:
        if args.live_url:
            queries = [
                json.loads(line) for line in args.queries.read_text().splitlines() if line.strip()
            ]
            report = evaluate(queries, live_runner(args.live_url), mode="live", **options)
        else:
            fixture = (
                replay_fixture() if args.self_test else json.loads(args.offline_replay.read_text())
            )
            with TemporaryDirectory(prefix="jepa-swm-replay-") as directory:
                report = evaluate(
                    fixture["queries"], offline_runner(fixture["predictor"], directory), **options
                )
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    raise SystemExit(main())
