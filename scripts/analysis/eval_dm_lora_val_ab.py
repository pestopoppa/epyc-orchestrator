#!/usr/bin/env python3
"""Evaluate one DM-LoRA server on validation data. Run once per A/B arm."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import get_config
from src.typed_decisions import native
from src.typed_decisions.predispatch_classifier import (
    _ROUTING_GATE_QUESTIONS_V2,
    _THINKING_TIER_QUESTION,
)
from src.typed_decisions.transition_gates import (
    FAST_WORKER_GATE_QUESTIONS,
    POST_FRONTDOOR_QUESTIONS,
    POST_SPECIALIST_QUESTIONS,
    _query_direct_binary_logprobs,
    _query_direct_key_logprobs,
    _render_binary_native_prompt,
)

QUESTIONS = {
    "pre_routing": (*_ROUTING_GATE_QUESTIONS_V2, _THINKING_TIER_QUESTION),
    "post_frontdoor": POST_FRONTDOOR_QUESTIONS,
    "post_specialist": POST_SPECIALIST_QUESTIONS,
    "fast_worker_gate": FAST_WORKER_GATE_QUESTIONS,
}
THRESHOLDS = (0.50, 0.70, 0.80, 0.85, 0.90, 0.95)


class _KeyedQuestion(native._NativeQuestion):
    @property
    def keys(self) -> tuple[str, ...]:
        return tuple("ABCD"[: len(self.question.options)])


def render_prompt(edge: str, features: dict) -> str:
    state = json.dumps(
        {key: value for key, value in features.items() if value is not None},
        sort_keys=True,
        separators=(",", ":"),
    )
    questions = QUESTIONS[edge]
    if edge != "pre_routing":
        return _render_binary_native_prompt(state, questions[0])
    items = [_KeyedQuestion(question=question, candidates=()) for question in questions]
    return native.build_native_prompt(state, items, header=False) + "\nroute_tier: "


def _guess(scores: tuple[float, ...]) -> int:
    return max(range(len(scores)), key=scores.__getitem__)


def _log_probabilities(scores: tuple[float, ...], temperature: float) -> tuple[float, ...]:
    peak = max(scores)
    shifted = tuple((score - peak) / temperature for score in scores)
    log_total = math.log(sum(math.exp(value) for value in shifted))
    return tuple(value - log_total for value in shifted)


def _auc(scores: list[float], positives: list[bool]) -> float | None:
    n_pos = sum(positives)
    n_neg = len(positives) - n_pos
    if not n_pos or not n_neg:
        return None
    ranked = sorted(zip(scores, positives))
    rank_sum = 0.0
    start = 0
    while start < len(ranked):
        end = start + 1
        while end < len(ranked) and ranked[end][0] == ranked[start][0]:
            end += 1
        rank_sum += sum(label for _, label in ranked[start:end]) * (start + 1 + end) / 2
        start = end
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


@dataclass(frozen=True)
class Prediction:
    scores: tuple[float, ...]
    gold: int


def metrics(rows: list[Prediction], temperature: float) -> dict:
    result = dict(temperature=temperature, accuracy=None, auroc=None, ece_15bin=None, nll=None)
    if not rows:
        return result
    logs = [_log_probabilities(row.scores, temperature) for row in rows]
    predictions = [_guess(row.scores) for row in rows]
    correct = [pred == row.gold for pred, row in zip(predictions, rows)]
    bins = [[] for _ in range(15)]
    for pred, probs, hit in zip(predictions, logs, correct):
        confidence = math.exp(probs[pred])
        bins[min(14, int(confidence * 15))].append(confidence - hit)
    classes = range(len(logs[0])) if len(logs[0]) > 2 else (1,)
    aucs = [
        auc
        for index in classes
        if (auc := _auc([pr[index] for pr in logs], [r.gold == index for r in rows])) is not None
    ]
    return dict(
        temperature=temperature,
        accuracy=mean(correct),
        auroc=mean(aucs) if aucs else None,
        ece_15bin=sum(abs(sum(bucket)) for bucket in bins) / len(rows),
        nll=mean(-probs[row.gold] for probs, row in zip(logs, rows)),
    )


def fit_temperature(rows: list[Prediction]) -> float:
    if not rows or all(len(set(row.scores)) == 1 for row in rows):
        return 1.0
    # NLL is convex in inverse temperature. Bisect its derivative on the runtime range.
    low, high = 1 / 10.0, 1 / 0.25
    for _ in range(48):
        midpoint = (low + high) / 2
        slope = sum(
            sum(
                math.exp(lp) * (score - row.scores[row.gold])
                for lp, score in zip(_log_probabilities(row.scores, 1 / midpoint), row.scores)
            )
            for row in rows
        )
        if slope > 0:
            high = midpoint
        else:
            low = midpoint
    return 1 / ((low + high) / 2)


def threshold_sweep(rows: list[Prediction], temperature: float) -> list[dict]:
    yes = FAST_WORKER_GATE_QUESTIONS[0].options.index("yes")
    probs = [math.exp(_log_probabilities(row.scores, temperature)[yes]) for row in rows]
    positives = sum(row.gold == yes for row in rows)
    sweep = []
    for threshold in THRESHOLDS:
        selected = [row for row, p in zip(rows, probs) if p >= threshold]
        hits = sum(row.gold == yes for row in selected)
        sweep.append(
            dict(
                threshold=threshold,
                selected=len(selected),
                coverage=len(selected) / len(rows) if rows else None,
                precision=hits / len(selected) if selected else None,
                recall=hits / positives if positives else None,
            )
        )
    return sweep


def score_row(row: dict, url: str, timeout_s: float):
    edge = row["edge"]
    prompt = render_prompt(edge, row["features"])
    for question in QUESTIONS[edge]:
        started = time.perf_counter()
        keys = tuple("ABCD"[: len(question.options)])
        if edge != "pre_routing":
            scores = _query_direct_binary_logprobs(url, prompt, timeout_s)
        elif prompt:
            scores = _query_direct_key_logprobs(url, prompt, timeout_s, keys)
        else:
            scores = None
        elapsed_ms = (time.perf_counter() - started) * 1000 if prompt else None
        label = row["labels"].get(question.id)
        prediction = (
            Prediction(scores, question.options.index(label))
            if scores is not None and label in question.options
            else None
        )
        yield question.id, prediction, elapsed_ms
        prompt = prompt + keys[_guess(scores)] + "\nthinking_tier: " if scores is not None else ""


def _percentile(samples: list[float], quantile: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    index = (len(ordered) - 1) * quantile
    lower, upper = math.floor(index), math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def evaluate(rows, url: str, timeout_s: float, calibration: dict) -> dict:
    observations = {
        edge: {question.id: [] for question in questions} for edge, questions in QUESTIONS.items()
    }
    for row in rows:
        for question_id, prediction, elapsed_ms in score_row(row, url, timeout_s):
            observations[row["edge"]][question_id].append((prediction, elapsed_ms))
    report = {}
    for edge, questions in observations.items():
        report[edge] = {}
        for question_id, samples in questions.items():
            predictions = [prediction for prediction, _ in samples if prediction is not None]
            latencies = [ms for _, ms in samples if ms is not None]
            fixed = calibration.get(edge, {}).get(question_id, {}).get("temperature")
            if fixed is not None and (not math.isfinite(fixed) or fixed <= 0):
                raise ValueError(f"Invalid fixed temperature for {edge}/{question_id}: {fixed}")
            refit = fit_temperature(predictions)
            temperatures = {"uncalibrated": 1.0, "refit": refit}
            if fixed is not None:
                temperatures["fixed"] = fixed
            summary = {
                "n": len(predictions),
                "errors": len(samples) - len(predictions),
                "p50_ms": _percentile(latencies, 0.50),
                "p95_ms": _percentile(latencies, 0.95),
            }
            for name, temperature in temperatures.items():
                summary[name] = metrics(predictions, temperature)
                if edge == "fast_worker_gate":
                    summary[name]["threshold_sweep"] = threshold_sweep(predictions, temperature)
            report[edge][question_id] = summary
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=get_config().paths.tmp_dir
        / "dm_lora_v2_counterfactual"
        / "dm_counterfactual_v2_dropin_val.jsonl",
    )
    parser.add_argument("--url", default="http://127.0.0.1:8198")
    parser.add_argument("--calibration-json", type=Path)
    parser.add_argument("--timeout-s", type=float, default=5.0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--label", default="candidate")
    args = parser.parse_args()
    calibration = (
        json.loads(args.calibration_json.read_text(encoding="utf-8"))["edges"]
        if args.calibration_json
        else {}
    )
    with args.dataset.open(encoding="utf-8") as dataset:
        edges = evaluate(
            (json.loads(line) for line in dataset if line.strip()),
            args.url,
            args.timeout_s,
            calibration,
        )
    report = json.dumps(
        {"label": args.label, "url": args.url, "dataset": str(args.dataset), "edges": edges},
        indent=2,
        allow_nan=False,
    )
    if args.out:
        args.out.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
