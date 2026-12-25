"""Score matched, pre-judged frontdoor attempts from JSONL entirely offline.

Each row contains model, item_id, attempt (one-based), outcome, controls,
latency_ms, and peak_vram_mib. Resource measurements may be null for attempts
with missing instrumentation. Controls include the effective enable_thinking
setting and the requested low effort. Every model and cache split must cover
the same item and attempt IDs, with at least three attempts per item.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from sys import float_info
from typing import Any

MISTRAL = "mistral_5_nano_mxfp4"
MUSE = "muse_glimmer_1_5"
QWEN = "qwen4_35b_a3b"
MODELS = (MISTRAL, MUSE, QWEN)
CACHE_MODES = ("cold", "prefix")
OUTCOMES = ("passed", "failed", "refusal", "invalid")
MATCHED_CONTROLS = (
    "temperature",
    "top_p",
    "min_p",
    "reasoning_effort",
    "max_tokens",
    "tool_budget",
)
CONTROL_FIELDS = (*MATCHED_CONTROLS, "cold_vs_prefix", "enable_thinking")
RECORD_FIELDS = (
    "model",
    "item_id",
    "attempt",
    "outcome",
    "controls",
    "latency_ms",
    "peak_vram_mib",
)


def normalize_mistral_effort(effort: str) -> str:
    """Validate Mistral's literal effort vocabulary before any role-based coercion."""
    if effort not in ("low", "high", "max"):
        raise ValueError("Mistral reasoning_effort must be low, high, or max")
    return effort


def _require_fields(value: object, fields: tuple[str, ...], name: str) -> None:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    missing = set(fields).difference(value)
    if missing:
        raise ValueError(f"{name} missing fields: {', '.join(sorted(missing))}")


def _number(value: object, name: str, *, maximum: float = float_info.max) -> None:
    if type(value) not in (int, float) or not 0 <= value <= maximum:
        raise ValueError(f"{name} must be finite and in [0, {maximum}]")


def _integer(value: object, name: str, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _validate_record(row: Mapping[str, Any]) -> None:
    _require_fields(row, RECORD_FIELDS, "record")
    model = row["model"]
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    item = row["item_id"]
    if not isinstance(item, str) or not item.strip():
        raise ValueError("item_id must be a nonblank string")
    _integer(row["attempt"], "attempt", 1)
    if row["outcome"] not in OUTCOMES:
        raise ValueError(f"unknown outcome {row['outcome']!r}")

    controls = row["controls"]
    _require_fields(controls, CONTROL_FIELDS, "controls")
    _number(controls["temperature"], "temperature")
    for field in ("top_p", "min_p"):
        _number(controls[field], field, maximum=1)
    _integer(controls["max_tokens"], "max_tokens", 1)
    _integer(controls["tool_budget"], "tool_budget", 0)
    if controls["cold_vs_prefix"] not in CACHE_MODES:
        raise ValueError("cold_vs_prefix must be cold or prefix")

    effort = controls["reasoning_effort"]
    if model == MISTRAL:
        effort = normalize_mistral_effort(effort)
    if effort != "low":
        raise ValueError("the low-effort benchmark requires reasoning_effort=low")
    thinking = controls["enable_thinking"]
    if type(thinking) is not bool:
        raise ValueError("enable_thinking must be an explicit boolean")
    if (model == MISTRAL and not thinking) or (model == QWEN and thinking):
        raise ValueError("benchmark requires Mistral low-effort thinking and Qwen non-thinking")

    for field in ("latency_ms", "peak_vram_mib"):
        if row[field] is not None:
            _number(row[field], field)


def _percentile(samples: list[float], quantile: float) -> float | None:
    if not samples:
        return None
    rank = (len(samples) - 1) * quantile
    lower, upper = math.floor(rank), math.ceil(rank)
    return samples[lower] + (samples[upper] - samples[lower]) * (rank - lower)


def _pass_at_k(outcomes: Counter[str], k: int) -> float:
    n, c = outcomes.total(), outcomes["passed"]
    return (math.comb(n, k) - math.comb(n - c, k)) / math.comb(n, k)


def _summarize(
    cell: Mapping[tuple[str, int], Mapping[str, Any]], controls: dict[str, Any]
) -> dict[str, Any]:
    by_item: dict[str, Counter[str]] = defaultdict(Counter)
    first_attempt: Counter[str] = Counter()
    attempts: Counter[str] = Counter()
    for (item, index), row in cell.items():
        outcome = row["outcome"]
        by_item[item][outcome] += 1
        attempts[outcome] += 1
        if index == 1:
            first_attempt[outcome] += 1

    latency = sorted(row["latency_ms"] for row in cell.values() if row["latency_ms"] is not None)
    vram = [row["peak_vram_mib"] for row in cell.values() if row["peak_vram_mib"] is not None]
    total_items = len(by_item)
    # The item outcome partition uses attempt 1. Pass@k pools all attempts
    # per item and weights each item equally, even when sample counts differ.
    return {
        "controls": controls,
        "total_items": total_items,
        **{outcome: first_attempt[outcome] for outcome in OUTCOMES},
        "total_attempts": len(cell),
        "attempt_outcomes": {outcome: attempts[outcome] for outcome in OUTCOMES},
        "pass@1": math.fsum(_pass_at_k(outcomes, 1) for outcomes in by_item.values()) / total_items,
        "pass@3": math.fsum(_pass_at_k(outcomes, 3) for outcomes in by_item.values()) / total_items,
        "latency_p50_ms": _percentile(latency, 0.50),
        "latency_p95_ms": _percentile(latency, 0.95),
        "latency_samples": len(latency),
        "peak_vram_mib": max(vram, default=None),
        "vram_samples": len(vram),
    }


def score_three_way_receipt(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Validate and score the complete matched matrix or raise ValueError."""
    cells: dict[tuple[str, str], dict[tuple[str, int], Mapping[str, Any]]] = defaultdict(dict)
    matched: dict[str, Any] | None = None
    thinking_by_model: dict[str, bool] = {}
    for number, row in enumerate(records, 1):
        try:
            _validate_record(row)
            controls = row["controls"]
            shared = {field: controls[field] for field in MATCHED_CONTROLS}
            if matched is None:
                matched = shared
            if matched != shared:
                raise ValueError("mismatched sampler, effort, or budget controls")
            model, cache = row["model"], controls["cold_vs_prefix"]
            thinking = controls["enable_thinking"]
            if thinking_by_model.setdefault(model, thinking) != thinking:
                raise ValueError("enable_thinking varies within a model arm")
            key = (row["item_id"], row["attempt"])
            if key in cells[model, cache]:
                raise ValueError(f"duplicate attempt {key!r} in {model}/{cache}")
            cells[model, cache][key] = row
        except ValueError as exc:
            raise ValueError(f"record {number}: {exc}") from exc

    if matched is None:
        raise ValueError("no records supplied")
    reference = cells[MISTRAL, "cold"].keys()
    for model in MODELS:
        for cache in CACHE_MODES:
            if not reference or cells[model, cache].keys() != reference:
                raise ValueError(f"mismatched item/attempt denominators in {model}/{cache}")
    by_item: dict[str, list[int]] = defaultdict(list)
    for item, attempt in reference:
        by_item[item].append(attempt)
    for item, attempts in by_item.items():
        if len(attempts) < 3 or sorted(attempts) != list(range(1, len(attempts) + 1)):
            raise ValueError(f"item {item!r} requires at least three contiguous attempts")

    return {
        "benchmark": "EVAL-MISTRAL5-NANO-FRONTDOOR-3WAY-1",
        "item_outcome_basis": "first_attempt",
        "confounds": [
            {
                "models": [MISTRAL, QWEN],
                "control": "enable_thinking",
                "description": (
                    "Qwen4 uses its non-thinking default. Mistral uses low-effort reasoning. "
                    "The matched low effort label leaves effective thinking modes different."
                ),
            }
        ],
        "arms": {
            model: {
                cache: _summarize(
                    cells[model, cache],
                    {
                        **matched,
                        "cold_vs_prefix": cache,
                        "enable_thinking": thinking_by_model[model],
                    },
                )
                for cache in CACHE_MODES
            }
            for model in MODELS
        },
    }


def _fixture_records() -> Iterable[dict[str, Any]]:
    for model in MODELS:
        for cache in CACHE_MODES:
            for index, outcome in enumerate(("refusal", "passed", "invalid", "failed"), 1):
                yield {
                    "model": model,
                    "item_id": "fixture",
                    "attempt": index,
                    "outcome": outcome,
                    "controls": {
                        "temperature": 0.7,
                        "top_p": 0.95,
                        "min_p": 0.05,
                        "reasoning_effort": "low",
                        "cold_vs_prefix": cache,
                        "enable_thinking": model != QWEN,
                        "max_tokens": 256,
                        "tool_budget": 0,
                    },
                    "latency_ms": index * 10,
                    "peak_vram_mib": 100,
                }


def _verify_fixtures() -> None:
    records = list(_fixture_records())
    receipt = score_three_way_receipt(records)
    arm = receipt["arms"][MISTRAL]["cold"]
    if (arm["total_items"], arm["refusal"], arm["pass@1"], arm["pass@3"]) != (1, 1, 0.25, 0.75):
        raise ValueError("fixture scored incorrectly")
    efforts = ("low", "high", "max")
    if tuple(map(normalize_mistral_effort, efforts)) != efforts:
        raise ValueError("Mistral effort fixtures were rewritten")
    try:
        score_three_way_receipt(records[:-1])
    except ValueError as exc:
        if "mismatched item/attempt denominators" in str(exc):
            return
        raise
    raise ValueError("fixture with a missing attempt was accepted")


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return obj


def _read_jsonl(lines: Iterable[str]) -> Iterable[dict[str, Any]]:
    for line_number, line in enumerate(lines, 1):
        if line.strip():
            try:
                yield json.loads(line, object_pairs_hook=_unique_pairs)
            except ValueError as exc:
                raise ValueError(f"JSONL line {line_number}: {exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--verify-fixtures", action="store_true")
    source.add_argument("jsonl", type=Path, nargs="?", help="pre-judged JSONL attempt records")
    args = parser.parse_args()
    try:
        if args.verify_fixtures:
            _verify_fixtures()
            print("Offline fixtures verified.")
        else:
            with args.jsonl.open(encoding="utf-8") as stream:
                receipt = score_three_way_receipt(_read_jsonl(stream))
            print(json.dumps(receipt, indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
