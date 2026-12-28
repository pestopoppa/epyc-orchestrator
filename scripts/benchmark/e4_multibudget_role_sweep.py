#!/usr/bin/env python3
"""Measure a served model's E-4 effort curve with fresh completions per cap."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from urllib.request import Request, urlopen

DEFAULT_BUDGETS = (512, 1024, 2048, 4096, 8192)
DEFAULT_SEED = 20261228
MAX_TRUNCATION = 0.05


def normalize_numeric(value):
    """Normalize scalar answers and common OlympiadBench LaTeX wrappers."""
    cleaned = re.sub(
        r"[\s$,]|\\!|\\,|\\text\{[^}]*\}|\^\{?\\circ\}?",
        "",
        str(value).replace("−", "-"),
    )
    cleaned = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", cleaned)
    try:
        numerator, slash, denominator = cleaned.partition("/")
        number = Fraction(Decimal(numerator))
        return number / Fraction(Decimal(denominator)) if slash else number
    except (ArithmeticError, ValueError):
        return None


def numeric_correct(extracted, expected):
    actual, gold = normalize_numeric(extracted), normalize_numeric(expected)
    # Match the E-6b numeric tolerance without binary float conversion.
    return (
        actual is not None
        and gold is not None
        and (abs(actual - gold) <= max(Fraction(1), abs(gold)) / 1_000_000)
    )


def extract_answer(content):
    """Read the last boxed answer outside the thinking trace."""
    visible = re.sub(r"<think>.*?(?:</think>|\Z)", "", content, flags=re.DOTALL)
    start = visible.rfind(r"\boxed{")
    if start == -1:
        return None
    start += len(r"\boxed{")
    depth = 1
    for end in range(start, len(visible)):
        depth += (visible[end] == "{") - (visible[end] == "}")
        if depth == 0:
            answer = visible[start:end].strip()
            return answer if normalize_numeric(answer) is not None else None
    return None


def is_truncated(finish_reason, content):
    if finish_reason == "length":
        return True
    depth = 0
    for tag in re.findall(r"</?think>", content):
        depth = depth + 1 if tag == "<think>" else max(0, depth - 1)
    return depth > 0


def validate_budgets(budgets):
    if len(set(budgets)) < 3 or min(budgets) <= 0 or len(budgets) != len(set(budgets)):
        raise ValueError("TB-MULTIBUDGET-1 requires at least three distinct positive budgets")
    return sorted(budgets)


def validate_items(items):
    if not isinstance(items, list) or not items:
        raise ValueError("prompts must be a nonempty JSON list")
    ids = set()
    for item in items:
        if (
            not isinstance(item, dict)
            or type(item.get("id")) not in (str, int)
            or not isinstance(item.get("prompt"), str)
            or not item["prompt"].strip()
            or normalize_numeric(item.get("answer")) is None
        ):
            raise ValueError("each item requires an id, prompt, and numeric answer")
        if item["id"] in ids:
            raise ValueError(f"duplicate prompt id {item['id']!r}")
        ids.add(item["id"])


def request_completion(url, payload):
    request = Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=600) as response:
        return json.load(response)


def score_item(url, model, item, budget, level, seed):
    thinking = level == "think"
    instruction = r"Give the final numeric answer in \boxed{}."
    if not thinking:
        instruction = "Think step by step briefly. " + instruction
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": item["prompt"] + "\n\n" + instruction}],
        "max_tokens": budget,
        "temperature": 0.0,
        "seed": seed,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    start = perf_counter()
    response = request_completion(url, payload)
    latency = perf_counter() - start
    choice = response["choices"][0]
    message = choice["message"]
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    finish_reason = choice["finish_reason"]
    truncated = is_truncated(finish_reason, reasoning + content)
    answer = extract_answer(content)
    return {
        "id": item["id"],
        "finish_reason": finish_reason,
        "truncated": truncated,
        "completion_tokens": response["usage"]["completion_tokens"],
        "latency_s": round(latency, 6),
        "extracted_answer": answer,
        "correct": not truncated and numeric_correct(answer, item["answer"]),
    }


def summarize(rows, previous=None):
    finished = [row for row in rows if not row["truncated"]]
    correct = sum(row["correct"] for row in rows)
    tokens = [row["completion_tokens"] for row in rows]
    metrics = {
        "overall_accuracy": correct / len(rows),
        "finished_only_accuracy": correct / len(finished) if finished else None,
        "truncation_rate": (len(rows) - len(finished)) / len(rows),
        "median_completion_tokens": median(tokens),
        "mean_completion_tokens": mean(tokens),
        "rescue_count": None,
        "harm_count": None,
        "rescue_rate_vs_prev_budget": None,
    }
    if previous is not None:
        before = {row["id"]: row["correct"] for row in previous}
        rescues = sum(row["correct"] and not before[row["id"]] for row in rows)
        misses = len(previous) - sum(before.values())
        metrics.update(
            rescue_count=rescues,
            harm_count=sum(before[row["id"]] and not row["correct"] for row in rows),
            rescue_rate_vs_prev_budget=rescues / misses if misses else None,
        )
    return metrics


def recommend_knee(model, arms):
    """Choose the largest normalized accuracy gain above the cost diagonal."""
    eligible = [arm for arm in arms if arm["truncation_rate"] <= MAX_TRUNCATION]
    eligible.sort(key=lambda arm: (arm["mean_completion_tokens"], -arm["overall_accuracy"]))
    frontier = []
    for arm in eligible:
        if not frontier or (
            arm["overall_accuracy"] > frontier[-1]["overall_accuracy"]
            and arm["mean_completion_tokens"] > frontier[-1]["mean_completion_tokens"]
        ):
            frontier.append(arm)
    first, last = frontier[0], frontier[-1]
    knee = first
    if len(frontier) > 1:
        cost_span = last["mean_completion_tokens"] - first["mean_completion_tokens"]
        gain_span = last["overall_accuracy"] - first["overall_accuracy"]
        knee = max(
            frontier,
            key=lambda arm: (
                (arm["overall_accuracy"] - first["overall_accuracy"]) / gain_span
                - (arm["mean_completion_tokens"] - first["mean_completion_tokens"]) / cost_span
            ),
        )
    return {"model": model, "level": knee["level"], "budget_tokens": knee["budget_tokens"]}


def run_sweep(
    *,
    url,
    role,
    model,
    items,
    budgets=DEFAULT_BUDGETS,
    include_prompt_cot=False,
    concurrency=2,
    seed=DEFAULT_SEED,
):
    budgets = validate_budgets(budgets)
    validate_items(items)
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    arms = [("think", budget) for budget in budgets]
    if include_prompt_cot:
        arms.append(("prompt_cot", budgets[-1]))
    curves = {}
    previous = None
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for level, budget in arms:
            rows = list(
                pool.map(lambda item: score_item(url, model, item, budget, level, seed), items)
            )
            curves[f"{level}@{budget}"] = {
                "level": level,
                "budget_tokens": budget,
                **summarize(rows, previous if level == "think" else None),
                "items": rows,
            }
            if level == "think":
                previous = rows
    gate_pass = curves[f"think@{budgets[-1]}"]["truncation_rate"] <= MAX_TRUNCATION
    recommended = recommend_knee(model, curves.values()) if gate_pass else None
    for arm in curves.values():
        arm["uncensored_top_gate_pass"] = gate_pass
        for key, value in arm.items():
            if isinstance(value, float):
                arm[key] = round(value, 6)
    return {
        "task": "E-4",
        "protocol": "TB-MULTIBUDGET-1",
        "role": role,
        "model": model,
        "seed": seed,
        "budgets": budgets,
        "n": len(items),
        "curves": curves,
        "uncensored_top_gate_pass": gate_pass,
        "recommended": recommended,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="Full /v1/chat/completions endpoint")
    parser.add_argument("--role")
    parser.add_argument("--model")
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=DEFAULT_BUDGETS)
    parser.add_argument("--include-prompt-cot", action="store_true")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Run an offline scorer self-test")
    args = parser.parse_args(argv)
    try:
        validate_budgets(args.budgets)
        if args.concurrency < 1:
            raise ValueError("concurrency must be positive")
        if args.dry_run:
            answer = extract_answer(r"<think>work</think>\boxed{\frac{3}{2}}")
            if not numeric_correct(answer, "1.5") or not is_truncated("stop", "<think>"):
                raise RuntimeError("offline scorer self-test failed")
            print("Offline self-test passed")
            return
        if not all((args.url, args.role, args.model, args.prompts, args.out)):
            parser.error(
                "--url, --role, --model, --prompts, and --out are required for a live sweep"
            )
        receipt = run_sweep(
            url=args.url,
            role=args.role,
            model=args.model,
            items=json.loads(args.prompts.read_text(encoding="utf-8")),
            budgets=args.budgets,
            include_prompt_cot=args.include_prompt_cot,
            concurrency=args.concurrency,
            seed=args.seed,
        )
    except ValueError as exc:
        parser.error(str(exc))
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
