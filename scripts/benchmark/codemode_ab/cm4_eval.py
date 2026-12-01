#!/usr/bin/env python3
"""CM-4: Offline evaluation of Jev-style classify() vs REPL-retrieval classifiers vs in-prompt labeling.

Zero live LLM calls. Exercises the real ``ORCHESTRATOR_REPL_CLASSIFY`` codepaths
(``classify``, ``route_classify``, ``risk_bands``, ``q_scores``) inside
``REPLEnvironment`` alongside ``PromptBuilder`` + exact local Qwen3 BPE tokenization:

1. Quantitative comparison of CM-4 design options:
   - ``in_prompt_n_items``: all N items interpolated in the root prompt (O(N) tokens).
   - ``repl_jev_classify``: Jev-style ``classify(items, labels)`` via
     ``run_typed_decisions(..., mode="json", max_retries=0, value_only=True)``
     (O(1) root prompt tokens; constrained CHOICE schema per item; compares
     ``value_only=True`` vs ``value_only=False`` typed-decision prompt overhead).
   - ``repl_retrieval_deterministic``: zero-LLM batch classifiers
     (``route_classify``, ``risk_bands``, ``q_scores``) over REPL items
     (O(1) root prompt tokens; sub-ms/item deterministic latency; strict caps).

2. Reproducible offline N in {20, 100, 500} benchmark measuring:
   - Exact root prompt tokens (Qwen3 BPE primary + tiktoken cl100k_base cross-check)
   - Classifier wall-clock latency (ms) and throughput (items/sec)
   - Cap enforcement (200 items/call, 2000 items/session, 4000 chars/item, 500 classify max)
   - Typed return schema stability across N in {20, 100, 500}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

ORCH_ROOT = Path(__file__).resolve().parents[3]
if str(ORCH_ROOT) not in sys.path:
    sys.path.insert(0, str(ORCH_ROOT))

from orchestration.repl_memory.episodic_store import MemoryEntry  # noqa: E402
from orchestration.repl_memory.retrieval_config import RetrievalResult  # noqa: E402
from scripts.benchmark.codemode_ab.measure_cm_compact_tokens import (  # noqa: E402
    DEFAULT_QWEN3_TOKENIZER,
    load_token_counters,
)
from src.prompt_builders.builder import PromptBuilder  # noqa: E402
from src.prompt_builders.types import PromptConfig, PromptStyle  # noqa: E402
from src.repl_environment import codemode_tools as cm  # noqa: E402
from src.repl_environment.environment import REPLEnvironment  # noqa: E402
from src.repl_environment.types import REPLConfig  # noqa: E402
from src.typed_decisions.runner import _build_prompt as build_td_prompt  # noqa: E402
from src.typed_decisions.schema import build_response_schema  # noqa: E402
from src.typed_decisions.types import Question, QuestionKind  # noqa: E402

NS_DEFAULT: tuple[int, ...] = (20, 100, 500)
CM4_LABELS: tuple[str, ...] = ("code", "plan", "verify", "factual")

EXPECTED_ROUTE_KEYS = frozenset(
    {"role", "strategy", "confidence", "matched_keywords", "trinity_role", "trinity_reason"}
)
EXPECTED_RISK_KEYS = frozenset(
    {"risk_band", "risk_score", "difficulty_band", "difficulty_score"}
)
EXPECTED_QSCORE_KEYS = frozenset({"role", "q_value", "count"})

CM4_DESIGN_OPTIONS: tuple[dict[str, Any], ...] = (
    {
        "option_id": "in_prompt_n_items",
        "title": "In-prompt N-item labeling (baseline)",
        "root_prompt_scaling": "O(N * item_tokens)",
        "llm_calls_for_n": 1,
        "item_caps": "None (bounded only by context window)",
        "typed_schema_guarantee": "Prompt-instructed only unless full N-row JSON schema compiled",
        "strengths": [
            "Single round-trip when N is tiny (< 10) and labels require cross-item context",
        ],
        "weaknesses": [
            "Linear O(N) root prompt bloat degrades KV prefix reuse and inflates prefill cost",
            "Positional drift / skipped items at N=100..500",
            "No per-item 4000-char or session budget protection",
        ],
    },
    {
        "option_id": "repl_jev_classify",
        "title": "Jev-style REPL classify(items, labels, instruction)",
        "root_prompt_scaling": "O(1) handle/variable reference",
        "llm_calls_for_n": "N (1 small CHOICE value_only=True JSON call per item)",
        "item_caps": "max_items=500 per call; failure yields None (never silent default)",
        "typed_schema_guarantee": "Draft202012 JSON schema CHOICE enum + value_only=True",
        "strengths": [
            "Keeps all N item payloads out of root prompt (O(1) root context)",
            "Supports arbitrary user-defined label sets via constrained CHOICE schema",
            "value_only=True omits confidence/probabilities schema overhead per item",
        ],
        "weaknesses": [
            "Still requires N worker/sidecar inference calls when deterministic rules suffice",
            "Sequential per-item loop in classify_items() scales linearly in wall time with N",
        ],
    },
    {
        "option_id": "repl_retrieval_deterministic",
        "title": "REPL-retrieval / script-side deterministic classifiers (route_classify, risk_bands, q_scores)",
        "root_prompt_scaling": "O(1) handle/variable reference",
        "llm_calls_for_n": 0,
        "item_caps": "200 items/call, 2000 items/session (ORCHESTRATOR_REPL_CLASSIFY_BUDGET), 4000 chars/item",
        "typed_schema_guarantee": "Strict Python dict/list schemas with finite float/string fields",
        "strengths": [
            "Zero LLM inference calls and sub-millisecond/item batch throughput",
            "Keeps all N item payloads out of root prompt (O(1) root context)",
            "Shared ClassifierBudget prevents runaway session fan-out and bounds item length",
            "Read-only MemRL q_scores retrieval reuses QScorer routing priors without writes",
        ],
        "weaknesses": [
            "Covers fixed orchestrator axes (routing role, Trinity role, risk/difficulty, MemRL Q) rather than open-ended custom labels",
            "q_scores requires a MemRL retriever attached to the REPL session",
        ],
    },
)


def _r(value: float, ndigits: int = 6) -> float:
    return round(float(value), ndigits)


@dataclass(frozen=True)
class CM4CorpusItem:
    item_id: str
    text: str
    gold_category: str
    gold_trinity_role: str


_TEMPLATES: tuple[tuple[str, str, str], ...] = (
    (
        "code",
        "worker",
        "Implement a Python parser in src/parser.py for record {idx}: fix the syntax bug and add unit tests.",
    ),
    (
        "plan",
        "thinker",
        "Design and decompose the architecture strategy for milestone {idx}: outline trade-offs and pros and cons.",
    ),
    (
        "verify",
        "verifier",
        "Review and verify this solution for case {idx}: double-check whether my code above passes correctness checks.",
    ),
    (
        "factual",
        "worker",
        "Who was the founder of company {idx} in 1998? Please cite the exact source, year, and capital city.",
    ),
)


def build_cm4_corpus(n: int, seed: int = 42) -> list[CM4CorpusItem]:
    """Generate a deterministic N-item classification corpus across four orchestrator categories."""
    items: list[CM4CorpusItem] = []
    for idx in range(n):
        cat, trinity, template = _TEMPLATES[(idx + seed) % len(_TEMPLATES)]
        text = template.format(idx=idx + 1)
        items.append(
            CM4CorpusItem(
                item_id=f"cm4-{idx + 1:04d}",
                text=text,
                gold_category=cat,
                gold_trinity_role=trinity,
            )
        )
    return items


class _OfflineJevPrimitives:
    """Deterministic zero-inference LLMPrimitives stub for offline typed-decision benchmarks."""

    def __init__(self) -> None:
        self.calls = 0
        self.usage_total: dict[str, int] = {"calls": 0}

    def llm_call(self, prompt: str, **kwargs: Any) -> str:
        self.calls += 1
        self.usage_total["calls"] = self.calls
        lowered = prompt.lower()
        if "review and verify this solution" in lowered or "double-check whether my code" in lowered:
            choice = "verify"
        elif "design and decompose" in lowered or "trade-offs" in lowered:
            choice = "plan"
        elif "founder of company" in lowered or "cite the exact source" in lowered:
            choice = "factual"
        else:
            choice = "code"
        return json.dumps({"answers": {"label": {"choice": choice}}})


class _OfflineMemRLRetriever:
    """Deterministic read-only MemRL retriever returning real MemoryEntry/RetrievalResult rows."""

    def __init__(self) -> None:
        self.queries = 0

    def retrieve_for_routing(self, task_ir: Mapping[str, Any]) -> list[RetrievalResult]:
        self.queries += 1
        obj = str(task_ir.get("objective", "")).lower()
        if "verify" in obj or "review" in obj:
            rows = [("architect_critic", 0.88), ("coder_escalation", 0.62)]
        elif "design" in obj or "architecture" in obj:
            rows = [("architect_general", 0.91), ("frontdoor", 0.55)]
        elif "founder" in obj or "cite" in obj:
            rows = [("frontdoor", 0.79), ("worker_explore", 0.71)]
        else:
            rows = [("coder_escalation", 0.93), ("worker_coder", 0.81)]
        out: list[RetrievalResult] = []
        for idx, (role, qv) in enumerate(rows):
            entry = MemoryEntry(
                id=f"mem-{idx}",
                embedding=None,
                action=role,
                action_type="routing",
                context={"role": role, "task_type": "chat"},
                outcome="success",
                q_value=qv,
            )
            out.append(
                RetrievalResult(
                    memory=entry,
                    similarity=0.85 - idx * 0.1,
                    q_value=qv,
                    combined_score=qv,
                )
            )
        return out


@contextmanager
def _classify_env(enabled: bool = True, budget: int = cm.DEFAULT_CLASSIFIER_BUDGET) -> Iterator[None]:
    prev_cls = os.environ.get(cm.ENV_CLASSIFY)
    prev_bgt = os.environ.get(cm.ENV_CLASSIFY_BUDGET)
    prev_rep = os.environ.get("ORCHESTRATOR_REPLAY_RECORDING")
    try:
        if enabled:
            os.environ[cm.ENV_CLASSIFY] = "1"
        else:
            os.environ.pop(cm.ENV_CLASSIFY, None)
        os.environ[cm.ENV_CLASSIFY_BUDGET] = str(budget)
        os.environ["ORCHESTRATOR_REPLAY_RECORDING"] = "0"
        yield
    finally:
        for key, prev in (
            (cm.ENV_CLASSIFY, prev_cls),
            (cm.ENV_CLASSIFY_BUDGET, prev_bgt),
            ("ORCHESTRATOR_REPLAY_RECORDING", prev_rep),
        ):
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev


def _build_in_prompt_text(items: Sequence[CM4CorpusItem], labels: Sequence[str]) -> str:
    joined = "\n".join(f"{idx + 1}. [{it.item_id}] {it.text}" for idx, it in enumerate(items))
    return (
        f"Classify each of the {len(items)} items below into exactly one label from "
        f"{list(labels)}. Return JSON mapping item_id -> label.\n\nITEMS:\n{joined}"
    )


def _build_repl_classify_prompt_text(n: int, labels: Sequence[str]) -> str:
    return (
        f"The REPL variable `items` holds {n} texts loaded from context. "
        f"Run `labels = classify(items, {list(labels)})` in Python and call FINAL(labels)."
    )


def _build_repl_retrieval_prompt_text(n: int) -> str:
    return (
        f"The REPL variable `items` holds {n} texts loaded from context. "
        "Run `routes = route_classify(items)`, `risks = risk_bands(items)`, and "
        "`scores = q_scores(items, k=3)` in Python (batching <= 200 per call) and call FINAL({'routes': routes, 'risks': risks})."
    )


def measure_jev_prompt_overhead(
    count_primary: Callable[[str], int],
    count_secondary: Callable[[str], int],
    *,
    labels: Sequence[str] = CM4_LABELS,
    sample_item: str = _TEMPLATES[0][2].format(idx=1),
) -> dict[str, Any]:
    """Compare Jev value_only=True vs full confidence schema value_only=False on CHOICE."""
    q = Question(
        id="label",
        kind=QuestionKind.CHOICE,
        options=tuple(labels),
        text="Pick the single best label for the item.",
    )
    schema_jev = build_response_schema([q], value_only=True)
    schema_full = build_response_schema([q], value_only=False)
    prompt_jev = build_td_prompt(f"ITEM:\n{sample_item}", [q], schema_jev, value_only=True)
    prompt_full = build_td_prompt(f"ITEM:\n{sample_item}", [q], schema_full, value_only=False)

    tok_jev = count_primary(prompt_jev)
    tok_full = count_primary(prompt_full)
    schema_tok_jev = count_primary(json.dumps(schema_jev, indent=2, sort_keys=True))
    schema_tok_full = count_primary(json.dumps(schema_full, indent=2, sort_keys=True))
    saved = tok_full - tok_jev
    return {
        "labels": list(labels),
        "jev_value_only_prompt_tokens": tok_jev,
        "full_schema_prompt_tokens": tok_full,
        "prompt_tokens_saved_per_item": saved,
        "prompt_token_reduction_pct": _r((saved / tok_full) * 100.0 if tok_full else 0.0),
        "jev_value_only_schema_tokens": schema_tok_jev,
        "full_schema_tokens": schema_tok_full,
        "tiktoken_jev_prompt_tokens": count_secondary(prompt_jev),
        "tiktoken_full_prompt_tokens": count_secondary(prompt_full),
    }


def _check_route_schema(rows: Sequence[Mapping[str, Any]]) -> bool:
    for row in rows:
        if set(row.keys()) != EXPECTED_ROUTE_KEYS:
            return False
        if not isinstance(row["role"], str) or not isinstance(row["strategy"], str):
            return False
        if not isinstance(row["confidence"], float):
            return False
        if not isinstance(row["matched_keywords"], list) or not all(
            isinstance(k, str) for k in row["matched_keywords"]
        ):
            return False
        if not isinstance(row["trinity_role"], str) or not isinstance(row["trinity_reason"], str):
            return False
    return True


def _check_risk_schema(rows: Sequence[Mapping[str, Any]]) -> bool:
    for row in rows:
        if set(row.keys()) != EXPECTED_RISK_KEYS:
            return False
        if row["risk_band"] not in ("low", "medium", "high"):
            return False
        if row["difficulty_band"] not in ("easy", "medium", "hard"):
            return False
        if not isinstance(row["risk_score"], float) or not isinstance(row["difficulty_score"], float):
            return False
    return True


def _check_qscore_schema(rows: Sequence[Sequence[Mapping[str, Any]]]) -> bool:
    for per_item in rows:
        if not isinstance(per_item, list):
            return False
        for row in per_item:
            if set(row.keys()) != EXPECTED_QSCORE_KEYS:
                return False
            if not isinstance(row["role"], str):
                return False
            if not isinstance(row["q_value"], float) or not isinstance(row["count"], int):
                return False
    return True


def verify_cm4_caps() -> dict[str, Any]:
    """Verify CM-4 cost caps: 200 items/call, 2000/session, 4000 chars/item, 500 classify max."""
    retr = _OfflineMemRLRetriever()
    # 1. Per-call cap (200)
    over_201 = ["check syntax in file"] * (cm.MAX_CLASSIFIER_ITEMS_PER_CALL + 1)
    per_call_enforced: dict[str, bool] = {}
    for name, fn in (
        ("route_classify", lambda x: cm.route_classify(x)),
        ("risk_bands", lambda x: cm.risk_bands(x)),
        ("q_scores", lambda x: cm.q_scores(retr, x)),
    ):
        try:
            fn(over_201)
            per_call_enforced[name] = False
        except ValueError:
            per_call_enforced[name] = True

    ok_200 = len(cm.route_classify(["code"] * cm.MAX_CLASSIFIER_ITEMS_PER_CALL)) == 200

    # 2. Session budget cap (2000) across shared budget
    budget = cm.ClassifierBudget(limit=cm.DEFAULT_CLASSIFIER_BUDGET, per_call=cm.MAX_CLASSIFIER_ITEMS_PER_CALL)
    for _ in range(10):  # 10 * 200 = 2000 items
        cm.route_classify(["plan architecture"] * 200, budget=budget)
    session_cap_enforced = False
    try:
        cm.risk_bands(["single extra item"], budget=budget)
    except ValueError:
        session_cap_enforced = True

    # 3. 4000 chars/item truncation before scoring
    prefix = "hello world " * 340  # > 4000 chars with no risk/verify keywords
    assert len(prefix) > cm.MAX_ITEM_CHARS
    tail_injected = prefix + " verify my code above founder of company in 2024 cite source"
    base_route = cm.route_classify([prefix[: cm.MAX_ITEM_CHARS]])[0]
    tail_route = cm.route_classify([tail_injected])[0]
    base_risk = cm.risk_bands([prefix[: cm.MAX_ITEM_CHARS]])[0]
    tail_risk = cm.risk_bands([tail_injected])[0]
    char_cap_enforced = (base_route == tail_route) and (base_risk == tail_risk)

    # 4. classify_items max_items=500 cap
    prims = _OfflineJevPrimitives()
    classify_cap_enforced = False
    try:
        cm.classify_items(prims, ["x"] * 501, CM4_LABELS, max_items=500)
    except ValueError:
        classify_cap_enforced = True

    return {
        "max_items_per_call": cm.MAX_CLASSIFIER_ITEMS_PER_CALL,
        "default_session_budget": cm.DEFAULT_CLASSIFIER_BUDGET,
        "max_item_chars": cm.MAX_ITEM_CHARS,
        "classify_max_items": 500,
        "per_call_200_accepted": ok_200,
        "per_call_201_rejected": per_call_enforced,
        "session_budget_2000_exhausted_on_2001": session_cap_enforced,
        "session_budget_used": budget.used,
        "item_char_cap_4000_truncated": char_cap_enforced,
        "classify_501_rejected": classify_cap_enforced,
        "all_caps_verified": (
            ok_200
            and all(per_call_enforced.values())
            and session_cap_enforced
            and char_cap_enforced
            and classify_cap_enforced
        ),
    }


def _batched(seq: Sequence[str], chunk_size: int = cm.MAX_CLASSIFIER_ITEMS_PER_CALL) -> list[list[str]]:
    return [list(seq[i : i + chunk_size]) for i in range(0, len(seq), chunk_size)]


def _benchmark_single_n(
    n: int,
    *,
    seed: int,
    count_primary: Callable[[str], int],
    count_secondary: Callable[[str], int],
) -> dict[str, Any]:
    corpus = build_cm4_corpus(n, seed=seed)
    texts = [c.text for c in corpus]
    builder = PromptBuilder(PromptConfig(style=PromptStyle.MINIMAL, codemode=True))

    with _classify_env(enabled=True, budget=max(cm.DEFAULT_CLASSIFIER_BUDGET, n * 4)):
        prims = _OfflineJevPrimitives()
        retr = _OfflineMemRLRetriever()
        env = REPLEnvironment(
            context="\n".join(texts),
            config=REPLConfig(),
            llm_primitives=prims,
            retriever=retr,
        )
        globals_dict = env._build_globals()
        for needed in ("classify", "route_classify", "risk_bands", "q_scores"):
            if needed not in globals_dict:
                raise RuntimeError(f"CM-4 global {needed!r} missing when ORCHESTRATOR_REPL_CLASSIFY=1")

        # 1. Exact root prompt tokens: in-prompt vs REPL classify vs REPL retrieval
        state_text = env.get_state()
        p_in_prompt = builder.build_root_lm_prompt(
            state=state_text,
            original_prompt=_build_in_prompt_text(corpus, CM4_LABELS),
            turn=0,
        )
        p_repl_classify = builder.build_root_lm_prompt(
            state=state_text,
            original_prompt=_build_repl_classify_prompt_text(n, CM4_LABELS),
            turn=0,
        )
        p_repl_retrieval = builder.build_root_lm_prompt(
            state=state_text,
            original_prompt=_build_repl_retrieval_prompt_text(n),
            turn=0,
        )

        tok_in = count_primary(p_in_prompt)
        tok_cls = count_primary(p_repl_classify)
        tok_ret = count_primary(p_repl_retrieval)
        cut_cls = tok_in - tok_cls
        cut_ret = tok_in - tok_ret

        # 2. Jev-style classify() through real run_typed_decisions (offline primitives)
        t0 = time.perf_counter()
        cls_out = globals_dict["classify"](texts, CM4_LABELS, "Label each orchestrator item.")
        cls_ms = (time.perf_counter() - t0) * 1000.0
        cls_acc = sum(1 for pred, item in zip(cls_out, corpus) if pred == item.gold_category) / n
        cls_schema_ok = len(cls_out) == n and all(
            (v is None or v in CM4_LABELS) for v in cls_out
        )

        # 3. route_classify() batched <= 200 items/call
        t0 = time.perf_counter()
        route_out: list[dict[str, Any]] = []
        for chunk in _batched(texts):
            route_out.extend(globals_dict["route_classify"](chunk))
        route_ms = (time.perf_counter() - t0) * 1000.0
        route_trinity_acc = (
            sum(1 for pred, item in zip(route_out, corpus) if pred["trinity_role"] == item.gold_trinity_role)
            / n
        )
        route_schema_ok = len(route_out) == n and _check_route_schema(route_out)

        # 4. risk_bands() batched <= 200 items/call
        t0 = time.perf_counter()
        risk_out: list[dict[str, Any]] = []
        for chunk in _batched(texts):
            risk_out.extend(globals_dict["risk_bands"](chunk))
        risk_ms = (time.perf_counter() - t0) * 1000.0
        risk_schema_ok = len(risk_out) == n and _check_risk_schema(risk_out)

        # 5. q_scores() batched <= 200 items/call (read-only MemRL retrieval)
        t0 = time.perf_counter()
        q_out: list[list[dict[str, Any]]] = []
        for chunk in _batched(texts):
            q_out.extend(globals_dict["q_scores"](chunk, k=3))
        q_ms = (time.perf_counter() - t0) * 1000.0
        q_schema_ok = len(q_out) == n and _check_qscore_schema(q_out)

        budget_used = env._classifier_budget.used
        budget_limit = env._classifier_budget.limit

    return {
        "n": n,
        "calls_per_deterministic_classifier": len(_batched(texts)),
        "prompt_tokens": {
            "in_prompt_tokens": tok_in,
            "repl_classify_tokens": tok_cls,
            "repl_retrieval_tokens": tok_ret,
            "classify_tokens_saved": cut_cls,
            "classify_pct_reduction": _r((cut_cls / tok_in) * 100.0 if tok_in else 0.0),
            "retrieval_tokens_saved": cut_ret,
            "retrieval_pct_reduction": _r((cut_ret / tok_in) * 100.0 if tok_in else 0.0),
            "tiktoken_in_prompt_tokens": count_secondary(p_in_prompt),
            "tiktoken_repl_classify_tokens": count_secondary(p_repl_classify),
            "tiktoken_repl_retrieval_tokens": count_secondary(p_repl_retrieval),
        },
        "jev_classify": {
            "latency_ms": _r(cls_ms),
            "items_per_sec": _r(n / (cls_ms / 1000.0)) if cls_ms > 0 else 0.0,
            "llm_calls": prims.calls,
            "none_count": sum(1 for v in cls_out if v is None),
            "offline_stub_accuracy": _r(cls_acc),
            "schema_stable": cls_schema_ok,
        },
        "route_classify": {
            "latency_ms": _r(route_ms),
            "items_per_sec": _r(n / (route_ms / 1000.0)) if route_ms > 0 else 0.0,
            "llm_calls": 0,
            "trinity_role_accuracy": _r(route_trinity_acc),
            "role_distribution": dict(sorted(Counter(r["role"] for r in route_out).items())),
            "trinity_distribution": dict(sorted(Counter(r["trinity_role"] for r in route_out).items())),
            "schema_stable": route_schema_ok,
        },
        "risk_bands": {
            "latency_ms": _r(risk_ms),
            "items_per_sec": _r(n / (risk_ms / 1000.0)) if risk_ms > 0 else 0.0,
            "llm_calls": 0,
            "risk_distribution": dict(sorted(Counter(r["risk_band"] for r in risk_out).items())),
            "difficulty_distribution": dict(sorted(Counter(r["difficulty_band"] for r in risk_out).items())),
            "schema_stable": risk_schema_ok,
        },
        "q_scores": {
            "latency_ms": _r(q_ms),
            "items_per_sec": _r(n / (q_ms / 1000.0)) if q_ms > 0 else 0.0,
            "llm_calls": 0,
            "retriever_queries": retr.queries,
            "non_empty_rate": _r(sum(1 for r in q_out if r) / n),
            "schema_stable": q_schema_ok,
        },
        "session_budget_used": budget_used,
        "session_budget_limit": budget_limit,
        "all_schemas_stable": bool(cls_schema_ok and route_schema_ok and risk_schema_ok and q_schema_ok),
    }


def evaluate_cm4_design_options(
    by_n: Sequence[Mapping[str, Any]],
    jev_overhead: Mapping[str, Any],
) -> dict[str, Any]:
    """Synthesize quantitative comparison across the three CM-4 design paradigms."""
    n500 = next((row for row in by_n if row["n"] == 500), by_n[-1])
    pt500 = n500["prompt_tokens"]
    return {
        "options": list(CM4_DESIGN_OPTIONS),
        "quantitative_summary": {
            "largest_n_tested": n500["n"],
            "in_prompt_root_tokens_at_max_n": pt500["in_prompt_tokens"],
            "repl_classify_root_tokens_at_max_n": pt500["repl_classify_tokens"],
            "repl_retrieval_root_tokens_at_max_n": pt500["repl_retrieval_tokens"],
            "classify_root_token_reduction_pct_at_max_n": pt500["classify_pct_reduction"],
            "retrieval_root_token_reduction_pct_at_max_n": pt500["retrieval_pct_reduction"],
            "jev_value_only_prompt_token_reduction_pct_per_item": jev_overhead[
                "prompt_token_reduction_pct"
            ],
            "deterministic_route_classify_items_per_sec_at_max_n": n500["route_classify"][
                "items_per_sec"
            ],
            "deterministic_risk_bands_items_per_sec_at_max_n": n500["risk_bands"]["items_per_sec"],
            "deterministic_q_scores_items_per_sec_at_max_n": n500["q_scores"]["items_per_sec"],
        },
        "recommendation": (
            "Keep ORCHESTRATOR_REPL_CLASSIFY default-off until S4/operator clearance; "
            "when enabled, prefer REPL-retrieval deterministic classifiers (route_classify, "
            "risk_bands, q_scores) for orchestrator routing/risk/Q axes (0 LLM calls, O(1) root "
            "prompt) and Jev value_only=True classify() only for custom label taxonomies where "
            "deterministic rules do not apply."
        ),
    }


def run_cm4_benchmark(
    ns: Sequence[int] = NS_DEFAULT,
    *,
    seed: int = 42,
    qwen_tokenizer_path: Path = DEFAULT_QWEN3_TOKENIZER,
) -> dict[str, Any]:
    """Run the complete reproducible offline CM-4 evaluation across N in {20, 100, 500}."""
    tok_meta, count_primary, count_secondary = load_token_counters(qwen_tokenizer_path)

    jev_overhead = measure_jev_prompt_overhead(count_primary, count_secondary)
    cap_checks = verify_cm4_caps()

    by_n: list[dict[str, Any]] = [
        _benchmark_single_n(
            int(n),
            seed=seed,
            count_primary=count_primary,
            count_secondary=count_secondary,
        )
        for n in ns
    ]

    design_eval = evaluate_cm4_design_options(by_n, jev_overhead)
    return {
        "experiment": "CM-4 offline Jev-techniques + REPL-retrieval vs in-prompt evaluation",
        "flag": cm.ENV_CLASSIFY,
        "flag_default": False,
        "seed": int(seed),
        "ns": [int(n) for n in ns],
        "tokenizer": tok_meta,
        "jev_typed_decision_overhead": jev_overhead,
        "cap_enforcement": cap_checks,
        "by_n": by_n,
        "design_evaluation": design_eval,
        "all_checks_passed": bool(
            cap_checks["all_caps_verified"] and all(row["all_schemas_stable"] for row in by_n)
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run offline CM-4 evaluation across N={20,100,500}.")
    ap.add_argument("--ns", default="20,100,500", help="Comma-separated N values.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic corpus seed.")
    ap.add_argument("--out", help="Optional output JSON file path.")
    args = ap.parse_args(argv)
    ns = [int(x) for x in args.ns.split(",") if x.strip()]
    report = run_cm4_benchmark(ns=ns, seed=args.seed)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
