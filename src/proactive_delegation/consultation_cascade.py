"""Tier-2-first structured consultation for long direct requests."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass

from src.proactive_delegation.compressed_consultation import (
    build_distillation_prompt,
    parse_and_validate_brief,
    should_escalate_to_tier3,
)

DEFAULT_CASCADE_MIN_CHARS = 12000
TIER3_REASONING_BUDGET_TOKENS = 160


@dataclass
class ConsultationCascadeResult:
    answer: str
    resolved_by: str
    escalated_to_tier3: bool
    role_history: list[str]
    brief_chars: int
    backfilled_anchors_count: int
    prompt_chars_in: int
    tier1_wall_s: float
    tier2_wall_s: float
    tier3_wall_s: float
    total_wall_s: float


def should_use_consultation_cascade(
    role: str, prompt: str, *, real_mode: bool, escalation_compression: bool
) -> bool:
    try:
        minimum = int(
            os.getenv("ORCHESTRATOR_CONSULT_CASCADE_MIN_CHARS", DEFAULT_CASCADE_MIN_CHARS)
        )
    except ValueError:
        minimum = DEFAULT_CASCADE_MIN_CHARS
    return (
        real_mode
        and escalation_compression
        and role == "architect_general"
        and len(prompt) >= minimum
        and os.getenv("ORCHESTRATOR_CONSULT_CASCADE", "0").strip().lower()
        in {"1", "true", "on"}
    )


def split_context_and_question(prompt: str) -> tuple[str, str]:
    matches = list(re.finditer(r"(?im)^\s*question\s*:\s*", prompt))
    if matches:
        match = matches[-1]
        return prompt[: match.start()].strip(), prompt[match.end() :].strip()
    parts = re.split(r"\n\s*\n", prompt.strip())
    return "\n\n".join(parts[:-1]).strip(), parts[-1].strip()


def run_tier2_first_consultation(
    llm_call_fn,
    prompt: str,
    *,
    max_brief_chars: int = 1200,
    tier3_reasoning_budget: int = TIER3_REASONING_BUDGET_TOKENS,
) -> ConsultationCascadeResult:
    start = time.perf_counter()
    raw_context, question = split_context_and_question(prompt)
    t1_start = time.perf_counter()
    try:
        t1_out = llm_call_fn(
            build_distillation_prompt(raw_context, question),
            role="frontdoor",
            max_tokens=400,
            enable_thinking=False,
            reasoning_budget_tokens=0,
        )
    except Exception:
        t1_wall = time.perf_counter() - t1_start
        t3_start = time.perf_counter()
        answer = llm_call_fn(
            prompt,
            role="architect_general",
            max_tokens=1024,
            enable_thinking=True,
            reasoning_effort=20,
            reasoning_budget_tokens=tier3_reasoning_budget,
        ).strip()
        t3_wall = time.perf_counter() - t3_start
        return ConsultationCascadeResult(
            answer,
            "architect_general",
            True,
            ["frontdoor", "architect_general"],
            0,
            0,
            len(prompt),
            t1_wall,
            0.0,
            t3_wall,
            time.perf_counter() - start,
        )
    t1_wall = time.perf_counter() - t1_start
    brief = parse_and_validate_brief(t1_out, raw_context, question, max_chars=max_brief_chars)
    rendered = brief.render_for_architect(max_chars=max_brief_chars)
    arch_prompt = (
        f"{rendered}\n\nAnswer the question concisely, preserving all exact identifiers, "
        "flags, paths, and numbers verbatim."
    )
    t2_start = time.perf_counter()
    t2_out = llm_call_fn(
        arch_prompt,
        role="coder_escalation",
        max_tokens=512,
        enable_thinking=False,
        reasoning_budget_tokens=0,
    )
    t2_wall = time.perf_counter() - t2_start
    escalate = should_escalate_to_tier3(brief, tier2_answer=t2_out) or not t2_out.strip()
    t3_wall = 0.0
    history = ["frontdoor", "coder_escalation"]
    role = "coder_escalation"
    answer = t2_out.strip()
    if escalate:
        t3_start = time.perf_counter()
        answer = llm_call_fn(
            arch_prompt,
            role="architect_general",
            max_tokens=1024,
            enable_thinking=True,
            reasoning_effort=20,
            reasoning_budget_tokens=tier3_reasoning_budget,
        ).strip()
        t3_wall = time.perf_counter() - t3_start
        role = "architect_general"
        history.append(role)
    return ConsultationCascadeResult(
        answer,
        role,
        escalate,
        history,
        len(rendered),
        len(brief.backfilled_anchors),
        len(prompt),
        t1_wall,
        t2_wall,
        t3_wall,
        time.perf_counter() - start,
    )
