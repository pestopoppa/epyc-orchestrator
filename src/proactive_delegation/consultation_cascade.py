"""Tier-2-first structured consultation for long direct requests."""

from __future__ import annotations

import json
from src.api.routes.chat_pipeline.adoption import adopt_upgrade
import logging
import os
import re
import time
from dataclasses import dataclass

from src.proactive_delegation.compressed_consultation import (
    build_distillation_prompt,
    parse_and_validate_brief,
    should_escalate_to_tier3,
)

from src.backends.repl_thinking_budget import split_orphan_think
from src.env_parsing import env_int

log = logging.getLogger(__name__)
DEFAULT_CASCADE_MIN_CHARS = 12000
TIER3_REASONING_BUDGET_TOKENS = 1536


SEED_SCHEMA = {
    "type": "object",
    "properties": {
        "constraints": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        "key_facts": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        "strategy": {"type": "string"},
    },
    "required": ["constraints", "key_facts", "strategy"],
    "additionalProperties": False,
}
DISTILLATION_SCHEMA = {
    "type": "object",
    "properties": {
        "key_facts": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
        "summary": {"type": "string"},
    },
    "required": ["key_facts", "summary"],
    "additionalProperties": False,
}


def _typed_frontdoor(llm_call_fn, prompt, schema, typed_prompt, **kwargs):
    """Use a compact schema where supported, retaining legacy text on failure."""
    if os.getenv("ORCHESTRATOR_CASCADE_TYPED_SCHEMA", "1").strip() == "0":
        return llm_call_fn(prompt, **kwargs), None
    try:
        output = llm_call_fn(typed_prompt, json_schema=schema, **kwargs)
    except Exception as exc:
        if not isinstance(exc, TypeError) and not any(
            word in str(exc).lower() for word in ("json_schema", "schema", "unsupported")
        ):
            raise
        log.debug("Frontdoor schema rejected; using legacy text", exc_info=True)
        return llm_call_fn(prompt, **kwargs), None
    try:
        data = json.loads(split_orphan_think(output)[1].strip())
        if not isinstance(data, dict) or set(data) != set(schema["required"]):
            raise ValueError("Invalid object fields")
        for key, spec in schema["properties"].items():
            value = data[key]
            if spec["type"] == "string":
                valid = isinstance(value, str)
            else:
                valid = (
                    isinstance(value, list)
                    and len(value) <= spec["maxItems"]
                    and all(isinstance(item, str) for item in value)
                )
            if not valid:
                raise ValueError("Invalid field type")
        return output, data
    except (ValueError, TypeError):
        log.debug("Invalid frontdoor JSON; using legacy text", exc_info=True)
        return output, None


def prepend_initial_analysis(llm_call_fn, prompt: str) -> str:
    """Optionally seed an architect call; failed setup leaves the prompt intact."""
    if os.getenv("ORCHESTRATOR_ARCHITECT_FRONTDOOR_SEED", "0").strip().lower() not in {
        "1",
        "true",
        "on",
    }:
        return prompt
    try:
        seed, data = _typed_frontdoor(
            llm_call_fn,
            "Give terse initial analysis only, under these headings: Core constraints; "
            "Key given facts; Candidate strategy. Do not eliminate options or solve fully.\n\n"
            + prompt,
            SEED_SCHEMA,
            "Return JSON with constraints (up to 4 strings), key_facts (up to 4 strings: objective given facts/variables only, never eliminate options), "
            "and strategy (string). Give terse initial analysis; do not solve fully.\n\n" + prompt,
            role="frontdoor",
            max_tokens=320,
            enable_thinking=False,
            reasoning_budget_tokens=0,
        )
        if data is not None:
            seed = (
                f"Constraints: {'; '.join(data['constraints'])}\n"
                f"Key facts: {'; '.join(data['key_facts'])}\n"
                f"Strategy: {data['strategy']}"
            )
        else:
            seed = split_orphan_think(seed)[1].strip()
            if seed.lstrip().startswith("{"):
                return prompt  # truncated/broken JSON: fail open
    except Exception:
        log.debug("Frontdoor initial analysis failed", exc_info=True)
        return prompt
    return f"[Initial Analysis]\n{seed}\n[/Initial Analysis]\n\n{prompt}" if seed else prompt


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
        and os.getenv("ORCHESTRATOR_CONSULT_CASCADE", "0").strip().lower() in {"1", "true", "on"}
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
    tier3_reasoning_budget: int | None = None,
    n_tokens: int = 3072,
) -> ConsultationCascadeResult:
    start = time.perf_counter()
    if tier3_reasoning_budget is None:
        tier3_reasoning_budget = env_int(
            "ORCHESTRATOR_CONSULT_CASCADE_TIER3_REASONING_BUDGET_TOKENS",
            max(TIER3_REASONING_BUDGET_TOKENS, n_tokens - 512),
        )

    def architect_call(architect_prompt):
        try:
            output = llm_call_fn(
                architect_prompt,
                role="architect_general",
                max_tokens=n_tokens,
                enable_thinking=True,
                reasoning_effort=20,
                reasoning_budget_tokens=tier3_reasoning_budget,
            )
            return split_orphan_think(output)[1].strip()
        except Exception:
            log.warning("Architect consultation failed", exc_info=True)
            raise

    raw_context, question = split_context_and_question(prompt)
    t1_start = time.perf_counter()
    try:
        t1_out, data = _typed_frontdoor(
            llm_call_fn,
            build_distillation_prompt(raw_context, question),
            DISTILLATION_SCHEMA,
            "Return JSON with key_facts (up to 6 strings) and summary (string). "
            "Copy exact identifiers, flags, paths, and numbers verbatim.\n"
            f"Context:\n{raw_context}\nQuestion:\n{question}",
            role="frontdoor",
            max_tokens=400,
            enable_thinking=False,
            reasoning_budget_tokens=0,
        )
    except Exception:
        t1_wall = time.perf_counter() - t1_start
        t3_start = time.perf_counter()
        answer = architect_call(prompt)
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
            time.perf_counter() - t3_start,
            time.perf_counter() - start,
        )
    t1_wall = time.perf_counter() - t1_start
    if data is not None:
        t1_out = json.dumps(
            {"problem_statement": data["summary"] + "\nKey facts: " + "; ".join(data["key_facts"])}
        )
    brief = parse_and_validate_brief(t1_out, raw_context, question, max_chars=max_brief_chars)
    rendered = brief.render_for_architect(max_chars=max_brief_chars)
    arch_prompt = (
        f"{rendered}\n\nAnswer the question concisely, preserving all exact identifiers, "
        f"flags, paths, and numbers verbatim.\n\n[Original Question]\n{question}"
    )
    t2_start = time.perf_counter()
    try:
        t2_out = split_orphan_think(
            llm_call_fn(
                arch_prompt,
                role="coder_escalation",
                max_tokens=512,
                enable_thinking=False,
                reasoning_budget_tokens=0,
            )
        )[1].strip()
    except Exception:
        log.warning("Specialist consultation failed; escalating", exc_info=True)
        t2_out = ""
    t2_wall = time.perf_counter() - t2_start
    escalate = should_escalate_to_tier3(brief, tier2_answer=t2_out) or not t2_out
    t3_wall = 0.0
    history = ["frontdoor", "coder_escalation"]
    role = "coder_escalation"
    answer = t2_out
    if escalate:
        t3_start = time.perf_counter()
        history.append("architect_general")
        try:
            arch_out = architect_call(f"{arch_prompt}\n\n[Original Prompt]\n{prompt}")
            answer, role, _ = adopt_upgrade(t2_out, role, arch_out, "architect_general")
        except Exception:
            if not t2_out:
                raise
            # Retain the specialist answer and its producer if the architect is unavailable.
        t3_wall = time.perf_counter() - t3_start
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
