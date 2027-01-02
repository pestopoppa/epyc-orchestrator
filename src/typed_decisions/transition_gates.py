"""Native KnowLine 1-token transition gates (fail-open)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import re
import time
from typing import Any

from src.typed_decisions.predispatch_classifier import (
    DM_FAST_WORKER_DEFAULT_THRESHOLD,
    DM_LORA_V3_FAST_WORKER_GATE,
    DM_LORA_V4_FAST_WORKER_GATE,
    DM_LORA_V5_FAST_WORKER_GATE,
    DM_LORA_V5_POST_SPECIALIST_THRESHOLD,
    DM_LORA_V6_FAST_WORKER_GATE,
    active_dm_lora_temperatures,
    calibrate_probs_temperature,
    dm_lora_v3_profile_active,
    dm_lora_v4_profile_active,
    dm_lora_v5_profile_active,
    dm_lora_v6_profile_active,
)
from src.typed_decisions.mobius_client import (
    MOBIUS_FLASH_V6_FAST_WORKER_GATE,
    MOBIUS_FLASH_V6_POST_SPECIALIST_THRESHOLD,
    MobiusDecisionClient,
    mobius_llamacpp_backend_active,
    resolve_mobius_dm_url,
)
from src.typed_decisions.types import Question, QuestionKind

POST_FRONTDOOR_QUESTIONS: tuple[Question, ...] = (
    Question(
        id="decision",
        kind=QuestionKind.CHOICE,
        text=(
            "Given the request, frontdoor candidate answer, and confidence signals, "
            "should the answer be accepted or escalated to a stronger model?"
        ),
        options=("accept", "escalate"),
        option_descriptions=(
            "Candidate answer is correct and complete; return it directly.",
            "Candidate answer is likely wrong, incomplete, or uncertain; escalate.",
        ),
    ),
)

POST_SPECIALIST_QUESTIONS: tuple[Question, ...] = (
    Question(
        id="decision",
        kind=QuestionKind.CHOICE,
        text=(
            "Given the request and specialist candidate answer, should the answer "
            "be finalized or sent back for reinvestigation?"
        ),
        options=("finalize", "reinvestigate"),
        option_descriptions=(
            "Specialist answer is correct and ready to finalize.",
            "Specialist answer has errors or gaps and should be reinvestigated.",
        ),
    ),
)

FAST_WORKER_GATE_QUESTIONS: tuple[Question, ...] = (
    Question(
        id="decision",
        kind=QuestionKind.CHOICE,
        text="Should this request be routed to worker_fast?",
        options=("yes", "no"),
        option_descriptions=(
            "Use worker_fast for this request.",
            "Continue through the standard routing path.",
        ),
    ),
)

_MODES = ("off", "shadow", "enforce")
def _mode(name: str, default: str = "off") -> str:
    raw = os.environ.get(name, default).strip().lower()
    return raw if raw in _MODES else "off"


def _float_env(name: str, default: float, lo: float, hi: float) -> float:
    try:
        v = float(os.environ.get(name, default))
    except ValueError:
        v = default
    if not math.isfinite(v):
        v = default
    return min(hi, max(lo, v))


def post_frontdoor_gate_mode() -> str:
    return _mode("ORCHESTRATOR_DM_POST_FRONTDOOR_GATE")


def post_specialist_gate_mode() -> str:
    return _mode("ORCHESTRATOR_DM_POST_SPECIALIST_GATE")


def _fast_worker_gate_defaults() -> tuple[str, float]:
    if mobius_llamacpp_backend_active():
        return MOBIUS_FLASH_V6_FAST_WORKER_GATE
    if dm_lora_v6_profile_active():
        return DM_LORA_V6_FAST_WORKER_GATE
    if dm_lora_v5_profile_active():
        return DM_LORA_V5_FAST_WORKER_GATE
    if dm_lora_v4_profile_active():
        return DM_LORA_V4_FAST_WORKER_GATE
    if dm_lora_v3_profile_active():
        return DM_LORA_V3_FAST_WORKER_GATE
    return "off", DM_FAST_WORKER_DEFAULT_THRESHOLD


def fast_worker_gate_mode() -> str:
    mode, _ = _fast_worker_gate_defaults()
    return _mode("ORCHESTRATOR_DM_FAST_WORKER_GATE", mode)


def fast_worker_gate_threshold() -> float:
    _, threshold = _fast_worker_gate_defaults()
    return _float_env("ORCHESTRATOR_DM_FAST_WORKER_THRESHOLD", threshold, 0.05, 0.99)


def fast_worker_gate_max_chars() -> int:
    try:
        value = int(os.environ.get("ORCHESTRATOR_DM_FAST_WORKER_MAX_CHARS", "12000"))
    except ValueError:
        value = 12000
    return min(32768, max(512, value))


_FAST_WORKER_CODE_TASK = re.compile(
    r"```|^\s*(?:def|class)\s+\w+|^\s*(?:import\s+\w+|from\s+[\w.]+\s+import\b)"
    r"|\bcode[\s_-]+verifier\b"
    r"|\bwhat\s+does\s+the\s+following\s+(?:\w+\s+){0,3}code\s+(?:print|output|return)"
    r"|\bimplement\s+(?:\w+\s+){0,6}(?:algorithm|heap|tree|graph|trie|cache|sort|search|parser|"
    r"compiler|function|class|solution)\b"
    r"|\b(?:dataframe|pandas|numpy)\b|\bunit\s+tests?\b|\btracebacks?\b|\bstack\s+traces?\b"
    r"|\bstd(?:in|out)\b|\bstandard\s+(?:input|output)\b|\btime\s+limit\b"
    r"|\b(?:write|generate|fix)\s+(?:\w+\s+){0,3}(?:code|function|program|script)\b"
    r"|\bdijkstra\b",
    re.IGNORECASE | re.MULTILINE,
)
_FAST_WORKER_MULTIDOC = re.compile(
    r"\b(?:document|passage|source)\s+(?:[2-9]|[1-9][0-9]+)\s*:"
    r"|\bhotpotqa\b|\b(?:multi|cross)[\s_-]+(?:hop|document|passage|source)s?\b",
    re.IGNORECASE,
)
_FAST_WORKER_HEADING = re.compile(r"^\s{0,3}#{2,3}\s+\S", re.MULTILINE)


def fast_worker_input_block_reason(prompt: str, context: str = "") -> str | None:
    """Surgical block: coding tasks and multi-document/multi-hop bridge tasks only.

    Single-passage long context and math stay eligible for the 1.2B fast worker.
    """
    text = f"{prompt}\n{context}"
    if _FAST_WORKER_CODE_TASK.search(text):
        return "code_task"
    if _FAST_WORKER_MULTIDOC.search(text):
        return "multi_document"
    if len(prompt) + len(context) >= 2000 and len(_FAST_WORKER_HEADING.findall(text)) >= 2:
        return "multi_document"
    return None


def post_frontdoor_threshold() -> float:
    return _float_env("ORCHESTRATOR_DM_POST_FRONTDOOR_THRESHOLD", 0.62, 0.05, 0.99)


def post_specialist_threshold() -> float:
    if mobius_llamacpp_backend_active():
        default = MOBIUS_FLASH_V6_POST_SPECIALIST_THRESHOLD
    else:
        default = DM_LORA_V5_POST_SPECIALIST_THRESHOLD if dm_lora_v5_profile_active() else 0.78
    return _float_env("ORCHESTRATOR_DM_POST_SPECIALIST_THRESHOLD", default, 0.05, 0.99)


def post_frontdoor_arch_threshold() -> float:
    return _float_env("ORCHESTRATOR_DM_POST_FRONTDOOR_ARCH_THRESHOLD", 0.85, 0.50, 0.99)


def post_specialist_max_busy() -> int:
    try:
        value = int(os.environ.get("ORCHESTRATOR_DM_POST_SPECIALIST_MAX_BUSY", "3"))
    except ValueError:
        value = 3
    return min(5, max(1, value))


def dm_lora_temperature() -> float:
    return _float_env("ORCHESTRATOR_DM_LORA_TEMPERATURE", 2.12, 0.5, 10.0)


def _profile_temperature(edge: str) -> float:
    return active_dm_lora_temperatures().get(edge, dm_lora_temperature())


def post_frontdoor_temperature() -> float:
    return _float_env(
        "ORCHESTRATOR_DM_POST_FRONTDOOR_TEMPERATURE", _profile_temperature("post_frontdoor"), 0.25, 10.0
    )


def post_specialist_temperature() -> float:
    return _float_env(
        "ORCHESTRATOR_DM_POST_SPECIALIST_TEMPERATURE", _profile_temperature("post_specialist"), 0.25, 10.0
    )


def fast_worker_gate_temperature() -> float:
    return _float_env(
        "ORCHESTRATOR_DM_FAST_WORKER_TEMPERATURE", _profile_temperature("fast_worker_gate"), 0.25, 10.0
    )


@dataclass
class TransitionGateResult:
    edge: str
    mode: str
    decision: str
    should_escalate: bool
    p_escalate: float
    raw_p_escalate: float
    threshold: float
    temperature: float
    elapsed_ms: float
    reason: str
    error: str | None = None


def _head_tail(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + " ... " + text[-half:]


def _render_binary_native_prompt(state_json: str, question: Question) -> str:
    """Exact native prompt (TD-29 keys A/B, ID_ONLY cue) for one binary question."""
    from src.typed_decisions import native

    class _Keyed(native._NativeQuestion):  # type: ignore[misc]
        @property
        def keys(self) -> tuple[str, ...]:  # type: ignore[override]
            return ("A", "B")

    item = _Keyed(question=question, candidates=())
    prompt = native.build_native_prompt(state_json, [item], header=False)
    return prompt + f"\n{question.id}: "


def _query_direct_binary_logprobs(
    url: str, prompt: str, timeout_s: float
) -> tuple[float, float] | None:
    scores = _query_direct_key_logprobs(url, prompt, timeout_s, ("A", "B"))
    return (scores[0], scores[1]) if scores is not None else None


def _query_direct_key_logprobs(
    url: str, prompt: str, timeout_s: float, keys: tuple[str, ...]
) -> tuple[float, ...] | None:
    """One /completion call for pre-sampler logprobs in candidate key order."""
    try:
        import httpx

        payload = {
            "prompt": prompt,
            "n_predict": 1,
            "temperature": 0.0,
            "n_probs": 16,
            "post_sampling_probs": False,
            "cache_prompt": True,
        }
        resp = httpx.post(f"{url.rstrip('/')}/completion", json=payload, timeout=timeout_s)
        resp.raise_for_status()
        entries = resp.json()["completion_probabilities"][0]
        tops = entries.get("top_logprobs")
        if tops is None:
            tops = entries.get("probs") or []
        found: dict[str, float] = {}
        allv: list[float] = []
        for t in tops:
            tok = str(t.get("token", "")).strip()
            lp = t.get("logprob")
            if lp is None:
                prob = t.get("prob")
                lp = math.log(prob) if prob and prob > 0 else None
            if lp is None or not math.isfinite(float(lp)):
                continue
            lp = float(lp)
            allv.append(lp)
            if tok in keys:
                found[tok] = max(lp, found.get(tok, -math.inf))
        if not found:
            return None
        floor = min(allv) - 2.0
        return tuple(found.get(key, floor) for key in keys)
    except Exception:
        return None


def _softmax_binary_logprobs(
    lp_safe: float, lp_esc: float, temperature: float
) -> tuple[float, float]:
    """(raw_p_esc at T=1, calibrated p_esc at T=temperature)."""

    def _p(t: float) -> float:
        d = (lp_esc - lp_safe) / t
        return 1.0 / (1.0 + math.exp(-d)) if d > -700 else 0.0

    return _p(1.0), _p(max(temperature, 1e-6))


def _run_gate(
    *,
    edge: str,
    mode: str,
    questions: tuple[Question, ...],
    state: dict[str, Any],
    esc_label: str,
    safe_label: str,
    threshold: float,
    timeout_s: float,
    client: Any,
    temperature: float | None = None,
) -> TransitionGateResult:
    started = time.monotonic()
    if temperature is None:
        temperature = dm_lora_temperature()
    try:  # default-off, fail-open ARC shadow receipt; never mutates the gate decision
        from src.routing.decoupled_utility import CapabilityEstimate, decoupled_cost_utility_enabled
        if decoupled_cost_utility_enabled():
            from src.routing.arc_shadow_contract import emit_arc_utility_shadow_receipt as _arc
            _arc(phase=f"transition:{edge}", decision_id=f"{edge}:{id(state)}", requested_role="frontdoor",
                 selected_role="frontdoor", executing_role="frontdoor", prompt_tokens=len(str(state)) // 4,
                 capabilities={"frontdoor": CapabilityEstimate(1.0)})
    except Exception:  # noqa: BLE001
        pass
    state_json = json.dumps(
        {k: v for k, v in state.items() if v is not None}, sort_keys=True, separators=(",", ":")
    )
    try:
        from src.typed_decisions.native import PrefixCachedSidecar, run_typed_decisions_native
        from src.typed_decisions.sidecar_profiles import KNOWLINE4B_PROFILE

        q0 = questions[0]
        if client is None and mobius_llamacpp_backend_active():
            mc = MobiusDecisionClient(resolve_mobius_dm_url(), timeout_s=timeout_s)
            res = mc.decide_raw(state_json, questions, True, {q0.id: temperature})[q0.id]
            raw = res.raw_probabilities.get(esc_label, 0.0)
            p = res.calibrated_probabilities.get(esc_label, 0.0)
            esc = p >= threshold
            return TransitionGateResult(
                edge=edge,
                mode=mode,
                decision=esc_label if esc else safe_label,
                should_escalate=esc,
                p_escalate=p,
                raw_p_escalate=raw,
                threshold=threshold,
                temperature=temperature,
                elapsed_ms=(time.monotonic() - started) * 1000.0,
                reason="threshold_met" if esc else "below_threshold",
            )

        if client is None and esc_label in q0.options:
            prompt = _render_binary_native_prompt(state_json, q0)
            lps = _query_direct_binary_logprobs(
                KNOWLINE4B_PROFILE.resolved_url(), prompt, timeout_s
            )
            if lps is not None:
                esc_i = q0.options.index(esc_label)
                lp_esc, lp_safe = lps[esc_i], lps[1 - esc_i]
                raw, p = _softmax_binary_logprobs(lp_safe, lp_esc, temperature)
                esc = p >= threshold
                return TransitionGateResult(
                    edge=edge,
                    mode=mode,
                    decision=esc_label if esc else safe_label,
                    should_escalate=esc,
                    p_escalate=p,
                    raw_p_escalate=raw,
                    threshold=threshold,
                    temperature=temperature,
                    elapsed_ms=(time.monotonic() - started) * 1000.0,
                    reason="threshold_met" if esc else "below_threshold",
                )

        c = client or PrefixCachedSidecar(KNOWLINE4B_PROFILE.resolved_url(), timeout_s=timeout_s)
        result = run_typed_decisions_native(
            c,
            state=state_json,
            questions=questions,
            role=KNOWLINE4B_PROFILE.role,
            tokenize_fn=c.tokenize,
            header=False,
        )
        if result.failures or not result.decisions:
            raise ValueError("native decision failure")
        probs = getattr(result.decisions[0], "probabilities", None) or {}
        probs = {str(k): float(v) for k, v in probs.items()}
        cal = calibrate_probs_temperature(probs, temperature)
        p = cal.get(esc_label, 0.0)
        raw = probs.get(esc_label, 0.0)
        esc = p >= threshold
        return TransitionGateResult(
            edge=edge,
            mode=mode,
            decision=esc_label if esc else safe_label,
            should_escalate=esc,
            p_escalate=p,
            raw_p_escalate=raw,
            threshold=threshold,
            temperature=temperature,
            elapsed_ms=(time.monotonic() - started) * 1000.0,
            reason="threshold_met" if esc else "below_threshold",
        )
    except Exception as exc:  # fail-open
        return TransitionGateResult(
            edge=edge,
            mode=mode,
            decision=safe_label,
            should_escalate=False,
            p_escalate=0.0,
            raw_p_escalate=0.0,
            threshold=threshold,
            temperature=temperature,
            elapsed_ms=(time.monotonic() - started) * 1000.0,
            reason="error_fail_open",
            error=str(exc),
        )


def _v7_gate_result(v7_dec: Any, *, edge: str, mode: str, esc: str, safe: str, t0: float) -> TransitionGateResult:
    """Map a DM-LoRA v7 utility decision into a TransitionGateResult."""
    escalate = bool(v7_dec.should_escalate)
    p_esc = max(0.0, min(1.0, 1.0 - float(v7_dec.p_verdict_correct)))
    action = "escalate" if escalate else "accept"
    return TransitionGateResult(
        edge=edge,
        mode=mode,
        decision=esc if escalate else safe,
        should_escalate=(mode == "enforce" and escalate),
        p_escalate=p_esc,
        raw_p_escalate=p_esc,
        threshold=0.5,
        temperature=1.0,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        reason=f"dm_v7:{action}:{(v7_dec.target_role if escalate else '') or 'none'}",
    )


def evaluate_post_frontdoor_gate(
    *,
    request_text: str,
    candidate_answer: str,
    uncertainty_score: float | None = None,
    mean_logprob: float | None = None,
    min_logprob: float | None = None,
    tokens_generated: int | None = None,
    difficulty_band: str | None = None,
    factual_risk_band: str | None = None,
    active_requests: int | None = None,
    timeout_s: float = 1.5,
    client: Any = None,
    routing_effort: str | None = None,
    confidence: float | None = None,
) -> TransitionGateResult | None:
    from src.routing.effort_controller import apply_threshold_delta, resolve_effort_profile

    profile = resolve_effort_profile(routing_effort)
    mode = post_frontdoor_gate_mode()
    if mode == "off":
        return None
    from src.typed_decisions.utility_router_v7 import dm_v7_utility_router_enabled, evaluate_v7_post_frontdoor

    if dm_v7_utility_router_enabled():
        _t0 = time.perf_counter()
        v7_dec = evaluate_v7_post_frontdoor(prompt=request_text, answer=candidate_answer, client=client)
        if v7_dec is not None:
            return _v7_gate_result(
                v7_dec, edge="post_frontdoor", mode=mode, esc="escalate", safe="accept", t0=_t0
            )
    state = {
        "request": _head_tail(request_text, 800),
        "candidate_answer": _head_tail(candidate_answer, 400),
        "answer_chars": len(candidate_answer),
        "uncertainty_score": uncertainty_score,
        "mean_logprob": mean_logprob,
        "min_logprob": min_logprob,
        "tokens_generated": tokens_generated,
        "difficulty_band": difficulty_band,
        "factual_risk_band": factual_risk_band,
        "active_requests": active_requests,
    }
    if confidence is not None:
        state["confidence"] = confidence
    return _run_gate(
        edge="post_frontdoor",
        mode=mode,
        questions=POST_FRONTDOOR_QUESTIONS,
        state=state,
        esc_label="escalate",
        safe_label="accept",
        threshold=apply_threshold_delta(
            post_frontdoor_threshold(), profile.post_frontdoor_threshold_delta
        ),
        temperature=post_frontdoor_temperature(),
        timeout_s=timeout_s,
        client=client,
    )


def evaluate_post_specialist_gate(
    *,
    request_text: str,
    candidate_answer: str,
    specialist: str = "coder_escalation",
    difficulty_band: str | None = None,
    factual_risk_band: str | None = None,
    active_requests: int | None = None,
    timeout_s: float = 1.5,
    client: Any = None,
    routing_effort: str | None = None,
) -> TransitionGateResult | None:
    from src.routing.effort_controller import apply_threshold_delta, resolve_effort_profile

    profile = resolve_effort_profile(routing_effort)
    mode = post_specialist_gate_mode()
    if mode == "off":
        return None
    from src.typed_decisions.utility_router_v7 import dm_v7_utility_router_enabled, evaluate_v7_post_specialist

    if dm_v7_utility_router_enabled():
        _t0 = time.perf_counter()
        v7_dec = evaluate_v7_post_specialist(
            prompt=request_text, executing_role=specialist, answer=candidate_answer, client=client
        )
        if v7_dec is not None:
            return _v7_gate_result(
                v7_dec, edge="post_specialist", mode=mode, esc="reinvestigate", safe="finalize", t0=_t0
            )
    state = {
        "request": _head_tail(request_text, 800),
        "candidate_answer": _head_tail(candidate_answer, 400),
        "answer_chars": len(candidate_answer),
        "specialist": specialist,
        "difficulty_band": difficulty_band,
        "factual_risk_band": factual_risk_band,
        "active_requests": active_requests,
    }
    return _run_gate(
        edge="post_specialist",
        mode=mode,
        questions=POST_SPECIALIST_QUESTIONS,
        state=state,
        esc_label="reinvestigate",
        safe_label="finalize",
        threshold=apply_threshold_delta(
            post_specialist_threshold(), profile.post_specialist_threshold_delta
        ),
        temperature=post_specialist_temperature(),
        timeout_s=timeout_s,
        client=client,
    )


def evaluate_fast_worker_gate(
    *,
    request_text: str,
    context_text: str = "",
    timeout_s: float = 1.5,
    client: Any = None,
) -> TransitionGateResult | None:
    mode = fast_worker_gate_mode()
    if mode == "off":
        return None
    threshold = fast_worker_gate_threshold()
    temperature = fast_worker_gate_temperature()
    if reason := fast_worker_input_block_reason(request_text, context_text):
        return TransitionGateResult(
            edge="fast_worker_gate",
            mode=mode,
            decision="no",
            should_escalate=False,
            p_escalate=0.0,
            raw_p_escalate=0.0,
            threshold=threshold,
            temperature=temperature,
            elapsed_ms=0.0,
            reason=reason,
        )
    state = {
        "request": _head_tail(request_text, 800),
        "context": _head_tail(context_text or "", 200),
        "request_chars": len(request_text),
        "context_chars": len(context_text or ""),
    }
    return _run_gate(
        edge="fast_worker_gate",
        mode=mode,
        questions=FAST_WORKER_GATE_QUESTIONS,
        state=state,
        esc_label="yes",
        safe_label="no",
        threshold=threshold,
        temperature=temperature,
        timeout_s=timeout_s,
        client=client,
    )
