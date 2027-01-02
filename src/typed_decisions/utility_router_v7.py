"""MOBIUS DM-LoRA v7 utility router (default-OFF).

``U(m | x, s) = P(pass | x, m) - lambda * E[T_live(m, s)]`` with capability
(calibrated ``cap_{role}`` heads) separated from live hardware cost (expected
output tokens from ``cost_{role}`` heads x live latency model). The 17-head
contract mirrors S4 ``colab_mobius_flash_dmlora_v7.py`` ``QUESTIONS``.

Every ``evaluate_*`` entry point returns ``None`` when the flag is off and fails
closed (``None`` + warning) on any calibration/transport/head problem so the
legacy router proceeds untouched.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.typed_decisions.mobius_client import (
    MobiusDecisionClient,
    MobiusQuestionResult,
)
from src.typed_decisions.types import Question, QuestionKind

logger = logging.getLogger(__name__)

ENV_DM_V7_UTILITY_ROUTER = "ORCHESTRATOR_DM_V7_UTILITY_ROUTER"
ENV_DM_V7_CALIBRATION_PATH = "ORCHESTRATOR_DM_V7_CALIBRATION_PATH"
ENV_DM_V7_LAMBDA = "ORCHESTRATOR_DM_V7_LAMBDA"
ENV_DM_V7_ESCALATION_MARGIN = "ORCHESTRATOR_DM_V7_ESCALATION_MARGIN"
DEFAULT_DM_V7_CALIBRATION_PATH = (
    "/mnt/raid0/llm/artifacts/mobius_flash_dmlora_v7/mobius_dm_v7_calibration.json"
)
DEFAULT_DM_V7_LAMBDA = 0.005
DM_V7_LAMBDA_BOUNDS = (0.0, 2.0)

DM_V7_ROLES = ("worker_fast", "frontdoor", "coder_escalation", "architect_general")
DM_V7_COST_BUCKETS = ("short", "med", "long", "xlong")
FORBIDDEN_FEATURES = frozenset(
    {"oracle", "oracle_role", "best_role", "gold", "gold_role", "label", "labels", "passing_roles"}
)

EDGE_PRE = "pre_routing_cap_cost"
EDGE_POST_FD = "post_frontdoor"
EDGE_POST_SPEC = "post_specialist"

_MODEL_NAMES = {
    "worker_fast": "LFM2.5-1.2B",
    "frontdoor": "Qwen4-35B-A3B",
    "coder_escalation": "orcarouter-27B",
    "architect_general": "DS41F-1214",
}
_YN = ("yes", "no")
_TIERS = ("simple_worker", "hard_code_math", "architect_consult", "uncertain")

# edge -> ordered {head_name: (options, instructions)}
_QDEFS: dict[str, dict[str, tuple[tuple[str, ...], str]]] = {
    EDGE_PRE: {
        **{
            f"cap_{r}": (
                _YN,
                f"Given the user request and its size/tier metadata, would {_MODEL_NAMES[r]} ({r}) "
                f"produce a passing answer on its own? P(pass | x, {_MODEL_NAMES[r]}).",
            )
            for r in DM_V7_ROLES
        },
        **{
            f"cost_{r}": (
                DM_V7_COST_BUCKETS,
                f"How many output tokens would {_MODEL_NAMES[r]} ({r}) generate to answer this request?",
            )
            for r in DM_V7_ROLES
        },
    },
    EDGE_POST_FD: {
        "verdict_correct": (
            _YN,
            "Given the request and the candidate answer, is the candidate answer correct?",
        ),
        "post_frontdoor": (
            ("accept", "escalate"),
            "Given the request and the frontdoor (Qwen4-35B-A3B) answer, accept it or escalate?",
        ),
        "rescue_coder_escalation": (
            _YN,
            f"Would escalating to {_MODEL_NAMES['coder_escalation']} (coder_escalation) rescue (fix) the current answer?",
        ),
        "rescue_architect_general": (
            _YN,
            f"Would escalating to {_MODEL_NAMES['architect_general']} (architect_general) rescue (fix) the current answer?",
        ),
    },
    EDGE_POST_SPEC: {
        "verdict_correct": (
            _YN,
            "Given the request and the candidate answer, is the candidate answer correct?",
        ),
        "post_specialist": (
            ("accept", "reinvestigate"),
            "Given the request, the executing specialist role and its answer, accept or reinvestigate?",
        ),
        "rescue_architect_general": (
            _YN,
            f"Would escalating to {_MODEL_NAMES['architect_general']} (architect_general) rescue (fix) the current answer?",
        ),
    },
}

DM_V7_HEADS = tuple(f"{edge}.{name}" for edge, qs in _QDEFS.items() for name in qs)


def head_options(head: str) -> tuple[str, ...]:
    edge, name = head.split(".", 1)
    return _QDEFS[edge][name][0]


def build_questions(edge: str) -> tuple[Question, ...]:
    return tuple(
        Question(id=name, kind=QuestionKind.CHOICE, text=text, options=opts)
        for name, (opts, text) in _QDEFS[edge].items()
    )


# ----------------------------------------------------------------- flags
def dm_v7_utility_router_enabled() -> bool:
    raw = os.environ.get(ENV_DM_V7_UTILITY_ROUTER, "").strip()
    if raw:
        return raw.lower() in ("1", "true", "yes", "on")
    cal = os.environ.get(ENV_DM_V7_CALIBRATION_PATH, "").strip() or DEFAULT_DM_V7_CALIBRATION_PATH
    try:
        return Path(cal).is_file()
    except OSError:
        return False


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "")
    if not raw.strip():
        return default
    try:
        v = float(raw)
    except ValueError:
        return default
    return v if math.isfinite(v) else default


def resolve_dm_v7_lambda(lam: float | None = None) -> float:
    v = _env_float(ENV_DM_V7_LAMBDA, DEFAULT_DM_V7_LAMBDA) if lam is None else float(lam)
    if not math.isfinite(v):
        v = DEFAULT_DM_V7_LAMBDA
    return max(DM_V7_LAMBDA_BOUNDS[0], min(DM_V7_LAMBDA_BOUNDS[1], v))


def resolve_dm_v7_margin(margin: float | None = None) -> float:
    return _env_float(ENV_DM_V7_ESCALATION_MARGIN, 0.0) if margin is None else float(margin)


# ----------------------------------------------------------------- states
def _compact(state: dict[str, Any]) -> str:
    leak = FORBIDDEN_FEATURES & state.keys()
    if leak:
        raise ValueError(f"oracle leak in v7 state: {sorted(leak)}")
    return json.dumps(
        {k: v for k, v in state.items() if v is not None}, sort_keys=True, separators=(",", ":")
    )


_PRE_PROMPT_MAX_CHARS = 2400
_PRE_CONTEXT_MAX_CHARS = 800
_POST_PROMPT_MAX_CHARS = 1600
_POST_ANSWER_MAX_CHARS = 1600


def _head_tail(text: str | None, max_chars: int) -> str:
    s = str(text or "")
    if len(s) <= max_chars:
        return s
    head = (max_chars * 2) // 3
    tail = max_chars - head - 7
    return f"{s[:head]}\n[...]\n{s[-tail:]}" if tail > 0 else s[:max_chars]


def build_pre_routing_state(
    prompt: str,
    *,
    context: str = "",
    prompt_chars: int | None = None,
    tier_hint: str | None = None,
) -> str:
    chars = len(prompt or "") + len(context or "") if prompt_chars is None else int(prompt_chars)
    return _compact(
        {
            "prompt": _head_tail(prompt, _PRE_PROMPT_MAX_CHARS),
            "context": _head_tail(context, _PRE_CONTEXT_MAX_CHARS) if context else None,
            "prompt_chars": chars,
            "tier": tier_hint,
        }
    )


def build_post_frontdoor_state(prompt: str, answer: str) -> str:
    return _compact(
        {
            "prompt": _head_tail(prompt, _POST_PROMPT_MAX_CHARS),
            "answer": _head_tail(answer, _POST_ANSWER_MAX_CHARS),
        }
    )


def build_post_specialist_state(prompt: str, executing_role: str, answer: str) -> str:
    return _compact(
        {
            "prompt": _head_tail(prompt, _POST_PROMPT_MAX_CHARS),
            "executing_role": executing_role,
            "answer": _head_tail(answer, _POST_ANSWER_MAX_CHARS),
        }
    )


# ----------------------------------------------------------------- calibration
@dataclass(frozen=True)
class MobiusV7Calibration:
    temperatures: dict[str, float]
    platt: dict[str, dict[str, float]]
    head_options: dict[str, tuple[str, ...]]
    cost_bucket_medians: dict[str, dict[str, float]]
    source_path: str = ""


_CAL_CACHE: dict[str, tuple[int, int, MobiusV7Calibration]] = {}


def _fin(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"non-finite/non-numeric {what}: {v!r}")
    return float(v)


def _parse_calibration(raw: Any, path: str) -> MobiusV7Calibration:
    if not isinstance(raw, dict):
        raise ValueError("v7 calibration must be a JSON object")
    temps_raw, platt_raw = raw.get("temperatures"), raw.get("platt", {})
    opts_raw, med_raw = raw.get("head_options"), raw.get("cost_bucket_medians")
    for name, val in (("temperatures", temps_raw), ("platt", platt_raw), ("head_options", opts_raw),
                      ("cost_bucket_medians", med_raw)):
        if not isinstance(val, dict):
            raise ValueError(f"v7 calibration missing {name}")
    temps = {}
    for k, v in temps_raw.items():
        t = _fin(v, f"temperature[{k}]")
        if t <= 0:
            raise ValueError(f"temperature[{k}] must be > 0")
        temps[str(k)] = t
    platt = {}
    for k, v in platt_raw.items():
        if not isinstance(v, dict) or "a" not in v or "b" not in v:
            raise ValueError(f"platt[{k}] needs a,b")
        platt[str(k)] = {"a": _fin(v["a"], f"platt[{k}].a"), "b": _fin(v["b"], f"platt[{k}].b")}
    opts = {}
    for k, v in opts_raw.items():
        if not isinstance(v, (list, tuple)) or not v or not all(isinstance(o, str) for o in v):
            raise ValueError(f"head_options[{k}] invalid")
        opts[str(k)] = tuple(v)
    medians = {}
    for role in DM_V7_ROLES:
        m = med_raw.get(role)
        if not isinstance(m, dict):
            raise ValueError(f"cost_bucket_medians missing role {role}")
        medians[role] = {b: _fin(m.get(b), f"median[{role}.{b}]") for b in DM_V7_COST_BUCKETS}
    return MobiusV7Calibration(temps, platt, opts, medians, path)


def load_mobius_v7_calibration(path: str | Path) -> MobiusV7Calibration:
    p = Path(path)
    try:
        resolved = str(p.resolve())
        st = p.stat()
    except OSError as exc:
        raise ValueError(f"v7 calibration unreadable: {exc}") from exc
    hit = _CAL_CACHE.get(resolved)
    if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
        return hit[2]
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"v7 calibration corrupt: {exc}") from exc
    cal = _parse_calibration(raw, resolved)
    _CAL_CACHE[resolved] = (st.st_mtime_ns, st.st_size, cal)
    return cal


def _softmax_list(vals: Sequence[float], temperature: float) -> list[float]:
    t = temperature if temperature and temperature > 0 else 1.0
    s = [v / t for v in vals]
    m = max(s)
    e = [math.exp(v - m) for v in s]
    z = sum(e)
    return [v / z for v in e]


def platt_prob_first(l0: float, l1: float, a: float, b: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, a * (l0 - l1) + b))))


def calibrated_binary_first_prob(
    result: MobiusQuestionResult, head_key: str, cal: MobiusV7Calibration
) -> float:
    opts = cal.head_options.get(head_key) or head_options(head_key)
    first = opts[0]
    if result.logits is not None:
        logits = result.logits
        if head_key in cal.platt:
            p = cal.platt[head_key]
            return platt_prob_first(logits[opts[0]], logits[opts[1]], p["a"], p["b"])
        vals = [logits[o] for o in opts]
        return _softmax_list(vals, cal.temperatures.get(head_key, 1.0))[0]
    return float(result.calibrated_probabilities[first])


def calibrated_cost_probs(
    result: MobiusQuestionResult, head_key: str, cal: MobiusV7Calibration
) -> tuple[float, float, float, float]:
    if result.logits is None:
        raise ValueError(f"{head_key}: cost head needs logits")
    vals = [result.logits[b] for b in DM_V7_COST_BUCKETS]
    p = _softmax_list(vals, cal.temperatures.get(head_key, 1.0))
    return (p[0], p[1], p[2], p[3])


def expected_output_tokens(cost_probs: Sequence[float], medians_role: Mapping[str, float]) -> float:
    return float(sum(p * medians_role[b] for p, b in zip(cost_probs, DM_V7_COST_BUCKETS, strict=True)))


# ----------------------------------------------------------------- hardware
@dataclass(frozen=True)
class RoleHardware:
    decode_tps: float
    prefill_tps: float
    overhead_s: float
    slots: int


DEFAULT_V151_HARDWARE: dict[str, RoleHardware] = {
    "worker_fast": RoleHardware(358.0, 4000.0, 0.15, 16),
    "frontdoor": RoleHardware(190.0, 3200.0, 0.35, 4),
    "coder_escalation": RoleHardware(95.0, 1008.0, 0.50, 4),
    "architect_general": RoleHardware(33.0, 350.0, 1.00, 2),
}
_STOPHARM_GAMMA_27B = {"off": 1.0, "shadow": 1.0, "0.01": 1.0, "0.02": 0.94, "0.05": 0.56}


def stopharm_gamma(role: str, alpha: Any = None) -> float:
    if role != "coder_escalation":
        return 1.0
    from src.routing.stopharm_control import STOPHARM_ALPHA_ENV, parse_stopharm_alpha

    raw = os.environ.get(STOPHARM_ALPHA_ENV) if alpha is None else alpha
    return _STOPHARM_GAMMA_27B[parse_stopharm_alpha(raw, strict=False)]


@dataclass(frozen=True)
class LiveHardwareSnapshot:
    decode_tps: Mapping[str, float] = field(default_factory=dict)
    prefill_tps: Mapping[str, float] = field(default_factory=dict)
    inflight: Mapping[str, int] = field(default_factory=dict)
    queued: Mapping[str, int] = field(default_factory=dict)
    queue_wait_s: Mapping[str, float] = field(default_factory=dict)
    unhealthy_roles: frozenset[str] = frozenset()


def _pos(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f > 0 else None


def predict_live_latency_s(
    role: str,
    prompt_chars: float,
    expected_n_out: float,
    *,
    hw: Mapping[str, RoleHardware] | None = None,
    live_state: LiveHardwareSnapshot | None = None,
    stopharm_alpha: Any = None,
) -> float:
    c = (hw or DEFAULT_V151_HARDWARE)[role]
    decode, prefill = c.decode_tps, c.prefill_tps
    if live_state is not None:
        decode = _pos(live_state.decode_tps.get(role)) or decode
        prefill = _pos(live_state.prefill_tps.get(role)) or prefill
    gamma = stopharm_gamma(role, stopharm_alpha)
    t_service = (
        c.overhead_s
        + (max(0.0, float(prompt_chars)) / 4.0) / prefill
        + (max(0.0, float(expected_n_out)) * gamma) / decode
    )
    t_queue = 0.0
    if live_state is not None:
        qw = live_state.queue_wait_s.get(role)
        try:
            qwf = float(qw) if qw is not None else None
        except (TypeError, ValueError):
            qwf = None
        if qwf is not None and math.isfinite(qwf) and qwf >= 0.0:
            t_queue = qwf
        else:
            load = int(live_state.inflight.get(role, 0) or 0) + int(live_state.queued.get(role, 0) or 0)
            if load >= c.slots:
                t_queue = ((load - c.slots + 1) / max(1, c.slots)) * t_service
    return t_service + t_queue


# ----------------------------------------------------------------- decisions
@dataclass(frozen=True)
class V7PreRouteDecision:
    role: str
    utilities: dict[str, float]
    p_pass: dict[str, float]
    expected_latency_s: dict[str, float]
    expected_tokens: dict[str, float]
    lam: float
    route_tier: str | None = None

    def telemetry(self) -> dict[str, Any]:
        return {
            "dm_v7_utility_router": {
                "role": self.role,
                "lambda": self.lam,
                "utilities": self.utilities,
                "p_pass": self.p_pass,
                "expected_latency_s": self.expected_latency_s,
                "expected_tokens": self.expected_tokens,
                "route_tier": self.route_tier,
            }
        }


@dataclass(frozen=True)
class V7EscalationDecision:
    should_escalate: bool
    target_role: str
    net_gain: float
    p_verdict_correct: float
    p_rescue: dict[str, float]
    net_gains: dict[str, float]
    lam: float
    margin: float

    def telemetry(self) -> dict[str, Any]:
        return {"dm_v7_escalation": {
            "should_escalate": self.should_escalate, "target_role": self.target_role,
            "net_gain": self.net_gain, "p_verdict_correct": self.p_verdict_correct,
            "p_rescue": self.p_rescue, "net_gains": self.net_gains,
            "lambda": self.lam, "margin": self.margin}}


def _key(edge: str, name: str) -> str:
    return f"{edge}.{name}"


def _unhealthy(live_state: LiveHardwareSnapshot | None) -> frozenset[str]:
    return frozenset(live_state.unhealthy_roles) if live_state is not None else frozenset()


def select_pre_routing_utility(
    results: Mapping[str, MobiusQuestionResult],
    cal: MobiusV7Calibration,
    *,
    prompt_chars: int,
    available_roles: Sequence[str] = DM_V7_ROLES,
    lam: float | None = None,
    hw: Mapping[str, RoleHardware] | None = None,
    live_state: LiveHardwareSnapshot | None = None,
    stopharm_alpha: Any = None,
) -> V7PreRouteDecision:
    lam_v = resolve_dm_v7_lambda(lam)
    bad = _unhealthy(live_state)
    eligible = [r for r in available_roles if r in DM_V7_ROLES and r not in bad]
    if not eligible:
        raise ValueError("no healthy v7 roles available")
    p_pass: dict[str, float] = {}
    lat: dict[str, float] = {}
    toks: dict[str, float] = {}
    util: dict[str, float] = {}
    for r in eligible:
        p = calibrated_binary_first_prob(results[f"cap_{r}"], _key(EDGE_PRE, f"cap_{r}"), cal)
        cp = calibrated_cost_probs(results[f"cost_{r}"], _key(EDGE_PRE, f"cost_{r}"), cal)
        n = expected_output_tokens(cp, cal.cost_bucket_medians[r])
        t = predict_live_latency_s(
            r, prompt_chars, n, hw=hw, live_state=live_state, stopharm_alpha=stopharm_alpha
        )
        p_pass[r], toks[r], lat[r], util[r] = p, n, t, p - lam_v * t
    best = max(eligible, key=lambda r: util[r])  # first-listed wins ties
    tier_res = results.get("route_tier")
    tier = tier_res.answer if tier_res is not None else None
    return V7PreRouteDecision(best, util, p_pass, lat, toks, lam_v, tier)


def _escalate(
    gains: dict[str, float], p_rescue: dict[str, float], p_ok: float, lam: float, margin: float
) -> V7EscalationDecision:
    if gains:
        best = max(gains, key=lambda r: gains[r])
        if gains[best] > margin:
            return V7EscalationDecision(True, best, gains[best], p_ok, p_rescue, gains, lam, margin)
        return V7EscalationDecision(False, "frontdoor", gains[best], p_ok, p_rescue, gains, lam, margin)
    return V7EscalationDecision(False, "frontdoor", float("-inf"), p_ok, p_rescue, gains, lam, margin)


def decide_post_frontdoor_utility(
    results: Mapping[str, MobiusQuestionResult],
    cal: MobiusV7Calibration,
    *,
    prompt_chars: int,
    expected_tokens_by_role: Mapping[str, float] | None = None,
    available_roles: Sequence[str] = ("coder_escalation", "architect_general"),
    lam: float | None = None,
    margin: float | None = None,
    hw: Mapping[str, RoleHardware] | None = None,
    live_state: LiveHardwareSnapshot | None = None,
    stopharm_alpha: Any = None,
) -> V7EscalationDecision:
    lam_v, mar = resolve_dm_v7_lambda(lam), resolve_dm_v7_margin(margin)
    p_ok = calibrated_binary_first_prob(results["verdict_correct"], _key(EDGE_POST_FD, "verdict_correct"), cal)
    bad = _unhealthy(live_state)
    gains: dict[str, float] = {}
    p_rescue: dict[str, float] = {}
    for r in available_roles:
        if r not in ("coder_escalation", "architect_general") or r in bad:
            continue
        pr = calibrated_binary_first_prob(results[f"rescue_{r}"], _key(EDGE_POST_FD, f"rescue_{r}"), cal)
        n = (expected_tokens_by_role or {}).get(r)
        if n is None:
            n = sum(cal.cost_bucket_medians[r][b] for b in DM_V7_COST_BUCKETS) / 4.0
        t = predict_live_latency_s(
            r, prompt_chars, n, hw=hw, live_state=live_state, stopharm_alpha=stopharm_alpha
        )
        p_rescue[r], gains[r] = pr, (pr - p_ok) - lam_v * t
    return _escalate(gains, p_rescue, p_ok, lam_v, mar)


def decide_post_specialist_utility(
    results: Mapping[str, MobiusQuestionResult],
    cal: MobiusV7Calibration,
    *,
    prompt_chars: int,
    executing_role: str,
    expected_tokens_architect: float | None = None,
    available_roles: Sequence[str] = ("architect_general",),
    lam: float | None = None,
    margin: float | None = None,
    hw: Mapping[str, RoleHardware] | None = None,
    live_state: LiveHardwareSnapshot | None = None,
    stopharm_alpha: Any = None,
) -> V7EscalationDecision:
    lam_v, mar = resolve_dm_v7_lambda(lam), resolve_dm_v7_margin(margin)
    p_ok = calibrated_binary_first_prob(results["verdict_correct"], _key(EDGE_POST_SPEC, "verdict_correct"), cal)
    role = "architect_general"
    if role not in available_roles or role in _unhealthy(live_state) or executing_role == role:
        return _escalate({}, {}, p_ok, lam_v, mar)
    pr = calibrated_binary_first_prob(
        results["rescue_architect_general"], _key(EDGE_POST_SPEC, "rescue_architect_general"), cal
    )
    n = expected_tokens_architect
    if n is None:
        n = sum(cal.cost_bucket_medians[role][b] for b in DM_V7_COST_BUCKETS) / 4.0
    t = predict_live_latency_s(
        role, prompt_chars, n, hw=hw, live_state=live_state, stopharm_alpha=stopharm_alpha
    )
    gain = (pr - p_ok) - lam_v * t
    return _escalate({role: gain}, {role: pr}, p_ok, lam_v, mar)


# ----------------------------------------------------------------- client glue
def _load_cal(calibration_path: str | Path | None) -> MobiusV7Calibration:
    path = calibration_path or os.environ.get(ENV_DM_V7_CALIBRATION_PATH, "").strip() or DEFAULT_DM_V7_CALIBRATION_PATH
    return load_mobius_v7_calibration(path)


def _run_edge(
    edge: str, state: str, cal: MobiusV7Calibration, client: MobiusDecisionClient | None
) -> dict[str, MobiusQuestionResult]:
    for name in _QDEFS[edge]:
        if _key(edge, name) in cal.head_options and cal.head_options[_key(edge, name)] != head_options(_key(edge, name)):
            raise ValueError(f"head options mismatch for {_key(edge, name)}")
    cli = client or MobiusDecisionClient()
    # Calibration is applied here from raw logits; server-side temperatures stay empty.
    results = cli.decide_raw(state, build_questions(edge), True, {})
    missing = [n for n in _QDEFS[edge] if n not in results]
    if missing:
        raise ValueError(f"missing v7 heads: {missing}")
    return results


def evaluate_v7_pre_routing(
    prompt: str,
    context: str = "",
    *,
    available_roles: Sequence[str] | None = None,
    client: MobiusDecisionClient | None = None,
    calibration_path: str | Path | None = None,
    lam: float | None = None,
    live_state: LiveHardwareSnapshot | None = None,
    stopharm_alpha: Any = None,
    tier_hint: str | None = None,
) -> V7PreRouteDecision | None:
    if not dm_v7_utility_router_enabled():
        return None
    try:
        cal = _load_cal(calibration_path)
        pc = len(prompt or "") + len(context or "")
        state = build_pre_routing_state(prompt, context=context, prompt_chars=pc, tier_hint=tier_hint)
        results = _run_edge(EDGE_PRE, state, cal, client)
        return select_pre_routing_utility(
            results, cal, prompt_chars=pc,
            available_roles=tuple(available_roles) if available_roles is not None else DM_V7_ROLES,
            lam=lam, live_state=live_state, stopharm_alpha=stopharm_alpha,
        )
    except Exception as exc:  # fail closed -> legacy router
        logger.warning("dm_v7 pre-routing failed closed: %s", exc)
        return None


def evaluate_v7_post_frontdoor(
    prompt: str,
    answer: str,
    *,
    context: str = "",
    client: MobiusDecisionClient | None = None,
    calibration_path: str | Path | None = None,
    available_roles: Sequence[str] = ("coder_escalation", "architect_general"),
    expected_tokens_by_role: Mapping[str, float] | None = None,
    lam: float | None = None,
    margin: float | None = None,
    live_state: LiveHardwareSnapshot | None = None,
    stopharm_alpha: Any = None,
) -> V7EscalationDecision | None:
    if not dm_v7_utility_router_enabled():
        return None
    try:
        cal = _load_cal(calibration_path)
        results = _run_edge(EDGE_POST_FD, build_post_frontdoor_state(prompt, answer), cal, client)
        return decide_post_frontdoor_utility(
            results, cal, prompt_chars=len(prompt or "") + len(context or ""),
            expected_tokens_by_role=expected_tokens_by_role, available_roles=available_roles,
            lam=lam, margin=margin, live_state=live_state, stopharm_alpha=stopharm_alpha,
        )
    except Exception as exc:
        logger.warning("dm_v7 post-frontdoor failed closed: %s", exc)
        return None


def evaluate_v7_post_specialist(
    prompt: str,
    executing_role: str,
    answer: str,
    *,
    context: str = "",
    client: MobiusDecisionClient | None = None,
    calibration_path: str | Path | None = None,
    available_roles: Sequence[str] = ("architect_general",),
    expected_tokens_architect: float | None = None,
    lam: float | None = None,
    margin: float | None = None,
    live_state: LiveHardwareSnapshot | None = None,
    stopharm_alpha: Any = None,
) -> V7EscalationDecision | None:
    if not dm_v7_utility_router_enabled():
        return None
    try:
        cal = _load_cal(calibration_path)
        results = _run_edge(
            EDGE_POST_SPEC, build_post_specialist_state(prompt, executing_role, answer), cal, client
        )
        return decide_post_specialist_utility(
            results, cal, prompt_chars=len(prompt or "") + len(context or ""),
            executing_role=executing_role, expected_tokens_architect=expected_tokens_architect,
            available_roles=available_roles, lam=lam, margin=margin,
            live_state=live_state, stopharm_alpha=stopharm_alpha,
        )
    except Exception as exc:
        logger.warning("dm_v7 post-specialist failed closed: %s", exc)
        return None


__all__ = [
    "DEFAULT_DM_V7_CALIBRATION_PATH", "DEFAULT_V151_HARDWARE", "DM_V7_COST_BUCKETS", "DM_V7_HEADS",
    "DM_V7_ROLES", "ENV_DM_V7_CALIBRATION_PATH", "ENV_DM_V7_ESCALATION_MARGIN", "ENV_DM_V7_LAMBDA",
    "ENV_DM_V7_UTILITY_ROUTER", "FORBIDDEN_FEATURES", "LiveHardwareSnapshot", "MobiusV7Calibration",
    "RoleHardware", "V7EscalationDecision", "V7PreRouteDecision", "build_post_frontdoor_state",
    "build_post_specialist_state", "build_pre_routing_state", "build_questions",
    "calibrated_binary_first_prob", "calibrated_cost_probs", "decide_post_frontdoor_utility",
    "decide_post_specialist_utility", "dm_v7_utility_router_enabled", "evaluate_v7_post_frontdoor",
    "evaluate_v7_post_specialist", "evaluate_v7_pre_routing", "expected_output_tokens",
    "load_mobius_v7_calibration", "platt_prob_first", "predict_live_latency_s",
    "resolve_dm_v7_lambda", "select_pre_routing_utility", "stopharm_gamma",
]
