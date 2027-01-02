"""Routing decision helpers for the chat pipeline."""

from __future__ import annotations

import ast
import json
import logging
import re
import time
import math
import os
from pathlib import Path
from typing import Any

from src.api.models import ChatRequest
from src.api.routes.chat_routing import _classify_and_route
from src.api.routes.chat_utils import LONG_CONTEXT_CONFIG, role_timeout_for
from src.api.services.episodic_switch import episodic_lookups_enabled
from src.api.structured_logging import task_extra
from src.backends.context_limits import (
    CONSERVATIVE_CHARS_PER_TOKEN,
    ROUGH_CHARS_PER_TOKEN,
    context_overflow_roles,
    get_context_limit_resolver,
)
from src.classifiers.code_prompt_intent import (
    _COMBINATORIAL_RE,
    _PROOF_RE,
    _TRACE_RE,
    _has_algorithmic_io_and_limits,
    _has_coder_specialist_intent,
    _has_diff_or_dense_source_paths,
    _is_code_impact_audit_prompt,
    _is_strict_budget_compaction_prompt,
    _should_keep_on_frontdoor_over_coder,
)
from src.features import features
from src.flag_env import episodic_source_label_on
from src.roles import Role
from src.solo_isolation import STRICT_SOLO_LITERAL_ROLES, get_strict_solo_role, is_strict_solo_forced
from src.runtime import routing_stage_timing

log = logging.getLogger(__name__)

_TIER_COST_WEIGHTS: dict[str, float] = {
    "A": 10.0,
    "B": 3.0,
    "C": 1.0,
    "D": 0.2,
}

_INGRESS_ROLE_ALIASES = frozenset({"worker_coder", "worker_code"})

# Upper bound on the image reference persisted into the routing-decision
# progress event. Real image paths are ~90 chars; the cap only fences a
# pathological caller from writing an unbounded string into every log line.
MAX_IMAGE_PATH_LEN = 512

_DEFAULT_STACK_PRIORS_PATH = (
    Path(__file__).resolve().parents[4] / "orchestration" / "derived" / "stack_priors.yaml"
)

# Declarative-source fallback ONLY. The authoritative set of vision-only roles
# is read from generated stack priors (launch mode == "vision") via
# ``vision_serving.vision_roles``; these two known VL-only role names are used
# solely when that artifact is unreadable (mirrors vision_serving's own
# LEGACY_VISION_ROLES). Do not treat this literal as the source of truth.
_FALLBACK_VISION_ONLY_ROLES = frozenset({"worker_vision", "vision_escalation"})


def _load_live_roles() -> dict:
    try:
        from src.runtime.live_lineup import load_live_lineup

        roles = (load_live_lineup() or {}).get("roles")
        return roles if isinstance(roles, dict) else {}
    except Exception:
        return {}


def _build_stack_state(registry_roles: Any, live_roles: dict) -> dict:
    out: dict = {}
    for name, cfg in registry_roles.items():
        if name.startswith("draft_"):
            continue
        entry = {
            "model": str(getattr(cfg.model, "name", cfg.model))[:60],
            "tier": cfg.tier,
            "instances": getattr(cfg, "numa_instances", 1),
        }
        live = live_roles.get(name)
        if isinstance(live, dict) and live.get("model_id"):
            entry["model"] = str(live["model_id"])[:60]
            entry["source"] = "live_lineup"
            tps = live.get("live_decode_tps")
            if isinstance(tps, (int, float)) and not isinstance(tps, bool):
                entry["live_decode_tps"] = tps
        out[name] = entry
    return out


def _vision_only_roles() -> frozenset[str]:
    """Return roles that serve ONLY multimodal VL traffic (declarative source).

    A VL-only llama-server rejects a text-only ``/completion`` with HTTP 400
    (observed: a longbench TEXT question misrouted to ``worker_vision:8086``).
    Both directions of the modality fence key on this set: text requests are
    steered away from these roles, and image requests routed to them are exempt
    from the failure veto (they have no valid text fallback).
    """
    try:
        from src.api.routes.vision_serving import vision_roles as _stack_prior_vision_roles

        return _stack_prior_vision_roles(_DEFAULT_STACK_PRIORS_PATH)
    except Exception:
        return _FALLBACK_VISION_ONLY_ROLES


def _fence_text_off_vision_roles(routing_decision: list, routing_strategy: str) -> tuple[list, str]:
    """Strip vision-only roles from a TEXT request's candidate route.

    The learned/hybrid router and the rules classifier can both emit a
    vision-only role for a text-only prompt; routing text there yields an HTTP
    400 from the VL server (blind/failed answers that poison the eval). Callers
    invoke this ONLY for requests with no image data and no explicit/forced role
    (forced/explicit routing is the caller's responsibility and bypasses the
    fence). If stripping empties the route, fall back to the frontdoor.
    """
    if not routing_decision:
        return routing_decision, routing_strategy
    vision_only = _vision_only_roles()
    filtered = [r for r in routing_decision if str(r) not in vision_only]
    if len(filtered) == len(routing_decision):
        return routing_decision, routing_strategy
    if not filtered:
        log.warning(
            "Modality fence: text request routed to vision-only %s → frontdoor",
            [str(r) for r in routing_decision],
        )
        return [str(Role.FRONTDOOR)], f"{routing_strategy}:vision_fenced"
    log.warning(
        "Modality fence: stripped vision-only role(s) from text route %s",
        [str(r) for r in routing_decision],
    )
    return filtered, f"{routing_strategy}:vision_fenced"


def normalize_ingress_role(role: object) -> object:
    """Normalize externally supplied role labels before config lookup."""
    if not isinstance(role, str):
        return role
    normalized = Role.from_string(role)
    if normalized is not None:
        return normalized
    if role in _INGRESS_ROLE_ALIASES:
        return Role.WORKER_GENERAL
    return role


def fence_nonserving_route(routing_decision: list, routing_strategy: str) -> tuple[list, str]:
    """Fail closed when an automatic route names a non-serving action.

    Episodic control-plane actions and model-serving routes coexist in the
    same database. The learned router filters its own retrievals, but this
    pipeline boundary also protects against a future router or override
    returning an action that has no realized serving endpoint.
    """
    try:
        from src.registry.stack_priors import live_stack_role_ids

        live_roles = set(live_stack_role_ids())
    except Exception:
        live_roles = set()
    if not live_roles:
        # The generated serving contract is the only authority for routability.
        # If it is unavailable, fail closed to the always-present ingress lane
        # instead of reconstructing a stale allow-list from the broader Role
        # enum, which intentionally also contains historical and draft labels.
        live_roles = {Role.FRONTDOOR.value}

    canonical: list[str] = []
    solo_role = get_strict_solo_role()
    for raw_role in routing_decision:
        literal = str(raw_role).strip()
        if solo_role in STRICT_SOLO_LITERAL_ROLES and literal == solo_role:
            canonical.append(literal)
            continue
        role = Role.from_string(literal)
        if role is None or role.value not in live_roles:
            log.error(
                "Non-serving route fenced: strategy=%s route=%s → frontdoor",
                routing_strategy,
                [str(candidate) for candidate in routing_decision],
            )
            return [str(Role.FRONTDOOR)], f"{routing_strategy}:nonserving_fenced"
        canonical.append(role.value)

    if not canonical:
        log.error("Empty route fenced: strategy=%s → frontdoor", routing_strategy)
        return [str(Role.FRONTDOOR)], f"{routing_strategy}:nonserving_fenced"
    return canonical, routing_strategy


def assess_factual_risk(prompt: str, role: str, task_id: str) -> tuple[float, str]:
    """Return factual-risk score and band, falling back to no-risk on failure."""
    try:
        from src.classifiers.factual_risk import assess_risk, get_configured_mode

        if get_configured_mode() == "off":
            return 0.0, ""
        result = assess_risk(prompt, role=role)
        log.info(
            "Factual risk: score=%.3f band=%s (raw=%.3f adj=%.1f)",
            result.adjusted_risk_score,
            result.risk_band,
            result.risk_score,
            result.role_adjustment,
            extra=task_extra(
                task_id=task_id,
                stage="routing",
                strategy="factual_risk",
            ),
        )
        return result.adjusted_risk_score, result.risk_band
    except Exception as exc:
        log.debug("Factual risk scoring skipped: %s", exc)
        return 0.0, ""


def _ceil_div(chars: int, chars_per_token: float) -> int:
    return int(math.ceil(max(0, chars) / chars_per_token))


def _conservative_prompt_tokens(text: str | None, effective_chars: int) -> int:
    """Conservative token estimate; CJK/non-ASCII text costs ~1.25 tokens/char."""
    base = _ceil_div(effective_chars, CONSERVATIVE_CHARS_PER_TOKEN)
    if text is None or text.isascii():
        return base
    non_ascii = len(text) - len(text.encode("ascii", "ignore"))
    ascii_n = len(text) - non_ascii
    return max(
        base, int(math.ceil(ascii_n / CONSERVATIVE_CHARS_PER_TOKEN + non_ascii * 1.25))
    )


def _long_context_threshold_tokens() -> int:
    """Specialist-routing threshold in tokens.

    ``threshold_tokens`` wins when configured; otherwise the character knob is
    converted at ROUGH_CHARS_PER_TOKEN (20,000 chars → 5,000 tokens).
    """
    explicit = LONG_CONTEXT_CONFIG.get("threshold_tokens")
    if isinstance(explicit, int) and not isinstance(explicit, bool) and explicit > 0:
        return explicit
    chars = max(1, int(LONG_CONTEXT_CONFIG.get("threshold_chars", 20_000)))
    return max(1, int(chars // ROUGH_CHARS_PER_TOKEN))


# Decode budget reserved for a request that states no max_tokens (the
# chat-completions backend path uses the same default).
DEFAULT_ROUTING_DECODE_RESERVE_TOKENS = 4096


def _needs_long_context(
    effective_chars: int, max_tokens: int | None, text: str | None = None
) -> tuple[bool, str]:
    """(route to the long-context role?, human-readable reason for the log)."""
    prompt_tokens = _conservative_prompt_tokens(text, effective_chars)
    decode = (
        max_tokens
        if isinstance(max_tokens, int) and max_tokens > 0
        else DEFAULT_ROUTING_DECODE_RESERVE_TOKENS
    )
    needed = prompt_tokens + decode
    frontdoor = str(Role.FRONTDOOR)
    from src.backends.prefix_len_router import (
        check_slot_fit,
        default_safety_margin_tokens,
        prefix_len_router_enabled,
    )

    plr_on = prefix_len_router_enabled()
    try:
        resolver = get_context_limit_resolver()
        limit = (
            resolver.max_limit_for_role(frontdoor) if plr_on else resolver.limit_for_role(frontdoor)
        )
    except Exception:
        log.debug("Frontdoor context limit lookup failed", exc_info=True)
        limit = None
    if limit is not None:
        if plr_on:
            margin = default_safety_margin_tokens()
            fit_res = check_slot_fit(
                prompt_tokens, decode, limit.per_request_n_ctx, safety_margin=margin
            )
            fits = fit_res.fits
            return (not fits), (
                f"~{prompt_tokens} prompt + {decode} decode + {margin} margin = "
                f"{fit_res.required_tokens} tokens "
                f"{'fits' if fits else 'does not fit'} widest {frontdoor} per-request n_ctx "
                f"{limit.per_request_n_ctx} ({limit.source})"
            )
        fits = limit.fits(prompt_tokens, decode)
        return (not fits), (
            f"~{prompt_tokens} prompt + {decode} decode = {needed} tokens "
            f"{'fits' if fits else 'does not fit'} {frontdoor} per-request n_ctx "
            f"{limit.per_request_n_ctx} ({limit.source})"
        )
    threshold = _long_context_threshold_tokens()
    rough = _ceil_div(effective_chars, ROUGH_CHARS_PER_TOKEN)
    return rough > threshold, (
        f"{frontdoor} context limit unknown; conservative fallback: ~{rough} tokens "
        f"({effective_chars} chars) {'>' if rough > threshold else '<='} {threshold}-token threshold"
    )


def _long_context_target(
    effective_chars: int, max_tokens: int | None = None, text: str | None = None
) -> str:
    """ingest_long_context, unless its live per-request context cannot hold the
    request and a configured larger-context role can (context_overflow_roles)."""
    default_role = str(Role.INGEST_LONG_CONTEXT)
    needed = _conservative_prompt_tokens(text, effective_chars)
    from src.backends.prefix_len_router import (
        check_slot_fit,
        default_safety_margin_tokens,
        prefix_len_router_enabled,
    )

    plr_on = prefix_len_router_enabled()
    decode = (
        max_tokens
        if isinstance(max_tokens, int) and max_tokens > 0
        else DEFAULT_ROUTING_DECODE_RESERVE_TOKENS
    )
    margin = default_safety_margin_tokens() if plr_on else 0
    try:
        resolver = get_context_limit_resolver()
        limit = (
            resolver.max_limit_for_role(default_role)
            if plr_on
            else resolver.limit_for_role(default_role)
        )
        if limit is None:
            return default_role
        if plr_on:
            if check_slot_fit(needed, decode, limit.per_request_n_ctx, safety_margin=margin).fits:
                return default_role
            alternative = None
            for cand in context_overflow_roles():
                if cand == default_role:
                    continue
                cand_lim = resolver.max_limit_for_role(cand)
                if (
                    cand_lim is not None
                    and check_slot_fit(
                        needed, decode, cand_lim.per_request_n_ctx, safety_margin=margin
                    ).fits
                ):
                    alternative = (cand, cand_lim)
                    break
        else:
            if limit.fits(needed):
                return default_role
            alternative = resolver.larger_context_role(
                needed, candidates=context_overflow_roles(), exclude={default_role}
            )
    except Exception:
        log.debug("Long-context capacity check failed; keeping %s", default_role, exc_info=True)
        return default_role
    if alternative is not None:
        alt_role, alt_limit = alternative
        log.warning(
            "Long-context request ~%d tokens exceeds %s per-request n_ctx %d (%s); "
            "routing to %s (n_ctx %d)",
            needed,
            default_role,
            limit.per_request_n_ctx,
            limit.source,
            alt_role,
            alt_limit.per_request_n_ctx,
        )
        return alt_role
    log.warning(
        "Long-context request ~%d tokens exceeds %s per-request n_ctx %d (%s) and no "
        "larger-context role is configured; the server will refuse it and the caller "
        "gets a typed ContextOverflowError",
        needed,
        default_role,
        limit.per_request_n_ctx,
        limit.source,
    )
    return default_role


def _gather_memrl_priors_and_skills(
    state, task_ir: dict, heuristic_priors: dict[str, float]
) -> tuple[dict[str, Any], tuple[list, str, str, list[str]] | None]:
    """Reuse one local router lookup; failures never prevent the decision gate."""
    cached_route = None
    try:
        router = state.hybrid_router
        if features().skillbank and hasattr(router, "route_with_skills"):
            cached_route = router.route_with_skills(task_ir)
        else:
            route, strategy = router.route(task_ir, priors=heuristic_priors)
            cached_route = (route, strategy, "", [])
        route, strategy, _, _ = cached_route
        meta = router.last_decision_meta
        priors: dict[str, Any] = {
            "top_role": str(route[0]) if route else "",
            "strategy": strategy,
            "confidence": meta.get(
                "q_robust_confidence",
                meta.get("venn_confidence", meta.get("classifier_confidence", 0.0)),
            ),
        }
        neighbors = []
        for i, action in enumerate(meta.get("action_topk", [])[:5]):
            neighbor = {"role": str(action).split(":", 1)[0]}
            for key, source in (("q", "q_topk"), ("similarity", "similarity_topk")):
                values = meta.get(source, [])
                if i < len(values):
                    neighbor[key] = values[i]
            neighbors.append(neighbor)
        if neighbors:
            priors["neighbors"] = neighbors
        # Venn currently exposes calibrated confidence, not per-role p_win.
        # Do not relabel confidence or Q as an empirical win probability.
        return priors, cached_route
    except Exception:
        log.debug("Pre-routing MemRL lookup failed open", exc_info=True)
        return {}, cached_route


def bounded_direct_tool_request(request: ChatRequest) -> bool:
    """Recognize supplied straight-line tool programs, never code-generation tasks.

    Parse only the contiguous executable block; the surrounding instructions may
    constrain output but must not ask for additional implementation work.
    """
    prompt = request.prompt or ""
    if len(prompt) > 1600 or len(request.context or "") > 400:
        return False
    if re.search(
        r"\b(refactor|algorithm|implement|recursive|complexity|multi.file|functions?|class|def|while|for)\b",
        prompt,
        re.I,
    ):
        return False
    lines = prompt.splitlines()
    start = next((i for i, line in enumerate(lines) if re.search(r"\b(?:TOOL|CALL)\(", line)), None)
    if start is None:
        return False
    for end in range(min(len(lines), start + 4), start, -1):
        try:
            body = ast.parse("\n".join(lines[start:end])).body
        except SyntaxError:
            continue
        if not 1 <= len(body) <= 4:
            continue
        if any(not isinstance(node, (ast.Assign, ast.Expr)) for node in body):
            continue
        allowed = (
            ast.Assign,
            ast.Expr,
            ast.Call,
            ast.Name,
            ast.Constant,
            ast.keyword,
            ast.Load,
            ast.Store,
            ast.List,
            ast.Tuple,
            ast.Dict,
        )
        if any(not isinstance(node, allowed) for stmt in body for node in ast.walk(stmt)):
            continue
        calls = [node for stmt in body for node in ast.walk(stmt) if isinstance(node, ast.Call)]
        if calls and all(
            isinstance(c.func, ast.Name) and c.func.id in {"TOOL", "CALL", "FINAL"} for c in calls
        ):
            if any(c.func.id in {"TOOL", "CALL"} for c in calls) and any(
                c.func.id == "FINAL" for c in calls
            ):
                return True
    return False


def cheap_routing_scores(router, fallback: dict[str, float]) -> dict[str, float]:
    """Overlay episodic Q scores onto heuristic priors so multi-route margins stay intact."""
    merged = {
        str(k): float(v)
        for k, v in (fallback or {}).items()
        if isinstance(v, (int, float)) and math.isfinite(v)
    }
    try:
        meta = router.last_decision_meta
        ep_scores: dict[str, float] = {}
        for action, score in zip(meta.get("action_topk", []), meta.get("q_topk", [])):
            if isinstance(score, (int, float)) and math.isfinite(score):
                route = str(action).split(":", 1)[0]
                ep_scores[route] = max(ep_scores.get(route, -math.inf), float(score))
        if ep_scores:
            merged.update(ep_scores)
            return merged
    except Exception:
        pass
    return merged


def pandora_enabled() -> bool:
    return (
        bool(getattr(features(), "pandora_voi_routing", False))
        or os.environ.get("ORCHESTRATOR_PANDORA_VOI_ROUTING") == "1"
    )


def paired_fg(meta: dict, f: dict, g: dict, latency_ms: float) -> None:
    """Keep scores in their original units; logging must never affect routing."""
    try:
        route_f, route_g = max(f, key=f.get), max(g, key=g.get)
        routes = f.keys() & g.keys()
        if not routes:
            return
        f = {r: float(f[r]) for r in sorted(routes)}
        g = {r: float(g[r]) for r in sorted(routes)}
        if not all(math.isfinite(v) for scores in (f, g) for v in scores.values()):
            return
        row = dict(
            f_scores=f,
            g_scores=g,
            route_f=route_f,
            route_g=route_g,
            sidecar_latency_ms=latency_ms,
        )
        meta["pandora_fg"] = row
        from src.config import get_config

        path = Path(
            os.environ.get("ORCHESTRATOR_PANDORA_FG_LOG")
            or (get_config().paths.log_dir / "pandora_fg_telemetry.jsonl")
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as sink:
            sink.write(
                json.dumps(
                    {"id": str(time.time_ns()), "time": time.time(), **row},
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
    except Exception:
        log.debug("Pandora paired telemetry unavailable", exc_info=True)


_PANDORA_CALIB_CACHE = None


def _pandora_calibration():
    """Load validated residuals, caching by path and file modification time."""
    global _PANDORA_CALIB_CACHE
    from src.config import get_config
    from src.routing.pandora_voi import Residual

    try:
        path = Path(
            os.environ.get("ORCHESTRATOR_PANDORA_CALIB_PATH")
            or get_config().paths.project_root / "orchestration/pandora_voi_calibration.json"
        )
        stat = path.stat()
        key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
        if _PANDORA_CALIB_CACHE is not None and _PANDORA_CALIB_CACHE[0] == key:
            return _PANDORA_CALIB_CACHE[1]
        payload = json.loads(path.read_text())
        if payload["schema"] != "epyc.pandora_voi_calibration.v1":
            raise ValueError("unsupported schema")
        model = {}
        for route, values in payload["residuals"].items():
            residual = Residual(**values)
            if (
                not all(
                    math.isfinite(v)
                    for v in (residual.mu, residual.sigma, residual.tail_3sigma_rate)
                )
                or residual.sigma < 0.05
                or not isinstance(residual.n, int)
                or residual.n < 1
                or not 0 <= residual.tail_3sigma_rate <= 1
            ):
                raise ValueError("invalid residual")
            model[route] = residual
        if not model:
            raise ValueError("empty calibration")
        _PANDORA_CALIB_CACHE = (key, model)
        return model
    except Exception:
        return {}


def pandora_route(f: dict[str, float], inspect, meta: dict) -> str:
    """Use empirical residuals to gate once-per-vector sidecar inspection."""
    from src.routing.pandora_voi import Residual, expected_improvement, inspect_policy

    cost = float(os.environ.get("ORCHESTRATOR_PANDORA_VOI_COST_G", "0.025"))
    empirical = _pandora_calibration()
    try:
        sigma_scale = float(os.environ.get("ORCHESTRATOR_PANDORA_VOI_SIGMA_SCALE", "1.0"))
        if not math.isfinite(sigma_scale):
            sigma_scale = 1.0
    except ValueError:
        sigma_scale = 1.0
    sigma_scale = min(2.0, max(0.25, sigma_scale))
    model = {}
    for r in f:
        prior = empirical.get(r, Residual(0.0, 0.25, 0, 0.0))
        model[r] = Residual(prior.mu, prior.sigma * sigma_scale, prior.n, prior.tail_3sigma_rate)
    g = None

    def open_route(route):
        nonlocal g
        if g is None:
            g = inspect()
        return g[route]

    decision = inspect_policy(f, model, cost, open_route)
    # Calibration gates observation; a skipped sidecar preserves the cheap route.
    chosen = decision.route if g is not None else max(f, key=f.get)
    margin = (
        max(
            (
                expected_improvement(
                    f[r] + model[r].mu, model[r].sigma, max(f[s] + model[s].mu for s in f if s != r)
                )
                - max(f[r] + model[r].mu - max(f[s] + model[s].mu for s in f if s != r), 0)
                - cost
                for r in f
            ),
            default=-cost,
        )
        if len(f) > 1
        else -cost
    )
    meta["pandora_voi_decision"] = dict(
        inspected=g is not None,
        cost_g=cost,
        chosen_route=chosen,
        voi_margin=margin,
        calibration_source="empirical" if any(r in empirical for r in f) else "default",
        sigma_scale=sigma_scale,
    )
    return chosen


_LONG_DOC_CODE_DEF_RE = re.compile(
    r"(?:^|\n)\s*(?:def\s+\w+\s*\(|class\s+\w+\s*[:(]|#include\s*[<\"])"
)
_CODE_WRITING_OR_FIXING_RE = re.compile(
    r"\b(?:implement\s+(?:a|an|the|this)?\s*(?:[\w-]+\s+){0,3}(?:function|method|class|module|algorithm|"
    r"script|program|solution|parser|compiler|data\s+structure|api|endpoint|interface|handler|cli|"
    r"command|fix|patch|feature|service|test|in\s+(?:python|c\+\+|cpp|rust|go|golang|java|"
    r"javascript|typescript|bash|shell|sql|c\b))|write\s+a\s+(?:\w+\s+)?(?:script|function|class|program|algorithm|solution)|"
    r"reads?\s+from\s+(?:standard\s+input|stdin)|"
    r"fix\s+(?:only\s+)?the\s+bug|debug\s+the\s+following|provide\s+the\s+corrected\s+code)\b",
    re.IGNORECASE,
)


def _frontdoor_fits_context(prompt: str, context: str, max_tokens: int | None = None) -> bool:
    """False only when frontdoor has a known live limit the request cannot fit."""
    try:
        limit = get_context_limit_resolver().limit_for_role(str(Role.FRONTDOOR))
    except Exception:
        return True
    if limit is None:
        return True
    text = f"{prompt or ''}\n{context or ''}"
    tokens = _conservative_prompt_tokens(text, len(text))
    decode = (
        max_tokens
        if isinstance(max_tokens, int) and max_tokens > 0
        else DEFAULT_ROUTING_DECODE_RESERVE_TOKENS
    )
    return limit.fits(tokens, decode)


def _should_keep_long_doc_on_frontdoor(
    prompt: str, context: str, live_roles: set[str] | frozenset[str]
) -> bool:
    """Wave AW-3: long non-code prose documents belong on the 256K frontdoor."""
    if os.environ.get("ORCHESTRATOR_LONG_DOC_FRONTDOOR_GUARD", "1") == "0":
        return False
    if "frontdoor" not in live_roles:
        return False
    try:
        threshold = int(os.environ.get("ORCHESTRATOR_LONG_DOC_MIN_CHARS", "12000"))
    except ValueError:
        threshold = 12000
    text = f"{prompt or ''}\n{context or ''}"
    if len(text) < threshold:
        return False
    if (
        "```" in text
        or _LONG_DOC_CODE_DEF_RE.search(text)
        or _is_code_impact_audit_prompt(prompt)
        or _has_diff_or_dense_source_paths(text)
    ):
        return False
    if not _frontdoor_fits_context(prompt, context):
        return False
    return True


_DEDUCTION_RE = re.compile(
    r"\b(?:logic\s+puzzle|each\s+of\s+the\s+(?:\w+\s+){0,3}(?:has|lives|owns)\b.*\bclues?\b|"
    r"constraint[- ]satisfaction|who\s+owns\s+the\b|"
    r"(?:five|six|seven|eight|\d+)\s+(?:people|houses|friends)\b.{0,200}\b(?:clues?|constraints?)\b)",
    re.IGNORECASE | re.DOTALL,
)


def _full_request_semantic_floor(
    prompt: str, context: str, live_roles: set[str] | frozenset[str]
) -> tuple[str, str] | None:
    """Task-semantic escalation floor evaluated on the FULL request text."""
    if os.environ.get("ORCHESTRATOR_FULL_REQUEST_SEMANTIC_FLOOR", "1") == "0":
        return None
    text = f"{prompt or ''}\n{context or ''}"
    code_centric = "```" in text or bool(_LONG_DOC_CODE_DEF_RE.search(text))
    if "coder_escalation" in live_roles:
        if _has_algorithmic_io_and_limits(text) or (
            code_centric and _TRACE_RE.search(text)
        ):
            return "coder_escalation", "decision_model_pre_routing:semantic_algorithmic"
    if "architect_general" in live_roles:
        if _PROOF_RE.search(text) or (
            _COMBINATORIAL_RE.search(text) and len(_COMBINATORIAL_RE.findall(text)) >= 2
        ):
            return "architect_general", "decision_model_pre_routing:semantic_proof"
        if _DEDUCTION_RE.search(text):
            if code_centric and "coder_escalation" in live_roles:
                return "coder_escalation", "decision_model_pre_routing:semantic_deduction"
            return "architect_general", "decision_model_pre_routing:semantic_deduction"
    return None


def _promote_frontdoor_specialist_route(
    prompt: str,
    context: str,
    live_roles: set[str] | frozenset[str],
    allow_architect: bool = True,
) -> tuple[str, str] | None:
    """Promote narrowly identified tasks only to available specialists."""
    if os.environ.get("ORCHESTRATOR_WAVE_AT_SPECIALIST_PROMOTION", "1") == "0":
        return None
    if _is_code_impact_audit_prompt(prompt):
        if allow_architect and "architect_general" in live_roles:
            return "architect_general", "decision_model_pre_routing:code_impact_audit"
        if "coder_escalation" in live_roles:
            return "coder_escalation", "decision_model_pre_routing:code_impact_audit"
    if (
        "coder_escalation" in live_roles
        and os.environ.get("ORCHESTRATOR_DEBUG_SPECIALIST_PROMOTION", "0") == "1"
        and "```" in prompt
        and re.search(
            r"\b(?:bug\s+fixing|find\s+and\s+fix\s+the\s+bug|fix\s+(?:only\s+)?the\s+bug|"
            r"debug\s+the\s+following|fix\s+the\s+error\s+in\s+the\s+(?:code|function|program)|"
            r"provide\s+the\s+corrected\s+code)\b",
            prompt,
            re.IGNORECASE,
        )
    ):
        return "coder_escalation", "decision_model_pre_routing:debug_specialist"
    floor = _full_request_semantic_floor(prompt, context, live_roles)
    if floor and (allow_architect or floor[0] != "architect_general"):
        return floor
    if allow_architect and "architect_general" in live_roles and (
        os.environ.get("ORCHESTRATOR_FACTUAL_PROMOTE_ARCHITECT", "0") == "1"
    ):
        from src.classifiers.factual_risk import is_closed_book_niche_factual

        if is_closed_book_niche_factual(prompt, context):
            return "architect_general", "decision_model_pre_routing:closed_book_factual"
    return None


def _architect_consult_prob(gate_meta: dict) -> float | None:
    """Extract p(architect_consult), preferring calibrated tier probability across catalogues."""
    cats = [
        cat
        for cat in reversed((gate_meta.get("decision_model_gate") or {}).get("catalogues", []) or [])
        if isinstance(cat, dict)
    ]
    for key in ("route_tier_probs_cal", "probabilities"):
        for cat in cats:
            probs = cat.get(key)
            if isinstance(probs, dict) and probs.get("architect_consult") is not None:
                return float(probs["architect_consult"])
    return None


def _refine_architect_pre_route(
    prompt: str, context: str, gate_meta: dict, live_roles: set[str] | frozenset[str]
) -> tuple[str, str] | None:
    """Refine the architect route based on task intent and context length."""
    from src.classifiers.factual_risk import is_closed_book_niche_factual

    text = f"{prompt}\n{context}"
    if _PROOF_RE.search(text) or _is_code_impact_audit_prompt(prompt, context):
        return None
    gpu_first = (
        "coder_escalation" in live_roles
        and os.environ.get("ORCHESTRATOR_ARCHITECT_GPU_FIRST", "1") != "0"
    )
    if gpu_first:
        floor = _full_request_semantic_floor(prompt, context, live_roles)
        if floor and floor[0] == "coder_escalation":
            return floor
    try:
        long_threshold = int(os.environ.get("ORCHESTRATOR_LONG_DOC_MIN_CHARS", "12000"))
    except ValueError:
        long_threshold = 12000
    is_long = len(text) >= long_threshold
    if is_long:
        directive = prompt if context else f"{prompt[:1500]}\n{prompt[-1500:]}"
    else:
        directive = text
    code_request = (
        "```" in text
        or _LONG_DOC_CODE_DEF_RE.search(text)
        or _CODE_WRITING_OR_FIXING_RE.search(directive)
    )
    if (
        gpu_first
        and code_request
        and is_long
        and not _has_algorithmic_io_and_limits(text)
        and not _has_coder_specialist_intent(prompt, context)
        and _should_keep_long_doc_on_frontdoor(prompt, context, live_roles)
    ):
        return "frontdoor", "decision_model_pre_routing:long_doc_frontdoor"
    if gpu_first and code_request:
        return "coder_escalation", "decision_model_pre_routing:architect_to_coder_gpu_first"
    if (
        not code_request
        and _should_keep_long_doc_on_frontdoor(prompt, context, live_roles)
        and not _has_algorithmic_io_and_limits(text)
    ):
        return "frontdoor", "decision_model_pre_routing:long_doc_frontdoor"

    if is_closed_book_niche_factual(prompt, context):
        return "architect_general", "decision_model_pre_routing:closed_book_factual"
    if gpu_first:
        catalogues = (gate_meta.get("decision_model_gate") or {}).get("catalogues") or []
        last_cat = catalogues[-1] if catalogues else {}
        if last_cat.get("route_tier") == "uncertain" or last_cat.get("abstention") == "unknown":
            return "coder_escalation", "decision_model_pre_routing:uncertain_gpu_first"
    return None



def _dm_v7_utility_router_enabled() -> bool:
    from src.typed_decisions.utility_router_v7 import dm_v7_utility_router_enabled

    return dm_v7_utility_router_enabled()


def _try_dm_v7_route(request, decision_model_telemetry: dict | None) -> str | None:
    """Default-OFF v7 utility route over live roles; None -> legacy routing."""
    try:
        from src.registry.stack_priors import live_stack_role_ids
        from src.routing.effort_controller import resolve_effort_profile
        from src.typed_decisions.utility_router_v7 import DM_V7_ROLES, evaluate_v7_pre_routing

        live = set(live_stack_role_ids())
        roles = [r for r in DM_V7_ROLES if r in live]
        if not resolve_effort_profile(getattr(request, "routing_effort", None)).allow_architect_pre_route:
            roles = [r for r in roles if r != "architect_general"]
        if not roles:
            return None
        decision = evaluate_v7_pre_routing(
            request.prompt, request.context or "", available_roles=roles
        )
    except Exception:
        log.warning("dm_v7 utility router unavailable; using legacy routing", exc_info=True)
        return None
    if decision is None:
        return None
    if isinstance(decision_model_telemetry, dict):
        decision_model_telemetry.update(decision.telemetry())
    return decision.role


def select_initial_route(
    request: ChatRequest,
    state,
    task_ir: dict,
    use_mock: bool,
    heuristic_priors: dict[str, float],
    classify_and_route=_classify_and_route,
    decision_model_telemetry: dict | None = None,
) -> tuple[list, str, str, list[str]]:
    """Select initial route before risk veto and telemetry enrichment."""
    skill_context = ""
    skill_ids: list[str] = []
    if is_strict_solo_forced(request):
        literal = str(request.force_role).strip()
        if literal in STRICT_SOLO_LITERAL_ROLES:
            return [literal], "forced", skill_context, skill_ids
    if use_mock:
        role = normalize_ingress_role(request.role) if request.role else Role.FRONTDOOR
        return [role], "mock", skill_context, skill_ids
    if request.force_role:
        return [normalize_ingress_role(request.force_role)], "forced", skill_context, skill_ids
    if request.role and request.role not in ("", "frontdoor"):
        return [normalize_ingress_role(request.role)], "explicit", skill_context, skill_ids
    if request.image_path or request.image_base64:
        return ["worker_vision"], "vision_input", skill_context, skill_ids
    # Capacity/specialist fence: learned routing only sees a bounded task-IR
    # objective and may therefore choose frontdoor for a request whose full
    # prompt is hundreds of thousands of characters.  That failure mode sends
    # long-context prefill to a latency-oriented worker and can outlive the
    # request budget.  Preserve explicit/forced and image routing above, but
    # keep ordinary oversized text on the role provisioned for it.
    #
    # 2026-09-24 (operator decision): route by the LIVE per-request limit. A
    # request goes to the long-context role only when its prompt + reserved
    # decode budget will not fit the frontdoor's live per-request n_ctx
    # (ContextLimitResolver: /props, registry fallback). Only when that limit
    # is unknown does the old conservative threshold (the autopilot knob
    # `chat.long_context_threshold_chars`, in tokens) decide.
    long_context_enabled = bool(LONG_CONTEXT_CONFIG.get("enabled", True))
    effective_chars = len(request.prompt or "") + len(request.context or "")
    if long_context_enabled:
        use_long, detail = _needs_long_context(
            effective_chars, request.max_tokens, f"{request.prompt or ''}{request.context or ''}"
        )
        if use_long:
            target = _long_context_target(
                effective_chars, request.max_tokens, f"{request.prompt or ''}{request.context or ''}"
            )
            log.info("Long-context routing guard → %s: %s", target, detail)
            return [target], "long_context_guard", skill_context, skill_ids
        if effective_chars > 0:
            log.debug("Long-context routing guard: stays on normal routing: %s", detail)
    if bounded_direct_tool_request(request):
        router = getattr(state, "hybrid_router", None)
        if (
            router is not None
            and request.real_mode
            and features().skillbank
            and hasattr(router, "skill_retriever")
            and hasattr(router, "embedder")
        ):
            try:
                embedding = router.embedder.embed_task_ir(task_ir, side="query")
                results = router.skill_retriever.retrieve_for_task(
                    embedding, task_ir.get("task_type", "general")
                )
                if results:
                    skill_context = router.skill_retriever.format_for_prompt(results)
                    skill_ids = [r.skill.id for r in results] if skill_context else []
            except Exception:
                log.debug("SkillBank lookup skipped on bounded_direct_tool", exc_info=True)
        return ["frontdoor"], "bounded_direct_tool", skill_context, skill_ids
    if _is_strict_budget_compaction_prompt(request.prompt):
        return ["frontdoor"], "strict_budget_compaction", skill_context, skill_ids

    def finish_route(
        roles: list, strategy: str, *, fence_vision: bool = True
    ) -> tuple[list, str, str, list[str]]:
        if fence_vision:
            roles, strategy = _fence_text_off_vision_roles(roles, strategy)
        if roles and str(roles[0]) == "frontdoor" and _is_code_impact_audit_prompt(request.prompt):
            from src.registry.stack_priors import live_stack_role_ids

            try:
                live_roles = set(live_stack_role_ids())
            except Exception:
                log.debug("Live roles unavailable for code-impact audit routing", exc_info=True)
            else:
                # Only the audit promotion applies to fallback routes.
                if "architect_general" not in live_roles and "coder_escalation" not in live_roles:
                    return roles, strategy, skill_context, skill_ids
                promotion = _promote_frontdoor_specialist_route(
                    request.prompt, request.context or "", live_roles
                )
                if promotion:
                    roles, strategy = [promotion[0]], f"{strategy}:code_impact_audit"
        return roles, strategy, skill_context, skill_ids

    if _dm_v7_utility_router_enabled():
        v7_route = _try_dm_v7_route(request, decision_model_telemetry)
        if v7_route is not None:
            return [v7_route], "dm_v7_utility_router", skill_context, skill_ids

    cached_memrl_route = None
    if features().decision_model_pre_routing or pandora_enabled():
        from src.typed_decisions.predispatch_classifier import run_pre_routing_gate

        memrl_priors = {}
        if state.hybrid_router and request.real_mode and episodic_lookups_enabled(request):
            memrl_priors, cached_memrl_route = _gather_memrl_priors_and_skills(
                state, task_ir, heuristic_priors
            )
            if cached_memrl_route is not None:
                _, _, skill_context, skill_ids = cached_memrl_route
        f_scores = cheap_routing_scores(state.hybrid_router, heuristic_priors)
        if pandora_enabled() and not f_scores:
            role, _ = classify_and_route(request.prompt, request.context or "", has_image=False)
            f_scores = {str(role): 0.55, "frontdoor": 0.45}
        gate_meta = {}

        def inspect_gate():
            gate_meta.update(
                run_pre_routing_gate(
                    request.prompt,
                    request.context or "",
                    memrl_priors=memrl_priors,
                    difficulty_band=str((heuristic_priors or {}).get("difficulty_band") or ""),
                )
            )
            gate = gate_meta.get("decision_model_gate") or {}
            role = gate.get("role")
            confidence = next(
                (
                    c["confidence"]
                    for c in reversed(gate.get("catalogues", []))
                    if "confidence" in c
                ),
                None,
            )
            if role and confidence is not None:
                # The gate exposes confidence on its selected role and uniform
                # residual mass across the alternatives (0.0 when confidence=1.0),
                # so g spans all f_scores keys and paired_fg logs full routes.
                g = {
                    r: float(confidence)
                    if r == role
                    else (1.0 - float(confidence)) / max(1, len(f_scores) - 1)
                    for r in f_scores
                }
                paired_fg(
                    gate_meta,
                    f_scores,
                    g,
                    gate_meta.get("decision_model_elapsed_ms", 0.0),
                )
                return g
            if role:
                # Categorical decisions still reveal a route when probability
                # scores were unavailable; this indicator is policy-only.
                return {r: float(r == role) for r in f_scores}
            return f_scores

        if pandora_enabled() and f_scores:
            chosen = pandora_route(f_scores, inspect_gate, gate_meta)
            if decision_model_telemetry is not None:
                decision_model_telemetry.update(gate_meta)
            return finish_route([chosen], "pandora_voi", fence_vision=False)
        inspect_gate()
        if decision_model_telemetry is not None:
            decision_model_telemetry.update(gate_meta)
        from src.routing.effort_controller import resolve_effort_profile

        effort_profile = resolve_effort_profile(getattr(request, "routing_effort", None))
        gate_meta["routing_effort"] = effort_profile.name
        if decision_model_telemetry is not None:
            decision_model_telemetry["routing_effort"] = effort_profile.name
        if gate_meta["decision_model_used"]:
            target_role = gate_meta["decision_model_gate"]["role"]
            routing_strategy = "decision_model_pre_routing"
            if target_role in ("frontdoor", "coder_escalation", "architect_general"):
                try:
                    from src.registry.stack_priors import live_stack_role_ids

                    live_roles = set(live_stack_role_ids())
                except Exception as exc:
                    log.warning("live_stack_role_ids() failed: %s", exc)
                    live_roles = set()
            if target_role == "coder_escalation" and "frontdoor" in live_roles:
                context = request.context or ""
                if (
                    _should_keep_long_doc_on_frontdoor(request.prompt, context, live_roles)
                    and not _has_coder_specialist_intent(request.prompt, context)
                ):
                    target_role = "frontdoor"
                    routing_strategy = "decision_model_pre_routing:long_doc_frontdoor"
                elif _should_keep_on_frontdoor_over_coder(request.prompt, context):
                    target_role = "frontdoor"
                    routing_strategy = "decision_model_pre_routing:frontdoor_non_code_demotion"
            elif target_role == "frontdoor":
                promotion = _promote_frontdoor_specialist_route(
                    request.prompt,
                    request.context or "",
                    live_roles,
                    effort_profile.allow_architect_pre_route,
                )
                if promotion:
                    target_role, routing_strategy = promotion
            elif target_role == "architect_general":
                refinement = _refine_architect_pre_route(
                    request.prompt, request.context or "", gate_meta, live_roles
                )
                if refinement:
                    target_role, routing_strategy = refinement
            if target_role == "architect_general":
                p_arch = _architect_consult_prob(gate_meta)
                _audit_promoted = routing_strategy.endswith(":code_impact_audit")
                if not effort_profile.allow_architect_pre_route or (
                    not _audit_promoted
                    and effort_profile.architect_pre_route_min_prob > 0.0
                    and p_arch is not None
                    and float(p_arch) < effort_profile.architect_pre_route_min_prob
                ):
                    demoted = None
                    if "coder_escalation" in live_roles and _has_coder_specialist_intent(
                        request.prompt, request.context or ""
                    ):
                        demoted = "coder_escalation"
                    elif "frontdoor" in live_roles:
                        demoted = "frontdoor"
                    if demoted:
                        target_role = demoted
                        routing_strategy = f"{routing_strategy}:effort_{effort_profile.name}_demoted"
            return (
                [target_role],
                routing_strategy,
                skill_context,
                skill_ids,
            )
    # Below this point the request has NO image data and NO forced/explicit
    # role (those returned above). The learned/hybrid router and the rules
    # classifier can still emit a vision-only role for a text prompt, which a
    # VL server rejects with HTTP 400 — fence text traffic off those roles.
    # M-12k memory-off switch: episodic_lookups_enabled() False skips the learned/episodic router and
    # falls through to the rules classifier below (default True = byte-identical to before).
    if cached_memrl_route is not None:
        routing_decision, routing_strategy, skill_context, skill_ids = cached_memrl_route
        return finish_route(routing_decision, routing_strategy)
    if state.hybrid_router and request.real_mode and episodic_lookups_enabled(request):
        if hasattr(state.hybrid_router, "route_with_skills") and features().skillbank:
            routing_decision, routing_strategy, skill_context, skill_ids = (
                state.hybrid_router.route_with_skills(task_ir)
            )
            return finish_route(routing_decision, routing_strategy)
        routing_decision, routing_strategy = state.hybrid_router.route(
            task_ir,
            priors=heuristic_priors,
        )
        return finish_route(routing_decision, routing_strategy)

    classifier_kwargs: dict[str, Any] = {
        "has_image": bool(request.image_path or request.image_base64),
    }
    # Keep the default-off call path identical. Startup constructs this instance
    # when the feature is enabled; passing it here lets the existing resolver
    # apply its declared priority bindings after heuristic classification.
    if features().binding_routing and state.binding_router is not None:
        classifier_kwargs["binding_router"] = state.binding_router
    classified_role, routing_strategy = classify_and_route(
        request.prompt,
        request.context or "",
        **classifier_kwargs,
    )
    return finish_route([classified_role], routing_strategy)


def apply_failure_veto(
    state,
    routing_decision: list,
    routing_strategy: str,
    factual_risk_band: str,
    task_id: str,
    has_image: bool = False,
) -> tuple[list, str]:
    """Apply failure-graph veto to risky specialist routes."""
    veto_thresholds = {"high": 0.3, "medium": 0.5, "low": 0.7, "": 0.5}
    if not (
        state.failure_graph
        and routing_decision
        and str(routing_decision[0]) != str(Role.FRONTDOOR)
        and routing_strategy not in ("mock", "forced")
    ):
        return routing_decision, routing_strategy

    # Modality fence (image direction): an image-carrying request routed to a
    # vision-only role has NO valid text fallback. Reverting it to the text
    # frontdoor makes the VL model answer BLIND (the same poisoning the vision
    # stage now fails visibly on) — worse than attempting the risky VL role.
    # Exempt it; if the VL backend is truly down the vision stage emits an
    # honest in-band vision_unavailable marker.
    if has_image and str(routing_decision[0]) in _vision_only_roles():
        log.debug(
            "Failure veto exempt: image request on vision-only role %s (no text fallback)",
            routing_decision[0],
            extra=task_extra(
                task_id=task_id,
                role=str(routing_decision[0]),
                stage="routing",
                strategy="vision_veto_exempt",
            ),
        )
        return routing_decision, routing_strategy

    try:
        risk = state.failure_graph.get_failure_risk(str(routing_decision[0]))
        veto_threshold = veto_thresholds.get(factual_risk_band, 0.5)
        if risk > veto_threshold:
            log.warning(
                "Failure veto: %s risk=%.2f > %.1f (factual_risk=%s), reverting to frontdoor",
                routing_decision[0],
                risk,
                veto_threshold,
                factual_risk_band or "none",
                extra=task_extra(
                    task_id=task_id,
                    role=str(routing_decision[0]),
                    stage="routing",
                    strategy="failure_vetoed",
                ),
            )
            return [str(Role.FRONTDOOR)], "failure_vetoed"
    except Exception as exc:
        log.debug("Failure risk veto check failed: %s", exc)
    return routing_decision, routing_strategy


# Ingest-triviality guard thresholds (chars; ~4 chars/token).
# Long-context payloads (big context) and genuinely hard prompts are never
# demoted — the guard only catches trivially-easy short prompts that the
# learned router (MemRL) leaks onto the 80B accuracy/long-context specialist.
_INGEST_GUARD_MAX_CONTEXT_CHARS = 2000  # above this we assume a real long-context task
_INGEST_GUARD_EASY_MAX_PROMPT_CHARS = 4000  # difficulty band == "easy"
_INGEST_GUARD_UNKNOWN_MAX_PROMPT_CHARS = 400  # difficulty signal off/unavailable: be strict


def apply_ingest_triviality_guard(
    request: ChatRequest,
    routing_decision: list,
    routing_strategy: str,
    difficulty_band: str,
    task_id: str,
) -> tuple[list, str]:
    """Demote trivially-easy short prompts off ``ingest_long_context``.

    ``ingest_long_context`` (Qwen3-Next-80B @ ~6.4 t/s) is a router-target
    accuracy/long-context specialist, but the learned MemRL router leaks some
    trivial short prompts (e.g. one-line arithmetic) onto it — paying a ~19×
    latency tax for work a cheap role answers identically. This guard redirects
    only *positively trivial* requests to ``worker_general``; it never touches
    long-context payloads or prompts the difficulty signal calls medium/hard,
    so short-but-hard reasoning (which ingest legitimately wins) is preserved.

    Opt-in: no-op unless the ``ingest_triviality_guard`` feature flag is on.
    Reuses the already-computed ``difficulty_band`` (no extra classifier call).
    """
    if not features().ingest_triviality_guard:
        return routing_decision, routing_strategy
    if not routing_decision or str(routing_decision[0]) != str(Role.INGEST_LONG_CONTEXT):
        return routing_decision, routing_strategy

    band = (difficulty_band or "").strip().lower()
    # Positive hard/medium evidence wins — never demote possibly-hard reasoning.
    if band in ("medium", "hard"):
        return routing_decision, routing_strategy

    context_chars = len(request.context or "")
    if context_chars > _INGEST_GUARD_MAX_CONTEXT_CHARS:
        return routing_decision, routing_strategy  # genuine long-context work

    prompt_chars = len(request.prompt or "")
    prompt_limit = (
        _INGEST_GUARD_EASY_MAX_PROMPT_CHARS
        if band == "easy"
        else _INGEST_GUARD_UNKNOWN_MAX_PROMPT_CHARS
    )
    if prompt_chars > prompt_limit:
        return routing_decision, routing_strategy

    target = str(Role.WORKER_GENERAL)
    log.info(
        "Ingest-triviality guard: ingest_long_context → %s "
        "(prompt_chars=%d, context_chars=%d, band=%s)",
        target,
        prompt_chars,
        context_chars,
        band or "none",
        extra=task_extra(
            task_id=task_id,
            role=target,
            stage="routing",
            strategy="ingest_triviality_guard",
        ),
    )
    return [target], f"{routing_strategy}:ingest_triviality_guard"


def assess_difficulty(prompt: str, role: str, task_id: str) -> tuple[float, str]:
    """Return difficulty score and band, falling back to no signal on failure."""
    try:
        from src.classifiers.difficulty_signal import assess_difficulty, get_mode as _ds_mode

        if _ds_mode() == "off":
            return 0.0, ""
        result = assess_difficulty(prompt, role=role)
        log.info(
            "Difficulty signal: score=%.3f band=%s",
            result.difficulty_score,
            result.difficulty_band,
            extra=task_extra(
                task_id=task_id,
                stage="routing",
                strategy="difficulty_signal",
            ),
        )
        return result.difficulty_score, result.difficulty_band
    except Exception as exc:
        log.debug("Difficulty signal scoring skipped: %s", exc)
        return 0.0, ""


def estimate_routing_cost(request: ChatRequest, state, routing_decision: list) -> float:
    """Estimate relative route cost for routing telemetry."""
    try:
        role_str = str(routing_decision[0]) if routing_decision else "frontdoor"
        if state.registry:
            role_cfg = state.registry.get_role(role_str)
            tier = getattr(role_cfg, "tier", "C") if role_cfg else "C"
        else:
            tier = "C"
        est_tokens = len(request.prompt) // 4 + len(request.context or "") // 4
        return _TIER_COST_WEIGHTS.get(tier, 1.0) * est_tokens / 1_000_000
    except Exception:
        return 0.0


def routing_meta(
    request: ChatRequest,
    state,
    routing_strategy: str,
    heuristic_priors: dict[str, float],
    factual_risk_score: float,
    factual_risk_band: str,
    factual_risk_mode: str,
    difficulty_score: float,
    difficulty_band: str,
    estimated_cost: float,
    assigned_role: str,
    xmas_meta: dict | None = None,
    decision_model_telemetry: dict | None = None,
) -> dict:
    """Build progress-log routing metadata."""
    meta = {
        "decision_source": routing_strategy,
        "was_forced": bool(request.force_role),
        "heuristic_priors": {
            k: round(v, 4) for k, v in sorted(heuristic_priors.items(), key=lambda kv: -kv[1])[:4]
        },
        "factual_risk_score": round(factual_risk_score, 4),
        "factual_risk_band": factual_risk_band,
        "factual_risk_mode": factual_risk_mode,
        "difficulty_score": round(difficulty_score, 4),
        "difficulty_band": difficulty_band,
        "assigned_role": assigned_role,
        "estimated_cost": round(estimated_cost, 6),
    }
    if decision_model_telemetry is not None:
        meta.update(decision_model_telemetry)
    if xmas_meta:
        meta["xmas"] = xmas_meta
    if state.llm_primitives and hasattr(state.llm_primitives, "get_stats"):
        try:
            stats = state.llm_primitives.get_stats()
            meta["active_requests"] = state.active_requests
            if "per_role" in stats:
                meta["queue_depth"] = {
                    role: rs.get("total_active", rs.get("round_robin_requests", 0))
                    for role, rs in stats["per_role"].items()
                    if isinstance(rs, dict)
                }
        except Exception:
            pass
    if state.registry and hasattr(state.registry, "roles"):
        try:
            meta["stack_state"] = _build_stack_state(
                state.registry.roles, _load_live_roles()
            )
        except Exception:
            pass
    if state.hybrid_router and hasattr(state.hybrid_router, "last_decision_meta"):
        try:
            router_meta = dict(state.hybrid_router.last_decision_meta or {})
            # Defensive remap: legacy episodic-memory seeds tagged actions as
            # `<role>:react` (a mode unified into REPL 2026-05-25). Normalize
            # here so the routing-decision event reflects current vocabulary
            # even if a stale seed slips through. The hybrid_router writes
            # last_decision_meta from ~7 inline sites; centralizing the
            # rewrite here is cheaper than patching each writer.
            ca = router_meta.get("chosen_action")
            if isinstance(ca, str) and ca.endswith(":react"):
                router_meta["chosen_action"] = ca[: -len(":react")] + ":repl"
            meta.update(router_meta)
        except Exception:
            pass
    # J10 (URE-1): persist uncertainty into the canonical progress event when
    # shadow logging is enabled. The sidecar remains for older ingest jobs, but
    # W7 requires the QScorer/replay path to see these fields directly.
    try:
        dmt = meta.get("decision_model_telemetry")
        if isinstance(dmt, dict):
            dmt["request_id"] = getattr(request, "request_id", None) or getattr(
                request, "session_id", None
            )
    except Exception:
        pass
    try:
        from src.features import features

        if features().ure_uncertainty_shadow_log:
            from src.uncertainty_shadow import (
                compute_routing_uncertainty,
                emit_uncertainty_shadow,
            )

            uncertainty = compute_routing_uncertainty(meta)
            meta["uncertainty_score"] = uncertainty["score"]
            meta["uncertainty_components"] = uncertainty["components"]
            meta["uncertainty_n_alternatives"] = uncertainty["n_alternatives"]
            emit_uncertainty_shadow(
                meta,
                request_id=getattr(request, "request_id", None)
                or getattr(request, "session_id", None),
            )
    except Exception:
        pass
    try:
        from src.features import features

        if features().ure_uncertainty_escalation:
            from src.routing.uncertainty_escalation import (
                emit_uncertainty_escalation_shadow,
            )

            ure_rec = emit_uncertainty_escalation_shadow(
                meta,
                request_id=getattr(request, "session_id", None),
            )
            if ure_rec is not None:
                meta["ure_escalation_shadow"] = ure_rec
    except Exception:
        pass

    try:
        from src.features import features

        if features().uncertainty_escalation_signal:
            from src.routing.uncertainty_escalation import evaluate_uncertainty_escalation

            decision = evaluate_uncertainty_escalation(meta, enabled_override=True)
            meta["uncertainty_escalation_signal"] = decision.to_dict()
    except Exception:
        pass

    # ── Vision capture ────────────────────────────────────────────────────
    # A request carrying image data must leave a DURABLE reference in the
    # progress JSONL. Until this, `image_path` was forwarded to the VL backend
    # but written to no progress event at all: every offline consumer (the
    # dashboard completed-tasks panel, replay, vl-suite triage) saw a vision
    # task as an ordinary text task with no way to tell which image produced
    # the answer. Verified against stored rows — `grep -c image_path` over
    # every logs/progress/*.jsonl returned 0, including for genuinely
    # successful `Vision multimodal` completions (e.g. chat-94e59d8f,
    # 2026-06-13, worker_vision).
    #
    # Written LAST so neither `meta.update(router_meta)` nor the uncertainty
    # block above can clobber or be perturbed by these keys.
    #
    # Only the PATH is stored — NEVER `image_base64`, whose payload is
    # megabytes per row and would balloon the progress log. A base64-only
    # request records the flag and the source so the panel can still label it.
    try:
        image_path = str(getattr(request, "image_path", "") or "").strip()
        if image_path:
            meta["image_path"] = image_path[:MAX_IMAGE_PATH_LEN]
            meta["has_image"] = True
            meta["image_source"] = "path"
        elif getattr(request, "image_base64", None):
            meta["has_image"] = True
            meta["image_source"] = "base64"
        else:
            # The multi-file vision path also accepts documents and archives.
            # Record only its first direct image input, using the same bounded
            # path-only metadata and dashboard guard as image_path requests.
            for file_path in getattr(request, "files", None) or ():
                if Path(file_path).suffix.lower() in {
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".webp",
                    ".bmp",
                    ".tiff",
                }:
                    meta["image_path"] = file_path[:MAX_IMAGE_PATH_LEN]
                    meta["has_image"] = True
                    meta["image_source"] = "path"
                    break
    except Exception:
        pass
    # Request-lifecycle join fields for the in-process live telemetry reducer.
    # These are observability-only and do not alter the routing decision.
    meta["request_id"] = getattr(request, "request_id", None)
    meta["batch_id"] = getattr(request, "batch_id", None)
    meta["workload_class"] = getattr(request, "workload_class", None)
    meta["request_priority"] = getattr(request, "request_priority", None)
    # RI-16: routing-stage latency snapshot (``routing_path`` + ``stage_ms``) for the
    # request being routed. Observability only; absent when no timing is active.
    stage_timing = routing_stage_timing.current()
    if stage_timing is not None:
        meta.update(stage_timing.telemetry())
    return meta


def log_routing_start(
    request: ChatRequest,
    state,
    task_id: str,
    task_ir: dict,
    routing_decision: list,
    routing_strategy: str,
    heuristic_priors: dict[str, float],
    factual_risk_score: float,
    factual_risk_band: str,
    factual_risk_mode: str,
    difficulty_score: float,
    difficulty_band: str,
    estimated_cost: float,
    assigned_role: str,
    xmas_meta: dict | None = None,
    decision_model_telemetry: dict | None = None,
) -> None:
    """Log routing start to MemRL progress logger when available."""
    if not state.progress_logger:
        return
    state.progress_logger.log_task_started(
        task_id=task_id,
        task_ir=(
            {**task_ir, "request_source": request.x_request_source}
            if request.x_request_source in {"smoke", "probe", "health"}
            or (request.x_request_source and episodic_source_label_on())
            else task_ir
        ),
        routing_decision=routing_decision,
        routing_strategy=routing_strategy,
        routing_meta=routing_meta(
            request,
            state,
            routing_strategy,
            heuristic_priors,
            factual_risk_score,
            factual_risk_band,
            factual_risk_mode,
            difficulty_score,
            difficulty_band,
            estimated_cost,
            assigned_role,
            xmas_meta,
            decision_model_telemetry=decision_model_telemetry,
        ),
    )


def _derived_prefill_allowance_s(request: ChatRequest, role: str) -> int:
    """Measured silent-prefill seconds for ``role``'s server(s); 0 when unknown.

    No KV-cache credit exists at routing time, so prompt + context count as uncached.
    The resolver caps tokens at the window and the result at ``MAX_ALLOWANCE_S``.
    """
    try:
        from src.backends.serving_params import get_serving_params_resolver
        from src.config import get_config

        tokens = _ceil_div(
            len(request.prompt or "") + len(request.context or ""),
            CONSERVATIVE_CHARS_PER_TOKEN,
        )
        urls = get_config().server_urls.as_dict().get(role)
        allowance = get_serving_params_resolver().prefill_allowance(urls, tokens)
        return int(allowance["allowance_s"]) if allowance else 0
    except Exception:
        log.debug("Derived prefill allowance unavailable for %s", role, exc_info=True)
        return 0


def resolve_decode_estimate(
    request: ChatRequest, routing_decision: list, registry=None
) -> tuple[int, float] | None:
    """Opt-in per-slot estimate; never interpret aggregate registry t/s as slot t/s.

    Unknown slot shapes use the slowest measured card rate. Missing metadata uses
    35 t/s and a 32k output reserve for requests without a positive token limit.
    """
    if os.environ.get("ORCHESTRATOR_DECODE_RATE_TIMEOUT") != "1":
        return None
    role = str(routing_decision[0]) if routing_decision else "frontdoor"
    tokens = request.max_tokens
    slot_tps = 35.0
    try:
        from src.config.model_capability_cards import load_model_capability_cards

        cards = load_model_capability_cards()
        cfg = registry.get_role(role) if registry is not None else None
        model_id = getattr(getattr(cfg, "model", None), "name", None)
        card = cards.models.get(model_id) or cards.resolve_role_capability(role)
        if card.slot_decode_tps:
            slot_tps = min(card.slot_decode_tps.values())
        # Only an explicitly per-slot measurement may override the card fallback.
        measured = getattr(getattr(cfg, "performance", None), "slot_tps", None)
        if isinstance(measured, (int, float)) and not isinstance(measured, bool):
            if math.isfinite(measured) and measured > 0:
                slot_tps = float(measured)
        if tokens is None or tokens <= 0:
            tokens = getattr(getattr(cfg, "generation_defaults", None), "n_tokens", None)
    except (KeyError, OSError, ValueError, AttributeError):
        log.debug("Decode estimate metadata unavailable for %s", role, exc_info=True)
    return (tokens if tokens is not None and tokens > 0 else 32768, slot_tps)


def derive_decode_timeout_s(
    max_tokens: int,
    slot_tps: float,
    floor_s: float = 0.0,
    safety_factor: float = 1.25,
) -> float:
    """Seconds to decode ``max_tokens`` at the per-slot rate, padded, at least ``floor_s``.

    ``slot_tps`` is one slot's throughput, not the server aggregate.
    """
    if max_tokens < 0:
        raise ValueError(f"max_tokens must be >= 0, got {max_tokens!r}")
    if not math.isfinite(slot_tps) or slot_tps <= 0:
        raise ValueError(f"slot_tps must be finite and > 0, got {slot_tps!r}")
    if not math.isfinite(safety_factor) or safety_factor <= 0:
        raise ValueError(f"safety_factor must be finite and > 0, got {safety_factor!r}")
    return max(float(floor_s), max_tokens / slot_tps * safety_factor)


def resolve_timeout(
    request: ChatRequest,
    routing_decision: list,
    decode_estimate: tuple[int, float] | None = None,
) -> int:
    """Compute role-specific timeout with request-level budget.

    Standard traffic clamps DOWN to the role SLA: a request-supplied
    ``timeout_s`` may only *shorten* the per-request budget below the role's
    interactive latency guarantee, never lengthen it. Interactive latency
    guarantees are therefore unchanged by this function.

    Exception — 2026-07-21 EV-11c incident. Eval-batch traffic
    (``workload_class == "eval_batch"``) that declares an explicit
    ``timeout_s`` may EXTEND its budget *beyond* the role SLA, because the
    request itself is declaring how long its work legitimately takes. The
    incident: 2,048-token MATH-tail generations served at 4-wide shared
    bandwidth need >60s, but the interactive worker SLA (60s) clamped every
    such call DOWN to 60s. Those doomed calls 504'd, tripped the production
    circuit breaker, and the breaker then served in-band ``[ERROR: ...]`` text
    as answers plus a silent role fallback. Honoring the eval batch's
    self-declared budget lets the long-but-legitimate call finish instead of
    being force-failed. Only self-declared ``eval_batch`` requests and
    ``task_root``-scoped agentic requests (INF-78 OAB-1, R3) can lengthen their
    budget; all other traffic keeps the exact DOWN-only ``min`` clamp.

    With ``derived_prefill_timeout`` on (UFH14-B1d Option A, default off), the
    measured prefill allowance is added to the role SLA before the rules above, so
    a request-supplied ``timeout_s`` is still honored.

    ``decode_estimate`` (opt-in, ``(max_tokens, slot_tps)``) raises the budget to at
    least the derived decode time, also before the ``timeout_s`` rules.
    """
    role_str = str(routing_decision[0]) if routing_decision else str(Role.FRONTDOOR)
    timeout_s = role_timeout_for(role_str)
    if features().derived_prefill_timeout:
        timeout_s += _derived_prefill_allowance_s(request, role_str)
    if decode_estimate is not None:
        max_tokens, slot_tps = decode_estimate
        timeout_s = math.ceil(derive_decode_timeout_s(max_tokens, slot_tps, floor_s=timeout_s))
    if request.timeout_s is not None:
        if (
            str(getattr(request, "workload_class", "") or "") == "eval_batch"
            # INF-78 OAB-1 / R3: a task_root-scoped agentic call (the AutoKernel planner /
            # author, ~30-45 min for ~60 steps) self-declares its budget the same way.
            or getattr(request, "task_root", None)
        ):
            # Self-declared eval / scoped-agent budget: may EXTEND beyond the role SLA.
            timeout_s = max(1, int(request.timeout_s))
        else:
            # Interactive / all other traffic: DOWN-only clamp (unchanged).
            timeout_s = max(1, min(timeout_s, int(request.timeout_s)))
    return timeout_s


_ROLE_TASK_TYPES = {
    "worker_math": "math",
    "coder_escalation": "coder",
    "coder_primary": "coder",
}


def task_type_for_role(role: object) -> str | None:
    """Task type implied by a routed role (tool-policy checks), if any."""
    return _ROLE_TASK_TYPES.get(str(role))


def derive_task_type_from_route(task_ir: dict, routing_decision: list) -> None:
    """Mutate task_ir task_type from routed role for tool-policy checks."""
    derived_task_type = task_type_for_role(routing_decision[0]) if routing_decision else None
    if derived_task_type:
        task_ir["task_type"] = derived_task_type


def classify_trinity_role(request: ChatRequest, routing_decision: list, task_id: str) -> str:
    """Return shadow Trinity role classification."""
    try:
        from src.classifiers.role_classifier import classify_role as _classify_trinity_role

        result = _classify_trinity_role(
            request.prompt,
            routing_decision=routing_decision,
            force_role=request.force_role,
            thinking_budget=request.thinking_budget,
            context=request.context or "",
        )
        log.info(
            "Trinity role classified: role=%s reason=%s",
            result.role,
            result.reason,
            extra=task_extra(
                task_id=task_id,
                stage="routing",
                strategy="trinity_role_shadow",
            ),
        )
        return result.role
    except Exception as exc:
        log.debug("Trinity role classification skipped: %s", exc)
        return "worker"
