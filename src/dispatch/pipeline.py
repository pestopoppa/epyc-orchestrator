"""P3: the five-stage dispatch pipeline (gate -> plan -> size -> select -> aggregate).

Pure orchestration over injected seams (``decide``, ``call_planner``, ``transport``,
``slots_reader``) so it is testable without a model; `run_pipeline` is the single entry the
chat wiring calls. ``direct`` is always the safe fallback and every fallback is recorded.
Design: docs/design/hs19-stage2-dispatch-20260927.md §5-§11.
"""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from src.dispatch import plan as dplan
from src.dispatch import scheduler as dsched

# ── constants (provenance: predeclared, uncalibrated; re-derived from the P0 corpus) ──────
TAU_GATE = 0.5
MIN_PROMPT_CHARS = 200            # pre-filter: below this a request is never worth splitting
MAX_SUBTASKS = 8                  # N_total
MAX_DEPTH = 3
AGGREGATE_BUDGET_CHARS = 16000
PER_SUBTASK_MAX_CHARS = 4000
TRUNCATION_MARKER = "…[truncated {n:,} chars]"
GATE_MENU = ("direct", "scout", "decompose", "decompose_consult")
GATE_QUESTION_ID = "dispatch.mode"
GATE_QUESTION = (
    "Would this request be served better by (a) answering directly, (b) first reading specific "
    "files or code it names, (c) splitting it into two or more parts that separate workers can "
    "do independently, or (d) splitting it when deciding the split itself is hard or ambiguous?")
GATE_OPTION_DESCRIPTIONS = ("answer directly", "read named files first",
                            "split into independent parts",
                            "split, but the split itself is hard")

#: static, versioned type -> logical candidate table (§9). Logical names resolve via `RoleMap`.
TYPE_TABLE_VERSION = "v1"
TYPE_TABLE: dict[str, tuple[str, ...]] = {
    "read": ("worker", "frontdoor"), "search": ("worker", "frontdoor"),
    "summarize": ("worker", "frontdoor"), "code": ("coder", "frontdoor"),
    "reason": ("frontdoor",), "verify": ("frontdoor",),
}
GRUNT_TYPES = frozenset({"read", "search", "summarize", "code"})


@dataclass(frozen=True)
class RoleMap:
    """Logical -> registry role names (+ server URL per role). Never hardcoded in the table."""
    frontdoor: str = "frontdoor"
    worker: str = "worker_general"
    coder: str = "coder_escalation"
    consultant: str = "architect_general"
    urls: dict[str, str] = field(default_factory=dict)

    def role(self, logical: str) -> str:
        return getattr(self, logical)

    def url(self, role: str) -> str:
        return self.urls.get(role, "")


# ── gate ──────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class GateResult:
    mode: str                       # one of GATE_MENU
    outcome: str                    # acted|skipped|parse_failure|low_confidence|shadow
    confidence: float | None = None
    reason: str = ""


def gate_skip_reason(request: Any, *, flag_on: bool = True, dispatch_depth: int = 0,
                     prompt_chars: int | None = None) -> str | None:
    """Reasons the gate returns ``direct`` WITHOUT a model call (§5)."""
    if not flag_on:
        return "flag_off"
    if getattr(request, "force_mode", None):
        return "force_mode"
    for name in dir(request) if not isinstance(request, dict) else request:
        if name.startswith("x_force") and (request.get(name) if isinstance(request, dict)
                                           else getattr(request, name, None)):
            return "x_force"
    if getattr(request, "scouts", None) is not None:
        return "existing_scouts"
    if dispatch_depth >= 1:
        return "depth_refused"
    n = prompt_chars if prompt_chars is not None else len(getattr(request, "prompt", "") or "")
    if n < MIN_PROMPT_CHARS:
        return "prefilter_short"
    return None


def run_gate(request: Any, *, decide: Callable[[str, Sequence[str]], Any], flag_on: bool = True,
             dispatch_depth: int = 0, tau: float = TAU_GATE, shadow: bool = False) -> GateResult:
    """One typed decision. ``decide(question, options)`` returns ``(value, confidence)`` or an
    object with ``.reason`` (a `ParseFailure`) / raises -> parse_failure -> direct.
    ``shadow=True`` records the model's choice but always reports ``direct`` as the action."""
    skip = gate_skip_reason(request, flag_on=flag_on, dispatch_depth=dispatch_depth)
    if skip:
        return GateResult("direct", "skipped", None, skip)
    try:
        got = decide(GATE_QUESTION, GATE_MENU)
    except Exception as exc:  # noqa: BLE001
        return GateResult("direct", "parse_failure", None, f"decide_error:{type(exc).__name__}")
    if not isinstance(got, tuple) or len(got) != 2 or got[0] not in GATE_MENU:
        return GateResult("direct", "parse_failure", None, str(getattr(got, "reason", "bad_value")))
    value, conf = got
    if value == "direct":
        return GateResult("direct", "acted", conf, "model_direct")
    if conf is None or conf < tau:
        return GateResult("direct", "low_confidence", conf, f"{value}<tau")
    if shadow:
        return GateResult("direct", "shadow", conf, f"shadow:{value}")
    return GateResult(value, "acted", conf, "")


def make_typed_gate_decide(primitives: Any, role: str) -> Callable[[str, Sequence[str]], Any]:
    """Production binding: `run_typed_decisions` (JSON mode), one choice question."""
    def decide(text: str, options: Sequence[str]) -> Any:
        from src.typed_decisions.runner import run_typed_decisions
        from src.typed_decisions.types import Question, QuestionKind

        q = Question(id=GATE_QUESTION_ID, kind=QuestionKind.CHOICE, text=text,
                     options=tuple(options), option_descriptions=GATE_OPTION_DESCRIPTIONS)
        res = run_typed_decisions(primitives, state="", questions=[q], role=role)
        if res.decisions:
            d = res.decisions[0]
            return str(d.value), d.confidence
        return res.failures[-1] if res.failures else type("PF", (), {"reason": "empty"})()
    return decide


# ── plan ──────────────────────────────────────────────────────────────────────────────────
@dataclass
class PlanOutcome:
    plan: dict[str, Any] | None
    planner_role: str
    fallback: str | None = None          # e.g. consultant_saturated
    reject_reason: str | None = None
    attempts: int = 0
    n_now: int | None = None
    n_total: int = MAX_SUBTASKS
    plan_sha256: str | None = None
    task_ir_sha256: str | None = None
    size_source: str = "unavailable"


def build_planner_prompt(request_text: str, *, n_total: int, n_now: int, scout_only: bool = False,
                         corrective: str | None = None) -> str:
    """States the budget; never names a role or model (§6)."""
    types = "read or search" if scout_only else "read, search, summarize, code, reason, verify"
    out = [
        "Split the request below into subtasks for separate workers. Reply with ONE JSON object "
        'matching epyc.dispatch_plan.v1 (schema "epyc.dispatch_plan.v1").',
        f"At most {n_total} subtasks; at most {n_now} start immediately, the rest wait for a free "
        "worker. Prefer the fewest truly independent subtasks. If splitting is not worth it, "
        "return a single subtask.",
        f"Each subtask: id (S1, S2, ...), type ({types}), a self-contained instruction (the worker "
        "sees nothing else), inputs, depends_on, expects {format, max_chars}. Do not name any "
        "model, role or actor.",
    ]
    if corrective:
        out.append(f"Your previous plan was rejected: {corrective}. Fix exactly that.")
    out += ["", "## Request", request_text]
    return "\n".join(out)


def plan_stage(request_text: str, gate: GateResult, *, roles: RoleMap,
               call_planner: Callable[[str, str, dict[str, Any]], str],
               slots_reader: dsched.SlotsReader, scope: Any = None,
               pool: dsched.SlotReservationPool | None = None,
               consultant_saturated: Callable[[str], bool] | None = None,
               max_inflight: int = dsched.DEFAULT_MAX_INFLIGHT, n_total: int = MAX_SUBTASKS,
               max_depth: int = MAX_DEPTH, repair_complete: Callable | None = None) -> PlanOutcome:
    """Plan (+ Size's budget handoff). One corrective retry, then reject -> caller goes direct."""
    pool = pool or dsched.default_pool()
    want_consult = gate.mode == "decompose_consult"
    planner, fallback = roles.frontdoor, None
    if want_consult:
        planner = roles.consultant
        if consultant_saturated is not None and consultant_saturated(roles.consultant):
            planner, fallback = roles.frontdoor, "consultant_saturated"
    elig = {roles.role(k): roles.url(roles.role(k)) for k in ("frontdoor", "worker", "coder")}
    n_now, src = dsched.capacity_now(elig, slots_reader=slots_reader, pool=pool,
                                     max_inflight=max_inflight)
    out = PlanOutcome(None, planner, fallback, n_now=n_now, n_total=n_total, size_source=src)
    if n_now is None:                                   # unknown capacity -> direct, never a guess
        out.reject_reason = "size_unavailable"
        return out
    n_now = max(1, n_now)
    scout_only = gate.mode == "scout"
    fmt = dplan.build_dispatch_plan_response_format(n_total)
    corrective = None
    for attempt in (1, 2):
        out.attempts = attempt
        prompt = build_planner_prompt(request_text, n_total=n_total, n_now=n_now,
                                      scout_only=scout_only, corrective=corrective)
        try:
            raw = call_planner(planner, prompt, fmt)
        except Exception as exc:  # noqa: BLE001
            out.reject_reason, corrective = "planner_error", f"planner error {type(exc).__name__}"
            continue
        payload = _parse_plan_json(raw, repair_complete)
        if payload is None:
            out.reject_reason, corrective = "no_json", "the reply was not valid JSON"
            continue
        v = dplan.validate_dispatch_plan(payload, n_total=n_total, max_depth=max_depth, scope=scope,
                                         per_subtask_max_chars=PER_SUBTASK_MAX_CHARS)
        if v.ok and scout_only and any(s["type"] not in ("read", "search") for s in v.plan["subtasks"]):
            v = dplan.ValidationResult(False, None, "bad_type", "scout plans allow read|search only")
        if v.ok:
            out.plan, out.reject_reason = v.plan, None
            out.plan_sha256 = dplan.plan_sha256(v.plan)
            ir = dplan.project_to_task_ir(v.plan)
            out.task_ir_sha256 = hashlib.sha256(json.dumps(ir, sort_keys=True).encode()).hexdigest()
            return out
        out.reject_reason = v.reject_reason
        corrective = f"{v.reject_reason} ({v.detail})"
        if v.reject_reason == "single_subtask":         # nothing to correct: direct
            return out
    return out


def _parse_plan_json(raw: str, repair_complete: Callable | None) -> dict[str, Any] | None:
    from src.structured_output.repair import parse_with_repair

    def no_repair(messages: Any, response_format: Any) -> str:
        raise RuntimeError("no repair turn configured")

    try:
        r = parse_with_repair(raw, schema=dplan._structural_schema(),
                              complete=repair_complete or no_repair,
                              site="dispatch.plan")
    except Exception:  # noqa: BLE001
        return None
    return r.value if r.status in ("parsed", "repaired") and isinstance(r.value, dict) else None


def derive_scout_targets(plan: dict[str, Any]) -> list[Any]:
    """HS-19c: planner read|search subtasks -> stage 6.8 `ScoutTarget`s (not forked)."""
    from src.api.routes.chat_pipeline.scout_stage import ScoutTarget

    out, seen = [], set()
    for s in plan["subtasks"]:
        for i in s["inputs"]:
            if i["kind"] == "path" and i["value"] not in seen:
                seen.add(i["value"])
                out.append(ScoutTarget(file=i["value"], label=s["instruction"][:120]))
    return out


# ── select ────────────────────────────────────────────────────────────────────────────────
@dataclass
class Selection:
    subtask_id: str
    candidates: list[dsched.Candidate]
    receipt: dict[str, Any]


def select_candidates(subtask: dict[str, Any], *, roles: RoleMap, saturated: Callable[[str], bool] | None = None,
                      force_subtask_role: str | None = None, eval_mode: bool = False) -> Selection:
    """Static type table + saturation skip. Grunt types never reach the consultant; the
    consultant is reachable only via ``verify`` + ``hard`` (planning is handled in plan_stage)."""
    typ = subtask["type"]
    hard = (subtask.get("hints") or {}).get("difficulty") == "hard"
    logical = list(TYPE_TABLE.get(typ, TYPE_TABLE["reason"]))
    if typ == "verify" and hard:
        logical.insert(0, "consultant")
    names = [roles.role(x) for x in logical]
    receipt: dict[str, Any] = {"subtask_id": subtask["id"], "type": typ, "table": TYPE_TABLE_VERSION,
                               "table_candidates": list(names), "forced": False, "skipped_saturated": []}
    if force_subtask_role:
        if not eval_mode:
            receipt["force_refused"] = "not_eval_mode"
        else:
            receipt["forced"] = True
            names = [force_subtask_role]
    if typ in GRUNT_TYPES and not receipt["forced"]:
        names = [n for n in names if n != roles.consultant]
    if saturated is not None and len(names) > 1 and not receipt["forced"]:
        free = [n for n in names if not saturated(n)]
        if free:
            receipt["skipped_saturated"] = [n for n in names if n not in free and names.index(n) < names.index(free[0])]
            names = free + [n for n in names if n not in free]
    receipt["selected_role"] = names[0] if names else None
    return Selection(subtask["id"], [dsched.Candidate(n, roles.url(n)) for n in names], receipt)


# ── aggregate ─────────────────────────────────────────────────────────────────────────────
def _clip(text: str, cap: int) -> str:
    if len(text) <= cap:
        return text
    return text[:cap] + TRUNCATION_MARKER.format(n=len(text) - cap)


def validate_json_result(text: str, schema: dict[str, Any] | None) -> str | None:
    """None when ``text`` parses as JSON (and matches ``schema``); else the reason."""
    try:
        val = json.loads(text)
    except Exception as exc:  # noqa: BLE001
        return f"not json: {exc}"[:200]
    if schema:
        import jsonschema

        err = jsonschema.exceptions.best_match(jsonschema.Draft202012Validator(schema).iter_errors(val))
        if err is not None:
            return err.message[:200]
    return None


def enforce_expects(plan: dict[str, Any], outcome: dsched.DispatchOutcome,
                    retry: Callable[[dict[str, Any], str, str], str] | None) -> None:
    """``expects.format=json``: validate; one corrective retry; then ``failed: schema``."""
    for s in plan["subtasks"]:
        r = outcome.results[s["id"]]
        exp = s["expects"]
        if r.status != "done" or exp["format"] != "json":
            continue
        why = validate_json_result(r.result or "", exp.get("json_schema"))
        if why is None:
            continue
        fixed = None
        if retry is not None:
            try:
                fixed = retry(s, r.result or "", why)
            except Exception:  # noqa: BLE001
                fixed = None
        if fixed is not None and validate_json_result(fixed, exp.get("json_schema")) is None:
            r.result = fixed
        else:
            r.status, r.error, r.result = "failed", "schema", None


def aggregate_block(plan: dict[str, Any], outcome: dsched.DispatchOutcome, *,
                    budget: int = AGGREGATE_BUDGET_CHARS) -> str:
    """One bounded text block: every subtask listed (failed/skipped with reason), per-subtask
    results clipped to ``expects.max_chars``, total capped at ``budget`` with a marker."""
    lines = ["## Orchestrator subtask results (HS-19d)",
             f"Objective: {plan['objective']}",
             f"Combine as follows: {plan['aggregate']['instruction']}"]
    if outcome.partial:
        lines.append(f"NOTE: partial=true ({outcome.reason}); some subtasks did not finish.")
    lines.append("")
    for s in plan["subtasks"]:
        r = outcome.results[s["id"]]
        head = f"### {s['id']} [{s['type']}] status={r.status}"
        if r.status == "done":
            lines += [head, _clip((r.result or "").strip(), s["expects"]["max_chars"]), ""]
        else:
            lines += [f"{head}: {r.error or 'no result'}", ""]
    text = "\n".join(lines)
    return _clip(text, budget)


# ── whole pipeline ────────────────────────────────────────────────────────────────────────
@dataclass
class PipelineResult:
    acted: bool                          # False -> caller proceeds with today's path (direct)
    block: str = ""
    gate: GateResult | None = None
    plan: PlanOutcome | None = None
    outcome: dsched.DispatchOutcome | None = None
    selections: list[dict[str, Any]] = field(default_factory=list)
    record: dict[str, Any] = field(default_factory=dict)


def run_pipeline(request: Any, request_text: str, *, roles: RoleMap,
                 decide: Callable[[str, Sequence[str]], Any],
                 call_planner: Callable[[str, str, dict[str, Any]], str],
                 transport: Callable[[str, dict[str, Any], str, threading.Event], str],
                 slots_reader: dsched.SlotsReader,
                 scheduler_on: bool = True, plan_on: bool = True, shadow_on: bool = False,
                 scope: Any = None, dispatch_depth: int = 0, eval_mode: bool = False,
                 cancel_event: threading.Event | None = None, deadline_s: float | None = None,
                 pool: dsched.SlotReservationPool | None = None,
                 consultant_saturated: Callable[[str], bool] | None = None,
                 json_retry: Callable[[dict[str, Any], str, str], str] | None = None,
                 poll_s: float = dsched.DEFAULT_POLL_S, clock: Callable[[], float] | None = None,
                 ) -> PipelineResult:
    """gate -> plan -> size -> select -> aggregate. ``acted=False`` means "go direct"."""
    import time as _time

    gate = run_gate(request, decide=decide, flag_on=plan_on or shadow_on,
                    dispatch_depth=dispatch_depth, shadow=(shadow_on and not plan_on))
    rec: dict[str, Any] = {"gate": {"mode": gate.mode, "outcome": gate.outcome,
                                    "confidence": gate.confidence, "reason": gate.reason}}
    res = PipelineResult(False, gate=gate, record=rec)
    if not plan_on or gate.mode == "direct" or gate.outcome != "acted":
        return res
    if gate.mode == "scout":                              # P3c: handled by the caller via stage 6.8
        po = plan_stage(request_text, gate, roles=roles, call_planner=call_planner,
                        slots_reader=slots_reader, scope=scope, pool=pool,
                        consultant_saturated=consultant_saturated)
        res.plan = po
        rec["plan"] = _plan_record(po)
        return res
    if not scheduler_on:
        rec["fallback"] = "scheduler_off"
        return res
    po = plan_stage(request_text, gate, roles=roles, call_planner=call_planner,
                    slots_reader=slots_reader, scope=scope, pool=pool,
                    consultant_saturated=consultant_saturated)
    res.plan = po
    rec["plan"] = _plan_record(po)
    if po.plan is None:
        return res
    plan = po.plan
    sels = {s["id"]: select_candidates(s, roles=roles, eval_mode=eval_mode,
                                       force_subtask_role=getattr(request, "x_force_subtask_role", None),
                                       saturated=_saturation_fn(slots_reader, roles, pool))
            for s in plan["subtasks"]}
    res.selections = [x.receipt for x in sels.values()]
    outcome = dsched.run_dispatch(
        plan["subtasks"], candidates=lambda s: sels[s["id"]].candidates, transport=transport,
        slots_reader=slots_reader, pool=pool, cancel_event=cancel_event, deadline_s=deadline_s,
        poll_s=poll_s, clock=clock or _time.monotonic)
    res.outcome = outcome
    enforce_expects(plan, outcome, json_retry)
    for sid, r in outcome.results.items():
        for rc in res.selections:
            if rc["subtask_id"] == sid:
                rc.update(final_role=r.role, retried=r.retried, admission=r.admission,
                          status=r.status, wall_s=round(r.wall_s, 3))
    res.block = aggregate_block(plan, outcome)
    res.acted = True
    rec["dispatch"] = {"counts": outcome.counts(), "partial": outcome.partial}
    return res


def _plan_record(po: PlanOutcome) -> dict[str, Any]:
    return {"planner_role": po.planner_role, "fallback": po.fallback, "reject": po.reject_reason,
            "attempts": po.attempts, "n_now": po.n_now, "n_total": po.n_total,
            "plan_sha256": po.plan_sha256, "task_ir_sha256": po.task_ir_sha256,
            "size_source": po.size_source}


def _saturation_fn(slots_reader: dsched.SlotsReader, roles: RoleMap,
                   pool: dsched.SlotReservationPool | None) -> Callable[[str], bool]:
    pool = pool or dsched.default_pool()

    def saturated(role: str) -> bool:
        url = roles.url(role)
        try:
            occ = slots_reader(url) if url else None
        except Exception:  # noqa: BLE001
            occ = None
        if occ is None:
            return False
        return (occ[0] - occ[1]) - dsched.DEFAULT_RESERVE - pool.reserved(url) <= 0
    return saturated
