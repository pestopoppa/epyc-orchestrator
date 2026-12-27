"""Prefix-preserving replay driver (HIL-16).

``ReplayDriver`` restarts a recorded run at turn ``k``. Turns ``< k`` are replayed from the
recording: the harness rebuilds each prompt from its OWN state and the driver compares those bytes
to the recorded prompt; the recorded model output is fed back and every tool call is served from
the recorded (content-addressed) output, with tool name and argument hash checked. Any difference
is a ``PrefixDivergence`` and NO model call is made on a diverged prefix. From turn ``k`` the live
model and live tools take over, with an optional ``Patch`` appended to the turn-k prompt.

The prefix check needs no inference (``check_prefix``); ``run_from`` is the inference path.
"""
from __future__ import annotations

import hashlib
import hmac
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from src.trace.replay.cas import CAS
from src.trace.replay.model import RecordedRun, TurnRec
from src.trace.step_events import args_hash as _args_hash


class PrefixDivergence(Exception):
    def __init__(self, turn: int, what: str, detail: str = "") -> None:
        super().__init__(f"turn {turn}: {what} {detail}".strip())
        self.turn, self.what, self.detail = turn, what, detail


@dataclass
class ToolCall:
    tool: str
    args_hash: str
    output: str


@dataclass
class Outcome:
    is_final: bool = False
    final_answer: str | None = None
    calls: list[ToolCall] = field(default_factory=list)


class ToolServer:
    """Serves one turn's tool calls: from the recording (replay) or from ``live`` (after the restart)."""

    def __init__(self, turn: TurnRec | None, cas: CAS, live: bool) -> None:
        self._steps = [s for s in (turn.steps if turn else []) if s.kind == "tool_call"]
        self._cas, self._live, self._i = cas, live, 0
        self._turn = turn.turn if turn else -1
        self.live = live
        self.last = None            # HIL-16b: the recorded step served by the latest call (output_kind / envelope / exc)
        self.names: list[str] = []  # tool names called through this server, in order

    def call(self, tool: str, args: dict[str, Any] | None, live_fn: Callable[[], str] | None = None) -> str:
        ah = _args_hash(args)
        self.names.append(tool)
        if self._live:
            if live_fn is None:
                raise RuntimeError("live tool call without a live_fn")
            return live_fn()
        if self._i >= len(self._steps):
            raise PrefixDivergence(self._turn, "extra_tool_call", f"{tool}")
        rec = self._steps[self._i]
        self._i += 1
        self.last = rec
        if rec.tool != tool or rec.args_hash != ah:
            raise PrefixDivergence(self._turn, "tool_call_mismatch",
                                   f"recorded {rec.tool}/{rec.args_hash} vs {tool}/{ah}")
        return self._cas.get_text(rec.output_cas)

    def finish(self) -> None:
        if not self._live and self._i != len(self._steps):
            raise PrefixDivergence(self._turn, "unconsumed_tool_calls", f"{len(self._steps) - self._i} left")


class Harness(Protocol):
    def reset(self, run: RecordedRun) -> None: ...
    def build_prompt(self) -> str: ...
    def execute(self, model_output: str, tools: ToolServer) -> Outcome: ...


@dataclass(frozen=True)
class Patch:
    text: str

    def apply(self, prompt: str) -> str:
        return prompt + "\n\n" + self.text


@dataclass(frozen=True)
class Arm:
    name: str                 # targeted | no_hint | placebo | wrong_step
    restart_turn: int
    patch: Patch | None


@dataclass
class PrefixResult:
    ok: bool
    turns_checked: int
    digest: str
    divergence: dict | None = None


@dataclass
class ReplayRunResult:
    prefix: PrefixResult
    final_answer: str | None = None
    is_final: bool = False
    turns_run: int = 0
    transcript: list[dict] = field(default_factory=list)


LLM = Callable[..., str]     # llm(prompt, role=..., **kwargs) -> raw model output


class ReplayDriver:
    def __init__(self, run: RecordedRun, cas: CAS, harness: Harness) -> None:
        self.run, self.cas, self.harness = run, cas, harness

    def _replay_prefix(self, k: int) -> PrefixResult:
        if not 0 <= k <= len(self.run.turns):
            raise ValueError(f"restart turn {k} outside 0..{len(self.run.turns)}")
        self.harness.reset(self.run)
        h = hashlib.sha256()
        for t in self.run.turns[:k]:
            try:
                want = self.cas.get(t.prompt_cas)
                tools = ToolServer(t, self.cas, live=False)
                self._bind(tools)
                got = self.harness.build_prompt().encode("utf-8")
                if not hmac.compare_digest(want, got):
                    raise PrefixDivergence(t.turn, "prompt_bytes_differ", f"{len(want)} vs {len(got)} bytes")
                out = self.cas.get_text(t.output_cas)
                outcome = self.harness.execute(out, tools)
                tools.finish()
                for s in (x for x in t.steps if x.kind == "tool_call"):
                    h.update(self.cas.get(s.output_cas))
                h.update(want)
                h.update(out.encode("utf-8"))
                if outcome.is_final and t.turn < k - 1:
                    raise PrefixDivergence(t.turn, "final_before_restart")
            except PrefixDivergence as e:
                return PrefixResult(False, t.turn, h.hexdigest(), {"turn": e.turn, "what": e.what, "detail": e.detail})
        return PrefixResult(True, k, "sha256:" + h.hexdigest())

    def _bind(self, tools: "ToolServer") -> None:
        """Optional harness hook: a graph harness makes tool calls (auto-gather peeks) while it builds the
        prompt, before ``execute``, so it needs the turn's ToolServer first."""
        b = getattr(self.harness, "bind_tools", None)
        if b is not None:
            b(tools)

    def check_prefix(self, k: int) -> PrefixResult:
        """No inference: replay turns < k and compare bytes."""
        return self._replay_prefix(k)

    def run_from(self, k: int, llm: LLM, patch: Patch | None = None, *, max_turns: int = 30,
                 llm_kwargs: dict[str, Any] | None = None) -> ReplayRunResult:
        prefix = self._replay_prefix(k)
        res = ReplayRunResult(prefix=prefix)
        if hasattr(self.harness, "bind_llm"):    # HIL-16b: harnesses whose turn makes auxiliary model calls
            self.harness.bind_llm(llm)
        if not prefix.ok:
            return res           # never spend inference on a diverged prefix
        recorded = self.run.turns
        for turn in range(k, max_turns):
            base = recorded[turn] if turn < len(recorded) else recorded[-1]
            tools = ToolServer(None, self.cas, live=True)
            self._bind(tools)
            prompt = self.harness.build_prompt()
            if turn == k and patch is not None:
                prompt = patch.apply(prompt)
            kwargs = {**base.kwargs, **(llm_kwargs or {})}
            out = llm(prompt, role=base.role, **kwargs)
            outcome = self.harness.execute(out, tools)
            res.transcript.append({"turn": turn, "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16],
                                   "output": out, "calls": [c.tool for c in outcome.calls]})
            res.turns_run += 1
            if outcome.is_final:
                res.is_final, res.final_answer = True, outcome.final_answer
                break
        return res

    def counterfactual_suffix_replay(
        self,
        *,
        example_id: str,
        split: str,
        parent_score: float,
        llm: LLM,
        scorer: Callable[[ReplayRunResult], float | bool],
        fork_turn: int | None = None,
        patch: Patch | None = None,
        affected_roles: Iterable[str] | None = None,
        affected_tools: Iterable[str] | None = None,
        affected_turn_predicate: Callable[[TurnRec], bool] | None = None,
        max_turns: int = 30,
        llm_kwargs: dict[str, Any] | None = None,
    ) -> CROExampleOutcome:
        """CRO single-example counterfactual suffix replay behind ``features().cro_suffix_replay``.

        Replays prefix turns ``< fork_turn`` byte-identically from CAS (zero LLM calls, zero
        duplicate event storage) and executes only the suffix ``>= fork_turn`` live. If the
        trace is causally unaffected (``fork_turn is None`` after filtering), verifies full
        prefix integrity and returns a zero-LLM ``cache_hit`` reusing ``parent_score``.
        """
        _require_cro_enabled()
        norm_split = _normalize_cro_split(split)
        resolved_fork = (
            fork_turn
            if fork_turn is not None
            else find_first_affected_turn(
                self.run,
                affected_roles=affected_roles,
                affected_tools=affected_tools,
                predicate=affected_turn_predicate,
            )
        )
        if resolved_fork is None:
            prefix = self.check_prefix(len(self.run.turns))
            if not prefix.ok:
                return CROExampleOutcome(
                    example_id=example_id,
                    split=norm_split,
                    fork_turn=None,
                    prefix_turns_reused=prefix.turns_checked,
                    suffix_turns_executed=0,
                    parent_score=float(parent_score),
                    candidate_score=0.0,
                    score_delta=-float(parent_score),
                    prefix_ok=False,
                    cache_reused=False,
                    is_final=False,
                    final_answer=None,
                    status="prefix_diverged",
                    detail={"divergence": prefix.divergence},
                )
            return CROExampleOutcome(
                example_id=example_id,
                split=norm_split,
                fork_turn=None,
                prefix_turns_reused=len(self.run.turns),
                suffix_turns_executed=0,
                parent_score=float(parent_score),
                candidate_score=float(parent_score),
                score_delta=0.0,
                prefix_ok=True,
                cache_reused=True,
                is_final=True,
                final_answer=None,
                status="cache_hit",
                detail={"prefix_digest": prefix.digest},
            )

        try:
            res = self.run_from(
                resolved_fork,
                llm,
                patch,
                max_turns=max_turns,
                llm_kwargs=llm_kwargs,
            )
        except Exception as exc:  # noqa: BLE001 - counted in denominator, never dropped
            return CROExampleOutcome(
                example_id=example_id,
                split=norm_split,
                fork_turn=resolved_fork,
                prefix_turns_reused=0,
                suffix_turns_executed=0,
                parent_score=float(parent_score),
                candidate_score=0.0,
                score_delta=-float(parent_score),
                prefix_ok=False,
                cache_reused=False,
                is_final=False,
                final_answer=None,
                status="error",
                detail={"error": f"{type(exc).__name__}: {exc}"},
            )

        if not res.prefix.ok:
            return CROExampleOutcome(
                example_id=example_id,
                split=norm_split,
                fork_turn=resolved_fork,
                prefix_turns_reused=res.prefix.turns_checked,
                suffix_turns_executed=0,
                parent_score=float(parent_score),
                candidate_score=0.0,
                score_delta=-float(parent_score),
                prefix_ok=False,
                cache_reused=False,
                is_final=False,
                final_answer=None,
                status="prefix_diverged",
                detail={"divergence": res.prefix.divergence},
            )

        raw_score = scorer(res)
        cand_score = float(raw_score)
        return CROExampleOutcome(
            example_id=example_id,
            split=norm_split,
            fork_turn=resolved_fork,
            prefix_turns_reused=res.prefix.turns_checked,
            suffix_turns_executed=res.turns_run,
            parent_score=float(parent_score),
            candidate_score=cand_score,
            score_delta=cand_score - float(parent_score),
            prefix_ok=True,
            cache_reused=False,
            is_final=res.is_final,
            final_answer=res.final_answer,
            status="replayed",
            detail={"prefix_digest": res.prefix.digest},
        )

    def fork_point_credit_assignment(
        self,
        fork_turn: int,
        *,
        k_siblings: int,
        harness_factory: Callable[[], Harness],
        llm_factory: Callable[[int], LLM],
        reward_fn: Callable[[ReplayRunResult], float | bool],
        root_reward: float,
        peer_root_rewards: Sequence[float] = (),
        patch: Patch | None = None,
        base_seed: int = 1000,
        temperature: float = 0.7,
        max_turns: int = 30,
    ) -> ForkPointCreditResult:
        """Tree-GRPO two-level fork-point credit assignment (Shepherd §5.3 / Algorithm 2).

        Strictly gated behind ``features().cro_suffix_replay`` (default False).
        Forks ``k_siblings`` independent suffix rollouts from ``fork_turn`` reusing the
        existing ``RecordedRun`` + ``CAS`` prefix (zero duplicate trace store, zero RL
        weight updates). Computes inter-root prefix advantage for turns ``< fork_turn``
        and intra-tree ``(K+1)``-sibling suffix advantage for turns ``>= fork_turn``.
        """
        _require_cro_enabled()
        if k_siblings < 1:
            raise ValueError("k_siblings must be >= 1")
        if not 0 <= fork_turn <= len(self.run.turns):
            raise ValueError(f"fork_turn {fork_turn} outside 0..{len(self.run.turns)}")

        sibling_rewards: list[float] = []
        sibling_turns: list[int] = []
        sibling_seeds: list[int | None] = []
        sibling_statuses: list[str] = []
        sibling_answers: list[str | None] = []
        sibling_prefix_ok: list[bool] = []
        sibling_is_final: list[bool] = []
        sibling_details: list[dict[str, Any]] = []

        for idx in range(k_siblings):
            seed = base_seed + idx
            sibling_seeds.append(seed)
            try:
                driver = ReplayDriver(self.run, self.cas, harness_factory())
                res = driver.run_from(
                    fork_turn,
                    llm_factory(seed),
                    patch,
                    max_turns=max_turns,
                    llm_kwargs={"temperature": temperature, "seed": seed},
                )
                if not res.prefix.ok:
                    sibling_rewards.append(0.0)
                    sibling_turns.append(0)
                    sibling_statuses.append("prefix_diverged")
                    sibling_answers.append(None)
                    sibling_prefix_ok.append(False)
                    sibling_is_final.append(False)
                    sibling_details.append({"divergence": res.prefix.divergence})
                elif not res.is_final:
                    sibling_rewards.append(float(reward_fn(res)))
                    sibling_turns.append(res.turns_run)
                    sibling_statuses.append("no_final")
                    sibling_answers.append(None)
                    sibling_prefix_ok.append(True)
                    sibling_is_final.append(False)
                    sibling_details.append({"prefix_digest": res.prefix.digest})
                else:
                    sibling_rewards.append(float(reward_fn(res)))
                    sibling_turns.append(res.turns_run)
                    sibling_statuses.append("ok")
                    sibling_answers.append(res.final_answer)
                    sibling_prefix_ok.append(True)
                    sibling_is_final.append(True)
                    sibling_details.append({"prefix_digest": res.prefix.digest})
            except Exception as exc:  # noqa: BLE001 - counted in denominator, never dropped
                sibling_rewards.append(0.0)
                sibling_turns.append(0)
                sibling_statuses.append("error")
                sibling_answers.append(None)
                sibling_prefix_ok.append(False)
                sibling_is_final.append(False)
                sibling_details.append({"error": f"{type(exc).__name__}: {exc}"})

        return compute_two_level_fork_credits(
            run_id=self.run.run_id,
            fork_turn=fork_turn,
            total_root_turns=len(self.run.turns),
            root_reward=float(root_reward),
            sibling_rewards=sibling_rewards,
            peer_root_rewards=peer_root_rewards,
            sibling_turns=sibling_turns,
            sibling_seeds=sibling_seeds,
            sibling_statuses=sibling_statuses,
            sibling_answers=sibling_answers,
            sibling_prefix_ok=sibling_prefix_ok,
            sibling_is_final=sibling_is_final,
            sibling_details=sibling_details,
        )


# --------------------------------------------------------------------------- arms
PLACEBO_BASE = ("Take your time and work carefully. Keep your reasoning organised and check each step "
                "before you continue. ")


def placebo_text(hint: str) -> str:
    """Neutral text of exactly ``len(hint)`` characters, carrying no task information."""
    reps = len(hint) // len(PLACEBO_BASE) + 1
    return (PLACEBO_BASE * reps)[: len(hint)]


def choose_wrong_turn(k: int, n_turns: int, salt: str = "") -> int:
    """A restart turn j != k, deterministic in (k, n_turns, salt); prefers |j-k| >= 2 when one exists."""
    cands = [j for j in range(n_turns) if j != k]
    if not cands:
        raise ValueError("a run with one turn has no wrong-step control")
    far = [j for j in cands if abs(j - k) >= 2] or cands
    h = int(hashlib.sha256(f"{k}:{n_turns}:{salt}".encode()).hexdigest(), 16)
    return far[h % len(far)]


def build_arms(run: RecordedRun, k: int, hint: str, *, wrong_turn: int | None = None) -> list[Arm]:
    wj = choose_wrong_turn(k, len(run.turns), run.run_id) if wrong_turn is None else wrong_turn
    if wj == k:
        raise ValueError("wrong-step turn must differ from the targeted turn")
    return [
        Arm("targeted", k, Patch(hint)),
        Arm("no_hint", k, None),
        Arm("placebo", k, Patch(placebo_text(hint))),
        Arm("wrong_step", wj, Patch(hint)),
    ]


Scorer = Callable[[str | None], bool]


def run_arm(arm: Arm, n: int, *, run: RecordedRun, cas: CAS, harness_factory: Callable[[], Harness],
            llm_factory: Callable[[int], LLM], scorer: Scorer, base_seed: int = 1000,
            temperature: float = 0.7, max_turns: int = 30) -> list[dict]:
    """n samples of one arm. Every sample started is returned, including errors and diverged prefixes."""
    out: list[dict] = []
    for i in range(n):
        seed = base_seed + i
        try:
            d = ReplayDriver(run, cas, harness_factory())
            r = d.run_from(arm.restart_turn, llm_factory(seed), arm.patch, max_turns=max_turns,
                           llm_kwargs={"temperature": temperature, "seed": seed})
            if not r.prefix.ok:
                out.append({"seed": seed, "result": "error", "reason": "prefix_diverged", "detail": r.prefix.divergence})
            elif not r.is_final:
                out.append({"seed": seed, "result": "fail", "reason": "no_final", "turns": r.turns_run})
            else:
                out.append({"seed": seed, "result": "pass" if scorer(r.final_answer) else "fail", "turns": r.turns_run})
        except Exception as e:   # counted in the denominator, never dropped
            out.append({"seed": seed, "result": "error", "reason": type(e).__name__})
    return out


# =============================================================================
# HARNESS-SHEPHERD-PERM-AND-CRO-1: CRO Counterfactual Suffix Replay &
# Tree-GRPO Two-Level Fork-Point Credit Assignment.
#
# Strictly behind ``features().cro_suffix_replay`` (default False).
# Operates directly over existing ``RecordedRun`` / ``TurnRec`` / ``StepRec``
# and ``CAS`` — zero duplicate ``step_events.py`` storage, zero weight RL.
# =============================================================================

CRO_DEFAULT_MIN_SCORE_LIFT: float = 0.0
CRO_DEFAULT_MAX_GUARD_DROP: float = 0.02
CRO_DEFAULT_IMPROVE_THRESHOLD: float = 0.67
_CRO_FLOAT_EPS: float = 1e-12


class CROFeatureDisabledError(RuntimeError):
    """Raised when CRO counterfactual suffix-replay or fork-point credit APIs are called with flag off."""


def cro_suffix_replay_enabled() -> bool:
    """Return True when ``features().cro_suffix_replay`` is enabled (default off)."""
    try:
        from src.features import features

        return bool(features().cro_suffix_replay)
    except Exception:  # noqa: BLE001
        return False


def _require_cro_enabled() -> None:
    if not cro_suffix_replay_enabled():
        raise CROFeatureDisabledError(
            "cro_suffix_replay feature flag is disabled (default False)"
        )


def _normalize_cro_split(split: str) -> str:
    s = str(split or "").strip().lower()
    if s in {"fix", "improve"}:
        return "fix"
    if s in {"guard", "protect", "invariant"}:
        return "guard"
    raise ValueError(f"unsupported CRO example split: {split!r} (expected 'fix' or 'guard')")


@dataclass(frozen=True)
class CROExample:
    """One recorded parent trace paired with its CRO role (``fix`` or ``guard``) and parent score."""

    example_id: str
    run: RecordedRun
    split: str
    parent_score: float
    fork_turn: int | None = None
    scorer: Callable[[ReplayRunResult], float | bool] | None = None

    def __post_init__(self) -> None:
        if not self.example_id:
            raise ValueError("CROExample.example_id must be non-empty")
        object.__setattr__(self, "split", _normalize_cro_split(self.split))
        object.__setattr__(self, "parent_score", float(self.parent_score))


@dataclass(frozen=True)
class CROGateConfig:
    """Targeted-eval acceptance thresholds (Shepherd Appendix F.2.5 defaults)."""

    min_score_lift: float = CRO_DEFAULT_MIN_SCORE_LIFT
    max_guard_drop: float = CRO_DEFAULT_MAX_GUARD_DROP
    improve_threshold: float = CRO_DEFAULT_IMPROVE_THRESHOLD
    fail_on_divergence: bool = True
    require_fix_examples: bool = True


@dataclass(frozen=True)
class CROExampleOutcome:
    example_id: str
    split: str
    fork_turn: int | None
    prefix_turns_reused: int
    suffix_turns_executed: int
    parent_score: float
    candidate_score: float
    score_delta: float
    prefix_ok: bool
    cache_reused: bool
    is_final: bool
    final_answer: str | None
    status: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CROReplayVerdict:
    accepted: bool
    reasons: tuple[str, ...]
    fix_outcomes: tuple[CROExampleOutcome, ...]
    guard_outcomes: tuple[CROExampleOutcome, ...]
    parent_aggregate_score: float
    candidate_aggregate_score: float
    aggregate_lift: float
    fix_improve_rate: float
    max_guard_regression: float
    total_prefix_turns_reused: int
    total_suffix_turns_executed: int
    suffix_compute_savings_ratio: float


def find_first_affected_turn(
    run: RecordedRun,
    *,
    affected_roles: Iterable[str] | None = None,
    affected_tools: Iterable[str] | None = None,
    predicate: Callable[[TurnRec], bool] | None = None,
) -> int | None:
    """Return the earliest turn index in ``run.turns`` affected by a candidate edit, or ``None`` if unaffected."""
    if not run.turns:
        return None
    if affected_roles is None and affected_tools is None and predicate is None:
        return 0
    role_set = frozenset(affected_roles) if affected_roles is not None else frozenset()
    tool_set = frozenset(affected_tools) if affected_tools is not None else frozenset()
    for idx, turn in enumerate(run.turns):
        if role_set and turn.role in role_set:
            return idx
        if tool_set and any(step.tool in tool_set for step in turn.steps):
            return idx
        if predicate is not None and predicate(turn):
            return idx
    return None


def evaluate_cro_verdict(
    fix_outcomes: Sequence[CROExampleOutcome],
    guard_outcomes: Sequence[CROExampleOutcome],
    *,
    config: CROGateConfig | None = None,
) -> CROReplayVerdict:
    """Deterministically apply CRO's fix-set + guard-set targeted-eval acceptance gate."""
    cfg = config or CROGateConfig()
    fix_tuple = tuple(fix_outcomes)
    guard_tuple = tuple(guard_outcomes)
    all_outcomes = fix_tuple + guard_tuple
    reasons: list[str] = []

    if cfg.require_fix_examples and not fix_tuple:
        reasons.append("empty_fix_set")

    if cfg.fail_on_divergence:
        for o in all_outcomes:
            if o.status == "prefix_diverged":
                reasons.append(f"prefix_diverged:{o.example_id}")
            elif o.status == "error":
                reasons.append(f"replay_error:{o.example_id}")

    if all_outcomes:
        parent_agg = sum(o.parent_score for o in all_outcomes) / len(all_outcomes)
        cand_agg = sum(o.candidate_score for o in all_outcomes) / len(all_outcomes)
    else:
        parent_agg = 0.0
        cand_agg = 0.0
    agg_lift = cand_agg - parent_agg

    if all_outcomes and agg_lift < cfg.min_score_lift - _CRO_FLOAT_EPS:
        reasons.append(
            f"aggregate_lift_below_min:{agg_lift:.4f} < {cfg.min_score_lift:.4f}"
        )

    if fix_tuple:
        improved = sum(
            1 for o in fix_tuple if o.candidate_score > o.parent_score + _CRO_FLOAT_EPS
        )
        fix_improve_rate = improved / len(fix_tuple)
        if fix_improve_rate < cfg.improve_threshold - _CRO_FLOAT_EPS:
            reasons.append(
                f"fix_improve_rate_below_threshold:{fix_improve_rate:.4f} < {cfg.improve_threshold:.4f}"
            )
    else:
        fix_improve_rate = 0.0

    max_guard_reg = 0.0
    for o in guard_tuple:
        reg = max(0.0, o.parent_score - o.candidate_score)
        if reg > max_guard_reg:
            max_guard_reg = reg
        if reg > cfg.max_guard_drop + _CRO_FLOAT_EPS:
            reasons.append(
                f"guard_regression:{o.example_id} (-{reg:.4f} < -{cfg.max_guard_drop:.4f})"
            )

    total_prefix = sum(o.prefix_turns_reused for o in all_outcomes)
    total_suffix = sum(o.suffix_turns_executed for o in all_outcomes)
    denom = total_prefix + total_suffix
    savings = (total_prefix / denom) if denom > 0 else 0.0

    return CROReplayVerdict(
        accepted=not reasons,
        reasons=tuple(reasons),
        fix_outcomes=fix_tuple,
        guard_outcomes=guard_tuple,
        parent_aggregate_score=parent_agg,
        candidate_aggregate_score=cand_agg,
        aggregate_lift=agg_lift,
        fix_improve_rate=fix_improve_rate,
        max_guard_regression=max_guard_reg,
        total_prefix_turns_reused=total_prefix,
        total_suffix_turns_executed=total_suffix,
        suffix_compute_savings_ratio=savings,
    )


def run_cro_suffix_replay(
    *,
    examples: Sequence[CROExample],
    cas: CAS,
    harness_factory: Callable[[], Harness],
    candidate_llm_factory: Callable[[CROExample], LLM],
    patch: Patch | None = None,
    scorer: Callable[[CROExample, ReplayRunResult], float | bool] | None = None,
    affected_roles: Iterable[str] | None = None,
    affected_tools: Iterable[str] | None = None,
    affected_turn_predicate: Callable[[TurnRec], bool] | None = None,
    config: CROGateConfig | None = None,
    max_turns: int = 30,
    llm_kwargs: dict[str, Any] | None = None,
) -> CROReplayVerdict:
    """Run CRO counterfactual suffix replay over paired ``fix`` and ``guard`` trace fixtures.

    Strictly gated behind ``features().cro_suffix_replay`` (default False).
    Reuses existing ``RecordedRun`` + ``CAS`` without duplicating ``step_events.py`` storage.
    """
    _require_cro_enabled()
    fix_outcomes: list[CROExampleOutcome] = []
    guard_outcomes: list[CROExampleOutcome] = []

    for ex in examples:
        ex_scorer = ex.scorer
        if ex_scorer is None:
            if scorer is None:
                raise ValueError(f"no scorer supplied for CROExample {ex.example_id!r}")
            ex_scorer = lambda res, _ex=ex: scorer(_ex, res)  # noqa: E731
        driver = ReplayDriver(ex.run, cas, harness_factory())
        outcome = driver.counterfactual_suffix_replay(
            example_id=ex.example_id,
            split=ex.split,
            parent_score=ex.parent_score,
            llm=candidate_llm_factory(ex),
            scorer=ex_scorer,
            fork_turn=ex.fork_turn,
            patch=patch,
            affected_roles=affected_roles,
            affected_tools=affected_tools,
            affected_turn_predicate=affected_turn_predicate,
            max_turns=max_turns,
            llm_kwargs=llm_kwargs,
        )
        if ex.split == "fix":
            fix_outcomes.append(outcome)
        else:
            guard_outcomes.append(outcome)

    return evaluate_cro_verdict(fix_outcomes, guard_outcomes, config=config)


@dataclass(frozen=True)
class SiblingBranchResult:
    """One member (original root or forked sibling ``0..K-1``) of a fork-point credit tree."""

    branch_index: int  # -1 for original root, 0..K-1 for forked siblings
    seed: int | None
    reward: float
    prefix_ok: bool
    is_final: bool
    final_answer: str | None
    turns_run: int
    intra_tree_advantage: float
    status: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ForkPointCreditResult:
    """Two-level Tree-GRPO credit decomposition for a root rollout forked at ``fork_turn``."""

    run_id: str
    fork_turn: int
    total_root_turns: int
    root_reward: float
    root_group_mean: float
    inter_root_prefix_advantage: float
    tree_mean_reward: float
    sibling_mean_reward: float
    sibling_reward_variance: float
    root_intra_tree_advantage: float
    fork_counterfactual_lift: float
    branches: tuple[SiblingBranchResult, ...]
    root_turn_credits: dict[int, float]
    branch_turn_credits: dict[int, dict[int, float]]


def compute_two_level_fork_credits(
    *,
    run_id: str,
    fork_turn: int,
    total_root_turns: int,
    root_reward: float,
    sibling_rewards: Sequence[float],
    peer_root_rewards: Sequence[float] = (),
    sibling_turns: Sequence[int] | None = None,
    sibling_seeds: Sequence[int | None] | None = None,
    sibling_statuses: Sequence[str] | None = None,
    sibling_answers: Sequence[str | None] | None = None,
    sibling_prefix_ok: Sequence[bool] | None = None,
    sibling_is_final: Sequence[bool] | None = None,
    sibling_details: Sequence[dict[str, Any]] | None = None,
) -> ForkPointCreditResult:
    """Compute exact Shepherd Algorithm 2 two-level fork-point advantages (zero weight training).

    - Prefix turns ``j < fork_turn`` receive inter-root advantage:
      ``A_inter = R_root - mean(R_root_0 .. R_root_{G-1})``.
    - Suffix turns ``j >= fork_turn`` on every tree member ``m in {root, 0..K-1}`` receive
      intra-tree sibling advantage:
      ``A_intra^(m) = R^(m) - mean(R_root, R^(0), ..., R^(K-1))``.
    """
    _require_cro_enabled()
    if not sibling_rewards:
        raise ValueError("sibling_rewards must be non-empty")
    if total_root_turns < 0 or not 0 <= fork_turn <= total_root_turns:
        raise ValueError(f"fork_turn {fork_turn} outside 0..{total_root_turns}")

    k = len(sibling_rewards)
    r_root = float(root_reward)
    sib_r = [float(r) for r in sibling_rewards]

    all_roots = [r_root, *(float(r) for r in peer_root_rewards)]
    root_group_mean = sum(all_roots) / len(all_roots)
    a_inter = r_root - root_group_mean

    tree_rewards = [r_root, *sib_r]
    tree_mean = sum(tree_rewards) / len(tree_rewards)
    sib_mean = sum(sib_r) / k
    sib_var = sum((r - sib_mean) ** 2 for r in sib_r) / k
    root_intra = r_root - tree_mean

    branches: list[SiblingBranchResult] = [
        SiblingBranchResult(
            branch_index=-1,
            seed=None,
            reward=r_root,
            prefix_ok=True,
            is_final=True,
            final_answer=None,
            turns_run=max(0, total_root_turns - fork_turn),
            intra_tree_advantage=root_intra,
            status="root",
        )
    ]

    root_turn_credits: dict[int, float] = {}
    for t in range(total_root_turns):
        root_turn_credits[t] = a_inter if t < fork_turn else root_intra

    branch_turn_credits: dict[int, dict[int, float]] = {}
    for idx, r_val in enumerate(sib_r):
        a_intra = r_val - tree_mean
        t_run = sibling_turns[idx] if sibling_turns is not None else max(0, total_root_turns - fork_turn)
        branches.append(
            SiblingBranchResult(
                branch_index=idx,
                seed=sibling_seeds[idx] if sibling_seeds is not None else None,
                reward=r_val,
                prefix_ok=sibling_prefix_ok[idx] if sibling_prefix_ok is not None else True,
                is_final=sibling_is_final[idx] if sibling_is_final is not None else True,
                final_answer=sibling_answers[idx] if sibling_answers is not None else None,
                turns_run=t_run,
                intra_tree_advantage=a_intra,
                status=sibling_statuses[idx] if sibling_statuses is not None else "ok",
                detail=dict(sibling_details[idx]) if sibling_details is not None else {},
            )
        )
        b_credits: dict[int, float] = {t: a_inter for t in range(fork_turn)}
        for offset in range(t_run):
            b_credits[fork_turn + offset] = a_intra
        branch_turn_credits[idx] = b_credits

    return ForkPointCreditResult(
        run_id=run_id,
        fork_turn=fork_turn,
        total_root_turns=total_root_turns,
        root_reward=r_root,
        root_group_mean=root_group_mean,
        inter_root_prefix_advantage=a_inter,
        tree_mean_reward=tree_mean,
        sibling_mean_reward=sib_mean,
        sibling_reward_variance=sib_var,
        root_intra_tree_advantage=root_intra,
        fork_counterfactual_lift=sib_mean - r_root,
        branches=tuple(branches),
        root_turn_credits=root_turn_credits,
        branch_turn_credits=branch_turn_credits,
    )


def compute_batch_tree_grpo_credits(
    root_entries: Sequence[dict[str, Any]],
) -> list[ForkPointCreditResult]:
    """Compute exact two-level credits across a ``G``-root batch sharing one inter-root baseline."""
    _require_cro_enabled()
    if not root_entries:
        raise ValueError("root_entries must be non-empty")
    all_root_rewards = [float(entry["root_reward"]) for entry in root_entries]
    results: list[ForkPointCreditResult] = []
    for idx, entry in enumerate(root_entries):
        peers = [r for j, r in enumerate(all_root_rewards) if j != idx]
        results.append(
            compute_two_level_fork_credits(
                run_id=str(entry["run_id"]),
                fork_turn=int(entry["fork_turn"]),
                total_root_turns=int(entry["total_root_turns"]),
                root_reward=float(entry["root_reward"]),
                sibling_rewards=entry["sibling_rewards"],
                peer_root_rewards=peers,
                sibling_turns=entry.get("sibling_turns"),
            )
        )
    return results
