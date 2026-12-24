"""NSI-lite: typed workflow-graph interpreter + trace-consistency merge gate.

A learned rule is a small typed control graph evaluated against a fact state
(set of tuples ``(pred, *args)`` plus a set of *unknown* predicate names):

* ``DataOp``     bind a variable by selecting objects matching a pattern
* ``CheckOp``    branch on a boolean expression (tri-state: unknown -> fallback)
* ``LoopOp``     bounded iteration
* ``PrimitiveOp`` emit an environment action bound from variables
* ``TerminalOp`` success, or a symbolic failure diagnosis

Data/Check/Loop are internal (null-action) steps; Primitive steps advance the
environment. Unknown facts, empty selections, unbound variables and loop
overruns terminate explicitly (never a silent invalid binding) so the caller
can fall back to a raw action.

Empirical consistency is *action-synchronized*: emitted primitives must match a
demonstration's expert actions in order, with internal steps skipped. The merge
gate accepts a candidate graph only if it preserves every previously covered
(demo, step) and strictly expands coverage. Merging into a live selector is
gated by ``ORCHESTRATOR_NSI_MERGE_GATE=1`` (default OFF).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple, Union

ENABLE_ENV = "ORCHESTRATOR_NSI_MERGE_GATE"
DEFAULT_MAX_STEPS = 256
_CMP = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
        ">=": lambda a, b: a >= b, "==": lambda a, b: a == b, "!=": lambda a, b: a != b}
_FMT = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def nsi_gate_enabled() -> bool:
    return os.environ.get(ENABLE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


class GraphError(ValueError):
    """Malformed graph or expression."""


@dataclass(frozen=True)
class FactState:
    facts: FrozenSet[tuple] = frozenset()
    unknown: FrozenSet[str] = frozenset()

    @classmethod
    def of(cls, facts: Iterable[tuple] = (), unknown: Iterable[str] = ()) -> "FactState":
        return cls(frozenset(tuple(f) for f in facts), frozenset(unknown))


@dataclass(frozen=True)
class DataOp:
    var: str
    pattern: tuple  # e.g. ("failing", "?") ; '?' marks the selected slot; '$v' refs
    next: str


@dataclass(frozen=True)
class CheckOp:
    cond: tuple
    then: str
    orelse: str


@dataclass(frozen=True)
class LoopOp:
    cond: tuple
    body: str
    exit: str
    max_iter: int = 8


@dataclass(frozen=True)
class PrimitiveOp:
    template: str
    next: str


@dataclass(frozen=True)
class TerminalOp:
    success: bool
    diagnosis: str = ""


Node = Union[DataOp, CheckOp, LoopOp, PrimitiveOp, TerminalOp]


@dataclass(frozen=True)
class WorkflowGraph:
    entry: str
    nodes: Tuple[Tuple[str, Node], ...]

    @classmethod
    def build(cls, entry: str, nodes: Dict[str, Node]) -> "WorkflowGraph":
        g = cls(entry, tuple(sorted(nodes.items())))
        validate(g)
        return g

    def node_map(self) -> Dict[str, Node]:
        return dict(self.nodes)

    def complexity(self) -> int:
        return len(self.nodes)


def _cond_preds(cond: Any) -> None:
    if not isinstance(cond, tuple) or not cond:
        raise GraphError(f"malformed expression {cond!r}")
    op = cond[0]
    if op == "fact":
        if len(cond) < 2 or not isinstance(cond[1], str):
            raise GraphError("fact needs a predicate name")
    elif op == "not":
        if len(cond) != 2:
            raise GraphError("not takes one operand")
        _cond_preds(cond[1])
    elif op in ("and", "or"):
        if len(cond) < 2:
            raise GraphError(f"{op} needs operands")
        for c in cond[1:]:
            _cond_preds(c)
    elif op == "cmp":
        if len(cond) != 4 or cond[1] not in _CMP or not isinstance(cond[2], tuple) \
                or cond[2].count("?") != 1 or not isinstance(cond[3], (int, float)) \
                or isinstance(cond[3], bool):
            raise GraphError(f"malformed cmp {cond!r}")
    else:
        raise GraphError(f"unknown operator {op!r}")


def validate(g: WorkflowGraph) -> None:
    nm = g.node_map()
    if g.entry not in nm:
        raise GraphError("entry node missing")
    for nid, n in nm.items():
        if isinstance(n, DataOp):
            refs = [n.next]
            if not n.pattern or n.pattern.count("?") != 1:
                raise GraphError(f"{nid}: DataOp pattern needs exactly one '?' slot")
        elif isinstance(n, CheckOp):
            _cond_preds(n.cond)
            refs = [n.then, n.orelse]
        elif isinstance(n, LoopOp):
            _cond_preds(n.cond)
            if n.max_iter < 1:
                raise GraphError(f"{nid}: loop bound must be >= 1")
            refs = [n.body, n.exit]
        elif isinstance(n, PrimitiveOp):
            refs = [n.next]
        elif isinstance(n, TerminalOp):
            refs = []
        else:
            raise GraphError(f"{nid}: unknown node type {type(n).__name__}")
        for r in refs:
            if r not in nm:
                raise GraphError(f"{nid}: dangling reference {r!r}")


class _Unknown(Exception):
    pass


class _Unbound(Exception):
    pass


def _resolve(arg: Any, env: Dict[str, Any]) -> Any:
    if isinstance(arg, str) and arg.startswith("$"):
        if arg[1:] not in env:
            raise _Unbound(arg)
        return env[arg[1:]]
    return arg


def _match(pattern: tuple, fs: FactState, env: Dict[str, Any]) -> List[Any]:
    if pattern[0] in fs.unknown:
        raise _Unknown(pattern[0])
    pat = tuple(_resolve(a, env) for a in pattern)
    out = []
    for f in fs.facts:
        if len(f) != len(pat):
            continue
        hit = None
        for p, v in zip(pat, f):
            if p == "?":
                hit = v
            elif p != v:
                break
        else:
            out.append(hit)
    return sorted(out, key=repr)


def evaluate_cond(cond: tuple, fs: FactState, env: Dict[str, Any]) -> bool:
    op = cond[0]
    if op == "fact":
        if cond[1] in fs.unknown:
            raise _Unknown(cond[1])
        return tuple(_resolve(a, env) for a in cond[1:]) in fs.facts
    if op == "not":
        return not evaluate_cond(cond[1], fs, env)
    if op == "and":
        return all(evaluate_cond(c, fs, env) for c in cond[1:])
    if op == "or":
        return any(evaluate_cond(c, fs, env) for c in cond[1:])
    vals = [v for v in _match(cond[2], fs, env) if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not vals:
        raise _Unknown(cond[2][0])
    return _CMP[cond[1]](vals[0], cond[3])


@dataclass
class ExecTrace:
    steps: List[Tuple[str, Optional[str], str]] = field(default_factory=list)  # (kind, action, node)
    status: str = "running"  # success | failure | fallback
    diagnosis: str = ""

    @property
    def primitives(self) -> List[str]:
        return [a for k, a, _ in self.steps if k == "primitive" and a is not None]


FactProvider = Callable[[int], FactState]


def execute(g: WorkflowGraph, facts: Union[FactState, FactProvider], *,
            max_steps: int = DEFAULT_MAX_STEPS, max_primitives: Optional[int] = None) -> ExecTrace:
    """Interpret ``g``. ``facts`` is a state or ``k -> state`` (k = primitives emitted)."""
    provider: FactProvider = facts if callable(facts) else (lambda _k, _f=facts: _f)
    nm = g.node_map()
    env: Dict[str, Any] = {}
    loops: Dict[str, int] = {}
    tr = ExecTrace()
    nid = g.entry
    for _ in range(max_steps):
        n = nm[nid]
        fs = provider(len(tr.primitives))
        try:
            if isinstance(n, TerminalOp):
                tr.status = "success" if n.success else "failure"
                tr.diagnosis = n.diagnosis
                return tr
            if isinstance(n, DataOp):
                sel = _match(n.pattern, fs, env)
                tr.steps.append(("think", None, nid))
                if not sel:
                    tr.status, tr.diagnosis = "fallback", f"empty_selection:{nid}"
                    return tr
                env[n.var] = sel[0]
                nid = n.next
            elif isinstance(n, CheckOp):
                tr.steps.append(("think", None, nid))
                nid = n.then if evaluate_cond(n.cond, fs, env) else n.orelse
            elif isinstance(n, LoopOp):
                tr.steps.append(("think", None, nid))
                if evaluate_cond(n.cond, fs, env):
                    loops[nid] = loops.get(nid, 0) + 1
                    if loops[nid] > n.max_iter:
                        tr.status, tr.diagnosis = "failure", f"loop_bound:{nid}"
                        return tr
                    nid = n.body
                else:
                    nid = n.exit
            else:
                assert isinstance(n, PrimitiveOp)
                missing = [v for v in _FMT.findall(n.template) if v not in env]
                if missing:
                    raise _Unbound(missing[0])
                tr.steps.append(("primitive", n.template.format(**env), nid))
                nid = n.next
                if max_primitives is not None and len(tr.primitives) >= max_primitives:
                    tr.status, tr.diagnosis = "truncated", ""
                    return tr
        except _Unknown as e:
            tr.status, tr.diagnosis = "fallback", f"unknown_fact:{e.args[0]}"
            return tr
        except _Unbound as e:
            tr.status, tr.diagnosis = "failure", f"unbound_var:{e.args[0]}"
            return tr
    tr.status, tr.diagnosis = "failure", "step_budget"
    return tr


def first_primitive(g: WorkflowGraph, facts: Union[FactState, Iterable[tuple]]) -> Optional[str]:
    fs = facts if isinstance(facts, FactState) else FactState.of(facts)
    tr = execute(g, fs, max_primitives=1)
    return tr.primitives[0] if tr.primitives else None


# ---- action-synchronized trace consistency --------------------------------
@dataclass(frozen=True)
class Demo:
    demo_id: str
    steps: Tuple[Tuple[FactState, str], ...]  # (state before action, expert action)
    final: FactState = FactState()


@dataclass
class Consistency:
    covered: Set[Tuple[str, int]] = field(default_factory=set)
    consistent: Set[str] = field(default_factory=set)
    invalid: Dict[str, str] = field(default_factory=dict)


def trace_consistency(g: Optional[WorkflowGraph], demos: Sequence[Demo]) -> Consistency:
    out = Consistency()
    if g is None:
        return out
    for d in demos:
        def prov(k: int, _d: Demo = d) -> FactState:
            return _d.steps[k][0] if k < len(_d.steps) else _d.final

        tr = execute(g, prov, max_primitives=len(d.steps) + 1)
        if tr.diagnosis.startswith("unbound_var"):
            out.invalid[d.demo_id] = tr.diagnosis
        prims = tr.primitives
        ok = True
        for k, (_, expert) in enumerate(d.steps):
            if k < len(prims) and prims[k] == expert:
                out.covered.add((d.demo_id, k))
            else:
                ok = False
                break
        if ok and len(prims) == len(d.steps) and tr.status == "success":
            out.consistent.add(d.demo_id)
    return out


@dataclass
class MergeDecision:
    accept: bool
    reason: str
    gained: Set[Tuple[str, int]] = field(default_factory=set)
    lost: Set[Tuple[str, int]] = field(default_factory=set)
    objective: float = 0.0


def merge_gate(current: Optional[WorkflowGraph], candidate: WorkflowGraph, demos: Sequence[Demo], *,
               complexity_penalty: float = 0.01) -> MergeDecision:
    """Accept iff candidate preserves all prior coverage/consistency and strictly expands it."""
    try:
        validate(candidate)
    except GraphError as e:
        return MergeDecision(False, f"malformed:{e}")
    cur, new = trace_consistency(current, demos), trace_consistency(candidate, demos)
    lost, gained = cur.covered - new.covered, new.covered - cur.covered
    obj = len(new.covered) - complexity_penalty * candidate.complexity()
    if new.invalid:
        return MergeDecision(False, "invalid_binding", gained, lost, obj)
    if lost:
        return MergeDecision(False, "coverage_regression", gained, lost, obj)
    if cur.consistent - new.consistent:
        return MergeDecision(False, "consistency_regression", gained, lost, obj)
    if not gained:
        return MergeDecision(False, "no_strict_expansion", gained, lost, obj)
    return MergeDecision(True, "accepted", gained, lost, obj)


def merge_learned_rule(selector: Any, candidate: WorkflowGraph, demos: Sequence[Demo], *,
                       enabled: Optional[bool] = None) -> MergeDecision:
    """Install ``candidate`` as ``selector.rules`` only when the (default-OFF) gate accepts."""
    if not (nsi_gate_enabled() if enabled is None else enabled):
        return MergeDecision(False, "gate_disabled")
    dec = merge_gate(getattr(selector, "rules", None), candidate, demos)
    if dec.accept:
        selector.rules = candidate
    return dec
