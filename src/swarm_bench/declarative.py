"""Declarative single-YAML swarm topology: spawn rights, terminal outcomes, sleep, replay."""

import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Callable

import yaml

IDENT = re.compile(r"[A-Za-z0-9_-]+")
TERMINAL = ("reply", "failure_notice", "no_answer_receipt")


class SpawnDenied(ValueError):
    """Raised when a spawn would escalate permissions or overdraw the parent budget."""


@dataclass(frozen=True)
class AgentSpec:
    name: str
    parent: str | None
    budget: int
    permissions: frozenset[str]
    model: str = "local"
    expect_reply: bool = True


@dataclass(frozen=True)
class DeclarativeTopology:
    agents: dict[str, AgentSpec]
    acp_allowlist: frozenset[str]

    def children(self, name: str) -> list[str]:
        return sorted(a.name for a in self.agents.values() if a.parent == name)

    def check_model(self, model: str) -> bool:
        """Local-model ACP allowlist; fail closed on anything unlisted."""
        return model in self.acp_allowlist


def load_declarative(source: str) -> DeclarativeTopology:
    try:
        data = yaml.safe_load(source)
    except yaml.YAMLError as error:
        raise ValueError(f"invalid YAML: {error}") from error
    if not isinstance(data, dict) or data.keys() - {"agents", "acp_allowlist"}:
        raise ValueError("unknown or missing top-level setting")
    raw = data.get("agents")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("agents table required")
    allow = data.get("acp_allowlist", [])
    if not isinstance(allow, list) or not all(isinstance(m, str) for m in allow):
        raise ValueError("acp_allowlist must be a list of model names")
    agents: dict[str, AgentSpec] = {}
    for name, rules in raw.items():
        if not IDENT.fullmatch(str(name)) or not isinstance(rules, dict):
            raise ValueError(f"invalid agent {name!r}")
        if rules.keys() - {"parent", "budget", "permissions", "model", "expect_reply"}:
            raise ValueError(f"unknown setting for {name}")
        budget = rules.get("budget")
        perms = rules.get("permissions", [])
        if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
            raise ValueError(f"{name}: budget must be a non-negative int")
        if not isinstance(perms, list) or not all(isinstance(p, str) for p in perms):
            raise ValueError(f"{name}: permissions must be a list of strings")
        expect = rules.get("expect_reply", True)
        if not isinstance(expect, bool):
            raise ValueError(f"{name}: expect_reply must be bool")
        agents[name] = AgentSpec(
            name, rules.get("parent"), budget, frozenset(perms), str(rules.get("model", "local")), expect
        )
    roots = [a for a in agents.values() if a.parent is None]
    if len(roots) != 1:
        raise ValueError("exactly one root agent required")
    spent: dict[str, int] = {}
    for a in agents.values():
        if a.parent is None:
            continue
        p = agents.get(a.parent)
        if p is None or a.parent == a.name:
            raise SpawnDenied(f"{a.name}: unknown parent {a.parent!r}")
        if not a.permissions <= p.permissions:
            raise SpawnDenied(f"{a.name}: permission escalation over {p.name}")
        spent[p.name] = spent.get(p.name, 0) + a.budget
        if spent[p.name] > p.budget:
            raise SpawnDenied(f"{p.name}: children overdraw parent token budget")
    for a in agents.values():  # cycle check
        seen, cur = set(), a
        while cur.parent is not None:
            if cur.name in seen:
                raise SpawnDenied("parent cycle")
            seen.add(cur.name)
            cur = agents[cur.parent]
    topo = DeclarativeTopology(agents, frozenset(allow))
    for a in agents.values():
        if not topo.check_model(a.model):
            raise SpawnDenied(f"{a.name}: model {a.model!r} not in ACP allowlist")
    return topo


class EventLog:
    """SQLite event timeline with replay and live-steering injections."""

    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT,"
            "ts REAL, agent TEXT, kind TEXT, payload TEXT)"
        )

    def append(self, agent: str, kind: str, **payload) -> int:
        cur = self.db.execute(
            "INSERT INTO events(ts,agent,kind,payload) VALUES(?,?,?,?)",
            (time.time(), agent, kind, json.dumps(payload, sort_keys=True)),
        )
        self.db.commit()
        return cur.lastrowid

    def replay(self, agent: str | None = None) -> list[dict]:
        q = "SELECT seq,agent,kind,payload FROM events"
        args: tuple = ()
        if agent:
            q, args = q + " WHERE agent=?", (agent,)
        rows = self.db.execute(q + " ORDER BY seq", args).fetchall()
        return [{"seq": s, "agent": a, "kind": k, **json.loads(p)} for s, a, k, p in rows]

    def steer(self, agent: str, text: str) -> int:
        return self.append(agent, "steer", text=text)

    def pending_steers(self, agent: str, after_seq: int = 0) -> list[str]:
        return [e["text"] for e in self.replay(agent) if e["kind"] == "steer" and e["seq"] > after_seq]


@dataclass
class Runtime:
    """Enforces budgets, guaranteed terminal outcomes, sleep-until-mail and respawn."""

    topology: DeclarativeTopology
    log: EventLog = field(default_factory=EventLog)
    slots: int = 1
    respawn_hook: Callable[[str, str], bool] | None = None
    used: dict[str, int] = field(default_factory=dict)
    asleep: set[str] = field(default_factory=set)
    mail: dict[str, list[str]] = field(default_factory=dict)
    open_requests: dict[int, str] = field(default_factory=dict)
    outcomes: dict[int, str] = field(default_factory=dict)
    held: set[str] = field(default_factory=set)
    _next: int = 1

    def acquire_slot(self, agent: str) -> bool:
        if agent in self.held:
            return True
        if len(self.held) >= self.slots:
            return False
        self.held.add(agent)
        return True

    def charge(self, agent: str, tokens: int) -> None:
        total = self.used.get(agent, 0) + tokens
        if total > self.topology.agents[agent].budget:
            self.log.append(agent, "budget_exceeded", tokens=tokens)
            raise SpawnDenied(f"{agent}: budget exceeded")
        self.used[agent] = total

    def sleep_until_mail(self, agent: str) -> None:
        """Turn-ending sleep: releases the llama-server slot until mail arrives."""
        self.held.discard(agent)
        self.asleep.add(agent)
        self.log.append(agent, "sleep")

    def deliver(self, to: str, body: str) -> bool:
        self.mail.setdefault(to, []).append(body)
        self.log.append(to, "mail", body=body)
        if to in self.asleep and self.acquire_slot(to):
            self.asleep.discard(to)
            self.log.append(to, "wake")
            return True
        return False

    def request(self, sender: str, to: str) -> int:
        rid = self._next
        self._next += 1
        if self.topology.agents[sender].expect_reply:
            self.open_requests[rid] = to
        self.log.append(sender, "request", rid=rid, to=to)
        return rid

    def resolve(self, rid: int, kind: str, body: str = "") -> str:
        if kind not in TERMINAL:
            raise ValueError("non-terminal outcome")
        if rid in self.outcomes:
            return self.outcomes[rid]  # exactly one terminal state
        self.outcomes[rid] = kind
        self.open_requests.pop(rid, None)
        self.log.append("runtime", kind, rid=rid, body=body)
        return kind

    def close_turn(self, agent: str, rid: int, replied: str | None) -> str:
        """End of turn: reply if given, else guarantee a receipt."""
        if replied is not None:
            return self.resolve(rid, "reply", replied)
        return self.resolve(rid, "no_answer_receipt")

    def agent_died(self, agent: str, reason: str) -> list[str]:
        self.held.discard(agent)
        out = []
        for rid, to in list(self.open_requests.items()):
            if to == agent:
                out.append(self.resolve(rid, "failure_notice", reason))
        respawned = bool(self.respawn_hook and self.respawn_hook(agent, reason))
        self.log.append(agent, "respawn" if respawned else "respawn_declined")
        return out
