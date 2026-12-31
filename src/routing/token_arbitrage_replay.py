"""Offline mid-turn Token Arbitrage replay (0-CU, no live routing changes).

Frontier streams top-20 logprobs; when the rolling 64-token mean entropy (nats)
falls below theta the frontier is cancelled and k small-model continuations race;
the first REPL-parser-valid, loop-guard-clean completion commits (no judge).
Otherwise fall back to the frontier regenerating/finishing the turn.
"""
from __future__ import annotations

import ast
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

WINDOW = 64
THETAS = (0.02, 0.05, 0.2)
K_ATTEMPTS = 3


def token_entropy(logprobs: Sequence[float]) -> float:
    """Shannon entropy in nats, H = -sum p*log(p), from top-n log-probabilities (p=exp(lp))."""
    h = 0.0
    for lp in logprobs:
        p = math.exp(lp)
        if p > 0.0:
            h -= p * math.log(p)
    return h


class RollingEntropy:
    """Rolling mean of per-token entropy over the last ``window`` tokens."""

    def __init__(self, window: int = WINDOW) -> None:
        self.window = window
        self._buf: deque[float] = deque(maxlen=window)
        self._sum = 0.0

    def push(self, h: float) -> float | None:
        """Add one entropy; return the mean once the window is full, else None."""
        if len(self._buf) == self.window:
            self._sum -= self._buf[0]
        self._buf.append(h)
        self._sum += h
        return self.mean() if len(self._buf) == self.window else None

    def mean(self) -> float:
        return self._sum / len(self._buf) if self._buf else 0.0


def find_handoff(per_token_logprobs: Sequence[Sequence[float]], theta: float,
                 window: int = WINDOW) -> int | None:
    """Index (tokens emitted by frontier, inclusive) at which rolling mean < theta, else None."""
    r = RollingEntropy(window)
    for i, lps in enumerate(per_token_logprobs):
        m = r.push(token_entropy(lps))
        if m is not None and m < theta:
            return i + 1
    return None


def loop_guard_blocks(tokens: Sequence[str], max_repeat: int = 8, ngram_max: int = 4,
                      min_ngram_reps: int = 4) -> bool:
    """True if tokens show a degenerate loop: one token repeated > max_repeat in a row,
    or an n-gram (n<=ngram_max) repeated >= min_ngram_reps times consecutively at the tail."""
    run = 1
    for a, b in zip(tokens, tokens[1:]):
        run = run + 1 if a == b else 1
        if run > max_repeat:
            return True
    for n in range(2, ngram_max + 1):
        if len(tokens) >= n * min_ngram_reps:
            tail = list(tokens[-n:])
            if all(list(tokens[-n * (j + 1):len(tokens) - n * j]) == tail for j in range(min_ngram_reps)):
                return True
    return False


def repl_parser_valid(text: str) -> bool:
    """Valid iff text parses as Python and contains at least one call (an agent action)."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    return any(isinstance(n, ast.Call) for n in ast.walk(tree))


@dataclass
class Attempt:
    """One small-model continuation: tokens, whether it self-terminated, and finish latency (s)."""
    tokens: list[str]
    terminated: bool
    latency_s: float
    server: str = ""

    @property
    def text(self) -> str:
        return "".join(self.tokens)


@dataclass
class Dispatch:
    outcome: str  # commit | fallback_terminated | fallback_frontier
    winner: int | None
    loop_blocks: int
    latency_s: float


def dispatch_k(attempts: Sequence[Attempt], k: int = K_ATTEMPTS) -> Dispatch:
    """Race up to k attempts: earliest-finishing loop-clean, terminated, parser-valid one commits.
    Else earliest loop-clean terminated one; else frontier fallback (outcome fallback_frontier)."""
    order = sorted(range(min(k, len(attempts))), key=lambda i: attempts[i].latency_s)
    blocks = 0
    clean_terminated: list[int] = []
    for i in order:
        a = attempts[i]
        if loop_guard_blocks(a.tokens):
            blocks += 1
            continue
        if not a.terminated:
            continue
        if repl_parser_valid(a.text):
            return Dispatch("commit", i, blocks, a.latency_s)
        clean_terminated.append(i)
    if clean_terminated:
        i = clean_terminated[0]
        return Dispatch("fallback_terminated", i, blocks, attempts[i].latency_s)
    worst = max((attempts[i].latency_s for i in order), default=0.0)
    return Dispatch("fallback_frontier", None, blocks, worst)


@dataclass
class Turn:
    """Recorded frontier turn plus the small-model attempts available if handed off."""
    logprobs: list[list[float]]
    total_tokens: int
    attempts: list[Attempt] = field(default_factory=list)


@dataclass
class ReplayParams:
    frontier_s_per_tok: float = 0.030
    small_s_per_tok: float = 0.008
    rho: float = 0.1  # small/frontier per-token cost ratio


def replay_turn(turn: Turn, theta: float | None, p: ReplayParams | None = None) -> dict:
    """Simulate one turn. theta=None is frontier-only baseline. Savings are in frontier-token-equivalents."""
    p = p or ReplayParams()
    full_lat = turn.total_tokens * p.frontier_s_per_tok
    res = {"triggered": False, "committed": False, "fallback": False, "loop_blocks": 0,
           "token_saving": 0.0, "latency_saving_s": 0.0}
    if theta is None:
        return res
    h = find_handoff(turn.logprobs, theta)
    if h is None or h >= turn.total_tokens:
        return res
    res["triggered"] = True
    d = dispatch_k(turn.attempts)
    res["loop_blocks"] = d.loop_blocks
    fr_prefix_lat = h * p.frontier_s_per_tok
    if d.outcome == "fallback_frontier":
        res["fallback"] = True  # frontier regenerates whole turn: wasted prefix + full redo
        res["token_saving"] = -float(h)
        res["latency_saving_s"] = -(fr_prefix_lat + max(d.latency_s, 0.0))
        return res
    n_small = len(turn.attempts[d.winner].tokens)
    small_cost = sum(len(a.tokens) for a in turn.attempts[:K_ATTEMPTS]) * p.rho
    res["committed"] = d.outcome == "commit"
    res["fallback"] = d.outcome != "commit"
    remaining = turn.total_tokens - h
    res["token_saving"] = remaining - small_cost
    res["latency_saving_s"] = full_lat - (fr_prefix_lat + d.latency_s)
    _ = n_small
    return res


def replay(turns: Sequence[Turn], theta: float | None, p: ReplayParams | None = None) -> dict:
    n = len(turns)
    rs = [replay_turn(t, theta, p) for t in turns]
    trig = sum(r["triggered"] for r in rs)
    return {
        "theta": theta,
        "turns": n,
        "triggered": trig,
        "commit_rate": (sum(r["committed"] for r in rs) / trig) if trig else 0.0,
        "fallback_rate": (sum(r["fallback"] for r in rs) / trig) if trig else 0.0,
        "loop_guard_blocks": sum(r["loop_blocks"] for r in rs),
        "token_savings_total": sum(r["token_saving"] for r in rs),
        "token_savings_frac": (sum(r["token_saving"] for r in rs) / max(1, sum(t.total_tokens for t in turns))),
        "latency_savings_s": sum(r["latency_saving_s"] for r in rs),
    }
