import importlib.util
import json
import math
from pathlib import Path

import pytest

from src.routing.token_arbitrage_replay import (
    Attempt, RollingEntropy, Turn, dispatch_k, find_handoff, loop_guard_blocks,
    replay, replay_turn, repl_parser_valid, token_entropy,
)

_spec = importlib.util.spec_from_file_location(
    "cli", Path(__file__).resolve().parents[2] / "scripts/analysis/rtg_tokenarb_midturn_replay.py")
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)


def test_entropy_exact_nats():
    assert token_entropy([math.log(0.5), math.log(0.5)]) == pytest.approx(math.log(2))
    assert token_entropy([0.0]) == pytest.approx(0.0)
    assert token_entropy(cli._lp(0.9)) == pytest.approx(
        -(0.9 * math.log(0.9) + 19 * (0.1 / 19) * math.log(0.1 / 19)))


def test_window_requires_64_tokens():
    r = RollingEntropy()
    assert all(r.push(0.0) is None for _ in range(63))
    assert r.push(0.0) == 0.0


def test_threshold_boundaries():
    lps = [cli._lp(0.9999)] * 64
    h = token_entropy(lps[0])
    assert find_handoff(lps, h + 1e-9) == 64
    assert find_handoff(lps, h * (1 - 1e-6)) is None
    assert find_handoff(lps[:63], 1.0) is None


def test_rolling_drop_triggers_late():
    lps = [cli._lp(0.5)] * 64 + [cli._lp(0.99999)] * 200
    i = find_handoff(lps, 0.2)
    assert i is not None and i > 64


def test_first_valid_commit_no_judge():
    good = ["f", "(", ")"]
    atts = [Attempt(["x", "("], True, 0.1), Attempt(good, True, 0.3), Attempt(good, True, 0.2)]
    d = dispatch_k(atts)
    assert d.outcome == "commit" and d.winner == 2


def test_loop_guard_rejects_and_frontier_fallback():
    loop = Attempt(["a"] * 20, False, 0.1)
    assert loop_guard_blocks(loop.tokens)
    assert loop_guard_blocks(["a", "b"] * 6)
    d = dispatch_k([loop, Attempt(["f", "("], False, 0.2), Attempt(["(", "b"], False, 0.3)])
    assert d.outcome == "fallback_frontier" and d.loop_blocks == 1 and d.winner is None


def test_terminated_but_unparseable_fallback():
    d = dispatch_k([Attempt(["(", "b"], True, 0.2)])
    assert d.outcome == "fallback_terminated" and not repl_parser_valid("(b")


def test_replay_turn_savings_and_fallback():
    lps = [cli._lp(0.99999)] * 300
    good = [Attempt(["f", "(", ")"], True, 0.1)] * 3
    r = replay_turn(Turn(lps, 300, good), 0.05)
    assert r["committed"] and r["token_saving"] > 0 and r["latency_saving_s"] > 0
    bad = [Attempt(["a"] * 20, False, 0.1)] * 3
    r = replay_turn(Turn(lps, 300, bad), 0.05)
    assert r["fallback"] and r["token_saving"] < 0 and r["loop_blocks"] == 3
    assert replay_turn(Turn(lps, 300, good), None)["triggered"] is False


def test_receipt_generation(tmp_path):
    out = tmp_path / "r.json"
    assert cli.main(["--out", str(out), "--turns", "40"]) == 0
    d = json.loads(out.read_text())
    assert set(d["thetas"]) == {"0.02", "0.05", "0.2"}
    assert d["frontier_only"]["token_savings_total"] == 0.0
    for v in d["thetas"].values():
        for key in ("commit_rate", "fallback_rate", "loop_guard_blocks",
                    "token_savings_total", "latency_savings_s"):
            assert key in v
    assert replay(cli.synth_turns(5, 1), 0.2)["turns"] == 5
