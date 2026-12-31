import json
import runpy
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from src.swarm_bench.bus import SwarmBus
from src.swarm_bench.ledger import BudgetExceeded, TokenLedger, Usage
from src.swarm_bench.topology import Topology

POLICY = """
participants = ["lead", "worker", "reader", "outsider"]

[contacts]
lead = ["worker"]

[channels.board]
members = ["lead", "worker", "reader"]
posters = ["lead", "worker"]
mention_only = true

[channels.closed]
members = ["lead"]
"""


@pytest.fixture
def topology():
    return Topology.from_toml(POLICY)


def test_topology(topology):
    assert topology.contacts["worker"] == {"lead"}
    assert topology.contacts["outsider"] == set()
    assert topology.channels["board"].mention_only
    assert topology.channels["closed"].posters == set()
    with pytest.raises(ValueError):
        Topology.from_toml(POLICY.replace('lead = ["worker"]', 'lead = ["unknown"]'))
    with pytest.raises(ValueError):
        Topology.from_toml(POLICY.replace('posters = ["lead", "worker"]', 'posters = ["outsider"]'))


def test_threads_and_direct_messages(topology):
    with SwarmBus.open(topology) as bus:
        root = bus.post("lead", "root", channel="board")
        reply = bus.post("worker", "reply", channel="board", parent_id=root.id)
        nested = bus.post("lead", "nested", channel="board", parent_id=reply.id)
        dm = bus.post("lead", "private", recipient="worker")
        answer = bus.post("worker", "reply", recipient="lead", parent_id=dm.id)
        assert nested.parent_id == reply.id
        assert root.thread_id == reply.thread_id == nested.thread_id == root.id
        assert answer.thread_id == dm.id
        assert bus.read("reader") == [root, reply, nested]
        assert bus.read("worker") == [root, reply, nested, dm, answer]
        assert bus.read("outsider") == []
        with pytest.raises(PermissionError):
            bus.post("lead", "cross-route", recipient="worker", parent_id=root.id)


@pytest.mark.parametrize(
    ("sender", "destination"),
    [
        ("unknown", {"channel": "board"}),
        ("outsider", {"channel": "board"}),
        ("reader", {"channel": "board"}),
        ("lead", {"channel": "closed"}),
        ("lead", {"channel": "missing"}),
        ("worker", {"recipient": "reader"}),
        ("lead", {"recipient": "unknown"}),
    ],
)
def test_policy_denial(topology, sender, destination):
    with SwarmBus.open(topology) as bus:
        with pytest.raises(PermissionError):
            bus.post(sender, "denied", **destination)
        assert bus.read("lead") == []


def test_persistent_reader_offsets(topology, tmp_path):
    path = tmp_path / "run.sqlite3"
    with SwarmBus.open(topology, path) as bus:
        first = bus.post("lead", "first", channel="board")
        assert bus.read("worker") == [first]
        second = bus.post("lead", "second", channel="board")
    with SwarmBus.open(topology, path) as bus:
        third = bus.post("worker", "third", channel="board", parent_id=first.id)
        assert bus.read("worker") == [second, third]
        assert bus.read("reader") == [first, second, third]
    with SwarmBus.open(topology, path) as bus:
        assert bus.read("worker") == bus.read("reader") == []


def test_wait_mention_gate_and_non_consuming_delivery(topology):
    with SwarmBus.open(topology) as bus:
        unmentioned = bus.post("lead", "hello @worker-extra", channel="board")
        assert bus.wait("worker", timeout=0.01).reason == "timeout"
        mentioned = bus.post("lead", "hello @worker", channel="board")
        assert bus.wait("worker", timeout=0).message == mentioned
        assert bus.wait("worker", timeout=0).message == mentioned
        assert bus.read("worker") == [unmentioned, mentioned]
        dm = bus.post("lead", "direct", recipient="worker")
        assert bus.wait("worker", timeout=0).message == dm


@pytest.mark.parametrize(
    ("action", "reason"), [("post", "message"), ("pause", "paused"), ("cancel", "cancelled")]
)
def test_blocking_wait_and_control(topology, monkeypatch, action, reason):
    with SwarmBus.open(topology) as bus, ThreadPoolExecutor(max_workers=1) as pool:
        entered = Event()
        original_wait = bus._changed.wait

        def signal_wait(timeout=None):
            entered.set()
            return original_wait(timeout)

        monkeypatch.setattr(bus._changed, "wait", signal_wait)
        pending = pool.submit(bus.wait, "worker", 2)
        assert entered.wait(1)
        assert not pending.done()
        if action == "post":
            bus.post("lead", "@worker ready", channel="board")
        else:
            bus.control("worker", action)
        assert pending.result(timeout=1).reason == reason
        if action == "pause":
            assert bus.read("worker") == []
            bus.control("worker", "resume")
            assert bus.wait("worker", timeout=0).reason == "timeout"
        if action == "cancel":
            assert bus.read("worker") == []
            bus.control("worker", "resume")
            assert bus.wait("worker", timeout=0).reason == "cancelled"


def test_ledger_atomic_limits():
    ledger = TokenLedger(5, chatter_tokens=1)
    ledger.charge(Usage(prompt_tokens=8, cached_prompt_tokens=4, completion_tokens=1, wall_ms=7))
    ledger.charge(Usage(completion_tokens=1, message_count=1), chatter=True)
    before = ledger.snapshot()
    assert before["weighted_tokens"] == 3.08
    assert before["prompt_tokens"] == 8
    assert before["completion_tokens"] == 2
    assert before["wall_ms"] == 7
    assert before["message_count"] == 1
    with pytest.raises(BudgetExceeded, match="chatter"):
        ledger.charge(Usage(completion_tokens=1, message_count=1), chatter=True)
    with pytest.raises(BudgetExceeded, match="arm"):
        ledger.charge(Usage(completion_tokens=2))
    assert ledger.snapshot() == before
    ledger.charge(Usage(prompt_tokens=4, cached_prompt_tokens=4, completion_tokens=1))
    assert ledger.snapshot()["weighted_tokens"] == 4.16


@pytest.mark.parametrize(("budget", "cap"), [(128, 12), (10, 0)])
def test_full_cli_without_network(monkeypatch, capsys, budget, cap):
    def blocked(*args, **kwargs):
        pytest.fail("the offline CLI attempted a socket connection")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    script = Path(__file__).resolve().parents[2] / "scripts/benchmark/swarm_letta_bench.py"
    monkeypatch.setattr(
        sys,
        "argv",
        [str(script), "--dry-run", "--budget-tokens", str(budget), "--chatter-tokens", str(cap)],
    )
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(script), run_name="__main__")
    assert exit_info.value.code == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["mode"] == "dry-run"
    a, b = receipt["tracks"]["A"], receipt["tracks"]["B"]
    assert [row["arm"] for row in a] == [
        "hierarchical_delegation",
        "scripted_pipeline",
        "capped_peer_to_peer",
    ]
    assert [row["arm"] for row in b] == [
        "mixed_family_integrator",
        "clean_context_relay",
        "restarted_single_agent",
        "best_of_k_solo",
    ]
    for row in a + b:
        assert row["cost"]["budget_tokens"] == budget
        assert row["cost"]["weighted_tokens"] <= budget
    assert a[2]["cost"]["chatter_tokens"] <= cap
    if budget == 128:
        assert [row["metrics"]["verified_completions"] for row in a] == [4, 4, 4]
        assert [row["cost"]["message_count"] for row in a] == [16, 0, 4]
        assert b[0]["metrics"]["shared_failures"]
        assert all(len(row["metrics"]["score_curve"]) == 4 for row in b)
    else:
        assert a[2]["cost"]["message_count"] == 0
