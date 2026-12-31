"""Deterministic CPU-only replay of the coordination and escalation arms."""

from math import ceil

from .bus import SwarmBus
from .ledger import BudgetExceeded, TokenLedger, Usage
from .topology import Topology

DEFAULT_TOPOLOGY = """
participants = ["lead", "worker-a", "worker-b"]

[contacts]
lead = ["worker-a", "worker-b"]
worker-a = ["worker-b"]

[channels.failures]
members = ["lead", "worker-a", "worker-b"]
posters = ["worker-a", "worker-b"]
mention_only = true
"""

TRACK_A = ("hierarchical_delegation", "scripted_pipeline", "capped_peer_to_peer")
TRACK_B = (
    "mixed_family_integrator",
    "clean_context_relay",
    "restarted_single_agent",
    "best_of_k_solo",
)

REQUESTS = (7, 11, 5, 13)
DEFAULT_BUDGET = 128
TARGET = 27
VALUES = (4, 7, 12, 16, 20)
SOLO_STARTS = (1, 8, 16, 2)


def _send(bus: SwarmBus, ledger: TokenLedger, sender: str, body: str, **destination):
    ledger.charge(Usage(completion_tokens=len(body.split()), message_count=1), chatter=True)
    return bus.post(sender, body, **destination)


def _receive(bus: SwarmBus, participant: str, message_id: int) -> str:
    wake = bus.wait(participant, timeout=0)
    if wake.reason != "message":
        raise RuntimeError(f"expected a message for {participant}, got {wake.reason}")
    return next(message.body for message in bus.read(participant) if message.id == message_id)


def _throughput(arm: str, bus: SwarmBus, ledger: TokenLedger) -> dict:
    clock = round_trips = 0
    slot_busy = [0, 0]
    latencies = []
    for value in REQUESTS:
        started = clock
        try:
            inputs = [value, value]
            if arm == "hierarchical_delegation":
                ledger.charge(Usage(prompt_tokens=8, completion_tokens=4, wall_ms=2))
                clock += 2
                assignments = []
                for slot, worker in enumerate(("worker-a", "worker-b")):
                    task = _send(bus, ledger, "lead", str(value), recipient=worker)
                    assignments.append(task)
                    inputs[slot] = int(_receive(bus, worker, task.id))
            left, right = inputs[0], inputs[1] + 1
            ledger.charge(
                Usage(
                    prompt_tokens=16,
                    completion_tokens=8,
                    cached_prompt_tokens=4,
                    wall_ms=left + right,
                )
            )
            slot_busy[0] += left
            slot_busy[1] += right
            clock += max(left, right)
            partials = [inputs[0] ** 2, inputs[1]]
            if arm == "hierarchical_delegation":
                for slot, task in enumerate(assignments):
                    report = _send(
                        bus,
                        ledger,
                        task.recipient,
                        str(partials[slot]),
                        recipient="lead",
                        parent_id=task.id,
                    )
                    partials[slot] = int(_receive(bus, "lead", report.id))
                    round_trips += 1
                ledger.charge(Usage(prompt_tokens=8, completion_tokens=4, wall_ms=2))
                clock += 2
            elif arm == "capped_peer_to_peer":
                report = _send(bus, ledger, "worker-a", str(partials[0]), recipient="worker-b")
                partials[0] = int(_receive(bus, "worker-b", report.id))
            if sum(partials) == value * (value + 1):
                latencies.append(clock - started)
        except BudgetExceeded:
            break
    latencies.sort()
    usage = ledger.snapshot()
    return {
        "verified_completions": len(latencies),
        "elapsed_ms": clock,
        "goodput_per_hour": len(latencies) * 3_600_000 / clock if clock else 0,
        "slot_utilization": [busy / clock if clock else 0 for busy in slot_busy],
        "slot_idle_ms": [clock - busy for busy in slot_busy],
        "p50_ms": latencies[ceil(len(latencies) * 0.50) - 1] if latencies else None,
        "p95_ms": latencies[ceil(len(latencies) * 0.95) - 1] if latencies else None,
        "prefix_cache_hit": (
            usage["cached_prompt_tokens"] / usage["prompt_tokens"] if usage["prompt_tokens"] else 0
        ),
        "orchestrator_round_trips": round_trips,
    }


def _score(candidate: int) -> int:
    total = sum(value for bit, value in enumerate(VALUES) if candidate & (1 << bit))
    return max(0, TARGET - abs(TARGET - total))


def _escalation(arm: str, bus: SwarmBus, ledger: TokenLedger) -> dict:
    best_candidate = 0
    curve = []
    shared_failures: set[int] = set()
    families = ("explorer-a", "explorer-b", "integrator")
    try:
        for index, seed in enumerate(SOLO_STARTS):
            if arm == "mixed_family_integrator":
                for worker, candidate in (("worker-a", seed), ("worker-b", seed | 4)):
                    ledger.charge(Usage(prompt_tokens=8, completion_tokens=3, wall_ms=4))
                    if _score(candidate) < TARGET:
                        failure = _send(
                            bus, ledger, worker, f"@lead {candidate}", channel="failures"
                        )
                        _, tried = _receive(bus, "lead", failure.id).split()
                        shared_failures.add(int(tried))
                    if _score(candidate) > _score(best_candidate):
                        best_candidate = candidate
                candidate = next(
                    (
                        best_candidate ^ (1 << bit)
                        for bit in range(len(VALUES))
                        if best_candidate ^ (1 << bit) not in shared_failures
                    ),
                    best_candidate,
                )
                ledger.charge(
                    Usage(prompt_tokens=8 + len(shared_failures), completion_tokens=6, wall_ms=5)
                )
            else:
                ledger.charge(Usage(prompt_tokens=8, completion_tokens=12, wall_ms=13))
                if arm == "clean_context_relay":
                    candidate = best_candidate | seed
                elif arm == "restarted_single_agent":
                    candidate = seed
                else:
                    # Independent full attempts retain their own starting candidate.
                    candidate = max((seed, seed | (1 << index)), key=_score)
            if _score(candidate) > _score(best_candidate):
                best_candidate = candidate
            curve.append(
                {
                    "weighted_tokens": ledger.snapshot()["weighted_tokens"],
                    "best_verified_score": _score(best_candidate),
                }
            )
    except BudgetExceeded:
        pass
    return {
        "best_verified_score": _score(best_candidate),
        "score_curve": curve,
        "shared_failures": sorted(shared_failures),
        "worker_families": list(families) if arm == "mixed_family_integrator" else ["solo"],
    }


def run_comparison(
    topology: Topology, budget_tokens: int = DEFAULT_BUDGET, chatter_tokens: int = 12
) -> dict:
    tracks = {}
    for track, arms, replay in (("A", TRACK_A, _throughput), ("B", TRACK_B, _escalation)):
        results = []
        for arm in arms:
            cap = chatter_tokens if arm == "capped_peer_to_peer" else None
            ledger = TokenLedger(budget_tokens, chatter_tokens=cap)
            with SwarmBus.open(topology) as bus:
                metrics = replay(arm, bus, ledger)
            results.append({"arm": arm, "cost": ledger.snapshot(), "metrics": metrics})
        tracks[track] = results
    return {
        "schema_version": 1,
        "mode": "dry-run",
        "timing": "simulated",
        "budget_tokens_per_arm": budget_tokens,
        "peer_chatter_cap_tokens": chatter_tokens,
        "tracks": tracks,
    }
