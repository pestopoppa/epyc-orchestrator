"""Hermetic prefix grouping and real fan-out dispatch checks; no servers."""

import hashlib
import json
import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.backends.round_robin import RoundRobinBackend
from src.features import Features, _REGISTRY_BY_NAME, get_features
from src.parallel_step_executor import StepExecutor, compute_waves
from src.proactive_delegation.prefix_grouping import (
    STABLE_PREFIX_DELIMITER,
    PrefixGroupedStepExecutor,
    compute_prefix_hash,
    group_subtasks_by_prefix,
)


def tasks(*prefixes):
    return [
        {"id": str(i), "prompt": p + STABLE_PREFIX_DELIMITER + str(i)}
        for i, p in enumerate(prefixes)
    ]


def test_exact_stable_hash():
    assert compute_prefix_hash("abcZ", 3) == hashlib.sha256(b"abc").hexdigest()
    assert compute_prefix_hash("abcZ", 3) == compute_prefix_hash("abcX", 3)
    assert compute_prefix_hash("abcZ", 4) != compute_prefix_hash("abcX", 4)
    assert compute_prefix_hash("é ") != compute_prefix_hash("é")
    assert compute_prefix_hash("abc" + STABLE_PREFIX_DELIMITER + "tail") == compute_prefix_hash(
        "abc"
    )
    assert compute_prefix_hash("trunk|tail", delimiter="|") == compute_prefix_hash("trunk")
    with pytest.raises(ValueError):
        compute_prefix_hash("x", 0)


def test_colocation_balance_and_fraction():
    result = group_subtasks_by_prefix(tasks("a", "b", "a", "b", "c"), ["s0", "s1", "s2"], 2)
    assert result.servers == ("s0", "s1", "s0", "s1", "s2")
    assert result.telemetry["total_subtasks"] == 5
    assert result.telemetry["distinct_prefix_groups"] == 3
    assert result.telemetry["shared_prefix_fraction"] == 0.8
    assert result == group_subtasks_by_prefix(tasks("a", "b", "a", "b", "c"), ["s0", "s1", "s2"], 2)


def test_overflow_capacity_batches_and_empty():
    result = group_subtasks_by_prefix(tasks(*(["a"] * 8)), ["s0", "s1"], {"s0": 2, "s1": 1})
    counts = {}
    for server, batch in zip(result.servers, result.batches):
        counts[server, batch] = counts.get((server, batch), 0) + 1
    assert all(n <= {"s0": 2, "s1": 1}[server] for (server, _), n in counts.items())
    assert result.batches[-1] == 2
    assert result.telemetry["shared_prefix_fraction"] == 1
    assert group_subtasks_by_prefix([], []).telemetry["shared_prefix_fraction"] == 0
    assert (
        group_subtasks_by_prefix(tasks("a", "b"), ["s0"], 1).telemetry["shared_prefix_fraction"]
        == 0
    )


@pytest.mark.parametrize("servers, slots", [([], 2), (["s", "s"], 2), (["s"], 0), (["s"], -1)])
def test_invalid_capacity(servers, slots):
    with pytest.raises(ValueError):
        group_subtasks_by_prefix(tasks("a"), servers, slots)


class FakeServer:
    def __init__(self, url, slots=2):
        self.config = SimpleNamespace(base_url=url, num_slots=slots)
        self.active = self.peak = 0
        self.lock = threading.Lock()

    def infer(self, role_config, request):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            time.sleep(0.01)
            return self.config.base_url
        finally:
            with self.lock:
                self.active -= 1


class FakePrimitives:
    def __init__(self, pool):
        self._backends = {"worker_general": pool}
        self.calls = []

    def llm_call(self, prompt, *, role, **kwargs):
        result = self._backends[role].infer(None, None)
        self.calls.append((prompt.encode(), role, kwargs, result))
        return result


@pytest.mark.asyncio
async def test_real_executor_pinning_capacity_and_telemetry(monkeypatch, caplog):
    monkeypatch.setattr("src.parallel_step_executor._byte_stable_trunks", lambda: False)
    monkeypatch.setattr(
        "src.parallel_step_executor._get_features", lambda: Features(), raising=False
    )
    servers = [FakeServer("http://s0"), FakeServer("http://s1")]
    pool = RoundRobinBackend(servers)
    primitives = FakePrimitives(pool)
    executor = PrefixGroupedStepExecutor(
        primitives, burst_worker_roles=frozenset({"worker_general"}), max_burst_concurrent=4
    )
    steps = [
        {"id": str(i), "action": p + STABLE_PREFIX_DELIMITER + str(i)}
        for i, p in enumerate(["a", "b", "a", "b", "a", "a", "a", "a"])
    ]
    with caplog.at_level(logging.INFO):
        results = await executor.execute_plan({}, compute_waves(steps))
    assert [r.subtask_id for r in results] == [str(i) for i in range(8)]
    assert results[0].output == results[2].output == "http://s0"
    assert results[1].output == results[3].output == "http://s1"
    assert all(r.success for r in results)
    assert all(s.peak <= 2 for s in servers)
    assert max(s.peak for s in servers) == 2
    assert primitives._backends["worker_general"] is pool
    assert "shared_prefix_fraction" in caplog.text
    assert "server_assignments" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_delegator_flag_dispatch_and_off_bytes(monkeypatch, enabled):
    from src.proactive_delegation.delegator import ProactiveDelegator

    monkeypatch.setattr(
        "src.features.features",
        lambda: Features(parallel_execution=True, dispatch_prefix_grouping=enabled),
    )
    if not enabled:
        monkeypatch.setattr(
            PrefixGroupedStepExecutor, "execute_plan", Mock(side_effect=AssertionError("flag off"))
        )
    original = StepExecutor.execute_plan
    observed = []

    async def record(self, task_ir, waves, role_mapping):
        assert type(self) is (PrefixGroupedStepExecutor if enabled else StepExecutor)
        self.review_service = None
        self.burst_worker_roles = frozenset()
        results = await original(self, task_ir, waves, role_mapping)
        observed.extend(self.primitives.calls)
        return results

    monkeypatch.setattr(StepExecutor, "execute_plan", record)
    primitives = FakePrimitives(RoundRobinBackend([FakeServer("s0"), FakeServer("s1")]))
    delegator = ProactiveDelegator(Mock(), primitives, skip_complexity_check=True)
    task_ir = {
        "objective": "objective",
        "plan": {
            "steps": [
                {"id": "S1", "actor": "worker", "action": "a"},
                {"id": "S2", "actor": "worker", "action": "b"},
            ]
        },
    }
    await delegator.delegate(task_ir)
    assert observed == [
        (
            b"## Task\na\n\n## Overall Objective\nobjective",
            "worker_general",
            {"n_tokens": 1024, "persona": None},
            "s0",
        ),
        (
            b"## Task\nb\n\n## Overall Objective\nobjective",
            "worker_general",
            {"n_tokens": 1024, "persona": None},
            "s1",
        ),
    ]


def test_flag_surface_and_hermetic_drift(monkeypatch, tmp_path, capsys):
    from scripts.autopilot.species.structural_lab import PINNED_OBSERVE_ONLY_FLAGS
    from scripts.validate.runtime_flags_drift import main
    from src.runtime_flag_spec import load_spec

    spec = _REGISTRY_BY_NAME["dispatch_prefix_grouping"]
    assert not spec.default_test and not spec.default_prod
    assert spec.env_var == "DISPATCH_PREFIX_GROUPING"
    assert "dispatch_prefix_grouping" not in PINNED_OBSERVE_ONLY_FLAGS
    assert not Features().dispatch_prefix_grouping
    monkeypatch.setenv("ORCHESTRATOR_RUNTIME_FLAGS_PATH", str(tmp_path / "absent.json"))
    monkeypatch.setenv("ORCHESTRATOR_L3_TEXTROW", "1")
    monkeypatch.setenv("ORCHESTRATOR_PDF_ROUTE_LIGHTON", "1")
    monkeypatch.delenv("ORCHESTRATOR_DISPATCH_PREFIX_GROUPING", raising=False)
    assert not get_features(production=True).dispatch_prefix_grouping
    assert load_spec().flags[spec.name].follows_baseline
    # The checker intentionally derives effective posture from baseline + file,
    # ignoring the OCR environment. Mirror the existing declared pins hermetically.
    overlay = tmp_path / "declared.json"
    overlay.write_text(
        json.dumps(
            {
                "flags": {
                    name: {"value": entry.expected, "set_by": "unit-test"}
                    for name, entry in load_spec().flags.items()
                    if not entry.follows_baseline
                }
            }
        )
    )
    assert main(["--strict", "--live", str(overlay)]) == 0
    assert "No drift:" in capsys.readouterr().out
    monkeypatch.setenv("ORCHESTRATOR_DISPATCH_PREFIX_GROUPING", "1")
    assert get_features().dispatch_prefix_grouping
    # Runtime API/autopilot configuration uses the same dataclass surface.
    assert Features(**json.loads('{"dispatch_prefix_grouping": true}')).dispatch_prefix_grouping


@pytest.mark.asyncio
async def test_dependency_failure_and_unsupported_pool_unchanged():
    server = FakeServer("only-server")
    primitives = FakePrimitives(server)
    executor = PrefixGroupedStepExecutor(
        primitives, burst_worker_roles=frozenset({"worker_general"})
    )
    steps = [{"id": "S1", "action": "one"}, {"id": "S2", "action": "two", "depends_on": ["S1"]}]
    results = await executor.execute_plan({}, compute_waves(steps))
    assert [r.output for r in results] == ["only-server", "only-server"]
    assert [call[0] for call in primitives.calls] == [b"## Task\none", b"## Task\ntwo"]
    assert primitives._backends["worker_general"] is server
    wave = compute_waves(steps)[1]
    skipped = await executor._execute_wave({}, wave, {}, {"S1"})
    assert not skipped[0].success
    assert skipped[0].error == "Skipped: dependency failed"
    assert len(primitives.calls) == 2


@pytest.mark.asyncio
async def test_endpoint_metadata_and_role_isolation(monkeypatch):
    primitives = FakePrimitives(RoundRobinBackend([FakeServer("s0"), FakeServer("s1")]))
    primitives.server_urls = {"worker_general": "s0,s1", "coder": "coder-server"}
    primitives._backends["coder"] = FakeServer("coder-server")
    seen = []

    def call(owner, prompt, *, role, **kwargs):
        url = owner._backends[role].infer(None, None)
        seen.append((role, url, owner.server_urls[role]))
        return url

    monkeypatch.setattr(FakePrimitives, "llm_call", call)
    executor = PrefixGroupedStepExecutor(
        primitives, burst_worker_roles=frozenset({"worker_general"}), max_burst_concurrent=4
    )
    steps = [
        {"id": "0", "action": "a"},
        {"id": "1", "action": "b"},
        {"id": "2", "actor": "coder", "action": "a"},
    ]
    results = await executor.execute_plan({}, compute_waves(steps), {"coder": "coder"})
    assert all(r.success for r in results)
    assert ("coder", "coder-server", "coder-server") in seen
    assert ("worker_general", "s0", "s0") in seen
    assert ("worker_general", "s1", "s1") in seen
    assert primitives.server_urls["worker_general"] == "s0,s1"
