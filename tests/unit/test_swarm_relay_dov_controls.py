"""Offline and opt-in swarm relay controls."""

import asyncio
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.benchmark.swarm_lineage_replay import replay_campaigns
from src.proactive_delegation import swarm_relay_dov
from src.proactive_delegation.delegator import ProactiveDelegator, ReviewPlaneKnobs, SubtaskResult
from src.proactive_delegation.swarm_relay_dov import (
    CommitPinnedVoteRegistry,
    OwnershipConflictError,
    PeerVerificationReceipt,
    SelfApprovalError,
    SingleWriterBoard,
    WeightedTokenLedger,
)

FLAG = "ORCHESTRATOR_SWARM_RELAY_DOV"


def test_single_writer_exclusive_and_atomic_across_threads():
    board = SingleWriterBoard()

    def contend(task_id, paths):
        with pytest.raises(OwnershipConflictError):
            with board.claim("peer", task_id=task_id, write_paths=paths):
                pytest.fail("overlapping lease was granted")

    with board.claim("builder", task_id="task", write_paths=["src/result.py"]):
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(contend, "task", ["other.py"]).result()
            pool.submit(contend, "peer-task", ["free.py", "src/./result.py"]).result()
        # The failed multi-scope claim reserves neither the task nor free.py.
        with board.claim("peer", task_id="peer-task", write_paths=["free.py"]):
            pass
    with board.claim("peer", task_id="task", write_paths=["src/result.py"]):
        pass


def test_single_writer_releases_on_exception():
    board = SingleWriterBoard()
    with pytest.raises(RuntimeError, match="builder failed"):
        with board.claim("builder", task_id="task", write_paths=["result.py"]):
            raise RuntimeError("builder failed")
    with board.claim("peer", task_id="task", write_paths=["result.py"]):
        pass


def test_votes_require_active_peers_and_reset_on_integration():
    first = "a" * 40
    second = "b" * 40
    votes = CommitPinnedVoteRegistry(["builder", "verifier"])
    with pytest.raises(ValueError, match="current integration"):
        votes.record_vote("builder", first)
    with pytest.raises(ValueError, match="full commit SHA"):
        votes.integrate("abc")
    votes.integrate(first)
    with pytest.raises(ValueError, match="active peer"):
        votes.record_vote("spectator", first)
    assert not votes.record_vote("builder", first)
    assert not votes.record_vote("builder", first)
    votes.integrate(first.upper())
    assert votes.votes == {"builder"}
    assert votes.record_vote("verifier", first)
    votes.integrate(second)
    assert not votes.votes
    with pytest.raises(ValueError, match="current integration"):
        votes.record_vote("verifier", first)
    assert not votes.record_vote("verifier", second)
    assert votes.record_vote("builder", second)
    votes.integrate(first)
    assert not votes.votes


def test_blind_receipt_requires_peer_and_matching_digest():
    digest = hashlib.sha256(b"artifact").hexdigest()
    with pytest.raises(SelfApprovalError):
        PeerVerificationReceipt("builder", "builder", digest).validate(digest)
    receipt = PeerVerificationReceipt("builder", "peer", digest)
    receipt.validate(digest.upper())
    with pytest.raises(ValueError, match="digest mismatch"):
        receipt.validate(hashlib.sha256(b"other artifact").hexdigest())
    with pytest.raises(ValueError, match="SHA-256"):
        receipt.validate("abc")


def test_weighted_tokens_and_required_baseline_rows():
    ledger = WeightedTokenLedger()
    ledger.record("swarm", output_tokens=7, uncached_input_tokens=33, cached_input_tokens=200)
    ledger.record("swarm", output_tokens=3, uncached_input_tokens=7, cached_input_tokens=100)
    with pytest.raises(ValueError, match="restarted_single_agent, best_of_k_solo"):
        ledger.rows()
    ledger.record(
        "restarted_single_agent", output_tokens=10, uncached_input_tokens=0, cached_input_tokens=0
    )
    with pytest.raises(ValueError, match="best_of_k_solo"):
        ledger.rows()
    ledger.record(
        "best_of_k_solo", output_tokens=0, uncached_input_tokens=40, cached_input_tokens=300
    )
    rows = ledger.rows()
    assert rows["swarm"] == {
        "output_tokens": 10,
        "uncached_input_tokens": 40,
        "cached_input_tokens": 300,
        "weighted_tokens": 26.0,
    }
    assert rows["restarted_single_agent"]["weighted_tokens"] == 10.0
    assert rows["best_of_k_solo"]["weighted_tokens"] == 16.0
    with pytest.raises(ValueError, match="nonnegative integers"):
        ledger.record("swarm", output_tokens=-1, uncached_input_tokens=0, cached_input_tokens=0)
    assert ledger.rows() == rows


def _write_jsonl(path, flags):
    path.write_text(
        "".join(
            json.dumps({"iteration": i, "accepted": accepted, "breakthrough": breakthrough}) + "\n"
            for i, (accepted, breakthrough) in enumerate(flags, start=1)
        ),
        encoding="utf-8",
    )


def test_replay_three_campaign_journals_offline(tmp_path):
    a, b, c = [tmp_path / name for name in ("a.jsonl", "b.tsv", "c.jsonl")]
    _write_jsonl(a, [(True, True), (True, True), (False, True), (True, False)])
    b.write_text(
        "iteration\taccepted\tbreakthrough\n1\t1\ttrue\n2\t0\ttrue\n3\tfalse\t0\n",
        encoding="utf-8",
    )
    _write_jsonl(c, [(True, False), (True, True), (True, True), (False, False)])
    script = Path(__file__).resolve().parents[2] / "scripts/benchmark/swarm_lineage_replay.py"
    run = subprocess.run(
        [sys.executable, str(script), str(a), str(b), str(c)],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(run.stdout)
    assert len(report["campaigns"]) == 3
    assert report["campaigns"][0]["yield_decay"] == 1.0
    assert [row["yield"] for row in report["campaigns"][0]["cumulative"]] == [
        1.0,
        1.0,
        2 / 3,
        0.5,
    ]
    assert report["campaigns"][1]["late"]["iterations"] == 2
    assert report["pooled"]["early"] == {
        "iterations": 5,
        "accepted_breakthroughs": 4,
        "yield": 0.8,
    }
    assert report["pooled"]["late"]["yield"] == pytest.approx(1 / 6)
    assert report["pooled"]["yield_decay"] == pytest.approx(0.8 - 1 / 6)
    with pytest.raises(ValueError, match="three distinct"):
        replay_campaigns([a, b, a])
    c.write_text(c.read_text(encoding="utf-8").replace('"iteration": 4', '"iteration": 5'))
    with pytest.raises(ValueError, match="consecutive iterations"):
        replay_campaigns([a, b, c])


def _delegator():
    primitives = Mock()
    primitives.llm_call.return_value = "café\r\n"
    delegator = ProactiveDelegator(
        registry=Mock(),
        primitives=primitives,
        review_knobs=ReviewPlaneKnobs(per_subtask_review_enabled=False),
    )
    delegator.review_service = None
    return delegator


def test_flag_off_preserves_result_and_prompt_bytes(monkeypatch):
    monkeypatch.setattr("src.features.features", lambda: SimpleNamespace(parallel_execution=False))
    guard = Mock(side_effect=AssertionError("flag-OFF entered the DOV guard"))
    monkeypatch.setattr(swarm_relay_dov, "delegation_write_guard", guard)
    task = {
        "task_id": "relay",
        "objective": "Keep café",
        "plan": {"steps": [{"id": "one", "action": "Echo", "write_paths": None}]},
    }

    def run():
        delegator = _delegator()
        result = asyncio.run(delegator.delegate(task))
        assert result.subtask_results[0].output.encode() == b"caf\xc3\xa9\r\n"
        prompt = delegator.primitives.llm_call.call_args.args[0]
        return json.dumps(asdict(result), sort_keys=True).encode(), prompt.encode()

    monkeypatch.delenv(FLAG, raising=False)
    before = run()
    for flag in ("0", "true", ""):
        monkeypatch.setenv(FLAG, flag)
        assert run() == before
    guard.assert_not_called()


def test_flag_on_guards_delegation_and_serializes_shared_files(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setattr("src.features.features", lambda: SimpleNamespace(parallel_execution=True))
    delegator = _delegator()

    async def exercise():
        started = asyncio.Event()
        finish = asyncio.Event()
        seen = []

        async def execute(task_ir, step, **kwargs):
            seen.append(step["id"])
            started.set()
            await finish.wait()
            return SubtaskResult(subtask_id=step["id"], role="worker", output="ok", success=True)

        delegator._execute_with_review = execute
        plan = {
            "steps": [
                {"id": "one", "write_paths": ["output.py"]},
                {"id": "two", "write_paths": ["./output.py"]},
            ]
        }
        task = {"task_id": "first", "plan": plan}
        running = asyncio.create_task(delegator.delegate(task))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            assert seen == ["one"]
            with pytest.raises(OwnershipConflictError, match="task"):
                await delegator.delegate(task)
            with pytest.raises(OwnershipConflictError, match="file"):
                await delegator.delegate({"task_id": "other", "plan": plan})
        finally:
            finish.set()
            assert (await running).all_approved
        assert seen == ["one", "two"]
        assert (await delegator.delegate({"task_id": "other", "plan": plan})).all_approved

    asyncio.run(exercise())
