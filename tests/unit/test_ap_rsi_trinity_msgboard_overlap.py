"""Offline harness, relay durability, and telemetry tests."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from scripts.autopilot.overlap_cache_audit import audit_archive, audit_jsonl, fixture_lines, main
from scripts.autopilot.rsi_trinity_registry import (
    Capability,
    CapabilityCard,
    HarnessModule,
    HarnessRegistry,
    InheritanceEvidence,
    Trait,
    ValidationTrial,
    inherit_parent,
    parent_candidate,
    route_harness,
)
from src.session.msgboard_sqlite import SQLiteMessageBoard, request_id_for


@pytest.mark.parametrize(
    ("module", "binding", "before", "after"),
    [
        (HarnessModule.PROMPT, "root_lm_system.md", "old prompt", "new prompt"),
        (HarnessModule.PLAN, "task_decomposition.md", "old plan", "new plan"),
        (HarnessModule.TOOL, "tool_selector", False, True),
        (HarnessModule.MEMORY, "repl_turn_memory", False, True),
        (HarnessModule.COMPACT, "session_compaction", False, True),
    ],
)
def test_mutation_is_selective(module, binding, before, after):
    other = Trait("planning_agent.md", "existing plan")
    original = HarnessRegistry((Trait(binding, before), other))
    change = Trait(binding, after)
    mutated = original.mutate([module], [change])
    assert change.module == module
    assert mutated == HarnessRegistry((other, change))
    assert mutated.digest != original.digest
    assert original == HarnessRegistry((other, Trait(binding, before)))
    assert original.digest == HarnessRegistry(tuple(reversed(original.traits))).digest
    with pytest.raises(ValueError, match="unselected"):
        original.mutate(set(HarnessModule) - {module}, [change])


def test_registry_rejects_unknown_surfaces_types_and_duplicate_bindings():
    with pytest.raises(ValueError, match="unknown policy surface"):
        Trait("tool_permissions", True)
    with pytest.raises(ValueError, match="requires bool"):
        Trait("session_compaction", "yes")
    with pytest.raises(ValueError, match="duplicate harness binding"):
        HarnessRegistry((Trait("tool_selector", True), Trait("tool_selector", False)))


@pytest.fixture
def cards():
    perception = Capability.PERCEPTION_STATE
    video = Capability.VIDEO_EVIDENCE
    comprehension = Capability.VIDEO_COMPREHENSION
    parent = CapabilityCard(
        "perception",
        "Track public state.",
        (perception,),
        HarnessRegistry(
            (
                Trait("repl_turn_memory", True),
                Trait("tool_selector", True, frozenset({video})),
                Trait("session_compaction", True, frozenset({comprehension})),
                Trait("planning_agent.md", "parent plan"),
            )
        ),
    )
    child = CapabilityCard(
        "video",
        "Collect and track video evidence.",
        (perception, video),
        HarnessRegistry((Trait("planning_agent.md", "local plan"),)),
        parent_id=parent.card_id,
    )
    return parent, child


def test_capability_route_filters_and_abstains(cards):
    parent, child = cards
    perception, video = child.requirements
    assert route_harness(cards, [video]) is None
    parent_route = route_harness(cards, [perception])
    assert parent_route.card_id == parent.card_id
    assert parent_route.registry == HarnessRegistry(
        (Trait("repl_turn_memory", True), Trait("planning_agent.md", "parent plan"))
    )
    peer = replace(child, card_id="z-video")
    chosen = route_harness([peer, parent, child], [video, perception])
    assert chosen.card_id == child.card_id
    assert chosen.registry == child.registry
    with pytest.raises(ValueError, match="invalid capability parent"):
        route_harness([parent, replace(child, requirements=(video, perception))], [perception])


def test_parent_inheritance_is_selective_and_receipt_bound(cards):
    parent, child = cards
    incumbent = child.registry.mutate([HarnessModule.TOOL], [Trait("tool_selector", False)])
    allowed = {"tool_selector", "session_compaction", "planning_agent.md"}
    candidate = parent_candidate(incumbent, parent, child, allowed)
    assert candidate == HarnessRegistry(
        (
            Trait("tool_selector", True, frozenset({Capability.VIDEO_EVIDENCE})),
            *child.registry.traits,
        )
    )
    trial = ValidationTrial("heldout-task", 0, 400, False, True)
    evidence = InheritanceEvidence(incumbent.digest, candidate.digest, (trial,))
    assert inherit_parent(incumbent, parent, child, allowed, evidence) == candidate
    tie = replace(
        evidence,
        trials=(trial, ValidationTrial("heldout-task", 1, 400, True, False)),
    )
    assert inherit_parent(incumbent, parent, child, allowed, tie) == incumbent
    with pytest.raises(ValueError, match="different configurations"):
        inherit_parent(incumbent, parent, child, allowed - {"tool_selector"}, evidence)
    with pytest.raises(ValueError, match="nonempty and unique"):
        replace(evidence, trials=(trial, trial))


def test_board_serializes_concurrent_retries_and_checkpoints(tmp_path):
    board = SQLiteMessageBoard(tmp_path / "relay.db")
    key = request_id_for("worker", "task:completion")
    assert key != request_id_for("worker:task", "completion")
    assert key == request_id_for("worker", "task:completion")

    def retry(_):
        return board.publish(key, "completion", {"sha": "abc", "artifact": "report"})

    with ThreadPoolExecutor(max_workers=8) as pool:
        messages = list(pool.map(retry, range(16)))
    first = messages[0]
    assert all(message == first for message in messages)
    assert board.publish(key, "other", {"changed": True}) == first
    other = board.publish(request_id_for("worker", "other"), "other", {})
    third = board.publish(request_id_for("worker", "next"), "completion", {})
    assert first.offset < other.offset < third.offset
    assert board.resume("reader", "completion", limit=1) == [first]
    assert board.cursor("reader", "completion") == 0
    with pytest.raises(ValueError, match="in this topic"):
        board.acknowledge("reader", "completion", other.offset)
    assert board.acknowledge("reader", "completion", first.offset) == first.offset
    assert board.resume("reader", "completion") == [third]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(
            pool.map(
                lambda offset: board.acknowledge("reader", "completion", offset),
                [third.offset, first.offset],
            )
        )
    assert board.cursor("reader", "completion") == third.offset
    assert board.resume("reader", "completion") == []
    assert board.resume("another-reader", "completion") == [first, third]
    assert board.resume("reader", "other") == [other]


CRASH_WORKER = """
import os
import sqlite3
import sys
from pathlib import Path
from src.session.msgboard_sqlite import SQLiteMessageBoard

path, request_id, mode, old_offset = sys.argv[1:]
board = SQLiteMessageBoard(Path(path))
if mode.endswith("_before_commit"):
    original_connect = sqlite3.connect

    def crash_on_commit(sql):
        if sql == "COMMIT":
            os._exit(37)

    def connect(*args, **kwargs):
        conn = original_connect(*args, **kwargs)
        conn.set_trace_callback(crash_on_commit)
        return conn

    sqlite3.connect = connect

if mode.startswith("publish"):
    board.publish(request_id, "completion", {"sha": "next", "artifact": "report"})
else:
    board.acknowledge("reader", "completion", int(old_offset))
os._exit(38)
"""


@pytest.mark.parametrize(
    ("mode", "exit_code"),
    [("publish_before_commit", 37), ("publish_after_commit", 38), ("cursor_before_commit", 37)],
)
def test_board_process_crash_and_restart(tmp_path, mode, exit_code):
    path = tmp_path / "isolated.db"
    board = SQLiteMessageBoard(path)
    first = board.publish(request_id_for("producer", "first"), "completion", {"sha": "first"})
    request_id = request_id_for("producer", "next")
    child = subprocess.run(
        [sys.executable, "-c", CRASH_WORKER, str(path), request_id, mode, str(first.offset)],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert child.returncode == exit_code, child.stderr
    assert child.stdout == ""
    restarted = SQLiteMessageBoard(path)
    assert restarted.cursor("reader", "completion") == 0
    recovered = restarted.resume("reader", "completion")
    assert recovered[0] == first
    assert len(recovered) == (2 if mode == "publish_after_commit" else 1)
    retry = restarted.publish(request_id, "completion", {"sha": "retry"})
    if mode == "publish_after_commit":
        assert retry == recovered[1]
        assert retry.payload == {"sha": "next", "artifact": "report"}
    else:
        assert retry.payload == {"sha": "retry"}
    restarted.acknowledge("reader", "completion", first.offset)
    reopened = SQLiteMessageBoard(path)
    assert reopened.cursor("reader", "completion") == first.offset
    assert reopened.resume("reader", "completion") == [retry]


def test_offline_fixture_audit_receipt(capsys):
    assert main(["--fixture"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["schema"] == "delegation_overlap_cache_audit.v1"
    assert receipt["source"] == "synthetic_fixture"
    assert receipt["paired_traces"] == 60
    assert receipt["fanout_counts"] == {"4": 60}
    assert receipt["token_budget_per_arm"] == 24000
    work = receipt["work"]
    assert work["delegation"] == {
        "V": 480,
        "U": 300,
        "overlap_ratio": 0.375,
        "empty_visit_traces": 0,
        "charged_tokens": 24000,
        "completed": 48,
        "completion_rate": 0.8,
    }
    assert work["solo_best_of_n"]["U"] == 180
    assert work["solo_best_of_n"]["V"] == 480
    assert work["solo_best_of_n"]["overlap_ratio"] == 0.625
    assert work["solo_best_of_n"]["completed"] == 40
    assert work["solo_best_of_n"]["charged_tokens"] == 24000
    assert receipt["overlap_delta"] == -0.25
    assert receipt["completion_delta"] == pytest.approx(8 / 60)
    cache = receipt["cache"]
    assert cache["external_claim_status"] == "quarantined"
    delegation = cache["arms"]["delegation"]
    assert delegation["outcomes"] == {"failed": 60, "invalid": 60, "ok": 120, "abstained": 60}
    assert delegation["request_hits"] == 120
    assert delegation["request_denominator"] == 180
    assert delegation["request_metrics_missing"] == 120
    assert delegation["request_hit_ratio"] == pytest.approx(2 / 3)
    assert delegation["token_hits"] == 5400
    assert delegation["token_denominator"] == 12000
    assert delegation["token_metrics_missing"] == 180
    assert delegation["token_hit_ratio"] == 0.45
    assert cache["arms"]["solo_best_of_n"]["token_hit_ratio"] == pytest.approx(60 / 170)
    epochs = {(row["failure_epoch"], row["arm"]): row for row in cache["failure_epochs"]}
    fault = epochs["02_fault", "delegation"]
    assert fault["outcomes"]["failed"] == fault["outcomes"]["invalid"] == 60
    assert fault["requests"] == 120
    assert fault["request_hit_ratio"] is fault["token_hit_ratio"] is None
    assert epochs["03_recovery", "delegation"]["token_hit_ratio"] == 0.9


def test_read_only_archive_and_receipt_provenance(tmp_path, capsys):
    archive = tmp_path / "delegation.jsonl"
    content = b"".join(fixture_lines())
    archive.write_bytes(content)
    archive.chmod(0o444)
    before = archive.stat()
    receipt = audit_archive(archive)
    assert main(["--archive", str(archive)]) == 0
    assert json.loads(capsys.readouterr().out)["work"] == receipt["work"]
    assert receipt["source"] == "archive"
    assert receipt["input_sha256"] == hashlib.sha256(content).hexdigest()
    assert archive.read_bytes() == content
    after = archive.stat()
    assert after.st_mtime_ns == before.st_mtime_ns
    assert after.st_mode == before.st_mode


def test_audit_empty_visits_and_partial_cache_telemetry():
    rows = [json.loads(line) for line in fixture_lines()]
    for row in rows:
        for trial in row["delegation"]:
            trial["visits"] = []
        row["requests"] = [
            {
                "arm": "delegation",
                "failure_epoch": "fault",
                "status": "failed",
                "cached_prompt_tokens": 5,
                "uncached_prompt_tokens": 15,
            }
        ]
    receipt = audit_jsonl((json.dumps(row).encode() for row in rows), source="fixture")
    assert receipt["work"]["delegation"]["empty_visit_traces"] == 60
    assert receipt["work"]["delegation"]["overlap_ratio"] is receipt["overlap_delta"] is None
    assert receipt["cache"]["arms"]["delegation"]["token_hit_ratio"] == 0.25


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"token_budget": 399}, "shared positive token budget"),
        ({"solo_best_of_n": []}, "at least two trials"),
        ({"delegation_completed": 1}, "completion boolean"),
        ({"requests": None}, "requests must be an array"),
    ],
)
def test_audit_rejects_invalid_archive_rows(change, error):
    rows = list(fixture_lines())
    updated = json.loads(rows[0]) | change
    rows[0] = json.dumps(updated).encode()
    with pytest.raises(ValueError, match=f"line 1: .*{error}"):
        audit_jsonl(rows, source="fixture")


def test_audit_rejects_undersized_duplicate_and_unmatched_controls():
    rows = list(fixture_lines())
    with pytest.raises(ValueError, match="at least 50 paired traces"):
        audit_jsonl(rows[:49], source="fixture")
    with pytest.raises(ValueError, match="line 61: duplicate trace ID"):
        audit_jsonl([*rows, rows[0]], source="fixture")
    unmatched = json.loads(rows[0])
    unmatched["solo_best_of_n"].pop()
    with pytest.raises(ValueError, match="must match delegation fan-out"):
        audit_jsonl([json.dumps(unmatched).encode(), *rows[1:]], source="fixture")
