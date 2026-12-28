"""Offline KVU-15b receipt and gate tests."""

import json
import re

import pytest

from scripts.analysis.kvu15b_cache_credit_miss_audit import audit, discover, receipt_json


def call(record_id, *, day=1, cached=10, credit=10, port=8083, **fields):
    return {
        "record_id": record_id,
        "role": "coder",
        "ts_start": f"2026-12-{day:02d}T12:00:00Z",
        "server": {"base_url": f"http://localhost:{port}"},
        "kv_admission": {"cache_credited_tokens": credit, "cache_credit_source": "fp_history"},
        "result": {"cached_prompt_tokens": cached},
        **fields,
    }


def test_deduplicates_file_aliases_and_rotations(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    original = logs / "serving_calls.jsonl"
    original.touch()
    (logs / "serving_calls.private.jsonl").hardlink_to(original)
    (logs / "serving_calls.jsonl.1").symlink_to(original)
    archive = logs / "archive"
    archive.mkdir()
    rotated = archive / "serving_calls.jsonl.2.gz"
    rotated.touch()
    (logs / "serving_calls.jsonl.lock").touch()
    assert set(discover([logs, original])) == {original, rotated}


def test_deduplicates_multiple_record_identities_and_recovers_observation():
    shared = {"prompt_tokens": 40, "call_id": "wire-1"}
    first = call("public", cached=None, **shared)
    same_id = call("public", cached=0, day=2)
    same_call = call("private", cached=None, day=3, **shared)
    same_fallback = call(
        "copied", cached=None, prompt_tokens=40, ts_start="2026-12-01T14:00:00+02:00"
    )
    report = audit([first, same_id, same_call, same_fallback])
    assert report["duplicate_records"] == 3
    assert report["overall"]["total_records"] == 1
    assert report["overall"]["cache_credit_misses"] == 1


def test_debug_record_and_launch_excluded():
    server = {"port": 8083, "launch_id": "debug-launch"}
    report = audit(
        [
            call("a", server={**server, "LLAMA_SERVER_SLOTS_DEBUG": "1"}),
            call("b", server=server),
            call("c", kv_admission={"cache_credit_source": "slots_text"}),
            call("d"),
        ]
    )
    assert report["slots_debug_excluded"] == 3
    assert report["overall"]["total_records"] == 1


def test_hit_miss_missing_and_uncredited_classification():
    report = audit(
        [
            call("miss", cached=None, timings={"cache_n": 0}),
            call("hit"),
            call("missing", cached=None),
            call("boolean", kv_admission={"cache_credited": True}),
            call("uncredited", credit=0),
            call("refused", dispatched=False),
            call("non_unified", server={"port": 8083, "unified_kv": False}),
            call("passthrough", cached=None, passthrough={"cached_prompt_tokens": 7}),
        ]
    )["overall"]
    assert report["cache_credited_calls"] == 5
    assert report["observable_cached_calls"] == 7
    assert report["observable_credited_calls"] == 4
    assert report["unclassifiable_credited_calls"] == 2
    assert report["cache_credit_hits"] == 1
    assert report["cache_credit_misses"] == 2
    assert report["miss_rate"] == 0.666667
    assert report["miss_rate_all_credited"] == 0.4
    assert report["shortfall_tokens"] == {"p50": 3, "p90": 10, "max": 10}


@pytest.mark.parametrize(
    ("sizes", "misses", "met", "recommendation"),
    [
        ((100, 99), (6, 6), False, "collect_more_credited_calls"),
        ((200, 0), (12, 0), False, "collect_more_credited_calls"),
        ((100, 100), (5, 5), True, "keep_credit"),
        ((100, 100), (6, 5), True, "keep_credit"),
        ((100, 100), (6, 6), True, "remove_or_narrow_credit"),
    ],
)
def test_gate(sizes, misses, met, recommendation):
    calls = [
        call(f"{day}-{index}", day=day, cached=0 if index < missed else 10)
        for day, (size, missed) in enumerate(zip(sizes, misses, strict=True), 1)
        for index in range(size)
    ]
    calls.append(call("other-port", port=8070))
    gate = audit(calls)["closure_gate"]
    assert gate["credited_calls"] == sum(sizes)
    assert gate["met"] is met
    assert gate["recommendation"] == recommendation


def test_gate_separates_volume_from_missing_telemetry():
    calls = [call(f"missing-{i}", day=1 + i % 2, cached=None) for i in range(200)]
    gate = audit(calls)["closure_gate"]
    assert gate["met"]
    assert gate["recommendation"] == "collect_more_cache_telemetry"


def test_receipt_zeros_long_numeric_runs():
    receipt = receipt_json({('run123' + '456789' + '012'): ('id=123' + '456789' + '012345' + '6789'), "n": int("123456" + "789012")})
    assert not re.search(r"[1-9][0-9]{11,18}", receipt)
    assert json.loads(receipt) == {('run000' + '000000' + '000'): ('id=000' + '000000' + '000000' + '0000'), "n": 0}


def test_concurrent_calls_with_same_start_and_different_end_are_distinct():
    calls = [
        call("a", prompt_tokens=40, ts_end="2026-12-01T12:00:01Z"),
        call("b", prompt_tokens=40, ts_end="2026-12-01T12:00:02Z"),
        call("mirror-b", prompt_tokens=40, ts_end="2026-12-01T12:00:02Z"),
    ]
    report = audit(calls)
    assert report["duplicate_records"] == 1
    assert report["overall"]["total_records"] == 2
