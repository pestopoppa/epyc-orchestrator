"""Recoverable historical observations and honest offline cache/cost accounting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest

from scripts.analysis.cm_bookmark_replay import (
    ARMS,
    build_receipt,
    canonical,
    discover_sources,
    frozen_fixture,
    main,
    prefix_measure,
    prompt_tokens,
    write_receipt,
)
from src.context_compression import (
    BookmarkError,
    BookmarkStore,
    ContextCompressor,
    create_bookmark,
    restore_bookmark,
)
from src.context_manager import ContextConfig, ContextManager, ContextManagerError


@pytest.mark.parametrize("payload", [b"", b"\x00\xff\xfe\r\n", "café λ\r\n汉字\n", "x" * 20000])
@pytest.mark.parametrize("kind", ["tool_output", "file_read", "trace", "summary"])
def test_exact_roundtrip_and_placeholder(payload, kind):
    store = BookmarkStore()
    pointer = create_bookmark(store, payload, kind=kind, summary_line="line one\nline two")
    raw = payload.encode() if isinstance(payload, str) else payload
    assert restore_bookmark(store, pointer.bookmark_id) == raw
    placeholder = json.loads(pointer.placeholder())
    assert placeholder == {
        "bookmark_id": pointer.bookmark_id,
        "kind": kind,
        "byte_len": len(raw),
        "token_est": (len(raw) + 3) // 4,
        "sha256_12": hashlib.sha256(raw).hexdigest()[:12],
        "summary_line": "line one line two",
        "recoverable": True,
    }


def test_distinct_observations_and_store_isolation():
    store = BookmarkStore()
    first = store.create_bookmark(b"same")
    second = store.create_bookmark(b"same")
    assert first.bookmark_id != second.bookmark_id
    assert BookmarkStore().restore_bookmark(first.bookmark_id) == BookmarkError(
        first.bookmark_id, "MISSING_POINTER"
    )


def test_bad_inputs_and_bounded_summary():
    store = BookmarkStore()
    with pytest.raises(ValueError):
        store.create_bookmark(b"data", kind="unknown")
    with pytest.raises(TypeError):
        store.create_bookmark({"data": 1})
    assert len(store.create_bookmark(b"data", summary_line="a" * 1000).summary_line) == 240


@pytest.mark.parametrize("component", ["_pointers", "_payloads", "_digests"])
def test_missing_components_fail_closed(component):
    store = BookmarkStore()
    pointer = store.create_bookmark(b"original")
    getattr(store, component).pop(pointer.bookmark_id)
    assert store.restore_bookmark(pointer.bookmark_id) == BookmarkError(
        pointer.bookmark_id, "MISSING_POINTER"
    )


@pytest.mark.parametrize("corruption", ["payload", "digest", "short_digest", "length"])
def test_full_digest_and_metadata_validation(corruption):
    store = BookmarkStore()
    pointer = store.create_bookmark(b"original")
    if corruption == "payload":
        store._payloads[pointer.bookmark_id] = b"modified"  # same length, changed bytes
    elif corruption == "digest":
        store._digests[pointer.bookmark_id] = pointer.sha256_12 + "0" * 52
    elif corruption == "short_digest":
        store._pointers[pointer.bookmark_id] = replace(pointer, sha256_12="0" * 12)
    else:
        store._pointers[pointer.bookmark_id] = replace(pointer, byte_len=1)
    assert store.restore_bookmark(pointer.bookmark_id) == BookmarkError(
        pointer.bookmark_id, "STALE_DIGEST"
    )


def test_default_off_legacy_truncation_and_serialization(tmp_path):
    config = ContextConfig(max_entry_size=10, artifact_base_path=tmp_path)
    manager = ContextManager(config)
    assert config.bookmarking_enabled is False
    assert manager.bookmark_store is None
    entry = manager.set("output", "0123456789abcdefgh")
    assert entry.value == "0123456789\n... [truncated]"
    assert entry.truncated
    assert manager.get("output") == entry.value
    assert set(manager.to_dict()) == {"entries", "total_size", "count"}
    assert manager.build_prompt_context(["output"]) == "\n### output\n0123456789\n... [truncated]"
    with pytest.raises(ContextManagerError, match="disabled"):
        manager.create_bookmark("data")
    assert manager.restore_bookmark("absent").code == "MISSING_POINTER"


def test_opt_in_is_explicit_and_preserves_set_get(tmp_path):
    manager = ContextManager(
        ContextConfig(bookmarking_enabled=True, max_entry_size=5, artifact_base_path=tmp_path)
    )
    payload = "héllo\r\n" * 100
    pointer = manager.create_bookmark(payload, kind="file_read")
    manager.set("ordinary", payload)
    assert manager.get("ordinary") == payload[:5] + "\n... [truncated]"
    assert manager.restore_bookmark(pointer.bookmark_id) == payload.encode()
    assert manager.restore_bookmark("missing").code == "MISSING_POINTER"
    # Normal entry operations do not silently revoke advertised bookmarks.
    manager.clear()
    assert manager.restore_bookmark(pointer.bookmark_id) == payload.encode()


def test_compressor_behavior_independent_of_bookmark_store():
    messages = [{"role": "system", "content": "s"}]
    for i in range(12):
        messages.extend(
            [
                {"role": "assistant", "tool_calls": [{"id": str(i)}]},
                {
                    "role": "tool",
                    "tool_call_id": str(i),
                    "content": "Contents of /f:\n" + "x" * 200,
                },
            ]
        )
    original = canonical(messages)
    before = ContextCompressor().compress(messages)
    BookmarkStore().create_bookmark("unrelated")
    after = ContextCompressor().compress(messages)
    assert before == after
    assert canonical(messages) == original
    assert before.tool_outputs_summarized > 0
    assert all("bookmark_id" not in message.get("content", "") for message in after.messages)


def test_prefix_first_divergence_at_mid_context_mutation():
    head = {"role": "system", "content": "fixed prefix"}
    old = {"role": "tool", "content": "raw data " * 100}
    tail = {"role": "user", "content": "tail"}
    pointer = BookmarkStore().create_bookmark(old["content"])
    previous = prompt_tokens([head, old, tail])
    inplace = prompt_tokens([head, {**old, "content": pointer.placeholder()}, tail])
    appended = prompt_tokens(
        [head, old, tail, {"role": "assistant", "content": pointer.placeholder()}]
    )
    changed = prefix_measure(previous, inplace)
    retained = prefix_measure(previous, appended)
    assert (
        len(prompt_tokens([head]))
        <= changed["first_divergence_offset"]
        < len(prompt_tokens([head, old]))
    )
    assert changed["previous_prefix_retained"] < 1
    assert retained["shared_prefix_tokens"] == len(previous)
    assert retained["previous_prefix_retained"] == 1
    assert retained["prefix_cache_hit_rate"] == len(previous) / len(appended)
    assert retained["reprefill_tokens"] == len(appended) - len(previous)
    assert prefix_measure([], previous)["prefix_cache_hit_rate"] == 0
    assert prefix_measure(previous, previous)["reprefill_tokens"] == 0


@pytest.fixture(scope="module")
def receipt():
    return build_receipt()


def test_replay_deterministic_metrics_and_costs(receipt):
    assert receipt == build_receipt()
    assert receipt["source"] == "synthetic_frozen_fixture"
    assert receipt["fixture_sha256"] == hashlib.sha256(canonical(frozen_fixture())).hexdigest()
    assert (
        receipt["fixture_sha256"]
        == "d71a361f8074eaa7633a71ead9a11aa3827dde175c6f265b06de268b7558d2fd"
    )
    assert receipt["production_defaults_changed"] is False
    for arm, values in receipt["arms"].items():
        records = values["turns"]
        assert values["recovery_attempts"] == values["restoration_calls"] == 128
        assert values["total_prompt_tokens"] == sum(record["prompt_tokens"] for record in records)
        assert values["reprefill_tokens"] == sum(record["reprefill_tokens"] for record in records)
        assert (
            values["prefix_cache_hit_rate"]
            == values["shared_prefix_tokens"] / values["total_prompt_tokens"]
        )
        assert values["estimated_wall_seconds"] == pytest.approx(
            values["reprefill_tokens"] / 1000 + values["shared_prefix_tokens"] / 10000 + 0.128
        )
        if arm != ARMS[0]:
            assert values["recovery_fidelity"] == values["fact_span_recovery_accuracy"] == 1
            assert values["missing_pointer_rate"] == values["stale_pointer_rate"] == 0
        for metric, delta in receipt["paired_delta_vs_incumbent"][arm].items():
            field = metric.removesuffix("_delta")
            assert delta == values[field] - receipt["arms"][ARMS[0]][field]
    assert receipt["inplace_mid_context_cache_regression"] is True
    assert receipt["inplace_vs_append_prefix_cache_hit_delta"] < 0
    assert receipt["inplace_vs_incumbent_cache_regression"] is False
    assert receipt["verdict"] == "DROP"  # Full recovery responses are included in wall cost.
    assert receipt["fault_probes"]["missing"] == "MISSING_POINTER"
    assert receipt["fault_probes"]["stale"] == "STALE_DIGEST"
    append_records = receipt["arms"][ARMS[2]]["turns"]
    assert all(
        record["previous_prefix_retained"] == 1
        for record in append_records
        if record["turn"] or record["phase"] == "restore"
    )
    # Growing restore prompts must include the returned original bytes in costs.
    assert append_records[32]["reprefill_tokens"] > 1000


def test_offline_verdict_depends_on_declared_cost_assumptions():
    result = build_receipt(cached_tps=1_000_000_000)
    assert result["verdict"] == "CONDITIONAL_APPEND_ONLY"
    assert result["paired_delta_vs_incumbent"][ARMS[2]]["estimated_wall_seconds_delta"] < 0
    assert result["production_defaults_changed"] is False


def test_receipt_files_and_cli(tmp_path, receipt, monkeypatch):
    out_json, out_md = tmp_path / "receipt.json", tmp_path / "receipt.md"
    write_receipt(receipt, out_json, out_md)
    assert json.loads(out_json.read_text()) == receipt
    assert receipt["verdict"] in out_md.read_text()
    assert "surrogate" in out_md.read_text()
    monkeypatch.setattr(
        "scripts.analysis.cm_bookmark_replay.discover_sources",
        lambda roots: {"selection": "synthetic_frozen_fixture"},
    )
    assert main(["--out-json", str(out_json), "--out-md", str(out_md)]) == 0
    assert json.loads(out_json.read_text()) == receipt


def test_discovery_does_not_promote_sanitized_session(tmp_path):
    path = tmp_path / "session-sanitized.json"
    path.write_text('{"messages": [{"output": "[redacted]"}]}')
    result = discover_sources([tmp_path, tmp_path / "absent"])
    assert result["candidate_count"] == 1
    assert result["selection"] == "synthetic_frozen_fixture"
    assert result["inspected"][0]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("kwargs", [{"prefill_tps": 0}, {"cached_tps": -1}, {"restore_ms": -1}])
def test_invalid_cost_assumptions(kwargs):
    with pytest.raises(ValueError):
        build_receipt(**kwargs)
