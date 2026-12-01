"""Unit tests for CM-5 addressable result handles and branch-replayed store."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import hashlib
import json

import pytest

from src.repl_environment.result_handle_store import (
    DEFAULT_MAX_HANDLES,
    DEFAULT_MAX_HANDLE_BYTES,
    DEFAULT_MAX_SESSION_BYTES,
    HandleBranchError,
    HandleIntegrityError,
    HandleNameError,
    HandleNotFoundError,
    HandlePayloadError,
    HandleQuotaError,
    HandleRecord,
    HandleSizeLimitError,
    HandleTransactionError,
    ResultHandleStore,
)


def _commit_one(store: ResultHandleStore, cell_id: str, name: str, obj: object, branch_id: str | None = None) -> HandleRecord:
    store.begin_cell(cell_id, branch_id=branch_id)
    store.stage_store(name, obj, cell_id=cell_id)
    committed = store.commit_cell(cell_id)
    assert len(committed) == 1
    return committed[0]


def test_handle_record_is_frozen_and_verifies_integrity() -> None:
    store = ResultHandleStore()
    rec = _commit_one(store, "cell-1", "summary_v1", {"ok": True, "count": 3})

    assert rec.handle_name == "summary_v1"
    assert rec.branch_id == "main"
    assert rec.parent_branch_id is None
    assert rec.cell_id == "cell-1"
    assert rec.seq == 1
    assert rec.committed is True
    assert rec.byte_size == len(rec.payload_json.encode("utf-8"))
    assert rec.sha256 == hashlib.sha256(rec.payload_json.encode("utf-8")).hexdigest()
    assert rec.decode() == {"ok": True, "count": 3}

    with pytest.raises(FrozenInstanceError):
        rec.committed = False  # type: ignore[misc]


def test_commit_on_success_vs_abort_zero_leakage() -> None:
    store = ResultHandleStore()
    _commit_one(store, "cell-ok-1", "base", {"v": 1})

    # Stage inside a cell: visible only as staged, never in committed replay.
    store.begin_cell("cell-fail")
    staged = store.stage_store("temp_out", {"secret": "must_not_leak"})
    staged_override = store.stage_store("base", {"v": 999})
    assert staged.committed is False
    assert staged.seq == 0
    assert staged_override.committed is False

    assert store.load("temp_out") == {"secret": "must_not_leak"}
    assert store.load("handle:base") == {"v": 999}
    with pytest.raises(HandleNotFoundError):
        store.load("temp_out", include_staged=False)
    assert store.replay_values("main") == {"base": {"v": 1}}

    discarded = store.abort_cell("cell-fail")
    assert discarded == 2
    assert store.active_cell_id is None
    assert store.staged_handles() == {}
    assert store.last_seq == 1
    assert store.replay_values("main") == {"base": {"v": 1}}
    assert "temp_out" not in store.format_handle_index("main")
    with pytest.raises(HandleNotFoundError):
        store.load("temp_out")

    # Context-manager transaction commits on clean exit, aborts on exception.
    with pytest.raises(RuntimeError, match="boom"):
        with store.cell("cell-ctx-fail"):
            store.stage_store("never_committed", [1, 2, 3])
            raise RuntimeError("boom")
    assert store.replay_values("main") == {"base": {"v": 1}}

    with store.cell("cell-ctx-ok"):
        store.stage_store("ctx_saved", [4, 5])
        store.stage_store("ctx_saved", [4, 5, 6])  # overwrite within same cell
    assert store.replay_values("main") == {"base": {"v": 1}, "ctx_saved": [4, 5, 6]}
    assert store.last_seq == 2


def test_transaction_error_guards() -> None:
    store = ResultHandleStore()
    with pytest.raises(HandleTransactionError):
        store.stage_store("x", 1)
    with pytest.raises(HandleTransactionError):
        store.commit_cell("cell-1")
    with pytest.raises(HandleTransactionError):
        store.abort_cell("cell-1")

    store.begin_cell("cell-1")
    with pytest.raises(HandleTransactionError):
        store.begin_cell("cell-2")
    with pytest.raises(HandleTransactionError):
        store.stage_store("x", 1, cell_id="cell-other")
    with pytest.raises(HandleTransactionError):
        store.commit_cell("cell-other")
    with pytest.raises(HandleTransactionError):
        store.abort_cell("cell-other")
    with pytest.raises(HandleTransactionError):
        store.fork_branch("main", "b1")
    store.abort_cell("cell-1")

    with pytest.raises(HandleTransactionError):
        store.begin_cell("   ")
    with pytest.raises(HandleTransactionError):
        store.begin_cell("bad\ncell")


def test_per_handle_256kib_cap_and_utf8_byte_counting() -> None:
    assert DEFAULT_MAX_HANDLE_BYTES == 262_144
    assert DEFAULT_MAX_SESSION_BYTES == 4 * 1024 * 1024
    assert DEFAULT_MAX_HANDLES == 256

    store = ResultHandleStore()
    # json.dumps("a" * N) adds 2 bytes for surrounding quotes.
    exact_payload = "a" * (DEFAULT_MAX_HANDLE_BYTES - 2)
    store.begin_cell("c-exact")
    rec = store.stage_store("exact_256k", exact_payload)
    assert rec.byte_size == DEFAULT_MAX_HANDLE_BYTES
    store.commit_cell("c-exact")

    too_big = "a" * (DEFAULT_MAX_HANDLE_BYTES - 1)
    store.begin_cell("c-over")
    store.stage_store("keep_me", {"ok": 1})
    with pytest.raises(HandleSizeLimitError):
        store.stage_store("too_big", too_big)
    # Failed stage_store does not clobber already staged writes in the same cell.
    assert set(store.staged_handles()) == {"keep_me"}
    store.commit_cell("c-over")

    # Multi-byte UTF-8 characters must be counted by UTF-8 bytes, not char length.
    # Each "é" is 2 UTF-8 bytes.
    utf8_store = ResultHandleStore(max_handle_bytes=20, max_session_bytes=100)
    utf8_store.begin_cell("c-utf8")
    ok_rec = utf8_store.stage_store("ok_utf8", "é" * 9)  # 2 + 18 = 20 UTF-8 bytes
    assert ok_rec.byte_size == 20
    with pytest.raises(HandleSizeLimitError):
        utf8_store.stage_store("over_utf8", "é" * 10)  # 2 + 20 = 22 > 20 bytes
    utf8_store.commit_cell("c-utf8")


def test_session_total_and_handle_count_caps() -> None:
    # Default 4 MiB session cap with 256 KiB handles: 16 x 256 KiB fits, 17th fails.
    store = ResultHandleStore()
    chunk = "x" * (DEFAULT_MAX_HANDLE_BYTES - 2)
    for idx in range(16):
        _commit_one(store, f"c-{idx}", f"h_{idx}", chunk)
    usage = store.branch_usage("main")
    assert usage["handle_count"] == 16
    assert usage["total_bytes"] == DEFAULT_MAX_SESSION_BYTES

    store.begin_cell("c-overflow")
    with pytest.raises(HandleQuotaError):
        store.stage_store("h_overflow", "z")
    store.abort_cell("c-overflow")

    # Overwriting an existing handle replaces its byte size instead of double-counting.
    small_store = ResultHandleStore(max_handle_bytes=64, max_session_bytes=100, max_handles=2)
    _commit_one(small_store, "s1", "a", "x" * 40)  # 42 bytes
    _commit_one(small_store, "s2", "b", "y" * 40)  # 42 bytes -> total 84

    small_store.begin_cell("s3")
    with pytest.raises(HandleQuotaError):
        small_store.stage_store("c", "z")  # max_handles=2 reached
    # Overwrite "a" with 50-byte string (52 bytes -> 52 + 42 = 94 <= 100, count stays 2).
    small_store.stage_store("a", "w" * 50)
    small_store.commit_cell("s3")
    assert small_store.branch_usage("main")["total_bytes"] == 94

    small_store.begin_cell("s4")
    with pytest.raises(HandleQuotaError):
        small_store.stage_store("a", "w" * 58)  # 60 + 42 = 102 > 100
    small_store.abort_cell("s4")


def test_multi_level_branch_fork_override_isolation_and_replay() -> None:
    store = ResultHandleStore()
    _commit_one(store, "m1", "alpha", {"step": 1})  # seq 1
    _commit_one(store, "m2", "beta", {"step": 2})   # seq 2
    _commit_one(store, "m3", "gamma", {"step": 3})  # seq 3 (after fork point 2)

    # Fork exp_a at seq=2 (before gamma was committed).
    b_a = store.fork_branch("main", "exp_a", at_seq=2)
    assert b_a.parent_branch_id == "main"
    assert b_a.fork_seq == 2
    assert store.replay_values("exp_a") == {"alpha": {"step": 1}, "beta": {"step": 2}}

    # Override beta and add delta on exp_a.
    _commit_one(store, "a1", "beta", {"step": 20}, branch_id="exp_a")   # seq 4
    _commit_one(store, "a2", "delta", {"step": 4}, branch_id="exp_a")   # seq 5

    # Sibling fork exp_b from main at seq=2 must be completely isolated from exp_a and main seq=3.
    store.fork_branch("main", "exp_b", at_seq=2)
    _commit_one(store, "b1", "beta", {"step": 99}, branch_id="exp_b")   # seq 6
    _commit_one(store, "b2", "epsilon", {"step": 5}, branch_id="exp_b")  # seq 7

    # Multi-level fork from exp_a at seq=4 (includes beta=20, excludes delta seq=5).
    store.fork_branch("exp_a", "exp_a_leaf", at_seq=4)
    _commit_one(store, "l1", "zeta", {"step": 6}, branch_id="exp_a_leaf")  # seq 8

    # Earlier cutoff on child branch than parent fork_seq (exp_a_early at seq=1).
    store.fork_branch("exp_a", "exp_a_early", at_seq=1)

    assert store.replay_values("main") == {
        "alpha": {"step": 1},
        "beta": {"step": 2},
        "gamma": {"step": 3},
    }
    assert store.replay_values("exp_a") == {
        "alpha": {"step": 1},
        "beta": {"step": 20},
        "delta": {"step": 4},
    }
    assert store.replay_values("exp_b") == {
        "alpha": {"step": 1},
        "beta": {"step": 99},
        "epsilon": {"step": 5},
    }
    assert store.replay_values("exp_a_leaf") == {
        "alpha": {"step": 1},
        "beta": {"step": 20},
        "zeta": {"step": 6},
    }
    assert store.replay_values("exp_a_early") == {"alpha": {"step": 1}}

    # Verify deterministic commit-order replay records on exp_a_leaf.
    leaf_records = store.replay_records("exp_a_leaf")
    assert [r.seq for r in leaf_records] == [1, 2, 4, 8]
    assert [r.handle_name for r in leaf_records] == ["alpha", "beta", "beta", "zeta"]
    assert store.replay_branch("exp_a_leaf") == store.replay_branch("exp_a_leaf")

    # Sibling quota isolation: filling exp_b does not restrict exp_a.
    iso_store = ResultHandleStore(max_handle_bytes=64, max_session_bytes=100, max_handles=4)
    _commit_one(iso_store, "i1", "base", "a" * 30)  # 32 bytes
    iso_store.fork_branch("main", "sib_a")
    iso_store.fork_branch("main", "sib_b")
    _commit_one(iso_store, "ia", "sa", "b" * 58, branch_id="sib_a")  # 32 + 60 = 92
    _commit_one(iso_store, "ib", "sb", "c" * 58, branch_id="sib_b")  # 32 + 60 = 92
    assert iso_store.branch_usage("sib_a")["total_bytes"] == 92
    assert iso_store.branch_usage("sib_b")["total_bytes"] == 92

    # Invalid branch operations fail closed.
    with pytest.raises(HandleBranchError):
        store.fork_branch("missing", "x")
    with pytest.raises(HandleBranchError):
        store.fork_branch("main", "exp_a")  # duplicate
    with pytest.raises(HandleBranchError):
        store.fork_branch("main", "neg", at_seq=-1)
    with pytest.raises(HandleBranchError):
        store.fork_branch("exp_a", "future", at_seq=99)
    with pytest.raises(HandleBranchError):
        store.fork_branch("main", "bool_seq", at_seq=True)


def test_format_handle_index_is_compact_and_prefix_stable() -> None:
    store = ResultHandleStore()
    assert store.format_handle_index("main") == ""

    r1 = _commit_one(store, "c1", "first_res", {"secret_payload": "DO_NOT_DUMP_1"})
    idx1 = store.format_handle_index("main")
    assert "first_res" in idx1
    assert str(r1.byte_size) in idx1
    assert r1.sha256[:12] in idx1
    assert "c1" in idx1
    assert "DO_NOT_DUMP_1" not in idx1

    r2 = _commit_one(store, "c2", "aaa_second", {"secret_payload": "DO_NOT_DUMP_2"})
    idx2 = store.format_handle_index("main")
    assert "aaa_second" in idx2
    assert r2.sha256[:12] in idx2
    assert "DO_NOT_DUMP_2" not in idx2
    # Append-only new handle preserves earlier handle line deterministically.
    assert idx1.splitlines()[1] == idx2.splitlines()[1]
    assert store.format_handle_index("main") == idx2


def test_jsonl_roundtrip_and_tamper_detection(tmp_path) -> None:
    store = ResultHandleStore(max_handle_bytes=2048, max_session_bytes=8192, max_handles=32)
    _commit_one(store, "c1", "root_item", {"k": [1, 2, 3]})
    store.fork_branch("main", "feat")
    store.fork_branch("main", "empty_branch")
    store.switch_branch("feat")
    _commit_one(store, "c2", "feat_item", {"nested": {"flag": True}}, branch_id="feat")

    # Stage an uncommitted cell before save: must NOT appear in persisted JSONL.
    store.begin_cell("uncommitted")
    store.stage_store("ephemeral", {"leak": False})

    jsonl_path = tmp_path / "handles.jsonl"
    store.save_jsonl(jsonl_path)

    restored = ResultHandleStore.load_jsonl(
        jsonl_path,
        max_handle_bytes=2048,
        max_session_bytes=8192,
        max_handles=32,
    )
    assert restored.active_branch == "feat"
    assert restored.last_seq == 2
    assert [b.branch_id for b in restored.list_branches()] == ["main", "feat", "empty_branch"]
    assert restored.replay_values("main") == {"root_item": {"k": [1, 2, 3]}}
    assert restored.replay_values("feat") == {
        "root_item": {"k": [1, 2, 3]},
        "feat_item": {"nested": {"flag": True}},
    }
    assert restored.replay_values("empty_branch") == {"root_item": {"k": [1, 2, 3]}}
    assert restored.format_handle_index("feat") == store.format_handle_index("feat")
    with pytest.raises(HandleNotFoundError):
        restored.load("ephemeral", branch_id="feat")

    original_lines = jsonl_path.read_text(encoding="utf-8").splitlines()

    # 1. Tamper payload_json content.
    tampered_payload = tmp_path / "tamper_payload.jsonl"
    lines = list(original_lines)
    rec_obj = json.loads(lines[3])  # first handle record
    rec_obj["payload_json"] = '{"k":[1,2,9]}'
    lines[3] = json.dumps(rec_obj)
    tampered_payload.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(HandleIntegrityError):
        ResultHandleStore.load_jsonl(tampered_payload)

    # 2. Tamper sha256 even if payload matches original.
    tampered_sha = tmp_path / "tamper_sha.jsonl"
    lines = list(original_lines)
    rec_obj = json.loads(lines[3])
    rec_obj["sha256"] = "0" * 64
    lines[3] = json.dumps(rec_obj)
    tampered_sha.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(HandleIntegrityError):
        ResultHandleStore.load_jsonl(tampered_sha)

    # 3. Tamper metadata (cell_id) while keeping payload_json and payload sha256 untouched.
    tampered_meta = tmp_path / "tamper_meta.jsonl"
    lines = list(original_lines)
    rec_obj = json.loads(lines[3])
    rec_obj["cell_id"] = "forged_cell"
    lines[3] = json.dumps(rec_obj)
    tampered_meta.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(HandleIntegrityError):
        ResultHandleStore.load_jsonl(tampered_meta)

    # 4. Delete a record line (manifest chain / record_count must fail closed).
    deleted_line = tmp_path / "deleted_line.jsonl"
    deleted_line.write_text("\n".join(original_lines[:3] + original_lines[4:]) + "\n", encoding="utf-8")
    with pytest.raises(HandleIntegrityError):
        ResultHandleStore.load_jsonl(deleted_line)

    # 5. Truncate manifest / corrupt JSON / empty file.
    no_manifest = tmp_path / "no_manifest.jsonl"
    no_manifest.write_text("\n".join(original_lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(HandleIntegrityError):
        ResultHandleStore.load_jsonl(no_manifest)

    corrupt_json = tmp_path / "corrupt.jsonl"
    corrupt_json.write_text("{not-json\n", encoding="utf-8")
    with pytest.raises(HandleIntegrityError):
        ResultHandleStore.load_jsonl(corrupt_json)

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(HandleIntegrityError):
        ResultHandleStore.load_jsonl(empty_file)


def test_invalid_handle_names_and_non_json_payloads_fail_closed() -> None:
    store = ResultHandleStore()

    valid_names = ["a", "Result_1", "metric.v2-alpha", "A" + "b" * 63]
    store.begin_cell("c-valid")
    for name in valid_names:
        rec = store.stage_store(name, {"name": name})
        assert rec.handle_name == name
    store.commit_cell("c-valid")

    invalid_names = [
        "",
        "1starts_with_digit",
        "_starts_with_underscore",
        "-starts_with_hyphen",
        ".starts_with_dot",
        "A" + "b" * 64,  # 65 chars (> 64)
        "foo..bar",
        "foo/bar",
        "foo\\bar",
        "handle:foo",
        "has space",
        "trailing\n",
        "ctrl\x00char",
        123,
    ]
    store.begin_cell("c-invalid-names")
    for bad in invalid_names:
        with pytest.raises(HandleNameError):
            store.stage_store(bad, 1)  # type: ignore[arg-type]

    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    bad_payloads = [
        object(),
        {1, 2, 3},
        b"raw-bytes",
        lambda x: x,
        float("nan"),
        float("inf"),
        float("-inf"),
        cyclic,
    ]
    for payload in bad_payloads:
        with pytest.raises(HandlePayloadError):
            store.stage_store("valid_target", payload)
    store.abort_cell("c-invalid-names")
    assert store.replay_values("main") == {name: {"name": name} for name in valid_names}
