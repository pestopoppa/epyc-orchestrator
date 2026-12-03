"""AP-DGM-PROV: selector-replay package freezer + SHA-256 provenance verifier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.autopilot_core import selector_replay_freeze as srf
from src.autopilot_core.selector_replay_freeze import (
    EVALUABLE,
    NOT_EVALUABLE,
    FreezeInputs,
    HoldoutSpec,
    ProvenanceMismatchError,
    SelectorReplayFreezeError,
)

IDENTITIES = {
    "policy_revision": "pol-1",
    "scorer_revision": "sc-1",
    "selector_id": "latest_same_species/v1",
    "archive_id": "arc-1",
    "endpoint_id": "ep-1",
    "model_id": "m-1",
    "decoding_id": "dec-abc",
}
BUDGETS = {"evaluator_calls": 10, "proposer_tokens": 1000, "proposer_cost": 0.0,
           "wall_seconds": 60.5}
TIE_BREAKS = {"archive": "lexical_trial_id", "endpoint": "newest_first"}


def _menu(candidates, *, holdout_id="H1", decoding="dec-abc"):
    return {
        "menu_kind": "derived_same_species_committed_promotions",
        "eligible_candidates": [{"trial_id": c} for c in candidates],
        "selector_revision": "latest_same_species/v1",
        "eligibility_tie_break": "newest_baseline_promotion_event_first",
        "decoding_id": decoding,
        "holdout": {"declared": holdout_id is not None, "holdout_id": holdout_id,
                    "declared_at": "2026-01-01T00:00:00Z"},
    }


def _row(tid, ts, *, parent=None, menu=None, species="prompt", proposals=None):
    lineage = {"rule": "latest", "species": species, "parent_trial_id": parent}
    if menu is not None:
        lineage["selection_menu"] = menu
    if proposals is not None:
        lineage["planner_proposal_menu"] = proposals
    return {"trial_id": tid, "timestamp": ts, "species": species, "lineage": lineage}


def _good_rows():
    return [
        {"trial_id": 1, "timestamp": "2026-02-01T00:00:00Z"},  # no lineage: not a decision
        _row(3, "2026-02-03T00:00:00Z", parent=1, menu=_menu([1])),
        _row(2, "2026-02-02T00:00:00Z", parent=1, menu=_menu([1])),
        _row(4, "2026-03-01T00:00:00Z", parent=3, menu=_menu([3, 2, 1]), species="code"),
    ]


def _write_jsonl(path: Path, rows) -> Path:
    path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
    return path


def _holdout(**kw):
    base = {"holdout_id": "H1", "declared_at": "2026-01-01T00:00:00Z",
            "split_from": "2026-02-15T00:00:00Z"}
    base.update(kw)
    return HoldoutSpec(**base)


def _inputs(tmp_path, rows=None, **kw):
    journal = _write_jsonl(tmp_path / "j.jsonl", _good_rows() if rows is None else rows)
    base = dict(journals={"shard0": journal}, identities=dict(IDENTITIES),
                budgets=dict(BUDGETS), incumbent_policy="latest_same_species",
                tie_breaks=dict(TIE_BREAKS), holdout=_holdout())
    base.update(kw)
    return FreezeInputs(**base)


# --- canonical helpers ---------------------------------------------------------------

def test_canonical_json_is_sorted_and_compact():
    assert srf.canonical_json_bytes({"b": 1, "a": [1, 2]}) == b'{"a":[1,2],"b":1}'


def test_canonical_json_refuses_nan():
    with pytest.raises(SelectorReplayFreezeError):
        srf.canonical_json_bytes({"x": float("nan")})


@pytest.mark.parametrize("value", ["2026-01-01T00:00:00", "garbage", None, "",
                                   "2026-01-01T00:00:00+02:00"])
def test_parse_utc_refuses_naive_or_non_utc(value):
    with pytest.raises(SelectorReplayFreezeError):
        srf.parse_utc(value, "ctx")


def test_parse_utc_accepts_z_and_zero_offset():
    assert srf.parse_utc("2026-01-01T00:00:00Z", "c") == srf.parse_utc(
        "2026-01-01T00:00:00+00:00", "c")


# --- journal parsing / decision extraction ---------------------------------------------

def test_parse_journal_skips_blank_and_refuses_corrupt():
    assert len(srf.parse_journal_bytes(b'{"a":1}\n\n{"b":2}\n')) == 2
    with pytest.raises(SelectorReplayFreezeError, match=":2 corrupt"):
        srf.parse_journal_bytes(b'{"a":1}\n{bad\n')
    with pytest.raises(SelectorReplayFreezeError, match="not a JSON object"):
        srf.parse_journal_bytes(b"[1]\n")


def test_extract_decisions_reads_menu_verbatim():
    decs = srf.extract_decisions(_good_rows())
    assert [d["trial_id"] for d in decs] == [3, 2, 4]
    four = decs[-1]
    assert four["eligible_candidates"] == [3, 2, 1]
    assert four["task_id"] == "code"
    assert four["missing_fields"] == []
    assert four["holdout_id"] == "H1"


def test_extract_decisions_flags_missing_menu_never_derives_it():
    decs = srf.extract_decisions([_row(5, "2026-02-01T00:00:00Z", parent=1)])
    assert decs[0]["eligible_candidates"] is None
    assert set(decs[0]["missing_fields"]) == {
        "eligible_candidates", "selector_revision", "eligibility_tie_break",
        "decoding_id", "holdout"}


def test_extract_decisions_flags_unresolved_decoding_and_parent_outside_menu():
    menu = _menu([7], decoding=None)
    decs = srf.extract_decisions([_row(9, "2026-02-01T00:00:00Z", parent=8, menu=menu)])
    assert "decoding_id" in decs[0]["missing_fields"]
    assert "parent_not_in_menu" in decs[0]["missing_fields"]


def test_extract_decisions_digests_planner_proposal_menu():
    proposals = {"draft_primary": {"action_digest": "x"}}
    decs = srf.extract_decisions(
        [_row(9, "2026-02-01T00:00:00Z", menu=_menu([]), proposals=proposals)])
    assert decs[0]["planner_proposal_menu_sha256"] == srf.sha256_hex(
        srf.canonical_json_bytes(proposals))


def test_extract_decisions_refuses_bad_trial_id_or_timestamp():
    with pytest.raises(SelectorReplayFreezeError, match="trial_id"):
        srf.extract_decisions([{"trial_id": True, "lineage": {"rule": "x"}}])
    with pytest.raises(SelectorReplayFreezeError, match="timestamp"):
        srf.extract_decisions([{"trial_id": 1, "timestamp": "nope", "lineage": {"rule": "x"}}])


def test_extract_decisions_refuses_malformed_candidate():
    menu = _menu([1])
    menu["eligible_candidates"] = [{"trial_id": "abc"}]
    decs = srf.extract_decisions([_row(2, "2026-02-01T00:00:00Z", menu=menu)])
    assert decs[0]["eligible_candidates"] is None


# --- holdout ------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [{"holdout_id": ""}, {"declared_at": "x"},
                                {"split_from": None}, {"split_from": "bad"}])
def test_holdout_spec_validation(kw):
    with pytest.raises(SelectorReplayFreezeError):
        _holdout(**kw).validate()


def test_holdout_by_task_ids(tmp_path):
    inputs = _inputs(tmp_path, holdout=_holdout(split_from=None, task_ids=("code",)))
    manifest, _ = srf.build_package(inputs)
    assert manifest["holdout_decision_ids"] == ["trial-4"]
    assert manifest["disposition"] == EVALUABLE


# --- build / freeze ----------------------------------------------------------------

def test_complete_package_is_evaluable_and_ordered(tmp_path):
    manifest, files = srf.build_package(_inputs(tmp_path))
    assert manifest["disposition"] == EVALUABLE, manifest["missing_fields"]
    assert manifest["missing_fields"] == []
    order = json.loads(files[srf.TASK_ORDER_NAME])
    assert [o["decision_id"] for o in order] == ["trial-2", "trial-3", "trial-4"]
    assert [o["split"] for o in order] == ["train", "train", "holdout"]
    assert manifest["decision_count"] == 3 and manifest["journal_rows"] == 4
    assert manifest["observe_only"] is True
    assert manifest["external_benchmark_fetched"] is False


def test_build_is_deterministic(tmp_path):
    a, fa = srf.build_package(_inputs(tmp_path))
    b, fb = srf.build_package(_inputs(tmp_path))
    assert a == b and fa == fb


def test_artifact_bytes_are_verbatim(tmp_path):
    inputs = _inputs(tmp_path)
    _, files = srf.build_package(inputs)
    raw = (tmp_path / "j.jsonl").read_bytes()
    assert files["artifacts/journal-shard0.jsonl"] == raw


def test_manifest_self_digest(tmp_path):
    manifest, _ = srf.build_package(_inputs(tmp_path))
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    assert manifest["manifest_sha256"] == srf.sha256_hex(srf.canonical_json_bytes(body))


def test_any_journal_byte_change_changes_manifest(tmp_path):
    a, _ = srf.build_package(_inputs(tmp_path))
    rows = _good_rows()
    rows[0]["extra"] = 1
    b, _ = srf.build_package(_inputs(tmp_path, rows=rows))
    assert a["manifest_sha256"] != b["manifest_sha256"]


@pytest.mark.parametrize("mutate, expected", [
    (lambda kw: kw["identities"].pop("model_id"), "identity.model_id"),
    (lambda kw: kw["identities"].update(decoding_id="unresolved"), "identity.decoding_id"),
    (lambda kw: kw["budgets"].pop("wall_seconds"), "budget.wall_seconds"),
    (lambda kw: kw["tie_breaks"].pop("endpoint"), "tie_break.endpoint"),
    (lambda kw: kw.update(incumbent_policy=""), "incumbent_policy"),
    (lambda kw: kw.update(holdout=None), "holdout.undeclared"),
    (lambda kw: kw.update(holdout=_holdout(declared_at="2026-02-02T12:00:00Z")),
     "holdout.declared_after_first_decision"),
    (lambda kw: kw.update(holdout=_holdout(split_from="2027-01-01T00:00:00Z")), "holdout.empty"),
    (lambda kw: kw.update(holdout=_holdout(split_from="2020-01-01T00:00:00Z")),
     "holdout.no_train_decisions"),
    (lambda kw: kw.update(holdout=_holdout(holdout_id="H2")), "holdout.row_id_mismatch"),
    (lambda kw: kw["identities"].update(decoding_id="dec-other"),
     "identity.decoding_id_row_mismatch"),
])
def test_missing_provenance_makes_package_not_evaluable(tmp_path, mutate, expected):
    kw = dict(identities=dict(IDENTITIES), budgets=dict(BUDGETS), tie_breaks=dict(TIE_BREAKS),
              incumbent_policy="latest_same_species", holdout=_holdout())
    mutate(kw)
    manifest, _ = srf.build_package(_inputs(tmp_path, **kw))
    assert expected in manifest["missing_fields"]
    assert manifest["disposition"] == NOT_EVALUABLE


def test_legacy_rows_without_menu_are_not_evaluable(tmp_path):
    rows = [_row(2, "2026-02-02T00:00:00Z", parent=1),
            _row(3, "2026-03-02T00:00:00Z", parent=2)]
    manifest, _ = srf.build_package(_inputs(tmp_path, rows=rows))
    assert manifest["disposition"] == NOT_EVALUABLE
    assert "decision.eligible_candidates[2]" in manifest["missing_fields"]


def test_no_decisions_is_not_evaluable(tmp_path):
    manifest, _ = srf.build_package(
        _inputs(tmp_path, rows=[{"trial_id": 1, "timestamp": "2026-01-02T00:00:00Z"}]))
    assert "decisions.none_recorded" in manifest["missing_fields"]
    assert manifest["disposition"] == NOT_EVALUABLE


@pytest.mark.parametrize("budgets", [{"wall_seconds": -1}, {"wall_seconds": float("inf")},
                                     {"wall_seconds": "10"}, {"bogus": 1},
                                     {"wall_seconds": True}])
def test_invalid_budgets_refused(tmp_path, budgets):
    with pytest.raises(SelectorReplayFreezeError):
        srf.build_package(_inputs(tmp_path, budgets=budgets))


@pytest.mark.parametrize("name", ["../x", "a/b", "", ".hidden", "a..b"])
def test_unsafe_names_refused(tmp_path, name):
    journal = _write_jsonl(tmp_path / "j.jsonl", _good_rows())
    with pytest.raises(SelectorReplayFreezeError, match="unsafe"):
        srf.build_package(_inputs(tmp_path, journals={name: journal}))


def test_duplicate_names_across_journals_and_artifacts_refused(tmp_path):
    journal = _write_jsonl(tmp_path / "j.jsonl", _good_rows())
    with pytest.raises(SelectorReplayFreezeError, match="unique"):
        srf.build_package(_inputs(tmp_path, extra_artifacts={"shard0": journal}))


def test_no_journals_or_unreadable_journal_refused(tmp_path):
    with pytest.raises(SelectorReplayFreezeError, match="at least one"):
        srf.build_package(_inputs(tmp_path, journals={}))
    with pytest.raises(SelectorReplayFreezeError, match="unreadable"):
        srf.build_package(_inputs(tmp_path, journals={"x": tmp_path / "missing.jsonl"}))


def test_identical_rows_across_shards_dedupe_conflicts_refuse(tmp_path):
    rows = _good_rows()
    a = _write_jsonl(tmp_path / "a.jsonl", rows)
    b = _write_jsonl(tmp_path / "b.jsonl", rows[1:2])
    manifest, _ = srf.build_package(_inputs(tmp_path, journals={"a": a, "b": b}))
    assert manifest["decision_count"] == 3
    conflict = [_row(3, "2026-02-03T00:00:00Z", parent=2, menu=_menu([2]))]
    c = _write_jsonl(tmp_path / "c.jsonl", conflict)
    with pytest.raises(SelectorReplayFreezeError, match="conflicting"):
        srf.build_package(_inputs(tmp_path, journals={"a": a, "c": c}))


def test_extra_artifacts_are_snapshotted(tmp_path):
    graph = tmp_path / "graph.json"
    graph.write_bytes(b'{"nodes":[1,2]}')
    manifest, files = srf.build_package(_inputs(tmp_path, extra_artifacts={"graph": graph}))
    meta = manifest["artifacts"]["artifacts/extra-graph.json"]
    assert meta["role"] == "extra"
    assert meta["sha256"] == srf.sha256_hex(b'{"nodes":[1,2]}')
    assert files["artifacts/extra-graph.json"] == b'{"nodes":[1,2]}'


def test_receipt_binds_manifest_and_artifacts(tmp_path):
    manifest, files = srf.build_package(_inputs(tmp_path))
    receipt = json.loads(files[srf.RECEIPT_NAME])
    assert receipt["schema"] == "VB-DGM-1"
    assert receipt["manifest_sha256"] == manifest["manifest_sha256"]
    assert receipt["manifest_file_sha256"] == srf.sha256_hex(files[srf.MANIFEST_NAME])
    assert receipt["artifact_digests"] == [
        ["artifacts/journal-shard0.jsonl", manifest["artifacts"][
            "artifacts/journal-shard0.jsonl"]["sha256"]]]
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    assert receipt["receipt_sha256"] == srf.sha256_hex(srf.canonical_json_bytes(body))


# --- freeze to disk + verify -------------------------------------------------------

def test_freeze_then_verify_ok_and_idempotent(tmp_path):
    out = tmp_path / "pkg"
    inputs = _inputs(tmp_path)
    m1 = srf.freeze_package(inputs, out)
    assert srf.verify_package(out, strict=True)["ok"]
    m2 = srf.freeze_package(inputs, out)
    assert m1 == m2
    result = srf.verify_package(out)
    assert result == {"ok": True, "errors": [], "manifest_sha256": m1["manifest_sha256"],
                      "disposition": EVALUABLE}


def test_freeze_refuses_to_overwrite_with_different_bytes_and_writes_nothing(tmp_path):
    out = tmp_path / "pkg"
    srf.freeze_package(_inputs(tmp_path), out)
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    rows = _good_rows()
    rows.append(_row(5, "2026-03-05T00:00:00Z", parent=4, menu=_menu([4])))
    with pytest.raises(SelectorReplayFreezeError, match="immutable"):
        srf.freeze_package(_inputs(tmp_path, rows=rows), out)
    after = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert before == after


def test_freeze_does_not_mutate_source(tmp_path):
    inputs = _inputs(tmp_path)
    raw = (tmp_path / "j.jsonl").read_bytes()
    srf.freeze_package(inputs, tmp_path / "pkg")
    assert (tmp_path / "j.jsonl").read_bytes() == raw


def _frozen(tmp_path):
    out = tmp_path / "pkg"
    srf.freeze_package(_inputs(tmp_path), out)
    return out


def test_verify_detects_artifact_tamper(tmp_path):
    out = _frozen(tmp_path)
    path = out / "artifacts/journal-shard0.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    result = srf.verify_package(out)
    assert not result["ok"]
    assert "artifact digest mismatch: artifacts/journal-shard0.jsonl" in result["errors"]
    with pytest.raises(ProvenanceMismatchError):
        srf.verify_package(out, strict=True)


def test_verify_detects_missing_and_unlisted_files(tmp_path):
    out = _frozen(tmp_path)
    (out / "artifacts/journal-shard0.jsonl").unlink()
    (out / "artifacts/sneaky.json").write_text("{}")
    errors = srf.verify_package(out)["errors"]
    assert "missing artifact: artifacts/journal-shard0.jsonl" in errors
    assert "unlisted file: artifacts/sneaky.json" in errors


def test_verify_detects_task_order_and_decision_tamper(tmp_path):
    out = _frozen(tmp_path)
    (out / srf.TASK_ORDER_NAME).write_text("[]\n")
    (out / srf.DECISIONS_NAME).write_text("")
    errors = srf.verify_package(out)["errors"]
    assert f"digest mismatch: {srf.TASK_ORDER_NAME}" in errors
    assert f"digest mismatch: {srf.DECISIONS_NAME}" in errors


def test_verify_detects_manifest_edit_even_with_recomputed_self_digest(tmp_path):
    out = _frozen(tmp_path)
    manifest = json.loads((out / srf.MANIFEST_NAME).read_bytes())
    manifest["disposition"] = NOT_EVALUABLE
    assert srf.verify_package(out)["ok"]
    (out / srf.MANIFEST_NAME).write_bytes(srf.canonical_json_bytes(manifest) + b"\n")
    assert "manifest self-digest mismatch" in srf.verify_package(out)["errors"]
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    manifest["manifest_sha256"] = srf.sha256_hex(srf.canonical_json_bytes(body))
    (out / srf.MANIFEST_NAME).write_bytes(srf.canonical_json_bytes(manifest) + b"\n")
    assert srf.verify_package(out)["errors"] == ["VB-DGM-1 receipt mismatch"]


def test_verify_detects_receipt_tamper(tmp_path):
    out = _frozen(tmp_path)
    receipt = json.loads((out / srf.RECEIPT_NAME).read_bytes())
    receipt["disposition"] = "whatever"
    (out / srf.RECEIPT_NAME).write_bytes(srf.canonical_json_bytes(receipt))
    assert "VB-DGM-1 receipt mismatch" in srf.verify_package(out)["errors"]


def test_verify_handles_missing_or_garbage_manifest(tmp_path):
    out = _frozen(tmp_path)
    (out / srf.MANIFEST_NAME).write_text("not json")
    result = srf.verify_package(out)
    assert not result["ok"] and result["manifest_sha256"] is None
    empty = tmp_path / "empty"
    empty.mkdir()
    assert "unreadable: manifest.json" in srf.verify_package(empty)["errors"]


def test_verify_refuses_path_traversal_entry(tmp_path):
    out = _frozen(tmp_path)
    manifest = json.loads((out / srf.MANIFEST_NAME).read_bytes())
    manifest["artifacts"]["../j.jsonl"] = {"sha256": "0", "bytes": 0}
    (out / srf.MANIFEST_NAME).write_bytes(srf.canonical_json_bytes(manifest))
    assert "missing artifact: ../j.jsonl" in srf.verify_package(out)["errors"]


def test_not_evaluable_package_still_freezes_and_verifies(tmp_path):
    out = tmp_path / "pkg"
    manifest = srf.freeze_package(_inputs(tmp_path, holdout=None), out)
    assert manifest["disposition"] == NOT_EVALUABLE
    result = srf.verify_package(out, strict=True)
    assert result["ok"] and result["disposition"] == NOT_EVALUABLE
