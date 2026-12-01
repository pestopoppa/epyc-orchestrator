"""Unit tests for AP-DGM-PROV deterministic trial-lineage provenance archive."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "autopilot"))

from dgm_provenance import (  # noqa: E402
    SCHEMA_VERSION,
    CorruptProvenanceError,
    DuplicateTrialError,
    LineageArchive,
    LineageCycleError,
    OrphanParentError,
    TrialNode,
    audit_journal_paths,
    compute_mutation_signature,
    discover_journal_paths,
    main as cli_main,
    resolve_journal_row_parent,
)

_TOKEN_12_19_RE = re.compile(r"\b\d{12,19}\b")
_FLOAT_GT6_RE = re.compile(r"\d+\.\d{7,}")


def _check_hygiene(raw_text: str) -> None:
    assert "/tmp/" not in raw_text
    assert "[belief:" not in raw_text
    assert "[no-belief:" not in raw_text
    assert not _TOKEN_12_19_RE.search(raw_text), "Found 12-19 digit token in JSON output"
    assert not _FLOAT_GT6_RE.search(raw_text), "Found float with >6 decimal places"


def _build_branched_nodes() -> list[TrialNode]:
    return [
        TrialNode(
            trial_id=0,
            parent_id=None,
            species="seeder",
            action_type="seed_batch",
            mutation_signature="mut_root_0",
            quality=1.0,
            speed=20.0,
            keep_revert_decision="keep",
        ),
        TrialNode(
            trial_id=1,
            parent_id=0,
            species="seeder",
            action_type="prompt_edit",
            mutation_signature="mut_a",
            quality=1.1,
            speed=21.0,
            keep_revert_decision="keep",
        ),
        TrialNode(
            trial_id=2,
            parent_id=0,
            species="numeric_swarm",
            action_type="numeric_trial",
            mutation_signature="mut_b",
            quality=1.2,
            speed=22.0,
            keep_revert_decision="keep",
        ),
        TrialNode(
            trial_id=3,
            parent_id=1,
            species="seeder",
            action_type="prompt_edit",
            mutation_signature="mut_a",  # repeated along lineage 0 -> 1 -> 3
            quality=1.05,
            keep_revert_decision="revert",
        ),
        TrialNode(
            trial_id=4,
            parent_id=1,
            species="seeder",
            action_type="prompt_edit",
            mutation_signature="mut_c",
            quality=1.25,
            keep_revert_decision="keep",
            bug_corrupted_by="bugfix-sha",  # invalid child
        ),
        TrialNode(
            trial_id=5,
            parent_id=2,
            species="numeric_swarm",
            action_type="numeric_trial",
            mutation_signature="mut_d",
            quality=1.35,
            keep_revert_decision="keep",
        ),
        TrialNode(
            trial_id=6,
            parent_id=None,
            species="gepa_optimizer",
            action_type="gepa_step",
            mutation_signature="mut_root_6",
            quality=1.02,
            keep_revert_decision="keep",
        ),
        TrialNode(
            trial_id=7,
            parent_id=6,
            species="gepa_optimizer",
            action_type="gepa_step",
            mutation_signature="mut_b",  # novel in clade 6, already seen in archive at trial 2 (depth 1)
            quality=1.18,
            keep_revert_decision="keep",
            outcome_status="invalid",
        ),
    ]


# ── Root & branched lineage tracking ─────────────────────────────────────────


def test_root_and_branched_genealogy_reconstruction():
    nodes = _build_branched_nodes()
    archive = LineageArchive.from_nodes(nodes)

    assert len(archive) == 8
    assert 5 in archive
    assert [n.trial_id for n in archive.roots()] == [0, 6]
    assert [n.trial_id for n in archive.leaves()] == [3, 4, 5, 7]

    assert archive.ancestor_ids(5) == [0, 2, 5]
    assert archive.ancestor_ids(5, include_self=False) == [0, 2]
    assert archive.root_of(5).trial_id == 0
    assert archive.depth(0) == 0
    assert archive.depth(2) == 1
    assert archive.depth(5) == 2

    assert [n.trial_id for n in archive.children_of(1)] == [3, 4]
    assert [n.trial_id for n in archive.children_of(1, valid_only=True)] == [3]

    assert [n.trial_id for n in archive.descendants(0)] == [1, 2, 3, 4, 5]
    assert archive.descendant_count(0, valid_only=False) == 5
    assert archive.descendant_count(0, valid_only=True) == 4  # excludes 4 (bug_corrupted_by)
    assert archive.direct_child_count(6, valid_only=False) == 1
    assert archive.direct_child_count(6, valid_only=True) == 0  # 7 has outcome_status=invalid

    stats = archive.clade_stats(0)
    assert stats["root_id"] == 0
    assert stats["direct_children"] == 2
    assert stats["total_descendants"] == 5
    assert stats["valid_descendants"] == 4
    assert stats["kept_descendants"] == 3  # 1, 2, 5 (3 is revert, 4 is bug_corrupted)
    assert stats["max_subtree_depth"] == 2
    assert stats["best_quality"] == 1.35
    assert stats["species_set"] == ["numeric_swarm", "seeder"]


def test_from_nodes_order_invariance_and_string_ids():
    nodes = [
        TrialNode(trial_id="root", parent_id=None, mutation_signature="m0"),
        TrialNode(trial_id="child_a", parent_id="root", mutation_signature="m1"),
        TrialNode(trial_id="child_b", parent_id="root", mutation_signature="m2"),
        TrialNode(trial_id="grand", parent_id="child_a", mutation_signature="m3"),
    ]
    fwd = LineageArchive.from_nodes(nodes)
    rev = LineageArchive.from_nodes(reversed(nodes))

    assert fwd.archive_digest() == rev.archive_digest()
    assert [n.trial_id for n in fwd.nodes()] == ["root", "child_a", "child_b", "grand"]
    assert fwd.ancestor_ids("grand") == ["root", "child_a", "grand"]
    assert fwd.validate_dag() == {
        "valid": True,
        "node_count": 4,
        "root_count": 1,
        "leaf_count": 2,
        "max_depth": 2,
    }


def test_unknown_trial_lookup_raises_key_error():
    archive = LineageArchive()
    with pytest.raises(KeyError):
        archive.get(42)
    with pytest.raises(KeyError):
        archive.ancestors(42)
    with pytest.raises(KeyError):
        archive.descendants(42)


# ── Fail-closed validation (duplicate / orphan / cycle / corrupt) ────────────


def test_fail_closed_duplicate_id():
    archive = LineageArchive()
    archive.add(TrialNode(trial_id=0, parent_id=None))
    with pytest.raises(DuplicateTrialError):
        archive.add(TrialNode(trial_id=0, parent_id=None))

    with pytest.raises(DuplicateTrialError):
        LineageArchive.from_nodes(
            [TrialNode(trial_id="x"), TrialNode(trial_id="x")]
        )


def test_fail_closed_orphan_parent():
    archive = LineageArchive()
    with pytest.raises(OrphanParentError):
        archive.add(TrialNode(trial_id=1, parent_id=99))

    with pytest.raises(OrphanParentError):
        LineageArchive.from_nodes(
            [TrialNode(trial_id=0), TrialNode(trial_id=1, parent_id=404)]
        )


def test_fail_closed_cycles():
    # Direct self-loop rejected at TrialNode creation
    with pytest.raises(LineageCycleError):
        TrialNode(trial_id=1, parent_id=1)

    # 2-node cycle
    with pytest.raises(LineageCycleError):
        LineageArchive.from_nodes(
            [
                TrialNode(trial_id="a", parent_id="b"),
                TrialNode(trial_id="b", parent_id="a"),
            ]
        )

    # 3-node cycle alongside a valid root
    with pytest.raises(LineageCycleError):
        LineageArchive.from_nodes(
            [
                TrialNode(trial_id=0, parent_id=None),
                TrialNode(trial_id=1, parent_id=3),
                TrialNode(trial_id=2, parent_id=1),
                TrialNode(trial_id=3, parent_id=2),
            ]
        )


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"trial_id": None},
        {"trial_id": True},
        {"trial_id": -1},
        {"trial_id": ""},
        {"trial_id": "  bad "},
        {"trial_id": 1, "parent_id": False},
        {"trial_id": 1, "quality": float("nan")},
        {"trial_id": 1, "speed": float("inf")},
        {"trial_id": 1, "cost": True},
        {"trial_id": 1, "config_diff": ["not", "a", "dict"]},
        {"trial_id": 1, "metadata": "not-a-dict"},
    ],
)
def test_fail_closed_corrupt_node_fields(bad_kwargs):
    with pytest.raises(CorruptProvenanceError):
        TrialNode(**bad_kwargs)


def test_fail_closed_from_dict_schema_check():
    with pytest.raises(CorruptProvenanceError):
        TrialNode.from_dict({"trial_id": 1, "schema_version": "unknown.v99"})
    with pytest.raises(CorruptProvenanceError):
        TrialNode.from_dict({})
    with pytest.raises(CorruptProvenanceError):
        TrialNode.from_dict(["not-a-dict"])  # type: ignore[arg-type]


# ── Novelty & archive diversity metrics ──────────────────────────────────────


def test_novel_mutation_lineage_and_archive_tracking():
    archive = LineageArchive.from_nodes(_build_branched_nodes())

    assert archive.is_novel_mutation_in_lineage(0) is True
    assert archive.is_novel_mutation_in_lineage(1) is True
    assert archive.is_novel_mutation_in_lineage(3) is False  # mut_a repeated from parent 1
    assert archive.is_novel_mutation_in_lineage(7) is True  # mut_b is novel in root 6's clade
    assert archive.is_novel_mutation_in_archive(7) is False  # mut_b appeared at trial 2

    lin3 = archive.novel_mutation_lineage(3)
    assert lin3["total_steps"] == 3
    assert lin3["novel_steps"] == 2
    assert lin3["unique_mutations_in_chain"] == 2
    assert lin3["novelty_ratio"] == round(2 / 3, 6)
    assert [s["novel_in_lineage"] for s in lin3["steps"]] == [True, True, False]
    assert [s["consecutively_repeated"] for s in lin3["steps"]] == [False, False, True]

    assert [n.trial_id for n in archive.novel_mutation_trials(scope="lineage")] == [
        0,
        6,
        1,
        2,
        7,
        4,
        5,
    ]
    assert [n.trial_id for n in archive.novel_mutation_trials(scope="archive")] == [
        0,
        6,
        1,
        2,
        4,
        5,
    ]


def test_compute_mutation_signature_deterministic():
    s1 = compute_mutation_signature(
        species="seeder",
        action_type="knob",
        config_diff={"b": 2, "a": 1},
    )
    s2 = compute_mutation_signature(
        species="seeder",
        action_type="knob",
        config_diff={"a": 1, "b": 2},
    )
    s3 = compute_mutation_signature(
        species="seeder",
        action_type="knob",
        config_diff={"a": 1, "b": 3},
    )
    assert s1.startswith("diff:")
    assert s1 == s2
    assert s1 != s3


def test_diversity_metrics_empty_and_balanced_vs_skewed():
    empty = LineageArchive()
    em = empty.diversity_metrics()
    assert em["total_nodes"] == 0
    assert em["archive_digest"] == empty.archive_digest()

    # Balanced 2-root archive (2 nodes per root)
    balanced = LineageArchive.from_nodes(
        [
            TrialNode(trial_id=0, species="s1", mutation_signature="m0"),
            TrialNode(trial_id=1, parent_id=0, species="s1", mutation_signature="m1"),
            TrialNode(trial_id=2, species="s2", mutation_signature="m2"),
            TrialNode(trial_id=3, parent_id=2, species="s2", mutation_signature="m3"),
        ]
    )
    bm = balanced.diversity_metrics()
    assert bm["root_count"] == 2
    assert bm["root_clade_sizes"] == {"0": 2, "2": 2}
    assert math.isclose(bm["root_clade_normalized_entropy"], 1.0, abs_tol=1e-6)
    assert math.isclose(bm["effective_clades_simpson"], 2.0, abs_tol=1e-6)
    assert bm["lineage_novel_mutation_rate"] == 1.0

    # Skewed 2-root archive (4 nodes in root 0, 1 node in root 4)
    skewed = LineageArchive.from_nodes(
        [
            TrialNode(trial_id=0, mutation_signature="m0"),
            TrialNode(trial_id=1, parent_id=0, mutation_signature="m1"),
            TrialNode(trial_id=2, parent_id=1, mutation_signature="m2"),
            TrialNode(trial_id=3, parent_id=2, mutation_signature="m3"),
            TrialNode(trial_id=4, mutation_signature="m4"),
        ]
    )
    sm = skewed.diversity_metrics()
    assert sm["root_clade_normalized_entropy"] < bm["root_clade_normalized_entropy"]
    assert sm["effective_clades_simpson"] < bm["effective_clades_simpson"]
    _check_hygiene(json.dumps(sm))


# ── JSONL persistence & journal row ingestion ────────────────────────────────


def test_jsonl_round_trip_and_atomic_save(tmp_path: Path):
    archive = LineageArchive.from_nodes(_build_branched_nodes())
    out_file = tmp_path / "provenance" / "lineage.jsonl"
    saved_digest = archive.save_jsonl(out_file)

    assert saved_digest == archive.archive_digest()
    assert list(out_file.parent.glob("*.tmp.*")) == []

    reloaded = LineageArchive.load_jsonl(out_file)
    assert reloaded.archive_digest() == saved_digest
    assert reloaded.diversity_metrics() == archive.diversity_metrics()
    assert [n.to_dict() for n in reloaded.nodes()] == [n.to_dict() for n in archive.nodes()]


def test_load_jsonl_fail_closed_on_corrupt_or_cycle(tmp_path: Path):
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(CorruptProvenanceError):
        LineageArchive.load_jsonl(missing)

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(CorruptProvenanceError):
        LineageArchive.load_jsonl(bad_json)

    cycle_file = tmp_path / "cycle.jsonl"
    n1 = TrialNode(trial_id=1, parent_id=2).to_dict()
    n2 = TrialNode(trial_id=2, parent_id=1).to_dict()
    cycle_file.write_text(json.dumps(n1) + "\n" + json.dumps(n2) + "\n", encoding="utf-8")
    with pytest.raises(LineageCycleError):
        LineageArchive.load_jsonl(cycle_file)


def test_journal_row_parent_precedence_and_ap_dgm_prov_fields():
    assert resolve_journal_row_parent({"parent_id": 7, "lineage": {"parent_trial_id": 5}, "parent_trial": 3}) == (
        7,
        "explicit_parent_id",
    )
    assert resolve_journal_row_parent({"lineage": {"parent_trial_id": 5}, "parent_trial": 3}) == (
        5,
        "lineage_parent_trial_id",
    )
    assert resolve_journal_row_parent({"parent_trial": 3}) == (3, "legacy_parent_trial")
    assert resolve_journal_row_parent({}) == (None, "root")

    row = {
        "trial_id": 12,
        "species": "seeder",
        "action_type": "seed_batch",
        "quality": 2.1,
        "speed": 45.0,
        "cost": 0.2,
        "reliability": 1.0,
        "keep_revert_decision": "keep",
        "outcome_status": "ok",
        "timestamp": "2026-12-01T00:00:00Z",
        "config_diff": {"k": 1},
        "run_manifest": {"manifest_sha256": "abc123"},
        "lineage": {
            "rule": "latest_committed_baseline_promotion_same_species",
            "parent_trial_id": 10,
            "selection_menu": {
                "decoding_id": "dec-1234567890abcdef",
                "holdout": {"declared": True, "holdout_id": "h1"},
            },
        },
    }
    node = TrialNode.from_journal_row(row)
    assert node.parent_id == 10
    assert node.parent_source == "lineage_parent_trial_id"
    assert node.decoding_id == "dec-1234567890abcdef"
    assert node.holdout_id == "h1"
    assert node.run_manifest_sha256 == "abc123"
    assert node.effective_mutation_signature().startswith("diff:")


# ── Read-only journal shard audit & CLI --self-test ──────────────────────────


def test_audit_journal_paths_read_only_with_anomalies(tmp_path: Path):
    shard0 = tmp_path / "autopilot_journal.jsonl"
    shard1 = tmp_path / "autopilot_journal_1.jsonl"
    shard0_content = "\n".join(
        [
            json.dumps({"trial_id": 0, "species": "seeder", "action_type": "seed_batch", "quality": 1.0}),
            json.dumps({"type": "baseline_promotion", "source_trial_id": 0, "timestamp": "2026-12-01T00:00:00Z"}),
            json.dumps({"trial_id": 1, "parent_trial": 0, "species": "seeder", "action_type": "seed_batch", "quality": 1.1}),
        ]
    ) + "\n"
    shard1_content = "\n".join(
        [
            json.dumps({"trial_id": 2, "parent_trial": 999, "species": "seeder", "action_type": "seed_batch"}),
            json.dumps({"type": "supersession", "target_trial_ids": [1]}),
        ]
    ) + "\n"
    shard0.write_text(shard0_content, encoding="utf-8")
    shard1.write_text(shard1_content, encoding="utf-8")

    discovered = discover_journal_paths(shard0)
    assert discovered == [shard0, shard1]

    report = audit_journal_paths(discovered)
    assert report["schema_version"] == SCHEMA_VERSION
    assert report["read_only"] is True
    assert report["total_trial_rows"] == 3
    assert report["ledger_event_counts"] == {"baseline_promotion": 1, "supersession": 1}
    assert report["strict_dag_valid"] is False
    assert report["anomalies"]["orphan_parent_count"] == 1
    assert report["clean_subgraph_metrics"]["total_nodes"] == 3

    # Verify read-only: files untouched
    assert shard0.read_text(encoding="utf-8") == shard0_content
    assert shard1.read_text(encoding="utf-8") == shard1_content
    _check_hygiene(json.dumps(report))


def test_audit_journal_paths_quarantines_cycles_and_cli(tmp_path: Path):
    shard = tmp_path / "custom_journal.jsonl"
    content = "\n".join(
        [
            json.dumps({"trial_id": 10, "parent_id": 11, "species": "seeder"}),
            json.dumps({"trial_id": 11, "parent_id": 10, "species": "seeder"}),
        ]
    ) + "\n"
    shard.write_text(content, encoding="utf-8")

    script = REPO_ROOT / "scripts" / "autopilot" / "dgm_provenance.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--audit-journal", str(shard)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["strict_dag_valid"] is False
    assert report["anomalies"]["cycle_detected"] is True
    assert report["clean_subgraph_metrics"]["total_nodes"] == 2
    assert shard.read_text(encoding="utf-8") == content
    _check_hygiene(proc.stdout)


def test_cli_self_test_emits_hygiene_clean_json(capsys):
    rc = cli_main(["--self-test"])
    assert rc == 0
    captured = capsys.readouterr().out
    payload = json.loads(captured)
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["mode"] == "self_test"
    assert payload["passed"] is True
    assert payload["order_invariant_digest"] is True
    assert payload["jsonl_roundtrip_digest_match"] is True
    assert all(payload["fail_closed_rejections"].values())
    _check_hygiene(captured)


def test_cli_subprocess_self_test():
    script = REPO_ROOT / "scripts" / "autopilot" / "dgm_provenance.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--self-test"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["passed"] is True
    _check_hygiene(proc.stdout)
