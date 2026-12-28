"""Tests for the isolated supplementary evaluation manifest."""

import pytest
import yaml

from scripts.benchmark.supplementary_pool import active_suites, load_supplementary_pool


def test_manifest_loads():
    manifest = load_supplementary_pool()
    assert manifest["isolates_from_e7_core"] is True
    assert [suite["id"] for suite in manifest["suites"]] == [
        "livecodebench_hard",
        "bigcodebench_hard",
        "swebench_oracle",
    ]
    deferred = manifest["suites"][2]
    assert deferred["name"] == "SWE-oracle"
    assert deferred["status"] == "deferred_docker_images_absent"
    assert deferred["blocker"] == "per-instance SWE-bench Docker images absent locally"


def test_active_suites():
    suites = active_suites()
    assert [suite["name"] for suite in suites] == ["LCB-hard", "BCB-hard"]
    assert {suite["era_boundary"] for suite in suites} == {"v14.1@3c53936fc"}


@pytest.mark.parametrize(
    "flag",
    [
        {},
        {"isolates_from_e7_core": False},
        {"isolates_from_e7_core": "true"},
        {"isolates_from_e7_core": 1},
    ],
)
def test_isolation_fails_closed(tmp_path, flag):
    manifest = load_supplementary_pool()
    del manifest["isolates_from_e7_core"]
    manifest.update(flag)
    path = tmp_path / "pool.yaml"
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="isolates_from_e7_core must be true"):
        active_suites(path)


@pytest.mark.parametrize("field", ["name", "id", "sources", "status", "era_boundary"])
def test_active_suite_requires_metadata(tmp_path, field):
    manifest = load_supplementary_pool()
    del manifest["suites"][0][field]
    path = tmp_path / "pool.yaml"
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        load_supplementary_pool(path)
