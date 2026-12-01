"""LOOP-81 / A6-04: CI triggers, exclusion list, and test-command agreement."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _workflows():
    return sorted((ROOT / ".github/workflows").glob("*.yml"))


def test_ci_triggers_pr_and_dispatch_only():
    wfs = _workflows()
    assert wfs
    for wf in wfs:
        on = yaml.safe_load(wf.read_text())
        on = on.get("on", on.get(True))
        assert "push" not in on
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    trig = ci.get("on", ci.get(True))
    assert set(trig) == {"pull_request", "workflow_dispatch"}


def test_exclusions_have_reason_and_exist():
    data = yaml.safe_load((ROOT / "tests/ci_host_only_exclusions.yaml").read_text())
    paths = [e["path"] for e in data["exclusions"]]
    assert len(paths) == len(set(paths))
    for e in data["exclusions"]:
        assert e["reason"].strip()
        assert (ROOT / e["path"]).exists()


def test_make_just_contributing_agree():
    mk = (ROOT / "Makefile").read_text()
    assert "-m pytest tests -q" in mk
    assert "make test" in (ROOT / "Justfile").read_text()
    assert "make test" in (ROOT / "CONTRIBUTING.md").read_text()
