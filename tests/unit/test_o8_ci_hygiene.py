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


def _pyproject():
    import tomllib

    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def test_gates_lint_autopilot_scripts():
    """B1-M3: make/just gates must run ruff over scripts/autopilot."""
    import re

    mk = (ROOT / "Makefile").read_text()
    assert re.search(r"^GATES_DEPS := .*\bpylint-scripts\b", mk, re.M)
    assert "ruff check scripts/autopilot" in mk
    jf = (ROOT / "Justfile").read_text()
    assert re.search(r"^gates:.*\bpylint-scripts\b", jf, re.M)
    assert "ruff check scripts/autopilot" in jf


def test_coverage_measures_autopilot_with_branches():
    """B5-10."""
    run = _pyproject()["tool"]["coverage"]["run"]
    assert {"scripts/autopilot", "scripts/analysis"} <= set(run["source"])
    assert run["branch"] is True


def test_pytest_pythonpath_set():
    """B5-17: one pythonpath setting instead of per-file sys.path inserts."""
    ini = _pyproject()["tool"]["pytest"]["ini_options"]
    assert {".", "scripts/autopilot"} <= set(ini["pythonpath"])


def test_pytest_config_strict_and_timeout():
    """A6-13: strict markers, timeout, registered markers, single dev group."""
    ini = _pyproject()["tool"]["pytest"]["ini_options"]
    assert "--strict-markers" in ini["addopts"]
    assert "-v" not in ini["addopts"].split()
    assert ini["timeout"] > 0
    names = {m.split(":")[0] for m in ini["markers"]}
    assert {"slow", "host_paths", "requires_server", "real_kv_slot_io"} <= names
    groups = _pyproject()["dependency-groups"]["dev"]
    assert any(d.startswith("pytest>=") for d in groups)
    assert any(d.startswith("pytest-timeout") for d in groups)


def test_requires_server_skip_is_centralized_in_conftest():
    """A6-13: requires_server is skipped centrally, not via per-class fixtures."""
    import importlib.util
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("_o8_tests_conftest", ROOT / "tests/conftest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _Item:
        def __init__(self):
            self.keywords = {"requires_server": True}
            self.markers = []

        def add_marker(self, marker):
            self.markers.append(marker)

        def iter_markers(self, name=None):
            return iter(())

    def _run(run_server):
        config = SimpleNamespace(
            option=SimpleNamespace(numprocesses=None),
            getoption=lambda opt, *a, **k: run_server if opt == "--run-server" else True,
        )
        item = _Item()
        mod.pytest_collection_modifyitems(config, [item])
        return item

    skipped = _run(False)
    assert any(m.name == "skip" and "--run-server" in m.kwargs["reason"] for m in skipped.markers)
    assert _run(True).markers == []

    for name in ("test_cache_hits.py", "test_cache_integration.py"):
        text = (ROOT / "tests/integration" / name).read_text()
        assert "requires_server" in text
        assert 'getoption("--run-server")' not in text
        assert "def skip_without_server" not in text
