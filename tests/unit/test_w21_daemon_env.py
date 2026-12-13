from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "autopilot" / "start_authority_daemon.py"
spec = importlib.util.spec_from_file_location("start_authority_daemon_w21", SCRIPT)
assert spec is not None and spec.loader is not None
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in launcher.W21_ENV_KEYS:
        monkeypatch.delenv(k, raising=False)


def test_unset_means_inactive_and_nothing_guessed():
    env = launcher.authority_env({})
    assert launcher.w21_active(env) == {}
    assert not any(k in env for k in launcher.W21_ENV_KEYS)


def test_passthrough_from_environment():
    base = {
        "AUTOPILOT_SELECTION_MODE": "lexicographic",
        "AUTOPILOT_SPEED_PHYSICAL_CEILING_TPS": "123.4",
        "AUTOPILOT_SELECTOR_HOLDOUT_ID": "h1",
        "AUTOPILOT_SELECTOR_HOLDOUT_DECLARED_AT": "2026-12-13T00:00:00Z",
        "AUTOPILOT_SELECTOR_MENU_CAPTURE": "1",
    }
    env = launcher.apply_w21_overrides(launcher.authority_env(base), None)
    for k, v in base.items():
        assert env[k] == v


def test_cli_override_and_unknown_key():
    env = launcher.apply_w21_overrides({}, ["AUTOPILOT_PLANNER_NUMERIC_TELL=1"])
    assert env["AUTOPILOT_PLANNER_NUMERIC_TELL"] == "1"
    with pytest.raises(ValueError):
        launcher.apply_w21_overrides({}, ["AUTOPILOT_SEQ_VERDICT=1"])


def test_holdout_requires_declared_at():
    with pytest.raises(ValueError, match="DECLARED_AT"):
        launcher.validate_w21_env({"AUTOPILOT_SELECTOR_HOLDOUT_ID": "h1"})


@pytest.mark.parametrize("bad", ["abc", "0", "-5", "nan", "inf"])
def test_bad_ceiling_fails_closed(bad):
    with pytest.raises(ValueError, match="CEILING"):
        launcher.validate_w21_env({"AUTOPILOT_SPEED_PHYSICAL_CEILING_TPS": bad})


def test_bad_selection_mode_fails_closed():
    with pytest.raises(ValueError, match="SELECTION_MODE"):
        launcher.validate_w21_env({"AUTOPILOT_SELECTION_MODE": "weighted"})


def test_dry_run_shows_active_and_unset(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("AUTOPILOT_SELECTION_MODE", "lexicographic")
    assert launcher.main(["--dry-run", "--log-dir", str(tmp_path)]) == 0
    w21 = json.loads(capsys.readouterr().out)["w21"]
    assert w21["active"] == {"AUTOPILOT_SELECTION_MODE": "lexicographic"}
    assert "AUTOPILOT_SPEED_PHYSICAL_CEILING_TPS" in w21["unset"]


def test_main_refuses_bad_ceiling(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("AUTOPILOT_SPEED_PHYSICAL_CEILING_TPS", "-1")
    assert launcher.main(["--dry-run", "--log-dir", str(tmp_path)]) == 2
    assert "W-21 env refused" in capsys.readouterr().err
