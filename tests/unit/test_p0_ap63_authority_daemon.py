"""AP-63 defaults for an authority daemon launched from a clean environment."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.feature_waves import PRODUCTION_FEATURE_WAVE_OVERRIDES


@pytest.mark.parametrize("override", [None, "0"])
def test_authority_daemon_exports_explicit_parent_id(tmp_path, override):
    env_key = "AUTOPILOT_EXPLICIT_PARENT_ID"
    env = {
        "PATH": os.defpath,
        "HIP_VISIBLE_DEVICES": "-1",
        "AUTOPILOT_REPO_READINESS_DIR": str(tmp_path),
    }
    if override is not None:
        env[env_key] = override
    repo = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "scripts/autopilot/start_authority_daemon.py", "--dry-run"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )

    payload = json.loads(result.stdout)
    assert payload["pid"] is None
    assert PRODUCTION_FEATURE_WAVE_OVERRIDES["autopilot_explicit_parent_id"] is True
    assert payload["env"][env_key] == ("1" if override is None else override)
