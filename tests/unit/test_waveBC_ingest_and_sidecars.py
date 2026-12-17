from pathlib import Path

import pytest
import yaml

from src.config import models


@pytest.fixture(scope="module")
def manifest():
    path = Path(__file__).resolve().parents[2] / "orchestration" / "launch_manifest.yaml"
    return yaml.safe_load(path.read_text())


def test_ingest_port_and_fallbacks(manifest):
    assert manifest["port_map"]["ingest_long_context"] == 8070
    assert models._LEGACY_SERVER_URL_FALLBACKS["ingest_long_context"] == "http://localhost:8070"
    assert models._FALLBACK_RUNTIME_SELECTED_ROLE_ALIASES["ingest_long_context"] == "frontdoor"


@pytest.mark.parametrize("name", ["routing_decider_domain", "routing_decider_priority"])
def test_decider_slots_and_context(manifest, name):
    service = next(item for item in manifest["aux_services"] if item["name"] == name)
    argv = service["argv"]
    assert argv[argv.index("-np") + 1] == "4"
    assert argv[argv.index("-c") + 1] == "16384"
