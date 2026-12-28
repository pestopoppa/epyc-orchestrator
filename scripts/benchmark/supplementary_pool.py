"""Read supplementary evaluation metadata independently of the frozen E7 pool."""

from pathlib import Path
from typing import Any

import yaml

from src.config import get_config

_ACTIVE = "active_supplementary"
_DEFERRED = "deferred_docker_images_absent"


def validate_supplementary_pool(manifest: object) -> None:
    """Raise ValueError if the manifest violates the supplementary pool schema."""
    if not isinstance(manifest, dict) or manifest.get("isolates_from_e7_core") is not True:
        raise ValueError("isolates_from_e7_core must be true")

    version = manifest.get("schema_version")
    if type(version) is not int or version != 1:
        raise ValueError("schema_version must be 1")

    suites = manifest.get("suites")
    if not isinstance(suites, list) or not suites:
        raise ValueError("suites must be a non-empty list")

    names: set[str] = set()
    ids: set[str] = set()
    for index, suite in enumerate(suites):
        if not isinstance(suite, dict):
            raise ValueError(f"suites[{index}] must be a mapping")

        status = suite.get("status")
        if status not in (_ACTIVE, _DEFERRED):
            raise ValueError(f"suites[{index}] has an invalid status")

        detail = "era_boundary" if status == _ACTIVE else "blocker"
        for field in ("name", "id", detail):
            value = suite.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"suites[{index}].{field} must be a non-empty string")

        sources = suite.get("sources")
        if (
            not isinstance(sources, list)
            or not sources
            or any(not isinstance(source, str) or not source.strip() for source in sources)
        ):
            raise ValueError(f"suites[{index}].sources must be a non-empty list of strings")

        if suite["name"] in names or suite["id"] in ids:
            raise ValueError(f"suites[{index}] has a duplicate name or id")
        names.add(suite["name"])
        ids.add(suite["id"])


def load_supplementary_pool(path: Path | None = None) -> dict[str, Any]:
    """Load and validate the metadata manifest without resolving suite sources."""
    if path is None:
        path = get_config().paths.project_root / "orchestration" / "supplementary_eval_pool.yaml"
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    validate_supplementary_pool(manifest)
    return manifest


def active_suites(path: Path | None = None) -> list[dict[str, Any]]:
    """Return active suite metadata in manifest order."""
    return [
        suite for suite in load_supplementary_pool(path)["suites"] if suite["status"] == _ACTIVE
    ]
