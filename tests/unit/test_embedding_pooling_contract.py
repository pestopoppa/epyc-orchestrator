"""Pin the :8090 embedder pooling in model_registry.yaml to the stack launch config.

The live :8090 server runs embeddinggemma-2-BF16.gguf with ``--pooling mean``
(launch_manifest.yaml ``embedding.pool_recipe.pooling``). The registry's
``runtime_defaults.repl_memory.embedding.pooling`` once said ``cls`` (stale),
which MEM-UCE-GEMMA caught. This test fails if either side drifts again.
"""

from __future__ import annotations

from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REGISTRY = _REPO_ROOT / "orchestration" / "model_registry.yaml"
_MANIFEST = _REPO_ROOT / "orchestration" / "launch_manifest.yaml"
_EMBEDDER_URL = "http://127.0.0.1:8090"


def _load(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_registry_embedder_pooling_is_mean() -> None:
    registry = _load(_REGISTRY)
    embedding = registry["runtime_defaults"]["repl_memory"]["embedding"]
    assert embedding["server_url"] == _EMBEDDER_URL
    assert embedding["pooling"] == "mean", (
        "embeddinggemma-2 on :8090 is launched with --pooling mean; "
        f"registry says {embedding['pooling']!r}"
    )


def test_registry_embedder_pooling_matches_launch_manifest() -> None:
    registry = _load(_REGISTRY)
    manifest = _load(_MANIFEST)
    registry_pooling = registry["runtime_defaults"]["repl_memory"]["embedding"]["pooling"]
    launch_pooling = manifest["embedding"]["pool_recipe"]["pooling"]
    assert launch_pooling == "mean"
    assert registry_pooling == launch_pooling
