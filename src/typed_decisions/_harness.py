"""Shared helpers for the offline typed-decision study harnesses (A3-13).

``measure``, ``bench``, ``judge_redundancy`` and ``tool_args_pilot`` used to carry
duplicated copies of these (and two of them imported private ``measure._*``
helpers). They live here once, publicly. Each study keeps thin private aliases
for its own exception class and for test monkeypatch seams.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = [
    "last_inference_meta",
    "live_primitives",
    "load_provenance",
    "now_iso",
    "require_primitives",
    "write_receipt",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def require_primitives(
    primitives: Any, study: str, error_cls: type[Exception] = RuntimeError
) -> None:
    """Fail loudly when the caller has no live primitives to measure."""
    if primitives is None or not callable(getattr(primitives, "llm_call", None)):
        got = "None" if primitives is None else type(primitives).__name__
        raise error_cls(
            f"{study} study requires a live primitives object exposing llm_call(...); "
            f"got {got}. Measurement harnesses never fabricate numbers."
        )


def write_receipt(
    receipt: dict[str, Any],
    *,
    receipt_path: str | Path | None,
    artifacts_dir: str | Path | None,
) -> Path:
    if receipt_path is not None:
        path = Path(receipt_path)
    else:
        base = (
            Path(artifacts_dir)
            if artifacts_dir is not None
            else Path(tempfile.gettempdir()) / "typed_decisions"
        )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = base / f"{receipt['study']}-{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt["receipt_path"] = str(path)
    path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def last_inference_meta(primitives: Any) -> dict[str, Any] | None:
    """Per-call-safe read of the last inference meta (TD-21.33).

    Callers read this immediately after their own ``run_typed_decisions*`` call on
    the same primitives object, with no thread/task boundary crossed. Runtime
    ``isinstance`` (not a ``TYPE_CHECKING`` import) so hand-rolled test doubles that
    predate ``get_last_inference_meta`` keep their exact behavior.
    """
    from src.llm_primitives import LLMPrimitives

    meta = (
        primitives.get_last_inference_meta()
        if isinstance(primitives, LLMPrimitives)
        else getattr(primitives, "_last_inference_meta", None)
    )
    if not isinstance(meta, Mapping):
        return None
    return {str(key): value for key, value in meta.items()}


def live_primitives(
    error_cls: type[Exception] = RuntimeError,
    server_url_overrides: Mapping[str, str] | None = None,
) -> Any:
    """Build live ``LLMPrimitives`` for --live runs; import stays lazy/offline.

    ``server_url_overrides`` (role -> base URL) points roles at a side instance
    (e.g. a champion-kernel sidecar) without editing config; other roles keep
    their configured URL.
    """
    from src.config import get_config
    from src.llm_primitives import LLMPrimitives

    config = get_config()
    server_urls = dict(config.server_urls.as_dict())
    server_urls.update(server_url_overrides or {})
    primitives = LLMPrimitives(
        mock_mode=False,
        server_urls=server_urls,
        num_slots=config.server.num_slots,
    )
    if not getattr(primitives, "_backends", None):
        raise error_cls(
            "no LLM backends available for the configured server URLs; start the stack first"
        )
    return primitives


def load_provenance(path: str | Path | None) -> dict[str, Any] | None:
    """Load a ``--provenance-file`` JSON object (embedded verbatim in receipts)."""
    if path is None:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"provenance file {path} must contain a JSON object")
    return dict(payload)
