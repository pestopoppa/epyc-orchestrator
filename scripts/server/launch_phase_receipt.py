"""HSF-1: launch-phase receipt measuring swap cost C per (model, GPU).

One JSONL line per production GPU llama-server launch. Pure launcher-side
bookkeeping: nothing here touches a running server or the inference path, and
a write failure never fails the launch.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "epyc.orchestrator.gpu_launch_receipt.v1"
ENV_PATH = "ORCHESTRATOR_GPU_LAUNCH_RECEIPT_PATH"
DEFAULT_RELATIVE_PATH = "logs/gpu_launch_receipts.jsonl"
_EXTRA_FLAGS = (
    "-md", "--model-draft", "-ngld", "--draft-max", "--draft-min", "-ctk", "--cache-type-k",
    "-ctv", "--cache-type-v", "-fa", "--flash-attn", "-ngl", "--n-gpu-layers", "-c", "--ctx-size",
    "-np", "--parallel", "-sm", "--split-mode", "--spec-type",
)


def receipt_path() -> Path:
    override = os.environ.get(ENV_PATH)
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / DEFAULT_RELATIVE_PATH


def _extra_flags(argv: list[str]) -> dict[str, str | bool]:
    out: dict[str, str | bool] = {}
    for i, tok in enumerate(argv):
        if tok in _EXTRA_FLAGS:
            nxt = argv[i + 1] if i + 1 < len(argv) else None
            out[tok] = nxt if nxt is not None and not nxt.startswith("-") else True
    return out


def _file_stat(model_path: str) -> dict[str, Any]:
    """Size+mtime only: hashing a multi-GB GGUF would add to the swap cost."""
    try:
        st = os.stat(model_path)
        return {"model_size_bytes": st.st_size, "model_mtime": st.st_mtime}
    except OSError:
        return {"model_size_bytes": None, "model_mtime": None}


def build_receipt(
    *,
    role: str,
    model_path: str,
    port: int,
    argv: list[str],
    pid: int | None,
    t_spawn_monotonic: float,
    t_ready_monotonic: float,
    ready_ok: bool,
    failure_reason: str | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    env = os.environ if env is None else env
    return {
        "schema_version": SCHEMA_VERSION,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "role": role,
        "model_path": model_path,
        **_file_stat(model_path),
        "gpu_device": env.get("HIP_VISIBLE_DEVICES") or env.get("ROCR_VISIBLE_DEVICES"),
        "port": port,
        "binary_path": argv[0] if argv else None,
        "t_spawn_monotonic": t_spawn_monotonic,
        "t_ready_monotonic": t_ready_monotonic,
        "swap_cost_c_s": round(t_ready_monotonic - t_spawn_monotonic, 6),
        "ready_ok": bool(ready_ok),
        "failure_reason": None if ready_ok else (failure_reason or "unknown"),
        "pid": pid,
        "extra_flags": _extra_flags(argv),
    }


def write_receipt(receipt: dict[str, Any], path: Path | None = None) -> bool:
    """Append one line with a single O_APPEND write (atomic for small lines). Never raises."""
    try:
        target = path or receipt_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        line = (json.dumps(receipt, sort_keys=True, default=str) + "\n").encode()
        fd = os.open(target, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
        return True
    except Exception as exc:  # noqa: BLE001 - launch must never fail on telemetry
        logger.warning("HSF-1 launch receipt write failed: %s", exc)
        return False


def record_gpu_launch(
    *,
    role: str,
    model_path: str,
    port: int,
    argv: list[str],
    pid: int | None,
    t_spawn_monotonic: float,
    ready_ok: bool,
    failure_reason: str | None = None,
    env: dict[str, str] | None = None,
) -> bool:
    try:
        rec = build_receipt(
            role=role, model_path=model_path, port=port, argv=argv, pid=pid,
            t_spawn_monotonic=t_spawn_monotonic, t_ready_monotonic=time.monotonic(),
            ready_ok=ready_ok, failure_reason=failure_reason, env=env,
        )
        return write_receipt(rec)
    except Exception as exc:  # noqa: BLE001
        logger.warning("HSF-1 launch receipt build failed: %s", exc)
        return False
