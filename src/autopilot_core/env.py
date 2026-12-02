"""Shared, validated environment-variable readers for AutoPilot core."""

from __future__ import annotations

import logging
import math
import os

_default_log = logging.getLogger("autopilot.env")
_warned: set[tuple[str, str]] = set()


def _warn_once(
    name: str, raw: str, default: object, logger: logging.Logger | None
) -> None:
    key = (name, raw)
    if key in _warned:
        return
    _warned.add(key)
    (logger or _default_log).warning("Invalid %s=%r; using default %s", name, raw, default)


def env_float(
    name: str,
    default: float,
    *,
    minimum: float | None = None,
    logger: logging.Logger | None = None,
) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        val = default
    else:
        try:
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError(raw)
        except (TypeError, ValueError):
            _warn_once(name, raw, default, logger)
            val = default
    return max(minimum, val) if minimum is not None else val


def env_int(
    name: str,
    default: int,
    *,
    minimum: int | None = None,
    logger: logging.Logger | None = None,
) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        val = default
    else:
        try:
            val = int(raw.strip())
        except (TypeError, ValueError):
            _warn_once(name, raw, default, logger)
            val = default
    return max(minimum, val) if minimum is not None else val
