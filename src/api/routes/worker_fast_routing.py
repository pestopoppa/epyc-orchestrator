"""Wave CL: fail-open routing of mechanical summarization to the fast worker (:8102)."""

from __future__ import annotations

import logging
import threading
import time
import urllib.request
from typing import Any

log = logging.getLogger(__name__)

FAST_ROLE = "worker_fast"
_cache: dict[str, tuple[float, bool]] = {}
_lock = threading.Lock()


def reset_worker_fast_health_cache() -> None:
    with _lock:
        _cache.clear()


def mark_worker_fast_unhealthy(url: str | None = None) -> None:
    """Negatively cache worker_fast as unhealthy for the TTL window."""
    base = (url or _default_url()).rstrip("/")
    with _lock:
        _cache[base] = (time.monotonic(), False)


def _default_url() -> str:
    try:
        from src.config import get_config

        return str(get_config().server_urls.worker_fast)
    except Exception:  # noqa: BLE001
        return "http://localhost:8102"


def is_worker_fast_healthy(
    url: str | None = None, *, ttl_s: float = 15.0, timeout_s: float = 0.25
) -> bool:
    base = (url or _default_url()).rstrip("/")
    now = time.monotonic()
    with _lock:
        hit = _cache.get(base)
        if hit is not None and now - hit[0] < ttl_s:
            return hit[1]
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=timeout_s) as resp:  # noqa: S310
            ok = getattr(resp, "status", 200) == 200
    except Exception:  # noqa: BLE001
        ok = False
    with _lock:
        _cache[base] = (time.monotonic(), ok)
    return ok


def resolve_fast_worker_role(fallback_role: str = "worker_summarize") -> str:
    try:
        from src.features import features

        if features().worker_fast_routing and is_worker_fast_healthy():
            return FAST_ROLE
    except Exception:  # noqa: BLE001
        pass
    return fallback_role


def is_fast_worker_error_response(text: object) -> bool:
    return isinstance(text, str) and text.lstrip().startswith("[ERROR:")


def llm_call_with_fast_worker_fallback(
    primitives: Any, prompt: str, *, fallback_role: str = "worker_summarize", **kwargs: Any
) -> Any:
    role = resolve_fast_worker_role(fallback_role)
    if role == FAST_ROLE:
        try:
            result = primitives.llm_call(prompt, role=role, **kwargs)
            if not is_fast_worker_error_response(result):
                return result
            log.info("worker_fast returned error response; falling back to %s", fallback_role)
        except Exception as exc:  # noqa: BLE001
            log.info("worker_fast call failed; falling back to %s: %s", fallback_role, exc)
        mark_worker_fast_unhealthy()
    return primitives.llm_call(prompt, role=fallback_role, **kwargs)
