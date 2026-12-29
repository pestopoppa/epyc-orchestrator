"""Best-effort KV compaction for the Qwen3.8 specialist."""

import logging
import os
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)
_TIMEOUT = 2.0


def is_specialist_url(base_url: str) -> bool:
    try:
        return urlsplit(base_url).port == 8083
    except (TypeError, ValueError, AttributeError):
        return False


def _enabled(base_url: str) -> bool:
    return (
        is_specialist_url(base_url)
        and "8083"
        in map(str.strip, os.getenv("ORCHESTRATOR_GATESIGHT_ALLOWED_PORTS", "8083").split(","))
        and os.getenv("ORCHESTRATOR_GATESIGHT_KV_COMPACT", "0") == "1"
    )


def maybe_compact_slot(base_url, slot_id, n_tokens, n_ctx=None, client=None) -> dict:
    """Compact once usage reaches the token floor or 75% of known slot capacity."""
    if not _enabled(base_url):
        return {"status": "skipped", "reason": "disabled_or_disallowed"}
    try:
        threshold = int(os.getenv("ORCHESTRATOR_GATESIGHT_COMPACT_MIN_TOKENS", "32768"))
        if threshold <= 0:
            raise ValueError("compaction token threshold must be positive")
        if type(n_ctx) is int and n_ctx > 0:
            threshold = min(threshold, (3 * n_ctx + 3) // 4)
        if type(n_tokens) is not int or n_tokens < threshold:
            return {"status": "skipped", "reason": "below_threshold"}
        if type(slot_id) is not int or slot_id < 0:
            return {"status": "skipped", "reason": "invalid_slot"}
        keep_ratio = float(os.getenv("ORCHESTRATOR_GATESIGHT_COMPACT_KEEP_RATIO", "0.5"))
        if not 0 < keep_ratio <= 1:
            raise ValueError("compaction keep ratio must be in (0, 1]")
        post = httpx.post if client is None else client.post
        response = post(
            f"{base_url.rstrip('/')}/slots/{slot_id}?action=compact",
            json={"selector": "gatesight", "keep_ratio": keep_ratio},
            timeout=_TIMEOUT,
        )
        response.raise_for_status()
        return {"status": "compacted", "status_code": response.status_code}
    except httpx.HTTPStatusError as exc:
        logger.warning("GateSight compaction failed for slot %s: %s", slot_id, exc)
        return {"status": "error", "status_code": exc.response.status_code}
    except Exception as exc:
        logger.warning("GateSight compaction failed for slot %s: %s", slot_id, exc)
        return {"status": "error", "reason": type(exc).__name__}


def compact_before_request(base_url: str, slot_id: int | None, client: httpx.Client) -> None:
    """Inspect an idle pinned slot, or the sole slot on a single-slot server."""
    if not _enabled(base_url):
        return
    try:
        response = client.get("/slots", timeout=_TIMEOUT)
        response.raise_for_status()
        slots = response.json()
        if not isinstance(slots, list):
            return
        pinned = type(slot_id) is int and slot_id >= 0
        for slot in slots:
            if not isinstance(slot, dict) or slot.get("is_processing") is not False:
                continue
            if (pinned and slot.get("id") == slot_id) or (not pinned and len(slots) == 1):
                maybe_compact_slot(
                    base_url,
                    slot.get("id"),
                    slot.get("n_prompt_tokens", slot.get("n_past")),
                    slot.get("n_ctx"),
                    client,
                )
                return
    except Exception as exc:
        logger.warning("GateSight slot lookup failed: %s", exc)
