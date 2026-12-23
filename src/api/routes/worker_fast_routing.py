"""Wave CL: fail-open routing of mechanical summarization to the fast worker (:8102)."""

from __future__ import annotations

import logging
import threading
import time
import urllib.request
from typing import Any

from src.solo_isolation import get_strict_solo_role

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
    if get_strict_solo_role() is not None:
        return fallback_role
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
    if solo_role := get_strict_solo_role():
        return primitives.llm_call(prompt, role=solo_role, **kwargs)
    role = resolve_fast_worker_role(fallback_role)
    if role == FAST_ROLE:
        try:
            result = primitives.llm_call(prompt, role=role, **kwargs)
            if not is_fast_worker_error_response(result):
                return result
            log.info("worker_fast returned error response; falling back to %s", fallback_role)
        except TypeError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.info("worker_fast call failed; falling back to %s: %s", fallback_role, exc)
        mark_worker_fast_unhealthy()
    return primitives.llm_call(prompt, role=fallback_role, **kwargs)


# ---------------------------------------------------------------------------
# Wave CM: co-processor primitives (all fail-open)
# ---------------------------------------------------------------------------


def is_fast_worker_feature_ready(feature_name: str = "worker_fast_routing") -> bool:
    if get_strict_solo_role() is not None:
        return False
    try:
        from src.features import features

        return bool(getattr(features(), feature_name, False)) and bool(is_worker_fast_healthy())
    except Exception:  # noqa: BLE001
        return False


def _any_error(items: Any) -> bool:
    return any(is_fast_worker_error_response(x) for x in items)


def llm_batch_with_fast_worker_fallback(
    primitives: Any,
    prompts: list[str],
    *,
    fallback_role: str = "worker_general",
    feature_name: str = "worker_fast_repl_batch",
    **kwargs: Any,
) -> list[str]:
    if solo_role := get_strict_solo_role():
        return primitives.llm_batch(prompts, role=solo_role, **kwargs)
    if is_fast_worker_feature_ready(feature_name):
        try:
            out = primitives.llm_batch(prompts, role=FAST_ROLE, **kwargs)
            if len(out) == len(prompts) and not _any_error(out):
                return out
            log.info("worker_fast batch bad result; falling back to %s", fallback_role)
        except Exception as exc:  # noqa: BLE001
            log.info("worker_fast batch failed; falling back to %s: %s", fallback_role, exc)
        mark_worker_fast_unhealthy()
    return primitives.llm_batch(prompts, role=fallback_role, **kwargs)


def rerank_chunks_with_fast_worker(
    primitives: Any,
    query: str,
    chunks: list[str],
    *,
    top_k: int = 6,
    feature_name: str = "worker_fast_repl_batch",
) -> list[str]:
    if not chunks or not is_fast_worker_feature_ready(feature_name):
        return chunks[:top_k]
    prompts = [
        "Is the passage relevant to answering the query? Reply with only YES or NO.\n\n"
        f"Query: {query}\n\nPassage:\n{c}\n\nAnswer (YES or NO):"
        for c in chunks
    ]
    try:
        out = primitives.llm_batch(prompts, role=FAST_ROLE, n_tokens=16)
        if len(out) != len(chunks) or _any_error(out):
            mark_worker_fast_unhealthy()
            return chunks[:top_k]
        kept = [c for c, o in zip(chunks, out) if str(o).strip().upper().startswith("YES")]
    except Exception as exc:  # noqa: BLE001
        log.info("worker_fast rerank failed: %s", exc)
        mark_worker_fast_unhealthy()
        return chunks[:top_k]
    return kept[:top_k] if kept else chunks[:top_k]


def best_of_k_mechanical(
    primitives: Any,
    prompt: str,
    *,
    k: int = 4,
    validator: Any = None,
    fallback_role: str = "frontdoor",
    n_tokens: int = 256,
    feature_name: str = "worker_fast_routing",
) -> str:
    if is_fast_worker_feature_ready(feature_name):
        try:
            outs = primitives.llm_batch([prompt] * k, role=FAST_ROLE, n_tokens=n_tokens)
            if len(outs) == k and not _any_error(outs):
                if validator is None or all(validator(o) for o in outs):
                    if len({str(o).strip() for o in outs}) == 1:
                        return outs[0]
            else:
                mark_worker_fast_unhealthy()
        except Exception as exc:  # noqa: BLE001
            log.info("worker_fast best-of-k failed: %s", exc)
            mark_worker_fast_unhealthy()
    return primitives.llm_call(prompt, role=fallback_role, n_tokens=n_tokens)


def _fast_call(primitives: Any, prompt: str, max_tokens: int) -> str | None:
    try:
        out = primitives.llm_call(prompt, role=FAST_ROLE, n_tokens=max_tokens)
    except Exception as exc:  # noqa: BLE001
        log.info("worker_fast call failed: %s", exc)
        mark_worker_fast_unhealthy()
        return None
    if not isinstance(out, str) or is_fast_worker_error_response(out):
        mark_worker_fast_unhealthy()
        return None
    out = out.strip()
    return out or None


def compress_case_brief_for_escalation(
    primitives: Any,
    question: str,
    failed_answer: str,
    *,
    from_role: str = "coder_escalation",
    min_chars: int = 1200,
    max_tokens: int = 256,
) -> str | None:
    if len(failed_answer) < min_chars or not is_fast_worker_feature_ready(
        "worker_fast_escalation_brief"
    ):
        return None
    prompt = (
        f"Distill a tight case brief of a failed attempt by role '{from_role}'. "
        "Output three short sections: tried, failure_or_doubt, preserved_facts "
        "(exact values, names, paths to keep).\n\n"
        f"Question:\n{question[:4000]}\n\nFailed attempt:\n{failed_answer[:6000]}\n\nBrief:"
    )
    return _fast_call(primitives, prompt, max_tokens)


def rescue_truncated_format(
    primitives: Any,
    question: str,
    raw_output: str,
    *,
    min_chars: int = 400,
    max_tokens: int = 1024,
) -> str | None:
    if not min_chars <= len(raw_output) <= 12000 or not is_fast_worker_feature_ready(
        "worker_fast_format_rescue"
    ):
        return None
    prompt = (
        "Extract the final answer (or JSON / code) verbatim from the raw output below. "
        "Do NOT add new reasoning or content. Output only the extracted answer.\n\n"
        f"Question:\n{question[:2000]}\n\nRaw output:\n{raw_output}\n\nExtracted answer:"
    )
    result = _fast_call(primitives, prompt, max_tokens)
    getter = getattr(primitives, "get_last_inference_meta", None)
    meta = getter() if callable(getter) else getattr(primitives, "_last_inference_meta", None)
    if isinstance(meta, dict) and meta.get("completion_reason") == "length":
        return None
    return result


def semantic_compress_tool_output(
    primitives: Any,
    text: str,
    command: str = "",
    *,
    min_chars: int = 3000,
    max_tokens: int = 320,
) -> str | None:
    if len(text) < min_chars or not is_fast_worker_feature_ready("worker_fast_tool_compress"):
        return None
    prompt = (
        f"Compress this tool output (command: {command or 'unknown'}) in under {max_tokens} "
        "tokens. Preserve EXACTLY all error lines, file paths, line numbers, exit codes and "
        "SHAs. Drop redundancy.\n\n" + text[:16000] + "\n\nCompressed:"
    )
    out = _fast_call(primitives, prompt, max_tokens)
    return out if out and len(out) < len(text) else None
