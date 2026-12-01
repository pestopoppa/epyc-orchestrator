"""Blocking I/O offloading and test-runner hooks for graph turns (A2-14, A2-15)."""

from __future__ import annotations

import asyncio
import os
from typing import Any, Callable


def use_inline_calls_in_tests() -> bool:
    """True when running under pytest unless explicitly forced off."""
    return bool(os.environ.get("PYTEST_CURRENT_TEST"))


async def run_blocking(deps: Any, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run a synchronous function off the event loop via ``deps.run_blocking`` or ``asyncio.to_thread``."""
    runner = getattr(deps, "run_blocking", None)
    if runner is not None:
        return await runner(fn, *args, **kwargs)
    return await asyncio.to_thread(fn, *args, **kwargs)


def gather_turn_inputs(
    ctx: Any,
    role: Any,
    *,
    auto_gather_fn: Callable[[Any, Any], str],
    extract_candidates_fn: Callable[[Any], Any],
    check_anti_pattern_fn: Callable[[Any], str | None],
    build_corpus_fn: Callable[..., str] | None,
) -> tuple[str, str, str]:
    """Collect synchronous pre-prompt I/O in one worker-thread hop (A2-15).

    Returns:
        (gathered_context, anti_pattern_warning, corpus_ctx)
    """
    state = ctx.state
    gathered = auto_gather_fn(ctx, extract_candidates_fn(state))
    warning = check_anti_pattern_fn(ctx) or ""
    corpus_ctx = ""
    if (
        build_corpus_fn is not None
        and not state.escalation_prompt
        and state.turns == 1
    ):
        corpus_ctx = build_corpus_fn(
            role=str(role),
            task_description=state.prompt,
            task_id=state.task_id or None,
        )
    return gathered, warning, corpus_ctx
