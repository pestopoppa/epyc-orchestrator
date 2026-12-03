"""Prompt-assembly seam for SEC-PEER-NOTE-SANDWICH-AND-CANARY-1.

Thin helper that inserts shared-context blocks (peer notes, handoffs, progress
shards, strategy hints) into a reader role's prompt via the prohibition
sandwich. Default OFF: behaves as a plain join unless enabled.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.security.peer_note_sandwich import (
    RoleProhibitions,
    SharedBlock,
    sandwich_shared_blocks,
)


def guard_prompt_with_shared_blocks(
    base_prompt: str,
    blocks: Sequence[SharedBlock],
    rules: RoleProhibitions,
    *,
    task: str = "",
    enabled: bool | None = None,
    mode: str = "flag",
) -> str:
    """Compose ``base_prompt`` + guarded shared blocks + ``task`` (empty parts skipped)."""
    shared = sandwich_shared_blocks(blocks, rules, enabled=enabled, mode=mode)
    return "\n\n".join(p for p in (base_prompt, shared, task) if p)


__all__ = ["guard_prompt_with_shared_blocks"]
