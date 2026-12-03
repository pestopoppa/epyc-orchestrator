"""Reject ``%llguidance`` grammars when the serving stack is opted out of llguidance.

``production-consolidated-v11`` (``32a68f07a``) is built with ``-DLLAMA_LLGUIDANCE=ON``
and flips ``ORCHESTRATOR_GRAMMAR_LLGUIDANCE`` default ON (V11-122-PROMOTE-FLAG). On a
``v10`` rollback (where ``llama-server`` aborts on ``%llguidance``), setting
``ORCHESTRATOR_GRAMMAR_LLGUIDANCE=0`` re-arms :func:`reject_unsafe_grammar`.
"""

from __future__ import annotations

from fastapi import HTTPException

from src.backends.llg_grammar import llguidance_routing_enabled

LLGUIDANCE_PREFIX = "%llguidance"
LLGUIDANCE_REJECTED_DETAIL = "llguidance grammars are not supported by this server build"


def reject_unsafe_grammar(grammar: str | None) -> None:
    """Raise HTTP 400 when *grammar* would abort a non-llguidance llama-server.

    Allowed whenever ``ORCHESTRATOR_GRAMMAR_LLGUIDANCE`` is enabled (default ON on
    ``v11+``). When disabled (e.g. ``v10`` rollback with ``=0``), mirrors the server's
    own test (``compare(0, 11, "%llguidance")``) after stripping leading whitespace.
    """
    if llguidance_routing_enabled():
        return
    if isinstance(grammar, str) and grammar.lstrip().startswith(LLGUIDANCE_PREFIX):
        raise HTTPException(status_code=400, detail=LLGUIDANCE_REJECTED_DETAIL)
