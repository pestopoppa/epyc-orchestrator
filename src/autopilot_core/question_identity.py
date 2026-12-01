"""Canonical EvalTower question-identity helpers (QID-2).

This module is the single source of truth for ``stable_question_qid`` across
``eval_tower.py``, ``core_v2_select.py``, and ``eval_task_coverage_report.py``
so duplicate copies cannot drift and silently unpair qid namespaces.

ID-Mutability Contract (QID-2)
------------------------------
EvalTower tracks two distinct identifier families, NEITHER of which is globally
immutable across every upstream change:

1. **Content-hashed stable qid** (``stable_question_qid(suite, prompt_text)`` ->
   ``sha1(f"{suite}\\x00{prompt_text}")[:16]``):
   - Stable across dataset index renumbering when the prompt text is unchanged.
   - **Mutable under prompt edits**: any wording, formatting, or whitespace edit
     produces a new 16-hex digest and orphans longitudinal joins across journal
     shards unless both namespaces are bridged explicitly.
   - Vision rows (carrying ``image_path``) MUST additionally bind image bytes
     (see ``eval_tower._question_result_qid``) because OCR/VQA suites reuse the
     same textual instruction across distinct images.

2. **Source/positional dataset id** (e.g. ``gsm8k_00042``):
   - Stable across harmless prompt-template adjustments only if the upstream
     dataset revision is pinned.
   - **Mutable under upstream revision renumbering**: a HuggingFace dataset
     revision shift can silently reassign positional indices to different items.

Because both identifier surfaces have distinct mutability hazards, cross-run
paired comparisons MUST pair on matched ``dataset_sha256`` + ``test_profile``
provenance, and recency/exclusion joins MUST compare across the full
``_question_identity_set`` union rather than assuming one namespace is immutable.
"""

from __future__ import annotations

import hashlib

__all__ = ["stable_question_qid", "_stable_question_qid"]


def stable_question_qid(suite: str, prompt_text: str) -> str:
    """Return the canonical 16-hex SHA-1 identity for ``(suite, prompt_text)``.

    Warning (QID-2 id-mutability): editing ``prompt_text`` or renaming ``suite``
    changes the returned qid; callers needing longitudinal continuity across
    prompt revisions must carry source ids alongside content hashes.
    """
    payload = f"{suite}\x00{prompt_text}".encode("utf-8", errors="replace")
    return hashlib.sha1(payload).hexdigest()[:16]


# Backwards-compatible alias for scripts that historically used the private name.
_stable_question_qid = stable_question_qid
