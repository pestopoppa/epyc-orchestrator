"""Shared KB-RAG retrieval test helpers (tiny corpus + recording-encoder build/query)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.retrieval import kb_rag


def _tiny_corpus(tmp_path: Path) -> tuple[kb_rag.CorpusConfig, Path]:
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "a.md").write_text("# Doc A\n\nFirst doc, mentions cats.\n")
    (root / "b.md").write_text("# Doc B\n\n## S\n\nSecond doc, dogs and birds.\n")
    cfg = kb_rag.CorpusConfig(
        roots=[str(root)], include_globs=["*.md"], exclude_patterns=[]
    )
    return cfg, tmp_path / "idx"


def _recording_encoder():
    """A fake encode() that records the role of every call."""
    seen: list[str] = []

    def fake_encode(text, max_tokens, *, role):
        seen.append(role)
        arr = np.zeros((3, 4), dtype=np.float32)
        arr[0, 0] = (len(text) % 7) * 0.1 + 0.01
        arr[1, 1] = 0.5
        arr[2, 2] = 0.7
        return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)

    return seen, fake_encode


def _build(cfg, index_dir, **kw):
    seen, fake_encode = _recording_encoder()
    with patch.object(kb_rag.colbert_encoder, "is_available", return_value=True), \
         patch.object(kb_rag.colbert_encoder, "ensure_loaded", return_value=True), \
         patch.object(kb_rag.colbert_encoder, "encode", side_effect=fake_encode):
        result = kb_rag.build_index(cfg, index_dir=index_dir, **kw)
    return result, seen


def _query(index_dir, text="cats"):
    seen, fake_encode = _recording_encoder()
    with patch.object(kb_rag.colbert_encoder, "ensure_loaded", return_value=True), \
         patch.object(kb_rag.colbert_encoder, "encode", side_effect=fake_encode):
        rows = kb_rag.query(text, top_k=3, index_dir=index_dir)
    return rows, seen
