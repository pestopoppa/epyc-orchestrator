"""Shared aggregation-pipeline test helpers (extracted from test_aggregation_pipeline.py)."""

from __future__ import annotations

from src.aggregation import facts_typed as ft
from src.aggregation.store import CorpusStore
from src.models.document import DocumentPreprocessResult, Section

CID = "c"
DESCS = {s: f"desc of {s} FY2022" for s in ft.SLOTS}


def _two_chunk_store():
    long_a = "\n".join(f"filler line {i} about nothing in particular" for i in range(40))
    secs = [Section(id="s1", title="Income", level=1, content="Total revenues 100 90\nNet income 10 9\n" + long_a,
                    page_start=1, page_end=1),
            Section(id="s2", title="Balance", level=1, content="Total assets 27,165 27,241\n" + long_a, page_start=2, page_end=2)]
    st = CorpusStore()
    st.ingest(DocumentPreprocessResult(original_path="/x/d.pdf", sections=secs, figures=[], total_pages=2, tables=[]),
              corpus_id=CID, doc_id="D", entity="E")
    return st
