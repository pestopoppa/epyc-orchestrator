"""Document-aware REPL extension for LightOnOCR pipeline.

This module extends the base REPLEnvironment with document-specific
functions for accessing sections, figures, and structured content
from preprocessed documents.

Usage:
    from src.repl_document import DocumentREPLEnvironment

    # Create with preprocessed document
    repl = DocumentREPLEnvironment.from_document_result(
        document_result,
        config=REPLConfig(),
    )

    # Use document functions
    output, _ = repl.execute("print(sections())")
    output, _ = repl.execute("print(section(1))")
    output, _ = repl.execute("print(figures())")
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from src.models.document import DocumentPreprocessResult, FigureRef, Section
from src.repl_environment import REPLEnvironment, REPLConfig
from src.repl_environment import context_search as cs

log = logging.getLogger(__name__)

#: Added to the BM25 score of a section containing the query verbatim.
_PHRASE_BOOST = 2.0


@dataclass
class DocumentContext:
    """Document context for REPL access."""

    sections: list[Section]
    figures: list[FigureRef]
    total_pages: int
    failed_pages: list[int]
    original_path: str

    @classmethod
    def from_document_result(cls, result: DocumentPreprocessResult) -> DocumentContext:
        """Create from a DocumentPreprocessResult."""
        return cls(
            sections=result.sections,
            figures=result.figures,
            total_pages=result.total_pages,
            failed_pages=result.failed_pages,
            original_path=result.original_path,
        )


class DocumentREPLEnvironment(REPLEnvironment):
    """REPL environment extended with document access functions.

    Provides these additional functions:
    - section(n): Get text from section n (1-indexed)
    - sections(): List all section titles
    - figures(section=None): List figures, optionally filtered by section
    - figure_image(figure_id): Get base64 image of a figure
    - page_range(n): Get page range for section n
    - search_sections(query): Search sections by content. Substring match by
      default; mode="hybrid" opts into BM25 + dense retrieval fused with RRF
    """

    def __init__(
        self,
        context: str,
        document_context: DocumentContext,
        artifacts: dict[str, Any] | None = None,
        config: REPLConfig | None = None,
        llm_primitives: Any | None = None,
        tool_registry: Any | None = None,
        script_registry: Any | None = None,
        role: str | None = None,
        use_hybrid_search: bool = False,
        **kwargs,
    ):
        """Initialize the document REPL environment.

        Args:
            context: The full text context (from document_result.to_searchable_text()).
            document_context: Structured document context with sections and figures.
            artifacts: Optional pre-existing artifacts.
            config: Optional REPL configuration.
            llm_primitives: Optional LLMPrimitives for llm_call/llm_batch.
            tool_registry: Optional ToolRegistry for TOOL() invocations.
            script_registry: Optional ScriptRegistry for SCRIPT() invocations.
            role: Role name for permission checking.
            use_hybrid_search: Make search_sections() hybrid by default.
            **kwargs: Additional arguments passed to parent.
        """
        super().__init__(
            context=context,
            artifacts=artifacts,
            config=config,
            llm_primitives=llm_primitives,
            tool_registry=tool_registry,
            script_registry=script_registry,
            role=role,
            **kwargs,
        )
        self.document_context = document_context
        self.use_hybrid_search = use_hybrid_search
        self._section_index: cs.ContextSearchIndex | None = None

        # Add document functions to globals
        self._add_document_functions()

    def _add_document_functions(self) -> None:
        """Add document-specific functions to the REPL globals."""
        self._globals["section"] = self._section
        self._globals["sections"] = self._sections
        self._globals["figures"] = self._figures
        self._globals["figure_image"] = self._figure_image
        self._globals["page_range"] = self._page_range
        self._globals["search_sections"] = self._search_sections
        self._globals["document_info"] = self._document_info

    def _section(self, n: int) -> str:
        """Get text from specific section (1-indexed).

        Args:
            n: Section number (1-indexed).

        Returns:
            Section text with title, or error message if not found.
        """
        self._exploration_calls += 1

        if n < 1 or n > len(self.document_context.sections):
            return f"Section {n} not found. Available: 1-{len(self.document_context.sections)}"

        s = self.document_context.sections[n - 1]
        result = f"{'#' * s.level} {s.title}\n\n{s.content}"

        self._exploration_log.add_event("section", {"n": n}, result)
        return result

    def _sections(self) -> list[str]:
        """List all section titles.

        Returns:
            List of formatted section titles with numbers.
        """
        self._exploration_calls += 1

        result = []
        for i, s in enumerate(self.document_context.sections):
            prefix = "  " * (s.level - 1)
            result.append(f"{i + 1}. {prefix}{s.title} (pp. {s.page_start}-{s.page_end})")

        self._exploration_log.add_event("sections", {}, result)
        return result

    def _figures(self, section: int | None = None) -> list[dict[str, Any]]:
        """List figures, optionally filtered by section.

        Args:
            section: Optional section number to filter by (1-indexed).

        Returns:
            List of figure info dicts.
        """
        self._exploration_calls += 1

        figures = self.document_context.figures

        if section is not None:
            if section < 1 or section > len(self.document_context.sections):
                return []
            section_id = self.document_context.sections[section - 1].id
            figures = [f for f in figures if f.section_id == section_id]

        result = [
            {
                "id": f.id,
                "page": f.page,
                "section": f.section_id,
                "description": f.description or "(no description)",
            }
            for f in figures
        ]

        self._exploration_log.add_event("figures", {"section": section}, result)
        return result

    def _figure_image(self, figure_id: str) -> str | None:
        """Get base64 image of a specific figure.

        Args:
            figure_id: Figure identifier (e.g., "p1_fig0").

        Returns:
            Base64 encoded image string, or None if not found.
        """
        self._exploration_calls += 1

        for f in self.document_context.figures:
            if f.id == figure_id:
                self._exploration_log.add_event(
                    "figure_image",
                    {"figure_id": figure_id},
                    f.image_base64 or "(no image)",
                )
                return f.image_base64

        self._exploration_log.add_event("figure_image", {"figure_id": figure_id}, None)
        return None

    def _page_range(self, n: int) -> tuple[int, int] | None:
        """Get page range for section n.

        Args:
            n: Section number (1-indexed).

        Returns:
            Tuple of (start_page, end_page), or None if section not found.
        """
        if n < 1 or n > len(self.document_context.sections):
            return None

        s = self.document_context.sections[n - 1]
        return s.page_range

    def _search_sections(
        self,
        query: str,
        *,
        mode: str | None = None,
        top_k: int | None = None,
        retriever: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Search sections by content.

        Args:
            query: Search query string.
            mode: "substring" (literal match) or "hybrid". None means hybrid if
                a retriever is given or use_hybrid_search is set, else substring.
            top_k: Maximum results. None means all for substring and
                SEARCH_DEFAULT_K for hybrid.
            retriever: Dense side of hybrid search: either a DenseEmbedder
                (``model_id`` and ``embed``) or a callable
                ``(query, section_texts) -> one score (or None) per section``.
                Without it, the pooled embedder is used only if the
                repl_embedding_pool flag is on.

        Returns:
            List of dicts with section, title, matches and pages. Hybrid results
            add score (RRF) and search_mode ("hybrid", "lexical" or
            "lexical_fallback:<reason>").
        """
        if mode not in (None, "substring", "hybrid"):
            raise ValueError(f"mode must be 'substring' or 'hybrid', got {mode!r}")
        self._exploration_calls += 1

        if mode is None:
            hybrid = self.use_hybrid_search or retriever is not None
        else:
            hybrid = mode == "hybrid"

        event: dict[str, Any] = {"query": query}
        if hybrid:
            limit = cs.SEARCH_DEFAULT_K if top_k is None else max(0, top_k)
            results, event["search_mode"] = self._hybrid_matches(query, limit, retriever)
        else:
            results = self._substring_matches(query)
            if top_k is not None:
                results = results[: max(0, top_k)]

        self._exploration_log.add_event("search_sections", event, results)
        return results

    def _section_row(self, i: int, query_lower: str) -> dict[str, Any]:
        s = self.document_context.sections[i]
        return {
            "section": i + 1,
            "title": s.title,
            "matches": s.title.lower().count(query_lower) + s.content.lower().count(query_lower),
            "pages": f"{s.page_start}-{s.page_end}",
        }

    def _substring_matches(self, query: str) -> list[dict[str, Any]]:
        query_lower = query.lower()
        results = [
            self._section_row(i, query_lower)
            for i, s in enumerate(self.document_context.sections)
            if query_lower in s.title.lower() or query_lower in s.content.lower()
        ]
        # Sort by match count
        results.sort(key=lambda x: x["matches"], reverse=True)
        return results

    def _hybrid_matches(
        self, query: str, limit: int, retriever: Any | None
    ) -> tuple[list[dict[str, Any]], str]:
        """RRF of the lexical and (when available) dense section rankings."""
        from src.trace.navigation import rrf_fuse

        sections = self.document_context.sections
        phrase = query.strip().lower()[: cs.QUERY_MAX_CHARS]
        if not phrase or not sections:
            return [], cs.MODE_LEXICAL
        texts = [f"{s.title}\n{s.content}" for s in sections]

        scores = dict(cs.BM25Index(texts).scores(phrase))
        for i in range(len(sections)):
            count = self._section_row(i, phrase)["matches"]
            if count:
                scores[i] = scores.get(i, 0.0) + _PHRASE_BOOST + math.log(count)
        ranked = [self._ranking(scores, "lexical")]

        try:
            dense, reason = self._dense_scores(phrase, texts, retriever)
            if reason is None:
                ranked.append(self._ranking(dense, "dense"))
        except Exception as exc:  # noqa: BLE001 -- dense failure degrades to lexical
            log.warning("search_sections: dense retrieval failed", exc_info=True)
            reason = type(exc).__name__
        search_mode = cs.mode_for(reason)

        results = []
        for hit in rrf_fuse(ranked, key="id", k=cs.RRF_K, limit=limit):
            row = self._section_row(hit["id"], phrase)
            row["score"] = hit["_rrf_score"]
            row["search_mode"] = search_mode
            results.append(row)
        return results, search_mode

    @staticmethod
    def _ranking(scores: dict[int, float], source: str) -> list[dict[str, Any]]:
        order = sorted(scores, key=lambda i: (-scores[i], i))
        return [{"id": i, "_rank_source": source} for i in order]

    def _dense_scores(
        self, query: str, texts: list[str], retriever: Any | None
    ) -> tuple[dict[int, float], str | None]:
        """Per-section dense scores, or the reason there are none ("disabled" = off)."""
        if retriever is not None and not hasattr(retriever, "embed"):
            raw = retriever(query, list(texts))
            if raw is None:
                return {}, "unavailable"
            if len(raw) != len(texts):
                return {}, "shape_mismatch"
            scores = {
                i: float(v) for i, v in enumerate(raw) if v is not None and math.isfinite(v)
            }
            return scores, None if scores else "unavailable"

        embedder = retriever if retriever is not None else cs.pool_dense_embedder()
        if embedder is None:
            return {}, "disabled"
        if self._section_index is None:
            # Chunked, so long sections are embedded whole rather than truncated.
            self._section_index = cs.ContextSearchIndex(
                [SimpleNamespace(name=str(i), text=t) for i, t in enumerate(texts)]
            )
        index = self._section_index
        reason = index.ensure_dense(embedder)
        if reason is not None:
            return {}, reason
        q = embedder.embed(
            [cs.dense_query_input(index.model_id, query)],
            timeout_s=cs.QUERY_TIMEOUT_S,
            admission_wait_s=cs.QUERY_ADMISSION_WAIT_S,
        )
        if q.vectors is None or len(q.vectors) != 1:
            return {}, "query_" + (q.reason or "failed")
        if q.model_id != index.model_id:
            return {}, "model_mismatch"
        scores: dict[int, float] = {}
        # A section scores as its best chunk.
        for chunk, vector in zip(index.chunks, index.vectors):
            sim = float(sum(a * b for a, b in zip(vector, q.vectors[0], strict=True)))
            i = int(chunk.section)
            if math.isfinite(sim) and sim > scores.get(i, -math.inf):
                scores[i] = sim
        return scores, None if scores else "unavailable"

    def _document_info(self) -> dict[str, Any]:
        """Get document metadata.

        Returns:
            Dictionary with document info.
        """
        return {
            "path": self.document_context.original_path,
            "total_pages": self.document_context.total_pages,
            "failed_pages": self.document_context.failed_pages,
            "sections": len(self.document_context.sections),
            "figures": len(self.document_context.figures),
        }

    def get_state(self) -> str:
        """Get a summary of current REPL state for the Root LM.

        Returns:
            String describing available variables and artifacts.
        """
        state_lines = [
            f"context: str ({len(self.context)} chars)",
            f"artifacts: {list(self.artifacts.keys()) if self.artifacts else '{}'}",
            "",
            "Document Functions:",
            f"  sections(): {len(self.document_context.sections)} sections available",
            f"  section(n): Get section n content (1-{len(self.document_context.sections)})",
            f"  figures(): {len(self.document_context.figures)} figures available",
            "  figure_image(id): Get figure base64 image",
            "  search_sections(query): Search section content",
            "  document_info(): Get document metadata",
        ]

        # Show artifact previews
        for key, value in self.artifacts.items():
            preview = str(value)[:100]
            if len(str(value)) > 100:
                preview += "..."
            state_lines.append(f"  artifacts['{key}']: {preview}")

        return "\n".join(state_lines)

    @classmethod
    def from_document_result(
        cls,
        document_result: DocumentPreprocessResult,
        config: REPLConfig | None = None,
        **kwargs,
    ) -> DocumentREPLEnvironment:
        """Create a DocumentREPLEnvironment from a preprocessing result.

        Args:
            document_result: The document preprocessing result.
            config: Optional REPL configuration.
            **kwargs: Additional arguments for REPLEnvironment.

        Returns:
            DocumentREPLEnvironment with document context.
        """
        return cls(
            context=document_result.to_searchable_text(),
            document_context=DocumentContext.from_document_result(document_result),
            config=config,
            **kwargs,
        )


def create_document_repl(
    document_result: DocumentPreprocessResult,
    config: REPLConfig | None = None,
    **kwargs,
) -> DocumentREPLEnvironment:
    """Create a document REPL environment from preprocessing result.

    This is a convenience factory function.

    Args:
        document_result: The document preprocessing result.
        config: Optional REPL configuration.
        **kwargs: Additional arguments for REPLEnvironment.

    Returns:
        DocumentREPLEnvironment with document context.
    """
    return DocumentREPLEnvironment.from_document_result(
        document_result,
        config=config,
        **kwargs,
    )
