"""HTTP client for LightOnOCR document processing server.

This module provides an async client for the LightOnOCR-2 server running
on port 9001. It handles:
- Single image OCR
- Multi-page PDF processing
- Partial success handling (continue on page failures)
- Async job submission for large documents
"""

from __future__ import annotations

import asyncio
import base64
import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from src.models.document import (
    BoundingBox,
    DocumentProcessRequest,
    OCRResult,
    PageOCRResult,
    ProcessingStatus,
)

if TYPE_CHECKING:
    from PIL import Image

logger = logging.getLogger(__name__)


def _get_config():
    """Resolve config lazily (A3-20): nothing is read at import time."""
    from src.config import get_config

    return get_config()


def __getattr__(name: str):
    """Module-level config-backed constants, resolved on access (not import)."""
    if name == "DEFAULT_OCR_URL":
        return _get_config().server_urls.ocr_server
    if name == "SINGLE_PAGE_TIMEOUT":
        return _get_config().timeouts.ocr_single_page
    if name == "PDF_TIMEOUT":
        return _get_config().timeouts.ocr_pdf
    if name == "HEALTH_CHECK_TIMEOUT":
        return _get_config().timeouts.health_check
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")



def _use_local_structured_pdf_extractor() -> bool:
    """Return whether local ODL structured PDF extraction is explicitly enabled."""
    import os

    return (
        os.environ.get("PDF_EXTRACTOR", "pdftotext").lower() == "opendataloader"
        and os.environ.get("ORCHESTRATOR_ODL_STRUCTURED", "0") == "1"
    )


def _use_routed_pdf_extractor() -> bool:
    """ORCHESTRATOR_PDF_ROUTE_LIGHTON=1: send PDFs through pdf_router's validated route.

    needs_ocr -> LightOnOCR (:9003), else LiteParse — the rule that passed the
    PIP-04 held-out test. Off (default): the document_formalizer sidecar as before.
    """
    from src.services.pdf_router import PDFRouter

    return PDFRouter._route_lighton_enabled()


def _extract_local_structured_pdf(path: Path, *, extract_figures: bool) -> object:
    """Run the explicit local ODL structured path without OCR fallback."""
    from src.services.pdf_router import PDFRouter

    router = PDFRouter()
    return router.extract_opendataloader_structured(
        path,
        extract_figures=extract_figures,
    )


def _ocr_result_from_pdf_extraction(result: object) -> OCRResult:
    """Adapt PDF extraction output into the OCRResult shape used downstream."""
    figures = list(getattr(result, "figures", []) or [])
    max_figure_page = max((int(getattr(figure.bbox, "page", 1) or 1) for figure in figures), default=1)
    structured = getattr(result, "structured_data", None)
    # Per-page text from the ODL element tree. Without it every page's text
    # lands on page 1 and the page count falls back to PyMuPDF, which is not
    # installed in the orchestrator venv: one flat page per document.
    page_texts: dict[int, str] = dict(
        getattr(structured, "page_texts", None) or getattr(result, "page_texts", None) or {}
    )
    page_count = max(
        int(getattr(result, "page_count", 0) or 0),
        int(getattr(structured, "page_count", 0) or 0),
        max(page_texts, default=1),
        max_figure_page,
        1,
    )
    bboxes_by_page: dict[int, list[BoundingBox]] = {page: [] for page in range(1, page_count + 1)}

    for figure in figures:
        bbox = figure.bbox
        page = max(int(getattr(bbox, "page", 1) or 1), 1)
        bboxes_by_page.setdefault(page, []).append(
            BoundingBox(
                id=int(getattr(figure, "index", len(bboxes_by_page.get(page, [])) + 1)),
                x1=round(float(getattr(bbox, "x0", 0.0)) * 1000),
                y1=round(float(getattr(bbox, "y0", 0.0)) * 1000),
                x2=round(float(getattr(bbox, "x1", 0.0)) * 1000),
                y2=round(float(getattr(bbox, "y1", 0.0)) * 1000),
                normalized=True,
                page=page,
            )
        )

    pages = [
        PageOCRResult(
            page=page,
            text=(
                page_texts.get(page, "")
                if page_texts
                else (getattr(result, "text", "") if page == 1 else "")
            ),
            bboxes=bboxes_by_page.get(page, []),
        )
        for page in range(1, page_count + 1)
    ]

    elapsed_sec = float(getattr(result, "latency_ms", 0.0) or 0.0) / 1000.0
    return OCRResult(
        pages=pages,
        total_pages=page_count,
        elapsed_sec=elapsed_sec,
        pages_per_sec=(page_count / elapsed_sec) if elapsed_sec > 0 else 0.0,
        structured_data=getattr(result, "structured_data", None),
        extraction_method=getattr(result, "method", None),
    )


class OCRServerError(Exception):
    """Error from the OCR server."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class OCRServerUnavailable(OCRServerError):
    """OCR server is not available."""

    pass


class DocumentFormalizerClient:
    """Async HTTP client for LightOnOCR-2 document processing.

    Usage:
        client = DocumentFormalizerClient()

        # Check server health
        if await client.health_check():
            # Process a PDF
            result = await client.ocr_pdf("/path/to/doc.pdf")
            print(result.full_text)
    """

    def __init__(self, base_url: str | None = None):
        """Initialize the client.

        Args:
            base_url: Base URL of the LightOnOCR server (default: http://localhost:9001)
        """
        if base_url is None:
            base_url = _get_config().server_urls.ocr_server
        self.base_url = base_url.rstrip("/")
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(_get_config().timeouts.ocr_pdf, connect=10.0),
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> DocumentFormalizerClient:
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.close()

    async def health_check(self) -> bool:
        """Check if the OCR server is healthy.

        Returns:
            True if server is healthy, False otherwise.
        """
        try:
            client = await self._get_client()
            response = await client.get("/health", timeout=_get_config().timeouts.health_check)
            return response.status_code == 200
        except (httpx.RequestError, httpx.TimeoutException):
            return False

    async def ocr_image(
        self,
        image: Image.Image | bytes | str,
        output_format: str = "bbox",
        timeout: float | None = None,
    ) -> PageOCRResult:
        """OCR a single image.

        Args:
            image: PIL Image, bytes, or base64 string.
            output_format: Output format ("text", "bbox", or "json").
            timeout: Request timeout in seconds (default: config timeouts.ocr_single_page).

        Returns:
            PageOCRResult with text and bounding boxes.

        Raises:
            OCRServerError: If the server returns an error.
            OCRServerUnavailable: If the server is not available.
        """
        # Convert image to base64 if needed
        if isinstance(image, str):
            # Already base64
            image_b64 = image
        elif isinstance(image, bytes):
            image_b64 = base64.b64encode(image).decode("utf-8")
        else:
            # PIL Image
            import io

            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            image_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        try:
            client = await self._get_client()
            response = await client.post(
                "/v1/document/ocr",
                data={"image": image_b64, "output_format": output_format},
                timeout=_get_config().timeouts.ocr_single_page if timeout is None else timeout,
            )

            if response.status_code != 200:
                raise OCRServerError(
                    f"OCR failed: {response.text}",
                    status_code=response.status_code,
                )

            data = response.json()
            return PageOCRResult.from_dict(data)

        except httpx.ConnectError as e:
            raise OCRServerUnavailable(f"OCR server not available: {e}") from e
        except httpx.TimeoutException as e:
            raise OCRServerError(f"OCR request timed out: {e}") from e

    async def ocr_pdf(
        self,
        path: str | Path,
        output_format: str = "bbox",
        max_pages: int = 100,
    ) -> OCRResult:
        """OCR an entire PDF document.

        Args:
            path: Path to the PDF file.
            output_format: Output format ("text", "bbox", or "json").
            max_pages: Maximum pages to process.

        Returns:
            OCRResult with all pages.

        Raises:
            OCRServerError: If the server returns an error.
            OCRServerUnavailable: If the server is not available.
            FileNotFoundError: If the PDF file doesn't exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        try:
            client = await self._get_client()

            with open(path, "rb") as f:
                response = await client.post(
                    "/v1/document/pdf",
                    files={"file": (path.name, f, "application/pdf")},
                    data={"output_format": output_format, "max_pages": str(max_pages)},
                    timeout=_get_config().timeouts.ocr_pdf,
                )

            if response.status_code != 200:
                raise OCRServerError(
                    f"PDF OCR failed: {response.text}",
                    status_code=response.status_code,
                )

            data = response.json()
            return OCRResult.from_dict(data)

        except httpx.ConnectError as e:
            raise OCRServerUnavailable(f"OCR server not available: {e}") from e
        except httpx.TimeoutException as e:
            raise OCRServerError(f"PDF OCR timed out: {e}") from e

    async def ocr_pdf_with_partial_success(
        self,
        path: str | Path,
        output_format: str = "bbox",
        max_pages: int = 100,
        page_timeout: float = 120.0,
        max_concurrent: int = 8,
    ) -> OCRResult:
        """OCR a PDF with partial success handling.

        Unlike ocr_pdf(), this method processes pages individually and
        continues even if some pages fail. Failed pages are recorded
        in the result.

        Pages are processed in parallel (up to max_concurrent) for speed.

        Args:
            path: Path to the PDF file.
            output_format: Output format ("text", "bbox", or "json").
            max_pages: Maximum pages to process.
            page_timeout: Timeout per page in seconds.
            max_concurrent: Maximum concurrent page requests (default: 8).

        Returns:
            OCRResult with successful pages and failed_pages list.
        """
        import time

        import pypdfium2 as pdfium

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        pdf = pdfium.PdfDocument(path)
        total_start = time.time()
        # Each page is rendered (200 DPI) under the semaphore, so at most
        # max_concurrent bitmaps are alive at once.
        semaphore = asyncio.Semaphore(max_concurrent)

        async def process_page(page_num: int) -> tuple[int, PageOCRResult | Exception]:
            async with semaphore:
                try:
                    page = pdf[page_num - 1]
                    try:
                        image = page.render(scale=200 / 72).to_pil()
                    finally:
                        page.close()
                    result = await self.ocr_image(image, output_format, timeout=page_timeout)
                    result.page = page_num
                    return (page_num, result)
                except Exception as e:
                    logger.warning(f"Failed to process page {page_num}: {e}")
                    return (page_num, e)

        try:
            num_pages = min(len(pdf), max_pages)
            results = await asyncio.gather(*(process_page(n) for n in range(1, num_pages + 1)))
        finally:
            pdf.close()

        # Separate successes and failures, maintaining page order
        pages: list[PageOCRResult] = []
        failed_pages: list[dict] = []

        for page_num, result in sorted(results, key=lambda x: x[0]):
            if isinstance(result, Exception):
                failed_pages.append(
                    {
                        "page": page_num,
                        "error": str(result),
                        "timestamp": time.time(),
                    }
                )
            else:
                pages.append(result)

        total_elapsed = time.time() - total_start
        pages_per_sec = len(pages) / total_elapsed if total_elapsed > 0 else 0

        status = ProcessingStatus.COMPLETED
        if failed_pages:
            if pages:
                status = ProcessingStatus.PARTIAL
            else:
                status = ProcessingStatus.FAILED

        return OCRResult(
            pages=pages,
            total_pages=num_pages,
            elapsed_sec=total_elapsed,
            pages_per_sec=pages_per_sec,
            failed_pages=failed_pages,
            status=status,
        )


# Singleton instance
_client: DocumentFormalizerClient | None = None
_client_lock = threading.Lock()


def get_document_client() -> DocumentFormalizerClient:
    """Get the singleton document client instance (thread-safe)."""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = DocumentFormalizerClient()
    return _client


async def process_document(request: DocumentProcessRequest) -> OCRResult:
    """Process a document with the given request parameters.

    This is a convenience function that handles:
    - File path vs base64 input
    - Sync vs async processing based on page count
    - Partial success handling

    Args:
        request: Document processing request.

    Returns:
        OCRResult with processed pages.
    """
    if request.file_path is None and request.file_base64 is None:
        raise ValueError("Either file_path or file_base64 must be provided")

    if request.file_path:
        path = Path(request.file_path)
        ext = path.suffix.lower()

        if ext == ".pdf":
            if _use_local_structured_pdf_extractor():
                result = _extract_local_structured_pdf(
                    path,
                    extract_figures=request.extract_figures,
                )
                return _ocr_result_from_pdf_extraction(result)

            if _use_routed_pdf_extractor():
                from src.services.pdf_router import PDFRouter

                router = PDFRouter()
                router.max_pages = request.max_pages
                result = await router.extract(path, extract_figures=request.extract_figures)
                return _ocr_result_from_pdf_extraction(result)

            client = get_document_client()
            # Use server-side PDF processing (faster, handles parallelism internally)
            return await client.ocr_pdf(
                path,
                output_format=request.output_format,
                max_pages=request.max_pages,
            )
        elif ext in {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}:
            # Single image
            from PIL import Image

            client = get_document_client()
            image = Image.open(path)
            page_result = await client.ocr_image(image, request.output_format)
            return OCRResult(
                pages=[page_result],
                total_pages=1,
                elapsed_sec=page_result.elapsed_sec,
                pages_per_sec=1.0 / page_result.elapsed_sec if page_result.elapsed_sec > 0 else 0,
            )
        else:
            raise ValueError(f"Unsupported file type: {ext}")

    else:
        # Base64 encoded image
        client = get_document_client()
        image_bytes = base64.b64decode(request.file_base64)
        page_result = await client.ocr_image(image_bytes, request.output_format)
        return OCRResult(
            pages=[page_result],
            total_pages=1,
            elapsed_sec=page_result.elapsed_sec,
            pages_per_sec=1.0 / page_result.elapsed_sec if page_result.elapsed_sec > 0 else 0,
        )
