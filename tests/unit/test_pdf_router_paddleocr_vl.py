"""EV-26: opt-in PaddleOCR-VL backend (HTTP fully mocked, no inference)."""

import asyncio
import io
import json

import httpx
import pytest
from PIL import Image

from src.services import pdf_router as pr
from src.services.pdf_router import BoundingBox, PDFRouter, otsl_to_markdown


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (100, 200), "white").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        pr.PADDLEOCR_VL_BACKEND_ENV,
        pr.PADDLEOCR_VL_URL_ENV,
        pr.PADDLEOCR_VL_MODEL_PATH_ENV,
        pr.PADDLEOCR_VL_MMPROJ_PATH_ENV,
        pr.PADDLEOCR_VL_TIMEOUT_S_ENV,
        pr.PDF_ROUTE_LIGHTON_ENV,
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.4 stub")
    return path


def _router(tmp_path, monkeypatch, *, pages=2, **kwargs) -> PDFRouter:
    model, mmproj = tmp_path / "m.gguf", tmp_path / "mm.gguf"
    model.write_bytes(b"x")
    mmproj.write_bytes(b"x")
    kwargs.setdefault("paddleocr_vl_url", "http://vl.test/")
    kwargs.setdefault("paddleocr_vl_model_path", str(model))
    kwargs.setdefault("paddleocr_vl_mmproj_path", str(mmproj))
    router = PDFRouter(temp_dir=str(tmp_path / "t"), **kwargs)
    monkeypatch.setattr(router, "_render_pages_for_ocr", lambda _p: [_png()] * pages)
    monkeypatch.setattr(router, "_page_dimensions_pymupdf", lambda _p: {})
    monkeypatch.setattr(router, "_extract_figures_pymupdf", lambda *_a: [])

    async def lighton(_path):
        return "lighton text", [], 1.0

    monkeypatch.setattr(router, "_extract_with_lightonocr", lighton)
    return router


def _mock_http(monkeypatch, handler) -> list:
    seen: list = []
    real = httpx.AsyncClient

    def record(request):
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(record), **kw)
    )
    return seen


def _reply(content, finish="stop"):
    return lambda _r: httpx.Response(
        200, json={"choices": [{"message": {"content": content}, "finish_reason": finish}]}
    )


def _extract(router, pdf):
    return asyncio.run(router.extract(pdf, force_ocr=True))


@pytest.mark.parametrize("env", [None, "0", "off"])
def test_default_off_is_unchanged(tmp_path, monkeypatch, pdf, env):
    if env is not None:
        monkeypatch.setenv(pr.PADDLEOCR_VL_BACKEND_ENV, env)
    router = _router(tmp_path, monkeypatch)
    seen = _mock_http(monkeypatch, _reply("nope"))

    async def forbidden(*_a, **_k):
        raise AssertionError("PaddleOCR-VL must not run when disabled")

    monkeypatch.setattr(router, "_extract_with_paddleocr", forbidden)
    result = _extract(router, pdf)
    assert (result.text, result.method, result.figures, result.page_texts) == (
        "lighton text", "lightonocr", [], {},
    )
    assert result.ocr_required and not seen


def test_direct_call_when_disabled_is_inert(tmp_path, monkeypatch, pdf):
    router = _router(tmp_path, monkeypatch)
    seen = _mock_http(monkeypatch, _reply("nope"))
    assert asyncio.run(router._extract_with_paddleocr(pdf)) == ("", [], 0.0)
    assert not seen


@pytest.mark.parametrize("via_env", [False, True])
def test_opt_in_page_ocr(tmp_path, monkeypatch, pdf, via_env):
    if via_env:
        monkeypatch.setenv(pr.PADDLEOCR_VL_BACKEND_ENV, "1")
    router = _router(tmp_path, monkeypatch, enable_paddleocr_vl=not via_env)
    seen = _mock_http(monkeypatch, _reply("page text"))
    result = _extract(router, pdf)
    assert result.method == "paddleocr-vl"
    assert result.text == "page text\n\npage text"
    assert result.page_texts == {1: "page text", 2: "page text"}
    assert result.page_count == 2 and result.ocr_required
    assert str(seen[0].url) == "http://vl.test/v1/chat/completions"
    content = json.loads(seen[0].content)["messages"][0]["content"]
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert content[1] == {"type": "text", "text": "OCR:"}


def test_default_artifact_paths():
    base = "/mnt/raid0/llm/models/PaddleOCR-VL-1.6-GGUF/PaddleOCR-VL-1.6-GGUF"
    assert pr.PADDLEOCR_VL_MODEL_PATH == f"{base}.gguf"
    assert pr.PADDLEOCR_VL_MMPROJ_PATH == f"{base}-mmproj.gguf"


@pytest.mark.parametrize(
    "override",
    [
        {"paddleocr_vl_model_path": "/nonexistent/m.gguf"},
        {"paddleocr_vl_mmproj_path": "/nonexistent/mm.gguf"},
        {"paddleocr_vl_url": ""},
    ],
)
def test_missing_config_fails_closed(tmp_path, monkeypatch, pdf, override):
    router = _router(tmp_path, monkeypatch, enable_paddleocr_vl=True, **override)
    seen = _mock_http(monkeypatch, _reply("nope"))
    assert asyncio.run(router._extract_with_paddleocr(pdf))[:2] == ("", [])
    assert _extract(router, pdf).method == "lightonocr"
    assert not seen


def _raise(exc):
    def handler(request):
        raise exc("boom", request=request)

    return handler


@pytest.mark.parametrize(
    "handler",
    [
        _raise(httpx.ConnectError),
        _raise(httpx.ReadTimeout),
        lambda _r: httpx.Response(500, text="err"),
        lambda _r: httpx.Response(200, json={}),
        lambda _r: httpx.Response(200, text="not json"),
        _reply(""),
        _reply("partial", finish="length"),
    ],
)
def test_http_failures_fall_back(tmp_path, monkeypatch, pdf, handler):
    router = _router(tmp_path, monkeypatch, enable_paddleocr_vl=True)
    _mock_http(monkeypatch, handler)
    result = _extract(router, pdf)
    assert (result.method, result.text, result.page_texts) == ("lightonocr", "lighton text", {})


def test_one_bad_page_fails_whole_document(tmp_path, monkeypatch, pdf):
    router = _router(tmp_path, monkeypatch, enable_paddleocr_vl=True)
    replies = iter([_reply("good"), lambda _r: httpx.Response(500)])
    _mock_http(monkeypatch, lambda r: next(replies)(r))
    assert asyncio.run(router._extract_with_paddleocr(pdf))[:2] == ("", [])
    assert router._last_page_texts == {}


def test_table_regions_markdown_and_bboxes(tmp_path, monkeypatch, pdf):
    router = _router(tmp_path, monkeypatch, enable_paddleocr_vl=True)
    seen = _mock_http(monkeypatch, _reply("<fcel>a<fcel>b<nl><fcel>1<fcel>2<nl>"))
    regions = [
        BoundingBox(0.0, 0.5, 1.0, 1.0, page=2),
        BoundingBox(0.1, 0.25, 0.6, 0.5, page=1),
    ]
    text, figures, latency = asyncio.run(router._extract_with_paddleocr(pdf, regions))
    table = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    assert text == f"{table}\n\n{table}" and latency > 0
    assert [(f.index, f.bbox.page, f.bbox.width_px, f.bbox.height_px) for f in figures] == [
        (1, 1, 50, 50), (2, 2, 100, 100),
    ]
    assert (figures[0].bbox.x0, figures[0].bbox.y1) == (0.1, 0.5)
    prompts = [json.loads(r.content)["messages"][0]["content"][1]["text"] for r in seen]
    assert prompts == ["Table Recognition:"] * 2


@pytest.mark.parametrize(
    "region", [BoundingBox(0, 0, 1, 1, page=3), BoundingBox(0.5, 0, 0.5, 1, page=1)]
)
def test_bad_region_fails_closed(tmp_path, monkeypatch, pdf, region):
    router = _router(tmp_path, monkeypatch, enable_paddleocr_vl=True)
    seen = _mock_http(monkeypatch, _reply("nope"))
    assert asyncio.run(router._extract_with_paddleocr(pdf, [region]))[:2] == ("", [])
    assert not seen


def test_otsl_conversion():
    assert otsl_to_markdown("plain text") == "plain text"
    assert otsl_to_markdown("<fcel>a|b<lcel><nl><ecel><fcel>c<nl>") == (
        "| a\\|b |  |\n| --- | --- |\n|  | c |"
    )
