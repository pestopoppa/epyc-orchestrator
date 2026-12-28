"""Tests for the default-OFF tablextract adapter and its PDFRouter hook."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
from pathlib import Path

import pytest

from src.services import tablextract_adapter as ta
from src.services.pdf_router import PDFRouter, resolve_poppler_tool

PDFTOTEXT = resolve_poppler_tool("pdftotext")
needs_pdftotext = pytest.mark.skipif(
    not os.access(PDFTOTEXT, os.X_OK) and not __import__("shutil").which(PDFTOTEXT),
    reason="pdftotext unavailable",
)


# ---------------------------------------------------------------- fixtures
def make_pdf(path: Path, pages: list[list[str]]) -> Path:
    """Minimal Courier text PDF; an empty page list entry = no text layer."""
    objs: list[bytes] = []
    n = len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    font_id = 3 + 2 * n
    for i, lines in enumerate(pages):
        body = "BT /F1 9 Tf 10 TL 30 760 Td\n" + "".join(
            f"({ln.replace('(', '[').replace(')', ']')}) '\n" for ln in lines
        ) + "ET" if lines else ""
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + 2 * i} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        data = body.encode("latin-1")
        objs.append(f"<< /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>")
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for i, o in enumerate(objs, start=1):
        offs.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offs:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))
    return path


PROSE = [
    "This quarterly report describes regional revenue performance across all business units",
    "and summarizes the operating results that management reviewed during the planning cycle",
    "with commentary on staffing changes and the outlook for the remaining months of the year.",
]


def table_page(rows: list[tuple[str, str, str]], title: str = "Revenue") -> list[str]:
    lines = [*PROSE, "", title]
    lines.append(f"{'Region':<14}{'Q1':<12}{'Q2':<12}")
    lines += [f"{a:<14}{b:<12}{c:<12}" for a, b, c in rows]
    return lines


def table_expected(rows: list[tuple[str, str, str]]) -> list[dict[str, str]]:
    return [{"Region": a, "Q1": b, "Q2": c} for a, b, c in rows]


@pytest.fixture
def node_env(tmp_path: Path):
    """Hermetic mocked Node CLI + weights + pinned pdfjs-dist tree."""
    root = tmp_path / "tx"
    (root / "node_modules" / "pdfjs-dist").mkdir(parents=True)
    (root / "node_modules" / "pdfjs-dist" / "package.json").write_text(
        json.dumps({"name": "pdfjs-dist", "version": ta.PINNED_PDFJS_VERSION})
    )
    cli = root / "cli.js"
    cli.write_text("// mock")
    model = root / "cursed.bin"
    model.write_bytes(b"weights" * 100)
    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    payload = root / "payload.json"
    mock = root / "node"
    mock.write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.write(open({str(payload)!r}).read())\n")
    mock.chmod(mock.stat().st_mode | stat.S_IXUSR)

    def adapter(**kw):
        args = dict(
            node_bin=str(mock), cli_path=str(cli), model_path=str(model), model_sha256=sha,
            timeout_s=10, pdftotext_path=PDFTOTEXT,
        )
        args.update(kw)
        return ta.TablextractAdapter(**args)

    def set_payload(obj):
        payload.write_text(obj if isinstance(obj, str) else json.dumps(obj))

    return type("NE", (), {"adapter": staticmethod(adapter), "set_payload": staticmethod(set_payload),
                           "model": model, "sha": sha, "mock": mock, "cli": cli, "root": root})


# ---------------------------------------------------------------- gate
def test_flag_default_off_and_strict():
    assert not ta.tablextract_enabled({})
    assert not ta.tablextract_enabled({ta.TABLEXTRACT_ENV: "true"})
    assert not ta.tablextract_enabled({ta.TABLEXTRACT_ENV: "0"})
    assert ta.tablextract_enabled({ta.TABLEXTRACT_ENV: "1"})


def test_page_gate_rejects_low_text_and_garbage():
    assert ta.page_is_born_digital("\n".join(PROSE))
    assert not ta.page_is_born_digital("")
    assert not ta.page_is_born_digital("Page 1 of 3")
    assert not ta.page_is_born_digital(("�" * 10 + " word") * 40)
    assert not ta.page_is_born_digital(("~ ^ | # ", 30)[0] * 40)


def test_scanned_and_low_text_pages_always_ineligible_never_call_cli(node_env):
    node_env.set_payload({"tables": [{"page": 1, "records": [{"a": "b"}]}]})
    ad = node_env.adapter()
    calls = []
    ad.run_cli = lambda p: calls.append(p) or ([], "")  # type: ignore[method-assign]
    for pages in ({1: ""}, {1: "Scan 0001"}, {1: "x" * 5, 2: " \n "}, {}):
        res = ad.extract("whatever.pdf", page_texts=pages)
        assert res.eligible is False and res.records == []
    assert calls == []


def test_mixed_doc_drops_records_from_low_text_pages(node_env):
    node_env.set_payload({"tables": [
        {"page": 1, "records": [{"a": "1"}], "bbox": [0, 0, 10, 10]},
        {"page": 2, "records": [{"a": "2"}]},
    ]})
    res = node_env.adapter().extract(
        "x.pdf", page_texts={1: "\n".join(PROSE), 2: "scan"}
    )
    assert res.eligible and [r["page"] for r in res.records] == [1]
    assert res.ineligible_pages == [2]


# ---------------------------------------------------------------- SHA / pdfjs
def test_sha256_pass_and_fail(node_env):
    pages = {1: "\n".join(PROSE)}
    node_env.set_payload({"tables": [{"page": 1, "records": [{"a": "1"}]}]})
    assert node_env.adapter().extract("x.pdf", pages).eligible
    bad = node_env.adapter(model_sha256="0" * 64).extract("x.pdf", pages)
    assert not bad.eligible and bad.reason == "weight_sha256_mismatch"
    node_env.model.write_bytes(b"tampered")
    assert node_env.adapter(model_sha256=node_env.sha).extract("x.pdf", pages).reason == "weight_sha256_mismatch"
    assert not ta.verify_weight_manifest(None, node_env.sha)
    assert not ta.verify_weight_manifest(node_env.root / "nope.bin", node_env.sha)


def test_pdfjs_version_pin(node_env):
    pkg = node_env.root / "node_modules" / "pdfjs-dist" / "package.json"
    pkg.write_text(json.dumps({"version": "5.4.295"}))
    res = node_env.adapter().extract("x.pdf", {1: "\n".join(PROSE)})
    assert res.reason == "pdfjs_version_mismatch" and not res.eligible


# ---------------------------------------------------------------- degradation
@pytest.mark.parametrize("payload", [
    "not json", "[]", {"tables": "x"}, {"tables": [{"page": 0, "records": []}]},
    {"tables": [{"page": 1, "records": ["str"]}]}, {"tables": [{"page": 1, "records": [], "bbox": [1]}]},
])
def test_malformed_json_fails_closed(node_env, payload):
    node_env.set_payload(payload)
    res = node_env.adapter().extract("x.pdf", {1: "\n".join(PROSE)})
    assert not res.eligible and res.records == [] and res.reason == "malformed_json"


def test_timeout_missing_binary_nonzero_fail_closed(node_env, tmp_path):
    pages = {1: "\n".join(PROSE)}
    slow = tmp_path / "slow"
    slow.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(5)\n")
    slow.chmod(0o755)
    assert node_env.adapter(node_bin=str(slow), timeout_s=0.3).extract("x.pdf", pages).reason == "timeout"
    assert node_env.adapter(node_bin=str(tmp_path / "absent")).extract("x.pdf", pages).reason == "missing_node_binary"
    boom = tmp_path / "boom"
    boom.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(3)\n")
    boom.chmod(0o755)
    assert node_env.adapter(node_bin=str(boom)).extract("x.pdf", pages).reason == "nonzero_exit"


def test_unexpected_exception_never_raises(node_env):
    ad = node_env.adapter()
    ad.run_cli = lambda p: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[method-assign]
    res = ad.extract("x.pdf", {1: "\n".join(PROSE)})
    assert res.reason == "adapter_error" and not res.eligible


# ---------------------------------------------------------------- router wiring
@needs_pdftotext
def test_router_flag_off_byte_identical_and_no_adapter_call(tmp_path, monkeypatch):
    pdf = make_pdf(tmp_path / "d.pdf", [table_page([("North", "10", "12"), ("South", "7", "9")])])
    monkeypatch.setenv("PDF_EXTRACTOR", "pdftotext")
    monkeypatch.delenv(ta.TABLEXTRACT_ENV, raising=False)
    router = PDFRouter(temp_dir=str(tmp_path / "t"), pdftotext_path=PDFTOTEXT)

    def boom(*a, **k):
        raise AssertionError("adapter touched with flag OFF")

    monkeypatch.setattr(ta.TablextractAdapter, "from_env", boom)
    off = router.extract_sync(pdf, extract_figures=False)
    assert not hasattr(off, "table_records")
    monkeypatch.setenv(ta.TABLEXTRACT_ENV, "0")
    off0 = router.extract_sync(pdf, extract_figures=False)
    assert (off.text, off.method, off.ocr_required) == (off0.text, off0.method, off0.ocr_required)
    assert off.method == "pdftotext" and not hasattr(off0, "table_records")


@needs_pdftotext
def test_router_flag_on_attaches_records_born_digital_only(tmp_path, monkeypatch, node_env):
    pdf = make_pdf(tmp_path / "d.pdf", [table_page([("North", "10", "12"), ("South", "7", "9")])])
    node_env.set_payload({"tables": [{"page": 1, "records": [{"Region": "North"}], "bbox": [1, 2, 3, 4]}]})
    monkeypatch.setenv("PDF_EXTRACTOR", "pdftotext")
    monkeypatch.setenv(ta.TABLEXTRACT_ENV, "1")
    monkeypatch.setenv(ta.NODE_BIN_ENV, str(node_env.mock))
    monkeypatch.setenv(ta.CLI_ENV, str(node_env.cli))
    monkeypatch.setenv(ta.MODEL_ENV, str(node_env.model))
    monkeypatch.setenv(ta.MODEL_SHA256_ENV, node_env.sha)
    router = PDFRouter(temp_dir=str(tmp_path / "t"), pdftotext_path=PDFTOTEXT)
    res = router.extract_sync(pdf, extract_figures=False)
    assert res.method == "pdftotext" and res.table_records[0]["record"] == {"Region": "North"}

    # Bad SHA: degrades to incumbent result with no records and no exception.
    monkeypatch.setenv(ta.MODEL_SHA256_ENV, "0" * 64)
    degraded = router.extract_sync(pdf, extract_figures=False)
    assert degraded.text == res.text and not hasattr(degraded, "table_records")


@needs_pdftotext
def test_router_scanned_pdf_still_goes_to_lightonocr_when_enabled(tmp_path, monkeypatch, node_env):
    pdf = make_pdf(tmp_path / "scan.pdf", [[]])
    node_env.set_payload({"tables": [{"page": 1, "records": [{"x": "y"}]}]})
    monkeypatch.setenv("PDF_EXTRACTOR", "pdftotext")
    monkeypatch.setenv(ta.TABLEXTRACT_ENV, "1")
    monkeypatch.setenv(ta.NODE_BIN_ENV, str(node_env.mock))
    monkeypatch.setenv(ta.CLI_ENV, str(node_env.cli))
    monkeypatch.setenv(ta.MODEL_ENV, str(node_env.model))
    monkeypatch.setenv(ta.MODEL_SHA256_ENV, node_env.sha)
    router = PDFRouter(temp_dir=str(tmp_path / "t"), pdftotext_path=PDFTOTEXT)
    seen = {}

    async def fake_ocr(self, p):
        seen["ocr"] = True
        return "ocr text", [], 1.0

    monkeypatch.setattr(PDFRouter, "_extract_with_lightonocr", fake_ocr)
    res = router.extract_sync(pdf, extract_figures=False)
    assert seen.get("ocr") and res.method == "lightonocr" and res.ocr_required
    assert not hasattr(res, "table_records")


# ---------------------------------------------------------------- benchmark
def test_record_f1_and_percentile_math():
    assert ta.record_f1([], []) == 1.0
    assert ta.record_f1([{"a": "1"}], [{"a": "2"}]) == 0.0
    assert ta.record_f1([{"a": "1"}, {"a": "2"}], [{"a": "1"}]) == pytest.approx(2 / 3)
    assert ta._percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.5) == 5
    assert ta._percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.95) == 10


@needs_pdftotext
def test_heldout_manifest_benchmark(tmp_path, node_env):
    rows_a = [("North", "10", "12"), ("South", "7", "9"), ("East", "3", "4")]
    rows_b = [("Alpha", "1.5", "2.5"), ("Beta", "8", "6")]
    clinical = [("Dose 5mg", "12%", "9%"), ("Dose 10mg", "21%", "18%")]
    timetable = [("08:15", "Platform 2", "On time"), ("09:40", "Platform 5", "Delayed")]
    docs = {
        "born_digital": make_pdf(tmp_path / "bd.pdf", [table_page(rows_a), table_page(rows_b)]),
        "clinical": make_pdf(tmp_path / "cl.pdf", [table_page(clinical, "Adverse events")]),
        "timetable": make_pdf(tmp_path / "tt.pdf", [table_page(timetable, "Departures")]),
        "scanned": make_pdf(tmp_path / "sc.pdf", [[]]),
    }
    expected = {
        "born_digital": table_expected(rows_a) + table_expected(rows_b),
        "clinical": table_expected(clinical),
        "timetable": table_expected(timetable),
        "scanned": [],
    }
    manifests = [
        {"id": k, "kind": k, "pdf": str(p), "expected_records": expected[k]} for k, p in docs.items()
    ]
    # Mocked Node CLI emits per-document-correct payloads on demand.
    payload_for = {str(docs[k]): expected[k] for k in docs}

    class DocAwareAdapter(ta.TablextractAdapter):
        def run_cli(self, pdf_path):
            recs = payload_for[str(pdf_path)]
            return [{"page": 1, "bbox": None, "record": r} for r in recs], ""

    ad = DocAwareAdapter(pdftotext_path=PDFTOTEXT)
    report = ta.evaluate_parity(
        manifests,
        {
            "tablextract": ta.tablextract_runner(ad),
            "opendataloader_structured": ta.layout_structured_runner(PDFTOTEXT),
            "pdftotext": ta.pdftotext_runner(PDFTOTEXT),
        },
        pdftotext_path=PDFTOTEXT,
    )
    assert set(report) == {"tablextract", "opendataloader_structured", "pdftotext"}
    for name, kinds in report.items():
        assert set(kinds) == {"born_digital", "clinical", "timetable", "scanned", "all"}
        for k in kinds.values():
            assert 0.0 <= k["f1"] <= 1.0 and 0 <= k["p50_ms"] <= k["p95_ms"]
    tx = report["tablextract"]
    # Scanned doc is ineligible -> tablextract returns nothing (F1 1.0 vs empty key), never routed around OCR.
    assert tx["scanned"]["f1"] == 1.0
    assert tx["born_digital"]["f1"] == 1.0 and tx["clinical"]["f1"] == 1.0 and tx["timetable"]["f1"] == 1.0
    # Flat pdftotext lines are not header-path records.
    assert report["pdftotext"]["born_digital"]["f1"] < tx["born_digital"]["f1"]
    assert report["opendataloader_structured"]["born_digital"]["f1"] > 0.5


def test_evaluator_runner_exception_scores_zero(tmp_path):
    rep = ta.evaluate_parity(
        [{"id": "a", "kind": "k", "pdf": "x.pdf", "pages": 1, "expected_records": [{"a": "1"}]}],
        {"bad": lambda p: (_ for _ in ()).throw(RuntimeError("x"))},
    )
    assert rep["bad"]["k"]["f1"] == 0.0
