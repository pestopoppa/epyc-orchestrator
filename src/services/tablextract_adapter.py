"""Default-OFF Node subprocess adapter for @context-dot-dev/tablextract (MIT).

Enabled only by ``ORCHESTRATOR_PDFROUTER_TABLEXTRACT=1``. The adapter attaches
header-path table records to born-digital text-layer pages. It NEVER takes a
scanned / low-text page: those are reported ineligible so the incumbent
PDFRouter path (LightOnOCR) stays authoritative. Every failure mode (missing
binary, bad weight SHA-256, wrong pdfjs-dist, timeout, malformed JSON) is
fail-closed: ``extract`` returns an ineligible/empty result and never raises.

Assumed CLI contract: ``node <cli.js> json <pdf> [--max-pages N]`` prints
``{"tables": [{"page": int, "records": [{...}], "bbox": [x0,y0,x1,y1]}]}``
(bbox in PDF points from the top left).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TABLEXTRACT_ENV = "ORCHESTRATOR_PDFROUTER_TABLEXTRACT"
NODE_BIN_ENV = "ORCHESTRATOR_PDFROUTER_TABLEXTRACT_NODE"
CLI_ENV = "ORCHESTRATOR_PDFROUTER_TABLEXTRACT_CLI"
MODEL_ENV = "ORCHESTRATOR_PDFROUTER_TABLEXTRACT_MODEL"
MODEL_SHA256_ENV = "ORCHESTRATOR_PDFROUTER_TABLEXTRACT_MODEL_SHA256"
PDFJS_DIR_ENV = "ORCHESTRATOR_PDFROUTER_TABLEXTRACT_PDFJS_DIR"
TIMEOUT_S_ENV = "ORCHESTRATOR_PDFROUTER_TABLEXTRACT_TIMEOUT_S"
MAX_PAGES_ENV = "ORCHESTRATOR_PDFROUTER_TABLEXTRACT_MAX_PAGES"

PINNED_PDFJS_VERSION = "5.4.296"
DEFAULT_TIMEOUT_S = 20.0
MAX_STDOUT_BYTES = 16 * 1024 * 1024

# Born-digital text-layer gate (per page).
MIN_PAGE_CHARS = 120
MIN_PAGE_WORDS = 20
MAX_GARBAGE_RATIO = 0.05
MIN_ALNUM_RATIO = 0.6


def tablextract_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Strict opt-in: only the literal value ``1`` enables the adapter."""
    source = os.environ if env is None else env
    return str(source.get(TABLEXTRACT_ENV, "0")).strip() == "1"


@dataclass
class TablextractResult:
    eligible: bool = False
    records: list[dict[str, Any]] = field(default_factory=list)
    eligible_pages: list[int] = field(default_factory=list)
    ineligible_pages: list[int] = field(default_factory=list)
    reason: str = ""
    latency_ms: float = 0.0


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_weight_manifest(model_path: str | Path | None, expected_sha256: str | None) -> bool:
    """True iff the weight file exists and its SHA-256 equals the pinned digest."""
    if not model_path or not expected_sha256:
        return False
    try:
        p = Path(model_path)
        if not p.is_file():
            return False
        return sha256_file(p) == expected_sha256.strip().lower()
    except OSError:
        return False


def _find_pdfjs_package(cli_path: Path, explicit: str | None) -> Path | None:
    if explicit:
        cand = Path(explicit)
        cand = cand / "package.json" if cand.is_dir() else cand
        return cand if cand.is_file() else None
    for parent in [cli_path.parent, *cli_path.parents]:
        cand = parent / "node_modules" / "pdfjs-dist" / "package.json"
        if cand.is_file():
            return cand
    return None


def check_pdfjs_version(cli_path: str | Path, explicit_dir: str | None = None) -> bool:
    pkg = _find_pdfjs_package(Path(cli_path), explicit_dir)
    if pkg is None:
        return False
    try:
        return json.loads(pkg.read_text(encoding="utf-8")).get("version") == PINNED_PDFJS_VERSION
    except (OSError, ValueError, AttributeError):
        return False


def page_is_born_digital(text: str) -> bool:
    """Strict text-layer density check. Scanned / low-text pages return False."""
    stripped = (text or "").strip()
    if len(stripped) < MIN_PAGE_CHARS or len(stripped.split()) < MIN_PAGE_WORDS:
        return False
    visible = [c for c in stripped if not c.isspace()]
    if not visible:
        return False
    garbage = sum(1 for c in visible if c == "�" or not c.isprintable())
    if garbage / len(visible) > MAX_GARBAGE_RATIO:
        return False
    alnum = sum(1 for c in visible if c.isalnum())
    return alnum / len(visible) >= MIN_ALNUM_RATIO


def classify_pages(page_texts: Mapping[int, str]) -> tuple[list[int], list[int]]:
    """Return (eligible_pages, ineligible_pages), 1-based, sorted."""
    ok = sorted(n for n, t in page_texts.items() if page_is_born_digital(t))
    bad = sorted(n for n in page_texts if n not in set(ok))
    return ok, bad


def pdftotext_pages(pdf_path: str | Path, pdftotext_path: str, timeout_s: float = 30.0) -> dict[int, str]:
    """Per-page ``pdftotext -layout`` text (form-feed split). {} on any failure."""
    try:
        proc = subprocess.run(
            [pdftotext_path, "-layout", str(pdf_path), "-"],
            capture_output=True, text=True, timeout=timeout_s,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if proc.returncode != 0:
        return {}
    parts = proc.stdout.split("\f")
    if parts and not parts[-1].strip():
        parts = parts[:-1]
    return {i + 1: t for i, t in enumerate(parts)}


def _validate_payload(payload: Any) -> list[dict[str, Any]] | None:
    """Strict shape check; return flat record list (with page/bbox) or None."""
    if not isinstance(payload, dict) or not isinstance(payload.get("tables"), list):
        return None
    out: list[dict[str, Any]] = []
    for t in payload["tables"]:
        if not isinstance(t, dict):
            return None
        page = t.get("page")
        recs = t.get("records")
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            return None
        if not isinstance(recs, list) or not all(isinstance(r, dict) for r in recs):
            return None
        bbox = t.get("bbox")
        if bbox is not None and not (
            isinstance(bbox, list) and len(bbox) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in bbox)
        ):
            return None
        for r in recs:
            out.append({"page": page, "bbox": bbox, "record": r})
    return out


class TablextractAdapter:
    """Bounded Node subprocess wrapper; ``extract`` never raises."""

    def __init__(
        self,
        node_bin: str | None = None,
        cli_path: str | None = None,
        model_path: str | None = None,
        model_sha256: str | None = None,
        pdfjs_dir: str | None = None,
        timeout_s: float | None = None,
        max_pages: int | None = None,
        pdftotext_path: str = "pdftotext",
    ) -> None:
        self.node_bin = node_bin
        self.cli_path = cli_path
        self.model_path = model_path
        self.model_sha256 = model_sha256
        self.pdfjs_dir = pdfjs_dir
        self.timeout_s = DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s
        self.max_pages = max_pages
        self.pdftotext_path = pdftotext_path

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, pdftotext_path: str = "pdftotext") -> "TablextractAdapter":
        e = os.environ if env is None else env

        def _num(key: str, cast: Callable[[str], Any], default: Any) -> Any:
            try:
                return cast(str(e.get(key, "")).strip())
            except ValueError:
                return default

        return cls(
            node_bin=e.get(NODE_BIN_ENV) or shutil.which("node"),
            cli_path=e.get(CLI_ENV) or None,
            model_path=e.get(MODEL_ENV) or None,
            model_sha256=e.get(MODEL_SHA256_ENV) or None,
            pdfjs_dir=e.get(PDFJS_DIR_ENV) or None,
            timeout_s=_num(TIMEOUT_S_ENV, float, DEFAULT_TIMEOUT_S),
            max_pages=_num(MAX_PAGES_ENV, int, None),
            pdftotext_path=pdftotext_path,
        )

    def _preflight(self) -> str:
        """Return '' when runnable, else a failure reason."""
        if not self.node_bin or not (os.path.isfile(self.node_bin) and os.access(self.node_bin, os.X_OK)):
            return "missing_node_binary"
        if not self.cli_path or not os.path.isfile(self.cli_path):
            return "missing_cli"
        if not verify_weight_manifest(self.model_path, self.model_sha256):
            return "weight_sha256_mismatch"
        if not check_pdfjs_version(self.cli_path, self.pdfjs_dir):
            return "pdfjs_version_mismatch"
        return ""

    def run_cli(self, pdf_path: str | Path) -> tuple[list[dict[str, Any]] | None, str]:
        """Run the CLI; (flat records, '') on success else (None, reason)."""
        reason = self._preflight()
        if reason:
            return None, reason
        cmd = [str(self.node_bin), str(self.cli_path), "json", str(pdf_path)]
        if self.max_pages:
            cmd += ["--max-pages", str(int(self.max_pages))]
        env = dict(os.environ)
        env["TABLEXTRACT_MODEL"] = str(self.model_path)
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=self.timeout_s, env=env)
        except subprocess.TimeoutExpired:
            return None, "timeout"
        except (OSError, subprocess.SubprocessError):
            return None, "spawn_failed"
        if proc.returncode != 0:
            return None, "nonzero_exit"
        if len(proc.stdout) > MAX_STDOUT_BYTES:
            return None, "oversize_output"
        try:
            payload = json.loads(proc.stdout.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None, "malformed_json"
        flat = _validate_payload(payload)
        if flat is None:
            return None, "malformed_json"
        return flat, ""

    def extract(self, pdf_path: str | Path, page_texts: Mapping[int, str] | None = None) -> TablextractResult:
        start = time.perf_counter()

        def done(**kw: Any) -> TablextractResult:
            return TablextractResult(latency_ms=(time.perf_counter() - start) * 1000, **kw)

        try:
            pages = dict(page_texts) if page_texts is not None else pdftotext_pages(pdf_path, self.pdftotext_path)
            if not pages:
                return done(reason="no_text_layer")
            ok, bad = classify_pages(pages)
            if not ok:
                return done(ineligible_pages=bad, reason="no_born_digital_pages")
            flat, reason = self.run_cli(pdf_path)
            if flat is None:
                return done(eligible_pages=ok, ineligible_pages=bad, reason=reason)
            okset = set(ok)
            # Drop anything the CLI reported on pages that failed the text-layer gate.
            records = [r for r in flat if r["page"] in okset]
            return done(eligible=True, records=records, eligible_pages=ok, ineligible_pages=bad, reason="ok")
        except Exception as exc:  # fail closed: never leak into PDFRouter
            logger.warning("tablextract adapter failed closed: %s", exc)
            return done(reason="adapter_error")


# ----------------------------------------------------------------------
# Offline CPU benchmark / parity evaluator
# ----------------------------------------------------------------------

def normalize_record(rec: Any) -> str:
    """Canonical string for a record: sorted ``header=value`` pairs, lowercased."""
    if isinstance(rec, Mapping):
        return "|".join(f"{str(k).strip().lower()}={str(v).strip().lower()}" for k, v in sorted(rec.items()))
    return " ".join(str(rec).lower().split())


def record_f1(predicted: Sequence[Any], expected: Sequence[Any]) -> float:
    """Multiset F1 over normalized records (both empty -> 1.0)."""
    from collections import Counter

    p = Counter(normalize_record(r) for r in predicted)
    g = Counter(normalize_record(r) for r in expected)
    if not p and not g:
        return 1.0
    tp = sum((p & g).values())
    if tp == 0:
        return 0.0
    prec, rec = tp / sum(p.values()), tp / sum(g.values())
    return 2 * prec * rec / (prec + rec)


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]


def pdftotext_runner(pdftotext_path: str = "pdftotext") -> Callable[[str], list[str]]:
    """Baseline: every non-empty pdftotext -layout line is one flat 'record'."""
    def run(pdf: str) -> list[str]:
        pages = pdftotext_pages(pdf, pdftotext_path)
        return [ln.strip() for t in pages.values() for ln in t.splitlines() if ln.strip()]
    return run


def layout_structured_runner(pdftotext_path: str = "pdftotext") -> Callable[[str], list[dict[str, str]]]:
    """Grid-style structured baseline: first row of a block = headers, later rows -> dict records
    (cells split on 2+ spaces of the layout text)."""
    import re

    def run(pdf: str) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for text in pdftotext_pages(pdf, pdftotext_path).values():
            header: list[str] | None = None
            for ln in text.splitlines():
                cells = [c for c in re.split(r"\s{2,}", ln.strip()) if c]
                if len(cells) < 2:
                    header = None
                    continue
                if header is None:
                    header = cells
                elif len(cells) == len(header):
                    out.append(dict(zip(header, cells)))
        return out
    return run


def tablextract_runner(adapter: TablextractAdapter) -> Callable[[str], list[dict[str, Any]]]:
    def run(pdf: str) -> list[dict[str, Any]]:
        return [r["record"] for r in adapter.extract(pdf).records]
    return run


def _page_count(pdf: str, pdftotext_path: str) -> int:
    return max(1, len(pdftotext_pages(pdf, pdftotext_path)))


def evaluate_parity(
    manifests: Sequence[Mapping[str, Any]],
    runners: Mapping[str, Callable[[str], Sequence[Any]]],
    pdftotext_path: str = "pdftotext",
    page_counter: Callable[[str], int] | None = None,
) -> dict[str, Any]:
    """Compare runners on manifests ``{id, kind, pdf, expected_records, pages?}``.

    Latency is wall time per call (includes subprocess startup) divided by the
    page count. Report: per runner -> per kind {n, f1, p50_ms, p95_ms} plus
    an ``all`` rollup. A runner that raises scores F1 0.0 for that item.
    """
    acc: dict[str, dict[str, dict[str, list[float]]]] = {}
    for item in manifests:
        pdf = str(item["pdf"])
        pages = int(item.get("pages") or (page_counter or (lambda p: _page_count(p, pdftotext_path)))(pdf))
        for name, run in runners.items():
            t0 = time.perf_counter()
            try:
                pred = list(run(pdf))
            except Exception as exc:
                logger.warning("runner %s failed on %s: %s", name, item.get("id"), exc)
                pred = []
            per_page_ms = (time.perf_counter() - t0) * 1000 / pages
            f1 = record_f1(pred, item.get("expected_records", []))
            for kind in (str(item.get("kind", "unknown")), "all"):
                slot = acc.setdefault(name, {}).setdefault(kind, {"f1": [], "ms": []})
                slot["f1"].append(f1)
                slot["ms"].extend([per_page_ms] * pages)
    report: dict[str, Any] = {}
    for name, kinds in acc.items():
        report[name] = {
            kind: {
                "n": len(v["f1"]),
                "f1": sum(v["f1"]) / len(v["f1"]),
                "p50_ms": _percentile(v["ms"], 0.50),
                "p95_ms": _percentile(v["ms"], 0.95),
            }
            for kind, v in kinds.items()
        }
    return report
