#!/usr/bin/env python3
"""Offline supply-chain preflight gate (SEC-SUPPLYCHAIN-HERETIC-AND-GGUF-PIN-1).

Pure-stdlib, read-only admission gate for model artifacts and loader code. It never
touches a live serving stack, never opens a network socket, and never imports torch
or transformers. Four check families:

1. ``gguf_security_gate`` -- structural GGUF validation: header/metadata bounds,
   EOF overlay (bytes past the last aligned tensor), non-zero alignment padding,
   ZIP polyglot signatures (local header / central directory / EOCD), unsafe Jinja
   constructs in the embedded ``tokenizer.chat_template`` and pinned SHA-256.
2. ``check_chat_template_args`` -- community GGUFs must be launched with a
   repo-owned ``--chat-template-file`` (inside an allowed template root, optionally
   SHA-256 pinned, and free of sandbox-escape Jinja constructs).
3. ``scan_hf_loads`` -- AST scan of Python sources: every ``trust_remote_code=True``
   call must carry ``revision="<40-hex sha>"`` and ``use_safetensors=True``; the
   installed/declared torch must be >= 2.6 when such calls exist.
4. ``scan_unpinned_artifacts`` -- bans community ``reproduce.json`` / Optuna
   checkpoints (files and remote references), and unpinned remote artifact URLs.

Exit status: 0 = admitted, 1 = refused (at least one error finding), 2 = usage error.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import struct
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Sequence

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
MAX_STRING_LEN = 64 * 1024 * 1024
MAX_ARRAY_LEN = 1 << 28
MAX_DIMS = 8
ZIP_SIGNATURES = (b"PK\x03\x04", b"PK\x01\x02", b"PK\x05\x06", b"PK\x06\x06", b"PK\x07\x08")
EOCD_TAIL_WINDOW = 22 + 0xFFFF
MIN_TORCH = (2, 6)

# ggml type id -> (block elements, block bytes)
GGML_TYPE_SIZES: dict[int, tuple[int, int]] = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17),
}

# GGUF metadata value types
_SCALAR_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
               10: "<Q", 11: "<q", 12: "<d"}
_T_STRING, _T_ARRAY = 8, 9

UNSAFE_JINJA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(rx)) for name, rx in (
        ("dunder_attribute", r"__[A-Za-z_]+__"),
        ("mro_walk", r"\bmro\b"),
        ("subclasses", r"\bsubclasses\b"),
        ("globals", r"\b(?:globals|func_globals|f_globals|gi_frame|f_back)\b"),
        ("builtins", r"\bbuiltins\b"),
        ("import", r"\bimport\b"),
        ("os_or_subprocess", r"\b(?:os\.(?:system|popen|environ)|subprocess|popen)\b"),
        ("eval_exec", r"\b(?:eval|exec|compile)\s*\("),
        ("file_open", r"\bopen\s*\("),
        ("cycler_joiner_namespace_abuse", r"\b(?:cycler|joiner|lipsum)\b"),
        ("attr_filter", r"\|\s*attr\s*\("),
        ("format_string_escape", r"\|\s*format\b.*%\s*\("),
    )
)

COMMUNITY_ARTIFACT_NAMES = ("reproduce.json",)
OPTUNA_NAME_RE = re.compile(r"(?:^|[_\-./])(?:optuna|study)[^/]*\.(?:db|sqlite3?|pkl|pickle|journal|log)$", re.I)
URL_RE = re.compile(r"""https?://[^\s'"`<>)\]]+""")
HF_RESOLVE_RE = re.compile(r"huggingface\.co/(?:[^/]+/){1,3}?(?:resolve|blob|raw)/([^/]+)/")
REMOTE_ARTIFACT_EXT_RE = re.compile(r"\.(?:gguf|safetensors|bin|pt|pth|ckpt|pkl|pickle|onnx|jinja|db)(?:[?#]|$)", re.I)


@dataclass(frozen=True)
class Finding:
    check: str
    code: str
    severity: str  # "error" | "warning"
    subject: str
    detail: str

    @property
    def is_error(self) -> bool:
        return self.severity == "error"


def _err(check: str, code: str, subject: object, detail: str) -> Finding:
    return Finding(check, code, "error", str(subject), detail)


def _warn(check: str, code: str, subject: object, detail: str) -> Finding:
    return Finding(check, code, "warning", str(subject), detail)


# --------------------------------------------------------------------------- GGUF


class GGUFFormatError(ValueError):
    pass


@dataclass
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    offset: int

    def nbytes(self) -> int | None:
        spec = GGML_TYPE_SIZES.get(self.ggml_type)
        if spec is None:
            return None
        block, size = spec
        n = 1
        for d in self.dims:
            n *= d
        if n % block:
            raise GGUFFormatError(f"tensor {self.name!r}: {n} elements not a multiple of block {block}")
        return n // block * size


@dataclass
class GGUFLayout:
    version: int
    metadata: dict[str, Any]
    tensors: list[TensorInfo]
    header_end: int
    alignment: int
    data_start: int
    file_size: int
    unknown_types: list[str] = field(default_factory=list)


class _Reader:
    def __init__(self, fh: BinaryIO, size: int) -> None:
        self.fh, self.size = fh, size

    def read(self, n: int) -> bytes:
        if n < 0 or self.fh.tell() + n > self.size:
            raise GGUFFormatError(f"read of {n} bytes at {self.fh.tell()} exceeds file size {self.size}")
        return self.fh.read(n)

    def unpack(self, fmt: str) -> Any:
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        n = self.unpack("<Q")
        if n > MAX_STRING_LEN:
            raise GGUFFormatError(f"string length {n} exceeds limit")
        return self.read(n).decode("utf-8", errors="strict")

    def value(self, vtype: int, depth: int = 0) -> Any:
        if vtype in _SCALAR_FMT:
            return self.unpack(_SCALAR_FMT[vtype])
        if vtype == _T_STRING:
            return self.string()
        if vtype == _T_ARRAY:
            if depth > 2:
                raise GGUFFormatError("array nesting too deep")
            etype, n = self.unpack("<I"), self.unpack("<Q")
            if n > MAX_ARRAY_LEN:
                raise GGUFFormatError(f"array length {n} exceeds limit")
            return [self.value(etype, depth + 1) for _ in range(n)]
        raise GGUFFormatError(f"unknown metadata value type {vtype}")


def _align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def parse_gguf(path: Path) -> GGUFLayout:
    size = path.stat().st_size
    with path.open("rb") as fh:
        r = _Reader(fh, size)
        if r.read(4) != GGUF_MAGIC:
            raise GGUFFormatError("bad magic (not a GGUF file)")
        version = r.unpack("<I")
        if version not in (2, 3):
            raise GGUFFormatError(f"unsupported GGUF version {version}")
        n_tensors, n_kv = r.unpack("<Q"), r.unpack("<Q")
        # every kv / tensor-info needs >= 8 bytes; bounds pathological counts before looping
        if (n_tensors + n_kv) * 8 > size:
            raise GGUFFormatError(f"implausible counts tensors={n_tensors} kv={n_kv} for size {size}")
        metadata: dict[str, Any] = {}
        for _ in range(n_kv):
            key = r.string()
            if key in metadata:
                raise GGUFFormatError(f"duplicate metadata key {key!r}")
            metadata[key] = r.value(r.unpack("<I"))
        tensors: list[TensorInfo] = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.unpack("<I")
            if n_dims > MAX_DIMS:
                raise GGUFFormatError(f"tensor {name!r}: {n_dims} dims exceeds {MAX_DIMS}")
            dims = tuple(r.unpack("<Q") for _ in range(n_dims))
            tensors.append(TensorInfo(name, dims, r.unpack("<I"), r.unpack("<Q")))
        header_end = fh.tell()
    alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    if not isinstance(alignment, int) or alignment <= 0 or alignment & (alignment - 1):
        raise GGUFFormatError(f"invalid general.alignment {alignment!r}")
    unknown = [f"{t.name}:type{t.ggml_type}" for t in tensors if t.ggml_type not in GGML_TYPE_SIZES]
    return GGUFLayout(version, metadata, tensors, header_end, alignment,
                      _align(header_end, alignment), size, unknown)


def _nonzero_region(fh: BinaryIO, start: int, end: int, chunk: int = 1 << 20) -> int | None:
    """Return first offset of a non-zero byte in [start, end) or None."""
    fh.seek(start)
    pos = start
    while pos < end:
        buf = fh.read(min(chunk, end - pos))
        if not buf:
            break
        stripped = buf.lstrip(b"\x00")
        if stripped:
            return pos + len(buf) - len(stripped)
        pos += len(buf)
    return None


def _zip_signature_in(data: bytes) -> bytes | None:
    for sig in ZIP_SIGNATURES:
        if sig in data:
            return sig
    return None


def _valid_eocd_in_tail(fh: BinaryIO, file_size: int, region_start: int) -> int | None:
    """Detect a structurally valid ZIP end-of-central-directory record in the tail."""
    start = max(region_start, file_size - EOCD_TAIL_WINDOW)
    fh.seek(start)
    tail = fh.read(file_size - start)
    idx = tail.rfind(b"PK\x05\x06")
    while idx != -1:
        rec = tail[idx: idx + 22]
        if len(rec) == 22:
            cd_size, cd_off, comment_len = struct.unpack("<IIH", rec[12:22])
            abs_eocd = start + idx
            if idx + 22 + comment_len == len(tail) and cd_off + cd_size <= abs_eocd:
                fh.seek(cd_off)
                if cd_size == 0 or fh.read(4) == b"PK\x01\x02":
                    return abs_eocd
        idx = tail.rfind(b"PK\x05\x06", 0, idx)
    return None


def unsafe_jinja_constructs(template: str) -> list[str]:
    hits = []
    for name, rx in UNSAFE_JINJA_PATTERNS:
        m = rx.search(template)
        if m:
            hits.append(f"{name}:{m.group(0)!r}")
    return hits


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for buf in iter(lambda: fh.read(chunk), b""):
            h.update(buf)
    return h.hexdigest()


def gguf_security_gate(path: Path, expected_sha256: str | None = None,
                       *, require_pin: bool = True) -> list[Finding]:
    """Structural + provenance gate for a single GGUF. Returns findings (empty == pass)."""
    chk = "gguf_security_gate"
    path = Path(path)
    if not path.is_file():
        return [_err(chk, "missing_file", path, "GGUF file does not exist")]
    findings: list[Finding] = []

    if expected_sha256 is None:
        if require_pin:
            findings.append(_err(chk, "sha256_unpinned", path, "no pinned SHA-256 for model artifact"))
    elif not SHA256_RE.match(expected_sha256.lower()):
        findings.append(_err(chk, "sha256_malformed", path, f"pin {expected_sha256!r} is not 64-hex"))
    else:
        actual = sha256_file(path)
        if actual != expected_sha256.lower():
            findings.append(_err(chk, "sha256_mismatch", path, f"expected {expected_sha256.lower()} got {actual}"))

    try:
        layout = parse_gguf(path)
    except (GGUFFormatError, UnicodeDecodeError, struct.error) as exc:
        findings.append(_err(chk, "malformed_gguf", path, str(exc)))
        return findings

    if layout.unknown_types:
        findings.append(_err(chk, "unknown_tensor_type", path,
                             f"cannot bound tensor data: {', '.join(layout.unknown_types[:5])}"))
        return findings

    try:
        spans = sorted((t.offset, t.nbytes() or 0, t.name) for t in layout.tensors)
    except GGUFFormatError as exc:
        findings.append(_err(chk, "malformed_gguf", path, str(exc)))
        return findings

    with path.open("rb") as fh:
        # header -> data_start padding
        gaps: list[tuple[int, int, str]] = [(layout.header_end, layout.data_start, "header_padding")]
        cursor = 0
        for off, nbytes, name in spans:
            if off % layout.alignment:
                findings.append(_err(chk, "misaligned_tensor", path, f"{name} offset {off} % {layout.alignment}"))
            if off < cursor:
                findings.append(_err(chk, "overlapping_tensor", path, f"{name} offset {off} < prev end {cursor}"))
            elif off > cursor:
                gaps.append((layout.data_start + cursor, layout.data_start + off, f"gap_before:{name}"))
            cursor = max(cursor, off + nbytes)
        data_end = layout.data_start + cursor
        aligned_end = layout.data_start + _align(cursor, layout.alignment)
        if data_end > layout.file_size:
            findings.append(_err(chk, "truncated_tensor_data", path,
                                 f"tensor data ends at {data_end} beyond file size {layout.file_size}"))
            return findings
        gaps.append((data_end, min(aligned_end, layout.file_size), "trailing_padding"))

        for start, end, label in gaps:
            if end <= start:
                continue
            bad = _nonzero_region(fh, start, end)
            if bad is not None:
                fh.seek(start)
                sig = _zip_signature_in(fh.read(end - start))
                if sig is not None:
                    findings.append(_err(chk, "zip_polyglot", path, f"ZIP signature {sig!r} in {label}"))
                findings.append(_err(chk, "nonzero_padding", path,
                                     f"non-zero byte at {bad} in {label} [{start},{end})"))

        if layout.file_size > aligned_end:
            overlay = layout.file_size - aligned_end
            findings.append(_err(chk, "eof_overlay", path,
                                 f"{overlay} bytes appended after aligned tensor data end {aligned_end}"))
            fh.seek(aligned_end)
            sig = _zip_signature_in(fh.read(min(overlay, 64 << 20)))
            if sig is not None:
                findings.append(_err(chk, "zip_polyglot", path, f"ZIP signature {sig!r} in EOF overlay"))
        elif not any(f.code == "zip_polyglot" for f in findings):
            eocd = _valid_eocd_in_tail(fh, layout.file_size, layout.data_start)
            if eocd is not None:
                findings.append(_err(chk, "zip_polyglot", path, f"valid ZIP EOCD record at {eocd}"))

    tmpl = layout.metadata.get("tokenizer.chat_template")
    if isinstance(tmpl, str):
        hits = unsafe_jinja_constructs(tmpl)
        if hits:
            findings.append(_err(chk, "unsafe_embedded_chat_template", path, "; ".join(hits)))
    for key, val in layout.metadata.items():
        if key.startswith("tokenizer.chat_template.") and isinstance(val, str):
            hits = unsafe_jinja_constructs(val)
            if hits:
                findings.append(_err(chk, "unsafe_embedded_chat_template", path, f"{key}: {'; '.join(hits)}"))
    return findings


def gguf_embedded_chat_template(path: Path) -> str | None:
    try:
        tmpl = parse_gguf(Path(path)).metadata.get("tokenizer.chat_template")
    except (GGUFFormatError, UnicodeDecodeError, struct.error, OSError):
        return None
    return tmpl if isinstance(tmpl, str) else None


# ------------------------------------------------------------- chat template args


def _extract_flag(argv: Sequence[str], flag: str) -> list[str]:
    vals = []
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            vals.append(argv[i + 1])
        elif tok.startswith(flag + "="):
            vals.append(tok.split("=", 1)[1])
    return vals


def _is_within(path: Path, roots: Iterable[Path]) -> bool:
    rp = path.resolve()
    for root in roots:
        try:
            rp.relative_to(root.resolve())
            return True
        except ValueError:
            continue
    return False


def check_chat_template_args(argv: Sequence[str], *, provenance: str, template_roots: Sequence[Path],
                             template_sha256: str | None = None, subject: str = "launch") -> list[Finding]:
    """Community GGUFs must be served with a repo-owned --chat-template-file."""
    chk = "chat_template_file"
    findings: list[Finding] = []
    vals = _extract_flag(argv, "--chat-template-file")
    if "--chat-template" in argv or any(a.startswith("--chat-template=") for a in argv):
        findings.append(_err(chk, "inline_chat_template", subject,
                             "inline --chat-template bypasses repo-owned template file"))
    if len(vals) > 1:
        findings.append(_err(chk, "ambiguous_chat_template_file", subject, f"flag given {len(vals)} times"))
    if not vals:
        if provenance != "repo":
            findings.append(_err(chk, "missing_chat_template_file", subject,
                                 f"{provenance} GGUF launched without --chat-template-file (embedded template trusted)"))
        return findings
    tpath = Path(vals[-1])
    if not tpath.is_file():
        findings.append(_err(chk, "chat_template_file_missing", subject, f"{tpath} does not exist"))
        return findings
    if not template_roots or not _is_within(tpath, template_roots):
        findings.append(_err(chk, "chat_template_not_repo_owned", subject,
                             f"{tpath} outside repo-owned roots {[str(r) for r in template_roots]}"))
    if template_sha256 is not None:
        actual = sha256_file(tpath)
        if actual != template_sha256.lower():
            findings.append(_err(chk, "chat_template_sha256_mismatch", subject,
                                 f"expected {template_sha256.lower()} got {actual}"))
    try:
        hits = unsafe_jinja_constructs(tpath.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        hits = ["non_utf8_template"]
    if hits:
        findings.append(_err(chk, "unsafe_chat_template_file", subject, "; ".join(hits)))
    return findings


# ------------------------------------------------------------------ HF loads (AST)


def _const(node: ast.AST | None) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    return _MISSING


_MISSING = object()


def _call_name(node: ast.Call) -> str:
    f = node.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return "<call>"


def scan_hf_loads_source(source: str, filename: str = "<src>") -> tuple[list[Finding], int]:
    """Return (findings, n_trust_remote_code_calls) for one Python source."""
    chk = "hf_revision_pin"
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return [_warn(chk, "unparseable_source", filename, str(exc))], 0
    findings: list[Finding] = []
    n_trc = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        kw = {k.arg: k.value for k in node.keywords if k.arg}
        has_splat = any(k.arg is None for k in node.keywords)
        if "trust_remote_code" not in kw:
            if has_splat and _call_name(node) in ("from_pretrained", "pipeline", "load_dataset"):
                findings.append(_warn(chk, "opaque_kwargs", f"{filename}:{node.lineno}",
                                      f"{_call_name(node)}(**kwargs) may hide trust_remote_code"))
            continue
        trc = _const(kw["trust_remote_code"])
        if trc is False or trc is None:
            continue
        n_trc += 1
        where = f"{filename}:{node.lineno}"
        name = _call_name(node)
        if trc is not True:
            findings.append(_err(chk, "dynamic_trust_remote_code", where,
                                 f"{name}: trust_remote_code is non-literal; must be pinned statically"))
        rev = _const(kw.get("revision"))
        if rev is _MISSING or not isinstance(rev, str):
            findings.append(_err(chk, "unpinned_revision", where,
                                 f"{name}: trust_remote_code=True without literal revision=<40-hex sha>"))
        elif not SHA40_RE.match(rev):
            findings.append(_err(chk, "revision_not_commit_sha", where,
                                 f"{name}: revision={rev!r} is not a 40-hex commit sha"))
        if _const(kw.get("use_safetensors")) is not True:
            findings.append(_err(chk, "safetensors_not_enforced", where,
                                 f"{name}: trust_remote_code=True requires use_safetensors=True"))
        cr = kw.get("code_revision")
        if cr is not None:
            crv = _const(cr)
            if not (isinstance(crv, str) and SHA40_RE.match(crv)):
                findings.append(_err(chk, "code_revision_not_commit_sha", where,
                                     f"{name}: code_revision must be a 40-hex commit sha"))
    return findings, n_trc


def parse_version(text: str) -> tuple[int, ...] | None:
    m = re.match(r"^\s*(\d+)\.(\d+)", text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def installed_torch_version() -> str | None:
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:  # pragma: no cover
        return None
    try:
        return version("torch")
    except PackageNotFoundError:
        return None


def check_torch_version(torch_version: str | None) -> list[Finding]:
    chk = "torch_version"
    parsed = parse_version(torch_version) if torch_version else None
    if parsed is None:
        return [_err(chk, "torch_version_unknown", torch_version or "torch",
                     "trust_remote_code loads present but torch version unknown (need >=2.6)")]
    if parsed < MIN_TORCH:
        return [_err(chk, "torch_too_old", torch_version,
                     "torch < 2.6 lacks weights_only=True default for torch.load (CVE-2025-32434)")]
    return []


# ------------------------------------------------------- unpinned remote artifacts


def _url_findings(url: str, where: str) -> list[Finding]:
    chk = "unpinned_artifact"
    out: list[Finding] = []
    low = url.lower()
    if low.rstrip("/").endswith("reproduce.json") or "reproduce.json?" in low:
        out.append(_err(chk, "remote_reproduce_json", where, f"community reproduce.json reference: {url}"))
        return out
    if "optuna" in low and REMOTE_ARTIFACT_EXT_RE.search(low):
        out.append(_err(chk, "remote_optuna_checkpoint", where, f"remote Optuna checkpoint: {url}"))
        return out
    m = HF_RESOLVE_RE.search(url)
    if m:
        if not SHA40_RE.match(m.group(1)):
            out.append(_err(chk, "hf_url_unpinned", where, f"HF URL pinned to ref {m.group(1)!r}, not a commit sha"))
    elif REMOTE_ARTIFACT_EXT_RE.search(low):
        out.append(_warn(chk, "remote_artifact_unverified", where,
                         f"remote model artifact without content pin: {url}"))
    return out


def scan_unpinned_artifacts(paths: Sequence[Path]) -> list[Finding]:
    chk = "unpinned_artifact"
    findings: list[Finding] = []
    for root in paths:
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for f in files:
            if any(part in (".git", ".venv", "__pycache__", "node_modules") for part in f.parts):
                continue
            if f.name.lower() in COMMUNITY_ARTIFACT_NAMES:
                findings.append(_err(chk, "community_reproduce_json", f, "community reproduce.json is banned"))
                continue
            if OPTUNA_NAME_RE.search(f.name):
                findings.append(_err(chk, "optuna_checkpoint", f, "Optuna study/checkpoint artifacts are banned"))
                continue
            if f.suffix not in (".py", ".json", ".yaml", ".yml", ".toml", ".sh", ".md", ".txt", ".cfg"):
                continue
            try:
                text = f.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                for url in URL_RE.findall(line):
                    findings.extend(_url_findings(url, f"{f}:{lineno}"))
                if re.search(r"optuna\.(?:load_study|copy_study)\s*\(", line) and re.search(
                        r"storage\s*=\s*['\"](?:https?|postgresql|mysql)", line):
                    findings.append(_err(chk, "remote_optuna_storage", f"{f}:{lineno}",
                                         "Optuna study loaded from remote storage"))
    return findings


def scan_hf_loads(paths: Sequence[Path]) -> tuple[list[Finding], int]:
    findings: list[Finding] = []
    total = 0
    for root in paths:
        files = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for f in files:
            if f.suffix != ".py" or any(p in (".git", ".venv", "__pycache__") for p in f.parts):
                continue
            try:
                src = f.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            fs, n = scan_hf_loads_source(src, str(f))
            findings.extend(fs)
            total += n
    return findings, total


def check_uv_cooldown(pyproject: Path, min_days: int = 7) -> list[Finding]:
    """Advisory: uv exclude-newer cooldown (warning only; documented policy)."""
    chk = "uv_cooldown"
    if not pyproject.is_file():
        return [_warn(chk, "pyproject_missing", pyproject, "cannot verify uv exclude-newer cooldown")]
    text = pyproject.read_text(encoding="utf-8")
    if not re.search(r"^\s*exclude-newer\s*=", text, re.M):
        return [_warn(chk, "uv_exclude_newer_missing", pyproject,
                      f"[tool.uv] exclude-newer not set; policy is a >= {min_days}-day release cooldown")]
    return []


# ----------------------------------------------------------------- manifest driver


def run_manifest(manifest: dict[str, Any], *, base: Path) -> list[Finding]:
    """Manifest schema::

        {"template_roots": ["orchestration/templates"],
         "torch_version": "2.6.0",               # optional; else installed metadata
         "models": [{"path": "m.gguf", "sha256": "<64hex>", "provenance": "community"|"repo",
                     "launch_argv": [...], "chat_template_sha256": "<64hex>"}],
         "hf_loads": [{"repo_id": "org/x", "revision": "<40hex>", "trust_remote_code": true,
                       "use_safetensors": true}],
         "scan_paths": ["src", "scripts"],
         "pyproject": "pyproject.toml"}
    """
    def rel(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else base / pp

    roots = [rel(r) for r in manifest.get("template_roots", [])]
    findings: list[Finding] = []
    for m in manifest.get("models", []):
        mpath = rel(m["path"])
        prov = m.get("provenance", "community")
        if prov not in ("community", "repo"):
            findings.append(_err("manifest", "bad_provenance", mpath, f"provenance {prov!r}"))
            prov = "community"
        findings.extend(gguf_security_gate(mpath, m.get("sha256")))
        argv = [str(a) for a in m.get("launch_argv", [])]
        argv = [str(rel(a)) if i and argv[i - 1] == "--chat-template-file" else a for i, a in enumerate(argv)]
        findings.extend(check_chat_template_args(argv, provenance=prov, template_roots=roots,
                                                 template_sha256=m.get("chat_template_sha256"),
                                                 subject=str(mpath)))
    n_trc = 0
    for i, load in enumerate(manifest.get("hf_loads", [])):
        subj = f"hf_loads[{i}]:{load.get('repo_id', '?')}"
        if not load.get("trust_remote_code"):
            continue
        n_trc += 1
        rev = load.get("revision")
        if not (isinstance(rev, str) and SHA40_RE.match(rev)):
            findings.append(_err("hf_revision_pin", "unpinned_revision", subj,
                                 f"revision={rev!r} must be a 40-hex commit sha"))
        if load.get("use_safetensors") is not True:
            findings.append(_err("hf_revision_pin", "safetensors_not_enforced", subj,
                                 "trust_remote_code=True requires use_safetensors=True"))
    scan = [rel(p) for p in manifest.get("scan_paths", [])]
    if scan:
        fs, n = scan_hf_loads(scan)
        findings.extend(fs)
        n_trc += n
        findings.extend(scan_unpinned_artifacts(scan))
    if n_trc:
        findings.extend(check_torch_version(manifest.get("torch_version") or installed_torch_version()))
    if manifest.get("pyproject"):
        findings.extend(check_uv_cooldown(rel(manifest["pyproject"])))
    return findings


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, help="JSON admission manifest (see run_manifest)")
    ap.add_argument("--gguf", type=Path, action="append", default=[], help="GGUF to gate (repeatable)")
    ap.add_argument("--sha256", action="append", default=[], help="pinned sha256 per --gguf (same order)")
    ap.add_argument("--provenance", choices=("community", "repo"), default="community")
    ap.add_argument("--template-root", type=Path, action="append", default=[])
    ap.add_argument("--chat-template-sha256")
    ap.add_argument("--scan", type=Path, action="append", default=[], help="source/artifact path to scan")
    ap.add_argument("--torch-version")
    ap.add_argument("--pyproject", type=Path)
    ap.add_argument("--json", action="store_true", help="emit JSON report")
    ap.add_argument("launch_argv", nargs=argparse.REMAINDER,
                    help="after '--': launch argv to check for --chat-template-file")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    launch = [a for a in args.launch_argv if a != "--"] if args.launch_argv else []
    if not (args.manifest or args.gguf or args.scan or launch):
        print("supplychain_preflight: nothing to check (use --manifest/--gguf/--scan)", file=sys.stderr)
        return 2
    if args.sha256 and len(args.sha256) != len(args.gguf):
        print("supplychain_preflight: --sha256 count must match --gguf count", file=sys.stderr)
        return 2
    findings: list[Finding] = []
    if args.manifest:
        try:
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"supplychain_preflight: bad manifest: {exc}", file=sys.stderr)
            return 2
        findings.extend(run_manifest(manifest, base=args.manifest.parent))
    for i, g in enumerate(args.gguf):
        findings.extend(gguf_security_gate(g, args.sha256[i] if args.sha256 else None))
    if args.gguf or launch:
        findings.extend(check_chat_template_args(launch, provenance=args.provenance,
                                                 template_roots=args.template_root,
                                                 template_sha256=args.chat_template_sha256))
    if args.scan:
        fs, n = scan_hf_loads(args.scan)
        findings.extend(fs)
        findings.extend(scan_unpinned_artifacts(args.scan))
        if n:
            findings.extend(check_torch_version(args.torch_version or installed_torch_version()))
    if args.pyproject:
        findings.extend(check_uv_cooldown(args.pyproject))
    errors = [f for f in findings if f.is_error]
    if args.json:
        print(json.dumps({"admitted": not errors, "findings": [asdict(f) for f in findings]}, indent=2))
    else:
        for f in findings:
            print(f"[{f.severity.upper()}] {f.check}/{f.code} {f.subject}: {f.detail}")
        print(f"supplychain_preflight: {'ADMITTED' if not errors else 'REFUSED'} "
              f"({len(errors)} error(s), {len(findings) - len(errors)} warning(s))")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
