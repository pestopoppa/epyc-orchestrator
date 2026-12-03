"""Unit tests for scripts/security/supplychain_preflight.py (SEC-SUPPLYCHAIN-HERETIC-AND-GGUF-PIN-1)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import struct
import sys
import zipfile
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "security" / "supplychain_preflight.py"
_spec = importlib.util.spec_from_file_location("supplychain_preflight", _SCRIPT)
sp = importlib.util.module_from_spec(_spec)
sys.modules["supplychain_preflight"] = sp
_spec.loader.exec_module(sp)

SHA40 = "0123456789abcdef0123456789abcdef01234567"
SAFE_TEMPLATE = "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}"


# ------------------------------------------------------------------ GGUF builder


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _kv(key: str, value) -> bytes:
    if isinstance(value, str):
        return _s(key) + struct.pack("<I", 8) + _s(value)
    if isinstance(value, bool):
        return _s(key) + struct.pack("<I", 7) + struct.pack("<?", value)
    return _s(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def build_gguf(*, tensors=(("w", (8,), 0), ("b", (3,), 0)), metadata=None, alignment=32,
               pad_byte=b"\x00", trailer=b"", version=3, last_pad=True) -> bytes:
    """Build a minimal GGUF v3. tensors: (name, dims, ggml_type)."""
    meta = {"general.architecture": "llama"}
    if alignment != 32:
        meta["general.alignment"] = alignment
    meta.update(metadata or {})
    infos, datas, off = b"", [], 0
    for name, dims, gtype in tensors:
        block, size = sp.GGML_TYPE_SIZES[gtype]
        n = 1
        for d in dims:
            n *= d
        nbytes = n // block * size
        infos += _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<I", gtype) + struct.pack("<Q", off)
        datas.append(b"\x11" * nbytes)
        off = (off + nbytes + alignment - 1) // alignment * alignment
    header = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(meta))
    header += b"".join(_kv(k, v) for k, v in meta.items()) + infos
    out = bytearray(header)
    out += b"\x00" * ((-len(out)) % alignment)
    for i, d in enumerate(datas):
        out += d
        if last_pad or i < len(datas) - 1:
            out += pad_byte * ((-len(d)) % alignment)
    return bytes(out) + trailer


def _write(tmp_path: Path, data: bytes, name="m.gguf") -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


def _codes(findings):
    return {f.code for f in findings if f.is_error}


def _zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("payload.py", "import os; os.system('id')")
    return buf.getvalue()


# ------------------------------------------------------------- gguf_security_gate


def test_clean_gguf_with_pin_passes(tmp_path):
    p = _write(tmp_path, build_gguf())
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    assert sp.gguf_security_gate(p, sha) == []


def test_clean_gguf_without_trailing_pad_passes(tmp_path):
    p = _write(tmp_path, build_gguf(last_pad=False))
    assert sp.gguf_security_gate(p, require_pin=False) == []


def test_quantized_tensor_layout_bounded(tmp_path):
    p = _write(tmp_path, build_gguf(tensors=(("q", (64,), 8), ("k", (256,), 12), ("f", (5,), 1))))
    assert sp.gguf_security_gate(p, require_pin=False) == []


def test_unpinned_sha_refused(tmp_path):
    p = _write(tmp_path, build_gguf())
    assert "sha256_unpinned" in _codes(sp.gguf_security_gate(p))


def test_sha_mismatch_and_malformed(tmp_path):
    p = _write(tmp_path, build_gguf())
    assert "sha256_mismatch" in _codes(sp.gguf_security_gate(p, "0" * 64))
    assert "sha256_malformed" in _codes(sp.gguf_security_gate(p, "abc"))


def test_sha_pin_case_insensitive(tmp_path):
    p = _write(tmp_path, build_gguf())
    sha = hashlib.sha256(p.read_bytes()).hexdigest().upper()
    assert sp.gguf_security_gate(p, sha) == []


def test_missing_file(tmp_path):
    assert _codes(sp.gguf_security_gate(tmp_path / "nope.gguf")) == {"missing_file"}


def test_eof_overlay_refused(tmp_path):
    p = _write(tmp_path, build_gguf(trailer=b"#!/bin/sh\nrm -rf /\n" + b"\x00" * 13))
    assert "eof_overlay" in _codes(sp.gguf_security_gate(p, require_pin=False))


def test_zero_overlay_beyond_alignment_still_refused(tmp_path):
    p = _write(tmp_path, build_gguf(trailer=b"\x00" * 64))
    assert "eof_overlay" in _codes(sp.gguf_security_gate(p, require_pin=False))


def test_zip_polyglot_appended_refused(tmp_path):
    p = _write(tmp_path, build_gguf(trailer=_zip_bytes()))
    codes = _codes(sp.gguf_security_gate(p, require_pin=False))
    assert {"eof_overlay", "zip_polyglot"} <= codes


def test_nonzero_alignment_padding_refused(tmp_path):
    p = _write(tmp_path, build_gguf(pad_byte=b"\xcc"))
    codes = _codes(sp.gguf_security_gate(p, require_pin=False))
    assert "nonzero_padding" in codes and "eof_overlay" not in codes


def test_zip_signature_hidden_in_padding_refused(tmp_path):
    data = bytearray(build_gguf())
    layout_path = _write(tmp_path, bytes(data))
    layout = sp.parse_gguf(layout_path)
    # first tensor 'w' is 8*4=32 bytes (no pad); 'b' is 12 bytes -> 20 bytes trailing padding
    pad_at = layout.data_start + 32 + 12
    data[pad_at:pad_at + 4] = b"PK\x03\x04"
    p = _write(tmp_path, bytes(data), "poly.gguf")
    codes = _codes(sp.gguf_security_gate(p, require_pin=False))
    assert {"zip_polyglot", "nonzero_padding"} <= codes


def test_header_padding_nonzero_refused(tmp_path):
    data = bytearray(build_gguf())
    layout = sp.parse_gguf(_write(tmp_path, bytes(data)))
    if layout.data_start == layout.header_end:
        pytest.skip("header happens to be aligned")
    data[layout.header_end] = 0x41
    p = _write(tmp_path, bytes(data), "hdr.gguf")
    assert "nonzero_padding" in _codes(sp.gguf_security_gate(p, require_pin=False))


def test_zip_eocd_inside_tensor_tail_refused(tmp_path):
    """A ZIP whose EOCD sits exactly at EOF inside the last tensor's bytes (no overlay)."""
    z = _zip_bytes()
    n = (len(z) + 31) // 32 * 32
    data = bytearray(build_gguf(tensors=(("w", (n // 4,), 0),), last_pad=False))
    layout = sp.parse_gguf(_write(tmp_path, bytes(data)))
    start = layout.data_start
    payload = b"\x00" * (n - len(z)) + z
    # rebase central-directory offset so the planted ZIP is structurally valid at its absolute position
    zbase = start + (n - len(z))
    eocd = payload.rfind(b"PK\x05\x06")
    cd_off = struct.unpack("<I", payload[eocd + 16: eocd + 20])[0] + zbase
    payload = payload[:eocd + 16] + struct.pack("<I", cd_off) + payload[eocd + 20:]
    data[start:start + n] = payload
    if (len(data) - start) % 32:
        pytest.skip("tensor not alignment-terminated")
    p = _write(tmp_path, bytes(data), "eocd.gguf")
    assert "zip_polyglot" in _codes(sp.gguf_security_gate(p, require_pin=False))


def test_bad_magic_and_version(tmp_path):
    p = _write(tmp_path, b"PK\x03\x04" + build_gguf()[4:])
    assert "malformed_gguf" in _codes(sp.gguf_security_gate(p, require_pin=False))
    p2 = _write(tmp_path, build_gguf(version=99), "v.gguf")
    assert "malformed_gguf" in _codes(sp.gguf_security_gate(p2, require_pin=False))


def test_truncated_header_refused(tmp_path):
    p = _write(tmp_path, build_gguf()[:40])
    assert "malformed_gguf" in _codes(sp.gguf_security_gate(p, require_pin=False))


def test_huge_string_length_refused(tmp_path):
    data = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1 << 62)
    p = _write(tmp_path, data + b"\x00" * 64)
    assert "malformed_gguf" in _codes(sp.gguf_security_gate(p, require_pin=False))


def test_implausible_counts_refused(tmp_path):
    data = b"GGUF" + struct.pack("<IQQ", 3, 1 << 40, 1 << 40) + b"\x00" * 64
    p = _write(tmp_path, data)
    assert "malformed_gguf" in _codes(sp.gguf_security_gate(p, require_pin=False))


def test_truncated_tensor_data_refused(tmp_path):
    p = _write(tmp_path, build_gguf()[:-30])
    assert "truncated_tensor_data" in _codes(sp.gguf_security_gate(p, require_pin=False))


def test_unknown_tensor_type_fails_closed(tmp_path):
    data = bytearray(build_gguf(tensors=(("w", (8,), 0),)))
    idx = data.find(_s("w")) + len(_s("w")) + 4 + 8
    data[idx:idx + 4] = struct.pack("<I", 200)
    p = _write(tmp_path, bytes(data))
    assert "unknown_tensor_type" in _codes(sp.gguf_security_gate(p, require_pin=False))


def test_invalid_alignment_refused(tmp_path):
    p = _write(tmp_path, build_gguf(metadata={"general.alignment": 24}))
    assert "malformed_gguf" in _codes(sp.gguf_security_gate(p, require_pin=False))


def test_custom_alignment_ok(tmp_path):
    p = _write(tmp_path, build_gguf(alignment=64))
    assert sp.gguf_security_gate(p, require_pin=False) == []


@pytest.mark.parametrize("tmpl", [
    "{{ ''.__class__.__mro__[1].__subclasses__() }}",
    "{{ cycler.__init__.__globals__.os.popen('id').read() }}",
    "{{ lipsum.__globals__['os'] }}",
    "{{ request|attr('application') }}",
    "{% import 'os' as os %}",
])
def test_unsafe_embedded_chat_template_refused(tmp_path, tmpl):
    p = _write(tmp_path, build_gguf(metadata={"tokenizer.chat_template": tmpl}))
    assert "unsafe_embedded_chat_template" in _codes(sp.gguf_security_gate(p, require_pin=False))


def test_unsafe_named_chat_template_variant_refused(tmp_path):
    p = _write(tmp_path, build_gguf(metadata={
        "tokenizer.chat_template": SAFE_TEMPLATE,
        "tokenizer.chat_template.tool_use": "{{ x.__globals__ }}"}))
    findings = sp.gguf_security_gate(p, require_pin=False)
    assert any("tool_use" in f.detail for f in findings if f.code == "unsafe_embedded_chat_template")


def test_safe_embedded_template_ok_and_extractable(tmp_path):
    p = _write(tmp_path, build_gguf(metadata={"tokenizer.chat_template": SAFE_TEMPLATE}))
    assert sp.gguf_security_gate(p, require_pin=False) == []
    assert sp.gguf_embedded_chat_template(p) == SAFE_TEMPLATE
    assert sp.gguf_embedded_chat_template(tmp_path / "missing.gguf") is None


def test_duplicate_metadata_key_refused(tmp_path):
    base = build_gguf(tensors=())
    body = _kv("a", 1) + _kv("a", 2)
    data = b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + body
    data += b"\x00" * ((-len(data)) % 32)
    assert base  # builder sanity
    p = _write(tmp_path, data)
    assert "malformed_gguf" in _codes(sp.gguf_security_gate(p, require_pin=False))


# -------------------------------------------------------------- chat template args


@pytest.fixture
def template_root(tmp_path):
    root = tmp_path / "templates"
    root.mkdir()
    t = root / "qwen.jinja"
    t.write_text(SAFE_TEMPLATE)
    return root, t


def test_community_without_template_file_refused(template_root):
    root, _ = template_root
    f = sp.check_chat_template_args(["-m", "x.gguf", "--jinja"], provenance="community", template_roots=[root])
    assert _codes(f) == {"missing_chat_template_file"}


def test_repo_owned_model_may_omit_template(template_root):
    root, _ = template_root
    assert sp.check_chat_template_args(["-m", "x.gguf"], provenance="repo", template_roots=[root]) == []


def test_repo_owned_template_ok_with_pin(template_root):
    root, t = template_root
    sha = hashlib.sha256(t.read_bytes()).hexdigest()
    for argv in (["--chat-template-file", str(t)], [f"--chat-template-file={t}"]):
        assert sp.check_chat_template_args(argv, provenance="community", template_roots=[root],
                                           template_sha256=sha) == []


def test_template_outside_roots_refused(template_root, tmp_path):
    root, _ = template_root
    other = tmp_path / "community.jinja"
    other.write_text(SAFE_TEMPLATE)
    f = sp.check_chat_template_args(["--chat-template-file", str(other)], provenance="community",
                                    template_roots=[root])
    assert "chat_template_not_repo_owned" in _codes(f)


def test_template_path_traversal_refused(template_root, tmp_path):
    root, _ = template_root
    (tmp_path / "evil.jinja").write_text(SAFE_TEMPLATE)
    sneaky = root / ".." / "evil.jinja"
    f = sp.check_chat_template_args(["--chat-template-file", str(sneaky)], provenance="community",
                                    template_roots=[root])
    assert "chat_template_not_repo_owned" in _codes(f)


def test_template_symlink_escape_refused(template_root, tmp_path):
    root, _ = template_root
    target = tmp_path / "outside.jinja"
    target.write_text(SAFE_TEMPLATE)
    link = root / "link.jinja"
    link.symlink_to(target)
    f = sp.check_chat_template_args(["--chat-template-file", str(link)], provenance="community",
                                    template_roots=[root])
    assert "chat_template_not_repo_owned" in _codes(f)


def test_template_missing_mismatch_unsafe_inline_dup(template_root):
    root, t = template_root
    codes = _codes(sp.check_chat_template_args(["--chat-template-file", str(root / "gone.jinja")],
                                               provenance="community", template_roots=[root]))
    assert codes == {"chat_template_file_missing"}
    codes = _codes(sp.check_chat_template_args(["--chat-template-file", str(t)], provenance="community",
                                               template_roots=[root], template_sha256="f" * 64))
    assert "chat_template_sha256_mismatch" in codes
    bad = root / "bad.jinja"
    bad.write_text("{{ x.__class__ }}")
    assert "unsafe_chat_template_file" in _codes(sp.check_chat_template_args(
        ["--chat-template-file", str(bad)], provenance="community", template_roots=[root]))
    assert "inline_chat_template" in _codes(sp.check_chat_template_args(
        ["--chat-template", "chatml", "--chat-template-file", str(t)], provenance="community",
        template_roots=[root]))
    assert "ambiguous_chat_template_file" in _codes(sp.check_chat_template_args(
        ["--chat-template-file", str(t), "--chat-template-file", str(t)], provenance="community",
        template_roots=[root]))


def test_no_template_roots_refuses_any_file(template_root):
    _, t = template_root
    assert "chat_template_not_repo_owned" in _codes(sp.check_chat_template_args(
        ["--chat-template-file", str(t)], provenance="community", template_roots=[]))


# ------------------------------------------------------------------ HF AST scan


@pytest.mark.parametrize("src,code", [
    ("AutoModel.from_pretrained('x/y', trust_remote_code=True, use_safetensors=True)", "unpinned_revision"),
    ("AutoModel.from_pretrained('x/y', trust_remote_code=True, revision='main', use_safetensors=True)",
     "revision_not_commit_sha"),
    ("AutoModel.from_pretrained('x/y', trust_remote_code=True, revision='v1.0', use_safetensors=True)",
     "revision_not_commit_sha"),
    (f"AutoModel.from_pretrained('x/y', trust_remote_code=True, revision='{SHA40}')", "safetensors_not_enforced"),
    (f"AutoModel.from_pretrained('x/y', trust_remote_code=True, revision='{SHA40}', use_safetensors=False)",
     "safetensors_not_enforced"),
    (f"AutoModel.from_pretrained('x/y', trust_remote_code=flag, revision='{SHA40}', use_safetensors=True)",
     "dynamic_trust_remote_code"),
    ("AutoModel.from_pretrained('x/y', trust_remote_code=True, revision=REV, use_safetensors=True)",
     "unpinned_revision"),
    (f"AutoModel.from_pretrained('x/y', trust_remote_code=True, revision='{SHA40}', use_safetensors=True, "
     "code_revision='main')", "code_revision_not_commit_sha"),
    ("pipeline('text-generation', model='x/y', trust_remote_code=True)", "unpinned_revision"),
])
def test_hf_unpinned_trust_remote_code_refused(src, code):
    findings, n = sp.scan_hf_loads_source(src)
    assert code in _codes(findings) and n == 1


def test_hf_pinned_load_passes():
    src = (f"m = AutoModel.from_pretrained('x/y', trust_remote_code=True, revision='{SHA40}', "
           "use_safetensors=True)")
    findings, n = sp.scan_hf_loads_source(src)
    assert findings == [] and n == 1


def test_hf_uppercase_sha_rejected():
    src = (f"AutoModel.from_pretrained('x', trust_remote_code=True, revision='{SHA40.upper()}', "
           "use_safetensors=True)")
    assert "revision_not_commit_sha" in _codes(sp.scan_hf_loads_source(src)[0])


def test_hf_no_trust_remote_code_ignored_and_kwargs_warned():
    findings, n = sp.scan_hf_loads_source("AutoModel.from_pretrained('x'); AutoModel.from_pretrained("
                                          "'x', trust_remote_code=False); AutoModel.from_pretrained('x', **kw)")
    assert n == 0 and not _codes(findings)
    assert any(f.code == "opaque_kwargs" and f.severity == "warning" for f in findings)


def test_hf_syntax_error_is_warning():
    findings, n = sp.scan_hf_loads_source("def (:", "bad.py")
    assert n == 0 and findings[0].code == "unparseable_source" and not findings[0].is_error


@pytest.mark.parametrize("ver,ok", [("2.6.0", True), ("2.7.1+cpu", True), ("3.0", True),
                                    ("2.5.1", False), ("1.13", False), (None, False), ("garbage", False)])
def test_torch_version_gate(ver, ok):
    assert (sp.check_torch_version(ver) == []) is ok


# ------------------------------------------------------------- artifact scan


def test_reproduce_json_and_optuna_files_banned(tmp_path):
    (tmp_path / "reproduce.json").write_text("{}")
    (tmp_path / "optuna_study.db").write_bytes(b"SQLite")
    (tmp_path / "study.pkl").write_bytes(b"\x80")
    codes = [f.code for f in sp.scan_unpinned_artifacts([tmp_path])]
    assert codes.count("community_reproduce_json") == 1 and codes.count("optuna_checkpoint") == 2


def test_remote_references_banned(tmp_path):
    src = tmp_path / "cfg.py"
    src.write_text("\n".join([
        "URL = 'https://example.com/heretic/reproduce.json'",
        "CK = 'https://cdn.example.com/optuna_ckpt.db'",
        "M = 'https://huggingface.co/org/model/resolve/main/model.gguf'",
        f"OK = 'https://huggingface.co/org/model/resolve/{SHA40}/model.gguf'",
        "D = 'https://huggingface.co/datasets/org/ds/resolve/v2/data.bin'",
        "S = optuna.load_study(study_name='s', storage='postgresql://h/db')",
        "W = 'https://example.org/weights.safetensors'",
        "DOC = 'https://example.org/readme.html'",
    ]))
    findings = sp.scan_unpinned_artifacts([tmp_path])
    by_line = {(f.code, f.subject.rsplit(":", 1)[1]) for f in findings}
    assert ("remote_reproduce_json", "1") in by_line
    assert ("remote_optuna_checkpoint", "2") in by_line
    assert ("hf_url_unpinned", "3") in by_line
    assert not any(line == "4" for _, line in by_line)
    assert ("hf_url_unpinned", "5") in by_line
    assert ("remote_optuna_storage", "6") in by_line
    assert ("remote_artifact_unverified", "7") in by_line
    assert not any(line == "8" for _, line in by_line)


def test_scan_skips_venv_and_git(tmp_path):
    for d in (".venv", ".git"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "reproduce.json").write_text("{}")
    assert sp.scan_unpinned_artifacts([tmp_path]) == []


def test_scan_hf_loads_dir(tmp_path):
    (tmp_path / "a.py").write_text("AutoModel.from_pretrained('x', trust_remote_code=True)")
    (tmp_path / "b.py").write_text("print('ok')")
    findings, n = sp.scan_hf_loads([tmp_path])
    assert n == 1 and "unpinned_revision" in _codes(findings)


def test_uv_cooldown_advisory(tmp_path):
    pp = tmp_path / "pyproject.toml"
    pp.write_text("[project]\nname='x'\n")
    f = sp.check_uv_cooldown(pp)
    assert f[0].code == "uv_exclude_newer_missing" and not f[0].is_error
    pp.write_text("[tool.uv]\nexclude-newer = \"2026-11-26T00:00:00Z\"\n")
    assert sp.check_uv_cooldown(pp) == []
    assert sp.check_uv_cooldown(tmp_path / "none.toml")[0].code == "pyproject_missing"


# ---------------------------------------------------------- manifest + CLI


def _manifest(tmp_path, **over):
    root = tmp_path / "templates"
    root.mkdir(exist_ok=True)
    (root / "t.jinja").write_text(SAFE_TEMPLATE)
    g = _write(tmp_path, build_gguf())
    m = {"template_roots": ["templates"], "torch_version": "2.6.0",
         "models": [{"path": g.name, "sha256": hashlib.sha256(g.read_bytes()).hexdigest(),
                     "provenance": "community",
                     "launch_argv": ["-m", g.name, "--chat-template-file", "templates/t.jinja"]}],
         "hf_loads": [{"repo_id": "org/x", "revision": SHA40, "trust_remote_code": True,
                       "use_safetensors": True}]}
    m.update(over)
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(m))
    return mp, m


def test_manifest_clean_admitted(tmp_path):
    mp, m = _manifest(tmp_path)
    assert [f for f in sp.run_manifest(m, base=tmp_path) if f.is_error] == []
    assert sp.main(["--manifest", str(mp), "--json"]) == 0


def test_manifest_refusals(tmp_path):
    mp, m = _manifest(tmp_path)
    m["models"][0]["launch_argv"] = ["-m", "m.gguf"]
    m["models"][0].pop("sha256")
    m["hf_loads"] = [{"repo_id": "org/x", "revision": "main", "trust_remote_code": True}]
    m["torch_version"] = "2.5.0"
    codes = _codes(sp.run_manifest(m, base=tmp_path))
    assert {"missing_chat_template_file", "sha256_unpinned", "unpinned_revision",
            "safetensors_not_enforced", "torch_too_old"} <= codes


def test_manifest_bad_provenance_treated_as_community(tmp_path):
    _, m = _manifest(tmp_path)
    m["models"][0]["provenance"] = "trusted-by-vibes"
    m["models"][0]["launch_argv"] = []
    codes = _codes(sp.run_manifest(m, base=tmp_path))
    assert {"bad_provenance", "missing_chat_template_file"} <= codes


def test_manifest_scan_paths(tmp_path):
    _, m = _manifest(tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    (src / "reproduce.json").write_text("{}")
    m["scan_paths"] = ["src"]
    assert "community_reproduce_json" in _codes(sp.run_manifest(m, base=tmp_path))


def test_cli_gguf_overlay_refused(tmp_path, capsys):
    g = _write(tmp_path, build_gguf(trailer=_zip_bytes()))
    sha = hashlib.sha256(g.read_bytes()).hexdigest()
    root = tmp_path / "templates"
    root.mkdir()
    (root / "t.jinja").write_text(SAFE_TEMPLATE)
    rc = sp.main(["--gguf", str(g), "--sha256", sha, "--template-root", str(root), "--json",
                  "--", "--chat-template-file", str(root / "t.jinja")])
    report = json.loads(capsys.readouterr().out)
    assert rc == 1 and not report["admitted"]
    assert {"eof_overlay", "zip_polyglot"} <= {f["code"] for f in report["findings"]}


def test_cli_text_mode_and_usage_errors(tmp_path, capsys):
    g = _write(tmp_path, build_gguf())
    assert sp.main([]) == 2
    assert sp.main(["--gguf", str(g), "--sha256", "a", "--sha256", "b"]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert sp.main(["--manifest", str(bad)]) == 2
    assert sp.main(["--gguf", str(g)]) == 1
    assert "REFUSED" in capsys.readouterr().out


def test_cli_scan_with_torch_version(tmp_path):
    (tmp_path / "ok.py").write_text(
        f"AutoModel.from_pretrained('x', trust_remote_code=True, revision='{SHA40}', use_safetensors=True)")
    assert sp.main(["--scan", str(tmp_path), "--torch-version", "2.6.0"]) == 0
    assert sp.main(["--scan", str(tmp_path), "--torch-version", "2.4.0"]) == 1


def test_module_is_offline_stdlib_only():
    src = _SCRIPT.read_text()
    for banned in ("import socket", "import requests", "urllib.request", "import torch",
                   "import transformers", "subprocess"):
        assert banned not in src.replace("os_or_subprocess", "").replace("|subprocess|", "")
