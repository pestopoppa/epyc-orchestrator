"""Shared GGUF fixture helpers for artifact-integrity tests (no server, no weights)."""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path

TEMPLATE = b"{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"


def _s(b: bytes) -> bytes:
    return struct.pack("<Q", len(b)) + b


def make_gguf(path: Path, *, template: bytes | None = TEMPLATE, version: int = 3, pad_to: int = 0) -> Path:
    """Minimal GGUF: header, KVs (string, uint32, string-array, optional chat_template), zero tensors."""
    kvs: list[bytes] = [
        _s(b"general.architecture") + struct.pack("<I", 8) + _s(b"qwen35"),
        _s(b"general.file_type") + struct.pack("<I", 4) + struct.pack("<I", 7),
        _s(b"tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<IQ", 8, 3) + _s(b"a") + _s(b"bb") + _s(b"ccc"),
    ]
    if template is not None:
        kvs.append(_s(b"tokenizer.chat_template") + struct.pack("<I", 8) + _s(template))
    kvs.append(_s(b"general.name") + struct.pack("<I", 8) + _s(b"fixture"))
    blob = b"GGUF" + struct.pack("<I", version) + struct.pack("<QQ", 0, len(kvs)) + b"".join(kvs)
    with open(path, "wb") as fh:
        fh.write(blob)
        if pad_to > len(blob):
            fh.truncate(pad_to)  # sparse "tensor data": must never be read
    return path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
