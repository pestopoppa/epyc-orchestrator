"""HS-19d.P0 zero-inference preflight for parallel tool calls on ``/v1``.

Pure-Python helpers: a GGUF metadata header reader (no llama.cpp, no GPU), a
tap-record retention audit, and a multi-tool-call response validator.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path
from typing import Any, BinaryIO

_GGUF_MAGIC = b"GGUF"
_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_T_STRING, _T_ARRAY = 8, 9
_MAX_STRING = 64 * 1024 * 1024

# (marker name, pattern) - evidence the template iterates over several tool calls.
_PARALLEL_MARKERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "for_tool_call_in_tool_calls",
        re.compile(r"for\s+\w*tool_call\w*\s+in\s+[\w.\[\]'\"]*tool_calls"),
    ),
    ("tool_calls_loop", re.compile(r"for\s+\w+\s+in\s+[\w.\[\]'\"]*\.tool_calls")),
    ("tool_call_tag_loop", re.compile(r"for\b[^%]*tool_call[^%]*%\}[\s\S]{0,400}<tool_call>")),
)


class GGUFHeaderError(ValueError):
    pass


def _read(fh: BinaryIO, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise GGUFHeaderError("truncated GGUF header")
    return data


def _read_string(fh: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read(fh, 8))
    if length > _MAX_STRING:
        raise GGUFHeaderError("implausible string length")
    return _read(fh, length).decode("utf-8", "replace")


def _read_value(fh: BinaryIO, vtype: int, *, keep: bool) -> Any:
    if vtype in _SCALARS:
        fmt = _SCALARS[vtype]
        (val,) = struct.unpack(fmt, _read(fh, struct.calcsize(fmt)))
        return val
    if vtype == _T_STRING:
        (length,) = struct.unpack("<Q", _read(fh, 8))
        if length > _MAX_STRING:
            raise GGUFHeaderError("implausible string length")
        if keep:
            return _read(fh, length).decode("utf-8", "replace")
        fh.seek(length, 1)
        return None
    if vtype == _T_ARRAY:
        (etype,) = struct.unpack("<I", _read(fh, 4))
        (count,) = struct.unpack("<Q", _read(fh, 8))
        if etype in _SCALARS:
            fh.seek(struct.calcsize(_SCALARS[etype]) * count, 1)
        else:
            for _ in range(count):
                _read_value(fh, etype, keep=False)
        return None
    raise GGUFHeaderError(f"unknown GGUF value type {vtype}")


def read_gguf_chat_template(gguf_path: str | Path) -> str | None:
    """Return ``tokenizer.chat_template`` by walking the KV header only."""
    with open(gguf_path, "rb") as fh:
        if _read(fh, 4) != _GGUF_MAGIC:
            raise GGUFHeaderError("not a GGUF file")
        (version,) = struct.unpack("<I", _read(fh, 4))
        if version < 2:
            raise GGUFHeaderError(f"unsupported GGUF version {version}")
        _tensor_count, kv_count = struct.unpack("<QQ", _read(fh, 16))
        for _ in range(kv_count):
            key = _read_string(fh)
            (vtype,) = struct.unpack("<I", _read(fh, 4))
            value = _read_value(fh, vtype, keep=key == "tokenizer.chat_template")
            if key == "tokenizer.chat_template":
                return value if isinstance(value, str) else None
    return None


def probe_gguf_parallel_tool_calls_support(gguf_path: str | Path) -> dict[str, Any]:
    """Zero-inference check that a GGUF chat template loops over ``tool_calls``."""
    template = read_gguf_chat_template(gguf_path)
    matched = [name for name, pat in _PARALLEL_MARKERS if template and pat.search(template)]
    return {
        "path": str(gguf_path),
        "has_chat_template": bool(template),
        "supports_parallel_tool_calls": bool(matched),
        "matched_markers": matched,
        "template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest()
        if template
        else None,
    }


def _tool_calls_of(record: dict[str, Any]) -> list[Any]:
    for holder in (record, record.get("message"), record.get("response")):
        if isinstance(holder, dict) and isinstance(holder.get("tool_calls"), list):
            return holder["tool_calls"]
    return []


def _parts_of(record: dict[str, Any]) -> list[Any]:
    parts = record.get("parts")
    return parts if isinstance(parts, list) else []


def audit_tap_tool_call_retention(tap_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Check tap records keep ``tool_calls`` (id/name/arguments) and count ``task`` parts."""
    retained = dropped = task_parts = records_with_calls = 0
    problems: list[dict[str, Any]] = []
    per_message: list[dict[str, int]] = []
    for idx, rec in enumerate(tap_records):
        if not isinstance(rec, dict):
            continue
        n_task = sum(1 for p in _parts_of(rec) if isinstance(p, dict) and p.get("type") == "task")
        task_parts += n_task
        calls = _tool_calls_of(rec)
        if n_task or calls:
            per_message.append({"record": idx, "task_parts": n_task, "tool_calls": len(calls)})
        if calls:
            records_with_calls += 1
        for ci, call in enumerate(calls):
            fn = (
                call.get("function")
                if isinstance(call, dict) and isinstance(call.get("function"), dict)
                else {}
            )
            args = fn.get("arguments")
            missing = [
                f
                for f, ok in (
                    ("id", isinstance(call, dict) and bool(call.get("id"))),
                    ("function.name", bool(fn.get("name"))),
                    ("function.arguments", isinstance(args, str) and bool(args)),
                )
                if not ok
            ]
            if not missing and isinstance(args, str):
                try:
                    json.loads(args)
                except ValueError:
                    missing.append("function.arguments(truncated_json)")
            if missing:
                dropped += 1
                problems.append({"record": idx, "call": ci, "missing": missing})
            else:
                retained += 1
        if n_task and len(calls) < n_task:
            problems.append({"record": idx, "call": None, "missing": ["tool_calls_for_task_parts"]})
    return {
        "records": len(tap_records),
        "records_with_tool_calls": records_with_calls,
        "task_parts": task_parts,
        "retained_tool_calls": retained,
        "dropped_tool_calls": dropped,
        "per_message": per_message,
        "problems": problems,
        "join_ready": bool(retained) and not problems,
    }


def _validate_calls(calls: list[dict[str, Any]], *, min_calls: int) -> dict[str, Any]:
    ids = [c.get("id") for c in calls]
    names = [c.get("name") for c in calls]
    issues: list[str] = []
    if len(calls) < min_calls:
        issues.append(f"expected >={min_calls} tool calls, got {len(calls)}")
    if any(not i for i in ids) or len(set(ids)) != len(ids):
        issues.append("tool call ids missing or not distinct")
    if any(not n for n in names):
        issues.append("tool call name missing")
    for c in calls:
        try:
            json.loads(c.get("arguments") or "")
        except ValueError:
            issues.append(f"arguments not valid JSON for {c.get('id')}")
    return {"ok": not issues, "count": len(calls), "calls": calls, "issues": issues}


def extract_multi_tool_calls(response_payload: Any, *, min_calls: int = 2) -> dict[str, Any]:
    """Validate multi-call ``/v1`` output: a JSON body or a list of SSE chunk dicts.

    Returns ``{ok, mode, count, calls[{index,id,name,arguments}], issues}``.
    """
    if isinstance(response_payload, dict):
        mode = "non_stream"
        msg = ((response_payload.get("choices") or [{}])[0] or {}).get("message") or {}
        calls = [
            {
                "index": i,
                "id": tc.get("id"),
                "name": (tc.get("function") or {}).get("name"),
                "arguments": (tc.get("function") or {}).get("arguments"),
            }
            for i, tc in enumerate(msg.get("tool_calls") or [])
        ]
    else:
        mode = "stream"
        acc: dict[int, dict[str, Any]] = {}
        for chunk in response_payload or []:
            for choice in (chunk or {}).get("choices") or []:
                for tc in (choice.get("delta") or {}).get("tool_calls") or []:
                    slot = acc.setdefault(
                        int(tc.get("index", 0)), {"id": None, "name": "", "arguments": ""}
                    )
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    slot["arguments"] += fn.get("arguments") or ""
        calls = [{"index": i, **acc[i]} for i in sorted(acc)]
    report = _validate_calls(calls, min_calls=min_calls)
    report["mode"] = mode
    return report
