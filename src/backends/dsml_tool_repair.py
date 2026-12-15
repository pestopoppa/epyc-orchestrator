"""Recover tool_calls mangled by llama-server's DSML parser (fullwidth bar ｜)."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

_MARK = ("DSML", "UNK_BYTE_0xefbd9c")
# Any DSML tag-ish noise: "[UNK_BYTE_0xefbd9c｜DSML｜]", "｜DSML｜", "DSML"
_NOISE = r"(?:\[UNK_BYTE_0xefbd9c｜DSML｜\]|｜DSML｜|\|DSML\|)"
_SEP = rf"(?:{_NOISE}|DSML)*"
_CLOSE_CALLS = re.compile(rf"</{_SEP}\s*calls\s*>")
_CLOSE_INVOKE = re.compile(rf"</{_SEP}\s*invoke\s*>")
_INVOKE = re.compile(rf"<{_SEP}\s*invoke\s+name=\\*\"([^\"\\]+)\\*\"\s*>")
_PARAM = re.compile(
    rf"<{_SEP}\s*parameter\s+name=\\*\"([^\"\\]+)\\*\"(?:\s+string=\\*\"(true|false)\\*\")?\s*>"
    rf"(.*?)</{_SEP}\s*parameter\s*>",
    re.S,
)
_FIRST = re.compile(r'^\s*\{\s*"([^"]+)"\s*:\s*(.*?)\s*</', re.S)


def _bad(args: Any) -> bool:
    if not isinstance(args, str):
        return False
    try:
        return not isinstance(json.loads(args), dict)
    except ValueError:
        return True


def _has_mark(args: str) -> bool:
    return any(m in args for m in _MARK)


def _unescape_json_fragment(v: str) -> str:
    if "\\" not in v:
        return v
    try:
        return json.loads(f'"{v}"')
    except ValueError:
        return v.replace('\\"', '"').replace("\\n", "\n").replace("\\t", "\t")


def _val(v: str, is_str: str | None) -> Any:
    cand = v.strip("\n") if is_str != "true" else v
    if is_str != "true":
        try:
            return json.loads(cand)
        except ValueError:
            pass
    unesc = _unescape_json_fragment(cand)
    if is_str != "true" and unesc != cand:
        try:
            return json.loads(unesc)
        except ValueError:
            pass
    return unesc


def _params(block: str) -> dict[str, Any]:
    return {m.group(1): _val(m.group(3), m.group(2)) for m in _PARAM.finditer(block)}


def _repair_one(tc: dict[str, Any]) -> list[dict[str, Any]]:
    fn = tc.get("function") or {}
    name, raw = fn.get("name"), fn.get("arguments") or ""
    m = _CLOSE_CALLS.search(raw)
    if m:
        raw = raw[: m.start()]
    # first invoke: everything before first </invoke>
    ci = _CLOSE_INVOKE.search(raw)
    first, rest = (raw[: ci.start()], raw[ci.end():]) if ci else (raw, "")
    args: dict[str, Any] = {}
    fm = _FIRST.match(first)
    if fm:
        k, v = fm.group(1), fm.group(2)
        if v.startswith('"'):
            args[k] = _unescape_json_fragment(v[1:])
        else:
            args[k] = _val(v, None)
    args.update(_params(first))
    out: list[dict[str, Any]] = []
    base_id = tc.get("id") or uuid.uuid4().hex
    if args:  # fail closed: no positive parse evidence -> drop, never invent {}
        out.append({"id": base_id, "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    # parallel invokes
    invs = list(_INVOKE.finditer(rest))
    for i, im in enumerate(invs):
        end = invs[i + 1].start() if i + 1 < len(invs) else len(rest)
        blk = rest[im.end():end]
        ce = _CLOSE_INVOKE.search(blk)
        if ce:
            blk = blk[: ce.start()]
        pa = _params(blk)
        if not pa:
            continue
        out.append({"id": f"{base_id}_{i + 1}", "type": "function",
                    "function": {"name": im.group(1),
                                 "arguments": json.dumps(pa, ensure_ascii=False)}})
    return out


def repair_dsml_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """Repair malformed DSML tool_calls; returns input unchanged if all are clean."""
    if not any(
        isinstance(tc, dict)
        and isinstance(tc.get("function"), dict)
        and _bad(tc["function"].get("arguments"))
        and _has_mark(tc["function"]["arguments"])
        for tc in tool_calls
    ):
        return tool_calls
    result: list[dict] = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict) and _bad(fn.get("arguments")) and _has_mark(fn["arguments"]):
            cands = _repair_one(tc)
        else:
            cands = [tc]
        result.extend(cands)
    return result
