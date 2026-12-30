"""Code extraction and error classification utilities."""

from __future__ import annotations

import ast
import functools
import hashlib
import json
import logging
import re
import threading
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from src.escalation import ErrorCategory

_log = logging.getLogger(__name__)

# Regex matching OpenAI-format tool_call JSON objects.  The model sometimes
# emits these instead of the REPL ``CALL()`` syntax because Qwen3-Coder's
# instruct training activates the chat-completion tool-calling format even
# in raw-completion mode.
_TOOL_CALL_RE = re.compile(
    r'"function"\s*:\s*\{\s*"(?:arguments|name)"\s*:'
    r'|'
    r'"id"\s*:\s*"call_[^"]+"\s*,\s*"function"\s*:',
)

_TAGGED_JSON_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL
)

# TU-TC-1: tool-call JSON that fails ``json.loads`` is repaired deterministically
# or refused visibly -- never executed with ``{}`` arguments.  No telemetry sink
# exists for the parser (no prometheus_client in src/), so outcomes land on this
# in-process counter plus a structured ``tool_call_json_repair outcome=...`` log.
_TRAILING_TAGS_RE = re.compile(r"(?:\s*</?[A-Za-z_][\w:.=-]*>)+\s*$")
_CALL_NAME_RE = re.compile(r'"name"\s*:\s*"([^"\\]+)"')
_RAW_ECHO_LIMIT = 200
_CLOSERS = {"{": "}", "[": "]"}
_repair_lock = threading.Lock()
TOOL_CALL_JSON_REPAIR_COUNTS: dict[str, int] = {"repaired": 0, "unrecoverable": 0}


class _RejectedToolCall(NamedTuple):
    """A tool call whose JSON could not be repaired; rendered as a visible refusal."""

    name: str
    raw: str


def _record_repair_outcome(outcome: str, raw: str) -> None:
    with _repair_lock:
        TOOL_CALL_JSON_REPAIR_COUNTS[outcome] += 1
    # ``surrogatepass`` gives every Python str a deterministic byte encoding,
    # including lone surrogates that strict UTF-8 cannot represent. The logged
    # byte count and digest describe these exact encoded bytes; payload content
    # itself must not enter application logs.
    encoded_raw = raw.encode("utf-8", errors="surrogatepass")
    _log.info(
        "tool_call_json_repair outcome=%s bytes=%d encoding=utf-8-surrogatepass raw_content_sha256=%s",
        outcome, len(encoded_raw), hashlib.sha256(encoded_raw).hexdigest(),
    )
    # UFH14-LB2: durable event with the generation's finish_reason (never the payload).
    try:
        from src.structured_output import parse_events

        parse_events.record_parse_event(
            "tool_call_json", "tool_call_parser", outcome,
            reason=f"bytes={len(encoded_raw)}",
            extra={"raw_bytes": len(encoded_raw)},
        )
    except Exception:
        pass


def _repair_json_text(raw: str) -> str | None:
    """Return JSON text that ``json.loads`` accepts, or ``None``.

    Valid JSON is returned unchanged (the same string).  Only when parsing
    fails: strip leaked trailing XML-ish tags (``</parameter>``,
    ``</tool_call>``...), close an unterminated string, and balance
    unclosed/over-closed/mismatched brackets with a structural scan.
    """
    try:
        json.loads(raw)
        return raw
    except (json.JSONDecodeError, ValueError):
        pass
    text = _TRAILING_TAGS_RE.sub("", raw).strip()
    out: list[str] = []
    stack: list[str] = []
    in_str = False
    escape = False
    for c in text:
        if in_str:
            out.append(c)
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            out.append(c)
        elif c in _CLOSERS:
            stack.append(c)
            out.append(c)
        elif c in ("}", "]"):
            if not stack:
                continue  # over-closed: drop the stray closer
            # A mismatched closer is taken as the closer of the open container.
            out.append(_CLOSERS[stack.pop()])
        else:
            out.append(c)
    if in_str:
        if escape:
            out.pop()  # a dangling backslash would escape the closing quote
        out.append('"')
    repaired = "".join(out).rstrip()
    if stack:
        repaired = repaired.rstrip(",").rstrip()
        repaired += "".join(_CLOSERS[o] for o in reversed(stack))
    try:
        json.loads(repaired)
    except (json.JSONDecodeError, ValueError):
        return None
    return repaired


def _loads_with_repair(raw: str) -> tuple[bool, object]:
    """``json.loads`` gated repair; returns ``(ok, value)`` and records telemetry."""
    fixed = _repair_json_text(raw)
    if fixed is None:
        _record_repair_outcome("unrecoverable", raw)
        return False, None
    if fixed is not raw:
        _record_repair_outcome("repaired", raw)
    return True, json.loads(fixed)


def _rejection_from_raw(raw: str) -> _RejectedToolCall:
    m = _CALL_NAME_RE.search(raw)
    return _RejectedToolCall(m.group(1) if m else "<unknown>", raw)


def _extract_json_arrays(
    text: str, rejected: list[_RejectedToolCall] | None = None
) -> list[list[dict]]:
    """Extract JSON arrays from text by scanning for balanced brackets.

    Tool-call-shaped arrays that fail ``json.loads`` go through the gated
    repair; unrecoverable ones are appended to *rejected* when given.
    """
    arrays: list[list[dict]] = []
    i = 0
    while i < len(text):
        if text[i] == '[':
            # Scan forward tracking depth and string literals
            depth = 0
            in_str = False
            escape = False
            j = i
            while j < len(text):
                c = text[j]
                if escape:
                    escape = False
                elif c == '\\' and in_str:
                    escape = True
                elif c == '"' and not escape:
                    in_str = not in_str
                elif not in_str:
                    if c == '[':
                        depth += 1
                    elif c == ']':
                        depth -= 1
                        if depth == 0:
                            chunk = text[i:j + 1]
                            try:
                                arr = json.loads(chunk)
                            except (json.JSONDecodeError, ValueError):
                                arr = None
                                if _TOOL_CALL_RE.search(chunk):
                                    ok, arr = _loads_with_repair(chunk)
                                    if not ok and rejected is not None:
                                        rejected.append(_rejection_from_raw(chunk))
                            if isinstance(arr, list):
                                arrays.append(arr)
                            i = j + 1
                            break
                j += 1
            else:
                i += 1
        else:
            i += 1
    return arrays


def _render_call_code(calls: list[tuple[str, dict] | _RejectedToolCall]) -> str:
    """Render parsed tool calls as executable REPL ``CALL()`` statements.

    A ``_RejectedToolCall`` is rendered as an ``[ERROR: ...]`` result string
    (the REPL tools' error convention) so the model sees the refusal next turn.
    """
    lines: list[str] = []
    for i, call in enumerate(calls):
        var = f"result_{i}" if len(calls) > 1 else "result"
        if isinstance(call, _RejectedToolCall):
            raw = call.raw
            if len(raw) > _RAW_ECHO_LIMIT:
                raw = raw[:_RAW_ECHO_LIMIT] + "...[truncated]"
            msg = (
                f"[ERROR: tool call {call.name!r} NOT executed: its JSON arguments "
                f"are malformed and could not be repaired. Raw: {raw} -- re-emit "
                f"the call with valid JSON arguments.]"
            )
            lines.append(f"{var} = {json.dumps(msg)}")
            continue
        name, kwargs = call
        kw_parts = ", ".join(f'{k}={json.dumps(v)}' for k, v in kwargs.items())
        lines.append(f'{var} = CALL("{name}", {kw_parts})')

    # Print results so the REPL captures output for the next turn.
    if len(calls) == 1:
        lines.append("print(result)")
    else:
        for i in range(len(calls)):
            lines.append(f"print(result_{i})")
    return "\n".join(lines)


_TOOL_CALL_META_KEYS = (
    "name",
    "tool_name",
    "type",
    "id",
    "call_id",
    "arguments",
    "parameters",
)

_BARE_TOOL_JSON_RE = re.compile(
    r'^\s*[\[{]\s*\{?\s*"(?:tool_name"\s*:|name"\s*:\s*"[^"]*"\s*,\s*"(?:arguments|parameters)"\s*:)'
)
_TAGGED_TOOL_CALL_LINE_RE = re.compile(r"(?:^|\n)\s*<tool_call>\s*[\[{]")


def is_raw_tool_call_leak(text: str) -> bool:
    """True when text contains raw tool-call markup (XML or bare JSON)."""
    if not isinstance(text, str) or not text.strip() or text.startswith("[ERROR"):
        return False
    stripped = text.lstrip()
    if stripped.startswith("<tool_call>") or _TAGGED_TOOL_CALL_LINE_RE.search(stripped):
        return True
    if stripped.startswith("<function=") and "<parameter=" in stripped:
        return True
    return bool(_BARE_TOOL_JSON_RE.match(stripped))


def _deduplicate_tool_calls(
    items: list[dict],
) -> list[tuple[str, dict] | _RejectedToolCall]:
    """Normalize direct and OpenAI-style JSON tool-call objects.

    An unparseable ``arguments`` string is repaired or becomes a
    ``_RejectedToolCall`` -- it never degrades to ``{}`` (TU-TC-1).
    """
    calls_seen: list[tuple[str, dict] | _RejectedToolCall] = []
    seen_keys: set[tuple[str, ...]] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        # Jackrong v2/Coder templates use the direct {name, arguments} object;
        # OpenAI completions wrap the same fields under ``function``.
        func = item.get("function") or item
        if not isinstance(func, dict):
            continue
        name = func.get("name") or func.get("tool_name")
        if not isinstance(name, str) or not name:
            continue
        if "arguments" in func:
            raw_args = func.get("arguments", {})
        elif func.get("parameters") is not None:
            raw_args = func.get("parameters")
        else:
            raw_args = {k: v for k, v in func.items() if k not in _TOOL_CALL_META_KEYS}
        if isinstance(raw_args, str):
            if not raw_args.strip():
                args = {}  # an empty arguments string is a no-argument call
            else:
                ok, args = _loads_with_repair(raw_args)
                if not ok:
                    rejected = _RejectedToolCall(name, raw_args)
                    if ("rejected", name, raw_args) not in seen_keys:
                        seen_keys.add(("rejected", name, raw_args))
                        calls_seen.append(rejected)
                    continue
        else:
            args = raw_args
        if not isinstance(args, dict):
            args = {}
        # JSON serialization gives a stable, hashable key even when an
        # argument value is itself a list or object.
        dedup_key = (name, json.dumps(args, sort_keys=True, separators=(",", ":")))
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        calls_seen.append((name, args))
    return calls_seen


def translate_openai_tool_calls(text: str) -> str | None:
    """Translate recognized JSON tool-call wire formats to REPL ``CALL()`` code.

    When a model emits ``[{"id":"call_...","function":{"name":"web_search",
    "arguments":"{\"query\":\"...\"}"},"type":"function"}]`` instead of
    ``CALL("web_search", query="...")``, the REPL cannot execute it.

    This function extracts the *unique* tool calls, deduplicates them, and
    returns equivalent Python code using ``CALL()`` syntax.  Returns ``None``
    if no tool_call JSON is detected.
    """
    # Jackrong v2 and Coder place a direct JSON object inside a tool_call tag:
    # <tool_call>{"name":"web_search","arguments":{"query":"..."}}</tool_call>.
    # Parse each tag independently: templates differ per model, but the wire
    # contract is pinned by these fixtures rather than inferred from Qwen XML.
    tagged_items: list[dict] = []
    tagged_rejected: list[_RejectedToolCall] = []
    for match in _TAGGED_JSON_TOOL_CALL_RE.finditer(text):
        body = match.group(1)
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, ValueError):
            # Only JSON-shaped bodies are ours to repair; other tagged wire
            # formats (e.g. Qwen XML) keep falling through as before.
            if not body.lstrip().startswith(("{", "[")):
                continue
            ok, payload = _loads_with_repair(body)
            if not ok:
                tagged_rejected.append(_rejection_from_raw(body))
                continue
        if isinstance(payload, dict):
            tagged_items.append(payload)
        elif isinstance(payload, list):
            tagged_items.extend(item for item in payload if isinstance(item, dict))
    tagged_calls = _deduplicate_tool_calls(tagged_items) + tagged_rejected
    if tagged_calls:
        _log.info(
            "Translated %d tagged JSON tool_call(s) to CALL() syntax: %s",
            len(tagged_calls),
            [call[0] for call in tagged_calls],
        )
        return _render_call_code(tagged_calls)

    if not _TOOL_CALL_RE.search(text):
        return None

    # Extract all JSON arrays that look like tool_call lists.
    items: list[dict] = []
    array_rejected: list[_RejectedToolCall] = []

    # Find JSON array boundaries robustly.  The model emits space-separated
    # ``[{...}] [{...}]`` blocks; simple regex can't handle nested braces
    # in the "arguments" field, so we scan for ``[`` and find the matching
    # ``]`` by tracking brace/bracket depth.
    for arr in _extract_json_arrays(text, array_rejected):
        for item in arr:
            if isinstance(item, dict):
                items.append(item)

    calls_seen = _deduplicate_tool_calls(items) + array_rejected

    if not calls_seen:
        return None

    _log.info(
        "Translated %d OpenAI-format tool_call(s) to CALL() syntax: %s",
        len(calls_seen),
        [c[0] for c in calls_seen],
    )

    # Do NOT auto-wrap with FINAL(): the model inspects the tool result on the
    # following turn.
    return _render_call_code(calls_seen)


@functools.lru_cache(maxsize=1)
def _preloaded_module_names() -> frozenset[str]:
    from src.repl_environment.environment import REPLEnvironment

    return frozenset(REPLEnvironment.preloaded_modules())


def _import_line_is_strippable(line: str) -> bool:
    """True if a column-0 single-line import is safe to drop.

    Droppable: ``import X[, Y]`` where every X is pre-loaded under its plain name
    (no alias, no dots), and any import (any form) of a sandbox-FORBIDDEN module
    (os, sys, ...), which the sandbox would reject anyway. Everything else
    (``import X as Y``, ``from X import a``, non-preloaded modules) is kept so
    _safe_import resolves it or raises a clear ImportError.
    """
    from src.repl_environment.security import ASTSecurityVisitor

    try:
        tree = ast.parse(line.strip())
    except SyntaxError:
        return False
    if len(tree.body) != 1:
        return False
    node = tree.body[0]
    forbidden = ASTSecurityVisitor.FORBIDDEN_MODULES
    if isinstance(node, ast.Import):
        preloaded = _preloaded_module_names()
        for alias in node.names:
            top = alias.name.split(".")[0]
            if top in forbidden:
                continue
            if alias.asname is None and "." not in alias.name and top in preloaded:
                continue
            return False
        return True
    if isinstance(node, ast.ImportFrom):
        return node.level == 0 and bool(node.module) and node.module.split(".")[0] in forbidden
    return False


def _strip_import_lines(code: str) -> str:
    """Strip column-0 import lines the REPL does not need or must not honour.

    Only strips what is already satisfied (plain ``import X`` of a pre-loaded
    module) or forbidden by the sandbox; see _import_line_is_strippable. All other
    imports are kept and resolved by _safe_import in the REPL.

    Skips lines inside triple-quoted strings to avoid corrupting embedded code
    (e.g., USACO solutions wrapped in solution = \"\"\"import sys...\"\"\" ).
    """
    lines = code.split("\n")
    filtered = []
    in_triple_quote = False
    triple_char = None
    for line in lines:
        # Track triple-quoted string boundaries
        stripped = line.strip()
        if not in_triple_quote:
            # Check if this line opens a triple-quoted string
            for tq in ('"""', "'''"):
                count = stripped.count(tq)
                if count % 2 == 1:  # Odd number = we entered/exited
                    in_triple_quote = True
                    triple_char = tq
                    break
            # Only strip imports at top level (outside strings)
            if (
                not in_triple_quote
                and (line.startswith("import ") or line.startswith("from "))
                and _import_line_is_strippable(line)
            ):
                continue
        else:
            # Inside a triple-quoted string — check if it closes
            if triple_char and triple_char in stripped:
                count = stripped.count(triple_char)
                if count % 2 == 1:
                    in_triple_quote = False
                    triple_char = None
        filtered.append(line)
    return "\n".join(filtered).strip()


def _is_valid_python(code: str) -> bool:
    """Check if *code* parses as valid Python (syntax only)."""
    import ast

    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _strip_think_blocks(text: str) -> str:
    """Remove Qwen3-style ``<think>`` reasoning from *text*.

    - complete ``<think>...</think>`` blocks (incl. empty) are removed;
    - an unclosed ``<think>`` (e.g. a stop sequence cut the turn inside
      reasoning) drops everything after it: that is reasoning, not an answer;
    - a stray ``</think>`` with no opener (chat templates that prefill
      ``<think>``) drops everything before it.
    Text without think tags is returned unchanged.
    """
    if "think>" not in text:
        return text
    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
    open_idx = text.find("<think>")
    if open_idx != -1:
        return text[:open_idx].strip()
    close_idx = text.find("</think>")
    if close_idx != -1:
        return text[close_idx + len("</think>"):].lstrip()
    return text


def extract_code_from_response(response: str) -> str:
    """Extract Python code from an LLM response.

    Handles responses that may be wrapped in markdown code blocks
    or contain explanatory text. Also strips import lines since
    all needed modules are pre-loaded in the REPL globals.
    """
    response = response.strip()

    # Strip <end_prompt> tokens (Gemma-3/4 emits before thinking tags)
    response = re.sub(r'<end_prompt>', '', response)

    # Strip thinking channel tags (Gemma-4 uses <|channel>thought\n<channel|>)
    # Remove ^ anchor so it also matches when <end_prompt> consumed the line start
    response = re.sub(r'<\|channel>thought\n<channel\|>', '', response, flags=re.MULTILINE)

    # Strip Qwen3-style <think>...</think> reasoning blocks BEFORE candidate
    # extraction: reasoning prose containing '=' otherwise gets swept into the
    # code candidate, ast.parse fails and the extractor returns ''.
    response = _strip_think_blocks(response)

    # Strip Qwen3 thinking tags (</thinking> or </anthinking> markers)
    response = re.sub(r'</(?:an)?thinking>\s*\n?', '', response, flags=re.MULTILINE)

    # Intercept Gemma-4 <|tool_call>...<tool_call|> format and translate to TOOL() syntax.
    # Format: <|tool_call>call:tool_use:tool_name{json_args}<tool_call|>
    gemma_tool_calls = re.findall(r'<\|tool_call>(.*?)<tool_call\|>', response)
    if gemma_tool_calls:
        translated = []
        for tc in gemma_tool_calls:
            # Parse: call:tool_use:get_eval_secret{name: 'alpha'}
            m = re.match(r'call:tool_use:(\w+)\s*\{(.*)\}', tc.strip(), re.DOTALL)
            if m:
                tool_name = m.group(1)
                args_str = m.group(2)
                # Convert JSON-like args to Python kwargs
                kwargs = []
                for kv in re.findall(r"(\w+)\s*:\s*'([^']*)'", args_str):
                    kwargs.append(f'{kv[0]}="{kv[1]}"')
                for kv in re.findall(r'(\w+)\s*:\s*"([^"]*)"', args_str):
                    kwargs.append(f'{kv[0]}="{kv[1]}"')
                for kv in re.findall(r'(\w+)\s*:\s*(\d+)', args_str):
                    kwargs.append(f'{kv[0]}={kv[1]}')
                if kwargs:
                    translated.append(f'result = TOOL("{tool_name}", {", ".join(kwargs)})')
                    translated.append('FINAL(result)')
        if translated:
            response = "\n".join(translated)

    # Intercept OpenAI-format tool_call JSON (Qwen3-Coder instruct artifact)
    # and translate to CALL() syntax before normal code extraction.
    translated = translate_openai_tool_calls(response)
    if translated is not None:
        return translated

    # Remove trailing backticks that aren't properly paired
    # (model sometimes outputs code followed by ``` without opening)
    if response.endswith("```"):
        # Check if there's a matching opening
        if response.count("```") % 2 == 1:
            response = response[:-3].rstrip()

    # Try to extract from markdown code block
    code_block_pattern = r"```(?:python)?\s*\n(.*?)```"
    matches = re.findall(code_block_pattern, response, re.DOTALL)

    if matches:
        return _strip_import_lines(matches[0].strip())

    # If no code block, try to find code-like content
    lines = response.split("\n")
    code_lines = []
    in_code = False

    # Include REPL tool functions as code starters
    code_starters = [
        "import ",
        "from ",
        "def ",
        "class ",
        "if ",
        "for ",
        "while ",
        "try:",
        "except",
        "with ",
        "return ",
        "print(",
        "FINAL(",
        "artifacts[",
        "result =",
        "answer =",
        "output =",
        # REPL tools
        "peek(",
        "grep(",
        "list_dir(",
        "file_info(",
        "ocr_document(",
        "analyze_figure(",
        "extract_figure(",
        "web_fetch(",
        "run_shell(",
        "recall(",
        "escalate(",
        "llm_call(",
        "llm_batch(",
        "CALL(",
    ]

    tool_call_starters = (
        "peek(",
        "grep(",
        "list_dir(",
        "file_info(",
        "ocr_document(",
        "analyze_figure(",
        "extract_figure(",
        "web_fetch(",
        "run_shell(",
        "recall(",
        "escalate(",
        "llm_call(",
        "llm_batch(",
        "CALL(",
        "TOOL(",
    )

    def _looks_like_code_line(
        raw_line: str, stripped: str, *, already_in_code: bool = False
    ) -> bool:
        if not stripped:
            return already_in_code
        if stripped.startswith("#"):
            return True
        if any(stripped.startswith(kw) for kw in code_starters):
            return True
        if stripped.startswith(tool_call_starters):
            return True
        if re.match(r"^\w+\s*=\s*(?:CALL|TOOL|peek|grep|llm_call|llm_batch)\s*\(", stripped):
            return True
        if ("=" in stripped or "()" in stripped) and not re.match(r"^[A-Z][a-z]+(?:\s+[a-z]+)+", stripped):
            return True
        # Bare triple-quote lines (closing a multi-line string) are valid code.
        if already_in_code and stripped in ('"""', "'''"):
            return True
        if already_in_code and (
            raw_line.startswith((" ", "\t"))
            or stripped.endswith(":")
            or stripped.startswith((")", "]", "}", "elif ", "else:", "except", "finally:"))
        ):
            return True
        return False

    for line in lines:
        stripped = line.strip()
        if _looks_like_code_line(line, stripped, already_in_code=False):
            in_code = True

        if in_code:
            # Once code starts, keep only lines that still look like code.
            if _looks_like_code_line(line, stripped, already_in_code=True):
                code_lines.append(line)
        elif stripped.startswith("#"):
            # Standalone comments before code — include as potential preamble
            code_lines.append(line)

    if code_lines:
        # Strip common leading whitespace from all lines
        code = "\n".join(code_lines)
        # Dedent the code to remove consistent leading whitespace
        import textwrap

        code = textwrap.dedent(code).strip()
        # Strip import lines - modules like json are pre-loaded in REPL globals
        code = _strip_import_lines(code)
        # Validate that the extracted text is actually Python, not echoed
        # prompt text that happened to contain a code_starter keyword.
        if _is_valid_python(code):
            return code
        # Salvage FINAL()/tool-call lines from mixed prose+code responses.
        salvage_lines: list[str] = []
        for ln in code.split("\n"):
            s = ln.strip()
            if (
                "FINAL(" in s
                or s.startswith(tool_call_starters)
                or re.match(r"^\w+\s*=\s*(?:CALL|TOOL|peek|grep|llm_call|llm_batch)\s*\(", s)
            ):
                salvage_lines.append(ln)
        if salvage_lines:
            salvaged = textwrap.dedent("\n".join(salvage_lines)).strip()
            salvaged = _strip_import_lines(salvaged)
            if _is_valid_python(salvaged):
                return salvaged
        _log.debug("code_starters extraction failed syntax check, using strict fallback")

    # Strict fallback: only return whole response if it parses as Python.
    import textwrap

    code = textwrap.dedent(response).strip()
    code = _strip_import_lines(code)
    if _is_valid_python(code):
        return code

    # Last-resort prose rescue: scan the ENTIRE raw response for CALL()/FINAL()
    # embedded anywhere in prose lines.  Models sometimes write tool calls as
    # part of their reasoning (e.g. "I should CALL("search_wikipedia", ...)")
    # without code blocks.  Extract just the executable parts.
    _INLINE_CALL_RE = re.compile(
        r'((?:CALL|TOOL)\s*\(\s*"[^"]+"\s*(?:,\s*\w+\s*=\s*(?:"[^"]*"|\'[^\']*\'|\d+|True|False|None))*\s*\))',
    )
    _INLINE_FINAL_RE = re.compile(
        r'(FINAL\s*\(\s*(?:"[^"]*"|\'[^\']*\'|[A-Za-z0-9_.]+)\s*\))',
    )
    rescued: list[str] = []
    for m in _INLINE_CALL_RE.finditer(response):
        expr = m.group(1)
        if _is_valid_python(expr):
            rescued.append(f"result = {expr}")
            rescued.append("print(result)")
    for m in _INLINE_FINAL_RE.finditer(response):
        expr = m.group(1)
        if _is_valid_python(expr):
            rescued.append(expr)
    if rescued:
        rescued_code = "\n".join(rescued)
        _log.info("Prose CALL/FINAL rescue: extracted %d expressions from raw output", len(rescued))
        return rescued_code

    return ""


_CONTEXT_PULL_RE = re.compile(
    r"(?<![\w.])context(?:\.(?:get|json|index|search|item|page|keys)\(|\[\s*[\"'A-Za-z_])")


def auto_wrap_final(code: str) -> str:
    """Auto-wrap code in FINAL() if it looks like a final answer.

    This is a deterministic wrapper that detects when the model has generated
    complete code but didn't wrap it in FINAL(). This allows models to generate
    code naturally while still signaling completion to the orchestrator.

    Args:
        code: Extracted code from the model's response.

    Returns:
        Code wrapped in FINAL() if it's a final answer, otherwise unchanged.
    """
    # Already has FINAL - check if it's reachable at module level.
    # Models often define main() with FINAL() inside, plus
    # `if __name__ == "__main__": main()` — but in a REPL exec() context
    # __name__ is NOT "__main__", so FINAL() is never reached.
    if "FINAL(" in code:
        # Check if FINAL() only appears inside indented (function) blocks
        has_toplevel_final = any(
            ln.startswith("FINAL(") for ln in code.split("\n")
            if ln.strip() and not ln.strip().startswith("#")
        )
        if has_toplevel_final:
            return code
        # FINAL() is only inside a function.  Ensure the function is called.
        # Common pattern: def main(): ... FINAL(...) + if __name__=="__main__": main()
        # In exec() context, __name__ != "__main__" so add a bare main() call.
        if re.search(r"^def main\s*\(", code, re.MULTILINE):
            has_main_call = re.search(
                r"^main\s*\(", code, re.MULTILINE
            )
            if not has_main_call:
                code = code.rstrip() + "\nmain()\n"
        return code

    # Has exploration/continuation functions - not a final answer
    exploration_patterns = [
        "peek(",  # Exploring context
        "grep(",  # Searching context
        "llm_call(",  # Delegating to sub-LM
        "llm_batch(",  # Batch delegation
        "artifacts[",  # Storing intermediate results
    ]
    for pattern in exploration_patterns:
        if pattern in code:
            return code
    # INF-78 OAB-7 pulls from a request's context bundle (`context.grep(` is already
    # caught by "grep("). OAB-17 F10: anchored, so an unrelated `my_context.get(` or the
    # slicing idiom `context[:5000]` does not read as a bundle pull; only a string-keyed
    # subscript does. `context.search(` is UFH-12: pointers, the pull comes next turn.
    if _CONTEXT_PULL_RE.search(code):
        return code

    # Get non-empty, non-comment lines
    lines = [
        line.strip()
        for line in code.split("\n")
        if line.strip() and not line.strip().startswith("#")
    ]
    if not lines:
        return code

    # Code starting with def/class is likely a complete answer —
    # UNLESS it also calls print() or has a trailing expression that
    # invokes the function.  In that case the model wants the code to
    # execute and produce output, not be returned as a string.
    if lines[0].startswith(("def ", "class ")):
        has_print = any("print(" in ln for ln in lines)
        # Trailing call: check original (unstripped) lines for a top-level
        # statement after the def/class (not indented = not part of the body)
        raw_nonempty = [
            ln for ln in code.split("\n")
            if ln.strip() and not ln.strip().startswith("#")
        ]
        # Check if ANY top-level line (after the opening def/class) calls
        # or assigns — indicating the model wants the code to execute.
        has_trailing_call = False
        for raw_ln in raw_nonempty[1:]:
            if raw_ln.startswith((" ", "\t")):
                continue  # inside a function/class body
            s = raw_ln.strip()
            if s.startswith(("def ", "class ")):
                continue  # another definition, not a call
            if "(" in s or "=" in s:
                has_trailing_call = True
                break
        if not has_print and not has_trailing_call:
            # Pure definition — the code IS the answer
            escaped_code = code.replace("'''", r"\'\'\'")
            return f"FINAL('''{escaped_code}''')"

    # Single expression/value is likely a final answer
    # Exclude control flow and imports
    if len(lines) == 1:
        first_line = lines[0]
        # Error payloads from upper layers often come as bracketed strings
        # like "[ERROR: ...]". Wrapping them as FINAL([ERROR: ...]) yields
        # invalid Python syntax, so coerce to a quoted string.
        if first_line.startswith("[ERROR:") and first_line.endswith("]"):
            safe = first_line.replace("\\", "\\\\").replace('"', '\\"')
            return f'FINAL("{safe}")'
        non_final_patterns = [
            "import ",
            "from ",
            "for ",
            "while ",
            "if ",
            "try:",
            "with ",
            # INF-78 OAB-7: FINAL(print(x)) is FINAL(None) -- the call ended with the
            # answer "None". A one-line print is output for the next turn (the RLM
            # pull-and-print move), never an answer.
            "print(",
        ]
        if not any(first_line.startswith(p) for p in non_final_patterns) and not _is_assignment_statement(first_line):
            mode = _explicit_final_mode()
            if mode == "strict" and not _is_final_answer_value(first_line):
                return code
            if mode == "tools" and _is_repl_tool_call(first_line):
                return code
            return f"FINAL({first_line})"

    return code


# codemode reliability fix 1 (ORCHESTRATOR_REPL_EXPLICIT_FINAL). Modes:
#   unset / "tools" (DEFAULT): a one-line call to a known REPL tool/exploration function is never wrapped;
#                              everything else keeps the legacy wrap (comparisons, computed answers, names).
#   "1"/"true"/"on"/"strict":  only an obvious answer VALUE is wrapped (probe v2 arms B1+).
#   "0"/"false"/"off"/"no":    legacy wrap of every single-line expression.
# Background: a one-line TOOL CALL such as
# ``list_dir("data")`` / ``CALL("x", ...)`` is exploration for the next turn, never an answer; auto-wrapping it
# as FINAL(...) ended code-mode episodes on turn 1. With the flag on only an obvious answer VALUE is wrapped.
ENV_EXPLICIT_FINAL = "ORCHESTRATOR_REPL_EXPLICIT_FINAL"
_FINAL_NAME_RE = re.compile(r"^(?:final_?)?(?:answer|result|response|output|summary)s?$|^.+_(?:answer|result)$", re.IGNORECASE)


def _explicit_final_mode() -> str:
    from src.flag_env import flag_env

    v = flag_env().get(ENV_EXPLICIT_FINAL, "").strip().lower()
    if v in ("0", "false", "off", "no"):
        return "legacy"
    if v in ("1", "true", "on", "yes", "strict"):
        return "strict"
    return "tools"


def _explicit_final_only() -> bool:
    return _explicit_final_mode() == "strict"


# REPL tool / exploration helpers whose one-line call is exploration for the next turn, not an answer.
_REPL_TOOL_NAMES = frozenset({
    "CALL", "TOOL", "list_dir", "list_tools", "search_tools", "describe_tool", "read_file", "peek",
    "file_info", "grep", "find_files", "run_shell", "run_python_code", "web_search", "web_fetch",
    "SCRIPT", "find_scripts", "web_research",
})


def _is_repl_tool_call(line: str) -> bool:
    try:
        tree = ast.parse(line)
    except SyntaxError:
        return False
    if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.Expr, ast.Assign)):
        return False
    return any(
        isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id in _REPL_TOOL_NAMES)
            or (isinstance(node.func, ast.Attribute) and node.func.attr in ("call", "CALL", "TOOL"))
        )
        for node in ast.walk(tree.body[0])
    )


def _is_final_answer_value(line: str) -> bool:
    """True for a line that is clearly an answer value: a string/number literal (f-strings included), or a bare
    variable named like answer/result. A call, subscript chain or anything computed is NOT (it may be a tool call).
    ``answer = <literal>`` (the FINAL keyword-alias form) also counts."""
    try:
        tree = ast.parse(line)
    except SyntaxError:
        return False
    if len(tree.body) != 1:
        return False
    node = tree.body[0]
    if isinstance(node, ast.Assign):
        alias = len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in _FINAL_KWARG_ALIASES
        return alias and _is_literal_answer(node.value)
    if not isinstance(node, ast.Expr):
        return False
    v = node.value
    if isinstance(v, ast.Name):
        return bool(_FINAL_NAME_RE.match(v.id))
    return _is_literal_answer(v)


def _is_literal_answer(v: ast.AST) -> bool:
    if isinstance(v, ast.Constant):
        return isinstance(v.value, (str, int, float)) and not isinstance(v.value, bool)
    if isinstance(v, ast.UnaryOp) and isinstance(v.op, (ast.USub, ast.UAdd)):
        return isinstance(v.operand, ast.Constant) and isinstance(v.operand.value, (int, float)) and not isinstance(v.operand.value, bool)
    if isinstance(v, ast.JoinedStr):  # f"..." with only names/attributes inside, no calls
        return not any(isinstance(n, ast.Call) for n in ast.walk(v))
    return False


# FINAL()'s keyword aliases (repl_environment/context.py ``_final``): ``answer = 42`` wrapped as
# ``FINAL(answer = 42)`` is accepted as the answer 42, so that one form keeps its wrap.
_FINAL_KWARG_ALIASES = frozenset({"answer", "result", "secret", "value", "response"})


def _is_assignment_statement(line: str) -> bool:
    """True for a one-line assignment that wrapping would break: ``r = f(x)`` becomes
    ``FINAL(r = f(x))`` (ValueError: unsupported keyword), ``x += 1`` / ``x: int = 1`` /
    ``a, b = 1, 2`` become SyntaxErrors -- every such wrap is a guaranteed failed turn, so the line
    runs as code instead. A single plain ``<alias> = expr`` (see ``_FINAL_KWARG_ALIASES``) is NOT
    reported: its wrap is a valid FINAL today and is left unchanged."""
    try:
        tree = ast.parse(line)
    except SyntaxError:
        return False
    if len(tree.body) != 1:
        return False
    node = tree.body[0]
    if isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        return True
    if isinstance(node, ast.Assign):
        alias_form = (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                      and node.targets[0].id in _FINAL_KWARG_ALIASES)
        return not alias_form
    return False


# `FINAL(OK)` — the whole code is one call whose argument is one bare identifier.
_BARE_NAME_FINAL_RE = re.compile(r"^FINAL\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*;?$")

# Template placeholders the root prompt itself uses (`FINAL(answer)`, `FINAL(result)`,
# `FINAL(solution)`). An undefined one of these is a model that forgot to assign
# its answer, not a one-word answer — leave that NameError alone.
_BARE_NAME_FINAL_PLACEHOLDERS = frozenset(
    {"answer", "result", "solution", "your_answer", "final_answer", "output", "response"}
)


def rescue_bare_name_final(code: str, error: str | None) -> str | None:
    """Return a quoted ``FINAL("word")`` retry for an unquoted one-word answer.

    Models asked for a one-word reply routinely emit ``FINAL(OK)`` / ``FINAL(yes)``
    instead of ``FINAL("OK")``, and a bare ``OK`` reply is auto-wrapped by
    :func:`auto_wrap_final` into the same shape. Executed, that is
    ``NameError: name 'OK' is not defined`` — no final answer and no output — so
    the turn yields nothing, and a caller that does not feed errors back (the
    ``/v1/chat/completions`` REPL loop) returned ``""`` with ``finish_reason=stop``.

    Fires only when the WHOLE code is that single call AND execution failed with a
    NameError for exactly that identifier, so a name the REPL does define (a
    variable from an earlier turn) still resolves normally and is never rewritten.

    Returns:
        Replacement code to execute, or None when the rescue does not apply.
    """
    if not error or not error.startswith("NameError"):
        return None
    lines = [
        ln.strip() for ln in code.split("\n") if ln.strip() and not ln.strip().startswith("#")
    ]
    if len(lines) != 1:
        return None
    m = _BARE_NAME_FINAL_RE.match(lines[0])
    if m is None:
        return None
    name = m.group(1)
    if name.lower() in _BARE_NAME_FINAL_PLACEHOLDERS:
        return None
    if f"name '{name}' is not defined" not in error:
        return None
    return f'FINAL("{name}")'


# Error classification utilities (A2-11): single implementation lives in
# src.graph.error_classifier; this wrapper only adds the gate-name pre-check.
def classify_error(error_message: str, gate_name: str = "") -> ErrorCategory:
    """Classify an error message into an ErrorCategory.

    Args:
        error_message: The error message to classify.
        gate_name: Optional gate name if error came from a gate.

    Returns:
        ErrorCategory for the error.
    """
    # Lazy imports avoid circular imports.
    from src.escalation import ErrorCategory
    from src.graph.error_classifier import classify_error as _classify

    if gate_name in ("schema", "format", "lint", "mdformat", "shfmt"):
        return ErrorCategory.FORMAT
    return _classify(error_message)
