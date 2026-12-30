"""Architect-decision parsing + decision-guard helpers.

Extracted from src/api/routes/chat_delegation.py during the 2026-05-22 Task-C
Phase 3 refactor. Handles TOON/JSON-ish/text response parsing, token-budget
math for architect roles, failure-reason classification, and decision-guard
enforcement. chat_delegation.py re-exports every public name here.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.llm_primitives import LLMPrimitives

from src.backends.repl_thinking_budget import thinking_controls_scope
from src.graph.answer_resolution import _PROSE_STOPWORDS
from src.env_parsing import env_int as _env_int
from src.registry.stack_priors import DEFAULT_OUTPUT as DEFAULT_STACK_PRIORS
from src.security.control_tokens import neutralise_control_tokens
from src.structured_output.repair import parse_with_repair, primitives_completer

from .chat_delegation_config import (
    _delegation_config,
    _normalize_delegate_role,
    _valid_delegate_roles,
)

log = logging.getLogger(__name__)


def _split_think(text: str) -> tuple[str, str]:
    """Return ``(reasoning, answer)`` for an orphan-``</think>`` response, else ``("", text)``.

    DS41F (:8074) with enable_thinking=true opens ``<think>`` in the prompt prefix, so content
    arrives as ``"Simple arithmetic. 2+2=4.</think>4"``: no opening tag, no reasoning_content.
    """
    from src.backends.repl_thinking_budget import split_orphan_think

    return split_orphan_think(text)


def _strip_think(text: str) -> str:
    """Strip complete, incomplete, and orphan-closed <think> blocks.

    During streaming, models may produce ``<think>I should delegate with
    I|brief:...`` without closing the tag.  The incomplete block must be
    stripped so that deliberation about delegation isn't mistaken for an
    actual TOON decision. A leading orphan ``</think>`` (DS41F thinking-on)
    drops the reasoning prefix and keeps only the post-close answer; the
    reasoning is logged for telemetry.
    """
    # 0. Orphan close: "reasoning</think>answer" (no preceding <think>)
    reasoning, text = _split_think(text)
    if reasoning:
        log.debug("orphan </think>: stripped %d reasoning chars", len(reasoning))
    # 1. Complete blocks
    result = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # 2. Trailing incomplete block (opened but never closed)
    result = re.sub(r"<think>.*$", "", result, flags=re.DOTALL)
    return result


_DIRECT_PLACEHOLDERS = {
    "formula",
    "answer",
    "answer or i|",
    "<answer>",
    "<formula>",
    "<brief>",
    "...",
    "the answer",
    "your answer",
}


def _valid_direct_answer(answer: object) -> bool:
    return (
        isinstance(answer, str)
        and bool(answer.strip())
        and answer.strip().lower() not in _DIRECT_PLACEHOLDERS
        and (
            answer.strip() in tuple("ABCDEFGHIJ") or answer.strip().lower() not in _PROSE_STOPWORDS
        )
    )


_FINAL_ANSWER_LINE_RE = re.compile(
    r"(?:final\s+answer|therefore,?\s+the\s+(?:final\s+)?answer\s+is)\s*[:\-]?\s*(.+)",
    re.IGNORECASE,
)


def _last_boxed(text: str) -> str | None:
    """Content of the LAST balanced ``\\boxed{...}`` (nested braces ok)."""
    last = None
    for m in re.finditer(r"\\boxed\s*\{", text):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            last = text[m.end() : i - 1]
    return last.strip() if last is not None else None


def _extract_boxed_or_final_answer(text: str) -> str | None:
    """Deterministic rescue of a finished answer lacking a ``D|`` prefix."""
    if not isinstance(text, str):
        return None
    boxed = _last_boxed(text)
    if boxed and _valid_direct_answer(boxed):
        return boxed
    tagged = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    if tagged:
        inner = tagged[-1].strip()
        if inner and "[ERROR:" not in inner.upper() and _valid_direct_answer(inner):
            return inner
    matches = list(_FINAL_ANSWER_LINE_RE.finditer(text))
    if not matches:
        return None
    ans = matches[-1].group(1).strip().replace("**", "").strip().rstrip(".").strip()
    if ans and len(ans) <= 120 and "\n" not in ans and _valid_direct_answer(ans):
        return ans
    return None


def _is_admission_failure(msg: object) -> bool:
    m = str(msg or "")
    return "Backend queue full" in m or "admission" in m.lower()


def _extract_toon_decision(text: str) -> str | None:
    """Extract D|answer or I|brief:...|to:... from anywhere in model output.

    The model often embeds TOON decisions mid-sentence after reasoning:
      "The answer is C. Decision: D|CTo confirm this..."
    This function extracts "D|C" from that mess.

    Strategy:
      1. MCQ shortcut: D| followed by single letter [A-D] not followed by alpha
      2. Own-line: D|... on its own line
      3. General: D| followed by text until newline (take first sentence)
      4. I| delegation patterns
    """
    # Template-echo blocklist: model echoed the placeholder instead of
    # substituting an actual answer.  Return None so the caller falls
    # through to prose rescue or raw-output handling.
    _TEMPLATE_ECHOES = _DIRECT_PLACEHOLDERS

    own_line = re.search(r"^D\|(.*)$", text, re.MULTILINE)
    if own_line:
        rest = text[own_line.start() + 2 :].strip()
        if "```" in rest:
            return "D|" + rest

    # 1. MCQ: D|X where X is A-J, followed by non-alpha/non-pipe or EOL (never D|I|brief:...)
    mcq = re.search(r"D\|([A-J])(?=[^a-zA-Z|]|$)", text)
    if mcq:
        return "D|" + mcq.group(1)

    # 1b. D|I| hybrid: architect emits "D|I|brief:...|to:role" — strip
    # the leading D| and treat as delegation.  4+ sightings across batches.
    hybrid = re.search(r"D\|(I\|.+?)(?:\n|$)", text)
    if hybrid:
        return hybrid.group(1).strip()

    # 2. Own line: D|... on its own line.  WAVE-BS-1: a bare/whitespace-only
    # ``D|`` is a parse failure (caller repairs/retries), never an empty answer.
    if own_line:
        val = own_line.group(1).strip()
        if not val or val.lower() in _TEMPLATE_ECHOES:
            return None
        return "D|" + val

    # 3. General D|: line-anchored (WAVE-BS-1) so a mid-prose mention of
    # ``D|`` cannot yield a sentence fragment; take text until period+space,
    # newline, or next D|.
    general = re.search(r"^\s*D\|(.+?)(?:\.\s|\n|D\||$)", text, re.M)
    if general:
        answer = general.group(1).strip().rstrip(".")
        if answer and answer.lower() not in _TEMPLATE_ECHOES:
            return "D|" + answer

    # 4. I| delegation — accept with or without "brief:" prefix.
    # Models sometimes emit I|description|to:role without "brief:".
    invest = re.search(r"I\|(brief:.+?)(?:\n|$)", text, re.IGNORECASE)
    if invest:
        return "I|" + invest.group(1).strip()

    # 4b. Lenient I|: no "brief:" prefix but has "|to:" somewhere
    invest_lenient = re.search(r"I\|(.+?\|to:\w+)", text)
    if invest_lenient:
        raw_val = invest_lenient.group(1).strip()
        # Normalize: prepend "brief:" if missing
        if not raw_val.lower().startswith("brief:"):
            raw_val = "brief:" + raw_val
        return "I|" + raw_val

    return None


_EMPTY_DIRECT_RE = re.compile(r"\AD\|\s*\Z")
_DSML_MARKUP_RE = re.compile(
    r"<\s*[|｜]\s*DSML\s*[|｜]|<[|｜]tool[▁_ ]calls?[▁_ ](?:begin|end)[|｜]>"
    r"|<[|｜]tool[▁_ ]sep[|｜]>",
    re.I,
)
_DSML_INVOKE_RE = re.compile(
    r"<\s*[|｜]\s*DSML\s*[|｜]\s*invoke\b[^>]*?name\s*=\s*[\"']?([\w.\-]+)[^>]*>(.*?)"
    r"(?:<\s*/\s*[|｜]\s*DSML\s*[|｜]\s*invoke\s*>|\Z)",
    re.S | re.I,
)
_DSML_PARAM_RE = re.compile(
    r"<\s*[|｜]\s*DSML\s*[|｜]\s*parameter\b[^>]*?name\s*=\s*[\"']?([\w.\-]+)[^>]*>(.*?)"
    r"(?:<\s*/\s*[|｜]\s*DSML\s*[|｜]\s*parameter\s*>|(?=<\s*[|｜]\s*DSML)|\Z)",
    re.S | re.I,
)
_DSML_ANY_TAG_RE = re.compile(r"<\s*/?\s*[|｜][^>]*?[|｜][^>]*>")
_DSML_CODE_PARAMS = frozenset({"code", "source", "python", "script", "program", "cmd", "command"})
_BRIEF_LEAK_RES = (
    re.compile(r"(?im)^\s*(?:D\|\s*)?I\|\s*brief\s*:"),
    re.compile(r"(?i)D\|\s*answer\s+or\s+I\|\s*brief"),
    re.compile(r"(?i)\bmake\s+your\s+decision\s*\(\s*D\|"),
    re.compile(
        r"(?i)(?:^|\||\n)\s*to\s*:\s*(?:coder|architect|worker|frontdoor|ingest|vision)_?\w*\b"
    ),
)


def _is_empty_direct(text: object) -> bool:
    """WAVE-BS-1: ``D|`` with no payload is a parse failure, not an answer."""
    return isinstance(text, str) and bool(_EMPTY_DIRECT_RE.match(text.strip()))


def _has_dsml_markup(text: object) -> bool:
    return isinstance(text, str) and bool(_DSML_MARKUP_RE.search(text))


def _extract_dsml_python(text: str) -> str:
    """Return runnable Python from a leaked DSML python invoke block, else ``""``."""
    import ast

    for invoke in _DSML_INVOKE_RE.finditer(text or ""):
        tool = invoke.group(1).lower()
        for param in _DSML_PARAM_RE.finditer(invoke.group(2)):
            name = param.group(1).lower()
            if name not in _DSML_CODE_PARAMS and "python" not in tool:
                continue
            code = param.group(2).strip()
            fence = re.search(r"```(?:python|py)?[ \t]*\n(.*?)```", code, re.S)
            if fence:
                code = fence.group(1).strip()
            try:
                body = ast.parse(code).body
            except SyntaxError:
                continue
            if body:
                return code
    return ""


def _strip_dsml_markup(text: str) -> str:
    """Remove leaked DSML tool-call blocks and tags, keeping surrounding prose."""
    out = _DSML_INVOKE_RE.sub("", text or "")
    out = re.sub(
        r"<[|｜]tool[▁_ ]calls?[▁_ ]begin[|｜]>.*?(?:<[|｜]tool[▁_ ]calls?[▁_ ]end[|｜]>|\Z)",
        "",
        out,
        flags=re.S,
    )
    out = _DSML_ANY_TAG_RE.sub("", out)
    return out.strip()


def _looks_like_architect_brief(text: object) -> bool:
    """WAVE-BS-1: architect delegation briefs / prompt echoes are never answers."""
    if not isinstance(text, str) or not text.strip():
        return False
    body = text.strip()
    if body.startswith("D|"):
        body = body[2:].strip()
    if any(rx.search(body) for rx in _BRIEF_LEAK_RES):
        return True
    return bool(re.match(r"(?i)brief\s*:", body))


def _looks_like_unexecuted_code(text: object) -> bool:
    """WAVE-BS-1: raw (unexecuted) Python or comment-only code is not an answer."""
    import ast

    if not isinstance(text, str) or not text.strip():
        return False
    body = text.strip()
    if body.startswith("D|"):
        body = body[2:].strip()
    fences = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", body, re.S)
    code = "\n".join(fences) if fences else body
    lines = [ln for ln in code.splitlines() if ln.strip()]
    if not lines:
        return bool(fences)
    if all(ln.strip().startswith("#") for ln in lines):
        return True
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Import,
                ast.ImportFrom,
                ast.For,
                ast.While,
                ast.With,
                ast.Try,
            ),
        ):
            return True
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and any(
            isinstance(sub, ast.Call) for sub in ast.walk(node)
        ):
            return True
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and (
                len(tree.body) > 1
                or (isinstance(node.value.func, ast.Name) and node.value.func.id == "print")
            )
        ):
            return True
    return False


def _architect_output_leak(text: object) -> str | None:
    """Classify output that must never be served verbatim as a final answer."""
    if not isinstance(text, str):
        return None
    if _is_empty_direct(text):
        return "empty_direct"
    if _has_dsml_markup(text):
        return "dsml_markup"
    if re.search(r"<think>", text, re.I):
        return "think_monologue"
    if _looks_like_architect_brief(text):
        return "architect_brief"
    if _looks_like_unexecuted_code(text):
        return "unexecuted_code"
    return None


def _parse_native_architect_decision(text: str) -> dict | None:
    """Read explicit native decisions outside reasoning; the last valid tag wins."""
    # Also handle orphan closes and case variants from streamed model output.
    text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    text = re.split(r"<think>", text, maxsplit=1, flags=re.IGNORECASE)[0]
    decisions = []
    delegates = list(re.finditer(r"<delegate\b([^>]*)>(.*?)</delegate>", text, re.S | re.I))
    if delegates:
        match = delegates[-1]
        brief = match.group(2).strip()
        if brief:
            attrs = {
                m.group(1).lower(): next(v for v in m.groups()[1:] if v is not None)
                for m in re.finditer(
                    r"\b(to|mode)\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s\"'=<>`]+))",
                    match.group(1),
                    re.I,
                )
            }
            roles = _valid_delegate_roles()
            role = _normalize_delegate_role(attrs.get("to", "coder_escalation"))
            if role not in roles:
                role = (
                    "coder_escalation" if "coder_escalation" in roles else next(iter(sorted(roles)))
                )
            mode = attrs.get("mode", "react").lower()
            if mode not in ("react", "repl", "direct"):
                mode = "react"
            decisions.append(
                (
                    match.start(),
                    {
                        "mode": "investigate",
                        "answer": "",
                        "brief": brief,
                        "delegate_to": role,
                        "delegate_mode": mode,
                    },
                )
            )
    for match in re.finditer(r"<answer>(.*?)</answer>", text, re.S | re.I):
        answer = match.group(1).strip()
        # Explicit answer tags allow short values and structured or prose answers.
        if answer and "[ERROR:" not in answer.upper():
            decisions.append(
                (
                    match.start(),
                    {
                        "mode": "direct",
                        "answer": answer,
                        "brief": "",
                        "delegate_to": "",
                        "delegate_mode": "react",
                    },
                )
            )
    return max(decisions, key=lambda item: item[0])[1] if decisions else None


def _parse_architect_decision(response: str, *, strict: bool = False) -> dict | None:
    """Parse architect's TOON-encoded decision.

    Handles:
    - TOON direct: ``D|<answer>``
    - TOON investigate: ``I|brief:<text>|to:<role>`` (default mode=react)
    - TOON investigate+mode: ``I|brief:<text>|to:<role>|mode:repl``
    - JSON: ``{"mode":"direct","answer":"..."}`` or ``{"mode":"investigate",...}``
    - Markdown-wrapped JSON: ```json {...} ```
    - Bare text fallback: treated as direct answer

    Args:
        response: Raw architect response text.
        strict: TD-21.4. When ``False`` (the default, used by every existing
            call site and preserved byte-for-byte), every branch below always
            returns a dict -- the long-D|-answer "best effort" keep-as-is, the
            invalid-role/mode clamp, and the bare-text fallback all still fire
            exactly as before. When ``True`` (used only by
            :func:`resolve_architect_decision`), those same three low-confidence
            branches return ``None`` instead of guessing, so the caller can
            tell "cleanly parsed" apart from "guessed" and spend a repair turn
            only on the latter. Every OTHER branch (clean D|<=50 chars, clean
            D| with a successful MCQ-letter rescue, I|/JSON with an
            already-valid delegate_to/delegate_mode) returns the identical
            dict regardless of ``strict`` -- the happy path never changes.

    Returns:
        Dict with keys: mode ("direct"/"investigate"), answer, brief,
        delegate_to, delegate_mode ("react"/"repl"); or ``None`` when
        ``strict=True`` and the response did not parse with confidence.
    """
    native = _parse_native_architect_decision(response)
    if native is not None:
        return native
    if "delegate_compute" in response:
        from src.api.routes.chat_delegation_compute import (
            compute_decision,
            parse_delegate_compute,
        )

        _call = parse_delegate_compute(response)
        if _call is not None:
            return compute_decision(_call)
    text = _strip_think(response).strip()
    if not text:
        if strict or response.strip():
            return None
        return {
            "mode": "direct",
            "answer": "",
            "brief": "",
            "delegate_to": "",
            "delegate_mode": "react",
        }

    # ── Strip leading prose/thinking before D|/I| ──
    # Models sometimes emit reasoning or <think> tags before the protocol prefix.
    # Search for D| or I| on its own line and strip everything before it.
    if not text.startswith(("D|", "I|")):
        # Try to find D| or I| at the start of any line
        toon_match = re.search(r"^([DI]\|.*)$", text, re.MULTILINE)
        if toon_match:
            log.info(
                "[architect-parse] recovered D|/I| from mid-response (stripped %d chars of preamble)",
                toon_match.start(),
            )
            text = (
                text[toon_match.start() :].strip()
                if toon_match.group(1).startswith("D|") and "```" in text[toon_match.start() :]
                else toon_match.group(0).strip()
            )

    # ── TOON: D|<answer> ──
    if text.startswith("D|"):
        raw_answer = text[2:].strip()
        if not _valid_direct_answer(raw_answer):
            return None
        # Guard: model emitted D| then started reasoning instead of answering.
        # If the "answer" is suspiciously long, try to rescue an MCQ letter
        # from the first line or from the reasoning body.
        if len(raw_answer) > 50 and "```" not in raw_answer:
            # Try MCQ letter on the same line as D|
            first_line = raw_answer.split("\n", 1)[0].strip()
            mcq_match = re.match(r"^([A-J])(?:\s*[).\]:\-]|\s*$)", first_line)
            if mcq_match:
                raw_answer = mcq_match.group(1)
            else:
                # Try to find a clear MCQ answer in the reasoning.
                # Patterns (checked in priority order):
                #   "Answer: B", "Correct Answer: B"
                #   "answer is A", "answer would be A", "answer should be A"
                #   "option A seems", "option A with"
                rescue = re.search(
                    r"(?i:(?:the\s+)?(?:correct\s+)?answer\s*(?:is|would\s+be|should\s+be|:)\s*\(?)(?-i:([A-J]))(?=[^a-zA-Z]|$)",
                    raw_answer,
                )
                if not rescue:
                    rescue = re.search(
                        r"(?i:\boption\s+\(?)(?-i:([A-J]))(?:\)?(?:\s+(?:seems|with|is|looks)\b|[^a-zA-Z]|$))",
                        raw_answer,
                    )
                if not rescue:
                    # Last resort: find the last D|X (MCQ) in the reasoning.
                    # Handles models that emit empty D| first, then reason,
                    # then conclude with D|B at the end.
                    last_toon = list(re.finditer(r"D\|([A-J])(?=[^a-zA-Z|]|$)", raw_answer))
                    if last_toon:
                        rescue = last_toon[-1]
                if rescue:
                    raw_answer = rescue.group(1).upper()
                elif extracted := _extract_boxed_or_final_answer(raw_answer):
                    raw_answer = extracted
                elif strict and not (
                    re.search(r"[=\\]|[∑∫√]", raw_answer)
                    and len(raw_answer) <= 240
                    and raw_answer.count("\n") <= 3
                ):
                    # TD-21.4: no MCQ rescue found and the "answer" is long
                    # enough to plausibly be un-rescued reasoning/prose, not
                    # a genuine short answer -- let the caller repair it
                    # instead of guessing.
                    return None
                # else: keep raw_answer as-is (best effort, strict=False)
        return {
            "mode": "direct",
            "answer": raw_answer,
            "brief": "",
            "delegate_to": "",
            "delegate_mode": "react",
        }

    # ── TOON: I|brief:...|to:...[|mode:...] ──
    if text.startswith("I|"):
        parts_str = text[2:]
        fields: dict[str, str] = {}
        for segment in parts_str.split("|"):
            if ":" in segment:
                key, _, val = segment.partition(":")
                fields[key.strip().lower()] = val.strip()

        brief = fields.get("brief", parts_str)
        if not brief.strip():
            return None
        delegate_to = _normalize_delegate_role(fields.get("to", "coder_escalation"))
        delegate_mode = fields.get("mode", "react")

        # TD-21.4: an unrecognized role/mode is a parse failure, not a value
        # to silently substitute a default for -- let the caller repair it.
        if strict and delegate_to not in _valid_delegate_roles():
            return None
        if strict and delegate_mode not in ("react", "repl"):
            return None
        # Clamp to valid role (strict=False only -- legacy best-effort path)
        if delegate_to not in _valid_delegate_roles():
            delegate_to = "coder_escalation"
        # Clamp to valid mode (strict=False only -- legacy best-effort path)
        if delegate_mode not in ("react", "repl"):
            delegate_mode = "react"

        return {
            "mode": "investigate",
            "answer": "",
            "brief": brief,
            "delegate_to": delegate_to,
            "delegate_mode": delegate_mode,
        }

    # ── JSON (possibly markdown-wrapped) ──
    import re as _re

    json_match = _re.search(r"```(?:json)?\s*\n?(.*?)```", text, _re.DOTALL)
    json_text = json_match.group(1).strip() if json_match else text

    # Try JSON parse
    try:
        obj = json.loads(json_text)
        if isinstance(obj, dict):
            mode = obj.get("mode", "direct")
            if mode not in ("direct", "investigate"):
                return None
            if mode == "investigate":
                if not isinstance(obj.get("brief"), str) or not obj["brief"].strip():
                    return None
                delegate_to = _normalize_delegate_role(
                    obj.get("delegate_to", obj.get("to", "coder_escalation"))
                )
                delegate_mode = obj.get("delegate_mode", obj.get("mode_detail", "react"))
                # TD-21.4: same "repair, don't clamp" rule as the I| branch.
                if strict and delegate_to not in _valid_delegate_roles():
                    return None
                if strict and delegate_mode not in ("react", "repl"):
                    return None
                if delegate_to not in _valid_delegate_roles():
                    delegate_to = "coder_escalation"
                if delegate_mode not in ("react", "repl"):
                    delegate_mode = "react"
                return {
                    "mode": "investigate",
                    "answer": "",
                    "brief": obj.get("brief", ""),
                    "delegate_to": delegate_to,
                    "delegate_mode": delegate_mode,
                }
            if not _valid_direct_answer(obj.get("answer")):
                return None
            return {
                "mode": "direct",
                "answer": obj["answer"],
                "brief": "",
                "delegate_to": "",
                "delegate_mode": "react",
            }
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    # ── Bare text fallback — treat as direct answer (strict=False only) ──
    # TD-21.4: this is the worst of the silent defaults -- unrecognized
    # prose wrapped as a direct answer with no failure mode at all. When
    # strict, tell the caller so it can repair instead.
    if strict or not _valid_direct_answer(text):
        return None
    return {
        "mode": "direct",
        "answer": text,
        "brief": "",
        "delegate_to": "",
        "delegate_mode": "react",
    }


# TD-21.4: architect answers that plausibly ARE a genuine short answer (an
# MCQ letter, a short factual value) rather than un-rescued reasoning. This
# is the exact same threshold `_parse_architect_decision` already uses above
# (`len(raw_answer) > 50` marks a D| answer as "suspiciously long" reasoning
# rather than a real answer) -- reused here, not invented, so the failure
# path applies the identical judgment the parser already makes today.
_PLAUSIBLE_DIRECT_ANSWER_MAX_CHARS = 50

_DECISION_REPAIR_INSTRUCTION = (
    "Convert the architect's reply, given as the user message, into the "
    "routing decision it made. mode 'direct' means it gave (or was trying "
    "to give) a final answer to the question -- put that answer, copied "
    "verbatim, in `answer`. mode 'investigate' means it wants a specialist "
    "to do further work -- put the task description in `brief`, the "
    "specialist role it named in `delegate_to`, and the execution mode it "
    "named (or 'react' if none) in `delegate_mode`. Use an empty string for "
    "any field that does not apply to the mode you chose. Never invent an "
    "answer, brief, or role that is not already present in the reply. "
    "For mode 'direct', extract ONLY the final concise answer (or the complete "
    "corrected code if code was requested); NEVER copy long step-by-step "
    "derivations verbatim into `answer`. "
    "Put ONLY the concise final answer (or complete code when requested) in "
    "`answer` -- NEVER copy chain-of-thought or multi-paragraph reasoning "
    "into `answer` or `brief`."
)


def _repair_max_tokens() -> int:
    """Repair/typed-decision token cap (env-tunable, clamped >= 256)."""
    return max(256, _env_int("ORCHESTRATOR_ARCHITECT_REPAIR_MAX_TOKENS", 1536))


def _decision_repair_schema() -> dict:
    """TD-21.4 repair-turn schema. `delegate_to`/`delegate_mode` enums are
    derived from the SAME live allow-lists `_parse_architect_decision` already
    clamps against (`_valid_delegate_roles()`, and the `("react", "repl")`
    literal checked throughout this module) -- never invented values. Computed
    fresh per call since `_valid_delegate_roles()` reads the live stack
    registry and can change between calls."""
    delegate_roles = sorted(_valid_delegate_roles())
    return {
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": ["direct", "investigate"]},
            "delegate_to": {"type": "string", "enum": ["", *delegate_roles]},
            "delegate_mode": {"type": "string", "enum": ["", "react", "repl"]},
            "brief": {"type": "string"},
            "answer": {"type": "string"},
        },
        "required": ["mode"],
        "additionalProperties": False,
    }


def resolve_architect_decision(
    response: str,
    *,
    primitives: "LLMPrimitives",
    architect_role: str,
    site: str = "chat_delegation.architect_decision",
) -> dict:
    """TD-21.4: parse the architect's TOON/JSON control decision, repairing
    on a miss instead of ever serving unparsed prose as a user-visible answer
    or silently clamping an unrecognized role/mode.

    1. ``_parse_architect_decision(response, strict=True)`` -- the exact same
       fish the module always used (``~8`` stacked regexes plus the JSON
       branch), just refusing to guess. When this parses cleanly, its dict is
       returned UNCHANGED -- the happy path costs zero extra calls and is
       byte-identical to the pre-TD-21.4 behaviour.
    2. On a miss: ONE constrained extraction turn via
       ``parse_with_repair`` against ``_decision_repair_schema()``, on the
       live ``frontdoor`` backend when registered, otherwise ``architect_role``.
       A schema-invalid role or mode
       cannot come back from this turn: json-schema ``enum`` -- not a Python
       clamp -- is what makes an unrecognized value impossible to receive as
       "repaired".
    3. On repair failure: a typed failure the caller must handle explicitly.
       This function does not invent one on its own -- it maps the failure to
       whichever of TWO existing, already-wired sentinels the call sites
       understand, chosen by whether the raw text is plausibly a short direct
       answer:
         - short (``<= 50`` chars, the same threshold `_parse_architect_decision`
           already uses to judge a D| answer "not suspiciously long"): treat
           it AS a direct answer, verbatim -- no worse than what the pre-fix
           code already did for genuinely short unprefixed answers.
         - otherwise (long prose, i.e. exactly the case that used to leak to
           the user unexamined): return the existing ``"[ERROR: ...]"``
           answer sentinel, which `_architect_delegated_answer_inner`
           (`chat_delegation.py`) ALREADY special-cases
           (``decision_answer.startswith("[ERROR:")``) to end the loop and
           surface/escalate the failure -- no new plumbing needed downstream.
    """
    native = _parse_native_architect_decision(response)
    if native is not None:
        return native
    response = _strip_think(response).strip()
    strict = _parse_architect_decision(response, strict=True)
    if strict is not None:
        return strict

    rescued = _extract_boxed_or_final_answer(response)
    if rescued:
        return {
            "mode": "direct",
            "answer": rescued,
            "brief": "",
            "delegate_to": "",
            "delegate_mode": "react",
        }

    schema = _decision_repair_schema()
    backends = getattr(primitives, "_backends", None)
    repair_roles: list[str] = []
    if isinstance(backends, dict):
        for cand in ("coder_escalation", "frontdoor", architect_role):
            if backends.get(cand) is not None and cand not in repair_roles:
                repair_roles.append(cand)
    if not repair_roles:
        repair_roles = [architect_role]
    result = None
    for idx, repair_role in enumerate(repair_roles):
        is_last = idx == len(repair_roles) - 1
        _raw_complete = primitives_completer(primitives, repair_role, n_tokens=_repair_max_tokens())

        def complete(*a, _raw=_raw_complete, **k):
            out = _raw(*a, **k)
            if isinstance(out, str) and out.lstrip().startswith("[ERROR:"):
                low = out.lower()
                if (
                    _is_admission_failure(out)
                    or "timed out" in low
                    or "timeout" in low
                    or "connection" in low
                    or "unavailable" in low
                    or "503" in low
                ):
                    raise RuntimeError(out)
            return out

        try:
            with thinking_controls_scope(enable_thinking=False):
                result = parse_with_repair(
                    response,
                    schema=schema,
                    complete=complete,
                    instruction=_DECISION_REPAIR_INSTRUCTION,
                    site=site,
                    # TD-21.34: answer/brief must be model-produced content;
                    # classification fields are evidence-exempt.
                    require_evidence=True,
                    evidence_exempt={"mode", "delegate_to", "delegate_mode"},
                )
        except Exception as exc:  # noqa: BLE001
            if not is_last and (
                type(exc).__name__ == "AdmissionDenied" or _is_admission_failure(exc)
            ):
                log.warning(
                    "[architect-parse] repair on %s denied (%s); failing over", repair_role, exc
                )
                continue
            raise
        low_reason = str(result.reason).lower()
        if (
            not is_last
            and result.status == "failed"
            and (
                _is_admission_failure(result.reason)
                or "transport_error" in low_reason
                or "timed out" in low_reason
                or "timeout" in low_reason
            )
        ):
            log.warning(
                "[architect-parse] repair on %s transport/admission-failed; failing over",
                repair_role,
            )
            continue
        break
    _reject_reason = ""
    if result.status in ("parsed", "repaired"):
        _v = result.value
        _ans = _v.get("answer") or ""
        _brf = _v.get("brief") or ""
        if _v.get("mode") == "direct":
            if not _valid_direct_answer(_ans) and _valid_direct_answer(_brf):
                _v["answer"] = _brf
                _ans = _brf
            _ok = _valid_direct_answer(_ans)
            if not _ok:
                _reject_reason = (
                    "semantic_reject:empty_answer"
                    if not str(_ans).strip()
                    else "semantic_reject:invalid_direct_answer"
                )
        else:
            if (
                _v.get("mode") == "investigate"
                and not _brf.strip()
                and not (_v.get("delegate_to") or "").strip()
                and _valid_direct_answer(_ans)
            ):
                _v["mode"] = "direct"
            _ok = _v.get("mode") == "direct" or bool(_brf.strip())
            if not _ok:
                _reject_reason = "semantic_reject:empty_brief"
    else:
        _ok = False
    if _ok:
        value = result.value
        mode = value["mode"]
        if mode == "investigate":
            return {
                "mode": "investigate",
                "answer": "",
                "brief": value.get("brief", ""),
                "delegate_to": value.get("delegate_to") or "coder_escalation",
                "delegate_mode": value.get("delegate_mode") or "react",
            }
        return {
            "mode": "direct",
            "answer": value.get("answer", ""),
            "brief": "",
            "delegate_to": "",
            "delegate_mode": "react",
        }

    # Repair failed (transport error, or the extraction turn itself did not
    # validate). `decline_question` is never passed above, so `"declined"`
    # cannot occur here.
    raw = response.strip()
    if (
        _valid_direct_answer(raw)
        and not raw.startswith(("D|", "I|", "{"))
        and len(raw) <= _PLAUSIBLE_DIRECT_ANSWER_MAX_CHARS
    ):
        return {
            "mode": "direct",
            "answer": raw,
            "brief": "",
            "delegate_to": "",
            "delegate_mode": "react",
        }
    if not str(result.reason or "").strip():
        result.reason = _reject_reason or f"repair_{result.status}_no_reason"
    log.warning(
        "[architect-parse] TD-21.4 repair failed (site=%s, reason=%r); "
        "surfacing as an error instead of serving unparsed prose",
        site,
        result.reason,
    )
    return {
        "mode": "direct",
        "answer": f"[ERROR: architect decision unparseable: {result.reason}]",
        "brief": "",
        "delegate_to": "",
        "delegate_mode": "react",
    }


_DEFAULT_ARCHITECT_COMPUTE_N_TOKENS = 768
_DEFAULT_ARCHITECT_DECISION_N_TOKENS = 512
_DEFAULT_NON_ARCHITECT_COMPUTE_N_TOKENS = 512
_DEFAULT_NON_ARCHITECT_DECISION_N_TOKENS = 256
_DEGRADED_ARCHITECT_BUDGET_ROLES = frozenset({"architect_general"})


def _architect_budget_roles_from_stack_priors(
    stack_priors_path: Path = DEFAULT_STACK_PRIORS,
) -> frozenset[str] | None:
    """Return live architect roles from generated stack priors."""
    try:
        from src.registry.stack_priors import load_stack_priors_artifact, live_stack_role_records
    except Exception:
        return None

    if load_stack_priors_artifact(stack_priors_path) is None:
        return None
    return frozenset(
        role for role in live_stack_role_records(stack_priors_path) if role.startswith("architect_")
    )


def _architect_budget_roles(
    stack_priors_path: Path = DEFAULT_STACK_PRIORS,
) -> frozenset[str]:
    """Return roles that receive architect delegation budgets."""
    derived = _architect_budget_roles_from_stack_priors(stack_priors_path)
    return derived if derived is not None else _DEGRADED_ARCHITECT_BUDGET_ROLES


def _architect_compute_budget_map(
    stack_priors_path: Path = DEFAULT_STACK_PRIORS,
) -> dict[str, int]:
    """Return live architect compute budgets keyed by generated role."""
    return {
        role: _DEFAULT_ARCHITECT_COMPUTE_N_TOKENS
        for role in sorted(_architect_budget_roles(stack_priors_path))
    }


def _architect_decision_budget_map(
    stack_priors_path: Path = DEFAULT_STACK_PRIORS,
) -> dict[str, int]:
    """Return live architect decision budgets keyed by generated role."""
    return {
        role: _DEFAULT_ARCHITECT_DECISION_N_TOKENS
        for role in sorted(_architect_budget_roles(stack_priors_path))
    }


def _architect_decision_token_budget(
    role: str,
    *,
    stack_priors_path: Path = DEFAULT_STACK_PRIORS,
) -> int:
    """Token budget for architect routing decision (turn 0)."""
    cfg = _delegation_config()
    default = _architect_decision_budget_map(stack_priors_path).get(
        role,
        _DEFAULT_NON_ARCHITECT_DECISION_N_TOKENS,
    )
    if cfg.architect_decision_n_tokens_override > 0:
        return max(64, cfg.architect_decision_n_tokens_override)
    return max(64, default)


def _architect_compute_token_budget(
    role: str,
    *,
    stack_priors_path: Path = DEFAULT_STACK_PRIORS,
) -> int:
    """Token budget for architect computation follow-up turns."""
    cfg = _delegation_config()
    default = _architect_compute_budget_map(stack_priors_path).get(
        role,
        _DEFAULT_NON_ARCHITECT_COMPUTE_N_TOKENS,
    )
    if cfg.architect_compute_n_tokens_override > 0:
        return max(128, cfg.architect_compute_n_tokens_override)
    return max(128, default)


def __getattr__(name: str) -> object:
    """Preserve legacy budget-map imports without freezing live role tables."""
    if name == "_ARCHITECT_TOKEN_BUDGET":
        return _architect_compute_budget_map()
    if name == "_ARCHITECT_DECISION_BUDGET":
        return _architect_decision_budget_map()
    raise AttributeError(name)


def _classify_failure_reason(exc: Exception) -> str:
    """Map inference failure text to a stable delegated break_reason."""
    text = str(exc).lower()
    if "lock timeout" in text:
        return "pre_delegation_lock_timeout"
    if "deadline exceeded" in text:
        return "deadline_exceeded"
    if "cancelled" in text or "canceled" in text:
        return "request_cancelled"
    if "timed out" in text or "timeout" in text:
        return "request_timeout"
    return "pre_delegation_architect_error"


# TD-21.5: the MCQ-misroute re-prompt's letter recovery. A closed set of
# exactly 4 values -- schema `enum`, not a regex, is what makes an
# off-set value structurally impossible to receive as "repaired".
_MCQ_LETTER_REPAIR_SCHEMA: dict = {
    "type": "object",
    "properties": {"letter": {"type": "string", "enum": ["A", "B", "C", "D"]}},
    "required": ["letter"],
    "additionalProperties": False,
}

_MCQ_LETTER_REPAIR_INSTRUCTION = (
    "The reply, given as the user message, was asked to answer a "
    "multiple-choice question with exactly one letter A-D. Read the reply "
    "and report which letter it gave (or clearly meant to give) in "
    "`letter`. Never guess a letter the reply does not itself support."
)



# ── WAVE-BT-1 SITE #1: MCQ-misroute forced answer as a 1-token native enum ──
# Option-label lines: "A)", "A.", "A]", "A:", "(A)" at line start.
_MCQ_OPTION_LABEL_RE = re.compile(r"(?:^|\n)\s*\(?([A-J])\s*[).\]:]", re.MULTILINE)
_FALSEY_ENV = ("0", "false", "off", "no")


def _mcq_misroute_native_typed_enabled() -> bool:
    """``ORCHESTRATOR_MCQ_MISROUTE_NATIVE_TYPED`` (default ON)."""
    raw = os.environ.get("ORCHESTRATOR_MCQ_MISROUTE_NATIVE_TYPED", "1")
    return raw.strip().lower() not in _FALSEY_ENV


def _mcq_option_letters(question: str) -> list[str]:
    """Valid option letters: always A-D, extended contiguously through E..J when labelled."""
    found = set(_MCQ_OPTION_LABEL_RE.findall(question or ""))
    letters = ["A", "B", "C", "D"]
    for letter in "EFGHIJ":
        if letter not in found:
            break
        letters.append(letter)
    return letters


def _mcq_letter_grammar(letters: list[str]) -> str:
    """GBNF whose only strings are the option letters, e.g. ``root ::= "A" | "B"``."""
    return "root ::= " + " | ".join(f'"{letter}"' for letter in letters)


def _mcq_native_typed_letter(
    question: str, primitives: "LLMPrimitives", architect_role: str
) -> str | None:
    """One grammar-constrained call (thinking OFF, ``n_tokens=4``); ``None`` when invalid."""
    from src.chat_completions_roles import thinking_off

    letters = _mcq_option_letters(question)
    prompt = (
        "This is a multiple-choice question. Answer with exactly one option letter "
        f"({', '.join(letters)}).\n\nQuestion: {question[:2000]}\n\nAnswer:"
    )
    with thinking_off():
        out = primitives.llm_call(
            neutralise_control_tokens(prompt),  # CT-12.3c
            role=architect_role,
            skip_suffix=True,
            n_tokens=4,
            grammar=_mcq_letter_grammar(letters),
            temperature=0.0,
        )
    letter = _strip_think(str(out or "")).strip()
    return letter if letter in letters else None


# ── WAVE-BT-1 SITE #2: Phase-A 2-phase think -> typed decision ──
# Mode (ORCHESTRATOR_PHASE_A_TYPED_DECISION_MODE, default "shadow"):
#   off     -- never fires; Phase-A is byte-identical to pre-BT.
#   shadow  -- fires ONLY on a terminal miss: the forced-answer retry is
#              exhausted and Phase-A would otherwise fail with
#              unparseable_output. Clean parses and recoverable misses add
#              zero calls / zero latency; telemetry records the trigger.
#   enforce -- additionally fires on the FIRST miss (empty D|, think-only,
#              DSML leak, brief leak, unexecuted code) in place of the
#              free-form nudge, and on ambiguous turn-0 bare-text fallbacks.
# The reasoning call itself (thinking budget, skip_suffix, early-stop hook)
# is never altered; the typed call is a SEPARATE thinking-off call fed the
# question plus the tail of that reasoning.
PHASE_A_TYPED_DECISION_MODES = ("off", "shadow", "enforce")
_PHASE_A_REASONING_TAIL_CHARS = 2000
_PHASE_A_TYPED_N_TOKENS = 512
_TYPED_TAG_RE = re.compile(r"</?\s*(?:answer|delegate|think)\b", re.I)


def phase_a_typed_decision_mode() -> str:
    raw = os.environ.get("ORCHESTRATOR_PHASE_A_TYPED_DECISION_MODE", "enforce").strip().lower()
    return raw if raw in PHASE_A_TYPED_DECISION_MODES else "enforce"


def _phase_a_typed_fast_role(architect_role: str) -> str | None:
    """Cheap role for typed extraction (None = stay on the architect role)."""
    from src.backends.repl_thinking_budget import DS41F_ROLES

    env_raw = os.environ.get("ORCHESTRATOR_PHASE_A_TYPED_FAST_ROLE")
    raw = (env_raw if env_raw is not None else "frontdoor").strip()
    if env_raw is None and architect_role in DS41F_ROLES:
        try:
            from src.api.routes.worker_fast_routing import is_fast_worker_feature_ready

            if is_fast_worker_feature_ready("worker_fast_routing"):
                raw = "worker_fast"
        except Exception:  # fail-open: keep default
            pass
    if raw.lower() in ("", "off", "none") or architect_role not in DS41F_ROLES:
        return None
    return raw if raw != architect_role else None


def _phase_a_typed_schema() -> dict:
    """``action`` enum plus the TD-21.4 repair-schema role/mode enums (live allow-lists)."""
    props = _decision_repair_schema()["properties"]
    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["direct", "delegate", "compute"]},
            "answer": {"type": "string"},
            "brief": {"type": "string"},
            "delegate_to": props["delegate_to"],
            "delegate_mode": props["delegate_mode"],
        },
        "required": ["action", "answer", "brief", "delegate_to", "delegate_mode"],
        "additionalProperties": False,
    }


def phase_a_reasoning_summary(raw: object, max_chars: int = _PHASE_A_REASONING_TAIL_CHARS) -> str:
    """Tail of the architect's reasoning (orphan/closed/unclosed think, else visible text)."""
    text = str(raw or "")
    reasoning, _rest = _split_think(text)
    if not reasoning:
        match = re.search(r"<think>(.*?)(?:</think>|\Z)", text, re.S | re.I)
        reasoning = match.group(1) if match else _strip_think(text)
    if _has_dsml_markup(reasoning):
        reasoning = _strip_dsml_markup(reasoning)
    return reasoning.strip()[-max_chars:]


def _coerce_typed_phase_a(out: object) -> dict | None:
    """Validate a typed reply; any leak, protocol prefix, or bad shape -> ``None`` (fail-open)."""
    text = _strip_think(str(out or "")).strip()
    if not text or text.startswith("[ERROR:"):
        return None
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    action = obj.get("action")
    answer = str(obj.get("answer") or "").strip()
    brief = str(obj.get("brief") or "").strip()
    if action == "direct":
        if (
            not _valid_direct_answer(answer)
            or answer.startswith(("D|", "I|"))
            or "[ERROR:" in answer.upper()
            or _TYPED_TAG_RE.search(answer)
            or _architect_output_leak(f"D|{answer}")
        ):
            return None
        return {
            "action": "direct",
            "mode": "direct",
            "answer": answer,
            "brief": "",
            "delegate_to": "",
            "delegate_mode": "react",
        }
    if action == "delegate":
        if not brief or _TYPED_TAG_RE.search(brief) or _has_dsml_markup(brief):
            return None
        roles = _valid_delegate_roles()
        role = str(obj.get("delegate_to") or "") or "coder_escalation"
        if role not in roles:
            return None
        mode = str(obj.get("delegate_mode") or "") or "react"
        if mode not in ("react", "repl"):
            return None
        return {
            "action": "delegate",
            "mode": "investigate",
            "answer": "",
            "brief": brief,
            "delegate_to": role,
            "delegate_mode": mode,
        }
    if action == "compute":
        return {"action": "compute"}
    return None


def emit_typed_phase_a_decision(
    question: str,
    reasoning: str,
    *,
    primitives: "LLMPrimitives",
    architect_role: str,
    n_tokens: int | None = None,
) -> dict | None:
    """Phase 2 of think -> typed: a json_schema-constrained, thinking-off decision.

    Returns a decision dict with an extra ``action`` key, or ``None`` when the
    typed reply is invalid (callers then keep their legacy ladder). Raises on
    transport errors; callers catch.
    """
    from src.chat_completions_roles import thinking_off

    prompt = (
        "Emit the final routing decision for the question as JSON, based on the "
        "architect's reasoning below (do not re-solve from scratch).\n"
        "action \"direct\": put only the concise final answer in `answer`.\n"
        "action \"delegate\": put a concise self-contained task in `brief`, the "
        "specialist in `delegate_to`, and the execution mode in `delegate_mode`.\n"
        "action \"compute\": the reasoning still needs code execution to reach an answer.\n"
        "Use empty strings for fields that do not apply.\n\n"
        f"Question:\n{question[:4000]}\n\n"
        f"Architect reasoning (tail):\n{reasoning}\n\nDecision JSON:"
    )
    def _call(role: str):
        with thinking_off():
            return primitives.llm_call(
                neutralise_control_tokens(prompt),  # CT-12.3c
                role=role,
                skip_suffix=True,
                n_tokens=_PHASE_A_TYPED_N_TOKENS if n_tokens is None else n_tokens,
                json_schema=_phase_a_typed_schema(),
                temperature=0.0,
            )

    fast_role = _phase_a_typed_fast_role(architect_role)
    urls = getattr(primitives, "server_urls", None)
    candidates = [fast_role] if fast_role else []
    if fast_role == "worker_fast" and "frontdoor" != architect_role:
        candidates.append("frontdoor")
    for cand in candidates:
        if not (isinstance(urls, dict) and cand in urls):
            continue
        try:
            raw_reply = _call(cand)
            if isinstance(raw_reply, str) and raw_reply.lstrip().startswith("[ERROR"):
                if cand == "worker_fast":
                    from src.api.routes.worker_fast_routing import mark_worker_fast_unhealthy

                    mark_worker_fast_unhealthy()
                continue
            result = _coerce_typed_phase_a(raw_reply)
            if result is not None:
                return result
        except Exception as exc:  # fail-open to next role / architect role
            log.debug("typed fast-role %s failed: %s", cand, exc)
            if cand == "worker_fast":
                try:
                    from src.api.routes.worker_fast_routing import mark_worker_fast_unhealthy

                    mark_worker_fast_unhealthy()
                except Exception:
                    pass
    return _coerce_typed_phase_a(_call(architect_role))


def render_typed_phase_a_decision(decision: dict) -> str | None:
    """Canonical native-tag form, read first by ``_parse_native_architect_decision``."""
    if decision.get("action") == "direct":
        return f"<answer>{decision['answer']}</answer>"
    if decision.get("action") == "delegate":
        return (
            f'<delegate to="{decision["delegate_to"]}" mode="{decision["delegate_mode"]}">'
            f"{decision['brief']}</delegate>"
        )
    return None


def _apply_decision_guards(
    decision: dict,
    question: str,
    loop: int,
    primitives: "LLMPrimitives",
    architect_role: str,
) -> dict:
    """Apply guard clauses to architect decision (MCQ misroute, short-answer, coding task).

    Returns:
        Potentially modified decision dict.
    """
    # ── MCQ misroute guard ──
    # If the question is multiple-choice (has A/B/C/D options) and the
    # architect tries to delegate, force a direct answer.  Specialists
    # cannot reason about factual/science MCQ — delegation just wastes
    # 50-300s and usually returns a wrong answer.
    if decision["mode"] == "investigate" and loop == 0:
        _mcq_re = re.compile(
            r"(?:^|\n)\s*[A-D]\s*[).\]]",  # A) or A. or A]
            re.MULTILINE,
        )
        if _mcq_re.search(question):
            log.warning(
                "MCQ misroute blocked: architect tried to delegate factual MCQ "
                "(brief=%s), forcing direct answer",
                decision["brief"][:80],
            )
            # Re-prompt the architect with a forced direct-answer instruction
            force_prompt = (
                f"This is a multiple-choice question. You MUST answer directly.\n"
                f"Respond with D| followed by the letter (A, B, C, or D). No delegation.\n"
                f"Do NOT explain your reasoning. Output ONLY the decision line.\n\n"
                f"Question: {question[:2000]}\n\n"
                f"Answer with the letter only (A, B, C, or D).\n\nDecision:"
            )
            # WAVE-BT-1: 1-token grammar-constrained letter first; the legacy
            # prose + repair ladder below stays as the fail-open fallback.
            typed_letter = None
            if _mcq_misroute_native_typed_enabled():
                try:
                    typed_letter = _mcq_native_typed_letter(question, primitives, architect_role)
                except Exception as exc:  # noqa: BLE001
                    log.warning("MCQ misroute native typed call failed: %s", exc)
            if typed_letter:
                decision = {
                    "mode": "direct",
                    "answer": typed_letter,
                    "brief": "",
                    "delegate_to": "",
                    "delegate_mode": "react",
                }
                log.info("MCQ misroute recovered (native typed): D|%s", typed_letter)
            else:
                try:
                    from src.chat_completions_roles import thinking_off

                    # RI-23: a 128-token letter answer — thinking OFF on the chat lane
                    # (no-op while thinking_roles_chat_lane is off).
                    with thinking_off():
                        forced_raw = primitives.llm_call(
                            neutralise_control_tokens(force_prompt),  # CT-12.3c
                            role=architect_role,
                            skip_suffix=True,
                            n_tokens=128,
                        )
                    forced_stripped = _strip_think(forced_raw).strip()
                    forced_decision = _extract_toon_decision(forced_stripped)
                    if forced_decision and forced_decision.startswith("D|"):
                        decision = _parse_architect_decision(forced_decision)
                        log.info("MCQ misroute recovered: architect answered D|%s", decision["answer"])
                    else:
                        # Cheap fish first (unchanged): extract any single
                        # letter A-D. Strip D|/I| prefix first to avoid matching
                        # the protocol marker as an MCQ letter.
                        _cleaned = re.sub(r"^[DI]\|", "", forced_stripped).strip()
                        letter_match = re.search(r"\b([A-D])\b", _cleaned)
                        if letter_match:
                            decision = {
                                "mode": "direct",
                                "answer": letter_match.group(1),
                                "brief": "",
                                "delegate_to": "",
                                "delegate_mode": "react",
                            }
                            log.info(
                                "MCQ misroute recovered (letter extract): D|%s", decision["answer"]
                            )
                        else:
                            # TD-21.5: the fish missed -- one native-enum repair
                            # turn on the SAME closed set (A-D), same
                            # architect_role, instead of leaving the previous
                            # mis-routed "investigate" decision silently in place
                            # with no attempt at all.
                            letter_result = parse_with_repair(
                                forced_stripped,
                                schema=_MCQ_LETTER_REPAIR_SCHEMA,
                                complete=primitives_completer(primitives, architect_role),
                                instruction=_MCQ_LETTER_REPAIR_INSTRUCTION,
                                site="chat_delegation_decision.mcq_misroute_letter",
                                # TD-21.34: the instruction already says "never guess a
                                # letter the reply does not itself support" -- the
                                # letter is an extracted fact (which letter the reply
                                # gave), not a classification, so require_evidence
                                # enforces the same contract the docstring promises.
                                require_evidence=True,
                            )
                            if letter_result.status in ("parsed", "repaired"):
                                decision = {
                                    "mode": "direct",
                                    "answer": letter_result.value["letter"],
                                    "brief": "",
                                    "delegate_to": "",
                                    "delegate_mode": "react",
                                }
                                log.info("MCQ misroute recovered (repair): D|%s", decision["answer"])
                            else:
                                # On a miss, keep the previous decision as-is.
                                # It is already a schema-valid "investigate"
                                # decision (not fabricated prose or a clamped
                                # role) -- falling back to it is a safe no-op,
                                # unlike TD-21.4's bare-text fallback.
                                log.warning(
                                    "MCQ misroute letter repair failed (reason=%r); "
                                    "keeping prior decision",
                                    letter_result.reason,
                                )
                except Exception as exc:
                    log.warning("MCQ misroute re-prompt failed: %s", exc)

    # ── Internal delegation memo guard (Wave CD) ──
    if decision["mode"] == "direct" and loop == 0:
        _ans = str(decision.get("answer", "") or "").strip()
        if len(_ans) < 240 and "```" not in _ans and "=" not in _ans:
            _memo = re.search(
                r"\bdelegate\s+to\s+(coder_escalation|worker_general|worker_math|worker_summarize)\b",
                _ans,
                re.IGNORECASE,
            )
            if _memo:
                decision = {
                    "mode": "investigate",
                    "answer": "",
                    "brief": _ans,
                    "delegate_to": _memo.group(1).lower(),
                    "delegate_mode": "react",
                }

    # ── Short-answer delegation guard ──
    # If the architect wants to delegate but the brief is essentially a
    # computed answer (short, numeric, or a factual statement), force
    # direct answer.  This catches: architect solves "soda bottle costs
    # $1.50" in <think>, then delegates "compute the cost" to coder who
    # has nothing to add.  The coder burns 50-300s round-tripping the
    # answer the architect already has.
    if decision["mode"] == "investigate" and loop == 0:
        brief = decision["brief"]
        _code_delegate = decision["delegate_to"] == "coder_escalation"
        _code_signals_in_q = any(
            sig in question
            for sig in (
                "INPUT FORMAT",
                "OUTPUT FORMAT",
                "SAMPLE INPUT",
                "Write a Python",
                "def ",
                "```python",
            )
        )
        # If delegating to coder but the question is NOT a coding task,
        # the architect is misrouting a factual/math question.
        if _code_delegate and not _code_signals_in_q:
            # Check if the brief looks like a computed answer rather
            # than a genuine implementation task.
            brief_words = brief.split()
            brief_is_short = len(brief_words) < 15
            brief_has_number = bool(re.search(r"\d+\.?\d*", brief))
            if brief_is_short and brief_has_number:
                log.warning(
                    "Short-answer delegation blocked: architect delegated "
                    "D|%s to %s for non-code question, forcing direct. "
                    "Brief: %s",
                    brief[:30],
                    decision["delegate_to"],
                    brief[:80],
                )
                # Extract the numeric answer from the brief
                number_match = re.search(r"[\d]+\.?\d*", brief)
                forced_answer = number_match.group(0) if number_match else brief
                decision = {
                    "mode": "direct",
                    "answer": forced_answer,
                    "brief": "",
                    "delegate_to": "",
                    "delegate_mode": "react",
                }

    # ── Coding task direct-answer guard ──
    # If the question asks for code (algorithmic, function, or implementation tasks)
    # and the architect gives a short direct answer instead of delegating,
    # force delegation to coder.  The scorer expects runnable code, not a
    # numeric value like "4" or "-1".
    if decision["mode"] == "direct" and loop == 0:
        _code_signals = (
            "INPUT FORMAT",
            "OUTPUT FORMAT",
            "SAMPLE INPUT",
            "SAMPLE OUTPUT",
            "reads from stdin",
            "writes to stdout",
            "Write a Python solution",
            "Write a Python function",
            "def ",
            "```python",
            "Include proper type hints",
            "handle edge cases",
        )
        if any(sig in question for sig in _code_signals):
            short_answer = decision["answer"].strip()
            # Only intercept short answers (not full programs)
            if len(short_answer) < 50 and not short_answer.startswith(("import", "def ", "class ")):
                log.warning(
                    "Code direct-answer blocked: architect answered D|%s for coding "
                    "question, forcing delegation to coder_escalation",
                    short_answer[:30],
                )
                # Don't leak the architect's numeric guess to the
                # coder — it causes hardcoded FINAL(N) instead of
                # a general solution.
                hint = ""  # Never seed code with an unverified direct answer.
                decision = {
                    "mode": "investigate",
                    "answer": "",
                    "brief": f"Implement a complete Python solution that reads from stdin and writes to stdout.{hint}",
                    "delegate_to": "coder_escalation",
                    "delegate_mode": "repl",
                }

    return decision
