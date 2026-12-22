"""Specialist-report compression + handle storage helpers.

Extracted from src/api/routes/chat_delegation.py during the 2026-05-22 Task-C
Phase 2 refactor. chat_delegation.py re-exports every public name here.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from src.delegation_reports import store_report
from src.roles import Role
from src.security.control_tokens import neutralise_control_tokens

from .worker_fast_routing import llm_call_with_fast_worker_fallback

from .chat_delegation_config import (
    DelegationConfig,
    _delegation_config,
    _normalize_delegate_role,
)

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from src.llm_primitives import LLMPrimitives


def _trim_block(text: str, max_chars: int) -> str:
    body = (text or "").strip()
    if max_chars <= 0:
        return ""
    if len(body) <= max_chars:
        return body
    # WAVE-BS-1: keep head AND tail -- final computed answers live at the end
    # of specialist output and must survive trimming.
    marker = "\n...[truncated]...\n"
    if max_chars <= len(marker) + 8:
        return body[:max_chars].rstrip() + "..."
    room = max_chars - len(marker)
    half = room // 2
    tail = room - half
    return body[:half].rstrip() + marker + body[-tail:].lstrip()


# Verbatim tail of a specialist report carried alongside any summary so the
# synthesis phase always sees the final computed answer.
_REPORT_TAIL_CHARS = 800


def _with_report_tail(summary: str, report: str) -> str:
    text = (report or "").strip()
    summary = (summary or "").strip()
    if not text:
        return summary
    tail = text[-_REPORT_TAIL_CHARS:].strip()
    if not tail or tail in summary:
        return summary
    return f"{summary}\n\nReport tail (verbatim):\n{tail}"


def _store_report_handle(
    report: str,
    delegate_to: str,
    cfg: DelegationConfig | None = None,
) -> dict[str, str] | None:
    cfg = cfg or _delegation_config()
    text = (report or "").strip()
    if not text:
        return None
    try:
        return store_report(text, delegate_to)
    except Exception as exc:
        if cfg.trace_enabled:
            log.warning("Failed to persist delegation report handle: %s", exc)
        return None


def _to_report_handle_text(handle: dict[str, str], summary: str) -> str:
    return (
        f"[REPORT_HANDLE id={handle.get('id')} chars={handle.get('chars')} "
        f"sha16={handle.get('sha16')}]\n"
        f"Summary:\n{(summary or '').strip()}"
    )


_CODER_ROLES = frozenset({str(Role.CODER_ESCALATION)})
_SEARCH_ROLES = frozenset({str(Role.WORKER_GENERAL)})

_CODER_PREAMBLE = "You are {role}. Execute the delegated coding task quickly.\n\n"

_SEARCH_PREAMBLE = (
    "You are {role}. Execute the delegated task.\n\n"
    "You have a Python REPL with these tools:\n"
    "  web_search(query)        — search the web, returns results\n"
    "  web_fetch(url)           — fetch a URL's content\n"
    '  CALL("web_research", query="...") — deep web research with synthesis\n'
    "For factual questions, ALWAYS use web_search() before answering.\n"
    "For math/computation, write Python code — do NOT compute in your head.\n\n"
)

_DEFAULT_PREAMBLE = "You are {role}. Execute the delegated task.\n\n"


_ROLE_CONTINUATION_REMINDER = "[Role instructions anchored in turn 0; stay within declared scope.]"
_SCOPE_RE = re.compile(r"\[SCOPE\b([^\]]*)\]")
_SCOPE_KV_RE = re.compile(r"(target|forbidden|accept)=(.*?)(?=\s+(?:target|forbidden|accept)=|$)")


def _parse_inline_scope(brief: str) -> dict | None:
    """Parse ``[SCOPE target=a,b forbidden=c accept=cmd]`` metadata from a brief."""
    m = _SCOPE_RE.search(brief or "")
    if not m:
        return None
    kv = {k: v.strip() for k, v in _SCOPE_KV_RE.findall(m.group(1).strip())}
    split = lambda v: [x.strip() for x in v.split(",") if x.strip()]  # noqa: E731
    return {
        "target_files": split(kv.get("target", "")),
        "forbidden_files": split(kv.get("forbidden", "")),
        "acceptance_cmd": kv.get("accept", ""),
    }


def _render_scope_fence(fence: dict | None) -> str:
    if not fence:
        return ""

    def _lst(v: object) -> str:
        if isinstance(v, (list, tuple)):
            return ", ".join(str(x) for x in v)
        return str(v or "")

    lines = ["Anti-Ceremony & File-Boundary Contract:"]
    lines.append(
        "- Work ONLY on target_files: " + (_lst(fence.get("target_files")) or "(as briefed)")
    )
    forb = _lst(fence.get("forbidden_files"))
    lines.append(
        "- DO NOT read governance docs or touch forbidden_files" + (f": {forb}" if forb else "")
    )
    lines.append("- <=6 locate calls (grep/ls/read) before your first edit")
    if fence.get("acceptance_cmd"):
        lines.append(f"- Acceptance: {fence['acceptance_cmd']}")
    ag = _lst(fence.get("anti_goals"))
    if ag:
        lines.append(f"- Anti-goals: {ag}")
    return "\n".join(lines) + "\n\n"


def _build_compact_specialist_prompt(
    delegate_to: str,
    question: str,
    brief: str,
    turn: int,
    last_output: str,
    last_error: str,
    scope_fence: dict | None = None,
    *,
    is_coding: bool = False,
    separate_system: bool = False,
    ctx_for_specialist: str = "",
    corpus_ctx: str = "",
    count_tokens=None,
) -> str | tuple[str, str]:
    """Compact specialist prompt for delegated mode to reduce prefill cost."""
    from src.features import features as _features

    from .esc_control_packet import arm1_enabled

    packet_on = arm1_enabled()
    fence_on = bool(_features().delegation_scope_fence)
    delegate_role = _normalize_delegate_role(delegate_to)
    # Load role-specific instructions if available (hot-swap)
    role_instructions = ""
    try:
        from src.prompt_builders.resolver import resolve_prompt
        from src.prompt_builders.agent_file import with_agent_file

        role_text = with_agent_file(
            resolve_prompt(delegate_role, "", subdir="roles"), delegate_role
        )
        if role_text:
            role_instructions = role_text.strip() + "\n\n"
    except Exception:
        pass
    fence_block = ""
    if fence_on:
        if turn > 0 and not packet_on:
            role_instructions = _ROLE_CONTINUATION_REMINDER + "\n\n"
        fence_block = _render_scope_fence(scope_fence or _parse_inline_scope(brief))

    # Role-appropriate preamble
    if delegate_role in _CODER_ROLES:
        preamble = _CODER_PREAMBLE.format(role=delegate_role)
    elif delegate_role in _SEARCH_ROLES:
        preamble = _SEARCH_PREAMBLE.format(role=delegate_role)
    else:
        preamble = _DEFAULT_PREAMBLE.format(role=delegate_role)

    output_instruction = (
        "Output ONLY a single complete, runnable ```python solution block (with brief inline "
        "comments if needed). Do NOT write multi-paragraph prose derivations before or after the code.\n"
        if delegate_role in _CODER_ROLES and is_coding
        else (
            "Output Python code only when computation is required. "
            "If you already have a complete implementation/report, output it directly. "
            "If executing in REPL, end with FINAL(answer) when possible.\n"
        )
    )
    prompt = (
        f"{preamble}"
        f"{role_instructions}"
        f"{fence_block}"
        f"User question:\n{question}\n\n"
        f"Architect guidance:\n{brief}\n\n"
        f"{output_instruction}"
    )
    system = None
    if separate_system and delegate_role in _CODER_ROLES and is_coding:
        system = (
            "You are an expert competitive programmer. Output ONLY a single complete, runnable "
            "```python solution block (reading from sys.stdin and printing to stdout when applicable). "
            "Do NOT write prose derivations, manual trace tables, or explanations before or after the code."
        )
        prompt = (
            f"{fence_block}User question:\n{question}\n\nArchitect guidance:\n{brief}\n\n"
            "Output the complete Python solution now:\n"
        )
    from src.prompt_builders.untrusted_data import (
        append_untrusted_data_field,
        delegation_untrusted_data_field,
    )

    if packet_on:
        from .esc_control_packet import EditSpan, Track, build_packet, digest, visible_edit_spans

        if not callable(count_tokens):
            raise ValueError("Arm 1 requires a recipient tokenizer")
        # These are switch-visible context blocks, not inferred file contents.
        # A caller must retrieve any missing file/signature evidence through the REPL.
        edit_spans, missing_spans = visible_edit_spans(
            "\n".join((question, brief, ctx_for_specialist, corpus_ctx))
        )
        spans = edit_spans + tuple(
            EditSpan(label, 1, text, digest(text))
            for label, text in (("REPL context", ctx_for_specialist), ("corpus context", corpus_ctx))
            if text
        )
        packet = build_packet(
            rules=f"{preamble}{role_instructions}{output_instruction}",
            task=question,
            snapshot=digest(
                ctx_for_specialist + "\0" + corpus_ctx + "\0"
                + "\n".join(f"{span.path}:{span.start}:{span.sha256}" for span in spans)
            ),
            spans=spans,
            tracks=(Track(brief, "unverified", last_error or "no test result supplied", last_error),),
            pointers=(brief, last_error),
            count_tokens=count_tokens,
            latest_error=last_error,
            next_action=brief + ("\nLatest output:\n" + last_output if last_output else ""),
            missing=missing_spans + (
                "Caller/test contracts not supplied must be retrieved through tools.",
            ),
        )
        prompt = packet.text
        if fence_block:
            prompt += "\n" + fence_block
        return (system, prompt) if system is not None else prompt

    # Keep available evidence visible in compact mode, including separate-system calls.
    prompt = append_untrusted_data_field(
        prompt, [("specialist context", ctx_for_specialist), ("corpus context", corpus_ctx)]
    )

    if delegation_untrusted_data_field():
        # AEI-LAUNDER-FIX-1: previous-turn signals ride in a labelled data block, not the instruction.
        if turn > 0 and (last_output or last_error):
            prompt = append_untrusted_data_field(
                prompt,
                [
                    ("previous turn output", _trim_block(last_output, 600) if last_output else ""),
                    ("previous turn error", _trim_block(last_error, 400) if last_error else ""),
                ],
            )
    else:
        if turn > 0 and (last_output or last_error):
            prompt += "\nPrevious turn signals:\n"
            if last_output:
                prompt += f"- output: {_trim_block(last_output, 600)}\n"
            if last_error:
                prompt += f"- error: {_trim_block(last_error, 400)}\n"
    # CT-12.3c: question, architect brief and previous-turn REPL signals are untrusted.
    prompt = neutralise_control_tokens(prompt)
    return (system, prompt) if system is not None else prompt


def _maybe_summarize_specialist_report(
    report: str,
    question: str,
    primitives: "LLMPrimitives",
    *,
    force: bool = False,
) -> str:
    """Summarize oversized specialist reports via worker_summarize."""
    cfg = _delegation_config()
    text = (report or "").strip()
    if not text:
        return report
    if not cfg.summarize_long_reports:
        return report
    if not force and len(text) < cfg.summarize_report_chars:
        return report
    from src.prompt_builders.untrusted_data import (
        append_untrusted_data_field,
        delegation_untrusted_data_field,
    )

    if delegation_untrusted_data_field():
        # AEI-LAUNDER-FIX-1: the report rides in a labelled data block, not the instruction.
        prompt = append_untrusted_data_field(
            "Summarize the specialist report (given below as data) for the architect. Keep only actionable "
            "implementation details and final recommendation. Max 12 bullets, no fluff.\n\n"
            f"Question:\n{question[:1200]}",
            [("specialist report", text[:12000])],
        )
    else:
        prompt = (
            "Summarize the specialist report for the architect. Keep only actionable "
            "implementation details and final recommendation. Max 12 bullets, no fluff.\n\n"
            f"Question:\n{question[:1200]}\n\n"
            f"Specialist report:\n{text[:12000]}"
        )
    try:
        from src.backends.repl_thinking_budget import thinking_controls_scope
        from src.chat_completions_roles import thinking_off

        with thinking_off(), thinking_controls_scope(enable_thinking=False):
            summarized = llm_call_with_fast_worker_fallback(
                primitives,
                neutralise_control_tokens(prompt),  # CT-12.3c: specialist report is untrusted
                fallback_role="worker_summarize",
                skip_suffix=True,
                n_tokens=cfg.summarize_n_tokens,
            )
        summarized = (summarized or "").strip()
        if summarized:
            if cfg.trace_enabled:
                log.warning(
                    "Delegation summarize: report_chars=%d -> summary_chars=%d",
                    len(text),
                    len(summarized),
                )
            return _with_report_tail(summarized, text)
    except Exception as exc:
        if cfg.trace_enabled:
            log.warning("Delegation summarize failed, keeping original report: %s", exc)
    return report


def _compress_report_for_loop(
    report: str,
    question: str,
    primitives: "LLMPrimitives",
    delegate_to: str,
    *,
    skip_summary: bool = False,
) -> tuple[str, dict[str, str] | None]:
    """Persist long reports and return compact handle+summary text.

    skip_summary: the caller uses the full report (rescued), so any summary
    would be discarded — persist the handle as usual but skip the
    worker_summarize LLM call and return the report unchanged.
    """
    cfg = _delegation_config()
    text = (report or "").strip()
    if not text:
        return report, None
    if skip_summary:
        handle = None
        if cfg.report_handles and len(text) >= cfg.report_handle_chars:
            handle = _store_report_handle(text, delegate_to, cfg=cfg)
        return report, handle
    if not cfg.report_handles:
        return _maybe_summarize_specialist_report(text, question, primitives), None
    if len(text) < cfg.report_handle_chars:
        return _maybe_summarize_specialist_report(text, question, primitives), None
    handle = _store_report_handle(text, delegate_to, cfg=cfg)
    if handle is None:
        return _maybe_summarize_specialist_report(text, question, primitives), None
    summary = _maybe_summarize_specialist_report(text, question, primitives, force=True)
    return _to_report_handle_text(handle, summary), handle
