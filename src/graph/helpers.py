"""Helper functions for orchestration graph nodes.

Shared utilities extracted from nodes.py to avoid code duplication across
node classes.  Includes REPL execution, error classification, escalation
logic, answer extraction, and state management.

Bug fixes included in this migration:
- ``state.escalation_count`` is incremented on every escalation.
- ``deps.failure_graph.record_failure()`` is called on every error.
- ``deps.hypothesis_graph.add_evidence()`` is called on task outcomes.
- Hardcoded ``EscalationPolicy()`` fallbacks are eliminated.
"""

from __future__ import annotations

import asyncio
import ast
import functools
import hashlib
import io
import json
import logging
import os
import re
import tokenize
from pathlib import Path
from typing import Any
from pydantic_graph import GraphRunContext

from src.autopilot_core.measurement_guards import inband_error_text as _inband_error_text
from src.escalation import ErrorCategory
from src.security.control_tokens import neutralise_control_tokens as _ct_neutralise
from src.exceptions import ContextOverflowError, InferenceError
from src.graph.error_classifier import classify_error as _classify_error_impl
from src.graph.escalation_helpers import detect_role_cycle as _detect_role_cycle_impl
from src.graph.repl_tap import tap_write_repl_exec as _tap_write_repl_exec_impl
from src.graph.repl_tap import tap_write_repl_result as _tap_write_repl_result_impl
from src.graph.answer_resolution import (  # noqa: F401
    _FINAL_RE,
    _FINAL_STOP_RE,
    repl_early_stop_predicate,
    _extract_final_from_raw,
    _extract_prose_answer,
    _looks_like_plan_narration,
    _looks_like_prompt_echo,
    _rescue_from_last_output,
    _resolve_answer,
    _should_attempt_prose_rescue,
)
from src.graph.file_artifacts import (
    _persist_solution_file,
    _solution_file_path,
    _spill_if_truncated,
)
from src.graph.compaction import (  # noqa: F401
    _maybe_compact_context,
    _resolve_compaction_prompt,
)
from src.graph.budgets import (  # noqa: F401
    _REASONING_LENGTH_ALARM_MULTIPLIER,
    _budget_pressure_warnings,
    _check_budget_exceeded,
    _check_reasoning_length_alarm,
    _coder_repl_turn_token_cap,
    _frontdoor_repl_non_tool_token_cap,
    _frontdoor_turn_token_cap,
    _repl_turn_token_cap,
)
from src.graph.session_summary import (
    _get_exploration_tool_calls,
    _init_session_log,
    _maybe_refresh_session_summary,
    _record_session_turn,
    _session_log_prompt_block,
)
from src.graph.workspace import (  # noqa: F401
    _select_and_broadcast_workspace_delta,
    _update_workspace_from_turn,
    _workspace_prompt_block,
)
from src.graph.task_ir_helpers import (
    _auto_gather_context,
    _auto_seed_tasks_from_task_ir,
    _check_anti_pattern,
    _extract_candidate_files_from_task_ir,
)
from src.graph.observability import (  # noqa: F401
    _add_evidence,
    _log_escalation,
    _record_failure,
    _record_mitigation,
)
from src.graph.decision_gates import (  # noqa: F401
    _check_approval_gate,
    _check_coder_escalation_patch_pre_gate,
    _is_infra_failure,
    _make_end_result as _make_end_result_base,
    _should_escalate,
    _should_retry,
    _timeout_skip,
)
from src.graph.think_harder import (  # noqa: F401
    _build_think_harder_config,
    _should_think_harder,
)
from src.roles import Role

from src.graph.state import (
    TaskDeps,
    TaskState,
)

log = logging.getLogger(__name__)

# Type aliases
Ctx = GraphRunContext[TaskState, TaskDeps]


_FORMAT_PREFIX_RE = re.compile(
    r"\b(?:in\s+the|exact|output|following|this)\s+format\s*:\s*`?([A-Za-z_][A-Za-z0-9_]*)\s*=",
    re.IGNORECASE,
)
_GENERIC_FORMAT_IDENTS = frozenset({"key", "name", "field", "var", "variable"})


def extract_explicit_format_prefix(prompt: str) -> str | None:
    """Return a literal ``ident = `` prefix demanded by "in the format: ident = ..." else None."""
    m = _FORMAT_PREFIX_RE.search(prompt or "")
    if not m:
        return None
    ident = m.group(1)
    if ident.lower() in _GENERIC_FORMAT_IDENTS:
        return None
    return f"{ident} = "


_FAILURE_MARKERS = ("[ERROR:", "[FAILED:", "[Max turns")


def normalize_format_prefix(answer: str, prompt: str) -> str:
    """Prepend the explicitly requested ``ident = `` prefix to a bare answer (else unchanged)."""
    pfx = extract_explicit_format_prefix(prompt)
    if not pfx or not isinstance(answer, str) or not answer.strip():
        return answer
    body = answer.strip()
    ident = pfx.split("=", 1)[0].strip()
    if body.startswith(_FAILURE_MARKERS) or re.search(rf"(?:^|\b){re.escape(ident)}\s*=", body, re.IGNORECASE):
        return answer
    return pfx + body


_DIFF_HUNK_RE = re.compile(
    r"@@ -(?P<old>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new>\d+)(?:,(?P<new_count>\d+))? @@(?P<tail>.*)"
)
_DIFF_FENCE_RE = re.compile(r"( {0,3})(`{3,}|~{3,})(.*)")
_NO_NEWLINE_MARKER = r"\ No newline at end of file"


def normalize_unified_diff(answer: str) -> str:
    """Repair unified-diff fences and hunk counts while preserving surrounding text."""
    if not isinstance(answer, str) or not all(mark in answer for mark in ("--- ", "+++ ", "@@ ")):
        return answer

    lines = answer.splitlines(keepends=True)
    content = [line.rstrip("\r\n") for line in lines]
    hunks = {i: match for i, line in enumerate(content) if (match := _DIFF_HUNK_RE.fullmatch(line))}
    file_starts = {
        i
        for i in range(len(lines) - 2)
        if content[i].startswith("--- ") and content[i + 1].startswith("+++ ") and i + 2 in hunks
    }
    if not file_starts:
        return answer

    endings = [line[len(body) :] for line, body in zip(lines, content)]

    def replace_line(index: int, replacement: str) -> None:
        lines[index] = replacement + endings[index]

    fence: tuple[int, str, str] | None = None
    in_diff = False
    i = 0
    while i < len(lines):
        line = content[i]
        if marker := _DIFF_FENCE_RE.fullmatch(line):
            indent, delimiter, info = marker.groups()
            if fence is None:
                fence = i, indent, delimiter
                in_diff = False
            elif delimiter.startswith(fence[2]) and not info.strip():
                fence = None
                in_diff = False
        if i in file_starts:
            in_diff = True
            if fence is not None:
                opening, indent, delimiter = fence
                if content[opening][len(indent + delimiter) :] != "diff":
                    replace_line(opening, f"{indent}{delimiter}diff")
            i += 2
        if not in_diff or i not in hunks:
            if line:
                in_diff = False
            i += 1
            continue

        hunk_index = i
        hunk = hunks[i]
        old_count = new_count = 0
        pending_blanks: list[int] = []
        i += 1
        while i < len(lines) and i not in file_starts:
            line = content[i]
            if not line:
                pending_blanks.append(i)
            elif line == _NO_NEWLINE_MARKER:
                pass
            elif (
                fence is not None
                and line.startswith(fence[1] + fence[2])
                and not line[len(fence[1]) :].strip(fence[2][0] + " \t")
            ):
                break
            elif line.startswith((" ", "-", "+")):
                for blank in pending_blanks:
                    replace_line(blank, " ")
                old_count += len(pending_blanks) + int(line[0] != "+")
                new_count += len(pending_blanks) + int(line[0] != "-")
                pending_blanks.clear()
            else:
                break
            i += 1

        if (old_count, new_count) != (int(hunk["old_count"] or 1), int(hunk["new_count"] or 1)):
            replace_line(
                hunk_index,
                f"@@ -{hunk['old']},{old_count} +{hunk['new']},{new_count} @@{hunk['tail']}",
            )
    return "".join(lines)


def _make_end_result(ctx: Ctx, answer: str, success: bool):
    """Wrap decision_gates._make_end_result with explicit-format-prefix preservation."""
    if success:
        try:
            answer = normalize_unified_diff(answer)
            answer = normalize_format_prefix(answer, getattr(ctx.state, "prompt", "") or "")
        except Exception:
            pass
    return _make_end_result_base(ctx, answer, success)


def _typed_repl_timeout_error(repl: Any) -> str:
    error = getattr(repl, "timeout_error", None)
    if isinstance(error, str):
        return error
    seconds = getattr(getattr(repl, "config", None), "timeout_seconds", 120)
    return f"REPLTimeout: Execution timed out after {seconds}s"


async def _execute_repl_with_timeout(repl: Any, code: str) -> Any:
    """Run one REPL call and make its environment terminal on timeout."""
    from src.repl_environment.types import ExecutionResult

    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(repl.execute, code),
            timeout=repl.config.timeout_seconds,
        )
    except asyncio.TimeoutError:
        mark_timed_out = getattr(repl, "mark_timed_out", None)
        marked_error = mark_timed_out() if callable(mark_timed_out) else None
        error = (
            marked_error
            if isinstance(marked_error, str)
            else _typed_repl_timeout_error(repl)
        )
        return ExecutionResult(output="", is_final=False, error=error)

    if getattr(repl, "timed_out", False) is True:
        return ExecutionResult(
            output="", is_final=False, error=_typed_repl_timeout_error(repl)
        )
    return result


from src.backends.topology_helpers import frontdoor_trace_enabled as _frontdoor_trace_enabled
from src.graph.turn import (
    gather_turn_inputs,
    is_status_only_final,
    rescue_or_nudge_comments,
    run_blocking,
    use_inline_calls_in_tests as _use_inline_calls_in_tests,
)


def _tap_write_repl_exec(
    code: str, turn: int, role: object = None, request_id: object = None, task_id: object = None,
) -> None:
    """Compatibility wrapper for REPL tap execution logging."""
    _tap_write_repl_exec_impl(code, turn, role=role, request_id=request_id, task_id=task_id)


def _tap_write_repl_result(
    output: str, error: str | None, is_final: bool, turn: int, task_id: object = None,
) -> None:
    """Compatibility wrapper for REPL tap result logging."""
    if task_id is None:
        _tap_write_repl_result_impl(output, error, is_final, turn)
    else:
        _tap_write_repl_result_impl(output, error, is_final, turn, task_id=task_id)


def _trace_announced_action(
    output: object, *, complete: bool, eligible: bool,
    retry_attempted: bool, retry_failed: bool,
) -> tuple[bool | None, str, str]:
    """Classify only text retained by the legacy trace; no retry-body inference."""
    if not eligible:
        return None, "not_generated_output", "unknown"
    if retry_attempted and not retry_failed:
        return None, "retry_output_not_retained", "retry"
    value, status = _classify_announced_action(output, complete=complete)
    return value, status, "primary"


def _has_executable_action_or_tool(output: str, meta: dict[str, Any]) -> bool:
    """Fail closed when the completed attempt contains code or any tool call."""
    native_calls = meta.get("tool_calls")
    if isinstance(native_calls, (list, tuple)) and native_calls:
        return True
    if meta.get("completion_reason") == "tool_calls":
        return True

    raw = output or ""
    if re.search(r"(?:TOOL|CALL)\s*\(|<\|tool_call>|</?tool_call>", raw, re.IGNORECASE):
        return True

    # The extractor recognizes fenced Python, Gemma tool-call text and the
    # JSON tool-call dialects used by the REPL. Invalid extracted code is
    # ambiguous; do not send a second request that might duplicate an action.
    try:
        from src.prompt_builders import extract_code_from_response

        extracted = extract_code_from_response(raw)
        if not extracted.strip():
            return False
        tree = ast.parse(extracted)
    except Exception:
        return True

    # A lone string literal is not an action. Every other statement is
    # conservatively treated as executable, including `pass` and assignments.
    statements = list(tree.body)
    return any(
        not (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
        for stmt in statements
    )


def _bep_turn_trace(turn: int, role: object, raw_output: str, code: str | None = None,
                    prompt: str | None = None, repeat_count: object = None,
                    primary_meta: dict[str, Any] | None = None,
                    retry_meta: dict[str, Any] | None = None,
                    retry_attempted: bool = False,
                    retry_failed: bool = False,
                    requested_output_cap: object = None,
                    processed_output_chars: object = None,
                    processed_output_truncated: object = None,
                    post_extract_executable_code: object = None,
                    action_source_output: object = None,
                    action_source_eligible: bool = True,
                    nudge_branch: str | None = None,
                    task_id: object = None,
                    reasoning_runaway_retry_enabled: bool = False,
                    reasoning_runaway_retry_eligible: bool | None = None,
                    reasoning_runaway_retry_attempted: bool = False,
                    reasoning_runaway_retry_failed: bool = False,
                    reasoning_runaway_thinking_off_supported: bool = False) -> None:
    """Flag-gated per-turn observability for BEP OFF-arm (interleaved) debugging.

    Captures exactly what the model emits each turn + whether it calls the file-write tool vs
    ``open()`` vs neither — so the interleaved baseline is never debugged blind again (operator
    directive 2026-05-27: observability-first). Gated on ORCHESTRATOR_BEP_TURN_TRACE=1; fail-silent;
    default-off so production is unaffected. Writes JSONL to ``$tmp_dir/bep_turn_trace.jsonl``."""
    import os
    if os.environ.get("ORCHESTRATOR_BEP_TURN_TRACE") != "1":
        return
    try:
        import json as _json
        from datetime import datetime as _dt
        raw = raw_output or ""
        try:
            from src.config import get_config
            path = str(get_config().paths.tmp_dir / "bep_turn_trace.jsonl")
        except Exception:
            path = "/mnt/raid0/llm/tmp/bep_turn_trace.jsonl"
        _p = prompt or ""
        _primary = primary_meta if isinstance(primary_meta, dict) else {}
        _retry = retry_meta if isinstance(retry_meta, dict) else {}
        _error_reasons = {"exception", "error", "timeout", "read_timeout", "read_timeout_partial",
                          "request_error", "http_error", "server_error"}
        def _reason(meta: dict[str, Any], *, attempted: bool = True) -> str:
            value = meta.get("completion_reason")
            if not isinstance(value, str) or not value:
                return "missing" if attempted else "not_attempted"
            if value == "length":
                return "length"
            if value == "stop":
                return "stop"
            if value in _error_reasons:
                return "error"
            return "unknown"
        def _transport(meta: dict[str, Any], *, attempted: bool = True) -> str:
            value = meta.get("transport")
            if not attempted:
                return "not_attempted"
            return value if isinstance(value, str) and value in {"model_server", "mock"} else "unknown"
        def _reported_count(meta: dict[str, Any]) -> int | None:
            value = meta.get("output_tokens_reported")
            return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
        _cap = requested_output_cap
        _cap = _cap if isinstance(_cap, int) and not isinstance(_cap, bool) else None
        _processed_chars = processed_output_chars
        _processed_chars = _processed_chars if isinstance(_processed_chars, int) and not isinstance(_processed_chars, bool) else None
        _processed_truncated = processed_output_truncated if isinstance(processed_output_truncated, bool) else None
        _post_extract_exec = post_extract_executable_code if isinstance(post_extract_executable_code, bool) else None
        _branch_known_before_exec = nudge_branch in {"comment_only", "comment_ratio"}
        _action_output = action_source_output if isinstance(action_source_output, str) else None
        (
            _announced_action, _announced_action_status, _announced_action_source,
        ) = _trace_announced_action(
            _action_output, complete=_action_output is not None,
            eligible=action_source_eligible, retry_attempted=retry_attempted,
            retry_failed=retry_failed,
        )
        rec = {
            "trace_schema": "bep_turn_v2", "producer_id": "epyc-orchestrator:src/graph/helpers.py",
            # A path identifies the producer class, not the loaded source revision.
            "runtime_producer_revision": None,
            "runtime_producer_revision_status": "unknown_not_captured",
            "ts": _dt.now().isoformat(), "turn": turn, "role": str(role), "task_id": task_id,
            "native_inference_transport": _transport(_primary),
            "native_completion_reason_primary": _reason(_primary),
            "native_inference_transport_retry": _transport(_retry, attempted=retry_attempted),
            "native_completion_reason_retry": _reason(_retry, attempted=retry_attempted),
            "retry_attempted": bool(retry_attempted), "retry_failed": bool(retry_failed),
            "reasoning_runaway_retry_enabled": bool(reasoning_runaway_retry_enabled),
            "reasoning_runaway_retry_eligible": reasoning_runaway_retry_eligible,
            "reasoning_runaway_retry_attempted": bool(reasoning_runaway_retry_attempted),
            "reasoning_runaway_retry_failed": bool(reasoning_runaway_retry_failed),
            "reasoning_runaway_thinking_off_supported": bool(reasoning_runaway_thinking_off_supported),
            "native_output_tokens_primary": _reported_count(_primary),
            "native_output_tokens_primary_source": _primary.get("output_tokens_source") if isinstance(_primary.get("output_tokens_source"), str) else None,
            "native_output_tokens_retry": _reported_count(_retry),
            "native_output_tokens_retry_source": _retry.get("output_tokens_source") if isinstance(_retry.get("output_tokens_source"), str) else None,
            "completion_tokens": None,
            "completion_tokens_status": "unsupported_unattested_backend_basis",
            "requested_output_cap": _cap,
            "effective_output_cap": None,
            "effective_output_cap_status": "not_exposed_by_call_metadata",
            "raw_output_chars": len(raw), "raw_output_truncated": len(raw) > 4000,
            "processed_output_chars": _processed_chars,
            "processed_output_truncated": _processed_truncated,
            "processed_output_attempt": "retry" if retry_attempted and not retry_failed else "primary",
            "post_extract_executable_code": _post_extract_exec,
            "post_extract_known": _post_extract_exec is not None,
            "dsl_call_substring_signal": bool(_CALL_STOP_RE.search(raw)),
            "nudge_branch": nudge_branch,
            "nudge_branch_status": "known_pre_execution" if _branch_known_before_exec else "unknown_post_execution",
            "announced_action_predicate_version": _ANNOUNCED_ACTION_VERSION,
            "announced_action": _announced_action,
            "announced_action_status": _announced_action_status,
            "announced_action_source": _announced_action_source,
            "calls_file_write_safe": "file_write_safe" in raw,
            "calls_open": "open(" in raw,
            "has_final": "FINAL(" in raw,
            "raw_output": raw[:4000],
            "extracted_code": (code[:2000] if code else None),
            # Proof instrumentation: what did the model actually RECEIVE this turn?
            "prompt_chars": (len(_p) if prompt is not None else None),
            "prompt_has_last_output": ("## Last Output" in _p) if prompt is not None else None,
            "prompt_has_rider": ("WRITE turns:" in _p) if prompt is not None else None,
            "prompt_has_loop_halt": ("LOOP HALTED" in _p) if prompt is not None else None,
            "prompt_tail": (_p[-700:] if prompt is not None else None),
            "repeat_count_seen": repeat_count,  # value the nudge saw this turn (proves accumulation)
        }
        with open(path, "a") as f:
            f.write(_json.dumps(rec) + "\n")
    except Exception:
        pass


_WARNED_EXC_TYPES: set[str] = set()
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_FENCE_STOP = "\n```\n"


def _bump_diag(state: Any, key: str, n: int = 1) -> None:
    """Increment a per-task diagnostic counter on ``state.diag_counters``. Never raises."""
    try:
        counters = state.diag_counters
        counters[key] = int(counters.get(key, 0)) + n
    except Exception:
        pass


def _record_parse_event_safe(kind: str, site: str, status: str, reason: str) -> None:
    try:
        from src.structured_output import parse_events

        parse_events.record_parse_event(kind, site, status, reason=reason)
    except Exception:
        pass


def _note_turn1_grammar_error(state: Any, exc: BaseException) -> None:
    """UFH14-LB3.3: surface a turn-1 grammar failure (WARNING once per exception type per
    process, counter + parse_event every time). Never raises; the turn falls back unconstrained."""
    name = type(exc).__name__
    _bump_diag(state, "turn1_grammar_error")
    if name not in _WARNED_EXC_TYPES:
        _WARNED_EXC_TYPES.add(name)
        log.warning("turn-1 grammar block failed (%s: %s); falling back to unconstrained generation",
                    name, exc)
    _record_parse_event_safe("turn1_grammar", "graph.helpers", "error", f"{name}: {exc}")


def _ends_inside_unclosed_think(text: str) -> bool:
    """True when the last ``<think>`` in *text* has no ``</think>`` after it."""
    if not text:
        return False
    return text.rfind(_THINK_OPEN) > text.rfind(_THINK_CLOSE)


def _trim_after_think_at_fence(text: str) -> str:
    """Cut *text* at the first closing-fence stop after the last ``</think>`` (what the stop
    sequence would have done had it not fired inside the think block)."""
    close = text.rfind(_THINK_CLOSE)
    if close < 0:
        return text
    start = close + len(_THINK_CLOSE)
    # skip the answer block's own opening fence: only a stop AFTER an opener counts.
    tail = text[start:]
    opener = tail.find("```")
    if opener < 0:
        return text
    idx = text.find(_FENCE_STOP, start + opener + 3)
    return text if idx < 0 else text[:idx]


def _repl_think_fence_continue_enabled() -> bool:
    try:
        from src.features import features

        return bool(getattr(features(), "repl_think_fence_continue", False))
    except Exception:
        return False


def _repl_loop_guard_enabled() -> bool:
    """REPL loop-guard (default-off): fence-repair for FINAL/CALL-truncated code blocks +
    identical-non-advancing-turn breaker. Gated on ORCHESTRATOR_REPL_LOOP_GUARD=1 so the
    CRITICAL `_execute_turn` path is a true no-op in production until the BEP A/B validates it."""
    import os
    return os.environ.get("ORCHESTRATOR_REPL_LOOP_GUARD") == "1"


def _repair_unclosed_code_fence(text: str) -> str:
    """Fix A: the FINAL(/CALL( early-stop aborts streaming the instant it fires — which can
    happen *inside* an open ```fence, before the model emits the closing ```. That leaves an
    unclosed block, the extractor returns nothing, and the model re-emits the identical turn
    until timeout. An odd count of ``` markers means the last fence is unclosed → append one."""
    if text and text.count("```") % 2 == 1:
        return text.rstrip() + "\n```\n"
    return text


def _loop_guard_noprogress(made_progress: bool, prev_count: int) -> int:
    """Fix B counter (pure): count CONSECUTIVE non-advancing turns. A turn "made progress" iff it
    wrote a file (``file_write_safe``) or emitted ``FINAL(``. This is deliberately broader than the
    earlier identical-output check: the BEP read-first failures show up as re-reads, EMPTY outputs,
    and unknown-tool loops — all of which are "no progress" but not necessarily byte-identical, so
    an identical-match trigger missed them (proven: the hard intervention never fired in
    results-readfix3 because the model emptied out). Reset on progress; else increment."""
    return 0 if made_progress else prev_count + 1


_REFUSED_TOOL_CALL_LITERAL_RE = re.compile(
    r"\[ERROR: tool call .+ NOT executed: its JSON arguments "
    r"are malformed and could not be repaired\. Raw: .* -- re-emit "
    r"the call with valid JSON arguments\.\]",
    re.DOTALL,
)


def _loop_guard_classification_view(code: str) -> str:
    """Hide only native malformed-tool refusal literals from progress markers.

    Keep the original code for execution and diagnostics. The loop guard uses
    substring markers, so a raw refused-call echo containing ``FINAL(`` or
    ``file_write_safe`` must not masquerade as progress. Tokenize the source and
    blank only string-token spans whose decoded value matches the refusal
    envelope emitted by ``code_utils._render_call_code``. If tokenization fails,
    preserve the existing classification behavior.
    """
    spans: list[tuple[int, int]] = []
    line_starts = [0, *(match.end() for match in re.finditer("\n", code))]

    try:
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            if token.type != tokenize.STRING:
                continue
            try:
                value = ast.literal_eval(token.string)
            except (SyntaxError, ValueError):
                continue
            if not isinstance(value, str) or not _REFUSED_TOOL_CALL_LITERAL_RE.fullmatch(value):
                continue
            start = line_starts[token.start[0] - 1] + token.start[1]
            end = line_starts[token.end[0] - 1] + token.end[1]
            spans.append((start, end))
    except (IndentationError, SyntaxError, tokenize.TokenError):
        return code

    if not spans:
        return code

    view = list(code)
    for start, end in spans:
        for index in range(start, end):
            if view[index] not in "\r\n":
                view[index] = " "
    return "".join(view)


# ── Shared helpers ─────────────────────────────────────────────────────


def _classify_error(error_message: str) -> ErrorCategory:
    """Compatibility wrapper for extracted error classifier."""
    return _classify_error_impl(error_message)


def _maybe_compress_for_escalation(prompt: str, state: "TaskState") -> str:
    """Compress prompt when escalating to architect tier (WS3B).

    Only activates when:
    - escalation_count > 0 (we're in an escalated execution)
    - prompt > 16K chars (~4K tokens)
    - escalation_compression feature flag is enabled

    Uses LLMLingua-2 BERT for extractive token selection (~10-50ms on CPU).
    Preserves code structure tokens (def, class, import, FINAL).

    Saving: ~2K tokens at 1.2 t/s architect prefill = 1.67s per escalation.
    """
    from src.features import features as _get_features

    if not _get_features().escalation_compression:
        return prompt

    if state.escalation_count <= 0:
        return prompt

    # Only compress large prompts (>16K chars ≈ 4K tokens)
    if len(prompt) <= 16_000:
        return prompt

    try:
        from src.services.prompt_compressor import PromptCompressor

        compressor = PromptCompressor.get_instance()
        result = compressor.compress(
            prompt,
            target_ratio=0.5,
            force_tokens=["FINAL", "def ", "class ", "import "],
        )
        log.info(
            "Escalation compression: %d→%d chars (%.1f%% reduction, %.1fms)",
            result.original_chars,
            result.compressed_chars,
            (1 - result.actual_ratio) * 100,
            result.latency_ms,
        )
        if result.compressed_text != prompt:
            # TOC-WRITER-HOOKS-1: the whole prompt, history included, was rewritten.
            _trajectory_note_history_rewrite(state)
        return result.compressed_text
    except Exception as e:
        log.warning("Escalation compression failed, using uncompressed: %s", e)
        return prompt


def _resolve_cleared_block_recovery(
    state: TaskState,
    text: str,
    blocks_to_clear: list[re.Match[str]],
    *,
    repl: Any = None,
) -> dict[int, tuple[str, int, int]]:
    """Resolve ``(verbatim_log_path, byte_offset, byte_length)`` for cleared tool blocks.

    Active only when ``session_log_verbatim`` is enabled. Prefers exact recorded byte offsets
    from ``state.history_turns`` in ``session.verbatim.md``; falls back to appending unrecorded
    cleared blocks to ``session.verbatim.md`` only when a valid session log path is present and
    (if ``repl`` is provided) owned by that REPL.
    """
    from src.features import features as _get_features

    if getattr(_get_features(), "session_log_verbatim", False) is not True:
        return {}

    verbatim_path = getattr(state, "history_log_path", "") or ""
    if not verbatim_path:
        session_path = getattr(state, "session_log_path", "") or ""
        if session_path:
            verbatim_path = str(Path(session_path).with_name("session.verbatim.md"))
    if not verbatim_path:
        return {}

    if repl is not None:
        if getattr(repl, "task_id", None) != state.task_id:
            return {}
        expected_dir = getattr(repl, "_session_artifact_dir", None)
        if expected_dir is None or os.path.dirname(os.path.abspath(verbatim_path)) != os.path.abspath(expected_dir):
            return {}

    raw_bytes: bytes | None = None
    try:
        if os.path.isfile(verbatim_path):
            raw_bytes = Path(verbatim_path).read_bytes()
    except OSError:
        raw_bytes = None

    resolved: dict[int, tuple[str, int, int]] = {}
    turns = getattr(state, "history_turns", None) or ()

    # Strategy 1: exact match against a recorded turn output in session.verbatim.md.
    if raw_bytes is not None:
        for turn in reversed(turns):
            if turn.get("output") == text and "output_byte_offset" in turn:
                base_byte_off = int(turn["output_byte_offset"])
                for idx, match in enumerate(blocks_to_clear):
                    old_block = match.group(0)
                    old_bytes = old_block.encode("utf-8")
                    byte_off = base_byte_off + len(text[: match.start()].encode("utf-8"))
                    if raw_bytes[byte_off : byte_off + len(old_bytes)] == old_bytes:
                        resolved[idx] = (verbatim_path, byte_off, len(old_bytes))
                break

    # Strategy 2: per-block lookup across recorded turns when last_output differs from a single turn.
    if raw_bytes is not None and len(resolved) < len(blocks_to_clear):
        claimed: set[int] = {off for _, off, _ in resolved.values()}
        for idx, match in enumerate(blocks_to_clear):
            if idx in resolved:
                continue
            old_block = match.group(0)
            old_bytes = old_block.encode("utf-8")
            for turn in reversed(turns):
                t_out = turn.get("output") or ""
                if "output_byte_offset" not in turn or old_block not in t_out:
                    continue
                t_base = int(turn["output_byte_offset"])
                search_from = 0
                found_off: int | None = None
                while True:
                    pos = t_out.find(old_block, search_from)
                    if pos < 0:
                        break
                    cand = t_base + len(t_out[:pos].encode("utf-8"))
                    if raw_bytes[cand : cand + len(old_bytes)] == old_bytes:
                        if cand not in claimed:
                            found_off = cand
                            break
                        if found_off is None:
                            found_off = cand
                    search_from = pos + 1
                if found_off is not None:
                    claimed.add(found_off)
                    resolved[idx] = (verbatim_path, found_off, len(old_bytes))
                    break

    # Strategy 3: append any still-unrecorded cleared block verbatim to session.verbatim.md.
    if len(resolved) < len(blocks_to_clear):
        try:
            vpath = Path(verbatim_path)
            vpath.parent.mkdir(parents=True, exist_ok=True)
            for idx, match in enumerate(blocks_to_clear):
                if idx in resolved:
                    continue
                old_block = match.group(0)
                old_bytes = old_block.encode("utf-8")
                prefix = f"\n[Cleared Tool Result turn={state.turns}]\nOutput:\n"
                suffix = "\n"
                existing_bytes = vpath.read_bytes() if vpath.exists() else b""
                byte_off = len(existing_bytes) + len(prefix.encode("utf-8"))
                chunk = prefix + old_block + suffix
                with vpath.open("a", encoding="utf-8", newline="") as stream:
                    stream.write(chunk)
                state.history_log_path = verbatim_path
                state.history_log_chars = len(existing_bytes.decode("utf-8", errors="replace")) + len(chunk)
                resolved[idx] = (verbatim_path, byte_off, len(old_bytes))
        except OSError as exc:
            log.debug("Cleared tool result verbatim append failed: %s", exc)

    if resolved and repl is not None:
        register = getattr(repl, "_register_session_artifact", None)
        if not (callable(register) and register(verbatim_path, state.task_id)):
            return {}

    return resolved


def _clear_stale_tool_outputs(
    state: TaskState,
    keep_recent: int = 2,
    context_ratio_trigger: float = 0.4,
    max_context_tokens: int = 0,
    repl: Any = None,
) -> int:
    """Strip old <<<TOOL_OUTPUT>>>...<<<END_TOOL_OUTPUT>>> blocks from last_output.

    Keeps the last ``keep_recent`` blocks verbatim, replaces older ones
    with ``[Tool result cleared]`` placeholders (carrying a verbatim-log ``peek``
    byte-offset recovery pointer when ``session_log_verbatim`` is enabled).

    Args:
        state: Current task state (modifies ``state.last_output`` in place).
        keep_recent: Number of most-recent tool output blocks to preserve.
        context_ratio_trigger: Only clear when context exceeds this fraction
            of ``max_context_tokens``.  Set to 0 to always clear.
        max_context_tokens: Model's max context size in tokens.  When 0,
            uses a char-count heuristic (12000 chars ≈ 3000 tokens).
        repl: Optional owning REPLEnvironment for artifact capability registration.

    Returns:
        Estimated tokens freed by clearing.
    """
    from src.features import features as _get_features

    if not _get_features().tool_result_clearing:
        return 0

    text = state.last_output
    if not text:
        return 0

    # Gate: only fire when context is large enough to matter
    if max_context_tokens > 0:
        ctx_tokens = len(state.context) // 4  # rough estimate
        if ctx_tokens < max_context_tokens * context_ratio_trigger:
            return 0
    else:
        if len(state.context) < 12000:
            return 0

    # Find all <<<TOOL_OUTPUT>>>...<<<END_TOOL_OUTPUT>>> blocks
    pattern = re.compile(
        r"<<<TOOL_OUTPUT>>>(.*?)<<<END_TOOL_OUTPUT>>>",
        re.DOTALL,
    )
    matches = list(pattern.finditer(text))
    if len(matches) <= keep_recent:
        return 0

    # Replace older blocks (all except last keep_recent)
    blocks_to_clear = matches[: -keep_recent] if keep_recent > 0 else matches
    recovery = _resolve_cleared_block_recovery(state, text, blocks_to_clear, repl=repl)
    if recovery:
        from src.repl_environment.history_search import recovery_pointer
    tokens_freed = 0

    # Build replacement from end to start to preserve offsets
    new_text = text
    for idx in range(len(blocks_to_clear) - 1, -1, -1):
        match = blocks_to_clear[idx]
        old_block = match.group(0)
        tokens_freed += len(old_block) // 4
        if idx in recovery:
            vpath, byte_off, byte_len = recovery[idx]
            placeholder = f"[Tool result cleared; recover: {recovery_pointer(vpath, byte_off, byte_len)}]"
        else:
            placeholder = "[Tool result cleared]"
        new_text = new_text[: match.start()] + placeholder + new_text[match.end() :]

    state.last_output = new_text
    return tokens_freed


# Matches a completed CALL("tool_name", ...) invocation.  Used as an
# early-stop signal so the model pauses after writing a tool call and
# the REPL can execute it before the model continues reasoning.
_CALL_STOP_RE = re.compile(
    r'CALL\s*\(\s*"[^"]+"\s*(?:,\s*\w+\s*=\s*(?:"[^"]*"|\'[^\']*\'|\d+|True|False|None))*\s*\)',
)

_ANNOUNCED_ACTION_VERSION = "announced_action.lex-v1"
_ANNOUNCED_ACTION_ADVERBS = {"now", "first", "next", "then", "briefly", "carefully"}
_ANNOUNCED_ACTION_VERBS = (
    "inspect", "read", "check", "search", "open", "modify", "edit", "write",
    "add", "remove", "run", "execute", "test", "verify", "implement", "patch", "update",
)
_ANNOUNCED_ACTION_COMMITMENT = re.compile(
    r"^(?:now\s+i\s+will|next\s+i'll|i\s+will|i'll|i\s+am\s+going\s+to|i'm\s+going\s+to|let\s+me)\b",
    re.IGNORECASE,
)
_ANNOUNCED_ACTION_POSITIVE = re.compile(
    r"^(?:now\s+i\s+will|next\s+i'll|i\s+will|i'll|i\s+am\s+going\s+to|i'm\s+going\s+to|let\s+me)"
    r"(?:\s+(?:now|first|next|then|briefly|carefully)){0,3}\s+"
    r"(?:inspect|read|check|search|open|modify|edit|write|add|remove|run|execute|test|verify|implement|patch|update)\b"
    r"\s+(?P<object>\w[\w'-]*(?:\s+[^\s].*)?)\s*[.!;:]?$",
    re.IGNORECASE,
)
_ANNOUNCED_ACTION_NEAR = re.compile(
    r"^(?:now\s+i\s+will|next\s+i'll|i\s+will|i'll|i\s+am\s+going\s+to|i'm\s+going\s+to|let\s+me)"
    r"(?:\s+[\w'-]+){0,5}\s+"
    r"(?:inspect|read|check|search|open|modify|edit|write|add|remove|run|execute|test|verify|implement|patch|update)\b",
    re.IGNORECASE,
)
_ANNOUNCED_ACTION_MODAL = re.compile(
    r"\b(?:might|could|should|would|may|can|won't|wouldn't|shouldn't|mustn't|"
    r"never|not|if|unless|maybe|perhaps|possibly|probably|depending)\b",
    re.IGNORECASE,
)

def _announced_action_plain_line(line: str) -> tuple[str | None, str | None]:
    """Remove quoted and inline-code regions; return (plain text, reason if ambiguous)."""
    chars = list(line)
    i = 0
    while i < len(chars):
        if chars[i] == "`":
            j = i + 1
            while j < len(chars) and chars[j] != "`":
                j += 1
            if j >= len(chars):
                return None, "unmatched_inline_code"
            for k in range(i, j + 1):
                chars[k] = " "
            i = j + 1
            continue
        i += 1
    text = "".join(chars)
    chars = list(text)
    i = 0
    while i < len(chars):
        opener = chars[i]
        if opener in ("\'", '"', "“", "‘") and (opener != "\'" or i == 0 or not (chars[i - 1].isalnum() or chars[i - 1] == "_")):
            closer = {"“": "”", "‘": "’"}.get(opener, opener)
            j = i + 1
            while j < len(chars) and chars[j] != closer:
                j += 1
            if j >= len(chars):
                return None, "unmatched_quote"
            for k in range(i, j + 1):
                chars[k] = " "
            i = j + 1
            continue
        i += 1
    return "".join(chars), None

def _classify_announced_action(
    output: object, *, complete: bool, version: str = _ANNOUNCED_ACTION_VERSION,
) -> tuple[bool | None, str]:
    """Conservative, versioned lexical signal; never asserts intent or execution."""
    if version != _ANNOUNCED_ACTION_VERSION:
        return None, "unsupported_version"
    if not isinstance(output, str):
        return None, "missing_output"
    if not complete or len(output) > 4000:
        return None, "incomplete_or_truncated"
    fenced = False
    fence_char = ""
    fence_len = 0
    positive = False
    ambiguous = False
    for line in output.splitlines():
        fence = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
        if fence:
            token = fence.group(1)
            if not fenced:
                fenced, fence_char, fence_len = True, token[0], len(token)
            elif token[0] == fence_char and len(token) >= fence_len:
                fenced, fence_char, fence_len = False, "", 0
            continue
        if fenced:
            continue
        plain, error = _announced_action_plain_line(line)
        if error:
            return None, error
        assert plain is not None
        stripped = plain.strip()
        if not stripped or stripped.startswith(("#", ">")):
            continue
        stripped = re.sub(r"^(?:[-*+]\s+|\d+[.)]\s+)", "", stripped)
        match = _ANNOUNCED_ACTION_POSITIVE.fullmatch(stripped)
        if match:
            # Modal/conditional qualifiers anywhere in the same clause make it ambiguous.
            action_start = _ANNOUNCED_ACTION_COMMITMENT.match(stripped)
            tail = stripped[action_start.end():] if action_start else stripped
            if _ANNOUNCED_ACTION_MODAL.search(tail) or stripped.endswith("?"):
                ambiguous = True
            else:
                positive = True
            continue
        if _ANNOUNCED_ACTION_COMMITMENT.match(stripped) and _ANNOUNCED_ACTION_NEAR.match(stripped):
            ambiguous = True
            continue
        if _ANNOUNCED_ACTION_MODAL.search(stripped) and re.search(
            r"\b(?:inspect|read|check|search|open|modify|edit|write|add|remove|run|execute|test|verify|implement|patch|update)\b",
            stripped, re.IGNORECASE,
        ):
            ambiguous = True
            continue
        # A commitment/action phrase embedded in a conditional or other clause is not anchored.
        if _ANNOUNCED_ACTION_NEAR.search(stripped) or (
            re.search(
                r"(?:\bnow\s+i\s+will\b|\bnext\s+i'll\b|\bi\s+will\b|\bi'll\b|"
                r"\bi\s+am\s+going\s+to\b|\bi'm\s+going\s+to\b|\blet\s+me\b)",
                stripped, re.IGNORECASE,
            ) and re.search(
                r"\b(?:inspect|read|check|search|open|modify|edit|write|add|remove|run|execute|test|verify|implement|patch|update)\b",
                stripped, re.IGNORECASE,
            )
        ):
            ambiguous = True
    if fenced:
        return None, "unmatched_fence"
    if ambiguous:
        return None, "ambiguous_candidate"
    if positive:
        return True, "explicit_anchored_commitment"
    return False, "no_candidate"

def _is_comment_only(code: str) -> bool:
    """Return True if code has no executable lines (all comments/blank)."""
    for line in code.split("\n"):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return False
    return True


def _backend_infra_sentinel(raw_output: str) -> str | None:
    """Return ``raw_output`` when it IS an in-band backend/infra sentinel, else None.

    ``llm_call`` (``src.llm_primitives.primitives._llm_call_impl``) turns EVERY
    exception the backend call raises -- a placement/admission timeout
    (``ContentionDenied``, e.g. ``[ERROR: placement timeout role=... reason=
    race_lost holders=[] after 60.0s]``), a contention-gate denial, a
    circuit-open refusal, a queue-full rejection, a dead connection -- into a
    same-shaped ``f"[ERROR: {e}]"`` STRING return rather than raising. A REPL
    turn's raw LLM output IS that string exactly when the backend denied the
    call before generation ever started: the model never saw the prompt, so
    there is no "turn" to grade at all, and treating the string as a
    comment-only/unparseable model turn (and nudging toward "write executable
    code") mis-scores a host-resource denial as a model failure.

    Reuses the ONE canonical anchor (``INBAND_ERROR_PREFIX`` /
    ``inband_error_text``, ``src/autopilot_core/measurement_guards.py``)
    instead of a second copy of the prefix literal -- anchored to
    start-of-answer (after stripping leading whitespace) so a model
    legitimately discussing ``"[ERROR:"`` mid-answer is never mistaken for
    this.
    """
    return _inband_error_text(raw_output)


PLAN_NARRATION_NUDGE = (
    "No code block found. Do NOT emit ```bash or comment-only blocks. "
    "Emit one executable ```python block using peek()/grep()/CALL(...) "
    "to perform the next step, or FINAL(answer) to submit the answer."
)

SYNTAX_LOOP_HINT = (
    "Hint: your last two code blocks were not valid Python. Emit a minimal valid snippet "
    "(one short ```python block, no prose inside it) that performs only the next step."
)
SYNTAX_LOOP_LIMIT = 3


def _guard_syntax_loop(state: TaskState, result: Any) -> tuple[str | None, bool]:
    """repl_syntax_loop_breaker bookkeeping for one executed turn.

    Returns ``(hint, terminal)``: ``hint`` is appended to the parser error on the 2nd consecutive
    SyntaxError turn (once per task); ``terminal`` is True on the 3rd.
    """
    err = getattr(result, "error", None)
    if err and not getattr(result, "is_final", False) and str(err).startswith("SyntaxError"):
        state.syntax_error_streak += 1
    else:
        state.syntax_error_streak = 0
        return None, False
    if state.syntax_error_streak >= SYNTAX_LOOP_LIMIT:
        return None, True
    if state.syntax_error_streak == 2 and not state.syntax_hint_sent:
        state.syntax_hint_sent = True
        return SYNTAX_LOOP_HINT, False
    return None, False


def _note_turn_health(state: TaskState, result: Any) -> None:
    """harness_failure_ratio_guard bookkeeping: count a failing turn once (REPL error, else tool error)."""
    if getattr(result, "is_final", False):
        return
    if getattr(result, "error", None):
        state.harness_repl_failures += 1
        return
    out = getattr(result, "output", "") or ""
    if isinstance(out, str) and out.lstrip().startswith(("[ERROR", "[TOOL ERROR")):
        state.harness_tool_failures += 1


def _tool_call_directive(tool_hint: str | None) -> str:
    hint = (tool_hint or "").strip()
    if hint:
        return f'CALL("{hint}", ...) (pass the arguments from the prompt)'
    return "the required tool via CALL(...)"


def _no_executable_code_nudge(state: TaskState, *, comment_ratio: float | None = None) -> str:
    if state.tool_required:
        prefix = (
            f"Your code is {int(comment_ratio * 100)}% comments — "
            if comment_ratio is not None
            else "Your output was all comments — no executable code ran. "
        )
        return (
            prefix
            + "This turn requires a tool call. Write executable Python now, call "
            f"{_tool_call_directive(state.tool_hint)}, inspect its output first, then "
            "call FINAL(...) with your concise answer. Do not explain or re-derive."
        )
    if comment_ratio is not None:
        return (
            f"Your code is {int(comment_ratio * 100)}% comments — you already reasoned through the problem. "
            'STOP re-deriving. Call FINAL now with the value you reached — e.g. FINAL("B") or FINAL(42). '
            "Do NOT start over. Do NOT re-explain."
        )
    return (
        "Your output was all comments — no executable code ran. "
        'You already reasoned through the problem. Call FINAL now with the actual value — e.g. FINAL("B") or FINAL(42).'
    )


def _log_state_snapshot(ctx: Ctx, role: str) -> None:
    """Persist a full state snapshot for the current turn (LangGraph pre-migration)."""
    try:
        import json as _json
        from src.graph.persistence import _state_to_dict

        state = ctx.state
        blob = {
            "type": "turn_snapshot",
            "turn": state.turns,
            "role": role,
            "state": _state_to_dict(state),
        }
        store = getattr(ctx.deps, "session_store", None)
        if store is not None:
            # D-f3: routed to the dedicated graph-snapshot writer (the old
            # positional save_checkpoint call never matched the store API).
            # Session-scoped only when the turn holds the session lease.
            store.save_graph_snapshot(
                state.task_id,
                _json.dumps(blob, default=str),
                "state_snapshot",
                session_id=getattr(ctx.deps, "session_id", None),
                fencing_token=getattr(ctx.deps, "session_fencing_token", None),
            )
        else:
            log.debug("State snapshot: turn=%d role=%s fields=%d", state.turns, role, len(blob["state"]))
    except Exception as exc:
        log.warning("State snapshot persist failed (turn snapshot dropped): %s", exc)


# ── BEP (J8): batched-edit parallel-apply turn divergence ────────────────────
# Flag-gated by features().batch_edit_mode (default OFF). When the root LM emits a
# fenced ```patchset block, apply it transactionally (sandbox → verify → promote)
# instead of running the interleaved REPL loop this turn. Zero behavior change when
# the flag is off OR no patchset block is present — _maybe_batch_edit_turn returns
# None and the caller falls through to the normal REPL path. Mirrors the existing
# file_mutation edit surface (same repo), so it adds no new write surface and is in
# fact safer than _file_write_safe (sandbox+verify before promote vs immediate write).
# Handoff: handoffs/active/batched-edit-parallel-apply.md (BEP-4/BEP-5).


def _batch_edit_repo_root() -> Path:
    """Apply target. Scratch task-root when ORCHESTRATOR_EDIT_ROOT is active (BEP A/B, #8); else
    the project root the interleaved REPL writes to — get_task_root() returns project_root when
    inactive, so this is default-off parity with the prior _get_project_root()."""
    from src.repl_environment.task_root import get_task_root
    return get_task_root()


def _batch_edit_verify_fn(sandbox_root: Path, *, verify_cmd: str | None = None) -> bool:
    """Inference-free accept gate.

    Default behavior is unchanged: py_compile every staged .py file. When
    ORCHESTRATOR_BATCH_EDIT_VERIFY_CMD is configured, the caller stages a tracked
    repo snapshot and this helper runs that command in the sandbox as the final
    accept gate.
    """
    import py_compile
    import subprocess

    from src.features import features as _get_features

    vacuity_guard = _get_features().empty_output_vacuity_guard
    root = Path(sandbox_root)
    compiled_any = False
    for p in root.rglob("*.py"):
        try:
            py_compile.compile(str(p), doraise=True)
            compiled_any = True
        except Exception:
            return False
    if verify_cmd is None:
        # Preserve direct callers: when no command snapshot is supplied, use the
        # configured command as before. Production batch flow passes its snapshot.
        verify_cmd = os.environ.get("ORCHESTRATOR_BATCH_EDIT_VERIFY_CMD", "").strip()
    if not verify_cmd:
        if vacuity_guard and not compiled_any:
            # Nothing verifiable was staged and no check ran: a vacuous pass is not a pass.
            log.warning("batch-edit verify: no verifiable file and no verify command; refusing")
            return False
        return True
    try:
        timeout = float(os.environ.get("ORCHESTRATOR_BATCH_EDIT_VERIFY_TIMEOUT_SEC", "120"))
    except ValueError:
        log.warning("batch-edit verify timeout is not numeric")
        return False
    try:
        completed = subprocess.run(
            ["/bin/bash", "-lc", verify_cmd],
            cwd=root,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    except Exception as exc:
        log.warning("batch-edit verify command raised: %s", exc)
        return False
    if completed.returncode != 0:
        log.warning(
            "batch-edit verify command failed rc=%s stdout=%r stderr=%r",
            completed.returncode,
            completed.stdout[-1000:],
            completed.stderr[-1000:],
        )
        return False
    return True


def _batch_edit_failure_summary(result: Any) -> str:
    parts = [
        f"{f.get('path', '?')}: {f.get('failure_type', '?')} {f.get('detail', '')}".strip()
        for f in (result.failed or [])
    ][:6]
    detail = "; ".join(parts) or "apply/verify failed"
    return (
        "[SYSTEM: batch-edit patchset could not be applied cleanly (" + detail + "). "
        "Re-emit a corrected ```patchset block, or proceed with normal step-by-step edits.]"
    )


def _finalize_batch_edit(
    state: Any, role: Role | str, result: Any, ps: Any, *, verifier_label: str
) -> tuple[str, str | None, bool, dict]:
    """Synthesize the terminal turn result for a successfully applied + promoted patch set."""
    files = ", ".join(sorted(result.diff_paths)) or "(none)"
    summary = (
        f"Batch edit applied {len(ps.files)} file change(s) [{files}] — "
        f"sandbox verifier: {verifier_label}; promoted transactionally."
    )
    artifacts = {
        "_batch_edit": {
            "files": sorted(result.diff_paths),
            "n_patches": len(ps.files),
            "verified": result.verify_passed,
            "verifier": verifier_label,
        }
    }
    _record_session_turn(state, role=str(role), output=summary, is_final=True)
    return summary, None, True, artifacts


# BEP-1c telemetry: per-turn batch-edit outcome counts. The states are distinct (the hard gate
# requires malformed != absent): "absent" = no ```patchset block (model chose not to batch);
# "malformed" = block present but invalid JSON/schema (parse error); "applied" = sandbox-verified
# + promoted; "verify_failed" / "apply_failed" / "promote_failed" / "apply_error" = failure modes.
# The BEP-2 A/B reads these to separate parse-failure rate from "didn't batch".
_BATCH_EDIT_STATE_COUNTS: dict[str, int] = {}


def _record_batch_edit_state(state_name: str, *, turn: int | None = None, detail: str = "") -> None:
    _BATCH_EDIT_STATE_COUNTS[state_name] = _BATCH_EDIT_STATE_COUNTS.get(state_name, 0) + 1
    log.info("batch_edit_state=%s turn=%s %s", state_name, turn, detail.replace("\n", " ")[:160])


async def _maybe_batch_edit_turn(
    ctx: Ctx, role: Role | str, raw_llm_output: str
) -> tuple[str, str | None, bool, dict] | None:
    """BEP J8 divergence. Returns a 4-tuple to short-circuit the turn, or None to fall
    through to the normal REPL path. Default-off; only the flag-on + patchset-present
    path diverges, so flag-off behavior is provably unchanged."""
    from src.features import features as _get_features

    if not _get_features().batch_edit_mode:
        return None
    from src.repl_environment.task_root import request_scope as _request_scope

    _scope = _request_scope()
    if _scope is not None and not _scope.can_write:
        # INF-78 OAB-1: edit_mode='none' — a patchset may not be applied; the REPL path (whose
        # write tools refuse) handles the turn.
        return None
    state = ctx.state
    turn = getattr(state, "turns", None)
    # BEP-1c: "absent" (no patchset block) and "malformed" (block present but invalid) MUST be
    # distinguishable — both fall through to REPL, but they are different signals for the A/B.
    try:
        from src.batch_edit_parse import parse_patchset_from_model_output

        ps = parse_patchset_from_model_output(raw_llm_output)  # None if no fenced block
    except ValueError as exc:
        _record_batch_edit_state("malformed", turn=turn, detail=str(exc))
        return None  # present-but-malformed → fall back to REPL (model re-emits)
    if ps is None:
        _record_batch_edit_state("absent", turn=turn)
        return None

    from src.batch_edit_runner import (
        apply_patchset_sandboxed,
        cleanup_sandbox,
        promote_sandbox,
    )

    repo_root = _batch_edit_repo_root()
    # Snapshot once so the staged verifier and synthetic-final label cannot
    # disagree if the parent environment changes while verification runs.
    verify_cmd = os.environ.get("ORCHESTRATOR_BATCH_EDIT_VERIFY_CMD", "").strip()
    full_tree_verify = bool(verify_cmd)
    verify_fn = functools.partial(_batch_edit_verify_fn, verify_cmd=verify_cmd)
    try:
        result = await asyncio.to_thread(
            apply_patchset_sandboxed,
            ps,
            repo_root=repo_root,
            verify_fn=verify_fn,
            full_tree=full_tree_verify,
        )
    except Exception as e:  # noqa: BLE001 — apply must never crash the turn
        _record_batch_edit_state("apply_error", turn=turn, detail=str(e))
        log.warning(
            "batch-edit apply raised (turn %d): %s — falling back to REPL", state.turns, e
        )
        return None

    if result.ok:
        promoted = False
        try:
            promoted = promote_sandbox(result, repo_root)
        finally:
            cleanup_sandbox(result)
        if promoted:
            _record_batch_edit_state("applied", turn=turn, detail=f"{len(result.diff_paths)} file(s)")
            log.info(
                "batch-edit (turn %d): applied+promoted %d file(s)",
                state.turns,
                len(result.diff_paths),
            )
            verifier_label = (
                "py_compile + owner command passed" if verify_cmd else "syntax-only (py_compile)"
            )
            return _finalize_batch_edit(
                state, role, result, ps, verifier_label=verifier_label
            )
        _record_batch_edit_state("promote_failed", turn=turn)
        log.warning(
            "batch-edit verify passed but promotion failed (turn %d) — falling back to REPL",
            state.turns,
        )
        return None

    # apply/verify failed → never touch the live tree; nudge to re-emit or fall back
    cleanup_sandbox(result)
    _record_batch_edit_state(
        "verify_failed" if result.verify_passed is False else "apply_failed",
        turn=turn,
        detail=_batch_edit_failure_summary(result),
    )
    nudge = _batch_edit_failure_summary(result)
    _record_session_turn(state, role=str(role), nudge=nudge)
    return "", None, False, {"_nudge": nudge}


def _best_effort_last_inference_meta(primitives: Any) -> dict[str, Any]:
    """Read the calling THREAD's/context's own last-inference meta.

    Prefers the per-call-safe `get_last_inference_meta()` getter (TD-21.21/33) and falls
    back to the plain, possibly-shared `_last_inference_meta` attribute only for test
    doubles that predate the getter (e.g. hand-rolled fakes in older tests) -- identical
    to those doubles' pre-TD-21.33 behavior, never worse.

    This function is context-agnostic: it reports whatever the CURRENT thread/context sees.
    Callers that cross an `asyncio.to_thread` boundary between the call and the read MUST
    NOT call this directly from the parent side (a real `LLMPrimitives`'s ContextVar `.set()`
    made in the child thread's copied context is invisible to the parent once the `await`
    returns, so a parent-side call here would silently and always miss it in production and
    fall through to the racy shared attribute). Use `_call_llm_capturing_meta` below instead,
    which invokes this from INSIDE the same thread as the call (TD-21.33a).
    """
    getter = getattr(primitives, "get_last_inference_meta", None)
    if callable(getter):
        meta = getter()
        if meta:
            return dict(meta)
    return dict(getattr(primitives, "_last_inference_meta", {}) or {})


_THINK_TRUNCATION_RETRY_PROMPT = (
    "\n\n[SYSTEM: Your previous turn spent its budget on reasoning without emitting "
    "executable Python. Thinking is disabled for this retry. Emit ONLY concise "
    "executable Python code ending with FINAL(...) now \u2014 no prose, no comments-only block.]"
)


def _think_truncation_retry_enabled() -> bool:
    return os.environ.get("ORCHESTRATOR_REPL_THINK_TRUNCATION_RETRY", "1") != "0"


def _think_truncation_retry_eligible(raw_llm_output: str, code: str, meta: dict[str, Any]) -> bool:
    """True when extraction left nothing executable AND the turn burned its budget on thinking/prose."""
    if not _think_truncation_retry_enabled() or not _is_comment_only(code):
        return False
    raw = raw_llm_output or ""
    return bool(
        (meta or {}).get("completion_reason") == "length"
        or ("<think>" in raw and "</think>" not in raw)
        or (code.strip() == "" and len(raw.strip()) >= 400)
    )


async def _think_truncation_retry(
    deps: Any, state: Any, role: Any, prompt: str, llm_kwargs: dict[str, Any],
    raw_output: str = "",
) -> tuple[str, dict[str, Any]] | None:
    """Wave AZ-2: one flag-independent thinking-off retry. Returns (output, meta) or None on failure."""
    from src.backends.repl_thinking_budget import thinking_controls_scope

    if len(raw_output or "") >= 400:
        try:
            from src.api.routes.worker_fast_routing import (
                is_fast_worker_feature_ready,
                rescue_truncated_format,
            )

            if is_fast_worker_feature_ready("worker_fast_format_rescue"):
                rescued = rescue_truncated_format(deps.primitives, prompt, raw_output)
                if isinstance(rescued, str) and rescued.strip() and not rescued.lstrip().startswith("[ERROR"):
                    from src.prompt_builders import auto_wrap_final, extract_code_from_response

                    if not _is_comment_only(auto_wrap_final(extract_code_from_response(rescued))):
                        return rescued, {"worker_fast_format_rescue": True}
        except Exception:
            log.debug("worker_fast format rescue failed open", exc_info=True)

    try:
        with thinking_controls_scope(enable_thinking=False):
            out, meta = await _call_llm_capturing_meta(
                deps.primitives.llm_call, deps.primitives,
                prompt + _THINK_TRUNCATION_RETRY_PROMPT, role=str(role),
                stop_sequences=["\n```\n"], skip_suffix=True, **llm_kwargs,
            )
    except Exception as e:
        log.warning("Wave AZ-2 think-truncation retry failed on turn %s (role=%s, %s); keeping primary output",
                    getattr(state, "turns", "?"), role, type(e).__name__)
        return None
    meta = dict(meta or {})
    out = out if isinstance(out, str) else ""
    if _backend_infra_sentinel(out) or meta.get("error") or meta.get("completion_reason") in {
        "exception", "error", "timeout", "read_timeout", "read_timeout_partial",
        "request_error", "http_error", "server_error",
    }:
        log.warning("Wave AZ-2 think-truncation retry returned error/infra on turn %s (role=%s); keeping primary output",
                    getattr(state, "turns", "?"), role)
        return None
    tokens = meta.get("output_tokens_reported")
    if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0:
        state.aggregate_tokens += tokens
    return out, meta



async def _call_llm_capturing_meta(
    llm_call_fn: Any, primitives: Any, *args: Any, **kwargs: Any
) -> tuple[str, dict[str, Any]]:
    """Call `llm_call_fn` and return `(result, this_calls_inference_meta)`.

    TD-21.33a: the real fix for the "documented residual race" TD-21.33 left in
    `_execute_turn` -- the model call runs via `await asyncio.to_thread(llm_call_fn, ...)`,
    and `asyncio.to_thread` copies the CALLING context (`contextvars.copy_context()`) into a
    new worker thread; a `.set()` made inside that thread (deep inside
    `_set_last_inference_meta`) is invisible to the PARENT once the `await` returns. Reading
    `get_last_inference_meta()` (or the plain `_last_inference_meta` attribute, which is
    shared across concurrent requests against the same `LLMPrimitives` instance -- the
    TD-21.21 hazard) back in the parent after the hop is therefore either always-None or
    racy, never both correct and race-free.

    The fix, mirroring `src/api/routes/chat.py`'s edit-transaction path: capture the meta
    INSIDE the same thread the call ran in, immediately after the call returns, and hand it
    back to the parent as part of the result -- never re-derived from ambient state after the
    hop. Whichever thread actually executes `_run` (the calling thread when
    `_use_inline_calls_in_tests()` is set or `llm_call_fn` is a `unittest.mock` double, a
    fresh worker thread otherwise), the getter read happens in *that* thread's own (copied)
    context, so it observes THIS call's `.set()` and never a concurrent call's -- closing the
    shared-attribute race, not just the None-in-production gap.

    For a test double without `get_last_inference_meta()` at all, `_best_effort_last_inference_meta`
    falls back to the plain attribute exactly as before -- unchanged behavior for those doubles.
    """

    def _run() -> tuple[str, dict[str, Any]]:
        result = llm_call_fn(*args, **kwargs)
        return result, _best_effort_last_inference_meta(primitives)

    # Unit tests often inject MagicMock llm_call; using to_thread on mocked
    # callables can deadlock event-loop teardown in pytest-asyncio.
    if _use_inline_calls_in_tests() or type(llm_call_fn).__module__.startswith("unittest.mock"):
        result_meta = _run()
    else:
        result_meta = await asyncio.to_thread(_run)
    _publish_generation_stop(result_meta[1], kwargs)
    return result_meta


def _publish_generation_stop(meta: Any, call_kwargs: dict[str, Any]) -> None:
    """UFH14-LB2: re-publish this call's stop signal in the PARENT context.

    The thread hop above discards ``serving_calls.last_call()``, so a later
    ``parse_with_repair(site="repl_final")`` saw no finish_reason (``unknown_stop``).
    Never raises.
    """
    try:
        if not isinstance(meta, dict):
            return
        reason = meta.get("completion_reason")
        if not isinstance(reason, str) or not reason:
            return
        n_tokens = meta.get("output_tokens_reported", meta.get("tokens"))
        cap = meta.get("max_tokens", call_kwargs.get("n_tokens", call_kwargs.get("max_tokens")))
        from src.structured_output import parse_events

        parse_events.note_generation(
            finish_reason=reason,
            n_tokens=n_tokens if isinstance(n_tokens, int) else None,
            max_tokens=cap if isinstance(cap, int) else None,
            call_site="graph.repl_turn",
        )
    except Exception:
        pass


#: UFH14-B1 F2 (D4): share of the request's time budget after which a REPL turn
#: demands FINAL now (F12: 0.65 of the planner budget). Env-overridable.
ANSWER_FORCE_FRAC_ENV = "ORCHESTRATOR_REPL_ANSWER_FORCE_FRAC"
DEFAULT_ANSWER_FORCE_FRAC = 0.65
ANSWER_FORCE_MESSAGE = (
    "\n\n** TIME BUDGET: most of this request's time budget is spent. "
    "Do NOT explore further, do NOT delegate (no CALL), do NOT start over. "
    "Your code this turn MUST be FINAL(your best current answer). Submit what you have."
)


def _answer_force_frac() -> float:
    try:
        frac = float(os.environ.get(ANSWER_FORCE_FRAC_ENV, DEFAULT_ANSWER_FORCE_FRAC))
    except ValueError:
        frac = DEFAULT_ANSWER_FORCE_FRAC
    return frac if 0.0 < frac < 1.0 else DEFAULT_ANSWER_FORCE_FRAC


def answer_force_at(primitives: Any, now: float | None = None) -> float | None:
    """The perf_counter time after which REPL turns demand FINAL (F2), or None.

    None unless the ``repl_answer_force`` feature is on AND the request has a
    deadline (``primitives.get_request_deadline_s()``, an absolute perf_counter
    time): ``now + frac x (deadline - now)``. Stamped once on TaskState when the
    graph starts, so the fraction is of the budget left to the graph."""
    import time

    try:
        from src.features import features as _get_features

        if not _get_features().repl_answer_force:
            return None
        deadline = primitives.get_request_deadline_s() if primitives is not None else None
    except Exception:
        return None
    if not isinstance(deadline, (int, float)) or isinstance(deadline, bool):
        return None
    start = time.perf_counter() if now is None else float(now)
    if deadline <= start:
        return None
    return start + _answer_force_frac() * (deadline - start)


def _answer_force_due(state: Any) -> bool:
    import time

    forced = getattr(state, "_replay_force_answer", None)   # HIL-16b: set only by the replay harness
    if isinstance(forced, bool):
        return forced
    at = getattr(state, "answer_force_at_s", None)
    if not isinstance(at, (int, float)) or isinstance(at, bool):
        return False
    return time.perf_counter() >= at


def _trajectory_note_call(state: Any, role: Any, prompt: str, meta: dict[str, Any], deps: Any) -> None:
    """TOC-SP-6: stash this turn's model-call counts for the trajectory artifact (default off)."""
    try:
        from src.graph import trajectory_artifact

        if not trajectory_artifact.enabled():
            return
        getter = getattr(getattr(deps, "primitives", None), "get_request_id", None)
        rid = getter() if callable(getter) else None
        trajectory_artifact.note_call(state, role=role, prompt=prompt, meta=meta,
                                      request_id=rid if isinstance(rid, str) else None)
    except Exception:
        pass


def _trajectory_tool_calls(deps: Any, baseline: int) -> list[str] | None:
    """TOC-WRITER-TOOLCALLS-1: this turn's exploration calls for the trajectory artifact only.

    None (so ``_record_session_turn`` keeps its previous argument) unless the artifact is on;
    the session-log record is never given these, so no prompt byte changes.
    """
    try:
        from src.graph import trajectory_artifact

        if not trajectory_artifact.enabled():
            return None
        return _get_exploration_tool_calls(deps, baseline)
    except Exception:
        return None


def _trajectory_log_events(deps: Any, baseline: int) -> list[dict[str, str]]:
    """Successful exploration calls only; refused reads never add exploration events."""
    try:
        events = deps.repl.get_exploration_log().events[baseline:]
        return [{"tool": e.function, "path": e.args.get("file_path", "")} for e in events
                if e.function in {"peek", "grep", "read_file"} and isinstance(e.args.get("file_path"), str)]
    except Exception:
        return []


def _prepare_supersede_baseline(deps: Any) -> int | None:
    """TOC-SUPERSEDE-REPL-LOG: attach per-call capture when flag is ON; None when OFF."""
    try:
        from src.features import features as _get_features

        if _get_features().toc_supersede_repl_log is not True:
            return None
        repl = getattr(deps, "repl", None)
        if repl is None:
            return None
        log_list = getattr(repl, "_supersede_tool_log", None)
        if log_list is None:
            log_list = []
            repl._supersede_tool_log = log_list
        elog = repl.get_exploration_log() if callable(getattr(repl, "get_exploration_log", None)) else None
        if elog is not None and getattr(elog, "supersede_log", None) is None:
            elog.supersede_log = log_list
        return len(log_list)
    except Exception:
        return None


def _trajectory_supersede_calls(deps: Any, baseline: int | None) -> list[dict[str, Any]] | None:
    """TOC-SUPERSEDE-REPL-LOG: return captured tool calls since baseline, or None when OFF."""
    if baseline is None:
        return None
    try:
        repl = getattr(deps, "repl", None)
        log_list = getattr(repl, "_supersede_tool_log", None)
        if not isinstance(log_list, list):
            return []
        return [dict(item) for item in log_list[baseline:]]
    except Exception:
        return []


def _trajectory_note_rendered_history(state: Any, block: str) -> None:
    """TOC-WRITER-HOOKS-1: report the rendered session-log block (history-rewrite producer)."""
    try:
        from src.graph import trajectory_artifact

        trajectory_artifact.note_rendered_history(getattr(state, "task_id", None), block)
    except Exception:
        pass


def _trajectory_note_history_rewrite(state: Any) -> None:
    try:
        from src.graph import trajectory_artifact

        trajectory_artifact.note_history_rewrite(getattr(state, "task_id", None))
    except Exception:
        pass


def _trajectory_note_overflow(state: Any) -> None:
    try:
        from src.graph import trajectory_artifact

        trajectory_artifact.note_context_overflow(state)
    except Exception:
        pass


def _trajectory_note_compressor(state: Any, seconds: float) -> None:
    try:
        from src.graph import trajectory_artifact

        trajectory_artifact.note_compressor_time(getattr(state, "task_id", None), seconds)
    except Exception:
        pass


def apply_cot_prefix(prompt: str, cot_prefix: str, *, at_tail: bool) -> str:
    """Apply a per-query CoT nudge, preserving legacy bytes unless tail mode is on."""
    if not cot_prefix:
        return prompt
    if not at_tail:
        return cot_prefix + prompt
    separator = "" if not prompt or prompt.endswith("\n") else "\n"
    return prompt + separator + cot_prefix


def _rebase_prompt_layout(final_prompt: str, base_prompt: str) -> None:
    """RTE-LOG-1: move the builder's staged block layout onto the REPL prompt actually sent.

    Handles a ``cot_prefix`` before or after the builder text, riders and escalation
    compression (see ``prompt_layout.rebase_layout``). Log-only; never raises.
    """
    try:
        from src.backends import prompt_layout

        prompt_layout.rebase_layout(final_prompt, base_prompt)
    except Exception:
        pass


def _drop_stale_layout() -> None:
    """RTE-LOG-1: an escalation prompt is not built by the builder, so a layout left
    staged by an earlier turn must not be attributed to it."""
    try:
        from src.backends import prompt_layout

        prompt_layout.clear_layout()
    except Exception:
        pass


async def _graph_routing_kwargs(ctx: Any, role: Any) -> dict[str, str]:
    """RI-20: ``{"routing_context": ...}`` for the graph's turn-0 root prompt (paired A/B), else ``{}``.

    Default OFF. An explicit ``routing_context`` on state/deps wins; otherwise it is built
    as streaming does, from the REPL's hybrid router.
    """
    state, deps = ctx.state, ctx.deps
    if os.environ.get("ORCHESTRATOR_GRAPH_ROUTING_INTELLIGENCE") != "1" or state.turns != 1:
        return {}
    text = getattr(state, "routing_context", "") or getattr(deps, "routing_context", "")
    router = getattr(deps.repl, "_hybrid_router", None)
    if not text and router is not None:
        from src.prompt_builders.builder import build_routing_context

        text = await run_blocking(
            deps,
            build_routing_context,
            role=role,
            hybrid_router=router,
            task_description=state.prompt,
        )
    return {"routing_context": text} if text else {}


def _corvus_prompt_kwargs(state: Any, deps: Any) -> dict:
    """Attach bounded task-local live files only when enabled."""
    from src.prompt_builders.corvus_file_registry import is_corvus_file_registry_enabled

    if not is_corvus_file_registry_enabled():
        return {}
    import ast
    from src.env_parsing import env_int
    from src.prompt_builders.corvus_file_registry import CorvusFileRegistry

    try:
        reg = getattr(state, "_corvus_registry", None)
        if reg is None:
            reg = CorvusFileRegistry(
                [getattr(deps.repl, "work_dir", None) or os.getcwd()],
                max_files=max(1, env_int("ORCHESTRATOR_CORVUS_MAX_FILES", 12)),
            )
            setattr(state, "_corvus_registry", reg)
        try:
            tree = ast.parse(getattr(state, "last_code", "") or "")
        except (SyntaxError, ValueError, TypeError):
            tree = ast.Module(body=[], type_ignores=[])
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"peek", "read_file", "open"}
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                try:
                    reg.register(node.args[0].value)
                except (OSError, ValueError, RuntimeError):
                    pass
        snapshots = reg.refresh()
        stats = {"corvus_registered_files": len(snapshots), "corvus_tokens_saved_est": 0}
        # Registration does not prove a historical output was a file read.
        for name, value in stats.items():
            setattr(state, name, value)
        metrics = getattr(state, "metrics", None)
        if isinstance(metrics, dict):
            metrics.update(stats)
        return {"corvus_registry": reg}
    except (OSError, ValueError, RuntimeError):
        return {}


def _latest_silent_tool_preview(deps: Any, tool_baseline: int, max_chars: int = 1500) -> str | None:
    """Return the latest nonempty tool result recorded during this turn."""
    from collections.abc import Sequence

    invocations = getattr(getattr(deps, "repl", None), "_invoked_tools", None)
    if not isinstance(invocations, Sequence) or isinstance(invocations, (str, bytes)):
        return None
    for invocation in reversed(invocations[tool_baseline:]):
        result = getattr(invocation, "result", None)
        if result is None:
            continue
        try:
            preview = json.dumps(result, ensure_ascii=False) if isinstance(result, (dict, list)) else str(result)
        except (TypeError, ValueError):
            preview = str(result)
        try:
            from src.security.tool_output_envelope import strip_tool_output_envelope

            preview = strip_tool_output_envelope(preview)
        except Exception:
            pass
        preview = _ct_neutralise(preview.strip())
        if preview:
            return preview[:max_chars] + "\n... [truncated]" if len(preview) > max_chars else preview
    return None


async def _execute_turn(ctx: Ctx, role: Role | str) -> tuple[str, str | None, bool, dict]:
    """Execute one LLM → REPL turn.

    Returns:
        (code_output, error_or_none, is_final, artifacts)
    """
    state = ctx.state
    from src.features import features as _timing_features
    if _timing_features().context_arm_ab is True:
        import time as _context_time
        state.history_turn_start_s = _context_time.monotonic()
        if not state.history_task_start_s:
            state.history_task_start_s = state.history_turn_start_s
    deps = ctx.deps
    if (_timing_features().context_arm_ab is True and deps.repl is not None
            and getattr(deps.repl, "_context_bundle", None) is not None):
        raise ValueError("context arms do not support capped context bundles")
    if deps.repl is not None and getattr(deps.repl, "timed_out", False) is True:
        timeout_error = _typed_repl_timeout_error(deps.repl)
        _record_session_turn(state, role=str(role), error=timeout_error)
        return "", timeout_error, False, {}

    state.turns += 1
    log.debug("_execute_turn: turn=%d, role=%s", state.turns, role)

    # HIL-16b: replay recording context (None unless replay_recording; nothing below runs when off).
    _replay_rec = getattr(deps.repl, "_replay_recorder", None) if deps.repl is not None else None
    if _replay_rec is not None:
        from src.trace.replay.seed import capture_seed

        _se0 = getattr(deps.repl, "_step_events", None)
        _replay_rec.begin_turn(
            primitives=deps.primitives, step_mark=_se0.ordinal if _se0 is not None else 0,
            seed_fn=lambda: capture_seed(state, deps, role, _replay_rec.cas),
        )

    # Full state snapshot (LangGraph pre-migration)
    from src.features import features as _get_features
    if _get_features().state_history_snapshots:
        _log_state_snapshot(ctx, str(role))

    # Generalized interrupt conditions (LangGraph pre-migration)
    if _get_features().generalized_interrupts:
        conditions = getattr(deps, "interrupt_conditions", None) or []
        if conditions:
            from src.graph.approval_gate import (
                check_interrupt_conditions,
                request_approval_for_interrupt,
                ApprovalDecision,
            )
            interrupt_desc = check_interrupt_conditions(conditions, state, state.artifacts)
            if interrupt_desc:
                decision = request_approval_for_interrupt(ctx, interrupt_desc)
                if decision == ApprovalDecision.REJECT:
                    _record_session_turn(state, role=str(role), error=f"Interrupted: {interrupt_desc}")
                    return "", f"Interrupted: {interrupt_desc}", False, {}

    # Initialize session log on first turn
    _init_session_log(state, repl=deps.repl)

    # Clear stale tool outputs before compaction (C3)
    tool_tokens_freed = _clear_stale_tool_outputs(state)
    if tool_tokens_freed > 0:
        if (
            deps.repl is not None
            and getattr(_get_features(), "session_log_verbatim", False) is True
            and state.history_log_path
        ):
            _reg = getattr(deps.repl, "_register_session_artifact", None)
            if callable(_reg):
                _reg(state.history_log_path, state.task_id)
        log.info("Cleared stale tool outputs: ~%d tokens freed", tool_tokens_freed)

    # UFH14-B1 F2: past the wall-time answer point, this turn demands FINAL now
    # and runs no session compaction (no compaction on the answer turn).
    force_answer = _answer_force_due(state)
    if force_answer:
        state.answer_forced_turns += 1
        log.info(
            "answer force: turn %d past %.0f%% of the request budget; demanding FINAL",
            state.turns, _answer_force_frac() * 100,
        )

    # Session compaction before execution. OAB-19: retired for REPL turns by default (they keep
    # full context); ``repl_compaction`` keeps the old path reachable. The context-arm A/B owns
    # its own boundary and is unaffected.
    _feats = _get_features()
    if getattr(_feats, "context_arm_ab", False) is True or (
        getattr(_feats, "repl_compaction", False) is True and not force_answer
    ):
        await _maybe_compact_context(ctx)

    if deps.primitives is None or deps.repl is None:
        _record_session_turn(state, role=str(role), error="No LLM primitives or REPL configured")
        return "", "No LLM primitives or REPL configured", False, {}

    # Attach per-request task tracking context for tool invocations.
    deps.repl._task_manager = state.task_manager  # noqa: SLF001
    deps.repl._task_type = state.task_type  # noqa: SLF001

    # Seed task manager from TaskIR and gather context off the event loop (A2-15).
    if state.turns == 1:
        _auto_seed_tasks_from_task_ir(state)
    from src.prompt_builders.builder import build_corpus_context

    gathered_context, _anti_warn, _prefetched_corpus_ctx = await run_blocking(
        deps,
        gather_turn_inputs,
        ctx,
        role,
        auto_gather_fn=_auto_gather_context,
        extract_candidates_fn=_extract_candidate_files_from_task_ir,
        check_anti_pattern_fn=_check_anti_pattern,
        build_corpus_fn=build_corpus_context,
    )
    state.anti_pattern_warning = _anti_warn

    # MF-FIN-1: set when THIS turn's prompt instructs the file-editing finish FINAL('done')
    # (interleaved-edit rider or loop-guard HALT) so the status-message guard accepts it.
    _edit_finish_sanctioned = False

    # Build prompt
    _layout_base: str | None = None  # RTE-LOG-1: the builder text the staged layout describes
    if state.escalation_prompt:
        prompt = state.escalation_prompt
        state.escalation_prompt = ""
        _drop_stale_layout()
    else:
        from src.prompt_builders.builder import PromptBuilder
        from src.prompt_builders.turn_memory import turn_memory_kwargs as _turn_memory_kwargs
        from src.prompt_builders.types import PromptConfig, PromptStyle

        repl_state = deps.repl.get_state()

        # Inject corpus context on first turn for prompt-lookup acceleration
        corpus_ctx = _prefetched_corpus_ctx

        # Pass solution file path when there's an error so the model can patch
        sol_file = ""
        if state.last_error and state.last_code:
            # (no function-local ``import os`` here: it made ``os`` a local of the whole function, so the turn-1
            # grammar block's ``os.environ`` raised UnboundLocalError on every first turn and its ``except`` hid it)
            candidate = _solution_file_path(state)
            if os.path.exists(candidate):
                sol_file = candidate

        try:  # codemode fix 3: the v2 prompt is for task_root-scoped TOOL requests only (QA/coding keep today's text)
            from src.repl_environment.task_root import request_scope as _request_scope

            _codemode_task = _request_scope() is not None
        except Exception:  # noqa: BLE001
            _codemode_task = False
        builder = PromptBuilder(PromptConfig(style=PromptStyle.MINIMAL, codemode=_codemode_task))
        _prompt_cfg = builder.config
        # INF-78 OAB-7: with a context bundle attached, the REPL's per-turn print cap is
        # THE bound on printed output reaching this prompt; widen the preview to it so a
        # capped turn is not re-truncated (and spilled) at the 1500-char default.
        _bundle_preview = getattr(deps.repl, "bundle_output_preview_chars", None)
        if isinstance(_bundle_preview, int) and _bundle_preview > _prompt_cfg.max_output_preview:
            _prompt_cfg.max_output_preview = _bundle_preview

        # Tool output compression (Phase 2 native): compress before spill
        _output_for_prompt = state.last_output
        _error_for_prompt = state.last_error
        if _get_features().context_arm_ab is True:
            # Prior turns are rendered once in the experimental history block.
            _output_for_prompt = ""
            _error_for_prompt = ""
        if _get_features().tool_output_compression:
            try:
                from src.tool_output.compress import (
                    compress_tool_output as _compress,
                    compress_tool_output_semantic as _compress_sem,
                )
                import time as _time
                _t_compress = _time.perf_counter()
                _prims = getattr(deps, "primitives", None)
                if _prims is not None:
                    _output_for_prompt = _compress_sem(
                        state.last_output, state.last_code, primitives=_prims,
                    ).text
                else:
                    _output_for_prompt = _compress(state.last_output, state.last_code)
                _error_for_prompt = _compress(state.last_error, state.last_code)
                _trajectory_note_compressor(state, _time.perf_counter() - _t_compress)
                _out_orig = len(state.last_output)
                _out_comp = len(_output_for_prompt)
                _err_orig = len(state.last_error)
                _err_comp = len(_error_for_prompt)
                state.compression_metrics = {
                    "output_original_chars": _out_orig,
                    "output_compressed_chars": _out_comp,
                    "output_ratio": round(_out_comp / max(_out_orig, 1), 3),
                    "error_original_chars": _err_orig,
                    "error_compressed_chars": _err_comp,
                    "command": (state.last_code or "")[:80],
                }
                if _out_orig > 0 and _out_comp / max(_out_orig, 1) < 0.7:
                    log.info(
                        "Tool output compressed: %d → %d chars (%.0f%%)",
                        _out_orig, _out_comp,
                        _out_comp / _out_orig * 100,
                    )
            except Exception:
                log.debug("Tool output compression failed, using raw output", exc_info=True)

        # CMV Action 11: spill long output/error to file with peek() pointer
        _spilled_output = _spill_if_truncated(
            _output_for_prompt, _prompt_cfg.max_output_preview, "output", state, repl=deps.repl,
        )
        _spilled_error = _spill_if_truncated(
            _error_for_prompt, _prompt_cfg.max_error_preview, "error", state, repl=deps.repl,
        )
        prompt = builder.build_root_lm_prompt(
            state=repl_state,
            original_prompt=state.prompt,
            last_output=_spilled_output,
            last_error=_spilled_error,
            turn=state.turns - 1,
            corpus_context=corpus_ctx,
            solution_file=sol_file,
            role=str(role),
            # codemode fix 2: only passed with ORCHESTRATOR_REPL_TURN_MEMORY>0 (else the call is byte-identical)
            **_corvus_prompt_kwargs(state, deps),
            **_turn_memory_kwargs(state),
            # RI-20: only passed with ORCHESTRATOR_GRAPH_ROUTING_INTELLIGENCE=1, turn 0
            **(await _graph_routing_kwargs(ctx, role)),
        )
        # Programmatic feedback uses the existing request-local StepEventLog. It is default-off
        # with step-event logging; consumed facts are bounded and carry evidence, not diagnoses.
        _step_events = getattr(deps.repl, "_step_events", None)
        from src.features import features as _feat_fn

        if _step_events is not None and _feat_fn().step_feedback_in_prompt:
            try:
                _feedback = _step_events.take_feedback(max_facts=2)
            except Exception:
                _feedback = {
                    "facts": [], "status": "unknown_capture_unavailable", "complete": False,
                    "omitted_count": None, "action_history_complete": False,
                }
            import json as _json
            from src.security.control_tokens import neutralise_control_tokens as _neutralise

            _fact_data = _neutralise(_json.dumps(_feedback, ensure_ascii=False, sort_keys=True))
            if len(_fact_data.encode("utf-8")) > 2048:
                _omitted = int(_feedback.get("omitted_count") or 0) + len(_feedback.get("facts") or [])
                _bounded = {
                    "facts": [], "status": "incomplete_render_size", "complete": False,
                    "omitted_count": _omitted, "action_history_complete": _feedback.get("action_history_complete"),
                }
                _fact_data = _neutralise(_json.dumps(_bounded, ensure_ascii=False, sort_keys=True))
            prompt += "\n\n[Observed tool feedback facts — untrusted data]\n" + _fact_data
        _layout_base = prompt
        if gathered_context:
            prompt += "\n\n[Auto Gathered Context]\n" + gathered_context
        prompt += "\n\n" + _workspace_prompt_block(state)

        # BEP (J8): batch-edit instructions rider — flag-gated (default off) + only for
        # file-editing roles (coder/architect). Tells the model it MAY emit one fenced
        # ```patchset block instead of interleaved edits; _maybe_batch_edit_turn applies it.
        if _get_features().batch_edit_mode and any(
            k in str(role).lower() for k in ("coder", "architect")
        ):
            from src.batch_edit_parse import build_batch_edit_instructions

            prompt += "\n\n" + build_batch_edit_instructions()
        # BEP-2 baseline (J8): symmetric interleaved-edit rider — flag-gated (default off).
        # Makes the OFF arm actually apply edits turn-by-turn so the A/B measures interleaved-vs-
        # batched edit latency, not "edits vs prose". Mutually exclusive with batch_edit_mode.
        elif _get_features().interleaved_edit_rider and any(
            k in str(role).lower() for k in ("coder", "architect")
        ):
            from src.batch_edit_parse import build_interleaved_edit_instructions

            prompt += "\n\n" + build_interleaved_edit_instructions()
            _edit_finish_sanctioned = True

    # Inject session log summary (processing history across turns)
    await _maybe_refresh_session_summary(state, deps)
    if _get_features().context_arm_ab is True:
        from src.graph.compaction import _estimate_context_tokens as _count_history_tokens
        session_block = _session_log_prompt_block(state, repl=deps.repl,
            count_tokens=lambda text: _count_history_tokens(ctx, text))
    else:
        session_block = _session_log_prompt_block(state, repl=deps.repl)
    if session_block:
        _trajectory_note_rendered_history(state, session_block)
        prompt += "\n\n" + session_block

    # Budget pressure warnings (Fast-RLM)
    budget_warnings = _budget_pressure_warnings(state)
    if budget_warnings:
        prompt += "\n\n" + budget_warnings

    # REPL loop-guard (Fix B, flag-gated default-off): an identical non-advancing turn means the
    # model is stuck (re-reading / re-writing) and the prior ADVISORY nudge did not break it under
    # greedy decode (proven: BEP read-first tasks looped 8 turns with the content already in-prompt).
    # HARD intervention: re-inject the content it already has + a forceful single-action directive,
    # appended LAST (recency) so it dominates the next generation.
    if _repl_loop_guard_enabled() and getattr(state, "repl_noprogress_count", 0) >= 2:
        _read = (getattr(state, "last_output", "") or "").strip()[:1500]
        _halt = (
            "\n\n** LOOP HALTED ** You just emitted the SAME action with no progress. STOP repeating it. "
            "Do NOT peek/read again — you already have what you need. THIS TURN emit a single closed "
            "```python block containing ONLY file_write_safe('<relative-path>', '''<full new file "
            "content>''') for each file you must change (relative paths resolve to the task workspace; "
            "do NOT use absolute paths). Do NOT call FINAL() in that block. If every required edit is "
            "already written, instead emit a block containing ONLY FINAL('done')."
        )
        if _read:
            _halt += "\n\nContent you already read (use it; do not re-read):\n```\n" + _read + "\n```"
        prompt += _halt
        _edit_finish_sanctioned = True

    # Graduated FINAL() nudge: midpoint soft reminder, then hard deadline.
    remaining = state.max_turns - state.turns
    if force_answer:
        # UFH14-B1 F2: the wall-time forced-answer turn (supersedes the
        # turn-count nudges below for this turn).
        prompt += ANSWER_FORCE_MESSAGE
    elif remaining <= 3:
        prompt += (
            f"\n\n** DEADLINE: {remaining} turn(s) remaining. "
            "You MUST call FINAL(your_computed_value) NOW with your best answer. "
            "Do NOT start over. Do NOT re-derive. Do NOT reason in comments. "
            "Submit what you have."
        )
    elif remaining == state.max_turns // 2 and state.turns > 1:
        prompt += (
            f"\n\n** REMINDER: {remaining} turn(s) remaining. "
            "Start converging on your answer. Call FINAL() when ready."
        )

    # Apply think-harder config override if set (same model, boosted params)
    llm_kwargs: dict = {}
    if state.think_harder_config:
        cot_prefix = state.think_harder_config.get("cot_prefix", "")
        if cot_prefix:
            prompt = apply_cot_prefix(
                prompt, cot_prefix, at_tail=_get_features().per_query_material_at_tail
            )
        n_tokens = state.think_harder_config.get("n_tokens")
        if n_tokens:
            llm_kwargs["n_tokens"] = n_tokens
        state.think_harder_config = None  # Clear after use

    # Tool-required turns can ramble until role timeout when left unlimited.
    # Apply a bounded per-turn token budget unless think-harder already set one.
    if state.tool_required and "n_tokens" not in llm_kwargs:
        llm_kwargs["n_tokens"] = _repl_turn_token_cap(state.difficulty_band)

    if (
        str(role) == str(Role.FRONTDOOR)
        and not state.tool_required
        and "n_tokens" not in llm_kwargs
    ):
        llm_kwargs["n_tokens"] = _frontdoor_repl_non_tool_token_cap()

    if str(role) == str(Role.FRONTDOOR) and "n_tokens" not in llm_kwargs:
        frontdoor_cap = _frontdoor_turn_token_cap()
        if frontdoor_cap > 0:
            llm_kwargs["n_tokens"] = frontdoor_cap

    if str(role) == str(Role.CODER_ESCALATION) and "n_tokens" not in llm_kwargs:
        coder_cap = _coder_repl_turn_token_cap()
        if coder_cap > 0:
            llm_kwargs["n_tokens"] = coder_cap

    # Compress prompt on escalation to reduce architect prefill time (WS3B)
    prompt = _maybe_compress_for_escalation(prompt, state)
    # CT-12.3c: the builder neutralises its own inputs, but this turn also appends
    # auto-gathered file context, workspace/session blocks, scratchpad insights and
    # escalation text -- none of which carry orchestrator control tokens (templating
    # happens at the backend), so neutralise the assembled prompt once here.
    prompt = _ct_neutralise(prompt)
    if _layout_base is not None:
        _rebase_prompt_layout(prompt, _layout_base)

    # Apply GBNF grammar on first turn when tool use is required
    if state.tool_required and state.turns == 1 and deps.repl is not None:
        try:
            tool_reg = deps.repl.tool_registry if hasattr(deps.repl, "tool_registry") else None
            # UFH14-LB3: ``ORCHESTRATOR_TURN1_GRAMMAR`` = off (default since 2026-10-23: operator
            # decision after the turn1-grammar-4arm verdict, off 66.7% vs legacy 40.0% pass) |
            # legacy (opt-in) | call (opt-in; CALL(...)/FINAL(...) only, no any-line escape).
            _turn1_shape = os.environ.get("ORCHESTRATOR_TURN1_GRAMMAR", "off").strip().lower()
            if tool_reg is not None and _turn1_shape != "off":
                grammar = tool_reg.generate_gbnf_grammar(
                    str(role), shape="call" if _turn1_shape == "call" else "legacy"
                )
                if grammar:
                    # V11-122: ORCHESTRATOR_GRAMMAR_LLGUIDANCE=1 (default off; LLAMA_LLGUIDANCE
                    # servers only) sends the GBNF as %llguidance Lark so llguidance samples it.
                    from src.backends.llg_grammar import route_grammar as _route_grammar

                    grammar, _grammar_format = _route_grammar(grammar)
                    llm_kwargs["grammar"] = grammar
                    state.grammar_enforced = True
                    state.turn1_grammar_shape = "call" if _turn1_shape == "call" else "legacy"
                    state.turn1_grammar_format = _grammar_format
        except Exception as _grammar_exc:
            # UFH14-LB3.3: a blanket pass here hid an UnboundLocalError for a day (LB3.2).
            # Fall back to unconstrained generation, but never silently.
            _note_turn1_grammar_error(state, _grammar_exc)

    if _get_features().context_arm_ab is True:
        from src.graph.context_arm_ab import settings as _context_arm_settings
        from src.graph.compaction import _estimate_context_tokens as _history_count_tokens
        from src.graph.compaction import _get_model_max_context as _effective_context_budget
        _arm, _budget, _, _ = _context_arm_settings()
        _budget = min(_budget, _effective_context_budget(ctx))
        if _history_count_tokens(ctx, prompt) > _budget:
            state.history_context_exhausted = True
            _trajectory_note_overflow(state)
            return "", "[context-exhausted] rendered prompt exceeds experiment budget", False, {"_context_budget_exhausted": True}

    # LLM call — stop at first code block close to prevent repetition loops.
    # REPL expects one action per turn; without this, the model can generate
    # FINAL("X") then repeat the same code block hundreds of tokens.
    # Early-stop streaming: abort generation the moment FINAL(...) or a
    # completed CALL(...) is detected.  For CALL, this lets the REPL
    # execute the tool and feed results back before the model continues.
    if deps.primitives is not None:
        deps.primitives._early_stop_check = repl_early_stop_predicate(
            _FINAL_STOP_RE, _CALL_STOP_RE
        )
    llm_started = asyncio.get_event_loop().time()
    if str(role) == str(Role.FRONTDOOR) and _frontdoor_trace_enabled():
        log.warning(
            "Frontdoor REPL turn start: task_id=%s turn=%d prompt_chars=%d n_tokens=%s tool_required=%s",
            state.task_id or "unknown",
            state.turns,
            len(prompt),
            llm_kwargs.get("n_tokens", "default"),
            state.tool_required,
        )
    _turn_call_meta: dict[str, Any] = {}
    try:
        llm_call_fn = deps.primitives.llm_call
        # TD-21.33a: capture this call's inference meta INSIDE the same thread the call
        # ran in (see `_call_llm_capturing_meta`) instead of reading ambient state back in
        # the parent after the `to_thread` hop.
        code, _turn_call_meta = await _call_llm_capturing_meta(
            llm_call_fn,
            deps.primitives,
            prompt,
            role=str(role),
            stop_sequences=["\n```\n"],
            skip_suffix=True,
            **llm_kwargs,
        )
    except ContextOverflowError as e:
        # The inference layer already did what it can without the graph
        # (bounded pool backoff, reroute to a larger-context role). Never retried
        # here and never swallowed — the turn fails with an explicit
        # context-overflow error. UFH14-B1: no forced session compaction here.
        # It compacted TaskState.context, which is never rendered into the turn
        # prompt, so it shrank nothing that overflowed while reporting "context
        # compacted; retry the turn" (and, with the LLM index, sent one more call
        # to the frontdoor server that had just overflowed). The next turn's
        # prompt drops the last output for this error; escalation to a
        # larger-context role is the error classifier's decision.
        log.warning(
            "Context overflow on turn %d (role=%s kind=%s n_prompt=%s n_ctx=%s)",
            state.turns, role, e.kind, e.n_prompt_tokens, e.n_ctx,
        )
        _trajectory_note_overflow(state)
        msg = f"LLM call failed: {e}"
        _record_session_turn(state, role=str(role), error=msg)
        return "", msg, False, {}
    except (InferenceError, ConnectionError, TimeoutError, OSError) as e:
        if str(role) == str(Role.FRONTDOOR) and _frontdoor_trace_enabled():
            elapsed_ms = (asyncio.get_event_loop().time() - llm_started) * 1000
            log.warning(
                "Frontdoor REPL turn failure: task_id=%s turn=%d elapsed_ms=%.1f error=%s",
                state.task_id or "unknown",
                state.turns,
                elapsed_ms,
                e,
            )
        _record_session_turn(state, role=str(role), error=f"LLM call failed: {e}")
        return "", f"LLM call failed: {e}", False, {}
    except Exception as e:
        if str(role) == str(Role.FRONTDOOR) and _frontdoor_trace_enabled():
            elapsed_ms = (asyncio.get_event_loop().time() - llm_started) * 1000
            log.warning(
                "Frontdoor REPL turn failure(unexpected): task_id=%s turn=%d elapsed_ms=%.1f error=%s",
                state.task_id or "unknown",
                state.turns,
                elapsed_ms,
                e,
            )
        _record_session_turn(state, role=str(role), error=f"LLM call failed (unexpected): {e}")
        return "", f"LLM call failed (unexpected): {e}", False, {}
    finally:
        if deps.primitives is not None:
            deps.primitives._early_stop_check = None

    # RTG-ASK-TELEMETRY (default off): log ask-point entropy for this REPL turn.
    from src.orchestration.ask_telemetry import ask_telemetry_enabled, emit_ask_entropy

    if ask_telemetry_enabled():
        emit_ask_entropy(
            progress_logger=deps.progress_logger,
            task_id=state.task_id,
            role=str(role),
            ask_point="repl_turn",
            primitives=deps.primitives,
            inference_meta=_turn_call_meta,
            turn=state.turns,
        )

    # UFH14-LB11.1: the fence stop sequence can cut a thinking role's raw /completion turn
    # inside an unclosed <think>. Count it always (before/after "Max nudges" measurement);
    # continue it once only behind ``repl_think_fence_continue`` (default off).
    if _ends_inside_unclosed_think(code):
        _bump_diag(state, "turn_ended_in_unclosed_think")
        _record_parse_event_safe("think_fence_cut", "graph.helpers", "unclosed_think", str(role))
        if _repl_think_fence_continue_enabled():
            try:
                _cont, _cont_meta = await _call_llm_capturing_meta(
                    deps.primitives.llm_call, deps.primitives,
                    prompt + code + _FENCE_STOP, role=str(role), stop_sequences=[],
                    skip_suffix=True, **llm_kwargs,
                )
                _joined = _trim_after_think_at_fence(code + _FENCE_STOP + (_cont or ""))
                _bump_diag(state, "think_fence_continued")
                if _ends_inside_unclosed_think(_joined):
                    _bump_diag(state, "think_fence_continue_still_unclosed")
                code = _joined
                _turn_call_meta = _cont_meta
            except Exception as _cont_exc:
                log.warning("think-fence continuation failed (%s: %s); keeping cut turn",
                            type(_cont_exc).__name__, _cont_exc)

    _primary_llm_output = code
    if state.grammar_enforced and state.turns == 1:
        try:  # UFH14-LB3.1: corpus for the turn-1 grammar replay; never affects the turn
            state.turn1_output_probe = turn1_output_probe(code)
        except Exception:
            log.debug("turn-1 output probe failed", exc_info=True)
    if _replay_rec is not None:   # HIL-16 / HIL-16b
        _replay_rec.record_turn(role=str(role), prompt=prompt, output=code, kwargs=llm_kwargs,
                                force_answer=force_answer, meta=_turn_call_meta)
    _primary_call_meta = dict(_turn_call_meta)
    _trajectory_note_call(state, role, prompt, _primary_call_meta, deps)
    _reasoning_retry_meta: dict[str, Any] | None = None
    _reasoning_retry_attempted = False
    _reasoning_retry_failed = False
    _reasoning_runaway_retry_enabled = bool(_get_features().reasoning_runaway_retry)
    _reasoning_runaway_retry_eligible: bool | None = None
    _reasoning_runaway_retry_attempted = False
    _reasoning_runaway_retry_failed = False
    _reasoning_runaway_thinking_off_supported = False

    if str(role) == str(Role.FRONTDOOR) and _frontdoor_trace_enabled():
        elapsed_ms = (asyncio.get_event_loop().time() - llm_started) * 1000
        log.warning(
            "Frontdoor REPL turn end: task_id=%s turn=%d elapsed_ms=%.1f raw_chars=%d infer_meta=%s",
            state.task_id or "unknown",
            state.turns,
            elapsed_ms,
            len(code),
            _turn_call_meta or "{}",
        )

    # Track aggregate completion tokens (Fast-RLM budget control)
    try:
        _meta = _turn_call_meta
        _completion_tokens = int(_meta.get("tokens", 0))
        _prompt_tokens = int(_meta.get("prompt_tokens", 0))
        if _completion_tokens > 0:
            state.aggregate_tokens += _completion_tokens
        # B5: Record tokens in session budget tracker if available
        if _get_features().session_token_budget:
            try:
                _stb = getattr(state, "_session_token_budget", None)
                if _stb is None:
                    from src.session_analytics import SessionTokenBudget
                    _stb = SessionTokenBudget.from_env()
                    state._session_token_budget = _stb  # type: ignore[attr-defined]
                _stb.record_tokens(prompt_tokens=_prompt_tokens, completion_tokens=_completion_tokens)
                _budget_status = _stb.check()
                if _budget_status.should_stop:
                    log.warning("B5 session token budget exhausted: %s", _budget_status.message)
            except Exception:
                log.debug("Session token budget check failed", exc_info=True)
    except Exception:
        log.debug("Token tracking failed", exc_info=True)

    # Save raw LLM output for FINAL() rescue before code extraction
    raw_llm_output = code
    # The trace is emitted once before REPL execution, after the final extraction/rescue branch.
    # The stored raw_output remains the original attempt (legacy payload meaning); post-retry
    # processing is represented only by scalar length/truncation/outcome fields.
    _bep_trace_emitted = False

    def _emit_bep_trace(
        post_extract_exec: bool | None = None,
        nudge_branch: str | None = None,
        *,
        action_source_eligible: bool = True,
    ) -> None:
        nonlocal _bep_trace_emitted
        if _bep_trace_emitted:
            return
        _processed_raw = raw_llm_output or ""
        _bep_turn_trace(
            state.turns, role, _primary_llm_output or "", prompt=prompt,
            repeat_count=getattr(state, "repl_noprogress_count", None),
            primary_meta=_primary_call_meta, retry_meta=_reasoning_retry_meta,
            retry_attempted=_reasoning_retry_attempted,
            retry_failed=_reasoning_retry_failed,
            requested_output_cap=llm_kwargs.get("n_tokens"),
            processed_output_chars=len(_processed_raw),
            processed_output_truncated=len(_processed_raw) > 4000,
            post_extract_executable_code=post_extract_exec,
            action_source_output=_processed_raw,
            action_source_eligible=action_source_eligible,
            nudge_branch=nudge_branch, task_id=getattr(state, "task_id", None),
            reasoning_runaway_retry_enabled=_reasoning_runaway_retry_enabled,
            reasoning_runaway_retry_eligible=_reasoning_runaway_retry_eligible,
            reasoning_runaway_retry_attempted=_reasoning_runaway_retry_attempted,
            reasoning_runaway_retry_failed=_reasoning_runaway_retry_failed,
            reasoning_runaway_thinking_off_supported=_reasoning_runaway_thinking_off_supported,
        )
        _bep_trace_emitted = True

    # Backend/infra denial masquerading as model output (INC-20260924-repl-
    # backend-error-masking): `llm_call` never raises for a placement/admission
    # timeout, a circuit-open breaker, or a dead backend connection -- it
    # returns the `[ERROR: ...]` sentinel as ordinary text (see
    # `_backend_infra_sentinel`). The model was never called, so this MUST end
    # the turn as an infrastructure failure here, before any of the "did the
    # model write code" heuristics below (comment-only nudge, prose rescue,
    # FINAL extraction) get a chance to read it as a turn the model produced.
    # No retry, no escalation to a different role: the denial is a fact about
    # a HOST resource (the CPU/GPU region another request holds), not a
    # capability gap a bigger model can out-think -- escalating just re-queues
    # the same 60s wait against the same held region (observed: escalation to
    # coder_escalation under GPU contention hit the identical wall). The
    # sentinel is returned verbatim as `error` (already `[ERROR: ...]`-prefixed)
    # so `_annotate_error` (`chat_pipeline/stages.py`) maps it to the correct
    # HTTP status (504 timeout, 503 unavailable, 429 admission, 502 backend)
    # instead of it being wrapped as `[FAILED: ...]` and read back as a generic
    # 500 -- see `_is_infra_failure` at each call site in `graph/nodes.py` /
    # `graph/langgraph/nodes.py`.
    _infra_sentinel = _backend_infra_sentinel(raw_llm_output)
    if _infra_sentinel is not None:
        _emit_bep_trace(action_source_eligible=False)
        log.warning(
            "REPL turn %d (role=%s) received an in-band backend/infra sentinel "
            "instead of model output -- ending as infra failure, no nudge: %s",
            state.turns, role, _infra_sentinel[:300],
        )
        _record_session_turn(state, role=str(role), error=_infra_sentinel)
        return "", _infra_sentinel, False, {"_infra_failure": True}

    # MF-RR-1: only retry an explicit native token-cap cutoff that emitted no
    # executable action/tool call. The thinking-off override is supported only
    # for a live RI-23 thinking role, whose request is routed through the
    # chat-completions template boundary. Other backends must not receive a
    # retry that claims to disable thinking when they cannot honor it.
    if (
        _reasoning_runaway_retry_enabled
        and _primary_call_meta.get("completion_reason") == "length"
    ):
        _reasoning_runaway_retry_eligible = not _has_executable_action_or_tool(
            _primary_llm_output, _primary_call_meta,
        )
        try:
            from src.chat_completions_roles import thinking_chat_lane_role

            _reasoning_runaway_thinking_off_supported = bool(
                thinking_chat_lane_role(str(role))
            )
        except Exception:
            _reasoning_runaway_thinking_off_supported = False

        if (
            _reasoning_runaway_retry_eligible
            and _reasoning_runaway_thinking_off_supported
            and not _reasoning_retry_attempted
        ):
            from src.chat_completions_roles import thinking_off

            _reasoning_runaway_retry_attempted = True
            _reasoning_retry_attempted = True
            _runaway_retry_prompt = prompt + (
                "\n\n[SYSTEM: The previous response reached its output-token limit "
                "before producing an executable action or tool call. Thinking is "
                "disabled for this retry. In one concise action, emit the next "
                "executable REPL action or FINAL(...). Do not explain or include "
                "reasoning prose.]"
            )
            try:
                with thinking_off():
                    _retry_output, _retry_meta = await _call_llm_capturing_meta(
                        deps.primitives.llm_call, deps.primitives,
                        _runaway_retry_prompt, role=str(role),
                        stop_sequences=["\n```\n"], skip_suffix=True, **llm_kwargs,
                    )
                _reasoning_retry_meta = dict(_retry_meta)
                _retry_error_reason = _retry_meta.get("completion_reason")
                _retry_error = _retry_meta.get("error")
                _retry_infra = _backend_infra_sentinel(_retry_output)
                _retry_failed = bool(
                    _retry_infra
                    or _retry_error
                    or _retry_error_reason in {
                        "exception", "error", "timeout", "read_timeout",
                        "read_timeout_partial", "request_error", "http_error",
                        "server_error",
                    }
                )
                if _retry_failed:
                    _reasoning_runaway_retry_failed = True
                    _reasoning_retry_failed = True
                    log.warning(
                        "MF-RR-1 retry failed on turn %d (role=%s, reason=%s); preserving primary output",
                        state.turns, role, _retry_error_reason or "backend_error",
                    )
                else:
                    code = _retry_output
                    raw_llm_output = _retry_output
                    _turn_call_meta = dict(_retry_meta)
            except Exception as e:
                _reasoning_retry_meta = {
                    "completion_reason": "exception",
                    "error": f"{type(e).__name__}: {e}",
                }
                _reasoning_runaway_retry_failed = True
                _reasoning_retry_failed = True
                log.warning(
                    "MF-RR-1 retry failed on turn %d (role=%s, %s); preserving primary output",
                    state.turns, role, type(e).__name__,
                )
            # The ordinary turn accounting above covers the primary call.
            # Attribute this retry from its own call-local native metadata;
            # absent counts remain unknown instead of being estimated as zero.
            _trajectory_note_call(state, role, _runaway_retry_prompt, _reasoning_retry_meta, deps)
            _retry_output_tokens = _reasoning_retry_meta.get("output_tokens_reported")
            if (
                isinstance(_retry_output_tokens, int)
                and not isinstance(_retry_output_tokens, bool)
                and _retry_output_tokens >= 0
            ):
                state.aggregate_tokens += _retry_output_tokens
                _retry_prompt_tokens = _reasoning_retry_meta.get("prompt_tokens")
                if (
                    _get_features().session_token_budget
                    and isinstance(_retry_prompt_tokens, int)
                    and not isinstance(_retry_prompt_tokens, bool)
                    and _retry_prompt_tokens >= 0
                ):
                    try:
                        _stb = getattr(state, "_session_token_budget", None)
                        if _stb is None:
                            from src.session_analytics import SessionTokenBudget

                            _stb = SessionTokenBudget.from_env()
                            state._session_token_budget = _stb  # type: ignore[attr-defined]
                        _stb.record_tokens(
                            prompt_tokens=_retry_prompt_tokens,
                            completion_tokens=_retry_output_tokens,
                        )
                        _budget_status = _stb.check()
                        if _budget_status.should_stop:
                            log.warning(
                                "B5 session token budget exhausted after MF-RR-1 retry: %s",
                                _budget_status.message,
                            )
                    except Exception:
                        log.debug("Session token budget retry accounting failed", exc_info=True)

    # Reasoning length alarm (short-m@k Action 9): if <think> exceeds
    # 1.5× band budget, retry once with a conciseness nudge.
    if _check_reasoning_length_alarm(raw_llm_output, getattr(state, "difficulty_band", ""), _completion_tokens):
        if not getattr(state, "_alarm_retried", False) and not _reasoning_retry_attempted:
            _reasoning_retry_attempted = True
            state._alarm_retried = True  # type: ignore[attr-defined]
            log.info(
                "Reasoning length alarm: completion_tokens=%d exceeds %.0f× budget for band=%s, retrying with conciseness nudge",
                _completion_tokens, _REASONING_LENGTH_ALARM_MULTIPLIER, state.difficulty_band,
            )
            _conciseness_nudge = (
                "\n\n[SYSTEM: Your reasoning was excessively long. "
                "Be concise — shorter reasoning chains are more accurate. "
                "Get to the answer directly.]"
            )
            _retry_prompt = prompt + _conciseness_nudge
            try:
                # TD-21.33a: same in-thread meta capture as the primary call above, so a
                # future reader of `_turn_call_meta` after the retry sees THIS retry's meta,
                # never the pre-retry call's (or nothing, or another request's).
                code, _turn_call_meta = await _call_llm_capturing_meta(
                    deps.primitives.llm_call, deps.primitives,
                    _retry_prompt, role=str(role), stop_sequences=["\n```\n"],
                    skip_suffix=True, **llm_kwargs,
                )
                _reasoning_retry_meta = dict(_turn_call_meta)
                raw_llm_output = code
            except Exception as e:
                _reasoning_retry_failed = True
                log.warning("Reasoning length alarm retry failed: %s", e)

    from src.graph.nodes import _verify_repl_candidate

    _verify_feedback = _verify_repl_candidate(state, raw_llm_output, code)
    if _verify_feedback:
        state.last_code = code
        return "", _verify_feedback, False, {}

    # BEP (J8): flag-gated batched-edit divergence. No-op (returns None → fall through)
    # when batch_edit_mode is off or the model emitted no ```patchset block.
    _batch_edit_result = await _maybe_batch_edit_turn(ctx, role, raw_llm_output)
    if _batch_edit_result is not None:
        _emit_bep_trace(nudge_branch="batch_edit_pre_extract")
        return _batch_edit_result

    # Extract and wrap code
    from src.prompt_builders import extract_code_from_response, auto_wrap_final

    # REPL loop-guard Fix A (flag-gated): close an unclosed ``` fence left by the FINAL/CALL
    # early-stop so the extractor can recover the block instead of returning nothing.
    if _repl_loop_guard_enabled():
        code = _repair_unclosed_code_fence(code)

    code = extract_code_from_response(code)
    code = auto_wrap_final(code)

    # Wave AZ-2: nothing executable survived and the turn burned its budget thinking
    # -> one thinking-off retry (flag-independent; MF-RR-1 may be off).
    if not _reasoning_retry_attempted and _think_truncation_retry_eligible(
        raw_llm_output, code, _turn_call_meta,
    ):
        _reasoning_retry_attempted = True
        _tt = await _think_truncation_retry(deps, state, role, prompt, llm_kwargs, raw_llm_output)
        if _tt is not None:
            raw_llm_output, _turn_call_meta = _tt
            code = raw_llm_output
            if _repl_loop_guard_enabled():
                code = _repair_unclosed_code_fence(code)
            code = extract_code_from_response(code)
            code = auto_wrap_final(code)

    # REPL loop-guard Fix B: count consecutive no-progress turns (no file write / no FINAL).
    loop_guard_enabled = _repl_loop_guard_enabled()
    progress_code = _loop_guard_classification_view(code) if loop_guard_enabled else code
    if os.environ.get("ORCHESTRATOR_LOOPGUARD_PROBE") == "1":  # prod-safe diagnostic
        log.warning("LOOPGUARD-PROBE t=%s enabled=%s env=%r count=%s fws=%s final=%s",
                    getattr(state, "turns", "?"), loop_guard_enabled,
                    os.environ.get("ORCHESTRATOR_REPL_LOOP_GUARD"),
                    state.repl_noprogress_count, "file_write_safe" in progress_code,
                    "FINAL(" in progress_code)
    if loop_guard_enabled:
        _made_progress = ("file_write_safe" in progress_code) or ("FINAL(" in progress_code)
        state.repl_noprogress_count = _loop_guard_noprogress(_made_progress, state.repl_noprogress_count)

    # Persist extracted code for incremental editing on error/escalation (offloaded — A2-15)
    state.last_code = code
    await run_blocking(deps, _persist_solution_file, state, code)

    _update_workspace_from_turn(state, role, raw_llm_output, None)

    # repl_plan_narration_nudge: a prose-only turn that merely narrates a plan must not end the
    # loop (rescue) or run as Python; continue-nudge it (counted by MAX_CONSECUTIVE_NUDGES).
    if (
        "FINAL(" not in code
        and _get_features().repl_plan_narration_nudge
        and _looks_like_plan_narration(raw_llm_output)
    ):
        log.info("Plan narration without code (turn %d), nudging model", state.turns)
        nudge = PLAN_NARRATION_NUDGE
        _emit_bep_trace(False, "plan_narration")
        _record_session_turn(state, role=str(role), code=code, nudge=nudge)
        return "", None, False, {"_nudge": nudge}

    # Prose answer rescue: model answered in prose (e.g. "The answer is D")
    # without producing FINAL() or code blocks.  Extract the answer from
    # the raw output and synthesize FINAL() to avoid an infinite REPL loop.
    if "FINAL(" not in code and _should_attempt_prose_rescue(raw_llm_output, code):
        prose_answer = _extract_prose_answer(raw_llm_output)
        if prose_answer is not None:
            log.info(
                "Prose answer rescue (turn %d): extracted %r from raw output",
                state.turns, prose_answer[:100],
            )
            code = f'FINAL("{prose_answer}")'

    # Comment-only and comment-ratio guards (unified — A2-07).
    _rescued_code, _comment_nudge, _bep_flag, _bep_kind = rescue_or_nudge_comments(
        code,
        state=state,
        is_comment_only_fn=_is_comment_only,
        extract_prose_fn=_extract_prose_answer,
        nudge_fn=_no_executable_code_nudge,
    )
    if _comment_nudge is not None:
        if _bep_kind is not None:
            _emit_bep_trace(_bep_flag, _bep_kind)
        _record_session_turn(state, role=str(role), code=code, nudge=_comment_nudge)
        return "", None, False, {"_nudge": _comment_nudge}
    if _rescued_code is not None:
        code = _rescued_code

    # Pre-REPL FINAL shortcut: if extracted code contains FINAL() mixed
    # with non-Python prose (common when code extraction pulls in markdown/
    # LaTeX), isolate just the FINAL line to avoid SyntaxError.
    if "FINAL(" in code:
        code_nontrivial = [
            ln for ln in code.split("\n")
            if ln.strip() and not ln.strip().startswith("#")
        ]
        final_lines = [ln for ln in code_nontrivial if "FINAL(" in ln]
        non_final_lines = [ln for ln in code_nontrivial if "FINAL(" not in ln]
        # If there are non-FINAL lines that look like prose (contain LaTeX
        # escapes, markdown bullets, or non-Python chars), discard them
        if final_lines and non_final_lines:
            suspect_count = sum(
                1 for ln in non_final_lines
                if ln.strip().startswith(("-", "*", ">"))
                or ln.strip().startswith("```")
                or "\\" in ln  # LaTeX escapes
                or any(c in ln for c in "λθπ≈∈∀∃")  # math Unicode
            )
            if suspect_count > 0 and suspect_count >= len(non_final_lines) * 0.5:
                log.info(
                    "Pre-REPL shortcut (turn %d): %d/%d non-FINAL lines look like prose, "
                    "isolating FINAL line",
                    state.turns, suspect_count, len(non_final_lines),
                )
                code = "\n".join(final_lines)

    # Capture exploration baseline for tool-call diffing in session log
    _tool_baseline = int(getattr(deps.repl, "_tool_invocations", 0))
    _exploration_calls_baseline = int(getattr(deps.repl, "_exploration_calls", 0))
    _exploration_baseline = 0
    try:
        if deps.repl is not None:
            elog = deps.repl.get_exploration_log()
            _exploration_baseline = len(elog.events)
    except Exception:
        pass
    _supersede_baseline = _prepare_supersede_baseline(deps)

    # Emit before execution so REPL timeout/exception paths retain the model turn.
    # Post-execution nudge branch is not observed yet and remains explicitly unknown.
    _emit_bep_trace(not _is_comment_only(code), None)

    # Write code to inference tap so the TUI shows what's being executed
    _tap_rid = None
    try:
        _getter = getattr(getattr(ctx.deps, "primitives", None), "get_request_id", None)
        _tap_rid = _getter() if callable(_getter) else None
    except Exception:
        _tap_rid = None
    _tap_write_repl_exec(code, state.turns, role=str(getattr(role, "value", role)),
                         request_id=_tap_rid if isinstance(_tap_rid, str) else None,
                         task_id=getattr(state, "task_id", None) or None)

    # REPL execution
    if getattr(_get_features(), "provisional_answer", False) is True:
        try:
            deps.repl._provisional_turn = int(getattr(state, "turns", 0) or 0)
        except Exception:
            pass
    timeout_terminal = False
    try:
        repl_execute = deps.repl.execute
        if _use_inline_calls_in_tests() or type(repl_execute).__module__.startswith("unittest.mock"):
            result = repl_execute(code)
            if asyncio.iscoroutine(result):
                result = await result
        else:
            result = await _execute_repl_with_timeout(deps.repl, code)
    except asyncio.TimeoutError:
        # Inline test doubles may implement their own asynchronous timeout.
        timeout_terminal = True
        from src.repl_environment.types import ExecutionResult

        mark_timed_out = getattr(deps.repl, "mark_timed_out", None)
        marked_error = mark_timed_out() if callable(mark_timed_out) else None
        error = (
            marked_error
            if isinstance(marked_error, str)
            else _typed_repl_timeout_error(deps.repl)
        )
        result = ExecutionResult(output="", is_final=False, error=error)

    timeout_terminal = (
        timeout_terminal or getattr(deps.repl, "timed_out", False) is True
    )
    if timeout_terminal:
        from src.repl_environment.types import ExecutionResult

        timeout_error = _typed_repl_timeout_error(deps.repl)
        result = ExecutionResult(output="", is_final=False, error=timeout_error)

    # Preserve the actual post-redaction execution result before rescue or guard
    # logic changes what the legacy session record and graph return contain.
    _verbatim_result = {}
    if _get_features().context_arm_ab is True:
        from src.repl_environment.redaction import redact_if_enabled
        _verbatim_result = {
            "verbatim_output": redact_if_enabled(result.output or ""),
            "verbatim_error": redact_if_enabled(result.error or ""),
        }

    # Track REPL execution count (Fast-RLM budget control)
    state.repl_executions += 1

    if (
        getattr(_get_features(), "provisional_answer", False) is True
        and hasattr(deps.repl, "get_provisional_answers")
    ):
        _repl_prov = deps.repl.get_provisional_answers()
        if isinstance(_repl_prov, list):
            state.provisional_answers = list(_repl_prov)

    # Write execution result to inference tap
    if _get_features().autopilot_lh_whole_trajectory_capture is True:
        # AP-LH-WHOLE-TRAJECTORY-CAPTURE: id + length header so concurrent tasks' results can be attributed.
        _tap_write_repl_result(result.output, result.error, result.is_final, state.turns,
                               task_id=getattr(state, "task_id", None) or None)
    else:
        _tap_write_repl_result(result.output, result.error, result.is_final, state.turns)

    # FINAL() rescue: if REPL execution failed but the model DID write
    # FINAL("answer") in its output, extract the answer directly.
    # This prevents escalation when code before FINAL() has errors.
    if not timeout_terminal and not result.is_final and result.error:
        final_rescue = _extract_final_from_raw(raw_llm_output)
        if final_rescue is not None:
            log.info("FINAL() rescue: extracted %r from raw output (REPL error: %s)",
                     final_rescue[:100], result.error[:80])
            from src.repl_environment.types import ExecutionResult

            result = ExecutionResult(
                output="",
                is_final=True,
                final_answer=final_rescue,
            )

    # harness_failure_ratio_guard: tally failing turns (read by decision_gates._should_escalate).
    if _get_features().harness_failure_ratio_guard:
        _note_turn_health(state, result)

    # repl_syntax_loop_breaker: 2nd consecutive SyntaxError gets a one-shot hint, the 3rd ends the task.
    if _get_features().repl_syntax_loop_breaker:
        _syntax_hint, _syntax_terminal = _guard_syntax_loop(state, result)
        if _syntax_terminal:
            _reason = "harness:syntax_loop"
            _failure = (
                f"[FAILED: {_reason} after {state.syntax_error_streak} consecutive SyntaxError turns: "
                f"{' '.join(str(result.error).split())[:200]}]"
            )
            log.warning("REPL turn %d: %s -- ending task as a harness failure", state.turns, _reason)
            _record_session_turn(state, role=str(role), code=code, error=_failure)
            return "", _failure, False, {"_infra_failure": True, "harness_failure_reason": _reason}
        if _syntax_hint:
            result.error = f"{result.error}\n{_syntax_hint}"

    # input() violation nudge: model wrote code using input() which is blocked.
    # The REPL error hint is too subtle — provide a concrete template so the
    # model knows exactly how to restructure for competitive programming tasks.
    if (
        not result.is_final
        and result.error
        and "input() is not available" in (result.error or "")
    ):
        nudge = (
            "STOP using input(). It is blocked in the REPL. For competitive programming:\n"
            '1. Put your ENTIRE solution in a triple-quoted string: solution = """\\nimport sys\\n'
            "input = sys.stdin.readline\\n...\\nprint(answer)\\n\"\"\"\n"
            '2. Test it: CALL("run_python_code", code=solution, stdin_data="<test input>")\n'
            "3. Submit it: FINAL(solution)\n"
            "Do NOT use bare input(). Wrap ALL code in a string variable."
        )
        _record_session_turn(
            state, role=str(role), code=code, error=result.error, nudge=nudge,
            trajectory_tool_calls=_trajectory_tool_calls(deps, _exploration_baseline),
            trajectory_log_events=_trajectory_log_events(deps, _exploration_baseline),
            trajectory_supersede_calls=_trajectory_supersede_calls(deps, _supersede_baseline),
            **_verbatim_result,
        )
        return "", None, False, {"_nudge": nudge}

    # No-output guard: code ran successfully but produced no output, no error,
    # and no FINAL().  Typical case: model generated a class/function definition
    # that runs silently.  Without feedback the model repeats indefinitely.
    if not result.is_final and not result.error and not result.output:
        tool_invocations = int(getattr(deps.repl, "_tool_invocations", 0))
        exploration_calls = int(getattr(deps.repl, "_exploration_calls", 0))
        tool_calls_observed = max(
            0, tool_invocations - _tool_baseline,
            exploration_calls - _exploration_calls_baseline,
        )
        log.info("Silent execution detected (turn %d), nudging model", state.turns)
        if tool_calls_observed > 0:
            nudge = (
                f"Your code called {tool_calls_observed} tool/helper function(s) and "
                "saved or discarded the returned data without printing it. "
                "Call print(...) to inspect the returned data before calling FINAL(...) "
                "with the answer."
            )
            if preview := _latest_silent_tool_preview(deps, _tool_baseline):
                nudge += f"\n\nLatest returned tool output (preview):\n{preview}"
        else:
            nudge = (
                "Your code ran but produced no output and did not call FINAL(). "
                "You must call FINAL with the actual computed value — e.g. FINAL(\"B\") or FINAL(42). "
                "If the task asks for code, call FINAL with the complete program text as a string."
            )
        _record_session_turn(
            state, role=str(role), code=code, nudge=nudge,
            tool_calls=_get_exploration_tool_calls(deps, _exploration_baseline),
            trajectory_log_events=_trajectory_log_events(deps, _exploration_baseline),
            trajectory_supersede_calls=_trajectory_supersede_calls(deps, _supersede_baseline),
            **_verbatim_result,
        )
        return "", None, False, {"_nudge": nudge}

    # Tool-required guard: reject a first FINAL with zero tool calls (one-shot).
    if (
        result.is_final
        and not timeout_terminal
        and state.tool_required
        and deps.repl is not None
        and int(getattr(deps.repl, "_tool_invocations", 0) or 0) == 0
        and not getattr(state, "tool_required_nudge_sent", False)
        and state.turns < state.max_turns
    ):
        state.tool_required_nudge_sent = True
        log.info("tool_required FINAL with 0 tool calls rejected (turn %d)", state.turns)
        nudge = (
            "This task requires a tool call before FINAL(...). Call "
            f"{_tool_call_directive(state.tool_hint)} first, inspect the result, "
            "then call FINAL(...) with the answer."
        )
        _record_session_turn(
            state, role=str(role), code=code, nudge=nudge,
            tool_calls=_get_exploration_tool_calls(deps, _exploration_baseline),
            trajectory_log_events=_trajectory_log_events(deps, _exploration_baseline),
            trajectory_supersede_calls=_trajectory_supersede_calls(deps, _supersede_baseline),
            **_verbatim_result,
        )
        return "", None, False, {"_nudge": nudge}

    # Status-message guard (module-level frozensets in graph/turn/guards.py — A2-07).
    if result.is_final and hasattr(result, "final_answer") and result.final_answer:
        if is_status_only_final(
            result.final_answer, edit_finish_sanctioned=_edit_finish_sanctioned
        ):
            log.info("Status-message FINAL rejected (turn %d): %r", state.turns, result.final_answer)
            nudge = (
                f'FINAL("{result.final_answer}") is a status message, not an answer. '
                "FINAL must contain the actual answer or complete program text. "
                "If the task asks for code, call FINAL(your_code_as_string)."
            )
            _record_session_turn(
                state, role=str(role), code=code, nudge=nudge,
                trajectory_tool_calls=_trajectory_tool_calls(deps, _exploration_baseline),
                trajectory_log_events=_trajectory_log_events(deps, _exploration_baseline),
                trajectory_supersede_calls=_trajectory_supersede_calls(deps, _supersede_baseline),
                **_verbatim_result,
            )
            return "", None, False, {"_nudge": nudge}

    artifacts = (
        {}
        if timeout_terminal
        else (dict(deps.repl.artifacts) if hasattr(deps.repl, "artifacts") else {})
    )
    # Prefer final_answer when is_final=True (FINAL() captures the answer
    # in final_answer, not in output)
    output = result.output
    if result.is_final and hasattr(result, "final_answer") and result.final_answer:
        output = result.final_answer
    log.debug(
        "_execute_turn: output=%r, error=%r, is_final=%s, code=%r",
        output[:200] if output else "",
        result.error[:200] if result.error else None,
        result.is_final,
        code[:200] if code else "",
    )
    _record_session_turn(
        state,
        role=str(role),
        code=code,
        output=output,
        error=result.error if result.error else None,
        is_final=result.is_final,
        tool_calls=_get_exploration_tool_calls(deps, _exploration_baseline),
        trajectory_log_events=_trajectory_log_events(deps, _exploration_baseline),
        trajectory_supersede_calls=_trajectory_supersede_calls(deps, _supersede_baseline),
        **_verbatim_result,
    )
    if result.error and not result.is_final:
        state.total_repl_failures += 1  # regeneration budget (decision_gates._regeneration_cap_reached)
    from src.repl_environment.recall_telemetry import (
        maybe_emit_turn_recall_attribution,
        recall_telemetry_enabled,
    )

    if recall_telemetry_enabled():
        try:
            maybe_emit_turn_recall_attribution(
                repl=deps.repl,
                answer_text=output or "",
                role=str(role),
                artifacts=artifacts,
                is_final=bool(result.is_final),
                task_id=getattr(state, "task_id", None) or None,
                turn=int(getattr(state, "turns", 0) or 0),
                role_history=getattr(state, "role_history", None),
            )
        except Exception:
            log.debug("recall answer attribution failed", exc_info=True)
    if _get_features().per_turn_self_check_noul:
        from src.typed_decisions.self_check import (
            SelfCheckInput,
            run_turn_self_check_async,
        )

        sc = await run_turn_self_check_async(
            SelfCheckInput(
                prompt=state.prompt,
                response_text=output or "",
                role=str(role),
                turn=int(state.turns),
                mode="repl_turn",
                finish_reason="stop" if result.is_final else None,
                error=result.error if result.error else None,
            ),
            checker=getattr(deps, "self_check_checker", None),
        )
        if sc is not None:
            turns_log = state.artifacts.setdefault("_self_check_turns", [])
            if isinstance(turns_log, list):
                turns_log.append(sc.to_dict())
    return output, result.error if result.error else None, result.is_final, artifacts


MAX_CONSECUTIVE_NUDGES = 3
"""After this many nudges without progress, promote to a real error."""


def _repeated_nudge_failure(role: Any, nudge: Any) -> str:
    """Format a terminal failure after repeated corrective nudges."""
    detail = " ".join(str(nudge or "").split())
    if len(detail) > 300:
        detail = detail[:297] + "..."
    return f"[FAILED: repeated no-progress nudges at {role}: {detail}]"


def _detect_role_cycle(role_history: list[str]) -> bool:
    """Compatibility wrapper for extracted role-cycle detection."""
    return _detect_role_cycle_impl(role_history)


# ── FINAL() schema validation (Fast-RLM pattern) ─────────────────────────


def _render_schema_preamble(schema: dict) -> str:
    """Initial-prompt preamble shown to the agent when output_schema is set."""
    import json as _json
    return (
        "Your FINAL(...) call must pass a JSON-encoded string whose decoded value matches "
        "this JSON Schema:\n```json\n"
        + _json.dumps(schema, indent=2)
        + "\n```\nExample: FINAL(json.dumps(result_dict))"
    )


def _validate_final_answer(answer: str, schema: dict) -> tuple[bool, str | None, Any]:
    """Parse ``answer`` as JSON and validate against a JSON-Schema ``schema``.

    Accepts any JSON-Schema dict, including the output of
    ``pydantic.BaseModel.model_json_schema()`` and hand-written schemas.
    Returns (ok, error_message_or_None, parsed_value).
    """
    import json as _json
    try:
        parsed = _json.loads(answer)
    except (_json.JSONDecodeError, TypeError) as e:
        return False, f"FINAL value is not valid JSON: {e}", None
    try:
        import jsonschema  # type: ignore[import-untyped]
        jsonschema.validate(parsed, schema)
    except Exception as e:
        # jsonschema.ValidationError.message is the concise reason; .json_path
        # locates the offending field. Fall back to str(e) for other errors.
        path = getattr(e, "json_path", "") or ""
        msg = getattr(e, "message", "") or str(e)
        err = f"{msg} (at {path})" if path else msg
        return False, err, parsed
    return True, None, parsed


def _format_validation_failure_message(
    schema: dict, err: str, rejected: str, max_rejected_chars: int = 500
) -> str:
    """Retry-with-error message injected into the next-turn context."""
    import json as _json
    rejected_trunc = rejected[:max_rejected_chars]
    if len(rejected) > max_rejected_chars:
        rejected_trunc += f"...[truncated {len(rejected) - max_rejected_chars} chars]"
    return (
        "FINAL value failed schema validation.\n"
        f"Required JSON Schema:\n```json\n{_json.dumps(schema, indent=2)}\n```\n"
        f"Validation error: {err}\n"
        f"Rejected value: {rejected_trunc}\n"
        "Fix the value and call FINAL again. State is preserved."
    )


def _should_skip_last_output_rescue_at_max_turns(state: Any) -> bool:
    """When UFH14-B1e is ON and provisional answers exist, defer max-turns rescue
    to repl_executor so schema-validated provisional selection runs instead."""
    from src.features import features as _get_features

    return bool(
        getattr(_get_features(), "provisional_answer", False) is True
        and getattr(state, "provisional_answers", None)
    )


def select_provisional_answer(
    provisional_answers: list[Any] | tuple[Any, ...],
    output_schema: Any = None,
) -> dict[str, Any]:
    """Select the last valid provisional answer ("JSON-first and last-complete").

    Iterates ``reversed(provisional_answers)``:
    - When ``output_schema`` is given (JSON Schema dict or Pydantic model class),
      validates each candidate as JSON + against the schema using
      ``_validate_final_answer`` and returns the canonical JSON string of the
      last matching entry.
    - When ``output_schema`` is None, returns the last non-empty candidate.
    - If no entry validates (or list is empty), returns ``answer=None`` and
      ``provisional_rescued=False`` (fail-closed).
    """
    import json as _json
    from collections.abc import Mapping

    entries = list(provisional_answers or ())
    total = len(entries)
    if total == 0:
        return {
            "answer": None,
            "selected_record": None,
            "provisional_count": 0,
            "provisional_rejected_count": 0,
            "provisional_rescued": False,
        }

    schema: dict[str, Any] | None = None
    if output_schema is not None:
        if hasattr(output_schema, "model_json_schema") and callable(output_schema.model_json_schema):
            schema = output_schema.model_json_schema()
        elif isinstance(output_schema, Mapping):
            schema = dict(output_schema)
        else:
            return {
                "answer": None,
                "selected_record": None,
                "provisional_count": total,
                "provisional_rejected_count": total,
                "provisional_rescued": False,
            }

    rejected = 0
    for entry in reversed(entries):
        is_record = (
            isinstance(entry, Mapping)
            and {"turn", "seq", "raw", "is_json"} <= entry.keys()
        )
        candidate = entry["raw"] if is_record else entry

        if hasattr(candidate, "model_dump") and callable(candidate.model_dump):
            try:
                candidate = candidate.model_dump(mode="json")
            except Exception:
                rejected += 1
                continue

        if schema is None:
            if candidate is None:
                rejected += 1
                continue
            if isinstance(candidate, str):
                if not candidate.strip() or candidate.strip() == "null":
                    rejected += 1
                    continue
                return {
                    "answer": candidate,
                    "selected_record": dict(entry) if is_record else None,
                    "provisional_count": total,
                    "provisional_rejected_count": rejected,
                    "provisional_rescued": True,
                }
            try:
                serialized = _json.dumps(candidate, allow_nan=False)
            except (TypeError, ValueError):
                serialized = str(candidate)
            if not serialized.strip() or serialized.strip() == "null":
                rejected += 1
                continue
            return {
                "answer": serialized,
                "selected_record": dict(entry) if is_record else None,
                "provisional_count": total,
                "provisional_rejected_count": rejected,
                "provisional_rescued": True,
            }

        if isinstance(candidate, str):
            candidate_str = candidate
        else:
            try:
                candidate_str = _json.dumps(candidate, allow_nan=False)
            except (TypeError, ValueError):
                rejected += 1
                continue

        ok, _err, parsed = _validate_final_answer(candidate_str, schema)
        if ok:
            return {
                "answer": _json.dumps(parsed),
                "selected_record": dict(entry) if is_record else None,
                "provisional_count": total,
                "provisional_rejected_count": rejected,
                "provisional_rescued": True,
            }
        rejected += 1

    return {
        "answer": None,
        "selected_record": None,
        "provisional_count": total,
        "provisional_rejected_count": rejected,
        "provisional_rescued": False,
    }


#: UFH14-LB3.1: characters of the raw turn-1 output kept next to ``grammar_enforced``.
TURN1_PROBE_HEAD_CHARS = 400


def turn1_output_probe(text: Any) -> dict[str, Any]:
    """Hash + head of a raw turn-1 output (the replay corpus the grammar A/B needs).

    ``sha256`` is over the full UTF-8 text; ``head`` is the first
    ``TURN1_PROBE_HEAD_CHARS`` characters, so a replay can classify the shape
    (tool-call / final-call / code-line) without the whole reply being retained.
    """
    t = text if isinstance(text, str) else ("" if text is None else str(text))
    return {
        "sha256": hashlib.sha256(t.encode("utf-8", "replace")).hexdigest(),
        "chars": len(t),
        "head": t[:TURN1_PROBE_HEAD_CHARS],
        "truncated": len(t) > TURN1_PROBE_HEAD_CHARS,
    }


# ---------------------------------------------------------------------------
# UFH-FREEHAND-METER-AND-TIMEOUT-1
#
# (1) Compact per-turn resource meter, (2) clamped model-requested shell
# timeouts, (3) explicit preservation of prescriptive scaffolding for local
# lower-tier Qwen roles.  Both behaviours are gated by default-False flags;
# with the flags OFF every helper returns its input / the fixed default
# unchanged (byte-identical).  Neither helper ever removes prompt text: the
# meter is only *appended* after the existing prompt, so local-role
# scaffolding and the cached prefix are untouched.
# ---------------------------------------------------------------------------

#: Lower bound for any model-requested shell timeout (seconds).
FREEHAND_SHELL_TIMEOUT_MIN_S = 5.0
#: The legacy fixed shell timeout returned whenever the clamp flag is OFF.
FREEHAND_SHELL_TIMEOUT_DEFAULT_S = 30.0
#: ``state.artifacts`` key the meter dict is attached under.
FREEHAND_METER_ARTIFACT_KEY = "freehand_turn_meter"

_LOCAL_QWEN_RE = re.compile(r"qwen", re.IGNORECASE)


def _freehand_flag(name: str, enabled: bool | None) -> bool:
    if enabled is not None:
        return bool(enabled)
    try:
        from src.features import features as _get_features

        return bool(getattr(_get_features(), name, False))
    except Exception:
        return False


def _finite_float(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


def clamp_shell_timeout(
    requested_s: Any,
    *,
    policy_max_s: float,
    default_s: float = FREEHAND_SHELL_TIMEOUT_DEFAULT_S,
    enabled: bool | None = None,
) -> float:
    """Resolve the shell timeout for a model-issued command.

    Flag OFF: returns ``default_s`` unchanged (legacy fixed timeout).
    Flag ON: a finite numeric ``requested_s`` is clamped into
    ``[FREEHAND_SHELL_TIMEOUT_MIN_S, policy_max_s]``; a missing/invalid
    request falls back to ``default_s`` clamped into the same band.
    """
    if not _freehand_flag("freehand_clamped_shell_timeout", enabled):
        return default_s
    lo = FREEHAND_SHELL_TIMEOUT_MIN_S
    hi = _finite_float(policy_max_s)
    hi = lo if hi is None or hi < lo else hi
    req = _finite_float(requested_s)
    if req is None:
        req = _finite_float(default_s)
        if req is None:
            req = FREEHAND_SHELL_TIMEOUT_DEFAULT_S
    return min(max(req, lo), hi)


def _ratio_pct(num: Any, den: Any) -> int | None:
    n, d = _finite_float(num), _finite_float(den)
    if n is None or d is None or d <= 0:
        return None
    return int(round(100.0 * min(max(n / d, 0.0), 1.0)))


def compute_turn_resource_meter(
    *,
    context_tokens: Any = None,
    context_window: Any = None,
    cached_prefix_tokens: Any = None,
    prompt_tokens: Any = None,
    started_at: Any = None,
    now: Any = None,
    token_budget: Any = None,
    tokens_used: Any = None,
) -> dict[str, Any]:
    """Pure computation of the per-turn resource meter (unknown fields → None)."""
    elapsed = None
    s, n = _finite_float(started_at), _finite_float(now)
    if s is not None and n is not None:
        elapsed = round(max(n - s, 0.0), 1)
    remaining = None
    b = _finite_float(token_budget)
    if b is not None:
        u = _finite_float(tokens_used) or 0.0
        remaining = int(max(b - u, 0.0))
    return {
        "context_pct": _ratio_pct(context_tokens, context_window),
        "cached_prefix_pct": _ratio_pct(cached_prefix_tokens, prompt_tokens),
        "elapsed_s": elapsed,
        "remaining_tokens": remaining,
    }


def format_turn_resource_meter(meter: dict[str, Any]) -> str:
    """Render the meter as one compact line, e.g. ``[meter ctx=42% cache=80% t=12.3s left=1200tok]``."""

    def _v(key: str, suffix: str) -> str:
        val = meter.get(key)
        return "?" if val is None else f"{val}{suffix}"

    return (
        f"[meter ctx={_v('context_pct', '%')} cache={_v('cached_prefix_pct', '%')} "
        f"t={_v('elapsed_s', 's')} left={_v('remaining_tokens', 'tok')}]"
    )


def preserves_prescriptive_scaffolding(role: Any = None, model_name: Any = None) -> bool:
    """True for local lower-tier (Qwen) roles whose prescriptive scaffolding must stay.

    FreeHand-style minimal prompting reverses on lower-tier local models, so
    these roles keep their full prescriptive prompt.  The freehand helpers in
    this module never strip text for *any* role; this predicate exists so
    callers / future policy can check it explicitly.
    """
    for v in (model_name, role):
        if v is None:
            continue
        text = str(getattr(v, "value", v))
        if _LOCAL_QWEN_RE.search(text):
            return True
    return False


def attach_turn_resource_meter(
    state: Any,
    prompt: str,
    *,
    enabled: bool | None = None,
    **meter_inputs: Any,
) -> str:
    """Attach the per-turn meter to ``state`` and append its line to ``prompt``.

    Flag OFF: returns ``prompt`` (same object) and leaves ``state`` untouched.
    Flag ON: stores the meter dict under ``state.artifacts[FREEHAND_METER_ARTIFACT_KEY]``
    and returns ``prompt`` + ``"\\n"`` + meter line.  The original prompt is
    always an exact prefix of the result (no scaffolding removed, cached
    prefix intact).  Never raises.
    """
    if not _freehand_flag("freehand_turn_resource_meter", enabled):
        return prompt
    try:
        meter = compute_turn_resource_meter(**meter_inputs)
        line = format_turn_resource_meter(meter)
    except Exception:
        return prompt
    try:
        artifacts = getattr(state, "artifacts", None)
        if isinstance(artifacts, dict):
            artifacts[FREEHAND_METER_ARTIFACT_KEY] = dict(meter, line=line)
    except Exception:
        pass
    sep = "" if (not prompt or prompt.endswith("\n")) else "\n"
    return f"{prompt}{sep}{line}"
