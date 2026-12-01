"""Default-off TOC-MP context-history experiment; no production prompt changes."""
from __future__ import annotations

import asyncio
import hashlib
import math
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from src.graph.toc_openclaw_prompts import (
    SUMMARIZATION_PROMPT, SUMMARIZATION_SYSTEM_PROMPT, UPDATE_SUMMARIZATION_PROMPT,
)
from src.graph.context_fold_digest import (
    COMPRESSOR_ROLE_ENV, DIGEST_ARMS, catalog as _digest_catalog, compressor_prompt, parse_compressor,
    render as _digest_render,
)
from src.security.control_tokens import neutralise_control_tokens

ARMS = frozenset({
    'summary_only',
    'summary_pointer',
    'pointer_only',
    'prune_pointer',
    'full_history',
    'persistence_floor',
    'prose_only_frozen_append',
})
# TOC-CMP-4 v2 (2026-11-21): persistence floor = the common raw tail only; no summary, no pointer, no older history.
FLOOR_NOTICE = 'Earlier turns of this task are not shown. You are continuing the same task.'
# TOC-CMP-ARM-PROSE-FROZEN: prose_only_frozen_append is now implemented and registered in ARMS.
UNIMPLEMENTED_ARMS: frozenset[str] = frozenset()
CONTINUATION = ('Earlier turns of this task are not shown. You are continuing the same task: '
                'retrieve exact lines from the full log with peek() or grep() as you need them.')

# TOC-CMP-4 v2 §11.1 control 3 & §11.2 constants for prose_only_frozen_append.
PROSE_SEGMENT_CHARS = 4096
IRC_TARGET_RATIO = 0.10
IRC_TOLERANCE_LOW = 0.097
IRC_TOLERANCE_HIGH = 0.103
IRC_MAX_ROUNDS = 4
IRC_TEMPERATURE = 0.3
IRC_TARGET_RATIO_ENV = 'ORCHESTRATOR_CONTEXT_IRC_TARGET_RATIO'

# Exact TOC-CMP-NONPROSE-TALLY retrieval/prose tool set:
# mirrors trajectory_artifact.RETRIEVAL_TOOLS plus document/web/reasoning retrieval tools.
# Execution tools (shell, file mutation, SQL, test, python execution) and zero-call turns
# (untallied REPL print output) classify as non-prose and stay verbatim.
PROSE_RETRIEVAL_TOOLS = frozenset({
    'peek', 'grep', 'list_dir', 'file_info', 'read_file', 'file_read',
    'web_fetch', 'web_search', 'fetch_docs', 'batch_web_search', 'search_and_verify',
    'recall', 'llm_call', 'llm_batch', 'summarize_chunks', 'ocr_document',
    'ms_search', 'ms_expand', 'archive_search', 'chunk_context',
})
_CALL_DISPATCH_RE = re.compile(r'\b(?:CALL|TOOL|SCRIPT)\s*\(\s*[\'"]([A-Za-z_][A-Za-z0-9_.-]*)[\'"]')
_DIRECT_CALL_RE = re.compile(r'(?<![.\w])([A-Za-z_][A-Za-z0-9_]*)\s*\(')
_PYTHON_NON_TOOL_CALLS = frozenset({
    'print', 'len', 'str', 'int', 'float', 'bool', 'range', 'list', 'dict', 'set', 'tuple',
    'frozenset', 'repr', 'sorted', 'reversed', 'enumerate', 'zip', 'map', 'filter', 'sum',
    'min', 'max', 'abs', 'round', 'any', 'all', 'isinstance', 'issubclass', 'type', 'getattr',
    'setattr', 'hasattr', 'format', 'ord', 'chr', 'hex', 'bin', 'oct', 'pow', 'divmod', 'open',
    'FINAL', 'FINAL_VAR', 'CALL', 'TOOL', 'SCRIPT',
})


def settings() -> tuple[str, int, float, set[int]]:
    from src.features import features
    flags = features()
    if not flags.context_arm_ab:
        return '', 16384, .5, set()
    if not flags.session_log_verbatim:
        raise ValueError('context_arm_ab requires session_log_verbatim')
    if not (flags.session_log and flags.output_spill_to_file and flags.trajectory_artifact
            and os.environ.get('ORCHESTRATOR_TRAJECTORY_ARTIFACT_DIR', '').strip()):
        raise ValueError('context arms require session log, spill, trajectory and trajectory directory')
    conflicts = [name for name in ('session_compaction', 'session_compaction_llm_index',
                 'two_level_condensation', 'session_scratchpad', 'tool_result_clearing')
                 if getattr(flags, name)]
    conflicts.extend(name for name in ('ORCHESTRATOR_REPL_SPILL_ERROR_PRESERVE',
                     'ORCHESTRATOR_REPL_LOOP_GUARD') if os.environ.get(name) == '1')
    if conflicts:
        raise ValueError(f'context arm confounders must be off: {conflicts}')
    arm = os.environ.get('ORCHESTRATOR_CONTEXT_ARM', '')
    if arm in UNIMPLEMENTED_ARMS:
        raise ValueError(f'context arm {arm!r} is scheduled by the TOC-CMP-4 v2 runner but not implemented yet')
    if arm in DIGEST_ARMS:
        if not flags.context_fold_digest:
            raise ValueError(f'context arm {arm!r} requires context_fold_digest')
        if arm == 'digest_unfold_compressor' and not os.environ.get(COMPRESSOR_ROLE_ENV, '').strip():
            raise ValueError(f'digest_unfold_compressor requires {COMPRESSOR_ROLE_ENV} (the second role)')
    elif arm not in ARMS:
        raise ValueError(f'invalid context arm {arm!r}')
    budget = int(os.environ.get('ORCHESTRATOR_CONTEXT_BUDGET_TOKENS', '16384'))
    fraction = float(os.environ.get('ORCHESTRATOR_CONTEXT_TRIGGER_FRACTION', '.5'))
    if budget <= 0 or not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError('invalid context budget or trigger fraction')
    raw = os.environ.get('ORCHESTRATOR_CONTEXT_FORCE_TURNS', '')
    turns = {int(t.strip()) for t in raw.split(',') if t.strip()}
    trial = int(os.environ.get('ORCHESTRATOR_CONTEXT_TRIAL_INDEX', '0'))
    if trial < 0:
        raise ValueError('trial index must be nonnegative')
    if any(t < 1 for t in turns):
        raise ValueError('forced boundary turns must be positive')
    return arm, budget, fraction, turns


def start_task(state: Any) -> None:
    from src.features import features
    if features().context_arm_ab is True and not state.history_task_start_s:
        state.history_task_start_s = time.monotonic()


def record_turn(
    state: Any,
    *,
    role: str,
    code: str,
    output: str,
    error: str | None,
    tool_calls: Sequence[str] | Mapping[str, int] | None = None,
) -> None:
    """Persist the full turn and both character and UTF-8 byte offsets."""
    from src.features import features
    if not features().session_log_verbatim:
        return
    if not state.session_log_path:
        raise ValueError('verbatim history requires a session log path')
    started = time.monotonic()
    path = Path(state.session_log_path).with_name('session.verbatim.md')
    if state.history_log_path and state.history_log_path != str(path):
        raise ValueError('verbatim log path changed')
    prefix = f'\n[Turn {state.turns} role={role}]\nCode:\n{code}\nOutput:\n'
    suffix = f'\nError:\n{error or ""}\n'
    text = prefix + output + suffix
    existing = path.read_bytes().decode('utf-8') if path.exists() else ''
    turn_char_start = len(existing)
    turn_byte_start = len(existing.encode('utf-8'))
    start = turn_char_start + len(prefix)
    byte_start = turn_byte_start + len(prefix.encode('utf-8'))
    text_bytes = len(text.encode('utf-8'))
    with path.open('a', encoding='utf-8', newline='') as stream:
        stream.write(text)
    state.history_log_path = str(path)
    state.history_log_chars = turn_char_start + len(text)
    entry: dict[str, Any] = {
        'turn': state.turns,
        'role': str(role),
        'code': code,
        'output': output,
        'error': error or '',
        'output_char_offset': start,
        'output_byte_offset': byte_start,
        'output_byte_length': len(output.encode('utf-8')),
        'turn_char_start': turn_char_start,
        'turn_char_end': turn_char_start + len(text),
        'turn_byte_start': turn_byte_start,
        'turn_byte_end': turn_byte_start + text_bytes,
    }
    if tool_calls is not None:
        entry['tool_calls'] = (
            dict(tool_calls) if isinstance(tool_calls, Mapping) else list(tool_calls)
        )
    state.history_turns.append(entry)
    state.history_log_write_wall_s += time.monotonic() - started


def _turn_text(turn: dict, *, output: str | None = None) -> str:
    text = turn['output'] if output is None else output
    return f"[Turn {turn['turn']} role={turn['role']}]\nCode:\n{turn['code']}\nOutput:\n{text}\nError:\n{turn['error']}\n"


def _pointer(state: Any, offset: int = 0, n: int | None = None) -> str:
    if n is None:
        n = max(0, state.history_log_chars - offset)
    return f'peek({n}, file_path="{state.history_log_path}", offset={offset})'


def _extract_code_tool_calls(code: str) -> list[str]:
    """Extract tool call names from REPL code (CALL/TOOL/SCRIPT plus direct REPL tool calls)."""
    if not code:
        return []
    calls: list[str] = []
    for m in _CALL_DISPATCH_RE.finditer(code):
        calls.append(m.group(1))
    for m in _DIRECT_CALL_RE.finditer(code):
        name = m.group(1)
        if name not in _PYTHON_NON_TOOL_CALLS:
            calls.append(name)
    return calls


def classify_turn_prose_nonprose(turn: Mapping[str, Any]) -> dict[str, Any]:
    """Classify a turn as ``prose`` or ``non_prose`` by the TOC-CMP-NONPROSE-TALLY rule.

    Mirrors ``scripts/analysis/toc_nonprose_tally.py``:
    - execution calls only -> ``non_prose`` (file / shell / SQL / test output)
    - retrieval calls only -> ``prose`` (retrieved documents / web / reasoning)
    - mixed -> apportioned by call count (``prose`` iff ``prose_share > 0.5``; ties keep verbatim)
    - zero recorded calls -> ``non_prose`` (``untallied`` REPL print output)
    """
    raw_calls = turn.get('tool_calls')
    if isinstance(raw_calls, Mapping):
        rt = max(0, int(raw_calls.get('retrieval', 0) or 0))
        ex = max(0, int(raw_calls.get('execution', 0) or 0))
    else:
        if raw_calls is None:
            names = _extract_code_tool_calls(str(turn.get('code') or ''))
        else:
            names = [str(c) for c in raw_calls if c]
        rt = sum(1 for c in names if c in PROSE_RETRIEVAL_TOOLS)
        ex = len(names) - rt
    total = ex + rt
    if total == 0:
        return {
            'kind': 'non_prose',
            'retrieval_calls': 0,
            'execution_calls': 0,
            'untallied': True,
            'prose_share': 0.0,
            'nonprose_share': 1.0,
        }
    prose_share = rt / total
    nonprose_share = ex / total
    return {
        'kind': 'prose' if prose_share > 0.5 else 'non_prose',
        'retrieval_calls': rt,
        'execution_calls': ex,
        'untallied': False,
        'prose_share': prose_share,
        'nonprose_share': nonprose_share,
    }


def _irc_config(
    target_ratio: float | None = None,
    tol_low: float | None = None,
    tol_high: float | None = None,
) -> tuple[float, float, float]:
    if target_ratio is None:
        raw = os.environ.get(IRC_TARGET_RATIO_ENV, '').strip()
        target_ratio = float(raw) if raw else IRC_TARGET_RATIO
    if not math.isfinite(target_ratio) or not (0.0 < target_ratio < 1.0):
        raise ValueError(f'invalid IRC target ratio: {target_ratio!r}')
    if tol_low is None or tol_high is None:
        if math.isclose(target_ratio, IRC_TARGET_RATIO, rel_tol=0.0, abs_tol=1e-9):
            low, high = IRC_TOLERANCE_LOW, IRC_TOLERANCE_HIGH
        else:
            band = 0.003 * (target_ratio / IRC_TARGET_RATIO)
            low, high = max(0.0, target_ratio - band), min(1.0, target_ratio + band)
        tol_low = low if tol_low is None else tol_low
        tol_high = high if tol_high is None else tol_high
    return target_ratio, tol_low, tol_high


async def irc_calibrate_summary(
    ctx: Any,
    segment_text: str,
    *,
    target_ratio: float | None = None,
    tol_low: float | None = None,
    tol_high: float | None = None,
    max_rounds: int = IRC_MAX_ROUNDS,
    temperature: float = IRC_TEMPERATURE,
    summarizer: Callable[..., Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Self-built Iterative Ratio Calibration (TOC-CMP-4 v2 §11.1 control 3).

    Targets 10% character retention within [0.097, 0.103], re-prompting the same
    compactor up to ``max_rounds`` (4) times at ``temperature`` (0.3) with the
    previous attempt's measured ratio and target. A segment that cannot hit
    tolerance within ``max_rounds`` returns its closest attempt with full ratio
    telemetry (recorded as a covariate, never dropped).
    """
    source_chars = len(segment_text)
    if source_chars <= 0:
        raise ValueError('cannot summarize an empty prose segment')
    target, low, high = _irc_config(target_ratio, tol_low, tol_high)
    target_chars = max(1, round(source_chars * target))
    low_chars = max(1, math.ceil(source_chars * low))
    high_chars = max(low_chars, math.floor(source_chars * high))
    safe_segment = neutralise_control_tokens(segment_text)

    if summarizer is None:
        summarizer = getattr(getattr(ctx, 'deps', None), 'irc_summarizer', None)
    from src.graph.session_log import _session_summary_worker_role
    worker_role = _session_summary_worker_role()
    n_tokens = max(128, min(1024, max(target_chars, high_chars)))

    async def _call_compactor(messages: list[dict[str, str]]) -> str:
        if summarizer is not None:
            res = summarizer(messages, role=worker_role, n_tokens=n_tokens, temperature=temperature)
            if asyncio.iscoroutine(res):
                res = await res
        else:
            res = await asyncio.to_thread(
                ctx.deps.primitives.chat_completion_call,
                messages,
                role=worker_role,
                n_tokens=n_tokens,
                temperature=temperature,
            )
        if isinstance(res, Mapping):
            return str(res.get('content', '') or '')
        return str(res or '')

    attempts: list[dict[str, Any]] = []
    best_summary = ''
    best_ratio = 0.0
    best_dist = float('inf')
    best_in_tol = False
    prev_summary = ''
    prev_ratio = 0.0

    for rnd in range(1, max(1, int(max_rounds)) + 1):
        if rnd == 1:
            user_prompt = (
                f'<segment>\n{safe_segment}\n</segment>\n\n'
                f'Summarize this closed prose segment verbatim-fact-preservingly.\n'
                f'Target length: {target_chars} characters ({target * 100:.1f}% of the '
                f'{source_chars}-character segment; acceptable range {low_chars}-{high_chars} '
                f'characters, i.e. [{low:.3f}, {high:.3f}] ratio). '
                f'Preserve key facts, identifiers, paths, and conclusions concisely.'
            )
        else:
            direction = (
                'too long — shorten it'
                if prev_ratio > high
                else 'too short — expand it with concrete details from the segment'
            )
            user_prompt = (
                f'<segment>\n{safe_segment}\n</segment>\n\n'
                f'<previous-attempt>\n{neutralise_control_tokens(prev_summary)}\n</previous-attempt>\n\n'
                f'Calibration round {rnd}/{max_rounds}: your previous attempt was '
                f'{len(prev_summary)} characters (ratio {prev_ratio:.4f}), which is {direction}.\n'
                f'Target length: {target_chars} characters ({target * 100:.1f}% of {source_chars} '
                f'characters; acceptable range {low_chars}-{high_chars} characters, '
                f'[{low:.3f}, {high:.3f}]). Rewrite ONLY this segment summary to hit the target.'
            )
        messages = [
            {'role': 'system', 'content': SUMMARIZATION_SYSTEM_PROMPT},
            {'role': 'user', 'content': user_prompt},
        ]
        summary = await _call_compactor(messages)
        chars = len(summary)
        ratio = chars / source_chars
        in_tol = bool(summary) and (low <= ratio <= high)
        attempts.append({
            'round': rnd,
            'chars': chars,
            'ratio': round(ratio, 6),
            'in_tolerance': in_tol,
        })
        if summary:
            dist = abs(ratio - target)
            if in_tol or (not best_in_tol and dist < best_dist):
                best_summary = summary
                best_ratio = ratio
                best_dist = dist
                best_in_tol = in_tol
        prev_summary = summary
        prev_ratio = ratio
        if in_tol:
            break

    if not best_summary:
        raise RuntimeError('empty experimental summary')

    irc_meta: dict[str, Any] = {
        'target_ratio': target,
        'tolerance_low': low,
        'tolerance_high': high,
        'target_chars': target_chars,
        'source_chars': source_chars,
        'achieved_chars': len(best_summary),
        'achieved_ratio': round(best_ratio, 6),
        'rounds': len(attempts),
        'max_rounds': max_rounds,
        'temperature': temperature,
        'in_tolerance': best_in_tol,
        'attempts': attempts,
    }
    return best_summary, irc_meta


def _read_verbatim_log(state: Any) -> str:
    if state.history_log_path:
        path = Path(state.history_log_path)
        if path.exists():
            return path.read_bytes().decode('utf-8')
    return ''.join(
        f"\n[Turn {t['turn']} role={t['role']}]\nCode:\n{t['code']}\nOutput:\n{t['output']}\nError:\n{t['error']}\n"
        for t in state.history_turns
    )


def frozen_prefix(state: Any) -> str:
    """Return the immutable append-only rendered prefix of frozen segments."""
    segments = getattr(state, 'history_frozen_segments', None) or ()
    return ''.join(str(seg.get('rendered', '')) for seg in segments)


def segment_index(state: Any) -> list[dict[str, Any]]:
    """Return a copy of the segment index mapping each frozen segment/summary to its verbatim span."""
    segments = getattr(state, 'history_frozen_segments', None) or ()
    return [dict(seg) for seg in segments]


def lookup_segment_verbatim(state: Any, segment_id: str, repl: Any = None) -> str:
    """Round-trip lookup: retrieve and SHA-256-verify the exact verbatim span for ``segment_id``."""
    segments = getattr(state, 'history_frozen_segments', None) or ()
    entry = next((s for s in segments if s.get('segment_id') == segment_id), None)
    if entry is None:
        raise KeyError(f'unknown frozen segment {segment_id!r}')
    start = int(entry['start'])
    end = int(entry['end'])
    length = end - start
    if repl is not None and state.history_log_path:
        if not repl._register_session_artifact(state.history_log_path, state.task_id):
            raise PermissionError('verbatim history registration failed')
        text = repl._peek(length, file_path=state.history_log_path, offset=start)
    else:
        text = _read_verbatim_log(state)[start:end]
    actual_sha = hashlib.sha256(text.encode('utf-8')).hexdigest()
    if actual_sha != entry['sha256']:
        raise ValueError(
            f'segment {segment_id!r} verbatim digest mismatch: expected {entry["sha256"]}, got {actual_sha}'
        )
    return text


def _turn_verbatim_bounds(turns: list[dict[str, Any]], full_text: str) -> list[tuple[int, int]]:
    """Return exact (turn_char_start, turn_char_end) for each turn in ``turns``."""
    bounds: list[tuple[int, int]] = []
    running = 0
    for t in turns:
        if 'turn_char_start' in t and 'turn_char_end' in t:
            s, e = int(t['turn_char_start']), int(t['turn_char_end'])
        else:
            raw = (
                f"\n[Turn {t['turn']} role={t['role']}]\nCode:\n{t['code']}\n"
                f"Output:\n{t['output']}\nError:\n{t['error']}\n"
            )
            s, e = running, min(len(full_text), running + len(raw))
        bounds.append((s, e))
        running = e
    return bounds


async def _advance_prose_frozen(
    ctx: Any,
    state: Any,
    budget: int,
    count_tokens: Callable[[str], int],
    *,
    segment_chars: int = PROSE_SEGMENT_CHARS,
) -> None:
    """Freeze newly closed pre-boundary 4,096-char segments strictly after the unchanged prefix."""
    turns = state.history_turns
    tail_start = _tail_start(turns, budget, count_tokens)
    older = turns[:tail_start]
    if not older:
        return

    full_text = _read_verbatim_log(state)
    bounds = _turn_verbatim_bounds(turns, full_text)
    older_end = bounds[tail_start - 1][1]
    cursor = int(getattr(state, 'history_frozen_cursor', 0) or 0)
    if cursor >= older_end:
        return

    # Build contiguous same-class runs across [cursor, older_end).
    runs: list[dict[str, Any]] = []
    for idx in range(tail_start):
        t = older[idx]
        t_start, t_end = bounds[idx]
        s = max(cursor, t_start)
        e = min(older_end, t_end)
        if e <= s:
            continue
        cls = classify_turn_prose_nonprose(t)
        span_info = {
            'start': s,
            'end': e,
            'turn': t['turn'],
            'prose_share': cls['prose_share'],
            'nonprose_share': cls['nonprose_share'],
        }
        if runs and runs[-1]['kind'] == cls['kind'] and runs[-1]['end'] == s:
            runs[-1]['end'] = e
            runs[-1]['spans'].append(span_info)
        else:
            runs.append({
                'kind': cls['kind'],
                'start': s,
                'end': e,
                'spans': [span_info],
            })

    segments = state.history_frozen_segments
    byte_cursor = (
        int(segments[-1]['byte_end'])
        if segments and int(segments[-1]['end']) == cursor
        else len(full_text[:cursor].encode('utf-8'))
    )

    def _span_stats(run_spans: list[dict[str, Any]], seg_start: int, seg_end: int) -> tuple[int, int, float, float]:
        overlapping = [sp for sp in run_spans if sp['end'] > seg_start and sp['start'] < seg_end]
        if not overlapping:
            return 0, 0, 0.0, 1.0
        total_ov = 0
        prose_weighted = 0.0
        nonprose_weighted = 0.0
        for sp in overlapping:
            ov = min(seg_end, sp['end']) - max(seg_start, sp['start'])
            total_ov += ov
            prose_weighted += ov * sp['prose_share']
            nonprose_weighted += ov * sp['nonprose_share']
        ps = prose_weighted / total_ov if total_ov else 0.0
        nps = nonprose_weighted / total_ov if total_ov else 1.0
        return overlapping[0]['turn'], overlapping[-1]['turn'], ps, nps

    async def _freeze_slice(
        seg_start: int,
        seg_end: int,
        kind: str,
        run_spans: list[dict[str, Any]],
        *,
        summarize: bool,
    ) -> None:
        nonlocal byte_cursor
        verbatim_slice = full_text[seg_start:seg_end]
        raw_bytes = verbatim_slice.encode('utf-8')
        seg_byte_start = byte_cursor
        seg_byte_end = seg_byte_start + len(raw_bytes)
        byte_cursor = seg_byte_end
        digest = hashlib.sha256(raw_bytes).hexdigest()
        seg_idx = len(segments)
        seg_id = f'S{seg_idx}'
        pointer = _pointer(state, seg_start, seg_end - seg_start)
        turn_start, turn_end, ps, nps = _span_stats(run_spans, seg_start, seg_end)
        irc_meta: dict[str, Any] | None = None
        summary_chars: int | None = None
        if summarize:
            summary_text, irc_meta = await irc_calibrate_summary(ctx, verbatim_slice)
            irc_meta = {'segment_id': seg_id, **irc_meta}
            state.history_prose_frozen_irc.append(irc_meta)
            summary_chars = len(summary_text)
            rendered = (
                f'\n[Frozen Prose Summary {seg_id} | chars={seg_start}:{seg_end} | '
                f'verbatim: {pointer} | sha256={digest[:16]}]\n{summary_text}\n'
            )
        else:
            rendered = verbatim_slice
        segments.append({
            'segment_id': seg_id,
            'index': seg_idx,
            'kind': kind,
            'summarized': summarize,
            'start': seg_start,
            'end': seg_end,
            'verbatim_chars': seg_end - seg_start,
            'byte_start': seg_byte_start,
            'byte_end': seg_byte_end,
            'verbatim_bytes': len(raw_bytes),
            'sha256': digest,
            'pointer': pointer,
            'turn_start': turn_start,
            'turn_end': turn_end,
            'prose_share': round(ps, 6),
            'nonprose_share': round(nps, 6),
            'summary_chars': summary_chars,
            'irc': irc_meta,
            'rendered': rendered,
        })
        state.history_frozen_cursor = seg_end

    for run in runs:
        is_frontier = run['end'] == older_end
        pos = run['start']
        kind = run['kind']
        while run['end'] - pos >= segment_chars:
            await _freeze_slice(
                pos,
                pos + segment_chars,
                kind,
                run['spans'],
                summarize=(kind == 'prose'),
            )
            pos += segment_chars
        if pos < run['end'] and not is_frontier:
            # Closed by a class switch before reaching segment_chars: freeze verbatim
            # so subsequent runs stay contiguous without summarizing sub-4,096 fragments.
            await _freeze_slice(pos, run['end'], kind, run['spans'], summarize=False)


def _tail_start(turns: list[dict], budget: int, count_tokens) -> int:
    limit = int(.2 * budget)
    used = 0
    start = len(turns)
    for i in range(len(turns) - 1, -1, -1):
        cost = count_tokens(_turn_text(turns[i]))
        if start < len(turns) and used + cost > limit:
            break
        used += cost
        start = i
    return start


def _boundary_byte_length(state: Any) -> int | None:
    """Return exact UTF-8 byte end through the last boundary turn (prefix-stable across post-boundary turns)."""
    turns = getattr(state, 'history_turns', None) or ()
    idx = int(getattr(state, 'history_boundary_index', 0) or 0)
    if 0 < idx <= len(turns) and 'turn_byte_end' in turns[idx - 1]:
        return int(turns[idx - 1]['turn_byte_end'])
    return None


def render(state: Any, repl: Any = None, count_tokens=None) -> str:
    arm, budget, fraction, _ = settings()
    if not arm:
        return ''
    budget = state.history_effective_budget or budget
    turns = state.history_turns
    if count_tokens is None:
        def count_tokens(text):
            return len(text) // 4
    if state.history_log_path and repl is not None:
        if not repl._register_session_artifact(state.history_log_path, state.task_id):
            raise PermissionError('verbatim history registration failed')
    if not state.history_boundaries or arm == 'full_history':
        from src.graph.file_artifacts import _spill_if_truncated
        return '\n'.join(_turn_text(t, output=_spill_if_truncated(t['output'], 1500, 'output', state, repl=repl)) for t in turns)
    if arm == 'prose_only_frozen_append':
        full_text = _read_verbatim_log(state)
        cursor = int(getattr(state, 'history_frozen_cursor', 0) or 0)
        return frozen_prefix(state) + full_text[cursor:]
    from src.repl_environment.history_search import compaction_recovery_note, is_registered

    grep_registered = is_registered(repl)
    recovery_note = (
        compaction_recovery_note(state, repl=repl, byte_length=_boundary_byte_length(state))
        if grep_registered
        else ''
    )
    if arm in DIGEST_ARMS:
        return _digest_render(
            state, arm, turns[state.history_tail_start:], _turn_text, recovery_note=recovery_note,
        )
    if arm in {'summary_only', 'summary_pointer', 'pointer_only', 'persistence_floor'}:
        tail = state.history_tail_start
        parts = []
        if arm == 'persistence_floor':
            parts.append(FLOOR_NOTICE)
        if arm in {'summary_only', 'summary_pointer'}:
            parts.append(state.session_summary_cache)
        if arm in {'summary_pointer', 'pointer_only'}:
            parts.append('Full log: ' + _pointer(state))
        if arm == 'pointer_only':
            parts.append(CONTINUATION)
        if arm in {'summary_pointer', 'pointer_only'} and recovery_note:
            parts.append(recovery_note)
        parts.extend(_turn_text(t) for t in turns[tail:])
        return '\n'.join(parts)
    # Pruning is frozen at the most recent boundary; later turns remain verbatim.
    outputs = state.history_pruned_outputs + [t['output'] for t in turns[len(state.history_pruned_outputs):]]
    rendered_turns = '\n'.join(_turn_text(t, output=o) for t, o in zip(turns, outputs))
    return f'{recovery_note}\n{rendered_turns}' if recovery_note else rendered_turns


def _prune_at_boundary(state: Any, budget: int, fraction: float, count_tokens) -> list[str]:
    from src.repl_environment.history_search import recovery_pointer
    from src.repl_environment.trace_navigation_tools import enabled as _nav_enabled

    include_byte_pointer = _nav_enabled() and bool(getattr(state, 'history_log_path', ''))
    turns = state.history_turns
    old = state.history_pruned_outputs
    outputs = [old[i] if i < len(old) else t['output'] for i, t in enumerate(turns)]
    for i, t in enumerate(turns[:-3]):
        original = t['output']
        if outputs[i] == original and len(original) > 4000:
            omitted = len(original) - 3000
            pointer_text = _pointer(state, t['output_char_offset'] + 1500, omitted)
            if include_byte_pointer and 'output_byte_offset' in t:
                mid_byte_offset = int(t['output_byte_offset']) + len(original[:1500].encode('utf-8'))
                mid_byte_length = len(original[1500:-1500].encode('utf-8'))
                pointer_text += (
                    f' | bytes: {recovery_pointer(state.history_log_path, mid_byte_offset, mid_byte_length)}'
                )
            outputs[i] = original[:1500] + f'\n[... exact span: {pointer_text}]\n' + original[-1500:]
    def result() -> str:
        return '\n'.join(_turn_text(t, output=o) for t, o in zip(turns, outputs))
    for i, t in enumerate(turns[:-3]):
        if count_tokens(result()) < int(budget * fraction):
            break
        if t['output']:
            pointer_text = _pointer(state, t['output_char_offset'], len(t['output']))
            if include_byte_pointer and 'output_byte_offset' in t and 'output_byte_length' in t:
                pointer_text += (
                    f' | bytes: {recovery_pointer(state.history_log_path, t["output_byte_offset"], t["output_byte_length"])}'
                )
            outputs[i] = f'[Old tool result content cleared; full text: {pointer_text}]'
    return outputs


async def boundary(ctx: Any, *, force: bool = False) -> None:
    arm, budget, fraction, turns = settings()
    if not arm:
        return
    from src.graph.compaction import _get_model_max_context
    budget = min(budget, _get_model_max_context(ctx))
    state = ctx.state
    state.history_effective_budget = budget
    if not state.history_task_start_s:
        start_task(state)
    primitive = ctx.deps.primitives
    tokenizer = getattr(primitive, '_tokenizer', None)
    if tokenizer is not None:
        state.history_token_count_source = 'tokenizer_present_unverified_model'
    elif callable(getattr(primitive, '_count_tokens', None)):
        state.history_token_count_source = 'counter_or_heuristic_unverified'
    else:
        state.history_token_count_source = 'heuristic_chars_div4'
    started = time.monotonic()
    from src.graph.compaction import _estimate_context_tokens
    def count_tokens(text):
        return _estimate_context_tokens(ctx, text)
    history = render(state, ctx.deps.repl, count_tokens)
    before = count_tokens(history)
    if arm == 'full_history':
        return
    if not state.history_turns or (state.history_boundaries and state.history_boundaries[-1] == state.turns):
        return
    due = state.turns in turns if turns else before >= int(budget * fraction)
    if not (force or due):
        return
    if arm in {'summary_only', 'summary_pointer'}:
        if os.environ.get('ORCHESTRATOR_SESSION_SUMMARY_PROMPT', '') != 'openclaw_0e7b5c3':
            raise ValueError('summary arms require openclaw_0e7b5c3')
        end = _tail_start(state.history_turns, budget, count_tokens)
        new = state.history_turns[state.history_summary_end:end]
        if new:
            previous = state.session_summary_cache
            conversation = neutralise_control_tokens('\n'.join(_turn_text(t) for t in new))
            user = '<conversation>\n' + conversation + '\n</conversation>\n\n'
            if previous:
                user += '<previous-summary>\n' + neutralise_control_tokens(previous) + '\n</previous-summary>\n\n'
            user += UPDATE_SUMMARIZATION_PROMPT if previous else SUMMARIZATION_PROMPT
            from src.graph.session_log import _session_summary_worker_role
            messages = [{'role': 'system', 'content': SUMMARIZATION_SYSTEM_PROMPT}, {'role': 'user', 'content': user}]
            result = await asyncio.to_thread(ctx.deps.primitives.chat_completion_call, messages,
                role=_session_summary_worker_role(), n_tokens=1024, temperature=0)
            summary = result.get('content', '')
            if not summary:
                raise RuntimeError('empty experimental summary')
            state.session_summary_cache = summary
            state.history_summary_end = end
    if arm == 'prose_only_frozen_append':
        await _advance_prose_frozen(ctx, state, budget, count_tokens)
    if arm == 'prune_pointer':
        state.history_pruned_outputs = _prune_at_boundary(state, budget, fraction, count_tokens)
    state.history_tail_start = _tail_start(state.history_turns, budget, count_tokens)
    if arm in DIGEST_ARMS:
        older = state.history_turns[:state.history_tail_start]
        sentences = None
        if arm == 'digest_unfold_compressor' and older:
            role = os.environ[COMPRESSOR_ROLE_ENV].strip()
            messages = [{'role': 'user', 'content': neutralise_control_tokens(compressor_prompt(older))}]
            result = await asyncio.to_thread(ctx.deps.primitives.chat_completion_call, messages,
                role=role, n_tokens=min(4096, 96 * len(older)), temperature=0)
            sentences = parse_compressor(result.get('content', ''), older)
        state.history_digest_catalog, state.history_digest_stats = _digest_catalog(
            state, older, budget, count_tokens, sentences)
    state.history_boundaries.append(state.turns)
    if ctx.deps.repl is not None:
        from src.repl_environment.history_search import install
        install(ctx.deps.repl, state)
    state.history_boundary_index = len(state.history_turns)
    after = _estimate_context_tokens(ctx, render(state, ctx.deps.repl, count_tokens))
    state.history_boundary_wall_s += time.monotonic() - started
    from src.graph import trajectory_artifact
    trajectory_artifact.note_history_rewrite(state.task_id)
    if arm == 'prose_only_frozen_append':
        summary_tokens = sum(
            _estimate_context_tokens(ctx, seg['rendered'])
            for seg in state.history_frozen_segments
            if seg.get('summarized')
        )
    else:
        summary_tokens = _estimate_context_tokens(ctx, state.session_summary_cache)
    trajectory_artifact.note_context_boundary(state, before=before, after=after,
        summary_tokens=summary_tokens, wall_s=time.monotonic() - started)
