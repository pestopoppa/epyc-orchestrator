"""Context compaction helpers for graph execution."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Any

from src.roles import Role
from src.security.control_tokens import neutralise_control_tokens
from src.graph.prefix_freeze import defang_authority_markers, render_authority_blocks
from src.graph.state import TaskState
from src.graph.turn.blocking import use_inline_calls_in_tests as _use_inline_calls_in_tests

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolResultSpan:
    """Half-open offsets in the exact rendered token stream of an older tool result."""

    start: int
    end: int
    placeholder_tokens: tuple[int, ...]
    recovery_ref: str
    previously_recovered: bool = False


@dataclass(frozen=True)
class RefetchPricing:
    """Predict reuse on intact traces, then calibrate on masked traces."""

    reuse_task_ids: frozenset[str]
    masked_task_ids: frozenset[str]
    predict_reuse: Callable[[ToolResultSpan], float]
    calibrate_masked: Callable[[float, bool], tuple[float, float]]

    def __post_init__(self) -> None:
        if (
            not self.reuse_task_ids
            or not self.masked_task_ids
            or self.reuse_task_ids & self.masked_task_ids
        ):
            raise ValueError("Reuse fitting and masked calibration require disjoint task sets")

    def net_savings(
        self, span: ToolResultSpan, *, task_id: str, remaining_requests: float, context_tokens: int
    ) -> float:
        if not task_id or task_id in self.reuse_task_ids or task_id in self.masked_task_ids:
            raise ValueError("Pricing requires a task held out from both stages")
        if not (isfinite(remaining_requests) and remaining_requests >= 0 and context_tokens >= 0):
            raise ValueError("Invalid pricing horizon or context charge")
        reuse_probability = self.predict_reuse(span)
        if not 0 <= reuse_probability <= 1:
            raise ValueError("Invalid intact-trace reuse probability")
        probability, delay = self.calibrate_masked(reuse_probability, span.previously_recovered)
        if not (0 <= probability <= 1 and isfinite(delay) and delay >= 0):
            raise ValueError("Invalid masked-trace probability or re-fetch delay")
        size = span.end - span.start
        return (size - len(span.placeholder_tokens)) * remaining_requests - probability * (
            context_tokens + size * max(0, remaining_requests - delay)
        )


def _token_digest(tokens: Sequence[int]) -> str:
    """SHA-256 of concatenated unsigned 32-bit big-endian token IDs."""
    digest = sha256()
    for token in tokens:
        digest.update(token.to_bytes(4, "big"))
    return digest.hexdigest()


def _apply_token_edits(
    source_tokens: Sequence[int], edits: Sequence[ToolResultSpan]
) -> tuple[int, ...]:
    result: list[int] = []
    cursor = 0
    for edit in edits:
        result.extend(source_tokens[cursor : edit.start])
        result.extend(edit.placeholder_tokens)
        cursor = edit.end
    result.extend(source_tokens[cursor:])
    return tuple(result)


@dataclass(frozen=True)
class CompactionPlanAck:
    source_revision: str
    applied: bool
    compacted_length: int
    compacted_digest: str


@dataclass(frozen=True)
class PendingCompactionPlan:
    source_revision: str
    source_length: int
    source_digest: str
    edits: tuple[ToolResultSpan, ...]
    cache_unit_tokens: int
    first_edited_cache_unit: int
    compacted_length: int
    compacted_digest: str

    def can_apply(self, reusable_prefix_tokens: int) -> bool:
        """Check the current prefix immediately before the engine's first allocation."""
        return 0 <= reusable_prefix_tokens <= self.first_edited_cache_unit * self.cache_unit_tokens

    def history_for_allocation(
        self, source_tokens: Sequence[int], *, source_revision: str, reusable_prefix_tokens: int
    ) -> tuple[int, ...] | None:
        """Return the candidate prompt for a replay engine's allocation-time check."""
        if not self.can_apply(reusable_prefix_tokens):
            return None
        return self._reconstruct(source_tokens, source_revision)

    def acknowledged_history(
        self, source_tokens: Sequence[int], *, source_revision: str, ack: CompactionPlanAck
    ) -> tuple[int, ...] | None:
        """Reconstruct history for a caller to adopt atomically against its current revision."""
        if (
            ack.applied is not True
            or ack.source_revision != source_revision
            or ack.compacted_length != self.compacted_length
            or ack.compacted_digest != self.compacted_digest
        ):
            return None
        return self._reconstruct(source_tokens, source_revision)

    def _reconstruct(
        self, source_tokens: Sequence[int], source_revision: str
    ) -> tuple[int, ...] | None:
        if source_revision != self.source_revision:
            return None
        source = tuple(source_tokens)
        if len(source) != self.source_length or _token_digest(source) != self.source_digest:
            return None
        compacted = _apply_token_edits(source, self.edits)
        if (
            len(compacted) != self.compacted_length
            or _token_digest(compacted) != self.compacted_digest
        ):
            return None
        return compacted


def stage_compaction_plan(
    source_tokens: Sequence[int],
    candidates: Sequence[ToolResultSpan],
    *,
    source_revision: str,
    task_id: str,
    cache_unit_tokens: int,
    remaining_requests: float,
    pricing: RefetchPricing,
    enabled: bool = False,
) -> PendingCompactionPlan | None:
    """Stage older tool results with caller-verified recovery references for offline replay.

    Callers supply model-specific cache geometry and candidate spans from structured history.
    The newly arrived result stays in the source prompt, outside the candidates.
    """
    if not enabled:
        return None
    if not source_revision or cache_unit_tokens <= 0:
        raise ValueError("Staging requires a history revision and positive cache-unit size")
    source = tuple(source_tokens)
    edits = []
    previous_end = 0
    for span in sorted(candidates, key=lambda span: span.start):
        if not previous_end <= span.start < span.end <= len(source):
            raise ValueError("Tool-result spans must be in bounds and disjoint")
        previous_end = span.end
        if (
            not span.recovery_ref.strip()
            or not 0 < len(span.placeholder_tokens) < span.end - span.start
        ):
            continue
        if (
            pricing.net_savings(
                span,
                task_id=task_id,
                remaining_requests=remaining_requests,
                context_tokens=len(source),
            )
            > 0
        ):
            edits.append(span)
    if not edits:
        return None

    compacted = _apply_token_edits(source, edits)
    return PendingCompactionPlan(
        source_revision=source_revision,
        source_length=len(source),
        source_digest=_token_digest(source),
        edits=tuple(edits),
        cache_unit_tokens=cache_unit_tokens,
        first_edited_cache_unit=edits[0].start // cache_unit_tokens,
        compacted_length=len(compacted),
        compacted_digest=_token_digest(compacted),
    )


def _resolve_compaction_prompt() -> str:
    """Load the compaction index prompt from hot-swappable file or use default."""
    prompt_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "orchestration", "prompts", "compaction_index.md"
    )
    try:
        with open(prompt_path) as f:
            return f.read().strip()
    except Exception:
        return (
            "Generate a structured index of the following conversation context. "
            "List: topics discussed, decisions made, errors encountered and resolutions, "
            "key file paths and variable names, and current work state. "
            "Format as a bulleted outline. Be concise — this is a table of contents, "
            "not a summary. Preserve all identifiers exactly."
        )


def _estimate_context_tokens(ctx: Any, text: str) -> int:
    """Estimate token count using accurate tokenizer if available, else heuristic."""
    primitives = ctx.deps.primitives
    if primitives is not None and hasattr(primitives, "_count_tokens"):
        return primitives._count_tokens(text)
    return len(text) // 4


# Used only when neither the live server nor the registry can say. Logged every
# time it is used — it is a degraded answer, not a limit.
UNKNOWN_CONTEXT_FALLBACK_TOKENS = 32768


def _real_model_max_context(ctx: Any) -> int:
    """The current role's REAL per-request context, in tokens.

    Order: an explicit registry role ``n_ctx`` (test doubles and future
    registries) → the live server's ``/props`` per-slot n_ctx → the compiled
    stack priors (``-c``/``-np``/``kv_unified``) via ContextLimitResolver → a
    logged 32768 fallback.

    Before 2026-09-24 this called ``registry.get_role_config()``, which the
    RegistryLoader does not have (it has ``get_role``, whose RoleConfig carries
    no n_ctx); the AttributeError was swallowed and EVERY role silently
    compacted against 32768 regardless of its real limit.
    """
    role = ""
    primitives = None
    try:
        primitives = ctx.deps.primitives
        role = str(ctx.state.current_role)
    except Exception:
        pass
    try:
        registry = getattr(primitives, "registry", None) if primitives is not None else None
        getter = getattr(registry, "get_role_config", None) if registry else None
        if callable(getter):
            role_cfg = getter(role)
            n_ctx = getattr(role_cfg, "n_ctx", None) if role_cfg else None
            if isinstance(n_ctx, int) and not isinstance(n_ctx, bool) and n_ctx > 0:
                return n_ctx
    except Exception:
        pass
    if role and primitives is not None:
        try:
            from src.backends.context_limits import get_context_limit_resolver

            server_urls = getattr(primitives, "server_urls", None)
            urls = server_urls.get(role) if isinstance(server_urls, dict) else None
            limit = get_context_limit_resolver().limit_for_role(role, urls)
            if limit is not None:
                return int(limit.per_request_n_ctx)
        except Exception:
            log.debug("context limit lookup failed for role %s", role, exc_info=True)
    log.warning(
        "Compaction: no live or registry context limit for role %r; using the "
        "%d-token fallback",
        role or "?",
        UNKNOWN_CONTEXT_FALLBACK_TOKENS,
    )
    return UNKNOWN_CONTEXT_FALLBACK_TOKENS


def _get_model_max_context(ctx: Any) -> int:
    real = _real_model_max_context(ctx)
    from src.features import features
    if features().context_arm_ab is True:
        from src.graph.context_arm_ab import settings
        return min(real, settings()[1])
    return real


def _context_externalization_path(state: TaskState, *, repl=None) -> Path:
    """Return a writable path for context externalization artifacts."""
    if getattr(repl, "task_id", None) == state.task_id and getattr(repl, "_session_artifact_dir", None):
        base = repl._session_artifact_dir
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        return base / f"context_{state.compaction_count}.md"
    candidates: list[Path] = []

    try:
        from src.config import get_config

        candidates.append(Path(get_config().paths.tmp_dir))
    except Exception:
        env_tmp = os.environ.get("ORCHESTRATOR_PATHS_TMP_DIR")
        if env_tmp:
            candidates.append(Path(env_tmp))

    candidates.append(Path(tempfile.gettempdir()))

    for base in candidates:
        try:
            base.mkdir(parents=True, exist_ok=True)
            probe = base / ".orchestrator_write_probe"
            with open(probe, "w") as f:
                f.write("ok")
            probe.unlink(missing_ok=True)
            task_id = re.sub(r"[^A-Za-z0-9_.-]", "_", state.task_id or "unknown")
            nonce = getattr(repl, "_session_artifact_nonce", "") if getattr(repl, "task_id", None) == state.task_id else ""
            prefix = f"{nonce}_" if nonce else ""
            return base / f"session_{prefix}{task_id}_ctx_{state.compaction_count}.md"
        except Exception:
            continue

    task_id = re.sub(r"[^A-Za-z0-9_.-]", "_", state.task_id or "unknown")
    nonce = getattr(repl, "_session_artifact_nonce", "") if getattr(repl, "task_id", None) == state.task_id else ""
    prefix = f"{nonce}_" if nonce else ""
    return Path(tempfile.gettempdir()) / f"session_{prefix}{task_id}_ctx_{state.compaction_count}.md"


#: Share of the index worker's per-request window the index INPUT may use (the
#: rest is the index prompt and the generated index), and a chars/token bound
#: that over-counts tokens (context_limits' conservative estimate).
INDEX_INPUT_WINDOW_SHARE = 0.5
INDEX_CHARS_PER_TOKEN = 3


COMPACTION_INDEX_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "index": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["index"],
    "additionalProperties": False,
}


def _typed_index_enabled() -> bool:
    return os.environ.get("ORCHESTRATOR_TYPED_GRAPH_EXTRACTORS", "1") != "0"


def _render_typed_index(raw: Any) -> Any:
    """Render structured index JSON as bullet lines; pass plain text through."""
    import json

    if not isinstance(raw, str):
        return raw
    try:
        data = json.loads(raw)
    except ValueError:
        return raw
    if isinstance(data, dict) and isinstance(data.get("index"), list):
        lines = [f"- {str(i).strip()}" for i in data["index"] if str(i).strip()]
        return "\n".join(lines)
    return raw


def _cap_index_input(ctx: Any, text: str, prompt_chars: int = 0) -> str:
    """The NEWEST part of ``text`` that fits the index worker's window share
    (unknown window: the 32768-token fallback)."""
    window = UNKNOWN_CONTEXT_FALLBACK_TOKENS
    try:
        from src.backends.context_limits import get_context_limit_resolver

        server_urls = getattr(ctx.deps.primitives, "server_urls", None)
        urls = server_urls.get(Role.WORKER_GENERAL.value) if isinstance(server_urls, dict) else None
        limit = get_context_limit_resolver().limit_for_role(Role.WORKER_GENERAL.value, urls)
        if limit is not None and int(limit.per_request_n_ctx) > 0:
            window = int(limit.per_request_n_ctx)
    except Exception:
        log.debug("compaction: index worker window unknown", exc_info=True)
    cap = max(0, int(window * INDEX_INPUT_WINDOW_SHARE) * INDEX_CHARS_PER_TOKEN - int(prompt_chars))
    if cap == 0:
        return ""
    return text[-cap:] if len(text) > cap else text


# --- HAR-COMPACT-LEDGER-1 (flag ``compaction_failed_action_ledger``, default off) ---------------
# Two integrity pieces from DMC-5 (intake-2875) that the one-shot index lacks:
#   1. a failed-action ledger: every failed tool-call line of the pre-compaction context is kept
#      VERBATIM across compactions (a ledger entry is the raw line, so a later compaction re-finds it);
#   2. pinned pointers (paths, IDs, numbers) are extracted from the pre-compaction context and
#      restored byte-exact when the compacted text lost them.
# Pure functions: no I/O, no model call.

LEDGER_HEADER = "[Failed-Action Ledger]"
LEDGER_FOOTER = "[/Failed-Action Ledger]"
PINNED_HEADER = "[Pinned Pointers]"
PINNED_FOOTER = "[/Pinned Pointers]"
#: Bounds so the blocks cannot themselves overflow the window (entries are never truncated, only dropped
#: oldest-first, because a truncated entry would not be byte-exact).
LEDGER_MAX_ENTRIES = 50
PINNED_MAX_TOKENS = 200

#: A line that records a failed tool call: non-zero exit / error result shapes.
_FAILED_ACTION_RE = re.compile(
    r"(?i)(?:\btraceback \(most recent call last\)"
    r"|\b(?:exit(?:ed)?(?: with)?(?: status| code)?|returncode|return code|rc)\s*[=:]?\s*-?[1-9]\d*\b"
    r"|^\s*(?:\[?tool[^\n\]]*\]?\s*)?(?:error|fatal|failed)\b"
    r"|\b\w*(?:error|exception)\s*:"
    r"|\btool (?:call )?failed\b"
    r"|\bcommand not found\b|\bno such file or directory\b|\bpermission denied\b"
    # Real shape from the BEP sandbox traces (HAR-COMPACT-LEDGER-1 replay): the loop guard's refusal
    # "** LOOP HALTED ** You just emitted the SAME action with no progress" is a failed action.
    r"|\bloop halted\b)"
)

_FILE_EXTS = r"(?:py|md|json|jsonl|yaml|yml|toml|sh|txt|gguf|cfg|ini|csv|sqlite)"

_PINNED_RES = (
    re.compile(r"(?<![\w/.])/(?:[\w.\-+@]+/)+[\w.\-+@]+"),  # absolute paths
    # Replay-found shapes (BEP sandbox traces): a root-level absolute path ('/shapes.py'), a relative path
    # with a directory ('tests/unit/test_mod.py'), and a bare file name ('tax.py'), none of which the
    # absolute-path pattern matches. The lookbehinds keep URL tails ('http://host/a.py') out.
    re.compile(r"(?<![\w/.:\-])/[\w\-+@]+\.%s\b" % _FILE_EXTS),
    re.compile(r"(?<![\w/.:\-])(?:[\w.\-+@]+/)+[\w\-+@]+\.%s\b" % _FILE_EXTS),
    re.compile(r"(?<![\w/.:\-])[\w\-+@]+\.%s\b" % _FILE_EXTS),
    re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),  # UUIDs
    re.compile(r"\b(?=[0-9a-f]*[a-f])[0-9a-f]{7,64}\b"),  # hex digests / commit ids, sha1 and sha256 (at least one a-f)
    re.compile(r"\b[A-Z][A-Z0-9]{1,}(?:-[A-Za-z0-9]+)+\b"),  # ticket / box ids
    re.compile(r"\b\d+(?:\.\d+)+\b|\b\d{4,}\b"),  # decimals and 4+ digit numbers
)


def _strip_integrity_blocks(text: str) -> str:
    """Remove ledger/pinned blocks so an earlier compaction's own blocks are not re-scanned."""
    for head, foot in ((LEDGER_HEADER, LEDGER_FOOTER), (PINNED_HEADER, PINNED_FOOTER)):
        while True:
            a = text.find(head)
            if a < 0:
                break
            b = text.find(foot, a)
            if b < 0:
                break
            text = text[:a] + text[b + len(foot):]
    return text


def _parse_block(text: str, head: str, foot: str) -> list[str]:
    """Lines of every ``head``..``foot`` block in ``text`` (verbatim, blank lines dropped)."""
    out: list[str] = []
    pos = 0
    while True:
        a = text.find(head, pos)
        if a < 0:
            return out
        b = text.find(foot, a)
        if b < 0:
            return out
        out.extend(ln for ln in text[a + len(head):b].split("\n") if ln.strip())
        pos = b + len(foot)


def extract_failed_actions(text: str) -> list[str]:
    """Failed-action lines of ``text`` verbatim, in first-seen order, de-duplicated.

    Entries already carried in an earlier ledger block come first (they are the oldest), then new
    matches from the rest of the text. Capped to the newest ``LEDGER_MAX_ENTRIES``.
    """
    carried = _parse_block(text, LEDGER_HEADER, LEDGER_FOOTER)
    fresh = [ln for ln in _strip_integrity_blocks(text).split("\n") if ln.strip() and _FAILED_ACTION_RE.search(ln)]
    seen: set[str] = set()
    entries: list[str] = []
    for ln in carried + fresh:
        if ln not in seen:
            seen.add(ln)
            entries.append(ln)
    return entries[-LEDGER_MAX_ENTRIES:]


def extract_pinned_tokens(text: str) -> list[str]:
    """Paths, IDs and numbers of ``text`` as exact substrings, first-seen order, de-duplicated.

    Tokens carried in an earlier pinned block count too. Capped to the newest ``PINNED_MAX_TOKENS``.
    """
    carried = _parse_block(text, PINNED_HEADER, PINNED_FOOTER)
    body = _strip_integrity_blocks(text)
    found: list[tuple[int, str]] = []
    for rx in _PINNED_RES:
        found.extend((m.start(), m.group(0)) for m in rx.finditer(body))
    seen: set[str] = set()
    tokens: list[str] = []
    for tok in carried + [t for _, t in sorted(found)]:
        if tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    return tokens[-PINNED_MAX_TOKENS:]


def render_ledger_block(entries: list[str]) -> str:
    return f"{LEDGER_HEADER}\n" + "\n".join(entries) + f"\n{LEDGER_FOOTER}" if entries else ""


def survivors_missing(old_context: str, new_context: str) -> tuple[list[str], list[str]]:
    """(failed-action entries, pinned tokens) of ``old_context`` NOT present byte-exact in ``new_context``."""
    return (
        [e for e in extract_failed_actions(old_context) if e not in new_context],
        [t for t in extract_pinned_tokens(old_context) if t not in new_context],
    )


def apply_integrity(old_context: str, new_context: str) -> str:
    """Return ``new_context`` plus a ledger block (missing failed actions) and a pinned-pointer block
    (missing tokens), so every failed action and pinned pointer of ``old_context`` is present
    byte-exact. Idempotent: nothing missing means ``new_context`` comes back unchanged."""
    missing_actions, missing_pins = survivors_missing(old_context, new_context)
    parts = [new_context]
    if missing_actions:
        parts.append(render_ledger_block(missing_actions))
    if missing_pins:
        parts.append(f"{PINNED_HEADER}\n" + "\n".join(missing_pins) + f"\n{PINNED_FOOTER}")
    return "\n\n".join(parts) if len(parts) > 1 else new_context


async def _maybe_compact_context(ctx: Any, *, force: bool = False) -> None:
    """Compact old context via context externalization.

    ``force=True`` is the context-overflow path: the server has already refused
    this role's prompt as too large (ContextOverflowError), so compaction runs
    regardless of the feature flag, turn count and trigger thresholds.
    """
    from src.features import features as _get_features

    if _get_features().context_arm_ab is True:
        from src.graph.context_arm_ab import boundary
        await boundary(ctx, force=force)
        return
    if not force and not _get_features().session_compaction:
        return

    state = ctx.state
    if ctx.deps.primitives is None:
        return

    try:
        from src.config import get_config

        chat_cfg = get_config().chat
        keep_recent_ratio = chat_cfg.session_compaction_keep_recent_ratio
        recompaction_interval = chat_cfg.session_compaction_recompaction_interval
        min_turns_before_compaction = chat_cfg.session_compaction_min_turns
    except Exception:
        keep_recent_ratio = 0.20
        recompaction_interval = 0
        min_turns_before_compaction = 5
        chat_cfg = None

    if not force and state.turns < max(1, int(min_turns_before_compaction)):
        return

    model_max_ctx = _get_model_max_context(ctx)
    context_tokens = _estimate_context_tokens(ctx, state.context)
    try:
        trigger_ratio = chat_cfg.session_compaction_trigger_ratio
    except AttributeError:
        trigger_ratio = 0.75
    trigger_threshold = int(model_max_ctx * trigger_ratio)

    should_compact = force or context_tokens >= trigger_threshold or len(state.context) > 12000

    if (
        not should_compact
        and recompaction_interval > 0
        and state.compaction_count > 0
        and (state.turns - state.last_compaction_turn) >= recompaction_interval
    ):
        should_compact = True

    if not should_compact and _get_features().session_token_budget:
        try:
            from src.session_analytics import SessionTokenBudget

            budget = SessionTokenBudget.from_env()
            budget.input_tokens = state.aggregate_tokens
            status = budget.check()
            if status.should_compact:
                should_compact = True
                log.info("Session token budget triggered compaction at %.0f%%", status.utilization * 100)
        except Exception:
            pass

    if not should_compact:
        return

    try:
        old_context = state.context
        old_tokens = context_tokens
        keep_chars = max(3000, int(len(old_context) * keep_recent_ratio))
        keep_verbatim = old_context[-keep_chars:] if len(old_context) > keep_chars else old_context
        to_externalize = old_context[:-keep_chars] if len(old_context) > keep_chars else ""

        if not to_externalize.strip():
            return

        ctx_file_path = _context_externalization_path(state, repl=getattr(ctx.deps, "repl", None))
        try:
            with open(ctx_file_path, "w", encoding="utf-8", newline="") as f:
                f.write(old_context)
        except Exception as exc:
            log.warning("Context externalization file write failed: %s", exc)
            return

        repl = getattr(ctx.deps, "repl", None)
        register = getattr(repl, "_register_session_artifact", None)
        if callable(register):
            register(str(ctx_file_path), state.task_id)
        state.context_file_paths.append(str(ctx_file_path))

        # Deterministic indexing is the default; optional model input is bounded.
        index = None
        if _get_features().session_compaction_llm_index is True:
            index_head = f"{_resolve_compaction_prompt()}\n\n---\n\n"
            # The cap bounds the WHOLE call input: prompt + separator + context.
            index_input = _cap_index_input(ctx, to_externalize, len(index_head))
            full_index_prompt = f"{index_head}{neutralise_control_tokens(index_input)}"  # CT-12.3c
            try:
                typed = _typed_index_enabled()
                prim = ctx.deps.primitives
                from functools import partial

                from src.api.routes.worker_fast_routing import llm_call_with_fast_worker_fallback

                call = partial(llm_call_with_fast_worker_fallback, prim)
                kw: dict[str, Any] = {"fallback_role": Role.WORKER_GENERAL.value}
                if typed:
                    kw["json_schema"] = COMPACTION_INDEX_SCHEMA
                    call_prompt = (
                        full_index_prompt
                        + '\n\nRespond with JSON: {"index": [<one bullet string per entry>]}.'
                    )
                else:
                    call_prompt = full_index_prompt
                try:
                    if _use_inline_calls_in_tests():
                        index = call(call_prompt, **kw)
                    else:
                        index = await asyncio.to_thread(call, call_prompt, **kw)
                except TypeError:
                    if not typed:
                        raise
                    typed = False
                    kw.pop("json_schema")
                    if _use_inline_calls_in_tests():
                        index = call(full_index_prompt, **kw)
                    else:
                        index = await asyncio.to_thread(call, full_index_prompt, **kw)
                if typed:
                    index = _render_typed_index(index)
            except Exception as exc:
                log.warning("Compaction index generation failed, using fallback index: %s", exc)
                index = None
        if not index:
            index = (
                "- [Fallback Index]\n"
                "- Context externalized due pressure; use read_file() for full details.\n"
                f"- Externalized chars: {len(to_externalize)}\n"
            )

        flags = _get_features()
        if repl is not None and getattr(state, "history_log_path", ""):
            from src.repl_environment.history_search import install

            try:
                install(repl, state)
            except Exception as install_exc:
                log.debug("history_search.install failed during compaction: %s", install_exc)

        state.context = (
            f"[Context Index (compaction #{state.compaction_count + 1})]\n"
            f"{index}\n\n"
            f"[Recent Context]\n"
            f"{keep_verbatim}\n\n"
            f'Full context available: read_file("{ctx_file_path}")'
        )
        if getattr(flags, "session_log_verbatim", False) is True:
            from src.repl_environment.history_search import (
                compaction_recovery_note,
                recovery_pointer,
            )

            recovery_line = compaction_recovery_note(state, repl=repl)
            if not recovery_line:
                ext_bytes = len(to_externalize.encode("utf-8"))
                recovery_line = (
                    f"Context recovery: {recovery_pointer(str(ctx_file_path), 0, ext_bytes)}"
                )
            state.context = f"{state.context}\n{recovery_line}"

        if getattr(flags, "compaction_failed_action_ledger", False) is True:
            # HAR-COMPACT-LEDGER-1: failed actions + pinned pointers survive byte-exact.
            state.context = apply_integrity(old_context, state.context)

        # Only structured request spans are protected; look-alike markers in the
        # index, tail or ledger are defanged.
        authority = render_authority_blocks(getattr(state, "authority_spans", None))
        state.context = defang_authority_markers(state.context)
        if authority:
            state.context = f"{authority}\n\n{state.context}"

        # The turn renderer consumes prompt, not context. Replace the exact previous
        # context when embedded; otherwise attach the compact recovery block once.
        # Do not mutate REPL globals: externalized source remains available there.
        if isinstance(state.prompt, str):
            from src.prompt_builders.untrusted_data import wrap_untrusted_data_field

            compact_data = wrap_untrusted_data_field("compacted context", state.context)
            previous = wrap_untrusted_data_field("compacted context", old_context)
            if previous in state.prompt:
                state.prompt = state.prompt.replace(previous, compact_data, 1)
            elif old_context in state.prompt:
                state.prompt = state.prompt.replace(old_context, compact_data, 1)
            else:
                state.prompt += "\n\n" + compact_data

        state.compaction_count += 1
        state.last_compaction_turn = state.turns
        new_tokens = _estimate_context_tokens(ctx, state.context)
        tokens_saved = max(0, old_tokens - new_tokens)
        state.compaction_tokens_saved += tokens_saved
        log.info(
            "Session compaction #%d: %d → %d tokens (%d saved), externalized to %s",
            state.compaction_count,
            old_tokens,
            new_tokens,
            tokens_saved,
            ctx_file_path,
        )
    except Exception as exc:
        log.debug("Session compaction failed (non-fatal): %s", exc)


# --- opt-in recoverable RLM compaction pointers (not used by default paths) -----------------------
@dataclass(frozen=True)
class RecoverableCompactionPointer:
    turn_index: int
    sha256: str
    byte_start: int
    byte_end: int
    summary: str

    def render(self) -> str:
        return (f"[evicted turn {self.turn_index} sha256={self.sha256} "
                f"bytes={self.byte_start}:{self.byte_end}] {self.summary}")


def _approx_tokens(text: str) -> int:
    return (len(text) + 3) // 4


def compact_with_recoverable_pointers(
    messages: Sequence[dict[str, Any]], token_budget: int, *, summary_chars: int = 48
) -> tuple[list[dict[str, Any]], dict[int, RecoverableCompactionPointer]]:
    """Evict oldest turns until within budget; each becomes a pointer with exact SHA-256 + byte span.

    Returns (compacted messages, {turn_index: pointer}). Originals stay in the caller's ``messages``
    so ``recover_compacted_turn`` can restore them losslessly.
    """
    out = [dict(m) for m in messages]
    pointers: dict[int, RecoverableCompactionPointer] = {}
    total = sum(_approx_tokens(str(m.get("content", ""))) for m in out)
    offset = 0
    spans = []
    for m in messages:
        n = len(str(m.get("content", "")).encode())
        spans.append((offset, offset + n))
        offset += n
    for i, m in enumerate(messages):
        if total <= token_budget:
            break
        content = str(m.get("content", ""))
        ptr = RecoverableCompactionPointer(
            i, sha256(content.encode()).hexdigest(), spans[i][0], spans[i][1], content[:summary_chars])
        new = ptr.render()
        if _approx_tokens(new) >= _approx_tokens(content):
            continue
        total += _approx_tokens(new) - _approx_tokens(content)
        out[i]["content"] = new
        pointers[i] = ptr
    return out, pointers


def recover_compacted_turn(
    pointer: RecoverableCompactionPointer, original_messages: Sequence[dict[str, Any]]
) -> str:
    content = str(original_messages[pointer.turn_index].get("content", ""))
    if sha256(content.encode()).hexdigest() != pointer.sha256:
        raise ValueError("recovered turn does not match pointer sha256")
    return content


@dataclass(frozen=True)
class RouterReplayTraceEntry:
    step: int
    kv_slot: int
    token_ids: tuple[int, ...]
    text: str
    prefix_len: int


def verify_token_roundtrip_and_kv_slot_trace(
    entries: Sequence[RouterReplayTraceEntry],
    encode: Callable[[str], Sequence[int]],
    decode: Callable[[Sequence[int]], str],
) -> list[str]:
    """Return violations (empty == pass): token roundtrip, monotonic steps, prefix consistency per slot."""
    bad: list[str] = []
    last_step = -1
    prefix: dict[int, int] = {}
    for e in entries:
        if e.step <= last_step:
            bad.append(f"step {e.step}: non-monotonic (prev {last_step})")
        last_step = e.step
        if tuple(encode(e.text)) != tuple(e.token_ids) or decode(e.token_ids) != e.text:
            bad.append(f"step {e.step}: token roundtrip mismatch")
        if e.prefix_len > prefix.get(e.kv_slot, 0) and e.kv_slot in prefix:
            bad.append(f"step {e.step}: slot {e.kv_slot} prefix_len {e.prefix_len} exceeds cached {prefix[e.kv_slot]}")
        prefix[e.kv_slot] = max(prefix.get(e.kv_slot, 0), e.prefix_len + len(e.token_ids))
    return bad
