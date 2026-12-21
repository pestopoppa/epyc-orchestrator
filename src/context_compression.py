"""Context compression with protected zones and tool-pair sanitization (B2).

Cherry-picked from Hermes Agent ``agent/context_compressor.py`` and
OpenGauss ``_sanitize_tool_pairs()`` / ``_align_boundary_forward()``.

Provides:
  - Protected-zone compression (first N + last M turns preserved; old tool
    outputs in the middle zone are stubbed/summarized deterministically).
  - Orphaned tool-pair sanitization (prevent API rejections from orphaned
    tool_call / tool_result messages after compression).
  - Type-aware tool output summarization (REPL=summarize, file reads=stub,
    errors=keep verbatim).

Integration: the ONLY caller is the OpenAI-compatible ``/v1`` history fold,
``src/api/routes/openai_compat.py::_compressed_history_dicts``, which runs
``ContextCompressor().compress()`` on request history longer than 8 messages
and fails open to the unfolded history on any compressor error. Nothing in
``src/graph/`` calls this module (graph-side compaction lives in
``src/graph/compaction.py``), and no caller runs the optional LLM
summarization pass that ``CompactionResult`` / ``compute_summary_budget``
leave room for — only the cheap deterministic pass executes.

Guarded by ``features().context_compression``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from src.repl_environment.types import TOOL_OUTPUT_END, TOOL_OUTPUT_START

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------

# Compression trigger: fraction of context window that triggers compaction
DEFAULT_TRIGGER_RATIO = 0.50

# Protected zones: never compress these turns
DEFAULT_PROTECT_FIRST_N = 3   # system prompt + first exchange
DEFAULT_PROTECT_LAST_N = 5    # recent turns (token-bounded below)

# Summary budget
MIN_SUMMARY_TOKENS = 500
SUMMARY_TARGET_RATIO = 0.20   # 20% of compressed content length
MAX_SUMMARY_TOKENS = 12_000

# Tool output age threshold: summarize outputs older than this many calls
TOOL_OUTPUT_AGE_THRESHOLD = 8

# Chars-per-token rough estimate (for budget calculations without tokenizer)
CHARS_PER_TOKEN = 4


BookmarkKind = Literal["tool_output", "file_read", "trace", "summary"]


@dataclass(frozen=True)
class BookmarkPointer:
    """An observation identity, never a claim about the current file contents."""

    bookmark_id: str
    kind: BookmarkKind
    byte_len: int
    token_est: int
    sha256_12: str
    summary_line: str
    recoverable: Literal[True] = field(default=True, init=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def placeholder(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)


@dataclass(frozen=True)
class BookmarkError:
    """Fail-closed restoration result; no replacement text is invented."""

    bookmark_id: str
    code: Literal["MISSING_POINTER", "STALE_DIGEST"]


class BookmarkStore:
    """Explicit, process-local opt-in store; no global store or disk side effects.

    Full SHA-256 is kept privately; the short digest is only a display hint.
    Instances must be retained for as long as their pointers are advertised.
    Nothing here automatically rewrites a production prompt.
    """

    def __init__(self) -> None:
        self._pointers: dict[str, BookmarkPointer] = {}
        self._payloads: dict[str, bytes] = {}
        self._digests: dict[str, str] = {}

    def create_bookmark(
        self, payload: str | bytes, *, kind: BookmarkKind = "tool_output", summary_line: str = ""
    ) -> BookmarkPointer:
        if kind not in ("tool_output", "file_read", "trace", "summary"):
            raise ValueError(f"Unsupported bookmark kind: {kind}")
        if not isinstance(payload, (str, bytes)):
            raise TypeError("Bookmark payload must be str or bytes")
        raw = payload.encode("utf-8") if isinstance(payload, str) else payload
        digest = hashlib.sha256(raw).hexdigest()
        # Sequence identity distinguishes observations with identical bytes.
        bookmark_id = f"bm-{len(self._pointers) + 1:08d}-{digest[:12]}"
        pointer = BookmarkPointer(
            bookmark_id,
            kind,
            len(raw),
            (len(raw) + 3) // 4,
            digest[:12],
            " ".join(summary_line.split())[:240],
        )
        self._pointers[bookmark_id] = pointer
        self._payloads[bookmark_id] = raw
        self._digests[bookmark_id] = digest
        return pointer

    def restore_bookmark(self, bookmark_id: str) -> bytes | BookmarkError:
        pointer = self._pointers.get(bookmark_id)
        raw = self._payloads.get(bookmark_id)
        digest = self._digests.get(bookmark_id)
        if pointer is None or raw is None or digest is None:
            return BookmarkError(bookmark_id, "MISSING_POINTER")
        actual = hashlib.sha256(raw).hexdigest()
        if actual != digest or actual[:12] != pointer.sha256_12 or len(raw) != pointer.byte_len:
            return BookmarkError(bookmark_id, "STALE_DIGEST")
        return raw


def create_bookmark(
    store: BookmarkStore,
    payload: str | bytes,
    *,
    kind: BookmarkKind = "tool_output",
    summary_line: str = "",
) -> BookmarkPointer:
    """Create a pointer only in a caller-supplied store."""
    return store.create_bookmark(payload, kind=kind, summary_line=summary_line)


def restore_bookmark(store: BookmarkStore, bookmark_id: str) -> bytes | BookmarkError:
    """Restore exact historical bytes in one call, or return a typed error."""
    return store.restore_bookmark(bookmark_id)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompactionResult:
    """Result of a context compression pass."""

    messages: list[dict[str, Any]]
    original_count: int
    compressed_count: int
    tool_pairs_fixed: int
    tool_outputs_summarized: int
    summary_text: str


@dataclass
class CompressorConfig:
    """Configuration for the ContextCompressor."""

    trigger_ratio: float = DEFAULT_TRIGGER_RATIO
    protect_first_n: int = DEFAULT_PROTECT_FIRST_N
    protect_last_n: int = DEFAULT_PROTECT_LAST_N
    summary_target_ratio: float = SUMMARY_TARGET_RATIO
    tool_output_age_threshold: int = TOOL_OUTPUT_AGE_THRESHOLD


# ---------------------------------------------------------------------------
# Tool-pair sanitization (from OpenGauss)
# ---------------------------------------------------------------------------


def sanitize_tool_pairs(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Fix orphaned tool_call / tool_result pairs.

    After compression removes middle turns, tool_calls may be left without
    matching tool_results (or vice versa). OpenAI-compatible APIs reject
    orphaned pairs. This function:
      1. Finds tool_calls without a following tool_result → adds stub result
      2. Finds tool_results without a preceding tool_call → removes them

    Args:
        messages: List of chat messages (dicts with 'role', 'content', etc.).

    Returns:
        Tuple of (sanitized messages, number of fixes applied).
    """
    if not messages:
        return messages, 0

    fixes = 0
    result: list[dict[str, Any]] = []

    # Collect all tool_call IDs present in the messages
    call_ids: set[str] = set()
    result_ids: set[str] = set()

    for msg in messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                tc_id = tc.get("id", "")
                if tc_id:
                    call_ids.add(tc_id)
        if msg.get("role") == "tool":
            tc_id = msg.get("tool_call_id", "")
            if tc_id:
                result_ids.add(tc_id)

    # Orphaned results: tool_result with no matching tool_call
    orphaned_results = result_ids - call_ids
    # Orphaned calls: tool_call with no matching tool_result
    orphaned_calls = call_ids - result_ids

    for msg in messages:
        # Remove orphaned tool results
        if msg.get("role") == "tool" and msg.get("tool_call_id", "") in orphaned_results:
            fixes += 1
            continue
        result.append(msg)

    # Add stub results for orphaned tool calls
    if orphaned_calls:
        stub_results = []
        for call_id in orphaned_calls:
            stub_results.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": "[Tool output cleared during context compression]",
            })
            fixes += 1
        # Insert stubs after the last assistant message that contains the call
        insert_idx = len(result)
        for i in range(len(result) - 1, -1, -1):
            if result[i].get("role") == "assistant" and result[i].get("tool_calls"):
                for tc in result[i]["tool_calls"]:
                    if tc.get("id") in orphaned_calls:
                        insert_idx = i + 1
                        break
                if insert_idx < len(result):
                    break
        result[insert_idx:insert_idx] = stub_results

    return result, fixes


# ---------------------------------------------------------------------------
# Boundary alignment
# ---------------------------------------------------------------------------


def align_boundary_forward(messages: list[dict[str, Any]], idx: int) -> int:
    """Move a split boundary forward to avoid orphaning a tool result.

    If ``idx`` lands on a ``tool`` message (result without its preceding
    call in the same zone), advance past it. Does NOT advance past complete
    tool_call→result pairs — those can safely start a new zone.

    Args:
        messages: Full message list.
        idx: Proposed split index.

    Returns:
        Adjusted split index (>= idx).
    """
    while idx < len(messages) and messages[idx].get("role") == "tool":
        idx += 1
    return idx


# ---------------------------------------------------------------------------
# Type-aware tool output summarization
# ---------------------------------------------------------------------------


# Pattern for REPL output markers -- built from the real delimiters (CF-RX-1: a
# hand-written ``<<</TOOL_OUTPUT>>>`` end marker never matched ``<<<END_TOOL_OUTPUT>>>``).
_REPL_OUTPUT_RE = re.compile(
    re.escape(TOOL_OUTPUT_START) + r".*?" + re.escape(TOOL_OUTPUT_END), re.S
)
_FILE_READ_RE = re.compile(r"^(Contents of |File: |Reading ).+", re.M)


def classify_tool_output(content: str) -> str:
    """Classify tool output type for summarization strategy.

    Returns:
        One of: "repl", "file_read", "error", "other"
    """
    if not content:
        return "other"
    lower = content.lower()
    if "traceback" in lower or "error:" in lower or "exception" in lower:
        return "error"
    if _FILE_READ_RE.search(content):
        return "file_read"
    if _REPL_OUTPUT_RE.search(content) or ">>>" in content:
        return "repl"
    return "other"


def summarize_tool_output(content: str, output_type: str) -> str:
    """Create a type-aware stub for old tool outputs.

    This is the cheap pre-LLM pass. Errors are kept verbatim.
    REPL outputs get a length note. File reads get a stub.

    Args:
        content: Original tool output content.
        output_type: Classification from ``classify_tool_output()``.

    Returns:
        Stub replacement string.
    """
    if output_type == "error":
        return content  # keep errors verbatim for debugging context
    if output_type == "file_read":
        # Extract just the file path/header
        match = _FILE_READ_RE.search(content)
        header = match.group(0)[:120] if match else "file"
        return f"[File read: {header} — full output cleared]"
    if output_type == "repl":
        lines = content.strip().split("\n")
        return f"[REPL output: {len(lines)} lines, {len(content)} chars — cleared to save context]"
    # other
    return f"[Tool output: {len(content)} chars — cleared to save context]"


# ---------------------------------------------------------------------------
# ContextCompressor — main class
# ---------------------------------------------------------------------------


class ContextCompressor:
    """Protected-zone context compression.

    Preserves first N and last M messages, compresses the middle section.
    Tool outputs in the middle zone are summarized type-aware before any
    LLM summarization pass.

    Usage::

        compressor = ContextCompressor()
        result = compressor.compress(messages, context_tokens, max_context)
    """

    def __init__(self, config: CompressorConfig | None = None):
        self._config = config or CompressorConfig()

    def should_compress(
        self, context_tokens: int, max_context: int
    ) -> bool:
        """Check if compression should trigger.

        Args:
            context_tokens: Current estimated token count.
            max_context: Model's maximum context length.

        Returns:
            True if compression is warranted.
        """
        return context_tokens >= int(max_context * self._config.trigger_ratio)

    def compress(
        self, messages: list[dict[str, Any]]
    ) -> CompactionResult:
        """Compress messages using protected zones and tool output summarization.

        This performs the cheap pre-LLM pass:
          1. Identify protected zones (first N, last M)
          2. Summarize old tool outputs in the middle zone (type-aware)
          3. Sanitize tool pairs to fix orphans
          4. Return result for optional LLM summarization of remaining middle

        A caller wanting further compression would be responsible for the LLM
        summarization step; the only current caller (``openai_compat.py``
        ``/v1`` history folding) does not perform one.

        Args:
            messages: Chat message list.

        Returns:
            CompactionResult with compressed messages.
        """
        n = len(messages)
        if n <= self._config.protect_first_n + self._config.protect_last_n:
            return CompactionResult(
                messages=messages,
                original_count=n,
                compressed_count=n,
                tool_pairs_fixed=0,
                tool_outputs_summarized=0,
                summary_text="",
            )

        cfg = self._config
        protect_start = min(cfg.protect_first_n, n)
        protect_end = max(0, n - cfg.protect_last_n)

        # Align boundaries to avoid splitting tool groups
        protect_start = align_boundary_forward(messages, protect_start)
        if protect_start >= protect_end:
            # Zones overlap — nothing to compress
            return CompactionResult(
                messages=messages,
                original_count=n,
                compressed_count=n,
                tool_pairs_fixed=0,
                tool_outputs_summarized=0,
                summary_text="",
            )

        # Split into zones
        head = messages[:protect_start]
        middle = messages[protect_start:protect_end]
        tail = messages[protect_end:]

        # Type-aware tool output summarization in the middle zone
        summarized_count = 0
        tool_call_count = sum(
            1 for m in middle
            if m.get("role") == "tool" or (
                m.get("role") == "assistant" and m.get("tool_calls")
            )
        )

        if tool_call_count >= cfg.tool_output_age_threshold:
            compressed_middle = []
            for msg in middle:
                if msg.get("role") == "tool":
                    content = msg.get("content", "")
                    output_type = classify_tool_output(content)
                    stub = summarize_tool_output(content, output_type)
                    if stub != content:
                        msg = {**msg, "content": stub}
                        summarized_count += 1
                compressed_middle.append(msg)
            middle = compressed_middle

        # Reassemble and sanitize tool pairs
        compressed = head + middle + tail
        compressed, fixes = sanitize_tool_pairs(compressed)

        # Build summary text for prompt injection (what was compressed)
        summary_parts = []
        if summarized_count > 0:
            summary_parts.append(
                f"{summarized_count} tool output(s) summarized in turns "
                f"{protect_start + 1}-{protect_end}"
            )

        return CompactionResult(
            messages=compressed,
            original_count=n,
            compressed_count=len(compressed),
            tool_pairs_fixed=fixes,
            tool_outputs_summarized=summarized_count,
            summary_text="; ".join(summary_parts),
        )

    def compute_summary_budget(self, middle_chars: int) -> int:
        """Compute token budget for LLM summarization of middle section.

        Args:
            middle_chars: Total characters in the middle (compressible) zone.

        Returns:
            Token budget for the summary.
        """
        estimated_tokens = middle_chars // CHARS_PER_TOKEN
        budget = int(estimated_tokens * self._config.summary_target_ratio)
        return max(MIN_SUMMARY_TOKENS, min(budget, MAX_SUMMARY_TOKENS))


# ---------------------------------------------------------------------------
# ORCH-FOLD-CACHE-1: session-keyed, prefix-preserving fold cache (HS-4 §3.6)
# ---------------------------------------------------------------------------

Summarizer = Callable[[list[dict[str, Any]]], str]


def estimate_message_tokens(messages: list[dict[str, Any]]) -> int:
    """Cheap char-based token estimate over message contents."""
    return sum(len(str(m.get("content") or "")) for m in messages) // CHARS_PER_TOKEN


def extractive_summarizer(messages: list[dict[str, Any]]) -> str:
    """Deterministic fallback summary: role + first line of each message."""
    lines = []
    for m in messages:
        first = str(m.get("content") or "").strip().split("\n", 1)[0][:120]
        lines.append(f"{m.get('role', '?')}: {first}")
    return "[folded history]\n" + "\n".join(lines)


def make_llm_summarizer(
    primitives_factory: Callable[[], Any],
    *,
    role: str = "worker",
    fallback: Summarizer = extractive_summarizer,
) -> Summarizer:
    """Summarizer backed by ``LLMPrimitives.llm_call`` (injectable factory).

    Falls back to the deterministic ``fallback`` when the factory returns None,
    raises, or the call raises / returns an empty summary. Failures are logged.
    """

    def _summarize(messages: list[dict[str, Any]]) -> str:
        try:
            primitives = primitives_factory()
            if primitives is None:
                return fallback(messages)
            transcript = "\n".join(
                f"{m.get('role', '?')}: {str(m.get('content') or '')[:1000]}" for m in messages
            )
            from src.security.control_token_neutraliser import apply_boundary_neutraliser

            transcript = apply_boundary_neutraliser(transcript, boundary="conversation_history")
            prompt = (
                "Summarize this earlier conversation history concisely, preserving "
                "decisions, facts and open tasks:\n" + transcript
            )
            if role in ("worker", "worker_general", "worker_summarize"):
                from src.api.routes.worker_fast_routing import llm_call_with_fast_worker_fallback

                text = llm_call_with_fast_worker_fallback(primitives, prompt, fallback_role=role)
            else:
                text = primitives.llm_call(prompt, role=role)
            if isinstance(text, str) and text.strip():
                return "[folded history]\n" + text.strip()
        except Exception as exc:
            logger.warning("llm fold summarizer failed (%s); using extractive fallback", type(exc).__name__)
        return fallback(messages)

    return _summarize


def _fingerprint(messages: list[dict[str, Any]]) -> str:
    return json.dumps(messages, sort_keys=True, ensure_ascii=False, default=str)


@dataclass
class FoldEntry:
    watermark: int  # number of original history messages folded into the prefix
    source_fingerprint: str  # canonical form of the original messages[:watermark]
    prefix_messages: list[dict[str, Any]]
    prefix_bytes: str  # canonical serialized folded prefix, re-emitted verbatim
    created: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class FoldOutcome:
    messages: list[dict[str, Any]]
    refolded: bool
    watermark: int
    post_fold_prompt_tokens: int


class SessionFoldCache:
    """Bounded LRU/TTL cache keyed by ``(x_session_id, fold_watermark)``.

    Between fold boundaries the byte-identical folded prefix is re-emitted so
    the llama-server KV prefix cache keeps hitting; a re-fold happens only when
    post-watermark growth reaches ``boundary_tokens`` (or the history diverged
    from what was folded). Failures are counted in ``failure_counts`` and
    re-raised -- never swallowed here.
    """

    def __init__(
        self,
        *,
        max_entries: int = 256,
        ttl_s: float = 3600.0,
        boundary_tokens: int = 2048,
        summarizer: Summarizer | None = None,
        config: CompressorConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max = max(1, max_entries)
        self._ttl = ttl_s
        self._boundary = max(1, boundary_tokens)
        self._summarizer = summarizer
        self._config = config or CompressorConfig()
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, int], FoldEntry] = OrderedDict()
        self._latest: dict[str, int] = {}
        self.failure_counts: dict[str, int] = {"total": 0}
        self.fold_count = 0
        self.reuse_count = 0

    def __len__(self) -> int:
        return len(self._entries)

    def set_summarizer(self, summarizer: Summarizer | None) -> None:
        self._summarizer = summarizer

    @property
    def has_summarizer(self) -> bool:
        return self._summarizer is not None

    def _evict_locked(self) -> None:
        now = self._clock()
        for key in [k for k, e in self._entries.items() if now - e.created > self._ttl]:
            self._drop_locked(key)
        while len(self._entries) > self._max:
            self._drop_locked(next(iter(self._entries)))

    def _drop_locked(self, key: tuple[str, int]) -> None:
        self._entries.pop(key, None)
        if self._latest.get(key[0]) == key[1]:
            self._latest.pop(key[0], None)

    def _fold(self, prefix: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cfg = self._config
        result = ContextCompressor(cfg).compress([dict(m) for m in prefix])
        folded = result.messages
        if self._summarizer is not None and len(folded) > cfg.protect_first_n + cfg.protect_last_n:
            start = align_boundary_forward(folded, min(cfg.protect_first_n, len(folded)))
            end = max(start, len(folded) - cfg.protect_last_n)
            if end > start:
                summary = self._summarizer(folded[start:end])
                folded = folded[:start] + [{"role": "system", "content": summary}] + folded[end:]
                folded, _ = sanitize_tool_pairs(folded)
        return folded

    def fold(self, session_id: str, messages: list[dict[str, Any]]) -> FoldOutcome:
        """Return prefix-stable folded messages for ``session_id``.

        Raises whatever the compressor/summarizer raises, after counting it.
        """
        n = len(messages)
        with self._lock:
            self._evict_locked()
            wm = self._latest.get(session_id)
            entry = self._entries.get((session_id, wm)) if wm is not None else None
        if entry is not None and (
            entry.watermark > n or _fingerprint(messages[: entry.watermark]) != entry.source_fingerprint
        ):
            entry = None  # history diverged from what was folded
        if entry is not None:
            tail = messages[entry.watermark:]
            if estimate_message_tokens(tail) < self._boundary:
                with self._lock:
                    self.reuse_count += 1
                    self._entries.move_to_end((session_id, entry.watermark))
                out = json.loads(entry.prefix_bytes) + [dict(m) for m in tail]
                return FoldOutcome(out, False, entry.watermark, estimate_message_tokens(out))
        try:
            new_wm = max(0, n - self._config.protect_last_n)
            new_wm = align_boundary_forward(messages, new_wm) if new_wm else 0
            if new_wm <= 0 or new_wm > n:
                new_wm = n
            prefix = self._fold(messages[:new_wm])
            prefix_bytes = json.dumps(prefix, sort_keys=True, ensure_ascii=False, default=str)
        except Exception as exc:
            with self._lock:
                self.failure_counts["total"] += 1
                name = type(exc).__name__
                self.failure_counts[name] = self.failure_counts.get(name, 0) + 1
            logger.error("session_fold_cache fold FAILED session=%s exc_type=%s detail=%s",
                         session_id, type(exc).__name__, exc)
            raise
        new_entry = FoldEntry(new_wm, _fingerprint(messages[:new_wm]), prefix, prefix_bytes, self._clock())
        with self._lock:
            old = self._latest.get(session_id)
            if old is not None and old != new_wm:
                self._entries.pop((session_id, old), None)
            self._entries[(session_id, new_wm)] = new_entry
            self._latest[session_id] = new_wm
            self.fold_count += 1
            self._evict_locked()
        out = json.loads(prefix_bytes) + [dict(m) for m in messages[new_wm:]]
        return FoldOutcome(out, True, new_wm, estimate_message_tokens(out))


_SESSION_FOLD_CACHE: SessionFoldCache | None = None
_SESSION_FOLD_CACHE_LOCK = threading.Lock()


def get_session_fold_cache() -> SessionFoldCache:
    global _SESSION_FOLD_CACHE
    with _SESSION_FOLD_CACHE_LOCK:
        if _SESSION_FOLD_CACHE is None:
            _SESSION_FOLD_CACHE = SessionFoldCache()
        return _SESSION_FOLD_CACHE
