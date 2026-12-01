"""File-backed spill and solution-artifact helpers for graph execution."""

from __future__ import annotations

import hashlib
import logging
import os

from src.graph.state import TaskState

log = logging.getLogger(__name__)


def _solution_file_path(state: TaskState) -> str:
    """Return the path for the persisted solution file.

    When a task-root is active, anchor the solution file INSIDE it. This path is shown to the
    model in its prompt (``solution_file=``); if it points outside the task-root (the old
    hardcoded ``/mnt/raid0/llm/tmp``), the model copies that prefix and writes its task edits
    there too — which file_write_safe rejects (outside the task-root) → silent no-op → the
    model re-emits the same write every turn until timeout. Keeping it task-root-relative makes
    the model's anchor match where its writes must land. (No-op in prod: task-root inactive.)
    """
    task_id = state.task_id or "scratch"
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in task_id)[:80]
    from src.repl_environment.task_root import get_task_root, request_scope, task_root_active
    if request_scope() is not None:
        # INF-78 OAB-1: a per-request task_root is the CALLER's git worktree (one AutoKernel
        # lane per candidate); the orchestrator never drops its own artifact into it — every
        # REPL turn persists here, which would dirty the candidate (and edit_mode='none' may not
        # write at all). The model edits task files by their own paths, not via this anchor.
        return f"/mnt/raid0/llm/tmp/{safe_id}_solution.py"
    if task_root_active():
        return str(get_task_root() / f"{safe_id}_solution.py")
    return f"/mnt/raid0/llm/tmp/{safe_id}_solution.py"


def _persist_solution_file(state: TaskState, code: str) -> None:
    """Write the model's current code to a file for incremental editing."""
    if not code or not code.strip():
        return
    stripped = code.strip()
    if stripped.startswith("FINAL(") and "\n" not in stripped:
        return
    try:
        path = _solution_file_path(state)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
    except Exception as e:
        log.debug("Failed to persist solution file: %s", e)


SPILL_DIR = "/mnt/raid0/llm/tmp"
_SPILL_HASH_CHARS = 16
_SPILL_MIN_BODY = 200


def _spill_file_path(text: str, label: str, state: TaskState, *, repl=None) -> str:
    """Content-addressed spill path: ``{task}_{label}_{sha256[:16]}.txt``.

    The name is a function of the content, so a pointer already emitted into a
    transcript can never be silently re-pointed at different bytes by a later
    spill (the old ``{task}_{label}_t{turn}`` name was reopened with "w" on every
    re-run of the same task/turn). Identical output spills once. Files written
    under the old scheme are never touched, so their pointers keep resolving.
    """
    task_id = state.task_id or "scratch"
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in task_id)[:80]
    safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:40]
    digest = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
    if getattr(repl, "task_id", None) == state.task_id and getattr(repl, "_session_artifact_dir", None):
        return str(repl._session_artifact_dir / f"{safe_label}_{digest[:_SPILL_HASH_CHARS]}.txt")
    nonce = getattr(repl, "_session_artifact_nonce", "") if getattr(repl, "task_id", None) == state.task_id else ""
    prefix = f"{nonce}_" if nonce else ""
    return f"{SPILL_DIR}/{prefix}{safe_id}_{safe_label}_{digest[:_SPILL_HASH_CHARS]}.txt"


def _write_spill_file(path: str, text: str) -> None:
    """Write *text* to *path* atomically; an existing file (same content by name) is kept."""
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _note_trajectory_spill(state: TaskState, spill_path: str, text: str, label: str) -> None:
    """TOC-SP-6: record the spill in the trajectory artifact (flag-off no-op, never raises)."""
    try:
        from src.graph import trajectory_artifact

        trajectory_artifact.note_spill(state, spill_path, text, label)
    except Exception:
        pass


def _verbatim_span_origin(
    text: str, label: str, state: TaskState, *, repl=None,
) -> tuple[str, int] | None:
    """Return ``(history_log_path, output_byte_offset)`` if *text* matches a recorded verbatim turn."""
    if label != "output":
        return None
    from src.repl_environment.history_search import can_advertise_verbatim_log

    if not can_advertise_verbatim_log(state, repl):
        return None
    turns = getattr(state, "history_turns", None) or ()
    text_bytes = text.encode("utf-8")
    try:
        with open(state.history_log_path, "rb") as handle:
            raw_bytes = handle.read()
    except OSError:
        return None
    for turn in reversed(turns):
        if turn.get("output") == text and "output_byte_offset" in turn:
            base_off = int(turn["output_byte_offset"])
            if raw_bytes[base_off : base_off + len(text_bytes)] == text_bytes:
                return state.history_log_path, base_off
    return None


def _spill_if_truncated(
    text: str, max_chars: int, label: str, state: TaskState, *, repl=None,
) -> str:
    """Return a head + tail excerpt of *text* with an exact-recall pointer if it exceeds *max_chars*.

    The full text is spilled to a content-addressed file. The excerpt keeps the
    head AND the tail (failure evidence usually lives at the end of a log), and
    the marker between them is an executable ``peek(n, file_path=..., offset=k)``
    call (or byte-addressed ``peek(file_path=..., offset=b, length=l)`` into the
    verbatim log / spill artifact when ``session_log_verbatim`` is enabled) that
    returns exactly the omitted span. The whole result fits within *max_chars*
    whenever *max_chars* leaves room for the marker, so a downstream truncation
    cannot clip the pointer.
    """
    if len(text) <= max_chars:
        return text
    from src.features import features

    flags = features()
    if not flags.output_spill_to_file:
        return text
    spill_path = _spill_file_path(text, label, state, repl=repl)
    try:
        _write_spill_file(spill_path, text)
        register = getattr(repl, "_register_session_artifact", None)
        if callable(register):
            register(spill_path, state.task_id)
        _note_trajectory_spill(state, spill_path, text, label)

        if getattr(flags, "session_log_verbatim", False) is True:
            from src.repl_environment.history_search import recovery_pointer

            origin = _verbatim_span_origin(text, label, state, repl=repl)
            target_path, base_byte_offset = origin if origin is not None else (spill_path, 0)
            total_text_bytes = len(text.encode("utf-8"))

            def _byte_marker(omitted: int, byte_offset: int, byte_length: int) -> str:
                return (
                    f"\n[... {omitted} of {len(text)} chars truncated; exact {label} span: "
                    f"{recovery_pointer(target_path, byte_offset, byte_length)}]\n"
                )

            reserve = len(
                _byte_marker(len(text), base_byte_offset + total_text_bytes, total_text_bytes)
            )
            body = max(_SPILL_MIN_BODY, max_chars - reserve)
            body = min(body, len(text) - 1)
            tail_len = body // 4
            head_len = body - tail_len
            tail_start = len(text) - tail_len
            omitted = tail_start - head_len
            tail = text[tail_start:] if tail_len else ""
            span_byte_offset = base_byte_offset + len(text[:head_len].encode("utf-8"))
            span_byte_length = len(text[head_len:tail_start].encode("utf-8"))
            return text[:head_len] + _byte_marker(omitted, span_byte_offset, span_byte_length) + tail

        def _marker(omitted: int, start: int) -> str:
            return (
                f"\n[... {omitted} of {len(text)} chars truncated; exact {label} span: "
                f'peek({omitted}, file_path="{spill_path}", offset={start})]\n'
            )

        # Size the marker with worst-case digit widths, then split the body 3:1 head:tail.
        reserve = len(_marker(len(text), len(text)))
        body = max(_SPILL_MIN_BODY, max_chars - reserve)
        body = min(body, len(text) - 1)
        tail_len = body // 4
        head_len = body - tail_len
        tail_start = len(text) - tail_len
        omitted = tail_start - head_len
        tail = text[tail_start:] if tail_len else ""
        return text[:head_len] + _marker(omitted, head_len) + tail
    except Exception as e:
        log.debug("Failed to spill %s to file: %s", label, e)
        return text
