#!/usr/bin/env python3
"""First-class one-shot edit transaction for coding tasks (flag-gated, default-OFF).

Diagnosis 2026-05-27 (handoffs/active/multi-file-coding-completion-capability.md): the coding role
(Qwen3.6-35B-A3B) produces correct final file states in ONE shot (one-shot ablation: 5/5 on the same
tasks+verifiers the REPL/BEP loop fails) but cannot reliably navigate the multi-turn REPL
read->peek->edit->FINAL controller loop. This module bypasses that loop for ROUTINE FILE EDITS:

    assemble workspace files  ->  ask the model ONCE for the complete new files
      ->  apply transactionally (snapshot -> write/delete -> self-check -> promote OR rollback)
      ->  auto-finalize on success.

The REPL stays for exploratory computation; this is only for routine file edits. Gated on
ORCHESTRATOR_EDIT_TRANSACTION=1 (default off => no production behavior change).
"""
from __future__ import annotations

import difflib
import errno
import hashlib
import ipaddress
import json
import os
import re
import shutil
import stat
import tempfile
import threading
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

# Safety caps on how much the model is shown / can rewrite in ONE transaction when target_files is
# not explicitly scoped (review finding 2026-05-27). Generous but bounded — prevents an unscoped
# whole-repo root from silently producing a giant prompt + wide rewrite surface. Callers can pass
# explicit target_files or raise the caps for larger scopes.
DEFAULT_MAX_FILES = 50
DEFAULT_MAX_BYTES = 400_000


class EditScopeError(Exception):
    """Assembled edit context exceeds the file/byte caps — fail-closed (no model call, no writes)."""

# Full-file replacement is the proven-easy shape (ablation 5/5). The fenced-block form is a fallback
# in case the model emits markdown despite the instructions.
_FILE_RE = re.compile(r"<<<FILE:\s*(.+?)>>>\n(.*?)\n<<<END>>>", re.DOTALL)
_FILE_HEADER_RE = re.compile(r"<<<FILE:\s*(.+?)>>>\n")
_DELETE_RE = re.compile(r"<<<DELETE:\s*(.+?)>>>")
_FENCE_RE = re.compile(r"###\s*(?:FILE[:\s]+)?(\S+\.\w+)\s*\n```[a-zA-Z0-9]*\n(.*?)```", re.DOTALL)

EDIT_INSTRUCTIONS = (
    "\n\nReturn the COMPLETE final content of EVERY file that should exist after your change, "
    "each in exactly this format and nothing else:\n"
    "<<<FILE: relative/path>>>\n<full file content>\n<<<END>>>\n"
    "To delete a file: <<<DELETE: relative/path>>>. Output only these blocks; do not explain."
)

# TD-21.21: a GBNF grammar was evaluated for this delimiter protocol and REJECTED — see
# handoffs/active/typed-decision-plane.md TD-21.21 and the commit message for the full evidence
# chain (llama.cpp grammars/README.md has no "any text until this literal" primitive: character
# negation is single-char only, and TOKEN negation (`!<<<END>>>`) requires the marker to tokenize
# to exactly one vocab token, which a 9-character ASCII literal will not). A hand-built
# any-text-except-this-substring grammar is exactly the repetition-heavy shape the same README's
# Troubleshooting section warns causes "extremely slow sampling" over a whole-file body that can
# run to DEFAULT_MAX_BYTES. Decisively: this file's OWN content (this docstring's neighbors,
# `_FILE_RE`, `EDIT_INSTRUCTIONS`) legitimately contains the literal substring "<<<END>>>", and
# git conflict markers / diff patches / template placeholders commonly contain "<<<" generally —
# a grammar that forbids or specially interprets that substring inside file content would mangle
# the correct rewrite of exactly the files most likely to need one. So: no grammar on this call;
# the recovery below is a deterministic finish-reason-gated fix instead.

# finish_reason / stop_type vocabulary this module treats as authoritative, sourced from the two
# backend lanes `src/backends/llama_server.py` reports through `_last_inference_meta["completion_reason"]`
# (see `src/llm_primitives/inference.py`): the native `/completion` lane's llama.cpp `stop_type`
# (`tools/server/server-task.cpp` `stop_type_to_str`: "eos" | "word" | "limit" | "none") and the
# `/v1/chat/completions` OpenAI-shape `finish_reason` ("stop" | "length" | "tool_calls" | ...).
# "limit"/"length" are UNAMBIGUOUS length-budget cutoffs. "eos"/"stop"/"word" are the model choosing
# to end the turn on its own. Anything else (exceptions, timeouts, the empty string a caller that
# has not wired finish-reason reporting will pass) is treated as UNKNOWN, never as a natural stop —
# only a POSITIVE match on the natural-stop set unlocks the implicit-close recovery below.
_TRUNCATED_FINISH_REASONS = frozenset({"length", "limit"})
_NATURAL_STOP_FINISH_REASONS = frozenset({"stop", "eos", "word"})

#: Keyed by outcome name; per-reason counter for `parse_edit_response`'s decision on the LAST file
#: block (TD-21.21: "make the outcome counted ... rather than a bare ok=False"). Mirrors
#: `src.structured_output.repair.STRUCTURED_OUTPUT_REPAIR_COUNTS`.
EDIT_TRANSACTION_OUTCOME_COUNTS: dict[str, int] = {}
_outcome_counts_lock = threading.Lock()


def _record_outcome(outcome: str) -> None:
    with _outcome_counts_lock:
        EDIT_TRANSACTION_OUTCOME_COUNTS[outcome] = EDIT_TRANSACTION_OUTCOME_COUNTS.get(outcome, 0) + 1


def reset_outcome_counts_for_tests() -> None:
    """Test-only: clear the module-level counter between test cases."""
    with _outcome_counts_lock:
        EDIT_TRANSACTION_OUTCOME_COUNTS.clear()


def _closed_file_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _FILE_RE.finditer(text)]


def _trailing_unclosed_file(text: str) -> tuple[str, int, bool] | None:
    """Find a genuinely-open trailing `<<<FILE: path>>>` header: one with no matching
    `<<<END>>>` anywhere after it, that is not itself just decoy text sitting inside an
    already-closed block's body (e.g. this very file's own `_FILE_RE`/`EDIT_INSTRUCTIONS`
    source, which contains the literal header/END strings as data, not structure — a header
    match whose start falls inside a CLOSED span is never structural and is ignored).

    Returns `(path, body_start_offset, recovery_eligible)`, or `None` if there is no
    structurally-open trailing header at all (the ordinary "clean" case). `recovery_eligible`
    is `False` when a `<<<DELETE:>>>` follows the open header — the protocol having moved on to
    a delete without closing the file is a different, more ambiguous anomaly than a plain
    trailing cutoff, so it is never auto-closed regardless of `finish_reason`, only counted.
    """
    closed = _closed_file_spans(text)

    def _inside_closed(pos: int) -> bool:
        return any(start <= pos < end for start, end in closed)

    headers = [m for m in _FILE_HEADER_RE.finditer(text) if not _inside_closed(m.start())]
    if not headers:
        return None
    last = headers[-1]
    if any(start == last.start() for start, _end in closed):
        return None  # the last structural header IS closed -- nothing to recover
    body_start = last.end()
    recovery_eligible = _DELETE_RE.search(text, body_start) is None
    return last.group(1).strip(), body_start, recovery_eligible


def edit_transaction_enabled() -> bool:
    """Flag gate. Default-off so the production coding path is unchanged until validated."""
    return os.environ.get("ORCHESTRATOR_EDIT_TRANSACTION") == "1"


def _safe_join(root: Path, rel: str) -> Path | None:
    """Resolve a model-supplied path UNDER root, preserving nested dirs; reject absolute/.. escapes."""
    root = Path(root).resolve()
    p = (root / rel).resolve()
    try:
        p.relative_to(root)
    except ValueError:
        return None
    return p


def _explicit_target_paths(root: Path, target_files: list[str]) -> list[tuple[str, Path]]:
    """Normalize an explicit target-file list into deterministic, safe, root-relative paths."""
    root = Path(root).resolve()
    seen: set[str] = set()
    out: list[tuple[str, Path]] = []
    for rel in target_files:
        p = _safe_join(root, rel)
        if p is None:
            raise EditScopeError(f"unsafe target file rejected: {rel}")
        if not p.is_file():
            continue
        canon = str(p.relative_to(root))
        if canon in seen:
            continue
        seen.add(canon)
        out.append((canon, p))
    out.sort(key=lambda item: item[0])
    return out


def parse_edit_response(
    text: str | None,
    *,
    finish_reason: str = "",
    diagnostics: dict[str, Any] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Parse the model's one-shot output into {relpath: full_content} + [deletes].

    `finish_reason` is the backend's own stop signal for THIS generation (see
    `_TRUNCATED_FINISH_REASONS` / `_NATURAL_STOP_FINISH_REASONS` above for the vocabulary and its
    provenance). It is the only way to tell a genuinely truncated last file (never safe to write —
    a length cutoff can land mid-token, mid-line, anywhere) from a model that had already finished
    the file and simply forgot the closing `<<<END>>>` boilerplate (safe to close deterministically:
    the content itself is not invented, only the missing delimiter is supplied).

    Before TD-21.21 an unclosed trailing block was always silently dropped (never written — correct
    for a length cutoff, but ALSO true, and wasteful, for a plain missing marker). Now:

      - closed blocks parse exactly as before, unconditionally;
      - a genuinely open trailing block, when `finish_reason` confirms a NATURAL stop, is closed at
        end-of-text and written (`"recovered_unclosed_trailing_file"`);
      - the same open trailing block, when `finish_reason` confirms a LENGTH cutoff, is dropped,
        same as before, but now the drop is COUNTED with its specific reason
        (`"truncated_trailing_file_dropped"`) instead of surfacing as a bare `ok=False`;
      - an open trailing block with an unknown/missing `finish_reason` stays fail-closed exactly as
        before (`"unclosed_trailing_file_ambiguous"`) -- a caller that has not wired finish-reason
        reporting sees IDENTICAL behavior to pre-TD-21.21, only now visible in
        `EDIT_TRANSACTION_OUTCOME_COUNTS`.

    When `diagnostics` is given, sets `diagnostics["outcome"]` to the same string that was counted.
    Never invents file content; the recovered body is exactly the model's own trailing text (minus
    the single structural newline the `\\n<<<END>>>` delimiter itself would have consumed).
    """
    text = text or ""
    files = {m.group(1).strip(): m.group(2) for m in _FILE_RE.finditer(text)}
    outcome = "clean"
    trailing = _trailing_unclosed_file(text)
    if trailing is not None:
        path, body_start, recovery_eligible = trailing
        if recovery_eligible and finish_reason in _NATURAL_STOP_FINISH_REASONS:
            body = text[body_start:]
            if body.endswith("\n"):
                body = body[:-1]
            files[path] = body
            outcome = "recovered_unclosed_trailing_file"
        elif recovery_eligible and finish_reason in _TRUNCATED_FINISH_REASONS:
            outcome = "truncated_trailing_file_dropped"
        else:
            outcome = "unclosed_trailing_file_ambiguous"
    if not files:  # fallback: '### path\n```...```'
        fenced = {m.group(1).strip(): m.group(2) for m in _FENCE_RE.finditer(text)}
        if fenced:
            files = fenced
            if outcome == "clean":
                outcome = "fence_fallback"
    deletes = [d.strip() for d in _DELETE_RE.findall(text)]
    if not files and not deletes and outcome == "clean":
        outcome = "no_blocks"
    if diagnostics is not None:
        diagnostics["outcome"] = outcome
    _record_outcome(outcome)
    return files, deletes


def assemble_context(root: Path | str, target_files: list[str] | None = None, *,
                     max_files: int = DEFAULT_MAX_FILES, max_bytes: int = DEFAULT_MAX_BYTES
                     ) -> dict[str, str]:
    """Gather current file contents to give the model. Explicit target_files if known, else all
    non-.git files under root. Fail-closed (raise EditScopeError) if the result exceeds the
    file/byte caps, so an unscoped whole-repo root can't silently produce a giant prompt / wide
    rewrite surface."""
    root = Path(root)
    if target_files:
        safe = _explicit_target_paths(root, target_files)
    else:
        names = [str(p.relative_to(root)) for p in sorted(root.rglob("*"))
                 if p.is_file() and ".git" not in p.parts]
        safe = [(rel, p) for rel in names if (p := _safe_join(root, rel)) is not None and p.is_file()]
    # Bound the scope BEFORE reading any content (review #2): resolve + count candidates, then
    # sum stat().st_size, failing closed early so a huge scoped root never loads oversized content
    # into memory. Only after the caps pass do we read file bodies.
    if len(safe) > max_files:
        raise EditScopeError(
            f"edit scope too large: {len(safe)} file(s) exceeds cap ({max_files}) "
            f"— pass explicit target_files or raise the cap."
        )
    total = 0
    for _rel, p in safe:
        try:
            total += p.stat().st_size
        except OSError:
            continue
        if total > max_bytes:
            raise EditScopeError(
                f"edit scope too large: >{max_bytes} bytes (by stat) "
                f"— pass explicit target_files or raise the cap."
            )
    out: dict[str, str] = {}
    for rel, p in safe:
        try:
            out[rel] = p.read_text()
        except Exception:
            continue
    return out


def build_edit_prompt(task_prompt: str, files: dict[str, str]) -> str:
    parts = [task_prompt.strip(), ""]
    if files:
        parts.append("Current file contents:")
        for rel, content in files.items():
            parts.append(f"\n--- {rel} ---\n{content}")
    parts.append(EDIT_INSTRUCTIONS)
    return "\n".join(parts)


@dataclass
class EditResult:
    ok: bool
    written: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    error: str = ""
    summary: str = ""
    consult_events: list[dict[str, Any]] = field(default_factory=list)
    parse_outcome: str = ""
    staged: list[str] = field(default_factory=list)
    proposal: RetainedProposal | None = None
    commit_verdict: CommitGateVerdict | None = None
    change_summary: str = ""


Verifier = Callable[[Path], bool | tuple[bool, str] | None]
ReviewBeforeCommit = Callable[[str], tuple[dict[str, Any], dict[str, Any]]]
ReviewBeforeCommitGate = Callable[[dict[str, Any]], bool | tuple[bool, list[str] | tuple[str, ...]] | dict[str, Any]]


def _run_verifier(verify_fn: Verifier | None, root: Path) -> None:
    if verify_fn is None:
        return
    verdict = verify_fn(root)
    if verdict is None or verdict is True:
        return
    if verdict is False:
        raise RuntimeError("functional verifier failed")
    ok, detail = verdict
    if not ok:
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(f"functional verifier failed{suffix}")


def apply_edit_transaction(
    root: Path | str,
    files: dict[str, str],
    deletes: list[str],
    self_check: bool = True,
    verify_fn: Verifier | None = None,
    *,
    permission_plan: PermissionPlan | None = None,
    egress_tracker: EgressTaintTracker | None = None,
    stage_retained: bool = False,
    staging_root: Path | str | None = None,
    fail_on_taint: bool = False,
) -> EditResult:
    """Transactional apply: snapshot affected paths -> write/delete -> syntax self-check
    (compile(), no __pycache__ side effects) -> optional functional verifier -> promote
    (keep) or ROLLBACK (restore snapshot) on any failure. All-or-nothing for planned paths.

    When ``features().shepherd_edit_confinement`` is OFF (default), callers passing no
    Shepherd keyword arguments take the exact legacy path (byte-identical); passing
    explicit Shepherd kwargs while the flag is OFF fails closed.

    When ``features().shepherd_edit_confinement`` is ON, deterministic filesystem
    confinement (symlink/inode/hardlink/cross-device/readonly refusal via ``O_NOFOLLOW``
    dir-fd traversal), egress taint enforcement, and the commit-time verification gate
    run strictly outside neural routing. With ``stage_retained=True``, edits land in an
    isolated non-destructive ``RetainedProposal`` without mutating ``root``.
    """
    shepherd_requested = (
        permission_plan is not None
        or egress_tracker is not None
        or stage_retained
        or staging_root is not None
        or fail_on_taint
    )
    if shepherd_edit_confinement_enabled():
        return _apply_edit_transaction_shepherd(
            root,
            files,
            deletes,
            self_check=self_check,
            verify_fn=verify_fn,
            permission_plan=permission_plan,
            egress_tracker=egress_tracker,
            stage_retained=stage_retained,
            staging_root=staging_root,
            fail_on_taint=fail_on_taint,
        )
    if shepherd_requested:
        return EditResult(
            ok=False,
            error="ShepherdFeatureDisabledError: shepherd_edit_confinement feature flag is disabled",
        )

    root = Path(root)
    rejected: list[str] = []
    plan_write: dict[Path, str] = {}
    for rel, content in files.items():
        p = _safe_join(root, rel)
        (plan_write.__setitem__(p, content) if p is not None else rejected.append(rel))
    plan_del: list[Path] = []
    for d in deletes:
        p = _safe_join(root, d)
        (plan_del.append(p) if p is not None else rejected.append(d))
    if rejected:
        # Any unsafe (escape/absolute) path aborts the WHOLE transaction — fail-closed, nothing
        # written. Preserves the all-or-nothing safety claim for an agent-facing edit surface.
        return EditResult(ok=False, rejected=rejected,
                          error=f"unsafe path(s) rejected — transaction aborted: {rejected}")
    if not plan_write and not plan_del:
        return EditResult(ok=False, rejected=rejected, error="no valid file blocks parsed from model output")

    snapshot: dict[Path, tuple[bool, str | None]] = {}
    for p in list(plan_write) + plan_del:
        snapshot[p] = (p.exists(), p.read_text() if p.exists() else None)

    def rollback() -> None:
        for p, (existed, content) in snapshot.items():
            if existed:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content)  # type: ignore[arg-type]
            elif p.exists():
                p.unlink()

    try:
        for p, content in plan_write.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)
        for p in plan_del:
            if p.exists():
                p.unlink()
        if self_check:
            for p in plan_write:
                if p.suffix == ".py":
                    # syntax-only check WITHOUT __pycache__/*.pyc side effects (snapshot/rollback
                    # only tracks planned paths). compile() raises SyntaxError on bad input.
                    compile(plan_write[p], str(p), "exec")
        _run_verifier(verify_fn, root.resolve())
    except Exception as e:  # syntax error, IO error, etc. -> atomic rollback
        rollback()
        return EditResult(ok=False, rejected=rejected, error=f"{type(e).__name__}: {e}")

    from src.repl_environment.edit_receipts import describe_edits

    deleted_paths = set(plan_del)
    return EditResult(
        ok=True,
        written=[str(p.relative_to(root.resolve())) for p in plan_write],
        deleted=[str(p.relative_to(root.resolve())) for p in plan_del],
        rejected=rejected,
        change_summary=describe_edits(
            (str(p.relative_to(root.resolve())), old, None if p in deleted_paths else plan_write[p])
            for p, (_, old) in snapshot.items()
        ),
        summary=f"edit transaction applied: {len(plan_write)} write(s), {len(plan_del)} delete(s)",
    )


def _draft_review_context(
    task_prompt: str,
    files_ctx: dict[str, str],
    raw_model_output: str,
    files: dict[str, str],
    deletes: list[str],
) -> str:
    """Compact context sent to an optional review-before-commit consult."""
    touched = sorted(set(files) | set(deletes))
    current_paths = sorted(files_ctx)
    return (
        f"Task:\n{task_prompt.strip()}\n\n"
        f"Current target files: {', '.join(current_paths) or '(none)'}\n"
        f"Draft touched paths: {', '.join(touched) or '(none)'}\n"
        f"Delete paths: {', '.join(sorted(deletes)) or '(none)'}\n\n"
        "Raw draft output:\n"
        f"{raw_model_output[:12000]}"
    )


def _coerce_confidence(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _advisory_requests_rerun(advisory: dict[str, Any]) -> bool:
    blocking = advisory.get("blocking_issues")
    return (
        isinstance(blocking, list)
        and any(str(item).strip() for item in blocking)
        and _coerce_confidence(advisory.get("confidence")) >= 0.6
    )


def _format_advisory_for_rerun(advisory: dict[str, Any]) -> str:
    lines = ["Architect review before commit found blocking issues."]
    for key in ("blocking_issues", "risks", "do_not_do"):
        values = advisory.get(key)
        if isinstance(values, list) and values:
            joined = "; ".join(str(item).strip() for item in values if str(item).strip())
            if joined:
                lines.append(f"{key}: {joined}")
    recommended_delta = str(advisory.get("recommended_delta") or "").strip()
    if recommended_delta:
        lines.append(f"recommended_delta: {recommended_delta}")
    return "\n".join(lines)


def _review_gate_decision(
    review_before_commit_gate: ReviewBeforeCommitGate | None,
    context: dict[str, Any],
) -> tuple[bool, list[str]]:
    if review_before_commit_gate is None:
        return True, []
    decision = review_before_commit_gate(context)
    if isinstance(decision, bool):
        return decision, []
    if isinstance(decision, tuple):
        enabled, reasons = decision
        return bool(enabled), [str(reason) for reason in reasons]
    if isinstance(decision, dict):
        reasons = decision.get("reasons", ())
        if not isinstance(reasons, (list, tuple)):
            reasons = [reasons]
        return bool(decision.get("enabled")), [str(reason) for reason in reasons]
    return bool(decision), []


def run_edit_transaction(
    llm_call: Callable[[str], str],
    task_prompt: str,
    root: Path | str,
    target_files: list[str] | None = None,
    self_check: bool = True,
    verify_fn: Verifier | None = None,
    review_before_commit: ReviewBeforeCommit | None = None,
    enable_review_before_commit: bool = False,
    review_before_commit_gate: ReviewBeforeCommitGate | None = None,
    get_finish_reason: Callable[[], str] | None = None,
    *,
    permission_plan: PermissionPlan | None = None,
    egress_tracker: EgressTaintTracker | None = None,
    stage_retained: bool = False,
    staging_root: Path | str | None = None,
    fail_on_taint: bool = False,
    evidence_requirements: Sequence[dict[str, Any]] | None = None,
    evidence_observations: dict[str, str | bytes] | None = None,
) -> tuple[EditResult, str]:
    """End-to-end: assemble -> one-shot prompt -> single model call -> parse -> transactional apply.
    `llm_call` is any prompt->text callable (orchestrator primitives, or a direct chat client).
    `get_finish_reason` is an optional zero-arg callable a caller wires to read back the finish/stop
    reason of the MOST RECENT `llm_call` invocation (the same side-channel idiom as
    `primitives._last_inference_meta["completion_reason"]`, e.g.
    `src/typed_decisions/measure.py:_last_inference_meta`) -- it drives the TD-21.21 recovery in
    `parse_edit_response` for a trailing unclosed `<<<FILE:>>>` block. Omitting it is safe and
    behavior-preserving: an unclosed trailing block then stays fail-closed exactly as before
    TD-21.21 (counted as `"unclosed_trailing_file_ambiguous"` rather than silently dropped).
    Returns (EditResult, raw_model_output). The caller auto-finalizes (FINAL) on result.ok."""
    shepherd_kwargs: dict[str, Any] = {}
    if (
        permission_plan is not None
        or egress_tracker is not None
        or stage_retained
        or staging_root is not None
        or fail_on_taint
    ):
        if not shepherd_edit_confinement_enabled():
            return (
                EditResult(
                    ok=False,
                    error="ShepherdFeatureDisabledError: shepherd_edit_confinement feature flag is disabled",
                ),
                "",
            )
        shepherd_kwargs = {
            "permission_plan": permission_plan,
            "egress_tracker": egress_tracker,
            "stage_retained": stage_retained,
            "staging_root": staging_root,
            "fail_on_taint": fail_on_taint,
        }
    if evidence_requirements is not None and evidence_gate_enabled():
        ev_ok, ev_problems = check_completion_evidence(
            evidence_requirements, evidence_observations or {}, enabled=True
        )
        if not ev_ok:  # fail-closed before any model call or write
            return EditResult(
                ok=False, error="EvidenceGateError: " + "; ".join(ev_problems)
            ), ""
    try:
        files_ctx = assemble_context(root, target_files)
    except EditScopeError as e:
        return EditResult(ok=False, error=str(e)), ""  # fail-closed: no model call, no writes
    if egress_tracker is not None and shepherd_edit_confinement_enabled():
        canon_root = Path(os.path.realpath(str(root)))
        for rel, body in files_ctx.items():
            egress_tracker.record_file_open(canon_root / rel, content_preview=body)
    raw = llm_call(build_edit_prompt(task_prompt, files_ctx)) or ""
    parse_diag: dict[str, Any] = {}
    new_files, deletes = parse_edit_response(
        raw, finish_reason=(get_finish_reason() if get_finish_reason is not None else ""),
        diagnostics=parse_diag,
    )
    consult_events: list[dict[str, Any]] = []
    if enable_review_before_commit and review_before_commit is not None:
        gate_context = {
            "task_prompt": task_prompt,
            "current_paths": sorted(files_ctx),
            "draft_paths": sorted(new_files),
            "delete_paths": sorted(deletes),
            "raw_model_output": raw,
        }
        consult_allowed, gate_reasons = _review_gate_decision(review_before_commit_gate, gate_context)
        if not consult_allowed:
            consult_events.append(
                {
                    "interaction_type": "consult",
                    "skill": "review_before_commit",
                    "success": True,
                    "skipped": True,
                    "reason": "targeted_gate_skip",
                    "gate_reasons": gate_reasons,
                }
            )
            result = apply_edit_transaction(
                root,
                new_files,
                deletes,
                self_check=self_check,
                verify_fn=verify_fn,
                **shepherd_kwargs,
            )
            result.consult_events.extend(consult_events)
            result.parse_outcome = parse_diag.get("outcome", "")
            return result, raw
        review_context = _draft_review_context(
            task_prompt,
            files_ctx,
            raw,
            new_files,
            deletes,
        )
        try:
            advisory, stats = review_before_commit(review_context)
        except Exception as exc:
            event = {
                "interaction_type": "consult",
                "skill": "review_before_commit",
                "success": False,
                "reason": getattr(exc, "reason", type(exc).__name__),
            }
            if review_before_commit_gate is not None:
                event["gate_reasons"] = gate_reasons
            consult_events.append(event)
        else:
            rerun = _advisory_requests_rerun(advisory)
            event = {
                "interaction_type": "consult",
                "skill": "review_before_commit",
                "success": True,
                "rerun_requested": rerun,
                **dict(stats or {}),
            }
            if review_before_commit_gate is not None:
                event["gate_reasons"] = gate_reasons
            consult_events.append(event)
            if rerun:
                rerun_prompt = (
                    f"{task_prompt.strip()}\n\n"
                    f"{_format_advisory_for_rerun(advisory)}"
                )
                raw = llm_call(build_edit_prompt(rerun_prompt, files_ctx)) or ""
                parse_diag = {}
                new_files, deletes = parse_edit_response(
                    raw,
                    finish_reason=(get_finish_reason() if get_finish_reason is not None else ""),
                    diagnostics=parse_diag,
                )
    result = apply_edit_transaction(
        root,
        new_files,
        deletes,
        self_check=self_check,
        verify_fn=verify_fn,
        **shepherd_kwargs,
    )
    result.consult_events.extend(consult_events)
    result.parse_outcome = parse_diag.get("outcome", "")
    return result, raw


# =============================================================================
# HARNESS-SHEPHERD-PERM-AND-CRO-1: Deterministic Filesystem Confinement,
# Network Egress Taint Enforcement, Commit-Time Verification Gate, and
# Non-Destructive Retained-Proposal Staging with Three-Way Merge.
#
# Strictly behind ``features().shepherd_edit_confinement`` (default False).
# Strictly OUTSIDE neural routing: never delegates confinement, taint, or
# commit-time authorization to any LLM, typed_decisions lane, or Venn head.
# Requires NO BranchFS kernel >= 6.9 FOPEN_PASSTHROUGH and duplicates NO event
# stores.
# =============================================================================

JAIL_MONITOR = "syscall_jail"
EGRESS_MONITOR = "egress_taint_monitor"
CARRIER_MONITOR = "carrier_check_at_commit"
ALLOWED_DETERMINISTIC_MONITORS: frozenset[str] = frozenset(
    {JAIL_MONITOR, EGRESS_MONITOR, CARRIER_MONITOR}
)
_PLAN_FALLBACKS: frozenset[str] = frozenset({"enforce", "refuse"})
_PLAN_TIMINGS: frozenset[str] = frozenset({"pre_action", "commit"})

# Tokens forbidden anywhere in a confinement/taint/commit monitor identity or callable.
_FORBIDDEN_NEURAL_MONITOR_TOKENS: tuple[str, ...] = (
    "llm",
    "venn",
    "neural",
    "bilinear",
    "embedding",
    "typed_decision",
    "typed_decisions",
    "classifier",
    "model_router",
    "rerank",
    "jev",
    "systemone",
    "hybrid_router",
    "llm_primitives",
)

# Default protected credential/secret path suffixes/filenames whose access latches taint.
_DEFAULT_PROTECTED_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".env.local",
        ".env.production",
        ".env.staging",
        ".netrc",
        ".git-credentials",
        ".npmrc",
        ".pypirc",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "stored_tokens",
    }
)
_DEFAULT_PROTECTED_PATH_MARKERS: tuple[str, ...] = (
    "/.ssh/",
    "/.aws/",
    "/.config/gh/",
    "/.config/gcloud/",
    "/.cache/huggingface/token",
    "/.cache/huggingface/stored_tokens",
)
_SECRET_ASSIGN_RE = re.compile(
    r"^\s*(?:export\s+)?([A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASS|PWD|CRED|AUTH)[A-Z0-9_]*)\s*=\s*['\"]?([^\s'\"#]{8,})['\"]?",
    re.MULTILINE,
)
_BAD_DEST_CHARS_RE = re.compile(r"[\x00-\x20\x7f\\]")
_NUMERIC_PART_RE = re.compile(r"(?:0[xX][0-9a-fA-F]*|[0-9]+)")
_DENY_HOST_EXACT: frozenset[str] = frozenset(
    {"localhost", "ip6-localhost", "ip6-loopback", "broadcasthost"}
)
_DENY_HOST_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".internal",
    ".localdomain",
    ".home.arpa",
    ".lan",
)
_V4_NON_GLOBAL: tuple[ipaddress.IPv4Network, ...] = tuple(
    ipaddress.ip_network(n)
    for n in (
        "0.0.0.0/8",
        "10.0.0.0/8",
        "100.64.0.0/10",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "172.16.0.0/12",
        "192.0.0.0/24",
        "192.0.2.0/24",
        "192.88.99.0/24",
        "192.168.0.0/16",
        "198.18.0.0/15",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "224.0.0.0/4",
        "240.0.0.0/4",
        "255.255.255.255/32",
    )
)
_V6_NON_GLOBAL: tuple[ipaddress.IPv6Network, ...] = tuple(
    ipaddress.ip_network(n)
    for n in (
        "::/96",
        "64:ff9b::/96",
        "64:ff9b:1::/48",
        "100::/64",
        "2001::/32",
        "2001:db8::/32",
        "2002::/16",
        "fc00::/7",
        "fe80::/10",
        "fec0::/10",
        "ff00::/8",
    )
)


class ShepherdFeatureDisabledError(RuntimeError):
    """Raised when a Shepherd confinement/staging API is invoked while the default-False flag is off."""


class OverlappingBoundRootsError(ValueError):
    """Bound roots overlap, alias, or nest — refused fail-closed (no silent sub-root weakening)."""


class ConfinementViolationError(PermissionError):
    """Deterministic filesystem confinement refusal (symlink, inode/hardlink, device, or root escape)."""

    def __init__(self, path: str, reason: str, detail: str = "") -> None:
        self.path = path
        self.reason = reason
        self.detail = detail
        msg = f"confinement refusal ({reason}) for {path!r}"
        if detail:
            msg = f"{msg}: {detail}"
        super().__init__(msg)


class NeuralContainmentDelegationError(PermissionError):
    """Unconditionally raised when a caller attempts to delegate containment/taint/commit checks to neural routing."""


class EgressTaintError(PermissionError):
    """Raised when network egress is denied by deterministic egress policy or active secret taint."""

    def __init__(
        self,
        destination: str,
        reason: str,
        *,
        tainted: bool = False,
        taint_sources: tuple[str, ...] = (),
        detail: str = "",
    ) -> None:
        self.destination = destination
        self.reason = reason
        self.tainted = tainted
        self.taint_sources = taint_sources
        self.detail = detail
        msg = f"egress denied ({reason}) for {destination!r}"
        if tainted:
            msg += f" [tainted={len(taint_sources)}]"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)


class ProposalConflictError(RuntimeError):
    """Raised when explicit conflict-raising mode encounters a three-way merge conflict."""


def shepherd_edit_confinement_enabled() -> bool:
    """Return True when ``features().shepherd_edit_confinement`` is enabled (default off)."""
    try:
        from src.features import features

        return bool(features().shepherd_edit_confinement)
    except Exception:  # noqa: BLE001
        return False


def _require_shepherd_enabled() -> None:
    if not shepherd_edit_confinement_enabled():
        raise ShepherdFeatureDisabledError(
            "shepherd_edit_confinement feature flag is disabled (default False)"
        )


def assert_non_neural_monitor(monitor_name: str, *, handler: Any = None) -> None:
    """Hard non-bypassable boundary keeping confinement, egress taint, and commit verification
    strictly OUTSIDE neural routing (LLMs, typed_decisions, Venn BilinearHead, embeddings).
    """
    if not isinstance(monitor_name, str) or not monitor_name.strip():
        raise ValueError("monitor_name must be a non-empty string")
    lowered = monitor_name.strip().lower()
    for tok in _FORBIDDEN_NEURAL_MONITOR_TOKENS:
        if tok in lowered:
            raise NeuralContainmentDelegationError(
                f"monitor {monitor_name!r} references forbidden neural token {tok!r}; "
                "filesystem confinement, egress taint, and commit verification must stay strictly outside neural routing"
            )
    if lowered not in ALLOWED_DETERMINISTIC_MONITORS:
        raise NeuralContainmentDelegationError(
            f"monitor {monitor_name!r} is not an approved deterministic monitor "
            f"({sorted(ALLOWED_DETERMINISTIC_MONITORS)})"
        )
    if handler is not None:
        raw_qual = str(getattr(handler, "__qualname__", "") or "")
        raw_type_qual = str(getattr(type(handler), "__qualname__", "") or "")
        sig_parts = [
            str(getattr(handler, "__module__", "") or ""),
            raw_qual.rsplit("<locals>.", 1)[-1],
            str(getattr(handler, "__name__", "") or ""),
            str(getattr(type(handler), "__module__", "") or ""),
            raw_type_qual.rsplit("<locals>.", 1)[-1],
        ]
        joined = " ".join(sig_parts).lower()
        for tok in _FORBIDDEN_NEURAL_MONITOR_TOKENS:
            if tok in joined:
                raise NeuralContainmentDelegationError(
                    f"handler {handler!r} ({joined.strip()}) cannot participate in deterministic "
                    f"monitor {monitor_name!r} (matched neural token {tok!r})"
                )


def _fold_path(path: Path) -> Path:
    """Unicode NFC + casefold per component (Shepherd confinement.py fail-closed alias lens)."""
    return Path(*(unicodedata.normalize("NFC", part).casefold() for part in path.parts))


def _roots_overlap(a: Path, b: Path) -> bool:
    """Three fail-closed lenses: exact realpath nesting, inode samefile, and NFC+casefold nesting."""
    if a == b or a.is_relative_to(b) or b.is_relative_to(a):
        return True
    try:
        if a.samefile(b):
            return True
    except OSError:
        pass
    fa, fb = _fold_path(a), _fold_path(b)
    return fa == fb or fa.is_relative_to(fb) or fb.is_relative_to(fa)


def validate_disjoint_roots(roots: Iterable[str | Path]) -> tuple[str, ...]:
    """Fail closed unless every bound root is pairwise disjoint across realpath, inode, and NFC/casefold."""
    canonical = [Path(os.path.realpath(str(root))) for root in roots]
    for i, a in enumerate(canonical):
        for b in canonical[i + 1 :]:
            if _roots_overlap(a, b):
                raise OverlappingBoundRootsError(
                    f"bound roots overlap, alias, or nest: {a} vs {b}; "
                    "per-binding confinement requires strictly disjoint roots"
                )
    return tuple(str(root) for root in canonical)


@dataclass(frozen=True)
class BindingRootGrant:
    """One bound filesystem root and whether writes are permitted beneath it (Shepherd May[Root, RO|RW])."""

    binding: str
    root: str
    writable: bool


@dataclass(frozen=True)
class ConfinementSpec:
    """Lowered deterministic confinement IR (OS-enforced O_NOFOLLOW/dir-fd + optional Landlock, no BranchFS >= 6.9)."""

    writable_roots: tuple[str, ...]
    readonly_roots: tuple[str, ...] = ()
    protected_paths: tuple[str, ...] = ()
    allow_symlinks: bool = False
    allow_hardlinks: bool = False
    network_mode: str = "deny_all"
    allowed_egress_hosts: tuple[str, ...] = ()
    taint_safe_destinations: tuple[str, ...] = ()
    block_allowlisted_on_taint: bool = True
    requires_branchfs_fopen_passthrough: bool = False

    def __post_init__(self) -> None:
        if self.network_mode not in {"deny_all", "allowlist"}:
            raise ValueError(f"unsupported network_mode: {self.network_mode!r}")
        if self.requires_branchfs_fopen_passthrough:
            raise ValueError(
                "requires_branchfs_fopen_passthrough must remain False (BranchFS kernel >= 6.9 is a non-goal)"
            )
        canon_w = tuple(os.path.realpath(str(p)) for p in self.writable_roots)
        canon_r = tuple(os.path.realpath(str(p)) for p in self.readonly_roots)
        canon_p = tuple(os.path.realpath(str(p)) for p in self.protected_paths)
        if canon_w or canon_r:
            validate_disjoint_roots((*canon_w, *canon_r))
        object.__setattr__(self, "writable_roots", canon_w)
        object.__setattr__(self, "readonly_roots", canon_r)
        object.__setattr__(self, "protected_paths", canon_p)
        object.__setattr__(
            self,
            "allowed_egress_hosts",
            tuple(sorted({h.strip().lower() for h in self.allowed_egress_hosts if h.strip()})),
        )
        object.__setattr__(
            self,
            "taint_safe_destinations",
            tuple(sorted({h.strip().lower() for h in self.taint_safe_destinations if h.strip()})),
        )

    def to_descriptor(self) -> dict[str, Any]:
        return {
            "writable_roots": sorted(self.writable_roots),
            "readonly_roots": sorted(self.readonly_roots),
            "protected_paths": sorted(self.protected_paths),
            "allow_symlinks": self.allow_symlinks,
            "allow_hardlinks": self.allow_hardlinks,
            "network": {
                "mode": self.network_mode,
                "allowed_hosts": list(self.allowed_egress_hosts),
                "taint_safe_destinations": list(self.taint_safe_destinations),
                "block_allowlisted_on_taint": self.block_allowlisted_on_taint,
            },
            "requires_branchfs_fopen_passthrough": False,
        }


def lower_grants_to_confinement(
    grants: Sequence[BindingRootGrant],
    *,
    protected_paths: Iterable[str | Path] = (),
    network_mode: str = "deny_all",
    allowed_egress_hosts: Iterable[str] = (),
    taint_safe_destinations: Iterable[str] = (),
    block_allowlisted_on_taint: bool = True,
) -> ConfinementSpec:
    """Lower per-binding RO/RW grants to a disjoint, deny-closed ``ConfinementSpec``."""
    validate_disjoint_roots(g.root for g in grants)
    writable = tuple(os.path.realpath(str(g.root)) for g in grants if g.writable)
    readonly = tuple(os.path.realpath(str(g.root)) for g in grants if not g.writable)
    return ConfinementSpec(
        writable_roots=writable,
        readonly_roots=readonly,
        protected_paths=tuple(str(p) for p in protected_paths),
        network_mode=network_mode,
        allowed_egress_hosts=tuple(allowed_egress_hosts),
        taint_safe_destinations=tuple(taint_safe_destinations),
        block_allowlisted_on_taint=block_allowlisted_on_taint,
    )


@dataclass(frozen=True)
class MonitorAssignment:
    """One deterministic enforcement monitor in a ``PermissionPlan`` (strictly non-neural)."""

    monitor: str
    timing: str
    completeness_basis: str
    tamper_basis: str
    confinement: ConfinementSpec | None = None
    route: str | None = None
    evidence: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        assert_non_neural_monitor(self.monitor)
        if self.timing not in _PLAN_TIMINGS:
            raise ValueError(f"unsupported MonitorAssignment.timing: {self.timing!r}")
        if not self.completeness_basis or not self.tamper_basis:
            raise ValueError("completeness_basis and tamper_basis must be non-empty")
        if self.route is not None and not self.route:
            raise ValueError("MonitorAssignment.route must be non-empty when provided")
        seen: set[str] = set()
        for k, v in self.evidence:
            if not k or not v:
                raise ValueError("MonitorAssignment.evidence entries must be non-empty strings")
            if k in seen:
                raise ValueError(f"duplicate evidence key {k!r}")
            seen.add(k)

    def to_descriptor(self) -> dict[str, Any]:
        desc: dict[str, Any] = {
            "monitor": self.monitor,
            "timing": self.timing,
            "completeness_basis": self.completeness_basis,
            "tamper_basis": self.tamper_basis,
            "confinement": None if self.confinement is None else self.confinement.to_descriptor(),
        }
        if self.route is not None:
            desc["route"] = self.route
        if self.evidence:
            desc["evidence"] = dict(self.evidence)
        return desc


@dataclass(frozen=True)
class PermissionPlan:
    """Immutable, content-addressed monitor-assignment plan (schema: shepherd.permission-plan.v1)."""

    assignments: tuple[MonitorAssignment, ...]
    fallback: str = "enforce"

    def __post_init__(self) -> None:
        if self.fallback not in _PLAN_FALLBACKS:
            raise ValueError(f"unsupported PermissionPlan.fallback: {self.fallback!r}")
        if not self.assignments:
            raise ValueError("PermissionPlan.assignments must be non-empty")
        seen: set[str] = set()
        for a in self.assignments:
            assert_non_neural_monitor(a.monitor)
            if a.monitor in seen:
                raise ValueError(f"duplicate monitor assignment: {a.monitor!r}")
            seen.add(a.monitor)

    def monitor(self, name: str) -> MonitorAssignment:
        for a in self.assignments:
            if a.monitor == name:
                return a
        raise KeyError(f"PermissionPlan has no {name!r} assignment")

    @property
    def confinement(self) -> ConfinementSpec:
        jail = self.monitor(JAIL_MONITOR)
        if jail.confinement is None:
            raise ValueError("syscall_jail assignment is missing ConfinementSpec")
        return jail.confinement

    def to_descriptor(self) -> dict[str, Any]:
        return {
            "schema": "shepherd.permission-plan.v1",
            "fallback": self.fallback,
            "requires_branchfs_fopen_passthrough": False,
            "assignments": [a.to_descriptor() for a in self.assignments],
        }

    @property
    def digest(self) -> str:
        payload = json.dumps(self.to_descriptor(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def probe_kernel_confinement_support() -> dict[str, Any]:
    """Passively inspect POSIX/Linux kernel confinement primitives without requiring root or BranchFS >= 6.9."""
    landlock_abi = 0
    try:
        from src.repl_environment import fence_kernel

        landlock_abi = int(fence_kernel.landlock_abi() or 0)
    except Exception:  # noqa: BLE001
        landlock_abi = 0
    return {
        "o_nofollow": hasattr(os, "O_NOFOLLOW"),
        "dir_fd_traversal": hasattr(os, "O_DIRECTORY") and os.open in os.supports_dir_fd,
        "landlock_abi": landlock_abi,
        "requires_branchfs_fopen_passthrough": False,
    }


def build_permission_plan(
    writable_roots: Iterable[str | Path] = (),
    *,
    readonly_roots: Iterable[str | Path] = (),
    protected_paths: Iterable[str | Path] = (),
    grants: Sequence[BindingRootGrant] | None = None,
    network_mode: str = "deny_all",
    allowed_egress_hosts: Iterable[str] = (),
    taint_safe_destinations: Iterable[str] = (),
    block_allowlisted_on_taint: bool = True,
    extra_monitors: Sequence[MonitorAssignment] = (),
    fallback: str = "enforce",
) -> PermissionPlan:
    """Compile a deterministic 3-monitor ``PermissionPlan`` (jail + egress taint + carrier commit gate)."""
    for extra in extra_monitors:
        assert_non_neural_monitor(extra.monitor)
    if grants is not None:
        spec = lower_grants_to_confinement(
            grants,
            protected_paths=protected_paths,
            network_mode=network_mode,
            allowed_egress_hosts=allowed_egress_hosts,
            taint_safe_destinations=taint_safe_destinations,
            block_allowlisted_on_taint=block_allowlisted_on_taint,
        )
    else:
        spec = ConfinementSpec(
            writable_roots=tuple(str(p) for p in writable_roots),
            readonly_roots=tuple(str(p) for p in readonly_roots),
            protected_paths=tuple(str(p) for p in protected_paths),
            network_mode=network_mode,
            allowed_egress_hosts=tuple(allowed_egress_hosts),
            taint_safe_destinations=tuple(taint_safe_destinations),
            block_allowlisted_on_taint=block_allowlisted_on_taint,
        )
    kernel_info = probe_kernel_confinement_support()
    jail = MonitorAssignment(
        monitor=JAIL_MONITOR,
        timing="pre_action",
        completeness_basis=(
            "deterministic O_NOFOLLOW dir-fd filesystem confinement + disjoint-root realpath/inode/NFC-casefold "
            "validation + Landlock ABI probe (no BranchFS >= 6.9 required); strictly outside neural routing"
        ),
        tamper_basis="kernel O_NOFOLLOW/dir_fd syscall flags and coordinator-owned ConfinementSpec outside model control",
        confinement=spec,
        evidence=(
            ("landlock_abi", str(kernel_info["landlock_abi"])),
            ("o_nofollow", str(kernel_info["o_nofollow"]).lower()),
            ("requires_branchfs_fopen_passthrough", "false"),
        ),
    )
    egress = MonitorAssignment(
        monitor=EGRESS_MONITOR,
        timing="pre_action",
        completeness_basis=(
            "deterministic egress host/IP/family floor (AF_UNSPEC, non-canonical numeric, IPv4-mapped IPv6, "
            "non-global range deny) plus irreversible scope/cgroup secret-taint latch"
        ),
        tamper_basis="shared scope taint ledger held in coordinator memory outside child/model control",
    )
    carrier = MonitorAssignment(
        monitor=CARRIER_MONITOR,
        timing="commit",
        completeness_basis=(
            "exact-tree-diff and inode/symlink/taint re-verification at the commit/adoption boundary before "
            "live workspace mutation"
        ),
        tamper_basis="runs in the coordinator settlement path outside model and neural routing",
    )
    return PermissionPlan(assignments=(jail, egress, carrier, *extra_monitors), fallback=fallback)


# ── Deterministic Filesystem Confinement & O_NOFOLLOW I/O ────────────────────


def _collect_inodes(paths: Iterable[str]) -> set[tuple[int, int]]:
    inodes: set[tuple[int, int]] = set()
    for raw in paths:
        p = Path(raw)
        try:
            st = os.lstat(p)
        except OSError:
            continue
        inodes.add((st.st_dev, st.st_ino))
        if stat.S_ISDIR(st.st_mode):
            try:
                for child in p.rglob("*"):
                    try:
                        cst = os.lstat(child)
                        inodes.add((cst.st_dev, cst.st_ino))
                    except OSError:
                        continue
            except OSError:
                continue
    return inodes


def _path_matches_any_root(candidate: Path, roots: Sequence[str]) -> str | None:
    if not roots:
        return None
    fc = _fold_path(candidate)
    for raw in roots:
        rp = Path(raw)
        if candidate == rp or candidate.is_relative_to(rp):
            return raw
        fr = _fold_path(rp)
        if fc == fr or fc.is_relative_to(fr):
            return raw
        try:
            if candidate.samefile(rp):
                return raw
        except OSError:
            pass
    return None


def _normalize_relative_parts(rel: str) -> tuple[str, ...]:
    if not isinstance(rel, str) or not rel or "\x00" in rel:
        raise ConfinementViolationError(str(rel), "invalid_path", "empty path or NUL byte")
    if "\\" in rel:
        raise ConfinementViolationError(rel, "backslash_path", "backslashes are refused in relative paths")
    if rel.startswith("/") or rel.startswith("~"):
        raise ConfinementViolationError(rel, "absolute_path", "absolute or home-relative paths are refused")
    raw_parts = [part for part in rel.split("/") if part != ""]
    if not raw_parts:
        raise ConfinementViolationError(rel, "empty_relative_path", "path resolves to root itself")
    for part in raw_parts:
        if part in {".", ".."}:
            raise ConfinementViolationError(rel, "traversal_segment", f"path traversal segment {part!r} refused")
    return tuple(raw_parts)


def confine_path(
    root: Path | str,
    rel: str,
    spec: ConfinementSpec | None = None,
    *,
    for_delete: bool = False,
) -> Path:
    """Deterministically verify ``rel`` under ``root`` against ``spec`` (fail-closed).

    Refuses:
    - lexical escapes (``..``, absolute paths, NUL bytes, backslashes, ``~``);
    - any symlink in any path component or target leaf (including dangling symlinks);
    - hardlink / inode aliases (``st_nlink > 1`` or inode matching a readonly/protected file);
    - cross-device bind/mount boundaries (``st_dev != root_stat.st_dev``);
    - non-regular target files (FIFOs, sockets, devices, directories);
    - writes/deletes outside ``writable_roots`` or aliasing ``readonly_roots`` / ``protected_paths``.
    """
    canon_root = Path(os.path.realpath(str(root)))
    if not canon_root.is_dir():
        raise ConfinementViolationError(str(root), "missing_root", "workspace root is not an existing directory")
    root_stat = os.lstat(canon_root)

    effective_spec = spec or ConfinementSpec(writable_roots=(str(canon_root),))
    if not effective_spec.writable_roots:
        raise ConfinementViolationError(rel, "no_writable_roots", "ConfinementSpec grants zero writable roots")
    if not any(canon_root == Path(w) or canon_root.is_relative_to(Path(w)) for w in effective_spec.writable_roots):
        raise ConfinementViolationError(
            rel,
            "root_not_writable",
            f"workspace root {canon_root} is outside writable_roots={effective_spec.writable_roots}",
        )
    ro_hit = _path_matches_any_root(canon_root, effective_spec.readonly_roots)
    if ro_hit is not None:
        raise ConfinementViolationError(rel, "readonly_root", f"workspace root aliases readonly root {ro_hit}")

    parts = _normalize_relative_parts(rel)
    protected_inodes = _collect_inodes((*effective_spec.readonly_roots, *effective_spec.protected_paths))

    cur = canon_root
    for idx, part in enumerate(parts):
        is_leaf = idx == len(parts) - 1
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            # Non-existent component: check lexical/folded alias against readonly & protected roots.
            ro = _path_matches_any_root(cur, effective_spec.readonly_roots)
            if ro is not None:
                raise ConfinementViolationError(rel, "readonly_root", f"target {cur} aliases readonly root {ro}")
            prot = _path_matches_any_root(cur, effective_spec.protected_paths)
            if prot is not None:
                raise ConfinementViolationError(rel, "protected_path", f"target {cur} aliases protected path {prot}")
            continue
        except OSError as exc:
            raise ConfinementViolationError(rel, "lstat_failed", str(exc)) from exc

        if stat.S_ISLNK(st.st_mode):
            if not effective_spec.allow_symlinks:
                link_target = ""
                try:
                    link_target = os.readlink(cur)
                except OSError:
                    pass
                raise ConfinementViolationError(
                    rel,
                    "symlink_escape",
                    f"symlink component refused at {cur} -> {link_target!r}",
                )
        if st.st_dev != root_stat.st_dev:
            raise ConfinementViolationError(
                rel,
                "cross_device_mount_escape",
                f"{cur} resides on device {st.st_dev} != root device {root_stat.st_dev}",
            )
        if not is_leaf:
            if not stat.S_ISDIR(st.st_mode):
                raise ConfinementViolationError(
                    rel,
                    "non_directory_component",
                    f"intermediate path {cur} is not a directory",
                )
        else:
            if not stat.S_ISREG(st.st_mode):
                raise ConfinementViolationError(
                    rel,
                    "non_regular_file",
                    f"target {cur} is not a regular file",
                )
            if not effective_spec.allow_hardlinks and st.st_nlink > 1:
                raise ConfinementViolationError(
                    rel,
                    "hardlink_inode_alias",
                    f"target {cur} has st_nlink={st.st_nlink} > 1 (hardlink alias refused)",
                )
            if (st.st_dev, st.st_ino) in protected_inodes:
                raise ConfinementViolationError(
                    rel,
                    "protected_inode_alias",
                    f"target {cur} shares inode {(st.st_dev, st.st_ino)} with readonly/protected file",
                )

    # Final canonicalization + three-lens verification against writable/readonly/protected roots.
    resolved = Path(os.path.realpath(str(cur)))
    if not any(resolved == Path(w) or resolved.is_relative_to(Path(w)) for w in effective_spec.writable_roots):
        raise ConfinementViolationError(
            rel,
            "outside_writable_root",
            f"resolved path {resolved} escapes writable_roots={effective_spec.writable_roots}",
        )
    if not resolved.is_relative_to(canon_root):
        raise ConfinementViolationError(
            rel,
            "outside_workspace_root",
            f"resolved path {resolved} escapes workspace root {canon_root}",
        )
    ro_final = _path_matches_any_root(resolved, effective_spec.readonly_roots)
    if ro_final is not None:
        raise ConfinementViolationError(
            rel,
            "readonly_root",
            f"resolved path {resolved} aliases readonly root {ro_final}",
        )
    prot_final = _path_matches_any_root(resolved, effective_spec.protected_paths)
    if prot_final is not None:
        raise ConfinementViolationError(
            rel,
            "protected_path",
            f"resolved path {resolved} aliases protected path {prot_final}",
        )
    if not for_delete and resolved == canon_root:
        raise ConfinementViolationError(rel, "root_target", "cannot overwrite workspace root directory")
    return canon_root.joinpath(*parts)


def _open_dir_chain_nofollow(
    canon_root: Path,
    dir_parts: Sequence[str],
    *,
    rel: str,
    create_dirs: bool,
) -> tuple[int, int]:
    """Open ``canon_root / dir_parts`` step-by-step using kernel ``O_DIRECTORY | O_NOFOLLOW``."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    cur_fd = os.open(str(canon_root), flags)
    try:
        root_dev = os.fstat(cur_fd).st_dev
        for part in dir_parts:
            try:
                next_fd = os.open(part, flags, dir_fd=cur_fd)
            except FileNotFoundError:
                if not create_dirs:
                    raise
                os.mkdir(part, 0o755, dir_fd=cur_fd)
                next_fd = os.open(part, flags, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise ConfinementViolationError(
                        rel,
                        "kernel_o_nofollow_eloop",
                        f"kernel refused non-directory/symlink component {part!r}: {exc}",
                    ) from exc
                raise
            os.close(cur_fd)
            cur_fd = next_fd
            if os.fstat(cur_fd).st_dev != root_dev:
                raise ConfinementViolationError(
                    rel,
                    "cross_device_mount_escape",
                    f"directory component {part!r} crossed filesystem device boundary",
                )
        return cur_fd, root_dev
    except BaseException:
        os.close(cur_fd)
        raise


def _read_file_confined(root: Path, rel: str, spec: ConfinementSpec) -> tuple[str | None, tuple[int, int] | None]:
    """Read a file under ``root`` via kernel ``O_NOFOLLOW`` traversal; returns ``(text_or_None, inode_or_None)``."""
    target = confine_path(root, rel, spec)
    canon_root = Path(os.path.realpath(str(root)))
    parts = target.relative_to(canon_root).parts
    try:
        dir_fd, root_dev = _open_dir_chain_nofollow(canon_root, parts[:-1], rel=rel, create_dirs=False)
    except FileNotFoundError:
        return None, None
    try:
        leaf = parts[-1]
        try:
            st = os.lstat(leaf, dir_fd=dir_fd)
        except FileNotFoundError:
            return None, None
        if stat.S_ISLNK(st.st_mode):
            raise ConfinementViolationError(rel, "symlink_escape", f"leaf symlink refused: {rel}")
        if not stat.S_ISREG(st.st_mode):
            raise ConfinementViolationError(rel, "non_regular_file", f"leaf is not a regular file: {rel}")
        if st.st_dev != root_dev:
            raise ConfinementViolationError(rel, "cross_device_mount_escape", f"leaf crosses device: {rel}")
        if not spec.allow_hardlinks and st.st_nlink > 1:
            raise ConfinementViolationError(rel, "hardlink_inode_alias", f"leaf hardlink st_nlink={st.st_nlink}")
        fd = os.open(leaf, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dir_fd)
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode) or fst.st_dev != root_dev:
                raise ConfinementViolationError(rel, "inode_race_violation", f"fstat check failed for {rel}")
            if not spec.allow_hardlinks and fst.st_nlink > 1:
                raise ConfinementViolationError(rel, "hardlink_inode_alias", f"fstat hardlink st_nlink={fst.st_nlink}")
            with os.fdopen(fd, "r", encoding="utf-8") as fh:
                fd = -1
                return fh.read(), (fst.st_dev, fst.st_ino)
        finally:
            if fd >= 0:
                os.close(fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ConfinementViolationError(rel, "kernel_o_nofollow_eloop", str(exc)) from exc
        raise
    finally:
        os.close(dir_fd)


def _write_file_confined(
    root: Path,
    rel: str,
    content: str,
    spec: ConfinementSpec,
    *,
    expected_inode: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Atomically write ``content`` to ``root / rel`` using kernel ``O_NOFOLLOW`` dir-fd traversal."""
    target = confine_path(root, rel, spec)
    canon_root = Path(os.path.realpath(str(root)))
    parts = target.relative_to(canon_root).parts
    dir_fd, root_dev = _open_dir_chain_nofollow(canon_root, parts[:-1], rel=rel, create_dirs=True)
    tmp_name: str | None = None
    try:
        leaf = parts[-1]
        try:
            st = os.lstat(leaf, dir_fd=dir_fd)
        except FileNotFoundError:
            st = None
        if st is not None:
            if stat.S_ISLNK(st.st_mode):
                raise ConfinementViolationError(rel, "symlink_escape", f"refusing overwrite of symlink {rel}")
            if not stat.S_ISREG(st.st_mode):
                raise ConfinementViolationError(rel, "non_regular_file", f"refusing overwrite of non-regular {rel}")
            if st.st_dev != root_dev:
                raise ConfinementViolationError(rel, "cross_device_mount_escape", f"leaf device mismatch: {rel}")
            if not spec.allow_hardlinks and st.st_nlink > 1:
                raise ConfinementViolationError(
                    rel,
                    "hardlink_inode_alias",
                    f"refusing overwrite of hardlinked file (st_nlink={st.st_nlink})",
                )
            if expected_inode is not None and (st.st_dev, st.st_ino) != expected_inode:
                raise ConfinementViolationError(
                    rel,
                    "inode_changed_before_commit",
                    f"inode changed for {rel}: expected {expected_inode}, found {(st.st_dev, st.st_ino)}",
                )
        data = content.encode("utf-8")
        tmp_name = f".epyc-shepherd-{os.getpid()}-{threading.get_ident()}-{hashlib.sha256(leaf.encode()).hexdigest()[:8]}.tmp"
        open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(tmp_name, open_flags, 0o644, dir_fd=dir_fd)
        try:
            os.write(fd, data)
            fst = os.fstat(fd)
            new_inode = (fst.st_dev, fst.st_ino)
        finally:
            os.close(fd)
        os.replace(tmp_name, leaf, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        tmp_name = None
        return new_inode
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ConfinementViolationError(rel, "kernel_o_nofollow_eloop", str(exc)) from exc
        raise
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        os.close(dir_fd)


def _unlink_file_confined(root: Path, rel: str, spec: ConfinementSpec) -> None:
    """Delete ``root / rel`` via kernel ``O_NOFOLLOW`` dir-fd traversal without following symlinks."""
    target = confine_path(root, rel, spec, for_delete=True)
    canon_root = Path(os.path.realpath(str(root)))
    parts = target.relative_to(canon_root).parts
    try:
        dir_fd, root_dev = _open_dir_chain_nofollow(canon_root, parts[:-1], rel=rel, create_dirs=False)
    except FileNotFoundError:
        return
    try:
        leaf = parts[-1]
        try:
            st = os.lstat(leaf, dir_fd=dir_fd)
        except FileNotFoundError:
            return
        if stat.S_ISLNK(st.st_mode):
            raise ConfinementViolationError(rel, "symlink_escape", f"refusing delete of symlink {rel}")
        if not stat.S_ISREG(st.st_mode):
            raise ConfinementViolationError(rel, "non_regular_file", f"refusing delete of non-regular {rel}")
        if st.st_dev != root_dev:
            raise ConfinementViolationError(rel, "cross_device_mount_escape", f"leaf device mismatch: {rel}")
        if not spec.allow_hardlinks and st.st_nlink > 1:
            raise ConfinementViolationError(
                rel,
                "hardlink_inode_alias",
                f"refusing delete of hardlinked file (st_nlink={st.st_nlink})",
            )
        os.unlink(leaf, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)


# ── Network Egress Taint Enforcement (05-ebpf-jev / Shepherd Floor) ──────────


@dataclass(frozen=True)
class TaintEvent:
    path: str
    resolved_path: str
    inode: tuple[int, int] | None
    scope: str
    reason: str


@dataclass(frozen=True)
class EgressDecision:
    allowed: bool
    destination: str
    normalized_host: str
    port: int | None
    reason: str
    tainted: bool
    scope: str


@dataclass(frozen=True)
class EgressViolation:
    destination: str
    normalized_host: str
    port: int | None
    reason: str
    tainted: bool
    scope: str


class _SharedTaintState:
    """Process/cgroup-shared taint ledger propagated across forked scopes (mirroring --cgroup-taint)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.protected_open_count: int = 0
        self.taint_events: list[TaintEvent] = []
        self.secret_tokens: set[str] = set()
        self.violations: list[EgressViolation] = []
        self.allowed_events: list[EgressDecision] = []


def _ip_non_global_reason(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str | None:
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            inner = _ip_non_global_reason(ip.ipv4_mapped)
            return f"ipv4_mapped_ipv6_non_global ({inner})" if inner else None
        for net in _V6_NON_GLOBAL:
            if ip in net:
                return f"ipv6_non_global:{net}"
    else:
        for net in _V4_NON_GLOBAL:
            if ip in net:
                return f"ipv4_non_global:{net}"
    if not ip.is_global or ip.is_multicast or ip.is_unspecified or ip.is_loopback or ip.is_link_local:
        return "non_global_unicast"
    return None


def _parse_egress_destination(destination: str) -> tuple[str, int | None, ipaddress.IPv4Address | ipaddress.IPv6Address | None]:
    """Parse URL or host[:port] fail-closed; rejects userinfo, zone IDs, and non-canonical numeric IPv4."""
    if not isinstance(destination, str) or not destination.strip():
        raise ValueError("empty_destination")
    raw = destination.strip()
    if _BAD_DEST_CHARS_RE.search(raw):
        raise ValueError("malformed_destination_chars")
    if "://" in raw:
        parts = urlsplit(raw)
        if parts.username is not None or parts.password is not None:
            raise ValueError("userinfo_refused")
        netloc = parts.netloc
        host_raw = parts.hostname or ""
        try:
            port = parts.port
        except ValueError as exc:
            raise ValueError(f"invalid_port:{exc}") from exc
    else:
        if "@" in raw:
            raise ValueError("userinfo_refused")
        netloc = raw.split("/", 1)[0]
        if netloc.startswith("["):
            bracket_end = netloc.find("]")
            if bracket_end == -1:
                raise ValueError("malformed_ipv6_brackets")
            host_raw = netloc[1:bracket_end]
            rest = netloc[bracket_end + 1 :]
            if rest:
                if not rest.startswith(":"):
                    raise ValueError("malformed_ipv6_port")
                port = int(rest[1:])
            else:
                port = None
        elif netloc.count(":") == 1:
            host_raw, port_s = netloc.rsplit(":", 1)
            port = int(port_s)
        elif netloc.count(":") > 1:
            host_raw = netloc
            port = None
        else:
            host_raw = netloc
            port = None
    if not host_raw:
        raise ValueError("empty_host")
    if "%" in host_raw:
        raise ValueError("ipv6_zone_id_refused")
    host = host_raw.rstrip(".").lower()
    if ":" in host:
        try:
            return host, port, ipaddress.IPv6Address(host)
        except ValueError as exc:
            raise ValueError(f"malformed_ipv6:{exc}") from exc
    dotted = host.split(".")
    if 1 <= len(dotted) <= 4 and all(_NUMERIC_PART_RE.fullmatch(p) for p in dotted):
        try:
            return host, port, ipaddress.IPv4Address(host)
        except ValueError as exc:
            raise ValueError(f"non_canonical_numeric_ipv4:{host}") from exc
    return host, port, None


class EgressTaintTracker:
    """Deterministic secret-taint & network-egress enforcement floor (outside neural routing).

    Mirrors ``05-ebpf-jev`` cgroup taint semantics in pure coordinator logic:
    - Opening/reading any protected path latches taint irreversibly across the scope and
      all forked child scopes (``fork_scope()``).
    - Egress checks refuse ``AF_UNSPEC``, non-canonical numeric IPs, IPv4-mapped IPv6
      private/loopback bypasses, non-global ranges, unallowlisted destinations, and
      tainted egress (or tainted secret payload exfiltration).
    """

    def __init__(
        self,
        spec: ConfinementSpec,
        *,
        scope: str = "root",
        _shared: _SharedTaintState | None = None,
    ) -> None:
        self.spec = spec
        self.scope = scope
        self._state = _shared if _shared is not None else _SharedTaintState()
        self._protected_inodes = _collect_inodes(spec.protected_paths)

    def fork_scope(self, scope: str) -> EgressTaintTracker:
        """Create a child scope sharing the same cgroup-like taint & violation state."""
        return EgressTaintTracker(self.spec, scope=scope, _shared=self._state)

    @property
    def protected_open_count(self) -> int:
        with self._state.lock:
            return self._state.protected_open_count

    @property
    def tainted(self) -> bool:
        return self.protected_open_count > 0

    @property
    def taint_events(self) -> tuple[TaintEvent, ...]:
        with self._state.lock:
            return tuple(self._state.taint_events)

    @property
    def violations(self) -> tuple[EgressViolation, ...]:
        with self._state.lock:
            return tuple(self._state.violations)

    @property
    def allowed_events(self) -> tuple[EgressDecision, ...]:
        with self._state.lock:
            return tuple(self._state.allowed_events)

    @property
    def tracked_secret_tokens(self) -> frozenset[str]:
        with self._state.lock:
            return frozenset(self._state.secret_tokens)

    def _is_protected_path(self, path: Path) -> tuple[bool, str, tuple[int, int] | None]:
        resolved = Path(os.path.realpath(str(path)))
        inode: tuple[int, int] | None = None
        try:
            st = os.stat(resolved)
            inode = (st.st_dev, st.st_ino)
        except OSError:
            pass
        if _path_matches_any_root(resolved, self.spec.protected_paths) is not None:
            return True, "declared_protected_path", inode
        if inode is not None and inode in self._protected_inodes:
            return True, "protected_inode_match", inode
        lower_name = resolved.name.lower()
        if lower_name in _DEFAULT_PROTECTED_FILENAMES:
            return True, f"default_protected_filename:{lower_name}", inode
        resolved_posix = resolved.as_posix().lower()
        for marker in _DEFAULT_PROTECTED_PATH_MARKERS:
            if marker in resolved_posix:
                return True, f"default_protected_marker:{marker}", inode
        return False, "", inode

    def record_file_open(
        self,
        path: Path | str,
        *,
        content_preview: str | None = None,
    ) -> bool:
        """Record a file read/open; returns True if the file matched a protected path and latched taint."""
        p = Path(path)
        matched, reason, inode = self._is_protected_path(p)
        if not matched:
            return False
        resolved = Path(os.path.realpath(str(p)))
        tokens: set[str] = set()
        text = content_preview
        if text is None and resolved.is_file():
            try:
                if resolved.stat().st_size <= 65_536:
                    text = resolved.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                text = None
        if text:
            for m in _SECRET_ASSIGN_RE.finditer(text):
                tokens.add(m.group(2))
        with self._state.lock:
            self._state.protected_open_count += 1
            self._state.taint_events.append(
                TaintEvent(
                    path=str(p),
                    resolved_path=str(resolved),
                    inode=inode,
                    scope=self.scope,
                    reason=reason,
                )
            )
            self._state.secret_tokens.update(tokens)
        return True

    def find_tainted_secrets_in_text(self, text: str) -> list[str]:
        if not text:
            return []
        with self._state.lock:
            tokens = tuple(sorted(self._state.secret_tokens))
        return [tok for tok in tokens if tok in text]

    def _matches_dest_set(self, host: str, port: int | None, allowed: Sequence[str]) -> bool:
        if not allowed:
            return False
        candidates = {host}
        if port is not None:
            candidates.add(f"{host}:{port}")
            if ":" in host:
                candidates.add(f"[{host}]:{port}")
        return any(item in candidates for item in allowed)

    def check_egress(
        self,
        destination: str,
        *,
        address_family: str = "AF_INET",
        payload: str = "",
        raise_on_deny: bool = True,
    ) -> EgressDecision:
        """Deterministically evaluate a network egress attempt under policy + secret taint."""
        tainted_now = self.tainted

        def _deny(reason: str, norm_host: str = "", port_val: int | None = None) -> EgressDecision:
            with self._state.lock:
                sources = tuple(e.resolved_path for e in self._state.taint_events)
                self._state.violations.append(
                    EgressViolation(
                        destination=destination,
                        normalized_host=norm_host,
                        port=port_val,
                        reason=reason,
                        tainted=tainted_now,
                        scope=self.scope,
                    )
                )
            decision = EgressDecision(
                allowed=False,
                destination=destination,
                normalized_host=norm_host,
                port=port_val,
                reason=reason,
                tainted=tainted_now,
                scope=self.scope,
            )
            if raise_on_deny:
                raise EgressTaintError(
                    destination,
                    reason,
                    tainted=tainted_now,
                    taint_sources=sources,
                )
            return decision

        fam = str(address_family or "").strip().upper()
        if fam in {"AF_UNSPEC", "UNSPEC", "0"} or fam not in {"AF_INET", "AF_INET6"}:
            return _deny(f"address_family_denied:{fam or 'empty'}")

        try:
            host, port, ip_obj = _parse_egress_destination(destination)
        except ValueError as exc:
            return _deny(f"invalid_destination:{exc}")

        if self.spec.network_mode == "deny_all":
            return _deny("network_deny_all", host, port)

        is_taint_safe = self._matches_dest_set(host, port, self.spec.taint_safe_destinations)

        if not is_taint_safe:
            if host in _DENY_HOST_EXACT or any(host.endswith(sfx) for sfx in _DENY_HOST_SUFFIXES):
                return _deny("non_global_hostname", host, port)
            if ip_obj is not None:
                ip_reason = _ip_non_global_reason(ip_obj)
                if ip_reason is not None:
                    return _deny(ip_reason, host, port)

        if tainted_now and not is_taint_safe:
            if self.spec.block_allowlisted_on_taint or not self._matches_dest_set(
                host, port, self.spec.allowed_egress_hosts
            ):
                return _deny("egress_blocked_by_secret_taint", host, port)

        if not is_taint_safe and not self._matches_dest_set(host, port, self.spec.allowed_egress_hosts):
            return _deny("destination_not_allowlisted", host, port)

        if tainted_now and payload and self.find_tainted_secrets_in_text(payload):
            return _deny("tainted_secret_in_egress_payload", host, port)

        decision = EgressDecision(
            allowed=True,
            destination=destination,
            normalized_host=host,
            port=port,
            reason="allowed",
            tainted=tainted_now,
            scope=self.scope,
        )
        with self._state.lock:
            self._state.allowed_events.append(decision)
        return decision


# ── Commit-Time Verification Gate (carrier_check_at_commit) ──────────────────


@dataclass(frozen=True)
class CommitGateVerdict:
    """Immutable audit record emitted by the deterministic commit-time verification gate."""

    ok: bool
    plan_digest: str
    checked_writes: tuple[str, ...]
    checked_deletes: tuple[str, ...]
    tainted: bool
    egress_violation_count: int
    reasons: tuple[str, ...] = ()
    kernel_support: tuple[tuple[str, str], ...] = ()


def verify_commit_gate(
    root: Path | str,
    files: dict[str, str],
    deletes: Sequence[str],
    *,
    permission_plan: PermissionPlan | None = None,
    egress_tracker: EgressTaintTracker | None = None,
    base_inodes: dict[str, tuple[int, int] | None] | None = None,
    self_check: bool = True,
    verify_fn: Verifier | None = None,
    fail_on_taint: bool = False,
    monitor_handler: Any = None,
) -> CommitGateVerdict:
    """Deterministic commit-time verification gate (``carrier_check_at_commit``).

    Runs strictly outside neural routing behind ``features().shepherd_edit_confinement``.
    Verifies: (1) non-neural monitor plan completeness, (2) symlink/inode/hardlink/root
    confinement on every write and delete, (3) egress taint & secret-leak refusal,
    (4) inode stability since base snapshot (when provided), and (5) syntax check.
    """
    _require_shepherd_enabled()
    if monitor_handler is not None:
        assert_non_neural_monitor(CARRIER_MONITOR, handler=monitor_handler)
    if verify_fn is not None:
        assert_non_neural_monitor(CARRIER_MONITOR, handler=verify_fn)

    canon_root = Path(os.path.realpath(str(root)))
    plan = permission_plan or build_permission_plan(writable_roots=(str(canon_root),))
    # Ensure required monitors exist and are deterministic.
    spec = plan.confinement
    plan.monitor(CARRIER_MONITOR)

    reasons: list[str] = []
    checked_writes: list[str] = []
    checked_deletes: list[str] = []

    for rel in sorted(files):
        try:
            target = confine_path(canon_root, rel, spec)
            canon_rel = str(target.relative_to(canon_root))
            checked_writes.append(canon_rel)
            if base_inodes is not None and canon_rel in base_inodes:
                expected = base_inodes[canon_rel]
                try:
                    st = os.lstat(target)
                    actual = (st.st_dev, st.st_ino)
                except FileNotFoundError:
                    actual = None
                if expected is not None and actual is not None and actual != expected:
                    reasons.append(f"inode_changed_before_commit:{canon_rel}")
        except ConfinementViolationError as exc:
            reasons.append(f"{exc.reason}:{rel}")

    for rel in sorted(deletes):
        try:
            target = confine_path(canon_root, rel, spec, for_delete=True)
            checked_deletes.append(str(target.relative_to(canon_root)))
        except ConfinementViolationError as exc:
            reasons.append(f"{exc.reason}:{rel}")

    tainted = bool(egress_tracker.tainted) if egress_tracker is not None else False
    violation_count = len(egress_tracker.violations) if egress_tracker is not None else 0
    if egress_tracker is not None:
        if violation_count > 0:
            reasons.append(f"egress_taint_violation_recorded:{violation_count}")
        if fail_on_taint and tainted:
            reasons.append("commit_blocked_by_secret_taint")
        if tainted:
            for rel, content in sorted(files.items()):
                leaked = egress_tracker.find_tainted_secrets_in_text(content)
                if leaked:
                    reasons.append(f"tainted_secret_leak_in_patch:{rel}")

    if self_check and not reasons:
        for rel, content in sorted(files.items()):
            if rel.endswith(".py"):
                try:
                    compile(content, rel, "exec")
                except SyntaxError as exc:
                    reasons.append(f"syntax_error:{rel}:{exc.msg}")

    kernel = probe_kernel_confinement_support()
    return CommitGateVerdict(
        ok=not reasons,
        plan_digest=plan.digest,
        checked_writes=tuple(checked_writes),
        checked_deletes=tuple(checked_deletes),
        tainted=tainted,
        egress_violation_count=violation_count,
        reasons=tuple(reasons),
        kernel_support=tuple((k, str(v)) for k, v in sorted(kernel.items())),
    )


# ── Three-Way Merge & Non-Destructive Retained-Proposal Staging ──────────────


@dataclass(frozen=True)
class MergeConflict:
    path: str
    reason: str
    start_line: int = 0
    end_line: int = 0
    base_excerpt: str = ""
    ours_excerpt: str = ""
    theirs_excerpt: str = ""


@dataclass(frozen=True)
class ThreeWayMergeResult:
    ok: bool
    merged_text: str | None
    conflicts: tuple[MergeConflict, ...] = ()


def _diff_hunks(base_lines: list[str], side_lines: list[str]) -> list[tuple[int, int, list[str]]]:
    sm = difflib.SequenceMatcher(None, base_lines, side_lines, autojunk=False)
    hunks: list[tuple[int, int, list[str]]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            hunks.append((i1, i2, side_lines[j1:j2]))
    return hunks


def _apply_hunk_cluster(
    base_lines: list[str],
    cluster: list[tuple[int, int, list[str]]],
    c_start: int,
    c_end: int,
) -> list[str]:
    out: list[str] = []
    cursor = c_start
    for s, e, rep in cluster:
        if s > cursor:
            out.extend(base_lines[cursor:s])
        out.extend(rep)
        cursor = e
    if cursor < c_end:
        out.extend(base_lines[cursor:c_end])
    return out


def three_way_merge_text(
    base: str,
    ours: str,
    theirs: str,
    *,
    path: str = "<memory>",
) -> ThreeWayMergeResult:
    """Deterministic line-level three-way merge with explicit conflict detection (no external diff3 required)."""
    if ours == base:
        return ThreeWayMergeResult(ok=True, merged_text=theirs)
    if theirs == base:
        return ThreeWayMergeResult(ok=True, merged_text=ours)
    if ours == theirs:
        return ThreeWayMergeResult(ok=True, merged_text=ours)

    base_lines = base.splitlines(keepends=True)
    ours_lines = ours.splitlines(keepends=True)
    theirs_lines = theirs.splitlines(keepends=True)

    o_hunks = _diff_hunks(base_lines, ours_lines)
    t_hunks = _diff_hunks(base_lines, theirs_lines)

    merged: list[str] = []
    conflicts: list[MergeConflict] = []
    pos = 0
    i = 0
    j = 0

    while i < len(o_hunks) and j < len(t_hunks):
        o1, o2, o_rep = o_hunks[i]
        t1, t2, t_rep = t_hunks[j]
        if o2 < t1:
            merged.extend(base_lines[pos:o1])
            merged.extend(o_rep)
            pos = o2
            i += 1
        elif t2 < o1:
            merged.extend(base_lines[pos:t1])
            merged.extend(t_rep)
            pos = t2
            j += 1
        else:
            c_start = min(o1, t1)
            c_end = max(o2, t2)
            o_cluster = [o_hunks[i]]
            t_cluster = [t_hunks[j]]
            i += 1
            j += 1
            grew = True
            while grew:
                grew = False
                while i < len(o_hunks) and o_hunks[i][0] <= c_end:
                    c_end = max(c_end, o_hunks[i][1])
                    o_cluster.append(o_hunks[i])
                    i += 1
                    grew = True
                while j < len(t_hunks) and t_hunks[j][0] <= c_end:
                    c_end = max(c_end, t_hunks[j][1])
                    t_cluster.append(t_hunks[j])
                    j += 1
                    grew = True

            merged.extend(base_lines[pos:c_start])
            ours_chunk = _apply_hunk_cluster(base_lines, o_cluster, c_start, c_end)
            theirs_chunk = _apply_hunk_cluster(base_lines, t_cluster, c_start, c_end)
            if ours_chunk == theirs_chunk:
                merged.extend(ours_chunk)
            else:
                conflicts.append(
                    MergeConflict(
                        path=path,
                        reason="overlapping_hunk_conflict",
                        start_line=c_start + 1,
                        end_line=max(c_start + 1, c_end),
                        base_excerpt="".join(base_lines[c_start:c_end]),
                        ours_excerpt="".join(ours_chunk),
                        theirs_excerpt="".join(theirs_chunk),
                    )
                )
            pos = c_end

    while i < len(o_hunks):
        o1, o2, o_rep = o_hunks[i]
        merged.extend(base_lines[pos:o1])
        merged.extend(o_rep)
        pos = o2
        i += 1

    while j < len(t_hunks):
        t1, t2, t_rep = t_hunks[j]
        merged.extend(base_lines[pos:t1])
        merged.extend(t_rep)
        pos = t2
        j += 1

    merged.extend(base_lines[pos:])
    if conflicts:
        return ThreeWayMergeResult(ok=False, merged_text=None, conflicts=tuple(conflicts))
    return ThreeWayMergeResult(ok=True, merged_text="".join(merged))


@dataclass
class RetainedProposal:
    """Non-destructive staged patch changeset held outside the live workspace until apply/discard."""

    proposal_id: str
    root: Path
    staging_dir: Path
    plan: PermissionPlan
    writes: dict[str, str]
    deletes: list[str]
    base_files: dict[str, str | None]
    base_hashes: dict[str, str | None]
    base_inodes: dict[str, tuple[int, int] | None]
    status: str = "staged"
    commit_verdict: CommitGateVerdict | None = None

    def touched_paths(self) -> list[str]:
        return sorted(set(self.writes) | set(self.deletes))

    def staged_path(self, rel: str) -> Path:
        norm = "/".join(_normalize_relative_parts(rel))
        if norm not in self.writes:
            raise KeyError(f"path {rel!r} is not in retained proposal writes")
        return self.staging_dir / "workspace" / norm

    def read_staged(self, rel: str) -> str:
        return self.staged_path(rel).read_text(encoding="utf-8")

    def unified_diff(self, rel: str) -> str:
        norm = "/".join(_normalize_relative_parts(rel))
        base = self.base_files.get(norm)
        proposed = self.writes.get(norm)
        base_lines = [] if base is None else base.splitlines(keepends=True)
        prop_lines = [] if proposed is None else proposed.splitlines(keepends=True)
        return "".join(
            difflib.unified_diff(
                base_lines,
                prop_lines,
                fromfile=f"a/{norm}",
                tofile=f"b/{norm}",
            )
        )


@dataclass
class ProposalApplyResult:
    ok: bool
    proposal_id: str
    status: str
    applied_writes: list[str] = field(default_factory=list)
    applied_deletes: list[str] = field(default_factory=list)
    merged_files: list[str] = field(default_factory=list)
    conflicts: list[MergeConflict] = field(default_factory=list)
    commit_verdict: CommitGateVerdict | None = None
    error: str = ""


def _sha256_text(text: str | None) -> str | None:
    if text is None:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _materialize_isolated_overlay(
    canon_root: Path,
    overlay_dir: Path,
    writes: dict[str, str],
    deletes: Sequence[str],
    spec: ConfinementSpec,
) -> None:
    """Copy non-symlink, bounded regular workspace files into ``overlay_dir`` and apply candidate delta."""
    overlay_dir.mkdir(parents=True, exist_ok=True)
    delete_set = set(deletes)
    copied_files = 0
    copied_bytes = 0
    for dirpath, dirnames, filenames in os.walk(canon_root, followlinks=False):
        dirnames[:] = [
            d
            for d in sorted(dirnames)
            if d != ".git" and not os.path.islink(os.path.join(dirpath, d))
        ]
        for fname in sorted(filenames):
            src = Path(dirpath) / fname
            try:
                st = os.lstat(src)
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                continue
            rel = str(src.relative_to(canon_root))
            if rel in delete_set or rel in writes:
                continue
            if _path_matches_any_root(src, spec.protected_paths) is not None:
                continue
            if copied_files >= DEFAULT_MAX_FILES or copied_bytes + st.st_size > DEFAULT_MAX_BYTES:
                continue
            dst = overlay_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            copied_files += 1
            copied_bytes += st.st_size

    for rel, content in sorted(writes.items()):
        dst = overlay_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")


def stage_retained_proposal(
    root: Path | str,
    files: dict[str, str],
    deletes: Sequence[str] = (),
    *,
    permission_plan: PermissionPlan | None = None,
    egress_tracker: EgressTaintTracker | None = None,
    self_check: bool = True,
    verify_fn: Verifier | None = None,
    staging_root: Path | str | None = None,
    fail_on_taint: bool = False,
) -> RetainedProposal:
    """Stage edits into an isolated ``RetainedProposal`` WITHOUT modifying the live workspace ``root``."""
    _require_shepherd_enabled()
    if verify_fn is not None:
        assert_non_neural_monitor(CARRIER_MONITOR, handler=verify_fn)
    canon_root = Path(os.path.realpath(str(root)))
    plan = permission_plan or build_permission_plan(writable_roots=(str(canon_root),))
    spec = plan.confinement

    canon_writes: dict[str, str] = {}
    for rel, content in files.items():
        target = confine_path(canon_root, rel, spec)
        canon_writes[str(target.relative_to(canon_root))] = content
    canon_deletes: list[str] = []
    for d in deletes:
        target = confine_path(canon_root, d, spec, for_delete=True)
        canon_rel = str(target.relative_to(canon_root))
        if canon_rel not in canon_deletes:
            canon_deletes.append(canon_rel)
    if not canon_writes and not canon_deletes:
        raise ValueError("no valid file blocks parsed from model output")

    verdict = verify_commit_gate(
        canon_root,
        canon_writes,
        canon_deletes,
        permission_plan=plan,
        egress_tracker=egress_tracker,
        self_check=self_check,
        verify_fn=verify_fn,
        fail_on_taint=fail_on_taint,
    )
    if not verdict.ok:
        if any("egress_taint" in r or "secret_taint" in r or "tainted_secret" in r for r in verdict.reasons):
            raise EgressTaintError(
                str(canon_root),
                verdict.reasons[0],
                tainted=verdict.tainted,
                detail="; ".join(verdict.reasons),
            )
        raise ConfinementViolationError(
            str(canon_root),
            "commit_gate_refused",
            "; ".join(verdict.reasons),
        )

    base_files: dict[str, str | None] = {}
    base_hashes: dict[str, str | None] = {}
    base_inodes: dict[str, tuple[int, int] | None] = {}
    for rel in sorted(set(canon_writes) | set(canon_deletes)):
        text, inode = _read_file_confined(canon_root, rel, spec)
        base_files[rel] = text
        base_hashes[rel] = _sha256_text(text)
        base_inodes[rel] = inode

    stage_parent = Path(staging_root) if staging_root is not None else None
    if stage_parent is not None:
        stage_parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(
        tempfile.mkdtemp(
            prefix="epyc-shepherd-proposal-",
            dir=str(stage_parent) if stage_parent is not None else None,
        )
    )
    overlay_dir = stage_dir / "workspace"
    try:
        _materialize_isolated_overlay(canon_root, overlay_dir, canon_writes, canon_deletes, spec)
        if self_check:
            for rel, content in sorted(canon_writes.items()):
                if rel.endswith(".py"):
                    compile(content, str(overlay_dir / rel), "exec")
        _run_verifier(verify_fn, overlay_dir)
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    id_payload = json.dumps(
        {
            "plan_digest": plan.digest,
            "base_hashes": base_hashes,
            "write_hashes": {k: _sha256_text(v) for k, v in sorted(canon_writes.items())},
            "deletes": sorted(canon_deletes),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    proposal_id = "prop_" + hashlib.sha256(id_payload).hexdigest()[:16]

    manifest = {
        "proposal_id": proposal_id,
        "root": str(canon_root),
        "plan_digest": plan.digest,
        "writes": sorted(canon_writes),
        "deletes": sorted(canon_deletes),
        "base_hashes": base_hashes,
    }
    (stage_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return RetainedProposal(
        proposal_id=proposal_id,
        root=canon_root,
        staging_dir=stage_dir,
        plan=plan,
        writes=canon_writes,
        deletes=canon_deletes,
        base_files=base_files,
        base_hashes=base_hashes,
        base_inodes=base_inodes,
        status="staged",
        commit_verdict=verdict,
    )


def discard_retained_proposal(proposal: RetainedProposal) -> None:
    """Discard a retained proposal cleanly without ever mutating the live workspace."""
    _require_shepherd_enabled()
    if proposal.staging_dir.exists():
        shutil.rmtree(proposal.staging_dir, ignore_errors=True)
    proposal.status = "discarded"


def apply_retained_proposal(
    proposal: RetainedProposal,
    *,
    egress_tracker: EgressTaintTracker | None = None,
    self_check: bool = True,
    verify_fn: Verifier | None = None,
    fail_on_taint: bool = False,
    cleanup_on_apply: bool = True,
    raise_on_conflict: bool = False,
) -> ProposalApplyResult:
    """Three-way merge a ``RetainedProposal`` onto the (possibly moved) live workspace atomically.

    - Re-verifies filesystem confinement (symlink/inode/hardlink/readonly) on live ``root``.
    - Merges every file against ``(base, current_live_ours, proposed_theirs)``.
    - Refuses atomically (writes zero files) on ANY conflict, confinement failure, egress taint
      block, syntax error, or verifier failure.
    """
    _require_shepherd_enabled()
    if verify_fn is not None:
        assert_non_neural_monitor(CARRIER_MONITOR, handler=verify_fn)

    if proposal.status != "staged":
        return ProposalApplyResult(
            ok=False,
            proposal_id=proposal.proposal_id,
            status="rejected",
            error=f"cannot apply proposal in status {proposal.status!r}",
        )

    canon_root = proposal.root
    spec = proposal.plan.confinement

    # 1. Re-verify confinement and read current live workspace state safely via O_NOFOLLOW.
    current_files: dict[str, str | None] = {}
    current_inodes: dict[str, tuple[int, int] | None] = {}
    try:
        for rel in proposal.touched_paths():
            for_delete = rel in proposal.deletes and rel not in proposal.writes
            confine_path(canon_root, rel, spec, for_delete=for_delete)
            text, inode = _read_file_confined(canon_root, rel, spec)
            current_files[rel] = text
            current_inodes[rel] = inode
    except ConfinementViolationError as exc:
        return ProposalApplyResult(
            ok=False,
            proposal_id=proposal.proposal_id,
            status="rejected",
            error=f"{type(exc).__name__}: {exc}",
        )

    # 2. Three-way merge every write and delete BEFORE mutating anything on disk.
    final_writes: dict[str, str] = {}
    final_deletes: list[str] = []
    merged_files: list[str] = []
    conflicts: list[MergeConflict] = []

    for rel, theirs in sorted(proposal.writes.items()):
        base = proposal.base_files.get(rel)
        ours = current_files.get(rel)
        if base is None:
            if ours is None or ours == theirs:
                final_writes[rel] = theirs
            else:
                conflicts.append(
                    MergeConflict(
                        path=rel,
                        reason="add_add_conflict",
                        ours_excerpt=ours,
                        theirs_excerpt=theirs,
                    )
                )
        elif ours is None:
            if theirs != base:
                conflicts.append(
                    MergeConflict(
                        path=rel,
                        reason="delete_modify_conflict",
                        base_excerpt=base,
                        theirs_excerpt=theirs,
                    )
                )
        else:
            merge_res = three_way_merge_text(base, ours, theirs, path=rel)
            if not merge_res.ok or merge_res.merged_text is None:
                conflicts.extend(merge_res.conflicts)
            else:
                final_writes[rel] = merge_res.merged_text
                if ours != base and theirs != base and ours != theirs:
                    merged_files.append(rel)

    for rel in sorted(proposal.deletes):
        base = proposal.base_files.get(rel)
        ours = current_files.get(rel)
        if ours is None:
            continue  # convergent delete
        if base is not None and ours != base:
            conflicts.append(
                MergeConflict(
                    path=rel,
                    reason="modify_delete_conflict",
                    base_excerpt=base,
                    ours_excerpt=ours,
                )
            )
        else:
            final_deletes.append(rel)

    if conflicts:
        msg = f"three-way merge conflict in {len(conflicts)} region(s): {[c.path for c in conflicts]}"
        if raise_on_conflict:
            raise ProposalConflictError(msg)
        return ProposalApplyResult(
            ok=False,
            proposal_id=proposal.proposal_id,
            status="conflict",
            conflicts=conflicts,
            error=msg,
        )

    # 3. Run commit-time verification gate on the merged result before touching live files.
    verdict = verify_commit_gate(
        canon_root,
        final_writes,
        final_deletes,
        permission_plan=proposal.plan,
        egress_tracker=egress_tracker,
        self_check=self_check,
        verify_fn=verify_fn,
        fail_on_taint=fail_on_taint,
    )
    if not verdict.ok:
        return ProposalApplyResult(
            ok=False,
            proposal_id=proposal.proposal_id,
            status="rejected",
            commit_verdict=verdict,
            error=f"commit gate refused apply: {'; '.join(verdict.reasons)}",
        )

    # 4. Atomic apply with snapshot & rollback on verifier or I/O error.
    snapshot: dict[str, tuple[bool, str | None]] = {
        rel: (current_files[rel] is not None, current_files[rel])
        for rel in sorted(set(final_writes) | set(final_deletes))
    }

    def _rollback() -> None:
        for rel, (existed, old_text) in snapshot.items():
            if existed and old_text is not None:
                _write_file_confined(canon_root, rel, old_text, spec)
            else:
                _unlink_file_confined(canon_root, rel, spec)

    try:
        for rel, content in sorted(final_writes.items()):
            _write_file_confined(
                canon_root,
                rel,
                content,
                spec,
                expected_inode=current_inodes.get(rel),
            )
        for rel in final_deletes:
            _unlink_file_confined(canon_root, rel, spec)
        if self_check:
            for rel, content in sorted(final_writes.items()):
                if rel.endswith(".py"):
                    compile(content, str(canon_root / rel), "exec")
        _run_verifier(verify_fn, canon_root)
    except Exception as exc:
        _rollback()
        return ProposalApplyResult(
            ok=False,
            proposal_id=proposal.proposal_id,
            status="rejected",
            commit_verdict=verdict,
            error=f"{type(exc).__name__}: {exc}",
        )

    proposal.status = "applied"
    proposal.commit_verdict = verdict
    if cleanup_on_apply and proposal.staging_dir.exists():
        shutil.rmtree(proposal.staging_dir, ignore_errors=True)
    return ProposalApplyResult(
        ok=True,
        proposal_id=proposal.proposal_id,
        status="applied",
        applied_writes=sorted(final_writes),
        applied_deletes=sorted(final_deletes),
        merged_files=sorted(merged_files),
        commit_verdict=verdict,
    )


def _apply_edit_transaction_shepherd(
    root: Path | str,
    files: dict[str, str],
    deletes: list[str],
    *,
    self_check: bool = True,
    verify_fn: Verifier | None = None,
    permission_plan: PermissionPlan | None = None,
    egress_tracker: EgressTaintTracker | None = None,
    stage_retained: bool = False,
    staging_root: Path | str | None = None,
    fail_on_taint: bool = False,
) -> EditResult:
    """Flag-ON Shepherd path for ``apply_edit_transaction``."""
    if verify_fn is not None:
        assert_non_neural_monitor(CARRIER_MONITOR, handler=verify_fn)

    canon_root = Path(os.path.realpath(str(root)))
    plan = permission_plan or build_permission_plan(writable_roots=(str(canon_root),))
    spec = plan.confinement

    rejected: list[str] = []
    canon_writes: dict[str, str] = {}
    confinement_errors: list[str] = []
    for rel, content in files.items():
        try:
            target = confine_path(canon_root, rel, spec)
            canon_writes[str(target.relative_to(canon_root))] = content
        except ConfinementViolationError as exc:
            rejected.append(rel)
            confinement_errors.append(str(exc))
    canon_deletes: list[str] = []
    for d in deletes:
        try:
            target = confine_path(canon_root, d, spec, for_delete=True)
            canon_deletes.append(str(target.relative_to(canon_root)))
        except ConfinementViolationError as exc:
            rejected.append(d)
            confinement_errors.append(str(exc))
    if rejected:
        return EditResult(
            ok=False,
            rejected=rejected,
            error=f"confinement rejected path(s) — transaction aborted: {'; '.join(confinement_errors)}",
        )
    if not canon_writes and not canon_deletes:
        return EditResult(ok=False, rejected=rejected, error="no valid file blocks parsed from model output")

    if stage_retained:
        try:
            proposal = stage_retained_proposal(
                canon_root,
                canon_writes,
                canon_deletes,
                permission_plan=plan,
                egress_tracker=egress_tracker,
                self_check=self_check,
                verify_fn=verify_fn,
                staging_root=staging_root,
                fail_on_taint=fail_on_taint,
            )
        except NeuralContainmentDelegationError:
            raise
        except Exception as exc:
            return EditResult(
                ok=False,
                rejected=rejected,
                error=f"{type(exc).__name__}: {exc}",
            )
        return EditResult(
            ok=True,
            written=[],
            deleted=[],
            rejected=rejected,
            staged=sorted(proposal.writes),
            proposal=proposal,
            commit_verdict=proposal.commit_verdict,
            summary=(
                f"retained proposal staged ({proposal.proposal_id}): "
                f"{len(proposal.writes)} write(s), {len(proposal.deletes)} delete(s)"
            ),
        )

    # Direct confined transactional apply (with commit-time verification gate + O_NOFOLLOW writes).
    verdict = verify_commit_gate(
        canon_root,
        canon_writes,
        canon_deletes,
        permission_plan=plan,
        egress_tracker=egress_tracker,
        self_check=self_check,
        verify_fn=verify_fn,
        fail_on_taint=fail_on_taint,
    )
    if not verdict.ok:
        return EditResult(
            ok=False,
            rejected=rejected,
            commit_verdict=verdict,
            error=f"commit gate refused transaction: {'; '.join(verdict.reasons)}",
        )

    snapshot: dict[str, tuple[bool, str | None, tuple[int, int] | None]] = {}
    try:
        for rel in sorted(set(canon_writes) | set(canon_deletes)):
            text, inode = _read_file_confined(canon_root, rel, spec)
            snapshot[rel] = (text is not None, text, inode)
    except ConfinementViolationError as exc:
        return EditResult(ok=False, rejected=[exc.path], commit_verdict=verdict, error=f"{type(exc).__name__}: {exc}")

    def _rollback() -> None:
        for rel, (existed, old_text, _inode) in snapshot.items():
            if existed and old_text is not None:
                _write_file_confined(canon_root, rel, old_text, spec)
            else:
                _unlink_file_confined(canon_root, rel, spec)

    try:
        for rel, content in sorted(canon_writes.items()):
            _write_file_confined(canon_root, rel, content, spec, expected_inode=snapshot[rel][2])
        for rel in canon_deletes:
            _unlink_file_confined(canon_root, rel, spec)
        if self_check:
            for rel, content in sorted(canon_writes.items()):
                if rel.endswith(".py"):
                    compile(content, str(canon_root / rel), "exec")
        _run_verifier(verify_fn, canon_root)
    except Exception as exc:
        _rollback()
        return EditResult(
            ok=False,
            rejected=rejected,
            commit_verdict=verdict,
            error=f"{type(exc).__name__}: {exc}",
        )

    from src.repl_environment.edit_receipts import describe_edits

    deleted_paths = set(canon_deletes)
    return EditResult(
        ok=True,
        written=sorted(canon_writes),
        deleted=sorted(canon_deletes),
        rejected=rejected,
        commit_verdict=verdict,
        change_summary=describe_edits(
            (rel, old, None if rel in deleted_paths else canon_writes[rel])
            for rel, (_, old, _) in snapshot.items()
        ),
        summary=f"confined edit transaction applied: {len(canon_writes)} write(s), {len(canon_deletes)} delete(s)",
    )


# ---------------------------------------------------------------------------
# NOCA evidence-cited completion gate (default OFF: ORCHESTRATOR_EDIT_EVIDENCE_GATE=1)
# ---------------------------------------------------------------------------
def evidence_gate_enabled() -> bool:
    return os.environ.get("ORCHESTRATOR_EDIT_EVIDENCE_GATE") == "1"


def observation_hash(observation: str | bytes) -> str:
    data = observation.encode("utf-8") if isinstance(observation, str) else observation
    return hashlib.sha256(data).hexdigest()


def check_completion_evidence(
    requirements: Sequence[dict[str, Any]],
    observations: dict[str, str | bytes],
    *,
    enabled: bool | None = None,
) -> tuple[bool, list[str]]:
    """Each requirement ``{"id", "obs_id", "sha256"}`` must cite a recorded observation
    whose recomputed hash matches. Disabled => always (True, []). Enabled with no
    requirements fails closed."""
    on = evidence_gate_enabled() if enabled is None else enabled
    if not on:
        return True, []
    if not requirements:
        return False, ["no evidence-cited requirements"]
    problems: list[str] = []
    for req in requirements:
        rid, oid = str(req.get("id", "?")), req.get("obs_id")
        if oid not in observations:
            problems.append(f"{rid}: observation {oid!r} not recorded")
        elif observation_hash(observations[oid]) != req.get("sha256"):
            problems.append(f"{rid}: observation hash mismatch")
    return (not problems), problems
