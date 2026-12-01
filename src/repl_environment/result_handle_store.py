"""CM-5: Addressable result handles and branch-replayed commit-on-success store.

Provides a deterministic, size-capped JSON handle store where:

1. Writes staged during a REPL cell (``begin_cell`` -> ``stage_store``) are
   committed ONLY when the cell succeeds (``commit_cell``); ``abort_cell``
   discards staged writes with zero leakage into the committed log.
2. Handle names are strictly validated against ``^[A-Za-z][A-Za-z0-9_.-]{0,63}$``
   with explicit rejection of path traversal (``..``, ``/``, ``\\``) and
   control characters.
3. Per-handle (default ``256 KiB`` = ``262144`` UTF-8 bytes), per-session
   (default ``4 MiB``), and handle-count (default ``256``) caps fail closed
   with explicit ``HandleSizeLimitError`` / ``HandleQuotaError`` — never
   silently truncating payloads.
4. Multi-level branching (``fork_branch``) and deterministic replay
   (``replay_branch``) reconstruct exact handle state along the ancestor chain
   in commit order with strict sibling-branch isolation.
5. JSONL persistence (``save_jsonl`` / ``load_jsonl``) verifies per-record
   payload SHA-256 digests, envelope SHA-256 digests, and a whole-log manifest
   chain hash, failing closed on any tampering.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterator

from src.repl_environment.types import REPLError

DEFAULT_MAX_HANDLE_BYTES = 256 * 1024  # 262,144 bytes UTF-8
DEFAULT_MAX_SESSION_BYTES = 4 * 1024 * 1024  # 4 MiB UTF-8
DEFAULT_MAX_HANDLES = 256
DEFAULT_ROOT_BRANCH = "main"

HANDLE_NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}\Z")
BRANCH_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_MAX_CELL_ID_LEN = 128


class ResultHandleError(REPLError):
    """Base exception for addressable result-handle store failures."""


class HandleNameError(ResultHandleError, ValueError):
    """Raised when a handle name or branch identifier violates naming rules."""


class HandlePayloadError(ResultHandleError, ValueError):
    """Raised when a handle payload cannot be canonically JSON-encoded."""


class HandleSizeLimitError(ResultHandleError, ValueError):
    """Raised when a single handle payload exceeds the per-handle UTF-8 cap."""


class HandleQuotaError(ResultHandleError, ValueError):
    """Raised when staging/committing would exceed session byte or count caps."""


class HandleBranchError(ResultHandleError, ValueError):
    """Raised on invalid branch lineage, missing branch, or invalid fork point."""


class HandleTransactionError(ResultHandleError, RuntimeError):
    """Raised on invalid cell transaction state transitions."""


class HandleIntegrityError(ResultHandleError, ValueError):
    """Raised when persisted JSONL or record digests fail verification."""


class HandleNotFoundError(ResultHandleError, KeyError):
    """Raised when a requested handle does not exist on the target branch."""


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def validate_handle_name(name: str) -> str:
    """Validate and return a canonical handle name, or raise HandleNameError."""
    if not isinstance(name, str) or not name:
        raise HandleNameError("Handle name must be a non-empty string")
    if _has_control_chars(name):
        raise HandleNameError(f"Handle name {name!r} contains control characters")
    if ".." in name or "/" in name or "\\" in name:
        raise HandleNameError(f"Handle name {name!r} contains forbidden path-traversal characters")
    if not HANDLE_NAME_PATTERN.fullmatch(name):
        raise HandleNameError(
            f"Handle name {name!r} must match ^[A-Za-z][A-Za-z0-9_.-]{{0,63}}$"
        )
    return name


def validate_branch_id(branch_id: str) -> str:
    """Validate and return a branch identifier, or raise HandleBranchError."""
    if not isinstance(branch_id, str) or not branch_id:
        raise HandleBranchError("Branch ID must be a non-empty string")
    if _has_control_chars(branch_id):
        raise HandleBranchError(f"Branch ID {branch_id!r} contains control characters")
    if ".." in branch_id or "/" in branch_id or "\\" in branch_id:
        raise HandleBranchError(
            f"Branch ID {branch_id!r} contains forbidden path-traversal characters"
        )
    if not BRANCH_ID_PATTERN.fullmatch(branch_id):
        raise HandleBranchError(
            f"Branch ID {branch_id!r} must match ^[A-Za-z0-9][A-Za-z0-9_.-]{{0,63}}$"
        )
    return branch_id


def validate_cell_id(cell_id: str) -> str:
    """Validate and return a cell identifier, or raise HandleTransactionError."""
    if not isinstance(cell_id, str) or not cell_id.strip():
        raise HandleTransactionError("cell_id must be a non-empty string")
    if len(cell_id) > _MAX_CELL_ID_LEN:
        raise HandleTransactionError(
            f"cell_id exceeds maximum length of {_MAX_CELL_ID_LEN} characters"
        )
    if _has_control_chars(cell_id):
        raise HandleTransactionError(f"cell_id {cell_id!r} contains control characters")
    return cell_id


def _canonical_json_bytes(obj: Any) -> tuple[str, bytes, int, str]:
    """Serialize *obj* deterministically and compute UTF-8 size and SHA-256."""
    try:
        payload_json = json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise HandlePayloadError(f"Handle payload is not valid JSON: {exc}") from exc
    encoded = payload_json.encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    return payload_json, encoded, len(encoded), digest


def _envelope_digest(fields: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest over a JSONL entry without envelope_sha256."""
    canonical = json.dumps(
        fields,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _strip_handle_prefix(handle_or_name: str) -> str:
    if not isinstance(handle_or_name, str):
        raise HandleNameError("Handle reference must be a string")
    raw = handle_or_name[7:] if handle_or_name.startswith("handle:") else handle_or_name
    return validate_handle_name(raw)


@dataclass(frozen=True)
class HandleRecord:
    """Immutable record representing one staged or committed handle mutation."""

    handle_name: str
    branch_id: str
    parent_branch_id: str | None
    cell_id: str
    seq: int
    sha256: str
    byte_size: int
    payload_json: str
    committed: bool

    def verify_integrity(self) -> None:
        """Verify payload JSON validity, UTF-8 byte size, and SHA-256 digest."""
        if not isinstance(self.payload_json, str):
            raise HandleIntegrityError("payload_json must be a string")
        encoded = self.payload_json.encode("utf-8")
        if len(encoded) != self.byte_size:
            raise HandleIntegrityError(
                f"Handle {self.handle_name!r} byte_size mismatch: "
                f"expected {self.byte_size}, actual {len(encoded)}"
            )
        actual_sha = hashlib.sha256(encoded).hexdigest()
        if actual_sha != self.sha256:
            raise HandleIntegrityError(
                f"Handle {self.handle_name!r} sha256 mismatch: "
                f"expected {self.sha256}, actual {actual_sha}"
            )
        try:
            json.loads(self.payload_json)
        except (TypeError, ValueError) as exc:
            raise HandleIntegrityError(
                f"Handle {self.handle_name!r} payload_json is not valid JSON: {exc}"
            ) from exc

    def decode(self) -> Any:
        """Verify integrity and decode the JSON payload."""
        self.verify_integrity()
        return json.loads(self.payload_json)

    def to_dict(self) -> dict[str, Any]:
        """Convert record to a plain JSON-serializable dictionary."""
        return {
            "handle_name": self.handle_name,
            "branch_id": self.branch_id,
            "parent_branch_id": self.parent_branch_id,
            "cell_id": self.cell_id,
            "seq": self.seq,
            "sha256": self.sha256,
            "byte_size": self.byte_size,
            "payload_json": self.payload_json,
            "committed": self.committed,
        }


@dataclass(frozen=True)
class BranchInfo:
    """Metadata describing a branch in the handle store lineage."""

    branch_id: str
    parent_branch_id: str | None
    fork_seq: int


@dataclass
class _ActiveCell:
    """In-flight staged writes for a single REPL cell execution."""

    cell_id: str
    branch_id: str
    staged: dict[str, HandleRecord] = field(default_factory=dict)


class ResultHandleStore:
    """Commit-on-success, branch-replayed, size-capped JSON result handle store."""

    def __init__(
        self,
        *,
        max_handle_bytes: int = DEFAULT_MAX_HANDLE_BYTES,
        max_session_bytes: int = DEFAULT_MAX_SESSION_BYTES,
        max_handles: int = DEFAULT_MAX_HANDLES,
        root_branch: str = DEFAULT_ROOT_BRANCH,
    ) -> None:
        if isinstance(max_handle_bytes, bool) or not isinstance(max_handle_bytes, int) or max_handle_bytes <= 0:
            raise HandleSizeLimitError("max_handle_bytes must be a positive integer")
        if isinstance(max_session_bytes, bool) or not isinstance(max_session_bytes, int) or max_session_bytes <= 0:
            raise HandleQuotaError("max_session_bytes must be a positive integer")
        if isinstance(max_handles, bool) or not isinstance(max_handles, int) or max_handles <= 0:
            raise HandleQuotaError("max_handles must be a positive integer")

        root = validate_branch_id(root_branch)
        self._max_handle_bytes = max_handle_bytes
        self._max_session_bytes = max_session_bytes
        self._max_handles = max_handles
        self._root_branch = root
        self._active_branch = root
        self._branches: dict[str, BranchInfo] = {
            root: BranchInfo(branch_id=root, parent_branch_id=None, fork_seq=0)
        }
        self._records: list[HandleRecord] = []
        self._last_seq = 0
        self._active_cell: _ActiveCell | None = None

    @property
    def max_handle_bytes(self) -> int:
        return self._max_handle_bytes

    @property
    def max_session_bytes(self) -> int:
        return self._max_session_bytes

    @property
    def max_handles(self) -> int:
        return self._max_handles

    @property
    def root_branch(self) -> str:
        return self._root_branch

    @property
    def active_branch(self) -> str:
        return self._active_branch

    @property
    def active_cell_id(self) -> str | None:
        return self._active_cell.cell_id if self._active_cell is not None else None

    @property
    def last_seq(self) -> int:
        return self._last_seq

    def _require_branch(self, branch_id: str) -> BranchInfo:
        if branch_id not in self._branches:
            raise HandleBranchError(f"Unknown branch: {branch_id!r}")
        return self._branches[branch_id]

    def get_branch_info(self, branch_id: str) -> BranchInfo:
        """Return lineage metadata for *branch_id*."""
        return self._require_branch(branch_id)

    def list_branches(self) -> list[BranchInfo]:
        """Return all registered branches in creation order."""
        return list(self._branches.values())

    def switch_branch(self, branch_id: str) -> None:
        """Switch the default active branch when no cell is open."""
        if self._active_cell is not None:
            raise HandleTransactionError(
                f"Cannot switch branch while cell {self._active_cell.cell_id!r} is active"
            )
        self._require_branch(branch_id)
        self._active_branch = branch_id

    def _lineage_records(self, branch_id: str) -> list[HandleRecord]:
        """Collect all committed records visible to *branch_id* in commit order."""
        self._require_branch(branch_id)
        collected: list[HandleRecord] = []
        cursor: str | None = branch_id
        cutoff: int | None = None
        seen: set[str] = set()

        while cursor is not None:
            if cursor in seen:
                raise HandleBranchError(f"Cycle detected in branch lineage at {cursor!r}")
            seen.add(cursor)
            meta = self._branches[cursor]
            for rec in self._records:
                if rec.committed and rec.branch_id == cursor:
                    if cutoff is None or rec.seq <= cutoff:
                        collected.append(rec)
            if meta.parent_branch_id is None:
                break
            cutoff = meta.fork_seq if cutoff is None else min(cutoff, meta.fork_seq)
            cursor = meta.parent_branch_id

        collected.sort(key=lambda r: r.seq)
        return collected

    def replay_records(self, branch_id: str | None = None) -> list[HandleRecord]:
        """Return committed records along *branch_id*'s ancestor chain in commit order."""
        target = self._active_branch if branch_id is None else branch_id
        return self._lineage_records(target)

    def replay_branch(self, branch_id: str | None = None) -> dict[str, HandleRecord]:
        """Reconstruct committed handle state for *branch_id* along its ancestor chain."""
        state: dict[str, HandleRecord] = {}
        for rec in self.replay_records(branch_id):
            state[rec.handle_name] = rec
        return state

    def replay_values(self, branch_id: str | None = None) -> dict[str, Any]:
        """Reconstruct decoded JSON values for *branch_id* in commit order."""
        return {name: rec.decode() for name, rec in self.replay_branch(branch_id).items()}

    def _effective_branch_view(
        self,
        branch_id: str,
        *,
        include_staged: bool,
    ) -> dict[str, HandleRecord]:
        view = self.replay_branch(branch_id)
        if (
            include_staged
            and self._active_cell is not None
            and self._active_cell.branch_id == branch_id
        ):
            view.update(self._active_cell.staged)
        return view

    def begin_cell(self, cell_id: str, branch_id: str | None = None) -> None:
        """Start a transactional cell on *branch_id* (defaults to ``active_branch``)."""
        valid_cell = validate_cell_id(cell_id)
        if self._active_cell is not None:
            raise HandleTransactionError(
                f"Cell {self._active_cell.cell_id!r} is already active; "
                "commit or abort it before beginning another cell"
            )
        target_branch = self._active_branch if branch_id is None else branch_id
        self._require_branch(target_branch)
        self._active_cell = _ActiveCell(cell_id=valid_cell, branch_id=target_branch)

    def stage_store(
        self,
        name: str,
        obj: Any,
        *,
        cell_id: str | None = None,
    ) -> HandleRecord:
        """Validate, size-check, and stage a handle write inside the active cell."""
        if self._active_cell is None:
            raise HandleTransactionError("No active cell; call begin_cell() before stage_store()")
        if cell_id is not None and cell_id != self._active_cell.cell_id:
            raise HandleTransactionError(
                f"Cell mismatch: active cell is {self._active_cell.cell_id!r}, got {cell_id!r}"
            )

        valid_name = validate_handle_name(name)
        payload_json, _encoded, byte_size, digest = _canonical_json_bytes(obj)

        if byte_size > self._max_handle_bytes:
            raise HandleSizeLimitError(
                f"Handle {valid_name!r} payload is {byte_size} UTF-8 bytes, "
                f"exceeding per-handle cap of {self._max_handle_bytes} bytes"
            )

        branch_id = self._active_cell.branch_id
        branch_meta = self._branches[branch_id]
        effective = self._effective_branch_view(branch_id, include_staged=True)

        if valid_name not in effective and len(effective) >= self._max_handles:
            raise HandleQuotaError(
                f"Branch {branch_id!r} already holds {len(effective)} handles, "
                f"reaching max handle count cap of {self._max_handles}"
            )

        projected_bytes = (
            sum(rec.byte_size for key, rec in effective.items() if key != valid_name)
            + byte_size
        )
        if projected_bytes > self._max_session_bytes:
            raise HandleQuotaError(
                f"Staging handle {valid_name!r} ({byte_size} bytes) would bring branch "
                f"{branch_id!r} to {projected_bytes} bytes, exceeding session cap of "
                f"{self._max_session_bytes} bytes"
            )

        staged_record = HandleRecord(
            handle_name=valid_name,
            branch_id=branch_id,
            parent_branch_id=branch_meta.parent_branch_id,
            cell_id=self._active_cell.cell_id,
            seq=0,
            sha256=digest,
            byte_size=byte_size,
            payload_json=payload_json,
            committed=False,
        )
        self._active_cell.staged[valid_name] = staged_record
        return staged_record

    def commit_cell(self, cell_id: str) -> list[HandleRecord]:
        """Commit all writes staged in *cell_id* in deterministic staging order."""
        valid_cell = validate_cell_id(cell_id)
        if self._active_cell is None:
            raise HandleTransactionError("No active cell to commit")
        if self._active_cell.cell_id != valid_cell:
            raise HandleTransactionError(
                f"Cannot commit cell {valid_cell!r}; active cell is {self._active_cell.cell_id!r}"
            )

        staged_items = list(self._active_cell.staged.values())
        branch_id = self._active_cell.branch_id

        # Re-verify caps before mutating the committed log.
        committed_view = self.replay_branch(branch_id)
        projected = dict(committed_view)
        for item in staged_items:
            projected[item.handle_name] = item
        if len(projected) > self._max_handles:
            raise HandleQuotaError(
                f"Committing cell {valid_cell!r} would exceed max handles ({self._max_handles})"
            )
        projected_bytes = sum(rec.byte_size for rec in projected.values())
        if projected_bytes > self._max_session_bytes:
            raise HandleQuotaError(
                f"Committing cell {valid_cell!r} would exceed max session bytes ({self._max_session_bytes})"
            )

        committed_records: list[HandleRecord] = []
        for item in staged_items:
            self._last_seq += 1
            rec = HandleRecord(
                handle_name=item.handle_name,
                branch_id=item.branch_id,
                parent_branch_id=item.parent_branch_id,
                cell_id=item.cell_id,
                seq=self._last_seq,
                sha256=item.sha256,
                byte_size=item.byte_size,
                payload_json=item.payload_json,
                committed=True,
            )
            self._records.append(rec)
            committed_records.append(rec)

        self._active_cell = None
        return committed_records

    def abort_cell(self, cell_id: str) -> int:
        """Discard all staged writes in *cell_id* with zero leakage."""
        valid_cell = validate_cell_id(cell_id)
        if self._active_cell is None:
            raise HandleTransactionError("No active cell to abort")
        if self._active_cell.cell_id != valid_cell:
            raise HandleTransactionError(
                f"Cannot abort cell {valid_cell!r}; active cell is {self._active_cell.cell_id!r}"
            )
        discarded = len(self._active_cell.staged)
        self._active_cell = None
        return discarded

    @contextmanager
    def cell(self, cell_id: str, branch_id: str | None = None) -> Iterator[str]:
        """Context manager that commits on clean exit and aborts on any exception."""
        self.begin_cell(cell_id, branch_id=branch_id)
        try:
            yield cell_id
        except BaseException:
            if self._active_cell is not None and self._active_cell.cell_id == cell_id:
                self.abort_cell(cell_id)
            raise
        if self._active_cell is not None and self._active_cell.cell_id == cell_id:
            self.commit_cell(cell_id)

    def staged_handles(self) -> dict[str, HandleRecord]:
        """Return a copy of currently staged (uncommitted) handle records."""
        if self._active_cell is None:
            return {}
        return dict(self._active_cell.staged)

    def fork_branch(
        self,
        from_branch: str,
        new_branch: str,
        at_seq: int | None = None,
    ) -> BranchInfo:
        """Create *new_branch* forked from *from_branch* at committed sequence *at_seq*."""
        self._require_branch(from_branch)
        valid_new = validate_branch_id(new_branch)
        if valid_new in self._branches:
            raise HandleBranchError(f"Branch {valid_new!r} already exists")
        if self._active_cell is not None and self._active_cell.branch_id == from_branch:
            raise HandleTransactionError(
                f"Cannot fork from branch {from_branch!r} while cell "
                f"{self._active_cell.cell_id!r} is open"
            )

        visible = self._lineage_records(from_branch)
        max_visible_seq = max((rec.seq for rec in visible), default=0)

        if at_seq is None:
            fork_seq = max_visible_seq
        else:
            if isinstance(at_seq, bool) or not isinstance(at_seq, int):
                raise HandleBranchError("at_seq must be an integer or None")
            if at_seq < 0 or at_seq > max_visible_seq:
                raise HandleBranchError(
                    f"at_seq={at_seq} out of valid range [0, {max_visible_seq}] "
                    f"for branch {from_branch!r}"
                )
            fork_seq = at_seq

        info = BranchInfo(
            branch_id=valid_new,
            parent_branch_id=from_branch,
            fork_seq=fork_seq,
        )
        self._branches[valid_new] = info
        return info

    def get_record(
        self,
        handle_or_name: str,
        branch_id: str | None = None,
        *,
        include_staged: bool = False,
    ) -> HandleRecord:
        """Fetch the active ``HandleRecord`` for *handle_or_name* on *branch_id*."""
        name = _strip_handle_prefix(handle_or_name)
        target = self._active_branch if branch_id is None else branch_id
        view = self._effective_branch_view(target, include_staged=include_staged)
        rec = view.get(name)
        if rec is None:
            raise HandleNotFoundError(f"Handle {name!r} not found on branch {target!r}")
        rec.verify_integrity()
        return rec

    def load(
        self,
        handle_or_name: str,
        branch_id: str | None = None,
        *,
        include_staged: bool = True,
    ) -> Any:
        """Load and decode a handle's JSON value on *branch_id*."""
        return self.get_record(
            handle_or_name,
            branch_id=branch_id,
            include_staged=include_staged,
        ).decode()

    def branch_usage(self, branch_id: str | None = None) -> dict[str, int]:
        """Return live committed handle count and UTF-8 byte usage for *branch_id*."""
        target = self._active_branch if branch_id is None else branch_id
        state = self.replay_branch(target)
        return {
            "handle_count": len(state),
            "total_bytes": sum(rec.byte_size for rec in state.values()),
            "max_handles": self._max_handles,
            "max_session_bytes": self._max_session_bytes,
            "max_handle_bytes": self._max_handle_bytes,
        }

    def format_handle_index(self, branch_id: str | None = None) -> str:
        """Render a compact, prefix-stable reference index without payload bodies."""
        target = self._active_branch if branch_id is None else branch_id
        state = self.replay_branch(target)
        if not state:
            return ""
        ordered = sorted(state.values(), key=lambda r: (r.seq, r.handle_name))
        lines = [f"[result_handles branch={target} count={len(ordered)}]"]
        for rec in ordered:
            lines.append(
                f"- {rec.handle_name} (bytes={rec.byte_size}, "
                f"sha256={rec.sha256[:12]}, cell={rec.cell_id})"
            )
        return "\n".join(lines)

    def save_jsonl(self, path: str | Path) -> Path:
        """Persist committed branches and records to *path* as integrity-checked JSONL."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        lines: list[str] = []
        envelope_chain: list[str] = []

        for branch in self._branches.values():
            body = {
                "kind": "branch",
                "branch_id": branch.branch_id,
                "parent_branch_id": branch.parent_branch_id,
                "fork_seq": branch.fork_seq,
            }
            env_sha = _envelope_digest(body)
            envelope_chain.append(env_sha)
            entry = {**body, "envelope_sha256": env_sha}
            lines.append(
                json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
            )

        for rec in self._records:
            if not rec.committed:
                continue
            rec.verify_integrity()
            body = {"kind": "handle", **rec.to_dict()}
            env_sha = _envelope_digest(body)
            envelope_chain.append(env_sha)
            entry = {**body, "envelope_sha256": env_sha}
            lines.append(
                json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
            )

        chain_sha = hashlib.sha256("\n".join(envelope_chain).encode("utf-8")).hexdigest()
        manifest_body = {
            "kind": "manifest",
            "root_branch": self._root_branch,
            "active_branch": self._active_branch,
            "branch_count": len(self._branches),
            "record_count": len(self._records),
            "last_seq": self._last_seq,
            "chain_sha256": chain_sha,
        }
        manifest_sha = _envelope_digest(manifest_body)
        manifest_entry = {**manifest_body, "envelope_sha256": manifest_sha}
        lines.append(
            json.dumps(
                manifest_entry,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        )

        target_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return target_path

    @classmethod
    def load_jsonl(
        cls,
        path: str | Path,
        *,
        max_handle_bytes: int = DEFAULT_MAX_HANDLE_BYTES,
        max_session_bytes: int = DEFAULT_MAX_SESSION_BYTES,
        max_handles: int = DEFAULT_MAX_HANDLES,
    ) -> ResultHandleStore:
        """Load and verify a JSONL store snapshot, failing closed on any tampering."""
        source_path = Path(path)
        try:
            raw_text = source_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise HandleIntegrityError(f"JSONL file {source_path} is not valid UTF-8: {exc}") from exc

        raw_lines = [ln for ln in raw_text.splitlines() if ln.strip()]
        if not raw_lines:
            raise HandleIntegrityError(f"JSONL file {source_path} is empty")

        parsed_entries: list[dict[str, Any]] = []
        for idx, raw_line in enumerate(raw_lines, start=1):
            try:
                obj = json.loads(raw_line)
            except (TypeError, ValueError) as exc:
                raise HandleIntegrityError(
                    f"Malformed JSON on line {idx} of {source_path}: {exc}"
                ) from exc
            if not isinstance(obj, dict):
                raise HandleIntegrityError(f"Line {idx} of {source_path} must be a JSON object")
            expected_env = obj.get("envelope_sha256")
            if not isinstance(expected_env, str) or len(expected_env) != 64:
                raise HandleIntegrityError(
                    f"Missing or malformed envelope_sha256 on line {idx} of {source_path}"
                )
            body = {k: v for k, v in obj.items() if k != "envelope_sha256"}
            actual_env = _envelope_digest(body)
            if actual_env != expected_env:
                raise HandleIntegrityError(
                    f"Envelope SHA-256 mismatch on line {idx} of {source_path}"
                )
            parsed_entries.append(obj)

        manifest = parsed_entries[-1]
        if manifest.get("kind") != "manifest":
            raise HandleIntegrityError(
                f"Final line of {source_path} must be a manifest record"
            )

        root_branch = manifest.get("root_branch")
        active_branch = manifest.get("active_branch")
        if not isinstance(root_branch, str) or not isinstance(active_branch, str):
            raise HandleIntegrityError("Manifest root_branch/active_branch must be strings")

        store = cls(
            max_handle_bytes=max_handle_bytes,
            max_session_bytes=max_session_bytes,
            max_handles=max_handles,
            root_branch=root_branch,
        )
        store._branches.clear()

        envelope_chain: list[str] = []
        saw_handle = False

        for idx, entry in enumerate(parsed_entries[:-1], start=1):
            kind = entry.get("kind")
            envelope_chain.append(entry["envelope_sha256"])

            if kind == "branch":
                if saw_handle:
                    raise HandleIntegrityError(
                        f"Branch declaration on line {idx} appeared after handle records"
                    )
                branch_id = validate_branch_id(entry.get("branch_id", ""))
                parent_id = entry.get("parent_branch_id")
                fork_seq = entry.get("fork_seq")
                if isinstance(fork_seq, bool) or not isinstance(fork_seq, int) or fork_seq < 0:
                    raise HandleIntegrityError(f"Invalid fork_seq on line {idx}")
                if branch_id == root_branch:
                    if parent_id is not None or fork_seq != 0:
                        raise HandleIntegrityError(
                            f"Root branch {root_branch!r} must have parent=None and fork_seq=0"
                        )
                else:
                    if not isinstance(parent_id, str) or parent_id not in store._branches:
                        raise HandleIntegrityError(
                            f"Branch {branch_id!r} references unknown parent {parent_id!r}"
                        )
                if branch_id in store._branches:
                    raise HandleIntegrityError(f"Duplicate branch {branch_id!r} on line {idx}")
                store._branches[branch_id] = BranchInfo(
                    branch_id=branch_id,
                    parent_branch_id=parent_id,
                    fork_seq=fork_seq,
                )

            elif kind == "handle":
                saw_handle = True
                handle_name = validate_handle_name(entry.get("handle_name", ""))
                branch_id = validate_branch_id(entry.get("branch_id", ""))
                if branch_id not in store._branches:
                    raise HandleIntegrityError(
                        f"Handle record on line {idx} references unknown branch {branch_id!r}"
                    )
                branch_meta = store._branches[branch_id]
                parent_branch_id = entry.get("parent_branch_id")
                if parent_branch_id != branch_meta.parent_branch_id:
                    raise HandleIntegrityError(
                        f"Handle record on line {idx} parent_branch_id mismatch"
                    )
                cell_id = validate_cell_id(entry.get("cell_id", ""))
                seq = entry.get("seq")
                if isinstance(seq, bool) or not isinstance(seq, int) or seq <= store._last_seq:
                    raise HandleIntegrityError(
                        f"Handle record on line {idx} has non-monotonic seq {seq!r}"
                    )
                committed = entry.get("committed")
                if committed is not True:
                    raise HandleIntegrityError(
                        f"Handle record on line {idx} must have committed=True"
                    )
                sha256 = entry.get("sha256")
                byte_size = entry.get("byte_size")
                payload_json = entry.get("payload_json")
                if not isinstance(sha256, str) or isinstance(byte_size, bool) or not isinstance(byte_size, int):
                    raise HandleIntegrityError(
                        f"Handle record on line {idx} has malformed sha256/byte_size"
                    )

                rec = HandleRecord(
                    handle_name=handle_name,
                    branch_id=branch_id,
                    parent_branch_id=parent_branch_id,
                    cell_id=cell_id,
                    seq=seq,
                    sha256=sha256,
                    byte_size=byte_size,
                    payload_json=payload_json,
                    committed=True,
                )
                rec.verify_integrity()
                if rec.byte_size > store._max_handle_bytes:
                    raise HandleSizeLimitError(
                        f"Persisted handle {handle_name!r} ({rec.byte_size} bytes) "
                        f"exceeds max_handle_bytes={store._max_handle_bytes}"
                    )

                store._records.append(rec)
                store._last_seq = seq
            else:
                raise HandleIntegrityError(f"Unknown JSONL record kind {kind!r} on line {idx}")

        if root_branch not in store._branches:
            raise HandleIntegrityError(f"Root branch {root_branch!r} missing from JSONL")
        if active_branch not in store._branches:
            raise HandleIntegrityError(f"Active branch {active_branch!r} missing from JSONL")

        expected_chain = hashlib.sha256("\n".join(envelope_chain).encode("utf-8")).hexdigest()
        if manifest.get("chain_sha256") != expected_chain:
            raise HandleIntegrityError("Manifest chain_sha256 mismatch")
        if manifest.get("branch_count") != len(store._branches):
            raise HandleIntegrityError("Manifest branch_count mismatch")
        if manifest.get("record_count") != len(store._records):
            raise HandleIntegrityError("Manifest record_count mismatch")
        if manifest.get("last_seq") != store._last_seq:
            raise HandleIntegrityError("Manifest last_seq mismatch")

        # Validate per-branch replay invariants and caps on loaded store.
        for branch in store._branches.values():
            if branch.parent_branch_id is not None:
                parent_max = max(
                    (r.seq for r in store._lineage_records(branch.parent_branch_id)),
                    default=0,
                )
                if branch.fork_seq > parent_max:
                    raise HandleIntegrityError(
                        f"Branch {branch.branch_id!r} fork_seq={branch.fork_seq} exceeds parent max {parent_max}"
                    )
            state = store.replay_branch(branch.branch_id)
            if len(state) > store._max_handles:
                raise HandleQuotaError(
                    f"Loaded branch {branch.branch_id!r} exceeds max_handles={store._max_handles}"
                )
            total_bytes = sum(r.byte_size for r in state.values())
            if total_bytes > store._max_session_bytes:
                raise HandleQuotaError(
                    f"Loaded branch {branch.branch_id!r} ({total_bytes} bytes) "
                    f"exceeds max_session_bytes={store._max_session_bytes}"
                )

        store._active_branch = active_branch
        return store


__all__ = [
    "BRANCH_ID_PATTERN",
    "BranchInfo",
    "DEFAULT_MAX_HANDLES",
    "DEFAULT_MAX_HANDLE_BYTES",
    "DEFAULT_MAX_SESSION_BYTES",
    "DEFAULT_ROOT_BRANCH",
    "HANDLE_NAME_PATTERN",
    "HandleBranchError",
    "HandleIntegrityError",
    "HandleNameError",
    "HandleNotFoundError",
    "HandlePayloadError",
    "HandleQuotaError",
    "HandleRecord",
    "HandleSizeLimitError",
    "HandleTransactionError",
    "ResultHandleError",
    "ResultHandleStore",
    "validate_branch_id",
    "validate_cell_id",
    "validate_handle_name",
]
