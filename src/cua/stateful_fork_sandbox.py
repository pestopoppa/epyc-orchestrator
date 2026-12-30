"""Clean-room stateful sandbox primitives: checkpoint / restore / fork + M+N image manifests.

Directory snapshots capture regular files and directories from a quiescent workspace.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from src.routing.propensity_ope import BranchCaptureRecord

if TYPE_CHECKING:
    from src.cua.linux_sandbox_harness import ScreenGenerationApproval

_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")


class ReadOnlyMountError(PermissionError):
    """Write attempted under a read-only dataset mount."""


class ManifestDigestError(ValueError):
    """Image layer digest missing/malformed or does not match pinned content."""


class StaleForkGenerationError(RuntimeError):
    """Restore/fork bound to an older generation than the live workspace."""


def _h(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class SandboxSnapshot:
    generation: int
    files: Mapping[str, bytes]
    procs: Mapping[str, Any]
    fs_digest: str
    proc_digest: str


@dataclass(frozen=True)
class WorkspaceDirectorySnapshot:
    files: Mapping[str, bytes]
    directories: tuple[str, ...]
    fs_digest: str


def _directory_entries(root: Path) -> tuple[list[Path], list[Path]]:
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise ValueError(f"workspace root must be a directory: {root}")
    files = []
    directories = []
    pending = [root]
    while pending:
        for entry in pending.pop().iterdir():
            mode = entry.lstat().st_mode
            if stat.S_ISDIR(mode):
                directories.append(entry)
                pending.append(entry)
            elif stat.S_ISREG(mode):
                files.append(entry)
            else:
                raise ValueError(f"unsupported workspace entry: {entry}")
    return files, directories


def checkpoint_workspace_dir(path: str | Path) -> WorkspaceDirectorySnapshot:
    """Capture regular-file contents and directory structure, including empty directories."""
    root = Path(path)
    files, directories = _directory_entries(root)
    contents = {entry.relative_to(root).as_posix(): entry.read_bytes() for entry in files}
    names = tuple(sorted(entry.relative_to(root).as_posix() for entry in directories))
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    return WorkspaceDirectorySnapshot(MappingProxyType(contents), names, _h([names, hashes]))


def _validate_snapshot_paths(snapshot: WorkspaceDirectorySnapshot) -> None:
    for name in (*snapshot.directories, *snapshot.files):
        if any(part in {"", ".", ".."} for part in name.split("/")):
            raise ValueError(f"invalid workspace snapshot path: {name!r}")


def _populate_workspace_dir(snapshot: WorkspaceDirectorySnapshot, root: Path) -> None:
    for name in sorted(snapshot.directories):
        (root / name).mkdir()
    for name, data in snapshot.files.items():
        (root / name).write_bytes(data)


def restore_workspace_dir(snapshot: WorkspaceDirectorySnapshot, path: str | Path) -> None:
    """Replace the contents of an existing quiescent workspace with the snapshot."""
    _validate_snapshot_paths(snapshot)
    root = Path(path)
    files, directories = _directory_entries(root)
    for entry in files:
        entry.unlink()
    for entry in reversed(directories):
        entry.rmdir()
    _populate_workspace_dir(snapshot, root)


def fork_workspace_dir(snapshot: WorkspaceDirectorySnapshot, dest_dir: str | Path) -> None:
    """Materialize an independent copy at a new destination."""
    _validate_snapshot_paths(snapshot)
    root = Path(dest_dir)
    root.mkdir()
    _populate_workspace_dir(snapshot, root)


@dataclass(frozen=True)
class ImageLayer:
    name: str
    digest: str

    def __post_init__(self) -> None:
        if not self.name or not _DIGEST.match(self.digest or ""):
            raise ManifestDigestError(f"layer {self.name!r}: digest must be sha256:<64 hex>")


@dataclass(frozen=True)
class WorkspaceManifest:
    """M task-environment layers + N agent-harness layers, pinned independently."""

    task_env_layers: tuple[ImageLayer, ...]
    harness_layers: tuple[ImageLayer, ...]
    dataset_mounts: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.task_env_layers or not self.harness_layers:
            raise ManifestDigestError("both task-env and harness layers required")
        from src.cua.linux_sandbox_harness import EphemeralLinuxWorkspaceSpec

        object.__setattr__(self, "tools", EphemeralLinuxWorkspaceSpec.sanitized_tools(self.tools))

    @property
    def task_env_digest(self) -> str:
        return _h([[x.name, x.digest] for x in self.task_env_layers])

    @property
    def harness_digest(self) -> str:
        return _h([[x.name, x.digest] for x in self.harness_layers])

    @property
    def composed_digest(self) -> str:
        return _h([self.task_env_digest, self.harness_digest])

    def verify(self, pinned_task_env: str, pinned_harness: str) -> None:
        if self.task_env_digest != pinned_task_env:
            raise ManifestDigestError("task-environment layer digest mismatch")
        if self.harness_digest != pinned_harness:
            raise ManifestDigestError("agent-harness layer digest mismatch")


@dataclass
class StatefulSandbox:
    manifest: WorkspaceManifest | None = None
    generation: int = 0
    files: dict[str, bytes] = field(default_factory=dict)
    procs: dict[str, Any] = field(default_factory=dict)

    checkpoint_workspace_dir = staticmethod(checkpoint_workspace_dir)
    restore_workspace_dir = staticmethod(restore_workspace_dir)
    fork_workspace_dir = staticmethod(fork_workspace_dir)

    @staticmethod
    def _normalize_path(path: str) -> str:
        if ".." in path.split("/"):
            raise ReadOnlyMountError(path)
        return posixpath.normpath("/" + path.lstrip("/"))

    def _ro(self, path: str) -> bool:
        if self.manifest is None:
            return False
        for mount in self.manifest.dataset_mounts:
            normalized_mount = self._normalize_path(mount)
            if path == normalized_mount or path.startswith(normalized_mount.rstrip("/") + "/"):
                return True
        return False

    def write(self, path: str, data: bytes) -> None:
        path = self._normalize_path(path)
        if self._ro(path):
            raise ReadOnlyMountError(path)
        self.files[path] = bytes(data)
        self.generation += 1

    def delete(self, path: str) -> None:
        path = self._normalize_path(path)
        if self._ro(path):
            raise ReadOnlyMountError(path)
        self.files.pop(path)
        self.generation += 1

    def verify_cua_action(
        self,
        approval: ScreenGenerationApproval,
        current_generation: int,
        current_frame_sha256: str,
    ) -> None:
        from src.cua.linux_sandbox_harness import verify_screen_generation

        verify_screen_generation(approval, current_generation, current_frame_sha256)

    def set_proc(self, name: str, state: Any) -> None:
        self.procs[name] = json.loads(json.dumps(state))
        self.generation += 1

    def checkpoint(self) -> SandboxSnapshot:
        fs = {k: bytes(v) for k, v in self.files.items()}
        pr = json.loads(json.dumps(self.procs))
        return SandboxSnapshot(
            self.generation,
            MappingProxyType(fs),
            MappingProxyType(pr),
            _h({k: hashlib.sha256(v).hexdigest() for k, v in fs.items()}),
            _h(pr),
        )

    def restore(self, snap: SandboxSnapshot) -> None:
        if snap.generation > self.generation:
            raise StaleForkGenerationError("snapshot is from a future generation")
        self.files = {k: bytes(v) for k, v in snap.files.items()}
        self.procs = json.loads(json.dumps(dict(snap.procs)))
        self.generation = snap.generation

    def fork(self, snap: SandboxSnapshot) -> StatefulSandbox:
        child = StatefulSandbox(manifest=self.manifest)
        child.restore_from(snap)
        return child

    def restore_from(self, snap: SandboxSnapshot) -> None:
        self.generation = snap.generation
        self.files = {k: bytes(v) for k, v in snap.files.items()}
        self.procs = json.loads(json.dumps(dict(snap.procs)))


def capture_branch(
    snap: SandboxSnapshot,
    *,
    episode_id: str,
    branch_id: str,
    fork_step: int,
    message_prefix_hash: str,
    endpoint_id: str,
    model_id: str,
    model_config_digest: str,
) -> BranchCaptureRecord:
    return BranchCaptureRecord(
        episode_id=episode_id,
        branch_id=branch_id,
        fork_step=fork_step,
        container_state_digest=snap.fs_digest,
        tool_state_digest=snap.proc_digest,
        message_prefix_hash=message_prefix_hash,
        endpoint_id=endpoint_id,
        model_id=model_id,
        model_config_digest=model_config_digest,
    )
