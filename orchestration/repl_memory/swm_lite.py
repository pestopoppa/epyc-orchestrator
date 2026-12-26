"""SWM-lite helpers for executable skills and JEPA retrieval reranking.

Gated by ``ORCHESTRATOR_SWM_LITE_EXECUTABLE_SKILLS=1`` (default OFF).
Skill code defines ``pre(ctx)`` and/or ``post(ctx, result)`` returning truthy to pass.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import logging
import math
import os
import pickle
import pickletools
import re
import sys
import threading
import zipfile
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Dict, Optional, Sequence, Tuple, TypeVar

from src.features import features

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

FLAG_ENV = "ORCHESTRATOR_SWM_LITE_EXECUTABLE_SKILLS"
DEFAULT_JEPA_RANKER_DIR = Path("/mnt/raid0/llm/models/jepa-swm-ranker")
_JEPA_CHECKPOINT_NAME = "student_ranker.pt"
_Candidate = TypeVar("_Candidate")
EXECUTABLE_SKILL_TYPE = "executable"
MAX_CODE_BYTES = 8192
MAX_TRACE_EVENTS = 200_000

_SAFE_BUILTIN_NAMES = (
    "abs all any bool dict enumerate float int isinstance len list max min range "
    "reversed round set sorted str sum tuple zip True False None ValueError TypeError "
    "KeyError IndexError Exception"
).split()


class SandboxError(RuntimeError):
    """Raised when skill code is rejected or fails inside the sandbox."""


def executable_skills_enabled() -> bool:
    return os.environ.get(FLAG_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _safe_builtins() -> Dict[str, Any]:
    import builtins

    return {n: getattr(builtins, n) for n in _SAFE_BUILTIN_NAMES if hasattr(builtins, n)}


def validate_code(code: str) -> ast.AST:
    """Static gate: size cap, no imports, no dunder access, no exec-ish names."""
    if len(code.encode("utf-8")) > MAX_CODE_BYTES:
        raise SandboxError("skill code exceeds byte budget")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SandboxError(f"syntax error: {exc}") from exc
    banned = {"exec", "eval", "compile", "open", "__import__", "globals", "locals",
              "getattr", "setattr", "delattr", "vars", "input", "breakpoint"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise SandboxError("imports/global statements are not allowed")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise SandboxError(f"private/dunder attribute '{node.attr}' not allowed")
        if isinstance(node, ast.Name) and (node.id in banned or node.id.startswith("__")):
            raise SandboxError(f"name '{node.id}' not allowed")
    return tree


def _call_with_budget(fn, args: Tuple[Any, ...]) -> Any:
    """Run fn with a trace-based step budget (aborts runaway loops)."""
    count = [0]

    def tracer(frame, event, arg):
        count[0] += 1
        if count[0] > MAX_TRACE_EVENTS:
            raise SandboxError("step budget exceeded")
        return tracer

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        return fn(*args)
    finally:
        sys.settrace(old)


def run_skill_hook(code: str, hook: str, *args: Any, enabled: Optional[bool] = None) -> Any:
    """Execute ``hook`` ('pre'|'post') from skill ``code`` in the restricted sandbox.

    Refuses (SandboxError) unless the feature flag is on. Returns the hook's value;
    a missing hook returns True (vacuous pass).
    """
    if not (executable_skills_enabled() if enabled is None else enabled):
        raise SandboxError("executable skills disabled (flag off)")
    if hook not in ("pre", "post"):
        raise SandboxError(f"unknown hook {hook!r}")
    tree = validate_code(code)
    ns: Dict[str, Any] = {"__builtins__": _safe_builtins()}
    try:
        exec(compile(tree, "<swm_skill>", "exec"), ns)  # noqa: S102 - restricted globals, AST-gated
        fn = ns.get(hook)
        if fn is None:
            return True
        box: Dict[str, Any] = {}

        def _run() -> None:
            try:
                box["v"] = _call_with_budget(fn, args)
            except BaseException as e:  # noqa: BLE001
                box["e"] = e

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        t.join(5.0)
        if t.is_alive():
            raise SandboxError("hook timed out")
        if "e" in box:
            raise box["e"]
        return box["v"]
    except SandboxError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise SandboxError(f"hook {hook} failed: {exc}") from exc


def make_memap_verifier(code: str, enabled: Optional[bool] = None):
    """Wrap a skill's ``pre`` hook as a MemAP verify-stage callable.

    Returns None when the flag is off (caller keeps its default behaviour).
    Sandbox errors fail closed (candidate rejected, never executed).
    """
    if not (executable_skills_enabled() if enabled is None else enabled):
        return None

    def _verify(action: str, ctx: Any) -> bool:
        try:
            return bool(run_skill_hook(code, "pre", {"action": action, "context": ctx}, enabled=True))
        except SandboxError:
            return False

    return _verify


class JepaCheckpointIntegrityError(RuntimeError):
    """The JEPA checkpoint could not be verified or decoded safely."""


def _verify_jepa_checkpoint(
    checkpoint: BinaryIO, path: Path, manifest_or_sums_path: str | Path | None
) -> str:
    receipt = Path(manifest_or_sums_path) if manifest_or_sums_path is not None else None
    if receipt is None:
        sums = path.with_name("SHA256SUMS")
        receipt = sums if sums.exists() else path.with_name("manifest.json")
    try:
        contents = receipt.read_text(encoding="utf-8")
        if receipt.suffix == ".json":
            manifest = json.loads(contents)
            if manifest["artifact"] != path.name:
                raise ValueError("manifest names a different checkpoint")
            expected = manifest["sha256"]
        else:
            (expected,) = [
                fields[0]
                for line in contents.splitlines()
                if (fields := line.split(maxsplit=1))
                and len(fields) == 2
                and fields[1].removeprefix("*") == path.name
            ]
        if not isinstance(expected, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", expected):
            raise ValueError("invalid SHA-256 digest")
        actual = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        if actual != expected.lower():
            raise ValueError("SHA-256 mismatch")
        return actual
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise JepaCheckpointIntegrityError(f"Cannot verify {path} against {receipt}: {exc}") from exc


def verify_jepa_checkpoint_sha256(
    checkpoint_path: str | Path, manifest_or_sums_path: str | Path | None = None
) -> str:
    """Verify the named checkpoint against SHA256SUMS or manifest.json."""
    path = Path(checkpoint_path)
    try:
        with path.open("rb") as checkpoint:
            return _verify_jepa_checkpoint(checkpoint, path, manifest_or_sums_path)
    except OSError as exc:
        raise JepaCheckpointIntegrityError(f"Cannot open {path}: {exc}") from exc


def _tensor_descriptor(storage, offset, shape, stride, _requires_grad, _hooks, _metadata=None):
    return storage, offset, shape, stride


def _encode_latin1(value: str, encoding: str) -> bytes:
    if type(value) is not str or encoding != "latin1":
        raise pickle.UnpicklingError("Expected a Latin-1 string")
    return value.encode("latin1")


class _JepaUnpickler(pickle.Unpickler):
    """Decode tensor metadata into inert descriptors without importing torch."""

    def find_class(self, module: str, name: str):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch._utils", "_rebuild_tensor_v2"): _tensor_descriptor,
            ("torch", "HalfStorage"): "f2",
            ("torch", "FloatStorage"): "f4",
            ("_codecs", "encode"): _encode_latin1,
        }
        try:
            return allowed[module, name]
        except KeyError:
            raise pickle.UnpicklingError(f"Unsupported checkpoint global {module}.{name}") from None

    def persistent_load(self, pid):
        kind, dtype, key, _location, size = pid
        if (
            kind != "storage"
            or dtype not in ("f2", "f4")
            or not isinstance(key, str)
            or not re.fullmatch(r"[0-9]+", key)
            or type(size) is not int
            or size < 0
        ):
            raise pickle.UnpicklingError("Invalid tensor storage descriptor")
        return dtype, key, size


def _read_jepa_predictor(checkpoint: BinaryIO) -> list[np.ndarray]:
    import numpy as np

    with zipfile.ZipFile(checkpoint) as archive:
        (metadata,) = [info for info in archive.infolist() if info.filename.endswith("/data.pkl")]
        prefix = metadata.filename.removesuffix("data.pkl")
        pickled = archive.read(metadata)
        # Cached pickle extensions can resolve globals without calling find_class.
        if any(op.name in {"EXT1", "EXT2", "EXT4"} for op, _, _ in pickletools.genops(pickled)):
            raise pickle.UnpicklingError("Checkpoint uses pickle extensions")
        predictor = _JepaUnpickler(io.BytesIO(pickled)).load()["predictor"]
        byteorder = prefix + "byteorder"
        endian = {b"little": "<", b"big": ">"}[
            archive.read(byteorder) if byteorder in archive.NameToInfo else b"little"
        ]
        weights = []
        for name in ("0.weight", "0.bias", "2.weight", "2.bias"):
            (dtype, key, size), offset, shape, stride = predictor[name]
            count = math.prod(shape)
            if (
                len(shape) not in (1, 2)
                or any(type(dim) is not int or dim <= 0 for dim in shape)
                or stride != ((shape[1], 1) if len(shape) == 2 else (1,))
                or type(offset) is not int
                or not 0 <= offset <= size - count
            ):
                raise ValueError(f"Invalid tensor layout for {name}")
            dtype = np.dtype(endian + dtype)
            info = archive.getinfo(prefix + "data/" + key)
            if info.file_size != size * dtype.itemsize:
                raise ValueError(f"Invalid storage size for {name}")
            raw = archive.read(info)
            weights.append(
                np.frombuffer(raw, dtype, count, offset * dtype.itemsize)
                .reshape(shape)
                .astype(np.float32)
            )
        return weights


@dataclass(frozen=True)
class JepaSwmReranker:
    w0: np.ndarray
    b0: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    def __post_init__(self) -> None:
        import numpy as np

        width = self.b0.size
        if (
            not width
            or self.w0.shape != (width, 2 * width)
            or self.b0.shape != (width,)
            or self.w2.shape != (width, width)
            or self.b2.shape != (width,)
            or not all(np.isfinite(weight).all() for weight in (self.w0, self.b0, self.w2, self.b2))
        ):
            raise ValueError("Invalid JEPA predictor weights")

    @classmethod
    def from_checkpoint(
        cls, checkpoint_dir: str | Path = DEFAULT_JEPA_RANKER_DIR, verify_sha: bool = True
    ) -> JepaSwmReranker:
        path = Path(checkpoint_dir) / _JEPA_CHECKPOINT_NAME
        try:
            with path.open("rb") as checkpoint:
                if verify_sha:
                    _verify_jepa_checkpoint(checkpoint, path, None)
                    checkpoint.seek(0)
                return cls(*_read_jepa_predictor(checkpoint))
        except JepaCheckpointIntegrityError:
            raise
        except (
            OSError,
            ValueError,
            TypeError,
            LookupError,
            AttributeError,
            OverflowError,
            EOFError,
            RuntimeError,
            pickle.UnpicklingError,
            zipfile.BadZipFile,
            zlib.error,
        ) as exc:
            raise JepaCheckpointIntegrityError(f"Cannot decode {path}: {exc}") from exc

    def predict_next_state(self, state_emb: np.ndarray, action_emb: np.ndarray) -> np.ndarray:
        """Predict the next latent state using the exact (erf) GELU."""
        import numpy as np

        state = np.asarray(state_emb, dtype=np.float32)
        action = np.asarray(action_emb, dtype=np.float32)
        if state.shape != self.b0.shape or action.shape != self.b0.shape:
            raise ValueError(f"JEPA state and action must have shape {self.b0.shape}")
        hidden = self.w0 @ np.concatenate((state, action)) + self.b0
        sqrt_two = math.sqrt(2.0)
        gelu = np.fromiter(
            (0.5 * x * (1.0 + math.erf(x / sqrt_two)) for x in hidden.tolist()),
            dtype=np.float32,
            count=hidden.size,
        )
        return self.w2 @ gelu + self.b2

    def score_candidates(
        self, state_emb: np.ndarray, action_emb: np.ndarray, candidate_goal_embs: np.ndarray
    ) -> np.ndarray:
        """Return negative L2 distance from the predicted state to each goal."""
        import numpy as np

        goals = np.asarray(candidate_goal_embs, dtype=np.float32)
        if goals.ndim != 2 or goals.shape[1] != self.b0.size:
            raise ValueError(f"JEPA goals must have width {self.b0.size}")
        return -np.linalg.norm(self.predict_next_state(state_emb, action_emb) - goals, axis=1)


def rerank_candidates_jepa_swm(
    candidates: Sequence[_Candidate],
    *,
    query_embedding: np.ndarray,
    candidate_embeddings: np.ndarray,
    action_embedding: np.ndarray | None = None,
    enabled: bool | None = None,
    ranker: JepaSwmReranker | None = None,
    checkpoint_dir: str | Path | None = None,
) -> list[tuple[_Candidate, float]]:
    """Return candidate/score pairs, breaking ties in input order.

    Use a zero action when retrieval supplies only a query and candidate goals.
    """
    import numpy as np

    if len(candidates) == 0:
        return []
    query = np.asarray(query_embedding)
    goals = np.asarray(candidate_embeddings)
    if query.ndim != 1 or goals.shape != (len(candidates), query.size):
        raise ValueError("Candidate embeddings must align with candidates and query")

    if enabled is None:
        enabled = features().jepa_swm_retrieval
    if enabled:
        try:
            if ranker is None:
                ranker = JepaSwmReranker.from_checkpoint(checkpoint_dir or DEFAULT_JEPA_RANKER_DIR)
            action = np.zeros_like(query) if action_embedding is None else action_embedding
            scores = ranker.score_candidates(query, action, goals)
            if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
                raise ValueError("Invalid JEPA candidate scores")
        except (JepaCheckpointIntegrityError, ValueError, TypeError, FloatingPointError) as exc:
            logger.warning("JEPA SWM reranking failed, using cosine similarity: %s", exc)
        else:
            return sorted(zip(candidates, scores.tolist()), key=lambda pair: pair[1], reverse=True)

    query = query.astype(np.float64)
    goals = goals.astype(np.float64)
    norms = np.linalg.norm(goals, axis=1) * np.linalg.norm(query)
    cosine = np.divide(goals @ query, norms, out=np.zeros(len(candidates)), where=norms > 0)
    return sorted(zip(candidates, cosine.tolist()), key=lambda pair: pair[1], reverse=True)
