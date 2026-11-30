"""VerifierHead: per-decision correctness probability for routing decisions.

P6.2 (Hypothesis C from research/deep-dives/2026-05-21-recursive-reasoning-routing.md).

A small numpy MLP that takes (request_features ⊕ action_one_hot) and emits
P(action is correct) ∈ [0, 1]. Trained on (existing-features, action_taken,
q_value > 0.5) triples mined from the same reembedded.npz the routing
classifier was trained from.

Architecture: input(D+A) → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, Sigmoid).
Pure numpy — no PyTorch dependency. Inference: <0.5ms on CPU.

Wiring (P6.2.5 gate-pass conditional):
    classifier top_class ─► verifier(features ⊕ one_hot(top_class)) ─► P_correct
        P_correct ≥ τ ─► route via classifier
        P_correct < τ ─► fall through to KNN retriever
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS_PATH = _REPO_ROOT / "orchestration/repl_memory/verifier_head_weights.npz"
_WEIGHT_KEYS = ("W1", "b1", "W2", "b2", "W3", "b3")


@dataclass(frozen=True)
class _VerifierSnapshot:
    """Immutable double-buffer snapshot for torn-read-free verifier inference."""

    feature_dim: int
    n_actions: int
    input_dim: int
    hidden1: int
    hidden2: int
    weights: Dict[str, np.ndarray]
    feature_mean: Optional[np.ndarray]
    feature_scale: Optional[np.ndarray]
    generation: int
    slot: int


def _validate_verifier_weights(
    weights: Dict[str, np.ndarray],
    input_dim: int,
    hidden1: int,
    hidden2: int,
) -> None:
    """Validate required verifier MLP parameter keys and shapes."""
    expected_shapes = {
        "W1": (input_dim, hidden1),
        "b1": (hidden1,),
        "W2": (hidden1, hidden2),
        "b2": (hidden2,),
        "W3": (hidden2, 1),
        "b3": (1,),
    }
    for key, shape in expected_shapes.items():
        if key not in weights:
            raise ValueError(f"Missing weight array '{key}'")
        arr = np.asarray(weights[key])
        if arr.shape != shape:
            raise ValueError(f"Weight '{key}' shape {arr.shape} != expected {shape}")


def _compute_payload_sha256(payload: Dict[str, np.ndarray]) -> str:
    """Compute a deterministic SHA-256 over serialized .npz array contents."""
    hasher = hashlib.sha256()
    for key in sorted(payload.keys()):
        if key == "_payload_sha256":
            continue
        arr = np.asarray(payload[key])
        hasher.update(key.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(arr.shape).encode("ascii"))
        hasher.update(b"\x00")
        hasher.update(arr.dtype.str.encode("ascii"))
        hasher.update(b"\x00")
        hasher.update(np.ascontiguousarray(arr).tobytes())
        hasher.update(b"\x01")
    return hasher.hexdigest()


def _atomic_save_npz(path: Path, save_dict: Dict[str, np.ndarray]) -> None:
    """Atomically publish an .npz file via temp-file + flush/fsync + os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            np.savez_compressed(tmp_file, **save_dict)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
        try:
            dir_fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _read_npz_generation(path: Path) -> int:
    """Read on-disk generation counter from an existing .npz file (0 if absent)."""
    if not path.exists():
        return 0
    try:
        with np.load(path, allow_pickle=True) as data:
            if "_generation" in data.files:
                return int(np.asarray(data["_generation"]).reshape(-1)[0])
            return 1
    except Exception:
        return 0


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def _relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    out = np.empty_like(x, dtype=np.float32)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


class VerifierHead:
    """2-layer numpy MLP — joint (features, action) → P(correct).

    Args:
        feature_dim: dimension of the request feature vector (matches classifier input_dim).
        n_actions: number of action classes (one-hot concatenated to features).
        hidden1, hidden2: hidden layer widths.
        generation: optional monotonic model generation counter.
    """

    def __init__(
        self,
        feature_dim: int = 1031,
        n_actions: int = 8,
        hidden1: int = 64,
        hidden2: int = 32,
        feature_mean: Optional[np.ndarray] = None,
        feature_scale: Optional[np.ndarray] = None,
        generation: int = 0,
    ):
        self.feature_dim = feature_dim
        self.n_actions = n_actions
        self.input_dim = feature_dim + n_actions
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self._feature_mean = self._coerce_normalizer(feature_mean, "feature_mean")
        self._feature_scale = self._coerce_normalizer(feature_scale, "feature_scale")
        self._swap_lock = threading.RLock()
        self._generation: int = int(generation)
        self._last_saved_generation: int = 0
        self._active_slot: int = 0
        self._slots: List[Optional[_VerifierSnapshot]] = [None, None]
        self._reload_count: int = 0
        self._state_reset_count: int = 0
        self._state_generation: int = self._generation
        self._session_state: Dict[str, Tuple[int, Any]] = {}

        rng = np.random.default_rng(42)

        def xavier(fan_in: int, fan_out: int) -> np.ndarray:
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            return rng.uniform(-limit, limit, (fan_in, fan_out)).astype(np.float32)

        self._weights: Dict[str, np.ndarray] = {
            "W1": xavier(self.input_dim, hidden1),
            "b1": np.zeros(hidden1, dtype=np.float32),
            "W2": xavier(hidden1, hidden2),
            "b2": np.zeros(hidden2, dtype=np.float32),
            "W3": xavier(hidden2, 1),
            "b3": np.zeros(1, dtype=np.float32),
        }
        self._publish_local_snapshot()

    def _publish_local_snapshot(self) -> None:
        """Refresh the active slot snapshot for in-place local updates."""
        snap = _VerifierSnapshot(
            feature_dim=self.feature_dim,
            n_actions=self.n_actions,
            input_dim=self.input_dim,
            hidden1=self.hidden1,
            hidden2=self.hidden2,
            weights=self._weights,
            feature_mean=self._feature_mean,
            feature_scale=self._feature_scale,
            generation=self._generation,
            slot=self._active_slot,
        )
        self._slots[self._active_slot] = snap
        self._active_snapshot = snap

    @property
    def feature_mean(self) -> Optional[np.ndarray]:
        return self._active_snapshot.feature_mean

    @feature_mean.setter
    def feature_mean(self, value: Optional[np.ndarray]) -> None:
        with self._swap_lock:
            self._feature_mean = self._coerce_normalizer(value, "feature_mean")
            self._publish_local_snapshot()

    @property
    def feature_scale(self) -> Optional[np.ndarray]:
        return self._active_snapshot.feature_scale

    @feature_scale.setter
    def feature_scale(self, value: Optional[np.ndarray]) -> None:
        with self._swap_lock:
            self._feature_scale = self._coerce_normalizer(value, "feature_scale")
            self._publish_local_snapshot()

    @property
    def generation(self) -> int:
        return self._active_snapshot.generation

    @property
    def active_slot(self) -> int:
        return self._active_snapshot.slot

    @property
    def reload_count(self) -> int:
        return self._reload_count

    @property
    def state_reset_count(self) -> int:
        return self._state_reset_count

    @property
    def state_generation(self) -> int:
        return self._state_generation

    def snapshot(self) -> _VerifierSnapshot:
        """Return the active immutable snapshot in one atomic reference read."""
        return self._active_snapshot

    def get_session_state(self, session_id: str) -> Any:
        """Return generation-bound session state, resetting stale generations."""
        with self._swap_lock:
            current_gen = self._active_snapshot.generation
            entry = self._session_state.get(session_id)
            if entry is None:
                return None
            entry_gen, value = entry
            if entry_gen != current_gen:
                self._session_state.pop(session_id, None)
                return None
            return value

    def set_session_state(self, session_id: str, value: Any) -> int:
        """Bind session state to the current model generation."""
        with self._swap_lock:
            current_gen = self._active_snapshot.generation
            self._session_state[session_id] = (current_gen, value)
            return current_gen

    @property
    def param_count(self) -> int:
        snap = self._active_snapshot
        return sum(w.size for w in snap.weights.values())

    @property
    def has_feature_normalizer(self) -> bool:
        snap = self._active_snapshot
        return snap.feature_mean is not None and snap.feature_scale is not None

    def _coerce_normalizer(
        self,
        values: Optional[np.ndarray],
        name: str,
    ) -> Optional[np.ndarray]:
        if values is None:
            return None
        arr = np.asarray(values, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self.feature_dim:
            raise ValueError(
                f"{name} has dim={arr.shape[0]}, expected {self.feature_dim}"
            )
        return arr

    def set_feature_normalizer(
        self,
        mean: np.ndarray,
        scale: np.ndarray,
    ) -> None:
        with self._swap_lock:
            self._feature_mean = self._coerce_normalizer(mean, "feature_mean")
            self._feature_scale = self._coerce_normalizer(scale, "feature_scale")
            self._publish_local_snapshot()

    def normalize_features(self, features: np.ndarray) -> np.ndarray:
        snap = self._active_snapshot
        feats = features.astype(np.float32)
        if snap.feature_mean is None or snap.feature_scale is None:
            return feats
        return (feats - snap.feature_mean) / snap.feature_scale

    @staticmethod
    def join(features: np.ndarray, action_idx: int, n_actions: int) -> np.ndarray:
        """Concatenate a feature vector with a one-hot action.

        When n_actions == 0 (single-action specialist, e.g. frontdoor-only),
        action_idx is ignored and the features are returned unchanged.
        """
        feats = features.astype(np.float32)
        if n_actions <= 0:
            return feats
        oh = np.zeros(n_actions, dtype=np.float32)
        oh[action_idx] = 1.0
        return np.concatenate([feats, oh], axis=-1)

    @staticmethod
    def join_batch(X: np.ndarray, actions: np.ndarray, n_actions: int) -> np.ndarray:
        """Vectorized join — X is (N, D), actions is (N,) integer.

        When n_actions == 0, actions is ignored and X is returned unchanged.
        """
        X = X.astype(np.float32)
        if n_actions <= 0:
            return X
        N = X.shape[0]
        oh = np.zeros((N, n_actions), dtype=np.float32)
        oh[np.arange(N), actions] = 1.0
        return np.concatenate([X, oh], axis=-1)

    @staticmethod
    def _forward_snapshot(
        snap: _VerifierSnapshot,
        Z: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        if Z.ndim == 1:
            Z = Z.reshape(1, -1)

        w = snap.weights
        z1 = Z @ w["W1"] + w["b1"]
        a1 = _relu(z1)
        z2 = a1 @ w["W2"] + w["b2"]
        a2 = _relu(z2)
        z3 = a2 @ w["W3"] + w["b3"]
        p = _sigmoid(z3).reshape(-1)

        cache = {"Z": Z, "z1": z1, "a1": a1, "z2": z2, "a2": a2, "z3": z3}
        return p, cache

    def forward(self, Z: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Forward pass — Z is the JOINED input (N, feature_dim + n_actions).

        Returns:
            (p_correct, cache) where p_correct is (N,) in [0,1].
        """
        snap = self._active_snapshot
        return self._forward_snapshot(snap, Z)

    def predict(self, features: np.ndarray, action_idx: int) -> float:
        """Predict P(correct) for a single (features, action) pair."""
        snap = self._active_snapshot
        feats = features.astype(np.float32)
        if snap.feature_mean is not None and snap.feature_scale is not None:
            feats = (feats - snap.feature_mean) / snap.feature_scale
        z = self.join(feats, action_idx, snap.n_actions)
        p, _ = self._forward_snapshot(snap, z)
        return float(p[0])

    def _compute_loss(
        self,
        p: np.ndarray,
        y: np.ndarray,
        sample_weights: np.ndarray,
    ) -> float:
        """Weighted binary cross-entropy."""
        eps = 1e-7
        p_clipped = np.clip(p, eps, 1.0 - eps)
        loss = -(y * np.log(p_clipped) + (1 - y) * np.log(1 - p_clipped))
        return float(np.sum(sample_weights * loss) / np.sum(sample_weights))

    def _backward(
        self,
        p: np.ndarray,
        cache: Dict[str, np.ndarray],
        y: np.ndarray,
        sample_weights: np.ndarray,
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        loss = self._compute_loss(p, y, sample_weights)

        w_norm = sample_weights / np.sum(sample_weights)
        dz3 = ((p - y) * w_norm).reshape(-1, 1)  # (N, 1)

        grads: Dict[str, np.ndarray] = {}
        grads["W3"] = cache["a2"].T @ dz3
        grads["b3"] = dz3.sum(axis=0)

        da2 = dz3 @ self._weights["W3"].T
        dz2 = da2 * _relu_grad(cache["z2"])
        grads["W2"] = cache["a1"].T @ dz2
        grads["b2"] = dz2.sum(axis=0)

        da1 = dz2 @ self._weights["W2"].T
        dz1 = da1 * _relu_grad(cache["z1"])
        grads["W1"] = cache["Z"].T @ dz1
        grads["b1"] = dz1.sum(axis=0)

        return loss, grads

    def train(
        self,
        Z: np.ndarray,
        y: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
        epochs: int = 200,
        lr: float = 0.01,
        val_split: float = 0.2,
        patience: int = 30,
        batch_size: int = 256,
        rng_seed: int = 42,
    ) -> Dict[str, List[float]]:
        """Train with mini-batch SGD and weighted BCE."""
        # Ensure weights are writeable in case this instance was previously hot-swapped
        if any(not w.flags.writeable for w in self._weights.values()):
            self._weights = {k: v.copy() for k, v in self._weights.items()}
            self._publish_local_snapshot()

        N = Z.shape[0]
        if sample_weights is None:
            sample_weights = np.ones(N, dtype=np.float32)

        rng = np.random.default_rng(rng_seed)
        indices = np.arange(N)
        rng.shuffle(indices)
        n_val = max(1, int(N * val_split))
        val_idx = indices[:n_val]
        train_idx = indices[n_val:]

        Z_train, y_train, w_train = Z[train_idx], y[train_idx], sample_weights[train_idx]
        Z_val, y_val, w_val = Z[val_idx], y[val_idx], sample_weights[val_idx]

        history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}
        best_val_loss = float("inf")
        best_weights = None
        no_improve = 0

        for epoch in range(epochs):
            perm = rng.permutation(len(Z_train))
            Z_train, y_train, w_train = Z_train[perm], y_train[perm], w_train[perm]

            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, len(Z_train), batch_size):
                end = min(start + batch_size, len(Z_train))
                Z_b, y_b, w_b = Z_train[start:end], y_train[start:end], w_train[start:end]

                p, cache = self.forward(Z_b)
                loss, grads = self._backward(p, cache, y_b, w_b)
                epoch_loss += loss
                n_batches += 1

                current_lr = lr * 0.5 * (1 + np.cos(np.pi * epoch / epochs))
                for key in self._weights:
                    self._weights[key] -= current_lr * grads[key]

            train_loss = epoch_loss / max(n_batches, 1)

            p_val, _ = self.forward(Z_val)
            val_loss = self._compute_loss(p_val, y_val, w_val)
            val_acc = float(((p_val >= 0.5).astype(np.float32) == y_val).mean())

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = {k: v.copy() for k, v in self._weights.items()}
                no_improve = 0
            else:
                no_improve += 1

            if epoch % 10 == 0 or epoch == epochs - 1:
                logger.info(
                    "Epoch %3d/%d  train_loss=%.4f  val_loss=%.4f  val_acc=%.3f  patience=%d/%d",
                    epoch, epochs, train_loss, val_loss, val_acc, no_improve, patience,
                )

            if no_improve >= patience:
                logger.info("Early stopping at epoch %d", epoch)
                break

        if best_weights:
            self._weights = best_weights
        self._publish_local_snapshot()

        return history

    def _resolve_next_generation(
        self,
        path: Path,
        explicit_generation: Optional[int],
    ) -> int:
        if explicit_generation is not None:
            gen = int(explicit_generation)
            if gen < 1:
                raise ValueError(f"generation must be >= 1, got {gen}")
            return gen
        disk_gen = _read_npz_generation(path)
        if (
            self._generation > 0
            and self._last_saved_generation == 0
            and self._generation > disk_gen
        ):
            return self._generation
        return max(self._generation, disk_gen) + 1

    def save(
        self,
        path: Path = DEFAULT_WEIGHTS_PATH,
        *,
        generation: Optional[int] = None,
    ) -> int:
        """Atomically save verifier weights, normalizer, generation, and checksum."""
        path = Path(path)
        with self._swap_lock:
            snap = self._active_snapshot
            next_gen = self._resolve_next_generation(path, generation)

            save_dict: Dict[str, np.ndarray] = {
                key: np.array(snap.weights[key], dtype=np.float32, copy=True)
                for key in _WEIGHT_KEYS
            }
            save_dict["_config"] = np.array(
                [snap.feature_dim, snap.n_actions, snap.hidden1, snap.hidden2],
                dtype=np.int64,
            )
            save_dict["_generation"] = np.array([next_gen], dtype=np.int64)
            if snap.feature_mean is not None and snap.feature_scale is not None:
                save_dict["_feature_mean"] = np.array(
                    snap.feature_mean, dtype=np.float32, copy=True
                )
                save_dict["_feature_scale"] = np.array(
                    snap.feature_scale, dtype=np.float32, copy=True
                )

            save_dict["_payload_sha256"] = np.array(
                [_compute_payload_sha256(save_dict)], dtype="<U64"
            )

            _atomic_save_npz(path, save_dict)
            self._generation = next_gen
            self._last_saved_generation = next_gen
            if self._state_generation == 0:
                self._state_generation = next_gen
            self._publish_local_snapshot()
            logger.info(
                "Saved verifier weights to %s (%d params, gen=%d)",
                path,
                self.param_count,
                next_gen,
            )
            return next_gen

    def hotswap(
        self,
        candidate: "VerifierHead",
        *,
        allow_same_generation: bool = False,
    ) -> bool:
        """Atomically swap weights/normalizer into the inactive buffer slot.

        Rejects non-monotonic generations (candidate.generation < current) and,
        unless allow_same_generation=True, duplicate generations. When the
        generation advances, flips the double-buffer slot and resets all
        generation-bound session state.
        """
        with self._swap_lock:
            current_gen = self._active_snapshot.generation
            cand_snap = candidate.snapshot()
            new_gen = int(cand_snap.generation)
            if new_gen < current_gen:
                logger.warning(
                    "Rejecting stale VerifierHead generation %d < current %d",
                    new_gen,
                    current_gen,
                )
                return False
            if new_gen == current_gen and not allow_same_generation:
                return False

            _validate_verifier_weights(
                cand_snap.weights,
                cand_snap.input_dim,
                cand_snap.hidden1,
                cand_snap.hidden2,
            )

            next_slot = 1 - self._active_slot
            frozen_weights: Dict[str, np.ndarray] = {}
            for key in _WEIGHT_KEYS:
                arr = np.array(cand_snap.weights[key], dtype=np.float32, copy=True)
                arr.setflags(write=False)
                frozen_weights[key] = arr

            frozen_mean: Optional[np.ndarray] = None
            frozen_scale: Optional[np.ndarray] = None
            if cand_snap.feature_mean is not None and cand_snap.feature_scale is not None:
                frozen_mean = np.array(cand_snap.feature_mean, dtype=np.float32, copy=True)
                frozen_scale = np.array(cand_snap.feature_scale, dtype=np.float32, copy=True)
                frozen_mean.setflags(write=False)
                frozen_scale.setflags(write=False)

            new_snap = _VerifierSnapshot(
                feature_dim=cand_snap.feature_dim,
                n_actions=cand_snap.n_actions,
                input_dim=cand_snap.input_dim,
                hidden1=cand_snap.hidden1,
                hidden2=cand_snap.hidden2,
                weights=frozen_weights,
                feature_mean=frozen_mean,
                feature_scale=frozen_scale,
                generation=new_gen,
                slot=next_slot,
            )

            # Stage in inactive buffer slot, then atomically flip active reference
            self._slots[next_slot] = new_snap
            self._active_slot = next_slot
            self._active_snapshot = new_snap

            self.feature_dim = new_snap.feature_dim
            self.n_actions = new_snap.n_actions
            self.input_dim = new_snap.input_dim
            self.hidden1 = new_snap.hidden1
            self.hidden2 = new_snap.hidden2
            self._weights = new_snap.weights
            self._feature_mean = new_snap.feature_mean
            self._feature_scale = new_snap.feature_scale
            self._generation = new_gen
            self._last_saved_generation = max(self._last_saved_generation, new_gen)
            self._reload_count += 1

            if new_gen != self._state_generation:
                self._session_state.clear()
                self._state_generation = new_gen
                self._state_reset_count += 1

            return True

    def reload(
        self,
        path: Path = DEFAULT_WEIGHTS_PATH,
        *,
        allow_same_generation: bool = False,
    ) -> bool:
        """Atomically reload verifier weights from disk if a valid newer generation exists."""
        candidate = self.load(path)
        if candidate is None:
            return False
        return self.hotswap(candidate, allow_same_generation=allow_same_generation)

    @classmethod
    def load(cls, path: Path = DEFAULT_WEIGHTS_PATH) -> Optional["VerifierHead"]:
        path = Path(path)
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=True) as data:
                payload = {k: data[k] for k in data.files}

            if "_payload_sha256" in payload:
                expected_sha = str(np.asarray(payload["_payload_sha256"]).reshape(-1)[0])
                actual_sha = _compute_payload_sha256(payload)
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"Verifier checksum mismatch: expected {expected_sha}, got {actual_sha}"
                    )

            cfg = payload["_config"]
            feature_dim, n_actions, hidden1, hidden2 = (
                int(cfg[0]),
                int(cfg[1]),
                int(cfg[2]),
                int(cfg[3]),
            )
            generation = 1
            if "_generation" in payload:
                generation = int(np.asarray(payload["_generation"]).reshape(-1)[0])
                if generation < 1:
                    raise ValueError(f"Invalid verifier generation: {generation}")

            weights = {
                key: np.array(payload[key], dtype=np.float32, copy=True)
                for key in _WEIGHT_KEYS
            }
            _validate_verifier_weights(weights, feature_dim + n_actions, hidden1, hidden2)

            feature_mean = None
            feature_scale = None
            if "_feature_mean" in payload and "_feature_scale" in payload:
                feature_mean = np.array(payload["_feature_mean"], dtype=np.float32, copy=True)
                feature_scale = np.array(payload["_feature_scale"], dtype=np.float32, copy=True)

            v = cls(
                feature_dim=feature_dim,
                n_actions=n_actions,
                hidden1=hidden1,
                hidden2=hidden2,
                feature_mean=feature_mean,
                feature_scale=feature_scale,
                generation=generation,
            )
            v._weights = weights
            v._last_saved_generation = generation
            v._publish_local_snapshot()
            logger.info("Loaded verifier: %d params, gen=%d", v.param_count, generation)
            return v
        except Exception as e:
            logger.warning("Failed to load verifier weights: %s", e)
            return None
