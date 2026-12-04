#!/usr/bin/env python3
"""Offline routing replay: compare cosine clusters against a MiniBatchKMeans A/A floor."""

import argparse
import json
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from orchestration.repl_memory.emeans_spherical import NumpySphericalEmeans  # noqa: E402
from src.config import get_config  # noqa: E402


def load_data(directory):
    """Use successful recorded routing decisions with authoritative FAISS ID mapping."""
    try:
        import faiss

        db, index_path, map_path = (
            directory / n for n in ("episodic.db", "embeddings.faiss", "id_map.npy")
        )
        if not all(p.is_file() for p in (db, index_path, map_path)):
            return synthetic_data()
        index = faiss.read_index(str(index_path))
        ids = np.load(map_path, allow_pickle=True).tolist()
        positions = {str(v): i for i, v in enumerate(ids)}
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
            rows = conn.execute(
                "SELECT id, action FROM memories WHERE action_type='routing' "
                "AND outcome='success' AND action IS NOT NULL ORDER BY id"
            ).fetchall()
        # One decision per distinct vector prevents repeated embeddings leaking across the split.
        decisions = {}
        for mid, action in rows:
            pos = positions.get(str(mid))
            if pos is not None and pos < index.ntotal:
                decisions.setdefault(pos, []).append(action)
        items = sorted(decisions.items())[:5000]
        if len(items) < 100:
            return synthetic_data()
        X = np.array([index.reconstruct(pos) for pos, _ in items], dtype=np.float64)
        y = np.array([Counter(actions).most_common(1)[0][0] for _, actions in items])
        valid = np.isfinite(X).all(axis=1) & (np.linalg.norm(X, axis=1) > 0)
        if valid.sum() < 100 or len(np.unique(y[valid])) < 2:
            return synthetic_data()
        return X[valid], y[valid], "episodic_successful_routing"
    except (ImportError, OSError, ValueError, RuntimeError, sqlite3.Error):
        return synthetic_data()


def synthetic_data():
    rng = np.random.default_rng(20261204)
    centers = rng.normal(size=(8, 256))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    labels = np.repeat(np.arange(8), 60)
    return (
        centers[labels] + rng.normal(scale=0.075, size=(len(labels), 256)),
        labels,
        "synthetic_256d",
    )


def verdict(ab_delta, aa_floor):
    """Keep only a positive accuracy gain larger than the observed A/A variation."""
    return "keep" if ab_delta > aa_floor else "close"


def run_ab(X, y, source="provided", n_clusters=8):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    rng = np.random.default_rng(12345)
    order = rng.permutation(len(X))
    train, test = order[: int(len(X) * 0.8)], order[int(len(X) * 0.8) :]
    k = min(n_clusters, len(train))
    results = {"minibatch_kmeans": [], "emeans_spherical": []}
    for seed in range(5):
        for name in results:
            model = (
                MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=min(256, len(train)))
                if name == "minibatch_kmeans"
                else NumpySphericalEmeans(k, seed)
            )
            start = time.perf_counter()
            labels = model.fit_predict(X[train])
            centers = model.cluster_centers_
            centers = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
            pred = np.argmax(X[test] @ centers.T, axis=1)
            default = Counter(y[train]).most_common(1)[0][0]
            routes = [
                Counter(y[train][labels == i]).most_common(1)[0][0]
                if np.any(labels == i)
                else default
                for i in range(k)
            ]
            accuracy = float(np.mean(np.asarray(routes)[pred] == y[test]))
            cosine_purity = float(np.mean(np.sum(X[train] * centers[labels], axis=1)))
            silhouette = (
                float(
                    silhouette_score(
                        X[train], labels, metric="cosine", sample_size=1000, random_state=0
                    )
                )
                if 1 < len(np.unique(labels)) < len(train)
                else None
            )
            results[name].append(
                {
                    "seed": seed,
                    "routing_accuracy": accuracy,
                    "cosine_purity": cosine_purity,
                    "cosine_silhouette": silhouette,
                    "runtime_ms": (time.perf_counter() - start) * 1000,
                }
            )
    a = [r["routing_accuracy"] for r in results["minibatch_kmeans"]]
    b = [r["routing_accuracy"] for r in results["emeans_spherical"]]
    floor = float(np.mean([abs(a[i] - a[j]) for i in range(5) for j in range(i + 1, 5)]))
    delta = float(np.mean(b) - np.mean(a))
    return {
        "source": source,
        "dimensions": X.shape[1],
        "train_count": len(train),
        "test_count": len(test),
        "arms": results,
        "aa_floor": floor,
        "ab_accuracy_delta": delta,
        "verdict": verdict(delta, floor),
        "aa_floor_definition": "mean absolute pairwise accuracy difference across baseline seeds",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions-dir", type=Path, default=get_config().paths.sessions_dir)
    args = parser.parse_args()
    X, y, source = load_data(args.sessions_dir)
    print(json.dumps(run_ab(X, y, source), indent=2))


if __name__ == "__main__":
    main()
