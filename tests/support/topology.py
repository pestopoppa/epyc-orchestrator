"""Shared embedding-pool topology fixtures (A6-14)."""

from __future__ import annotations

from src.embedding_pool.topology import EmbedderInstance, GuardedInstance, PoolTopology

NODES = {8090: 1, 8091: 1, 8092: 2, 8093: 2, 8094: 3, 8095: 3}
GUARDED = {8070: {0, 1, 2, 3}, 8080: {0, 1}, 8180: {2, 3}}


def make_topology(ports=tuple(NODES), slots=4) -> PoolTopology:
    emb = [
        EmbedderInstance(
            port=p, url=f"http://127.0.0.1:{p}", numa_node=NODES[p], slots=slots, model_id="bge"
        )
        for p in ports
    ]
    guarded = [
        GuardedInstance(
            role="frontdoor",
            instance_idx=i,
            port=p,
            url=f"http://127.0.0.1:{p}",
            numa_nodes=frozenset(n),
        )
        for i, (p, n) in enumerate(GUARDED.items())
    ]
    return PoolTopology.build(emb, guarded)
