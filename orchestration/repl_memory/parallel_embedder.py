"""
ParallelEmbedderClient: Probe-first embedding with parallel server pool.

This module provides a parallel embedding client that probes multiple servers
for availability, then sends the embedding request to the first responder.
This avoids wasting compute on servers that won't be used.

Architecture:
    - 6 identical BGE-large instances on ports 8090-8095
    - Probe-first: lightweight health probe to all servers, first responder wins
    - Single embedding request sent only to the winner
    - Automatic retry with exponential backoff for failed servers
    - Hash-based fallback if all servers fail

Performance:
    - Probe phase: ~1-2ms (parallel health checks)
    - Embedding phase: 5-15ms (single server)
    - Total: 6-17ms with redundancy, no wasted compute
    - Hash fallback: <1ms (no semantic similarity)
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import numpy as np

from src.embedding_dims import (
    LEGACY_EMBEDDING_DIM,
    apply_side,
    default_truncate_dim,
    normalise_embedding,
)

if TYPE_CHECKING:
    import concurrent.futures

    import httpx

logger = logging.getLogger(__name__)

# Default ports for the 6 BGE embedder instances
DEFAULT_EMBEDDER_PORTS = [8090, 8091, 8092, 8093, 8094, 8095]


def parallel_hash_fallback_embedding(
    text: str, embedding_dim: int = LEGACY_EMBEDDING_DIM
) -> np.ndarray:
    """Reproduce the legacy parallel-pool pseudo-vector exactly."""
    hash_bytes = hashlib.sha256(text.encode()).digest()
    seed = int.from_bytes(hash_bytes[:8], byteorder="little")
    rng = np.random.Generator(np.random.PCG64(seed))
    embedding = rng.standard_normal(embedding_dim).astype(np.float32)
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    return embedding


def is_parallel_hash_fallback_embedding(text: str, vec: np.ndarray) -> bool:
    """Whether ``vec`` is exactly the legacy parallel-pool fallback."""
    if vec is None or not text:
        return False
    candidate = np.asarray(vec, dtype=np.float32).ravel()
    if candidate.size == 0:
        return False
    reference = parallel_hash_fallback_embedding(text, candidate.shape[0])
    return bool(np.allclose(candidate, reference, rtol=1e-5, atol=1e-6))


@dataclass
class EmbedderPoolConfig:
    """Configuration for the parallel embedder pool."""

    server_urls: list[str] = field(
        default_factory=lambda: [
            f"http://127.0.0.1:{p}" for p in DEFAULT_EMBEDDER_PORTS
        ]
    )
    request_timeout: float = 2.0  # Timeout for each embedding request
    connect_timeout: float = 1.0  # Connection timeout
    embedding_dim: int = LEGACY_EMBEDDING_DIM  # BGE-large; EG2 flag: the truncate_dim
    max_retries: int = 2  # Max retries per server on transient errors
    backoff_base: float = 0.5  # Base backoff time in seconds
    # A random unit vector is structurally valid but semantically meaningless.
    # Returning one here bypassed TaskEmbedder's server/subprocess retry chain
    # and poisoned three live memories during the 2026-08-09 T2 run. Fail up to
    # the owning TaskEmbedder instead; it can try the single-server and strict
    # subprocess paths before its own (detectable and write-refused) fallback.
    use_fallback: bool = False
    # REPL-EMB-2.9 EG2 seam (see TaskEmbedder's EmbeddingConfig.truncate_dim): None = OFF,
    # byte-identical legacy behaviour.
    truncate_dim: Optional[int] = None

    def __post_init__(self) -> None:
        if self.truncate_dim is None:
            self.truncate_dim = default_truncate_dim()
        if self.truncate_dim and self.embedding_dim == LEGACY_EMBEDDING_DIM:
            self.embedding_dim = int(self.truncate_dim)


class ParallelEmbedderClient:
    """
    Probe-first embedding client with parallel server pool.

    Uses a two-phase approach to avoid wasting compute:
    1. Probe phase: Send lightweight availability checks to all servers
    2. Embed phase: Send the actual embedding request only to the first responder

    This provides:
    - Reduced latency (first available server wins)
    - Redundancy (tolerates individual server failures)
    - No wasted compute (only one server processes the embedding)

    Example usage:
        client = ParallelEmbedderClient()
        embedding = await client.embed_async("Hello world")
        # Or sync:
        embedding = client.embed_sync("Hello world")
    """

    def __init__(self, config: Optional[EmbedderPoolConfig] = None):
        """Initialize the parallel embedder client.

        Args:
            config: Pool configuration. Uses defaults if not provided.
        """
        self.config = config or EmbedderPoolConfig()
        self._client_local = threading.local()
        self._health_lock = threading.RLock()
        self._sync_pool_lock = threading.RLock()
        self._server_health: dict[str, float] = {}  # url -> last_failure_time
        self._sync_pool: Optional["concurrent.futures.ThreadPoolExecutor"] = None

    @property
    def _http_client(self) -> Optional["httpx.AsyncClient"]:
        return getattr(self._client_local, "http_client", None)

    @_http_client.setter
    def _http_client(self, value: Optional["httpx.AsyncClient"]) -> None:
        self._client_local.http_client = value

    @property
    def _closed(self) -> bool:
        return bool(getattr(self._client_local, "closed", False))

    @_closed.setter
    def _closed(self, value: bool) -> None:
        self._client_local.closed = bool(value)

    async def _get_client(self) -> "httpx.AsyncClient":
        """Get or create the thread/loop-local async HTTP client."""
        if self._http_client is None or self._closed:
            import httpx

            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=self.config.connect_timeout,
                    read=self.config.request_timeout,
                    write=self.config.request_timeout,
                    pool=self.config.request_timeout,
                )
            )
            self._closed = False
        return self._http_client

    def _is_server_healthy(self, url: str) -> bool:
        """Check if a server should be tried (not in backoff period)."""
        with self._health_lock:
            last_failure = self._server_health.get(url)
        if last_failure is None:
            return True
        # Exponential backoff: skip server for increasing time after failures
        elapsed = time.time() - last_failure
        return elapsed > self.config.backoff_base

    def _mark_server_failed(self, url: str) -> None:
        """Mark a server as failed (enters backoff period)."""
        with self._health_lock:
            self._server_health[url] = time.time()

    def _mark_server_healthy(self, url: str) -> None:
        """Mark a server as healthy (exits backoff period)."""
        with self._health_lock:
            self._server_health.pop(url, None)

    async def _probe_server(
        self, client: "httpx.AsyncClient", url: str
    ) -> tuple[str, bool]:
        """Probe a server for availability (lightweight health check).

        Args:
            client: HTTP client to use
            url: Server base URL

        Returns:
            Tuple of (url, is_available)
        """
        try:
            resp = await client.get(f"{url}/health", timeout=1.0)
            return url, resp.status_code == 200
        except Exception:
            return url, False

    async def _get_first_available_server(
        self, client: "httpx.AsyncClient", urls: list[str]
    ) -> Optional[str]:
        """Probe all servers and return the first one to respond.

        Args:
            client: HTTP client to use
            urls: List of server URLs to probe

        Returns:
            URL of first available server, or None if all fail
        """
        tasks = [
            asyncio.create_task(self._probe_server(client, url))
            for url in urls
        ]

        pending = set(tasks)
        winner = None

        while pending and winner is None:
            done, pending = await asyncio.wait(
                pending, return_when=asyncio.FIRST_COMPLETED
            )

            for task in done:
                url, is_available = task.result()
                if is_available:
                    winner = url
                    break

        # Cancel remaining probes
        for task in pending:
            task.cancel()

        return winner

    async def _embed_single_server(
        self, client: "httpx.AsyncClient", url: str, text: str
    ) -> Optional[np.ndarray]:
        """Get embedding from a single server.

        Args:
            client: HTTP client to use
            url: Server base URL
            text: Text to embed

        Returns:
            Embedding array or None on failure
        """
        try:
            resp = await client.post(
                f"{url}/embedding",
                json={"content": text},
            )
            resp.raise_for_status()
            data = resp.json()

            if isinstance(data, list) and data:
                data = data[0]

            # Parse response (llama-server format)
            if "embedding" in data:
                embedding_data = data["embedding"]
                if isinstance(embedding_data[0], list):
                    embedding = np.array(embedding_data[0], dtype=np.float32)
                else:
                    embedding = np.array(embedding_data, dtype=np.float32)
            elif "data" in data and len(data["data"]) > 0:
                embedding = np.array(data["data"][0]["embedding"], dtype=np.float32)
            else:
                logger.warning("Unexpected response format from %s: %s", url, list(data.keys()))
                return None

            # Normalize to unit vector (REPL-EMB-2.9: shared helper; truncates first when EG2 is on)
            embedding = normalise_embedding(embedding, self.config.truncate_dim)

            self._mark_server_healthy(url)
            return embedding

        except Exception as e:
            logger.debug("Embedding request to %s failed: %s", url, e)
            self._mark_server_failed(url)
            return None

    def _with_side(self, text: str, side: Optional[str]) -> str:
        return apply_side(text, side, bool(self.config.truncate_dim))

    async def embed_async(self, text: str, side: Optional[str] = None) -> np.ndarray:
        """Generate embedding using probe-first approach.

        Phase 1: Probe all healthy servers for availability (lightweight)
        Phase 2: Send embedding request only to the first responder

        This avoids wasting compute on servers that won't be used.

        Args:
            text: Text to embed
            side: 'document' | 'query' (EG2 seam only: selects the prompt prefix and is
                mandatory when ``truncate_dim`` is set; validated and ignored otherwise)

        Returns:
            Embedding vector (normalized, ``embedding_dim`` dimensions)

        Raises:
            RuntimeError: If all servers fail and fallback is disabled
        """
        text = self._with_side(text, side)
        client = await self._get_client()

        # Get healthy servers (not in backoff period)
        healthy_urls = [
            url for url in self.config.server_urls if self._is_server_healthy(url)
        ]

        # If no healthy servers, try all of them
        if not healthy_urls:
            healthy_urls = self.config.server_urls

        if not healthy_urls:
            if self.config.use_fallback:
                logger.warning("No embedding servers configured, using hash fallback")
                return self._generate_fallback(text)
            raise RuntimeError("No embedding servers configured")

        # Phase 1: Probe for first available server
        winner_url = await self._get_first_available_server(client, healthy_urls)

        if winner_url is None:
            # All probes failed - try direct embedding on each server as fallback
            logger.debug("All probes failed, trying direct embedding")
            for url in healthy_urls:
                embedding = await self._embed_single_server(client, url, text)
                if embedding is not None:
                    return embedding

            # All servers failed
            if self.config.use_fallback:
                logger.warning("All embedding servers failed, using hash fallback")
                return self._generate_fallback(text)
            raise RuntimeError("All embedding servers failed")

        # Phase 2: Send embedding request to the winner
        embedding = await self._embed_single_server(client, winner_url, text)

        if embedding is not None:
            return embedding

        # Winner failed - try remaining servers sequentially
        remaining_urls = [u for u in healthy_urls if u != winner_url]
        for url in remaining_urls:
            embedding = await self._embed_single_server(client, url, text)
            if embedding is not None:
                return embedding

        # All servers failed
        if self.config.use_fallback:
            logger.warning("All embedding servers failed, using hash fallback")
            return self._generate_fallback(text)

        raise RuntimeError("All embedding servers failed")

    async def embed_batch_async(self, texts: list[str], side: Optional[str] = None) -> np.ndarray:
        """Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed

        Returns:
            Array of embedding vectors (N x embedding_dim)
        """
        tasks = [
            self.embed_async(text) if side is None else self.embed_async(text, side)
            for text in texts
        ]
        results = await asyncio.gather(*tasks)
        return np.array(results, dtype=np.float32)

    def _get_sync_pool(self) -> "concurrent.futures.ThreadPoolExecutor":
        """Get or create a reusable thread pool for sync wrappers."""
        with self._sync_pool_lock:
            if self._sync_pool is None:
                import concurrent.futures

                self._sync_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            return self._sync_pool

    async def _embed_and_close(self, text: str, side: Optional[str] = None) -> np.ndarray:
        """Run one embed request and always close async HTTP resources."""
        try:
            if side is None:
                return await self.embed_async(text)
            return await self.embed_async(text, side)
        finally:
            await self.close()

    async def _embed_batch_and_close(
        self, texts: list[str], side: Optional[str] = None
    ) -> np.ndarray:
        """Run one batch request and always close async HTTP resources."""
        try:
            if side is None:
                return await self.embed_batch_async(texts)
            return await self.embed_batch_async(texts, side)
        finally:
            await self.close()

    async def _health_check_and_close(self) -> dict[str, bool]:
        """Run one health check and always close async HTTP resources."""
        try:
            return await self.health_check_all()
        finally:
            await self.close()

    def embed_sync(self, text: str, side: Optional[str] = None) -> np.ndarray:
        """Synchronous wrapper for embed_async.

        Args:
            text: Text to embed
            side: 'document' | 'query' (see :meth:`embed_async`)

        Returns:
            Embedding vector (normalized)
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None:
            # Already in an event loop - use reusable thread pool
            pool = self._get_sync_pool()
            future = pool.submit(asyncio.run, self._embed_and_close(text, side))
            return future.result()
        else:
            # No event loop - create one
            return asyncio.run(self._embed_and_close(text, side))

    def embed_batch_sync(self, texts: list[str], side: Optional[str] = None) -> np.ndarray:
        """Synchronous wrapper for embed_batch_async.

        Args:
            texts: List of texts to embed

        Returns:
            Array of embedding vectors (N x embedding_dim)
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None:
            pool = self._get_sync_pool()
            future = pool.submit(asyncio.run, self._embed_batch_and_close(texts, side))
            return future.result()
        else:
            return asyncio.run(self._embed_batch_and_close(texts, side))

    def _generate_fallback(self, text: str) -> np.ndarray:
        """Generate hash-based pseudo-embedding as fallback.

        Uses SHA-256 to seed a random generator for deterministic embeddings.
        Preserves identity (same input = same embedding).
        Does NOT preserve similarity (similar != close).

        Args:
            text: Text to embed

        Returns:
            Pseudo-embedding vector (normalized)
        """
        return parallel_hash_fallback_embedding(text, self.config.embedding_dim)

    async def health_check_all(self) -> dict[str, bool]:
        """Check health of all configured servers.

        Returns:
            Dict mapping server URL to health status (True = healthy)
        """
        client = await self._get_client()
        results = {}

        for url in self.config.server_urls:
            try:
                resp = await client.get(f"{url}/health", timeout=2.0)
                results[url] = resp.status_code == 200
            except Exception:
                results[url] = False

        return results

    def health_check_all_sync(self) -> dict[str, bool]:
        """Synchronous wrapper for health_check_all."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None:
            pool = self._get_sync_pool()
            future = pool.submit(asyncio.run, self._health_check_and_close())
            return future.result()
        else:
            return asyncio.run(self._health_check_and_close())

    async def close(self) -> None:
        """Close the HTTP client and release resources."""
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None
        self._closed = True

    def close_sync(self) -> None:
        """Synchronous wrapper for close."""
        if self._http_client is not None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop is not None:
                pool = self._get_sync_pool()
                pool.submit(asyncio.run, self.close()).result()
            else:
                asyncio.run(self.close())
        if self._sync_pool is not None:
            self._sync_pool.shutdown(wait=False)
            self._sync_pool = None

    async def __aenter__(self) -> "ParallelEmbedderClient":
        """Enter the async context manager (``async with ParallelEmbedderClient()``)."""
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        """Close the HTTP client on context exit; never suppresses exceptions."""
        await self.close()

    @property
    def embedding_dim(self) -> int:
        """Return embedding dimension."""
        return self.config.embedding_dim

    def __del__(self):
        """Cleanup on garbage collection."""
        if self._sync_pool is not None:
            self._sync_pool.shutdown(wait=False)
            self._sync_pool = None
        if self._http_client is not None and not self._closed:
            # Can't reliably close async client in __del__
            # Just mark as closed to prevent further use
            self._closed = True


# Convenience function for one-off embeddings
async def embed_text_async(text: str, side: Optional[str] = None) -> np.ndarray:
    """Generate embedding for text using default parallel client.

    This is a convenience function for one-off embeddings. For multiple
    embeddings, create a ParallelEmbedderClient instance to reuse the
    HTTP connection pool.

    Args:
        text: Text to embed
        side: ``'document'`` or ``'query'`` for the EG2 seam; omitted values
            remain fail-closed when the seam is enabled.

    Returns:
        Embedding vector (normalized)
    """
    async with ParallelEmbedderClient() as client:
        return await client.embed_async(text, side=side)

