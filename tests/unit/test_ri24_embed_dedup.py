import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from orchestration.repl_memory.embedder import TaskEmbedder, request_embedding_cache
from src.api.routes.chat_pipeline.routing import _route_request_async
from src.api.routes.chat_routing import _select_mode


def make_embedder():
    embedder = TaskEmbedder()
    embedder._generate_embedding = Mock(side_effect=lambda text, side: np.array([len(text), 1.0]))
    return embedder


def test_cache_keys_copies_and_stats():
    embedder = make_embedder()
    task = {"objective": "work", "task_type": "chat", "priority": "interactive"}
    with request_embedding_cache() as cache:
        first = embedder.embed_task_ir(task, side="query")
        first[:] = 0
        assert np.any(embedder.embed_task_ir(task, side="query"))
        embedder.embed_task_ir({**task, "task_type": "code"}, side="query")
        embedder.embed_task_ir(task, side="document")
        embedder.embed_text("other", side="query")
        embedder.embed_text("other", side="query")
        assert (cache.hits, cache.misses) == (2, 4)
    embedder.embed_text("other", side="query")
    embedder.embed_text("other", side="query")
    assert embedder._generate_embedding.call_count == 6


def test_separate_async_requests_are_isolated():
    embedder = make_embedder()

    async def request():
        with request_embedding_cache() as cache:
            embedder.embed_text("same")
            await asyncio.sleep(0)
            embedder.embed_text("same")
            return cache.hits, cache.misses

    async def run():
        return await asyncio.gather(request(), request())

    assert asyncio.run(run()) == [(1, 1), (1, 1)]
    assert embedder._generate_embedding.call_count == 2


def test_route_and_mode_share_request_cache(monkeypatch):
    embedder = make_embedder()
    prompt = "Investigate this complex multi-step problem with tools and explain the result."
    task = {"objective": prompt, "task_type": "chat", "priority": "interactive"}

    class Router:
        def route(self, ir):
            embedder.embed_task_ir(ir, side="query")
            embedder.embed_task_ir(ir, side="query")

        def route_with_mode(self, ir):
            embedder.embed_task_ir(ir, side="query")
            return [], "test", "repl"

    router = Router()
    state = SimpleNamespace(hybrid_router=router)
    monkeypatch.setattr("src.api.routes.chat_routing._should_use_direct", lambda *a: False)

    def route(request, state):
        state.hybrid_router.route(task)
        return SimpleNamespace(task_id="test")

    async def request():
        await _route_request_async(SimpleNamespace(), state, route_fn=route)
        return await asyncio.to_thread(_select_mode, prompt, "", state)

    assert asyncio.run(request()) == "repl"
    assert embedder._generate_embedding.call_count == 1
    assert asyncio.run(request()) == "repl"
    assert embedder._generate_embedding.call_count == 2
