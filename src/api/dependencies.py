"""FastAPI dependency injection layer for the orchestrator API.

Provides typed dependency functions using FastAPI's Depends() pattern.
Replaces direct get_state() calls in route handlers, enabling:
- Testability: Override dependencies in tests without monkeypatching
- Type safety: Each handler declares exactly what it needs
- Validation: Required components raise HTTP 503 if unavailable

Usage in route handlers:
    from fastapi import Depends
    from src.api.dependencies import get_app_state, dep_gate_runner

    @router.post("/gates")
    async def run_gates(gate_runner: GateRunner = Depends(dep_gate_runner)):
        ...

Usage in tests:
    from src.api.dependencies import dep_gate_runner
    app.dependency_overrides[dep_gate_runner] = lambda: mock_gate_runner
"""

from __future__ import annotations

import logging
from threading import Lock
from typing import TYPE_CHECKING

from fastapi import HTTPException

from src.api.state import AppState, get_state

if TYPE_CHECKING:
    from src.api.health_tracker import BackendHealthTracker
    from src.gate_runner import GateRunner
    from src.features import Features
    from src.services.document_preprocessor import DocumentPreprocessor
    from src.vision.pipeline import VisionPipeline
    from src.vision.batch import BatchProcessor
    from src.vision.search import VisionSearch
    from src.vision.video import VideoProcessor
    from src.session import SQLiteSessionStore


# ── Core state dependency ─────────────────────────────────────────────────


def dep_app_state() -> "AppState":
    """Get the global application state."""
    return get_state()


# ── Required components (raise 503 if unavailable) ────────────────────────


def dep_gate_runner() -> "GateRunner":
    """Get GateRunner. Raises 503 if not initialized."""
    state = get_state()
    if state.gate_runner is None:
        raise HTTPException(
            status_code=503,
            detail="Gate runner not initialized",
        )
    return state.gate_runner


def dep_health_tracker() -> "BackendHealthTracker":
    """Get BackendHealthTracker (always available on AppState)."""
    return get_state().health_tracker


# ── Feature flags ─────────────────────────────────────────────────────────


def dep_features() -> "Features":
    """Get the current feature flags configuration."""
    from src.features import features

    return features()


# ── Document processing ───────────────────────────────────────────────────


def dep_document_preprocessor() -> "DocumentPreprocessor":
    """Get or lazily initialize the document preprocessor."""
    state = get_state()
    if state.document_preprocessor is None:
        from src.services.document_preprocessor import DocumentPreprocessor

        state.document_preprocessor = DocumentPreprocessor()
    return state.document_preprocessor


# ── Vision processing ─────────────────────────────────────────────────────


def dep_vision_pipeline() -> "VisionPipeline":
    """Get or lazily initialize the vision pipeline."""
    state = get_state()
    if state.vision_pipeline is None:
        from src.vision.pipeline import VisionPipeline

        state.vision_pipeline = VisionPipeline()
    return state.vision_pipeline


def dep_vision_batch_processor() -> "BatchProcessor":
    """Get or lazily initialize the vision batch processor."""
    state = get_state()
    if state.vision_batch_processor is None:
        from src.vision.batch import BatchProcessor

        state.vision_batch_processor = BatchProcessor()
    return state.vision_batch_processor


def dep_vision_search() -> "VisionSearch":
    """Get or lazily initialize the vision search engine."""
    state = get_state()
    if state.vision_search is None:
        from src.vision.search import VisionSearch

        state.vision_search = VisionSearch()
    return state.vision_search


def dep_vision_video_processor() -> "VideoProcessor":
    """Get or lazily initialize the vision video processor."""
    state = get_state()
    if state.vision_video_processor is None:
        from src.vision.video import VideoProcessor

        state.vision_video_processor = VideoProcessor()
    return state.vision_video_processor


# ── Session management ────────────────────────────────────────────────────


_session_store_lock = Lock()


def get_or_init_session_store(state: AppState) -> "SQLiteSessionStore":
    """Resolve the store on the state owned by the caller."""
    with _session_store_lock:
        if state.session_store is None:
            from src.session import SQLiteSessionStore

            state.session_store = SQLiteSessionStore()
            logging.getLogger(__name__).info("Initialized SQLiteSessionStore")
        return state.session_store


def dep_session_store() -> "SQLiteSessionStore":
    """Get or lazily initialize the session store."""
    return get_or_init_session_store(get_state())
