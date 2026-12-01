"""Unit tests for FastAPI dependency injection layer.

Tests that dependency functions return correct types, raise 503 for
uninitialized required components, and return None for optional components.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest


class TestDepAppState:
    """Tests for dep_app_state — returns the global AppState."""

    def test_returns_app_state(self):
        from src.api.dependencies import dep_app_state
        from src.api.state import AppState

        state = dep_app_state()
        assert isinstance(state, AppState)

    def test_returns_same_instance(self):
        from src.api.dependencies import dep_app_state

        s1 = dep_app_state()
        s2 = dep_app_state()
        assert s1 is s2


class TestDepGateRunner:
    """Tests for dep_gate_runner — required, raises 503 if None."""

    def test_raises_503_when_none(self):
        from fastapi import HTTPException
        from src.api.dependencies import dep_gate_runner
        from src.api.state import get_state

        state = get_state()
        state.gate_runner = None
        with pytest.raises(HTTPException) as exc_info:
            dep_gate_runner()
        assert exc_info.value.status_code == 503
        assert "Gate runner" in exc_info.value.detail

    def test_returns_gate_runner_when_set(self):
        from src.api.dependencies import dep_gate_runner
        from src.api.state import get_state

        state = get_state()
        mock_runner = MagicMock()
        state.gate_runner = mock_runner
        try:
            result = dep_gate_runner()
            assert result is mock_runner
        finally:
            state.gate_runner = None


class TestDepHealthTracker:
    """Tests for dep_health_tracker — always available."""

    def test_returns_health_tracker(self):
        from src.api.dependencies import dep_health_tracker
        from src.api.health_tracker import BackendHealthTracker

        tracker = dep_health_tracker()
        assert isinstance(tracker, BackendHealthTracker)


class TestDepFeatures:
    """Tests for dep_features — returns current feature flags."""

    def test_returns_features_instance(self):
        from src.api.dependencies import dep_features
        from src.features import Features

        result = dep_features()
        assert isinstance(result, Features)

    def test_returns_current_features(self):
        from src.api.dependencies import dep_features

        result = dep_features()
        # Should return a Features object with some default values
        assert hasattr(result, "summary")
        assert isinstance(result.summary(), dict)


class TestDepDocumentPreprocessor:
    """Tests for dep_document_preprocessor — lazy initialization."""

    def test_lazy_initialization(self):
        from src.api.dependencies import dep_document_preprocessor
        from src.api.state import get_state
        from src.services.document_preprocessor import DocumentPreprocessor

        state = get_state()
        state.document_preprocessor = None

        result = dep_document_preprocessor()
        assert isinstance(result, DocumentPreprocessor)
        assert state.document_preprocessor is result

    def test_returns_existing_instance(self):
        from src.api.dependencies import dep_document_preprocessor
        from src.api.state import get_state

        state = get_state()
        mock = MagicMock()
        state.document_preprocessor = mock

        try:
            result = dep_document_preprocessor()
            assert result is mock
        finally:
            state.document_preprocessor = None


def _sqlalchemy_available() -> bool:
    """Check if sqlalchemy is available."""
    import importlib.util
    return importlib.util.find_spec("sqlalchemy") is not None


@pytest.mark.skipif(not _sqlalchemy_available(), reason="sqlalchemy required for vision tests")
class TestDepVisionComponents:
    """Tests for vision pipeline dependency functions."""

    def test_vision_pipeline_lazy_init(self):
        from src.api.dependencies import dep_vision_pipeline
        from src.api.state import get_state
        from src.vision.pipeline import VisionPipeline

        state = get_state()
        state.vision_pipeline = None

        result = dep_vision_pipeline()
        assert isinstance(result, VisionPipeline)
        assert state.vision_pipeline is result

    def test_vision_batch_processor_lazy_init(self):
        from src.api.dependencies import dep_vision_batch_processor
        from src.api.state import get_state
        from src.vision.batch import BatchProcessor

        state = get_state()
        state.vision_batch_processor = None

        result = dep_vision_batch_processor()
        assert isinstance(result, BatchProcessor)
        assert state.vision_batch_processor is result

    def test_vision_search_lazy_init(self):
        from src.api.dependencies import dep_vision_search
        from src.api.state import get_state
        from src.vision.search import VisionSearch

        state = get_state()
        state.vision_search = None

        result = dep_vision_search()
        assert isinstance(result, VisionSearch)
        assert state.vision_search is result

    def test_vision_video_processor_lazy_init(self):
        from src.api.dependencies import dep_vision_video_processor
        from src.api.state import get_state
        from src.vision.video import VideoProcessor

        state = get_state()
        state.vision_video_processor = None

        result = dep_vision_video_processor()
        assert isinstance(result, VideoProcessor)
        assert state.vision_video_processor is result


@pytest.mark.host_paths("/mnt/raid0/llm")
class TestDepSessionStore:
    """Tests for dep_session_store — lazy initialization."""

    def test_lazy_initialization(self):
        from src.api.dependencies import dep_session_store
        from src.api.state import get_state
        from src.session import SQLiteSessionStore

        state = get_state()
        state.session_store = None

        result = dep_session_store()
        assert isinstance(result, SQLiteSessionStore)
        assert state.session_store is result

    def test_returns_existing_instance(self):
        from src.api.dependencies import dep_session_store
        from src.api.state import get_state

        state = get_state()
        mock = MagicMock()
        state.session_store = mock

        try:
            result = dep_session_store()
            assert result is mock
        finally:
            state.session_store = None
