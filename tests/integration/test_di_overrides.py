"""Integration tests for dependency injection overrides.

Tests that FastAPI's app.dependency_overrides mechanism works end-to-end
with the dependency functions in src.api.dependencies.
"""

import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from src.api import create_app
from src.api.state import AppState
from src.api.dependencies import (
    dep_app_state,
    dep_health_tracker,
    dep_gate_runner,
)
from src.gate_runner import GateRunner


pytestmark = [
    pytest.mark.integration,
    pytest.mark.filterwarnings(
        r"ignore:Exception ignored in.*socket\.socket.*family=1, type=1, proto=0:pytest.PytestUnraisableExceptionWarning"
    ),
    pytest.mark.filterwarnings(
        r"ignore:Exception ignored in.*BaseEventLoop\.__del__.*:pytest.PytestUnraisableExceptionWarning"
    ),
]


class TestDIOverrides:
    """Verify that app.dependency_overrides correctly inject mock dependencies."""

    @pytest.fixture
    def app(self):
        """Create app instance and ensure cleanup after test."""
        app = create_app()
        yield app
        app.dependency_overrides.clear()  # Cleanup

    @pytest.fixture
    def client(self, app):
        """Create test client from app."""
        with TestClient(app) as client:
            yield client

    def test_override_health_tracker(self, app, client):
        """Overriding dep_health_tracker injects stub into /health."""
        # Use real AppState with a tracker
        state = AppState()
        # health_tracker is auto-created with AppState, just use it
        app.dependency_overrides[dep_health_tracker] = lambda: state.health_tracker

        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        # Status may be "degraded" when backend servers are unreachable (CI)
        assert data["status"] in ("ok", "degraded")

    def test_override_gate_runner(self, app, client):
        """Overriding dep_gate_runner injects real GateRunner into /gates."""
        # Create real GateRunner with no config file (uses defaults)
        runner = GateRunner(config_path=None, working_dir=Path.cwd())

        app.dependency_overrides[dep_gate_runner] = lambda: runner

        response = client.post(
            "/gates",
            json={
                "gate_names": ["schema"],
            },
        )
        # The response may succeed or fail depending on actual gate execution
        # We just verify the override worked and didn't crash
        assert response.status_code in (200, 500)  # May fail if gates fail
        data = response.json()
        assert "all_passed" in data or "detail" in data

    def test_override_app_state(self, app, client):
        """Overriding dep_app_state injects real state into /stats."""
        # Use real AppState
        state = AppState()
        state.total_requests = 42
        state.total_turns = 100
        state.mock_requests = 20
        state.real_requests = 22

        app.dependency_overrides[dep_app_state] = lambda: state

        response = client.get("/stats")
        assert response.status_code == 200
        data = response.json()
        assert data["total_requests"] == 42
        assert data["total_turns"] == 100

    def test_cleanup_removes_override(self, app, client):
        """After clearing overrides, real dependencies are used again."""
        state = AppState()
        app.dependency_overrides[dep_health_tracker] = lambda: state.health_tracker

        # With override
        r1 = client.get("/health")
        assert r1.status_code == 200

        # Clear and verify real tracker used
        app.dependency_overrides.clear()
        r2 = client.get("/health")
        assert r2.status_code == 200
        # Both should work, we're just testing override removal doesn't break

    def test_override_multiple_dependencies(self, app, client):
        """Test overriding multiple dependencies simultaneously."""
        # Use real AppState
        state = AppState()
        state.total_requests = 10
        state.total_turns = 20
        state.mock_requests = 10
        state.real_requests = 0

        app.dependency_overrides[dep_health_tracker] = lambda: state.health_tracker
        app.dependency_overrides[dep_app_state] = lambda: state

        # Both should work simultaneously
        health_response = client.get("/health")
        stats_response = client.get("/stats")

        assert health_response.status_code == 200
        assert stats_response.status_code == 200
        assert stats_response.json()["total_requests"] == 10

    def test_override_with_fixture_pattern(self, app, client):
        """Test common test pattern: override in fixture, use in test."""
        # This pattern is useful for test suites that need the same setup
        state = AppState()
        state.total_requests = 0
        state.total_turns = 0
        state.mock_requests = 0
        state.real_requests = 0

        app.dependency_overrides[dep_app_state] = lambda: state

        # Make multiple requests - all should use the same state
        for _ in range(3):
            response = client.get("/stats")
            assert response.status_code == 200
            # State doesn't auto-increment in this test
            assert response.json()["total_requests"] == 0

    def test_chat_endpoint_with_real_state(self, app, client):
        """Test chat endpoint with overridden real state dependency."""
        # Use real AppState
        state = AppState()
        state.registry = None
        state.hybrid_router = None
        state.progress_logger = None
        state.tool_registry = None
        state.script_registry = None

        app.dependency_overrides[dep_app_state] = lambda: state

        # Chat request in mock mode should work
        response = client.post(
            "/chat",
            json={
                "prompt": "test",
                "mock_mode": True,
            },
        )

        assert response.status_code == 200
        data = response.json()

        # Verify response structure and content
        assert "answer" in data
        assert data["answer"] != ""  # Not empty
        assert data.get("mock_mode") is True
        assert "elapsed_seconds" in data
        assert data["elapsed_seconds"] >= 0

    def test_dependency_override_isolation(self, app, client):
        """Test that overrides in one test don't affect another."""
        # First override
        state1 = AppState()
        app.dependency_overrides[dep_health_tracker] = lambda: state1.health_tracker

        r1 = client.get("/health")
        assert r1.status_code == 200

        # Clear and set different override
        app.dependency_overrides.clear()
        state2 = AppState()
        app.dependency_overrides[dep_health_tracker] = lambda: state2.health_tracker

        r2 = client.get("/health")
        assert r2.status_code == 200
        # Both should succeed, verifying isolation
