#!/usr/bin/env python3
"""Tests for API module imports, signature compatibility, and wiring.

Catches broken imports/cycles across ``src.api``, missing parameters in key
prompt builders (e.g. ``routing_context`` from commit 7b4b2da), and AppState /
RoutingResult / ROLE_TIMEOUTS invariants.
"""

import ast
import importlib
import inspect
import pkgutil
from pathlib import Path

import pytest

import src.api as _src_api_pkg

_RETIRED_ARCHITECT_ROLE = "architect_" "coding"

# Modules under src.api with optional third-party deps or host-only side effects.
_IMPORT_SMOKE_EXCLUDE: frozenset[str] = frozenset()


def _discover_api_modules() -> list[str]:
    return sorted(
        mod.name
        for mod in pkgutil.walk_packages(_src_api_pkg.__path__, prefix=f"{_src_api_pkg.__name__}.")
        if mod.name not in _IMPORT_SMOKE_EXCLUDE
    )


@pytest.mark.parametrize("module_name", _discover_api_modules())
def test_api_module_importable(module_name: str):
    """Every module under src.api imports cleanly without cycles or missing symbols."""
    mod = importlib.import_module(module_name)
    assert mod is not None


class TestSignatureCompatibility:
    """Verify key function signatures have expected parameters."""

    def test_build_root_lm_prompt_routing_context(self):
        """Verify routing_context param exists (the param whose absence crashed benchmarks)."""
        from src.prompt_builders import build_root_lm_prompt

        sig = inspect.signature(build_root_lm_prompt)
        assert "routing_context" in sig.parameters, (
            "routing_context missing from build_root_lm_prompt"
        )


class TestChatRouteImportSource:
    """Verify chat.py imports critical functions from the right module."""

    def test_no_orchestrator_imports(self):
        """chat.py must not import from deleted orchestrator.py facade."""
        chat_path = Path(__file__).parent.parent.parent / "src" / "api" / "routes" / "chat.py"
        tree = ast.parse(chat_path.read_text())

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module and "orchestrator" in node.module:
                    imported_names = [alias.name for alias in node.names]
                    raise AssertionError(
                        f"chat.py still imports from deleted orchestrator facade: {imported_names}. "
                        f"Import from src.prompt_builders or decomposed modules instead."
                    )

    def test_orchestrator_facade_deleted(self):
        """Verify orchestrator.py facade no longer exists."""
        facade_path = (
            Path(__file__).parent.parent.parent / "src" / "api" / "services" / "orchestrator.py"
        )
        assert not facade_path.exists(), (
            "src/api/services/orchestrator.py still exists — it should have been deleted "
            "during Phase 1 decomposition."
        )


class TestCallableSmoke:
    """Verify key functions are callable with expected args."""

    def test_build_root_lm_prompt_callable(self):
        """build_root_lm_prompt works with all expected arguments."""
        from src.prompt_builders import build_root_lm_prompt

        result = build_root_lm_prompt(
            state="ready",
            original_prompt="test prompt",
            last_output="",
            last_error="",
            turn=0,
            routing_context="Role: frontdoor",
        )
        assert isinstance(result, str)
        assert len(result) > 0

    def test_extract_code_from_response_callable(self):
        """extract_code_from_response works."""
        from src.prompt_builders import extract_code_from_response

        result = extract_code_from_response("```python\nprint('hello')\n```")
        assert isinstance(result, str)

    def test_auto_wrap_final_callable(self):
        """auto_wrap_final works."""
        from src.prompt_builders import auto_wrap_final

        result = auto_wrap_final("print('hello')")
        assert isinstance(result, str)


class TestRoutingResult:
    """Tests for RoutingResult dataclass."""

    def test_default_values(self):
        from src.api.routes.chat_utils import RoutingResult

        r = RoutingResult(task_id="test-123", task_ir={}, use_mock=False)
        assert r.task_id == "test-123"
        assert r.use_mock is False
        assert r.routing_decision == []
        assert r.routing_strategy == ""
        assert r.formalization_applied is False
        assert r.timeout_s > 0

    def test_role_property(self):
        from src.api.routes.chat_utils import RoutingResult

        r = RoutingResult(
            task_id="t",
            task_ir={},
            use_mock=False,
            routing_decision=["architect_general"],
        )
        assert r.role == "architect_general"

    def test_role_property_empty(self):
        from src.api.routes.chat_utils import RoutingResult

        r = RoutingResult(task_id="t", task_ir={}, use_mock=False)
        assert "frontdoor" in r.role.lower()

    def test_timeout_for_role(self):
        from src.api.routes.chat_utils import RoutingResult

        r = RoutingResult(task_id="t", task_ir={}, use_mock=False)
        # Differentiated timeouts by role size/speed
        assert r.timeout_for_role("worker_explore") == 60
        assert r.timeout_for_role("worker_fast") == 30
        assert r.timeout_for_role("architect_general") == 600
        assert r.timeout_for_role("frontdoor") == 180


class TestRoleTimeouts:
    """Tests for ROLE_TIMEOUTS mapping."""

    def test_all_known_roles_have_timeouts(self):
        from src.api.routes.chat_utils import ROLE_TIMEOUTS

        expected_roles = [
            "worker_explore",
            "worker_math",
            "worker_vision",
            "frontdoor",
            "coder_escalation",
            "architect_general",
        ]
        for role in expected_roles:
            assert role in ROLE_TIMEOUTS, f"Missing timeout for {role}"

    def test_worker_timeouts_shorter_than_architect(self):
        from src.api.routes.chat_utils import ROLE_TIMEOUTS

        # Workers get shorter timeouts for faster circuit breaker response
        assert ROLE_TIMEOUTS["worker_explore"] < ROLE_TIMEOUTS["architect_general"]
        assert _RETIRED_ARCHITECT_ROLE not in ROLE_TIMEOUTS
        assert ROLE_TIMEOUTS["worker_explore"] == 60
        assert ROLE_TIMEOUTS["architect_general"] == 600

    def test_default_timeout_exists(self):
        from src.api.routes.chat_utils import DEFAULT_TIMEOUT_S

        assert DEFAULT_TIMEOUT_S > 0
        assert DEFAULT_TIMEOUT_S <= 600


class TestHealthTrackerWiring:
    """Verify health tracker is wired into AppState and HealthResponse."""

    def test_appstate_has_health_tracker(self):
        from src.api.health_tracker import BackendHealthTracker
        from src.api.state import AppState

        state = AppState()
        assert hasattr(state, "health_tracker")
        assert isinstance(state.health_tracker, BackendHealthTracker)

    def test_health_response_has_backend_health_field(self):
        from src.api.models.responses import HealthResponse

        resp = HealthResponse(status="ok")
        assert hasattr(resp, "backend_health")
        assert resp.backend_health is None  # default
