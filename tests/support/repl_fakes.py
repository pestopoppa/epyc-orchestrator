"""Shared REPL fakes for tests."""

from unittest.mock import Mock

from src.repl_environment.state import _StateMixin
from src.repl_environment.types import ExplorationLog


class MockREPLEnvironment(_StateMixin):
    """Mock REPL environment for testing state mixin."""

    def __init__(self):
        self.config = Mock()
        self.context = "Test context with some data"
        self.artifacts = {}
        self._exploration_calls = 0
        self._exploration_log = ExplorationLog()
        self._execution_count = 0
        self._final_answer = None
        self._grep_hits_buffer = []
        self._findings_buffer = []
        self._globals = {}
        self._builtin_global_keys = frozenset({"artifacts"})
        self.progress_logger = None
        self.task_id = "test_task_123"
        self.role = "worker_general"

    def _build_globals(self):
        """Build globals dict."""
        return {"artifacts": self.artifacts}
