"""Explicit API runtime switches (audit A1-10).

Production code must not sniff ``PYTEST_CURRENT_TEST``. Defaults here are the
production behaviour; ``tests/conftest.py`` calls :func:`configure` before any
application import to select the hermetic test behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ApiRuntimeMode:
    #: Run the app lifespan (AppState/MemRL/registry init). TestClient startup
    #: can deadlock on recursive config bootstrap, so tests turn this off.
    run_lifespan: bool = True
    #: Start the client-disconnect watcher for real-mode /chat requests.
    watch_disconnect: bool = True
    #: Run the architect plan call inline instead of via ``asyncio.to_thread``
    #: (avoids teardown hangs with mocked primitives in tests).
    inline_plan_calls: bool = False


_mode = ApiRuntimeMode()


def get_mode() -> ApiRuntimeMode:
    return _mode


def configure(
    *,
    run_lifespan: bool | None = None,
    watch_disconnect: bool | None = None,
    inline_plan_calls: bool | None = None,
) -> ApiRuntimeMode:
    """Override selected switches; ``None`` leaves a switch unchanged."""
    if run_lifespan is not None:
        _mode.run_lifespan = run_lifespan
    if watch_disconnect is not None:
        _mode.watch_disconnect = watch_disconnect
    if inline_plan_calls is not None:
        _mode.inline_plan_calls = inline_plan_calls
    return _mode
