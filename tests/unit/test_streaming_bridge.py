"""Unit tests for src.api.streaming_bridge and its route re-exports."""

import asyncio
import threading
import time

import pytest

from src.api import streaming_bridge
from src.api.routes import openai_compat, voice


def test_routes_share_drain_helper():
    assert openai_compat._drain_thread_task is streaming_bridge.drain_thread_task
    assert voice._drain_thread_task is streaming_bridge.drain_thread_task


def test_openai_compat_public_aliases():
    assert openai_compat.direct_call_prompt is openai_compat._direct_call_prompt
    assert openai_compat.split_leading_reasoning is openai_compat._split_leading_reasoning
    assert (
        openai_compat.raise_admission_denied_text is openai_compat._raise_admission_denied_text
    )
    assert (
        openai_compat.LeadingReasoningChunkFilter is openai_compat._LeadingReasoningChunkFilter
    )


def test_voice_does_not_import_private_openai_helpers():
    import inspect

    src = inspect.getsource(voice)
    assert "import _direct_call_prompt" not in src
    assert "            _LeadingReasoningChunkFilter,\n" not in src


def test_drain_waits_for_worker():
    asyncio.run(_drain_waits())


async def _drain_waits():
    done = threading.Event()
    cancel = threading.Event()

    def work():
        time.sleep(0.1)
        done.set()

    task = asyncio.create_task(asyncio.to_thread(work))
    await streaming_bridge.drain_thread_task(task, cancel)
    assert done.is_set()
    assert not cancel.is_set()


def test_drain_cancel_sets_event_and_reraises_after_worker_exit():
    asyncio.run(_drain_cancel())


async def _drain_cancel():
    done = threading.Event()
    cancel = threading.Event()

    def work():
        cancel.wait(2)
        done.set()

    task = asyncio.create_task(asyncio.to_thread(work))
    drainer = asyncio.create_task(streaming_bridge.drain_thread_task(task, cancel))
    await asyncio.sleep(0.05)
    drainer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await drainer
    assert cancel.is_set()
    assert done.is_set()
