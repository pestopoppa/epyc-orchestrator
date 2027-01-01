#!/usr/bin/env python3
"""Run the Interax A2A wire checks and retention audit without a service."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.voice.interax_a2a_adapter import (  # noqa: E402
    A2AInspectorValidator,
    Artifact,
    LocalModelSwapConfig,
    Part,
    RetentionPolicyConfig,
    RetentionStore,
    StoreRetention,
    TaskState,
    WorkMessage,
    WorkSessionAdapter,
    check_asr,
    work_agent_card,
)


def run_audit() -> None:
    validator = A2AInspectorValidator()
    card = work_agent_card("http://interax.test/a2a")
    validator.validate_card(card.model_dump(mode="json", exclude_none=True))
    adapter = WorkSessionAdapter()
    task = adapter.send_message(
        WorkMessage(messageId="probe", role="ROLE_USER", parts=[Part(text="Audit")])
    ).task
    completed = adapter.update_task(
        task.id,
        TaskState.COMPLETED,
        artifact=Artifact(artifactId="report", parts=[Part(text="Complete")]),
    )
    validator.validate_task(completed.model_dump(mode="json", exclude_none=True))
    validator.validate_reconnect(
        adapter.reconnect(task.id, last_event_id="1"), expected=completed, revision=2
    )
    disabled = RetentionPolicyConfig()
    cap = StoreRetention(ttl_seconds=60, max_bytes=1024)
    enabled = RetentionPolicyConfig(
        recording_enabled=True, **{store.value: cap for store in RetentionStore}
    )
    for store in RetentionStore:
        if disabled.permits(store, age_seconds=0, total_bytes=1):
            raise ValueError(f"{store}: default recording must be disabled")
        if not enabled.permits(store, age_seconds=59, total_bytes=1024):
            raise ValueError(f"{store}: valid bounded recording was declined")
        if enabled.permits(store, age_seconds=60, total_bytes=1) or enabled.permits(
            store, age_seconds=0, total_bytes=1025
        ):
            raise ValueError(f"{store}: recording caps were not enforced")


def run_asr_fixture() -> None:
    config = LocalModelSwapConfig(
        llm_base_url="http://llama.test/v1",
        llm_model="fixture",
        asr_provider="whisper.cpp",
        asr_base_url="http://asr.test",
        tts_provider="qwentts.cpp",
        tts_base_url="http://tts.test",
    )

    def transcribe(request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or request.url.path != "/inference":
            return httpx.Response(404)
        if b"RIFF" not in request.read():
            return httpx.Response(400)
        return httpx.Response(200, json={"text": ""})

    with httpx.Client(transport=httpx.MockTransport(transcribe)) as client:
        check_asr(config.bind_asr(client))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-asr", action="store_true", help="also probe a mock ASR transport")
    args = parser.parse_args(argv)
    try:
        run_audit()
        if args.check_asr:
            run_asr_fixture()
    except (ValueError, RuntimeError) as exc:
        print(f"Interax audit failed: {exc}", file=sys.stderr)
        return 1
    print("Offline A2A conformance and retention audit passed.")
    if args.check_asr:
        print("ASR preflight passed against the mock transport.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
