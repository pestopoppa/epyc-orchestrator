"""CS-25 interlocutor 16k context management tests and multi-turn referent harness."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from src.session import SQLiteSessionStore
from src.voice import (
    ContextTrimResult,
    ContextTrimStrategy,
    DEFAULT_INTERLOCUTOR_CONTEXT_BUDGET_TOKENS,
    DEFAULT_INTERLOCUTOR_RESERVE_TOKENS,
    InterlocutorContextBudget,
    InterlocutorContextManager,
    InterlocutorContextTurn,
    VoiceController,
    VoiceEvent,
    VoiceTurn,
    estimate_audio_tokens,
    estimate_turn_tokens,
)


# =============================================================================
# Offline Multi-Turn Referent-Retention Harness (CS-4-style 16k+ voice scripts)
# =============================================================================


@dataclass(frozen=True)
class ReferentProbe:
    """One planted fact/referent from an earlier turn and the query checking it."""

    probe_id: str
    source_turn_id: str
    bucket: str  # "early", "mid", or "recent"
    expected_tokens: tuple[str, ...]
    query_prompt: str


@dataclass(frozen=True)
class ReferentScript:
    """Simulated multi-turn voice session exceeding the 16k interlocutor window."""

    script_id: str
    system_prompt: str
    turns: tuple[InterlocutorContextTurn, ...]
    active_turn: VoiceTurn
    probes: tuple[ReferentProbe, ...]


def _build_cs4_referent_scripts() -> tuple[ReferentScript, ...]:
    """Construct realistic 16k+ voice transcripts with planted early/mid/recent referents."""
    # Script 1: 28 turns (~12.4 minutes of voice audio = ~18,600 audio tokens + text > 16k).
    # Early facts are concise enough to survive deterministic CS-15 summary snippets.
    script1_turns: list[InterlocutorContextTurn] = []
    planted_1: dict[int, tuple[str, str, float]] = {
        0: ("user", "Target GPU is MI210 card 2 on epyc-node-3.", 26.0),
        2: ("user", "Fallback ports: 9002 qwentts and 9000 whisper.", 25.0),
        5: ("user", "Budget cap is $42.50 under ticket CS-25.", 27.0),
        9: ("user", "Contact is Elena Rossi on extension 4418.", 26.0),
        14: ("user", "Checkpoint commit is 0f140b10 on branch main.", 28.0),
        25: ("user", "Deploy artifact step-audio-q4.gguf onto that card.", 24.0),
    }
    for idx in range(28):
        if idx in planted_1:
            role, text, dur = planted_1[idx]
        elif idx % 2 == 0:
            role = "user"
            text = (
                f"Turn {idx}: Walk through the routine acoustic calibration checklist "
                f"and verify PCM sample rate alignment for segment {idx}."
            )
            dur = 26.0
        else:
            role = "assistant"
            text = (
                f"Turn {idx}: Confirmed segment {idx} PCM alignment and telemetry "
                f"buffers look nominal with zero clipped frames."
            )
            dur = 27.0
        script1_turns.append(
            InterlocutorContextTurn(
                turn_id=f"s1-t{idx:02d}",
                role=role,
                text=text,
                audio_bytes=int(dur * 32_000),
                audio_duration_s=dur,
            )
        )

    script1 = ReferentScript(
        script_id="cs4-infra-rollout-12m",
        system_prompt="You are a concise voice interlocutor. Preserve exact technical values.",
        turns=tuple(script1_turns),
        active_turn=VoiceTurn(
            turn_id="s1-active",
            session_id="cs4-infra-rollout-12m",
            audio_chunk=b"\x01\x02" * 16_000 * 6,
            language="en",
            transcript="Does the fallback port, ticket budget, and target card from earlier match?",
            metadata={"audio_duration_s": 6.0},
        ),
        probes=(
            ReferentProbe(
                probe_id="gpu-card",
                source_turn_id="s1-t00",
                bucket="early",
                expected_tokens=("MI210", "card 2", "epyc-node-3"),
                query_prompt="Which GPU card and host did we pick at the start?",
            ),
            ReferentProbe(
                probe_id="fallback-ports",
                source_turn_id="s1-t02",
                bucket="early",
                expected_tokens=("9002", "9000"),
                query_prompt="What were the fallback TTS and STT ports?",
            ),
            ReferentProbe(
                probe_id="budget-ticket",
                source_turn_id="s1-t05",
                bucket="early",
                expected_tokens=("$42.50", "CS-25"),
                query_prompt="What budget cap and ticket ID did we set?",
            ),
            ReferentProbe(
                probe_id="contact-ext",
                source_turn_id="s1-t09",
                bucket="mid",
                expected_tokens=("Elena Rossi", "4418"),
                query_prompt="Who is the contact and what is their extension?",
            ),
            ReferentProbe(
                probe_id="checkpoint-hash",
                source_turn_id="s1-t14",
                bucket="mid",
                expected_tokens=("0f140b10",),
                query_prompt="Which checkpoint commit did we reference?",
            ),
            ReferentProbe(
                probe_id="deploy-artifact",
                source_turn_id="s1-t25",
                bucket="recent",
                expected_tokens=("step-audio-q4.gguf",),
                query_prompt="Which model artifact are we deploying on that card?",
            ),
        ),
    )

    # Script 2: 32-turn bilingual/customer support trace (~14 minutes audio = ~21,000+ tokens)
    # with dense early details and late pronoun resolution ("that order", "her callback").
    script2_turns: list[InterlocutorContextTurn] = []
    planted_2: dict[int, tuple[str, str, float]] = {
        1: ("user", "Order ID ORD-7741 ships to Milan warehouse B4.", 26.0),
        4: ("user", "Customer Sofia Conti prefers Italian callback at 14:30.", 27.0),
        10: ("user", "Customs code is HS-847130 with weight 4.25 kg.", 25.0),
        18: ("user", "Carrier tracking pin is TRK-9918.", 26.0),
        29: ("user", "Hold shipment if customs duty exceeds 85 EUR.", 24.0),
    }
    for idx in range(32):
        if idx in planted_2:
            role, text, dur = planted_2[idx]
        elif idx % 2 == 0:
            role = "user"
            text = f"Customer follow-up note {idx}: checking dispatch queue latency and packaging."
            dur = 25.0
        else:
            role = "assistant"
            text = f"Agent update {idx}: dispatch queue {idx} verified with no hold flags."
            dur = 26.0
        script2_turns.append(
            InterlocutorContextTurn(
                turn_id=f"s2-t{idx:02d}",
                role=role,
                text=text,
                audio_bytes=int(dur * 32_000),
                audio_duration_s=dur,
            )
        )

    script2 = ReferentScript(
        script_id="cs4-order-dispatch-14m",
        system_prompt="Assist the operator with order dispatch and referent recall.",
        turns=tuple(script2_turns),
        active_turn=VoiceTurn(
            turn_id="s2-active",
            session_id="cs4-order-dispatch-14m",
            audio_chunk=b"\x03\x04" * 16_000 * 5,
            language="en",
            transcript="Read back that order ID, her callback time, and the duty ceiling.",
            metadata={"audio_duration_s": 5.0},
        ),
        probes=(
            ReferentProbe(
                probe_id="order-id",
                source_turn_id="s2-t01",
                bucket="early",
                expected_tokens=("ORD-7741", "B4"),
                query_prompt="What is that order ID and destination bay?",
            ),
            ReferentProbe(
                probe_id="callback-time",
                source_turn_id="s2-t04",
                bucket="early",
                expected_tokens=("Sofia Conti", "14:30"),
                query_prompt="Who is the customer and when is her callback?",
            ),
            ReferentProbe(
                probe_id="customs-code",
                source_turn_id="s2-t10",
                bucket="mid",
                expected_tokens=("HS-847130", "4.25 kg"),
                query_prompt="What customs code and weight were recorded?",
            ),
            ReferentProbe(
                probe_id="tracking-pin",
                source_turn_id="s2-t18",
                bucket="mid",
                expected_tokens=("TRK-9918",),
                query_prompt="What is the carrier tracking pin?",
            ),
            ReferentProbe(
                probe_id="duty-ceiling",
                source_turn_id="s2-t29",
                bucket="recent",
                expected_tokens=("85 EUR",),
                query_prompt="What is the customs duty ceiling?",
            ),
        ),
    )

    return (script1, script2)


def run_referent_retention_harness(
    store: SQLiteSessionStore,
    *,
    budget: InterlocutorContextBudget | None = None,
) -> dict[str, dict[str, Any]]:
    """Run all 3 context-trim strategies on CS-4-style 16k+ scripts and aggregate metrics."""
    cfg = budget or InterlocutorContextBudget()
    scripts = _build_cs4_referent_scripts()
    manager = InterlocutorContextManager(
        budget=cfg,
        store=store,
        seed_store_if_empty=True,
    )

    per_strategy: dict[str, dict[str, Any]] = {}
    for strategy in ContextTrimStrategy:
        per_strategy[strategy.value] = {
            "strategy": strategy.value,
            "scripts_evaluated": len(scripts),
            "all_within_budget": True,
            "total_tokens_before": 0,
            "total_tokens_after": 0,
            "reclaimed_tokens": 0,
            "turns_before": 0,
            "turns_retained": 0,
            "turns_evicted": 0,
            "turns_downgraded_to_text": 0,
            "probes_total": 0,
            "probes_matched": 0,
            "early_probes_total": 0,
            "early_probes_matched": 0,
            "mid_probes_total": 0,
            "mid_probes_matched": 0,
            "recent_probes_total": 0,
            "recent_probes_matched": 0,
            "script_details": [],
        }

    for script in scripts:
        # Seed canonical CS-15 SQLite session store cleanly before comparing strategies.
        manager.sync_session_turns(store, script.script_id, script.turns)
        results = manager.compare_strategies(
            session_id=script.script_id,
            history=script.turns,
            active_turn=script.active_turn,
            system_prompt=script.system_prompt,
            store=store,
        )
        for strat_name, result in results.items():
            agg = per_strategy[strat_name]
            rendered = result.rendered_text()
            matched = 0
            early_total = early_matched = 0
            mid_total = mid_matched = 0
            recent_total = recent_matched = 0
            missed_probes: list[str] = []

            for probe in script.probes:
                hit = all(tok in rendered for tok in probe.expected_tokens)
                if hit:
                    matched += 1
                else:
                    missed_probes.append(probe.probe_id)
                if probe.bucket == "early":
                    early_total += 1
                    early_matched += int(hit)
                elif probe.bucket == "mid":
                    mid_total += 1
                    mid_matched += int(hit)
                else:
                    recent_total += 1
                    recent_matched += int(hit)

            agg["all_within_budget"] = agg["all_within_budget"] and result.within_budget
            agg["total_tokens_before"] += result.total_tokens_before
            agg["total_tokens_after"] += result.total_tokens_after
            agg["reclaimed_tokens"] += result.reclaimed_tokens
            agg["turns_before"] += result.turns_before
            agg["turns_retained"] += result.turns_retained
            agg["turns_evicted"] += result.turns_evicted
            agg["turns_downgraded_to_text"] += result.turns_downgraded_to_text
            agg["probes_total"] += len(script.probes)
            agg["probes_matched"] += matched
            agg["early_probes_total"] += early_total
            agg["early_probes_matched"] += early_matched
            agg["mid_probes_total"] += mid_total
            agg["mid_probes_matched"] += mid_matched
            agg["recent_probes_total"] += recent_total
            agg["recent_probes_matched"] += recent_matched
            agg["script_details"].append(
                {
                    "script_id": script.script_id,
                    "total_tokens_before": result.total_tokens_before,
                    "total_tokens_after": result.total_tokens_after,
                    "reclaimed_tokens": result.reclaimed_tokens,
                    "turns_before": result.turns_before,
                    "turns_retained": result.turns_retained,
                    "turns_evicted": result.turns_evicted,
                    "turns_downgraded_to_text": result.turns_downgraded_to_text,
                    "summary_source": result.summary_source,
                    "summary_tokens": result.summary_tokens,
                    "probes_matched": matched,
                    "probes_total": len(script.probes),
                    "referent_accuracy": round(matched / len(script.probes), 4),
                    "missed_probes": missed_probes,
                }
            )

    for agg in per_strategy.values():
        total_p = agg["probes_total"]
        agg["referent_accuracy"] = round(agg["probes_matched"] / total_p, 4) if total_p else 1.0
        agg["early_referent_accuracy"] = (
            round(agg["early_probes_matched"] / agg["early_probes_total"], 4)
            if agg["early_probes_total"]
            else 1.0
        )
        agg["mid_referent_accuracy"] = (
            round(agg["mid_probes_matched"] / agg["mid_probes_total"], 4)
            if agg["mid_probes_total"]
            else 1.0
        )
        agg["recent_referent_accuracy"] = (
            round(agg["recent_probes_matched"] / agg["recent_probes_total"], 4)
            if agg["recent_probes_total"]
            else 1.0
        )
        agg["token_utilization_ratio"] = round(
            agg["total_tokens_after"]
            / (len(scripts) * cfg.available_input_tokens),
            4,
        )

    return per_strategy


# =============================================================================
# Fixtures & Fakes
# =============================================================================


@pytest.fixture
def store(tmp_path: Path) -> SQLiteSessionStore:
    db = SQLiteSessionStore(
        db_path=tmp_path / "cs25_sessions.db",
        embeddings_path=tmp_path / "cs25_embeddings.npy",
    )
    try:
        yield db
    finally:
        db.close()


class _FakeAudioQueue:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def stop_queued_audio(self, session_id: str, turn_id: str) -> None:
        self.calls.append((session_id, turn_id))


class _CapturingInterlocutor:
    def __init__(self, *, healthy: bool = True) -> None:
        self.healthy = healthy
        self.seen_turns: list[VoiceTurn] = []

    def respond(self, turn: VoiceTurn):
        self.seen_turns.append(turn)
        yield VoiceEvent("text_delta", f"ok:{len(turn.conversation_context)}")
        yield VoiceEvent("end")

    def inject(self, text: str) -> None:
        pass

    def cancel_generation(self) -> None:
        pass

    def cancel_vocoder(self) -> None:
        pass

    def cancel_orchestrator(self) -> None:
        pass

    def health(self) -> bool:
        return self.healthy


class _DummyCascade:
    def ingest(self, audio_chunk: bytes) -> str:
        return "transcript"

    def respond(self, turn: VoiceTurn):
        yield VoiceEvent("text_delta", "cascade")
        yield VoiceEvent("end")

    def cancel_generation(self) -> None:
        pass

    def cancel_vocoder(self) -> None:
        pass

    def cancel_orchestrator(self) -> None:
        pass

    def health(self) -> bool:
        return True

    def inject(self, text: str) -> None:
        pass


# =============================================================================
# 1. Budget Validation & Token Estimation
# =============================================================================


def test_budget_defaults_and_validation() -> None:
    assert DEFAULT_INTERLOCUTOR_CONTEXT_BUDGET_TOKENS == 16_384
    assert DEFAULT_INTERLOCUTOR_RESERVE_TOKENS == 2048

    default_budget = InterlocutorContextBudget()
    assert default_budget.available_input_tokens == 14_336

    with pytest.raises(ValueError):
        InterlocutorContextBudget(max_context_tokens=0)
    with pytest.raises(ValueError):
        InterlocutorContextBudget(max_context_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        InterlocutorContextBudget(max_context_tokens=1000, reserve_tokens=1000)
    with pytest.raises(ValueError):
        InterlocutorContextBudget(reserve_tokens=-1)
    with pytest.raises(ValueError):
        InterlocutorContextBudget(keep_recent_turns=-1)
    with pytest.raises(ValueError):
        InterlocutorContextBudget(chars_per_token=0.2)
    with pytest.raises(ValueError):
        ContextTrimStrategy("unknown_strategy")


def test_audio_and_turn_token_estimation_and_coercion() -> None:
    budget = InterlocutorContextBudget()
    assert estimate_audio_tokens(audio_bytes=32_000, budget=budget) == 25
    assert estimate_audio_tokens(audio_duration_s=10.0, budget=budget) == 250
    assert estimate_audio_tokens(audio_tokens=77, audio_bytes=64_000, budget=budget) == 77
    assert estimate_audio_tokens(audio_bytes=0, audio_duration_s=0.0, budget=budget) == 0

    turn = InterlocutorContextTurn(
        turn_id="t-1",
        role="user",
        text="Verify port 9002.",
        audio_duration_s=4.0,
        must_preserve=("9002", "MI210"),
        display={"port": 9002},
    )
    assert turn.has_audio is True
    assert turn.modality == "multimodal"
    tok_full = estimate_turn_tokens(turn, budget=budget, include_audio=True)
    tok_text = estimate_turn_tokens(turn, budget=budget, include_audio=False)
    assert tok_full - tok_text == 100

    downgraded = turn.without_audio()
    assert downgraded.has_audio is False
    assert downgraded.modality == "text"
    assert downgraded.replaced_audio_with_text is True
    assert estimate_turn_tokens(downgraded, budget=budget) == tok_text

    coerced = InterlocutorContextTurn.from_any(
        {"turn_id": "d-1", "transcript": "hello", "audio_chunk": b"x" * 32_000}
    )
    assert coerced.turn_id == "d-1"
    assert coerced.effective_text == "hello"
    assert coerced.audio_bytes == 32_000
    assert coerced.has_audio is True


# =============================================================================
# 2. Full Audio History & Text-Only Replacement
# =============================================================================


def test_full_audio_history_evicts_oldest_and_preserves_system_and_active() -> None:
    budget = InterlocutorContextBudget(max_context_tokens=2000, reserve_tokens=400)
    # available_input_tokens = 1600
    manager = InterlocutorContextManager(
        strategy=ContextTrimStrategy.FULL_AUDIO_HISTORY,
        budget=budget,
        system_prompt="System prompt stay intact.",
    )
    turns = [
        InterlocutorContextTurn(
            turn_id=f"t-{i}",
            role="user" if i % 2 == 0 else "assistant",
            text=f"Message {i} with marker M-{i}.",
            audio_duration_s=12.0,  # ~300 audio tokens each
        )
        for i in range(8)
    ]
    active = InterlocutorContextTurn(
        turn_id="t-active", role="user", text="Active request.", audio_duration_s=4.0
    )

    result = manager.prepare_context(session_id="s-full", history=turns, active_turn=active)
    assert result.within_budget is True
    assert result.trimmed is True
    assert result.preserved_system_prompt is True
    assert result.preserved_active_turn is True
    assert result.turns_evicted > 0
    assert result.turns_downgraded_to_text == 0
    retained_ids = [t.turn_id for t in result.retained_turns]
    assert retained_ids == [f"t-{i}" for i in range(8 - result.turns_retained, 8)]
    assert result.evicted_turn_ids == tuple(f"t-{i}" for i in range(result.turns_evicted))
    assert all(t.has_audio for t in result.retained_turns)


def test_oversized_system_and_active_still_preserved() -> None:
    budget = InterlocutorContextBudget(max_context_tokens=512, reserve_tokens=128)
    manager = InterlocutorContextManager(
        strategy=ContextTrimStrategy.FULL_AUDIO_HISTORY,
        budget=budget,
        system_prompt="X" * 900,
    )
    turns = [InterlocutorContextTurn(turn_id="t-0", text="old", audio_duration_s=5.0)]
    active = InterlocutorContextTurn(turn_id="t-act", text="Y" * 600)

    result = manager.prepare_context(session_id="s-over", history=turns, active_turn=active)
    assert result.preserved_system_prompt is True
    assert result.preserved_active_turn is True
    assert result.turns_retained == 0
    assert result.evicted_turn_ids == ("t-0",)
    assert result.within_budget is False


def test_text_only_replacement_downgrades_audio_before_evicting() -> None:
    budget = InterlocutorContextBudget(
        max_context_tokens=1800,
        reserve_tokens=200,
        keep_recent_audio_turns=2,
    )
    # available = 1600 tokens; 6 turns * 320 tokens = ~1920 tokens (> 1600)
    # Downgrading oldest 2 audio turns saves ~600 tokens -> all 6 turns fit!
    manager = InterlocutorContextManager(
        strategy=ContextTrimStrategy.TEXT_ONLY_REPLACEMENT,
        budget=budget,
    )
    turns = [
        InterlocutorContextTurn(
            turn_id=f"t-{i}",
            role="user" if i % 2 == 0 else "assistant",
            text=f"Fact {i}: code K-{i}.",
            audio_duration_s=12.0,  # 300 audio tokens
        )
        for i in range(6)
    ]

    result = manager.prepare_context(session_id="s-text", history=turns)
    assert result.within_budget is True
    assert result.trimmed is True
    assert result.turns_evicted == 0
    assert result.turns_retained == 6
    assert result.turns_downgraded_to_text >= 1
    assert result.retained_turns[-1].has_audio is True
    assert result.retained_turns[-2].has_audio is True
    assert result.retained_turns[0].has_audio is False
    assert result.retained_turns[0].replaced_audio_with_text is True
    assert "Fact 0: code K-0." in result.rendered_text()


def test_text_only_replacement_evicts_only_after_all_audio_downgraded() -> None:
    budget = InterlocutorContextBudget(
        max_context_tokens=300,
        reserve_tokens=50,
        keep_recent_audio_turns=1,
    )
    manager = InterlocutorContextManager(
        strategy=ContextTrimStrategy.TEXT_ONLY_REPLACEMENT,
        budget=budget,
    )
    turns = [
        InterlocutorContextTurn(
            turn_id=f"t-{i}",
            text=f"Long transcript {i} " + ("word " * 25),
            audio_duration_s=10.0,
        )
        for i in range(6)
    ]
    result = manager.prepare_context(session_id="s-text-evict", history=turns)
    assert result.within_budget is True
    assert result.turns_evicted > 0
    assert all(not t.has_audio for t in result.retained_turns)


# =============================================================================
# 3. Summary Refresh (Direct CS-15 SQLiteSessionStore Integration)
# =============================================================================


def test_summary_refresh_uses_sqlite_store_deterministically(store: SQLiteSessionStore) -> None:
    sid = "cs25-sqlite-summary"
    store.ensure_session(sid)
    base = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)
    turns: list[InterlocutorContextTurn] = []
    for idx in range(16):
        text = (
            f"Port 9002 and host epyc-node-3 established at turn {idx}."
            if idx == 0
            else f"Routine turn {idx} checking audio stream chunk {idx}."
        )
        role = "user" if idx % 2 == 0 else "assistant"
        store.append_conversation_turn(
            sid,
            role,
            text,
            turn_id=f"turn-{idx:02d}",
            metadata={"audio_duration_s": 40.0},
            created_at=base + timedelta(seconds=idx),
        )
        turns.append(
            InterlocutorContextTurn(
                turn_id=f"turn-{idx:02d}",
                role=role,
                text=text,
                audio_duration_s=40.0,  # 1000 audio tokens each -> 16,000+ total
            )
        )

    budget = InterlocutorContextBudget(
        max_context_tokens=DEFAULT_INTERLOCUTOR_CONTEXT_BUDGET_TOKENS,
        reserve_tokens=DEFAULT_INTERLOCUTOR_RESERVE_TOKENS,
        summary_max_chars=2400,
        keep_recent_turns=4,
    )
    manager = InterlocutorContextManager(
        strategy=ContextTrimStrategy.SUMMARY_REFRESH,
        budget=budget,
        store=store,
    )

    res1 = manager.prepare_context(session_id=sid, history=turns)
    res2 = manager.prepare_context(session_id=sid, history=turns)

    assert isinstance(res1, ContextTrimResult)
    assert res1.within_budget is True
    assert res1.summary_source == "sqlite_store"
    assert res1.summary_text
    assert len(res1.summary_text) <= 2400
    assert "Port 9002" in res1.summary_text
    assert res1.turns_retained == 4
    assert [t.turn_id for t in res1.retained_turns] == [
        "turn-12",
        "turn-13",
        "turn-14",
        "turn-15",
    ]
    assert res1.total_tokens_after <= budget.available_input_tokens
    assert res1.reclaimed_tokens > 10_000

    # Strict determinism across repeated refreshes
    assert res2.summary_text == res1.summary_text
    assert res2.summary_through_message_id == res1.summary_through_message_id
    assert res2.total_tokens_after == res1.total_tokens_after

    persisted = store.get_conversation_summary(sid)
    assert persisted is not None
    assert persisted.summary == res1.summary_text
    assert persisted.through_message_id == res1.summary_through_message_id

    # Payload formatting for VoiceTurn.conversation_context
    payload = res1.to_context_payload(budget=budget)
    assert payload[0]["modality"] == "summary"
    assert payload[0]["turn_id"] == "summary"
    assert len(payload) == 5


def test_summary_refresh_respects_fencing_token_and_handles_empty_store(
    store: SQLiteSessionStore,
) -> None:
    sid = "cs25-fenced"
    store.ensure_session(sid)
    for i in range(6):
        store.append_conversation_turn(sid, "user", f"Turn {i} fact F-{i}", turn_id=f"t-{i}")

    manager = InterlocutorContextManager(
        strategy=ContextTrimStrategy.SUMMARY_REFRESH,
        budget=InterlocutorContextBudget(keep_recent_turns=2),
        store=store,
    )
    lease = store.leases.try_acquire(sid, ttl_s=60.0)
    assert lease is not None
    try:
        with pytest.raises(Exception):
            manager.prepare_context(session_id=sid, fencing_token=lease.fencing_token + 99)
        res = manager.prepare_context(session_id=sid, fencing_token=lease.fencing_token)
        assert res.summary_source == "sqlite_store"
        assert res.turns_retained == 2
        assert "F-0" in res.summary_text
    finally:
        store.leases.release(lease)

    empty_sid = "cs25-empty-session"
    store.ensure_session(empty_sid)
    empty_res = manager.prepare_context(session_id=empty_sid)
    assert empty_res.summary_source == "sqlite_store"
    assert empty_res.summary_text == ""
    assert empty_res.turns_retained == 0
    assert empty_res.within_budget is True

    # Stateless fallback when store=None
    stateless = InterlocutorContextManager(strategy=ContextTrimStrategy.SUMMARY_REFRESH)
    turns = [InterlocutorContextTurn(turn_id=f"m-{i}", text=f"Item {i}") for i in range(8)]
    res_mem = stateless.prepare_context(session_id="no-store", history=turns)
    assert res_mem.summary_source == "in_memory"
    assert "Item 0" in res_mem.summary_text
    assert res_mem.turns_retained == 4


def test_summary_refresh_shrinks_recent_tail_under_tight_budget(
    store: SQLiteSessionStore,
) -> None:
    sid = "cs25-tight"
    store.ensure_session(sid)
    turns: list[InterlocutorContextTurn] = []
    for i in range(10):
        txt = f"Turn {i}: " + ("detail " * 25)
        store.append_conversation_turn(sid, "user", txt, turn_id=f"t-{i}")
        turns.append(
            InterlocutorContextTurn(turn_id=f"t-{i}", text=txt, audio_duration_s=20.0)
        )

    # Moderate tight budget (400 available): downgrades recent audio to text-only first
    moderate = InterlocutorContextBudget(
        max_context_tokens=500,
        reserve_tokens=100,
        summary_max_chars=300,
        keep_recent_turns=4,
    )
    mgr_moderate = InterlocutorContextManager(
        strategy=ContextTrimStrategy.SUMMARY_REFRESH,
        budget=moderate,
        store=store,
    )
    res_mod = mgr_moderate.prepare_context(session_id=sid, history=turns)
    assert res_mod.within_budget is True
    assert res_mod.turns_downgraded_to_text > 0
    assert res_mod.turns_retained == 4

    # Very tight budget (200 available): shrinks keep_recent_turns below 4
    tight = InterlocutorContextBudget(
        max_context_tokens=300,
        reserve_tokens=100,
        summary_max_chars=240,
        keep_recent_turns=4,
    )
    manager = InterlocutorContextManager(
        strategy=ContextTrimStrategy.SUMMARY_REFRESH,
        budget=tight,
        store=store,
    )
    res = manager.prepare_context(session_id=sid, history=turns)
    assert res.within_budget is True
    assert res.total_tokens_after <= tight.available_input_tokens
    assert res.turns_retained < 4


def test_sync_session_turns_is_idempotent(store: SQLiteSessionStore) -> None:
    mgr = InterlocutorContextManager(store=store)
    turns = [InterlocutorContextTurn(turn_id=f"id-{i}", text=f"hello {i}") for i in range(4)]
    assert mgr.sync_session_turns(store, "cs25-idemp", turns) == 4
    assert mgr.sync_session_turns(store, "cs25-idemp", turns) == 0
    assert len(store.get_conversation_turns("cs25-idemp")) == 4


# =============================================================================
# 4. VoiceController Opt-In Integration
# =============================================================================


def test_voice_controller_opt_in_context_manager(store: SQLiteSessionStore) -> None:
    interlocutor = _CapturingInterlocutor(healthy=True)
    cascade = _DummyCascade()
    queue = _FakeAudioQueue()

    # Baseline controller without context_manager leaves conversation_context untouched
    ctrl_plain = VoiceController(
        cascade, queue, interlocutor, interlocutor_languages=frozenset({"en"})
    )
    raw_ctx = ({"turn_id": "h0", "role": "user", "text": "hi", "audio_duration_s": 5.0},)
    plain_turn = VoiceTurn("t-plain", "s-plain", b"wav", language="en", conversation_context=raw_ctx)
    list(ctrl_plain.respond(plain_turn))
    assert interlocutor.seen_turns[-1].conversation_context == raw_ctx
    assert ctrl_plain.telemetry()["context_manager_configured"] is False
    assert ctrl_plain.last_context_trim is None

    # Controller with opt-in context_manager trims oversized 16k+ conversation_context
    ctx_mgr = InterlocutorContextManager(
        strategy=ContextTrimStrategy.SUMMARY_REFRESH,
        budget=InterlocutorContextBudget(),
        store=store,
        seed_store_if_empty=True,
    )
    ctrl_managed = VoiceController(
        cascade,
        queue,
        interlocutor,
        interlocutor_languages=frozenset({"en"}),
        context_manager=ctx_mgr,
    )
    long_ctx = tuple(
        {
            "turn_id": f"ctx-{i:02d}",
            "role": "user" if i % 2 == 0 else "assistant",
            "text": f"Turn {i} pin={9000 + i}.",
            "audio_duration_s": 30.0,  # 750 audio tok each -> 26 * 750 = 19,500 tok > 16k
        }
        for i in range(26)
    )
    managed_turn = VoiceTurn(
        "t-managed",
        "s-managed",
        b"\x00" * 32_000,
        language="en",
        transcript="What pin did we pick in turn 0?",
        conversation_context=long_ctx,
    )

    events = list(ctrl_managed.respond(managed_turn))
    assert [e.kind for e in events] == ["text_delta", "end"]
    dispatched_turn = interlocutor.seen_turns[-1]
    assert dispatched_turn.turn_id == "t-managed"
    assert dispatched_turn.conversation_context[0]["modality"] == "summary"
    assert len(dispatched_turn.conversation_context) == 5  # 1 summary + 4 recent turns
    assert "pin=9000" in dispatched_turn.conversation_context[0]["text"]

    tel = ctrl_managed.telemetry()
    assert tel["context_manager_configured"] is True
    assert tel["context_trim_count"] == 1
    assert tel["context_tokens_reclaimed"] > 10_000
    assert ctrl_managed.last_context_trim is not None
    assert ctrl_managed.last_context_trim.within_budget is True
    assert ctrl_managed.last_context_trim.summary_source == "sqlite_store"

    # prepare_turn_context helper inspects trim without dispatching
    preview_turn, preview_trim = ctrl_managed.prepare_turn_context(
        managed_turn, strategy=ContextTrimStrategy.TEXT_ONLY_REPLACEMENT
    )
    assert preview_trim is not None
    assert preview_trim.strategy is ContextTrimStrategy.TEXT_ONLY_REPLACEMENT
    assert preview_trim.turns_evicted == 0
    assert len(preview_turn.conversation_context) == 26

    # Unsupported language rejects before context trimming
    rejected = VoiceTurn("t-rej", "s-managed", b"x", language="ja", conversation_context=long_ctx)
    rej_events = list(ctrl_managed.respond(rejected))
    assert rej_events[0].kind == "error"
    assert ctrl_managed.telemetry()["context_trim_count"] == 1


# =============================================================================
# 5. Offline Multi-Turn Referent-Retention Evaluator (16k+ Comparison)
# =============================================================================


def test_offline_referent_retention_harness_compares_all_three_strategies(
    store: SQLiteSessionStore,
) -> None:
    report = run_referent_retention_harness(store)
    assert set(report.keys()) == {
        "full_audio_history",
        "text_only_replacement",
        "summary_refresh",
    }

    full = report["full_audio_history"]
    text_only = report["text_only_replacement"]
    summary = report["summary_refresh"]

    # Every strategy stays strictly within the 16k window (14,336 available input tokens/script).
    for metrics in report.values():
        assert metrics["all_within_budget"] is True
        assert metrics["total_tokens_before"] > 2 * DEFAULT_INTERLOCUTOR_CONTEXT_BUDGET_TOKENS
        assert metrics["total_tokens_after"] <= 2 * (
            DEFAULT_INTERLOCUTOR_CONTEXT_BUDGET_TOKENS - DEFAULT_INTERLOCUTOR_RESERVE_TOKENS
        )

    # full_audio_history evicts oldest turns and loses early referents.
    assert full["turns_evicted"] > 0
    assert full["early_referent_accuracy"] == 0.0

    # text_only_replacement reclaims audio tokens to retain all turns & planted referents.
    assert text_only["turns_downgraded_to_text"] > 0
    assert text_only["turns_evicted"] == 0
    assert text_only["turns_retained"] > full["turns_retained"]
    assert text_only["referent_accuracy"] > full["referent_accuracy"]
    assert text_only["referent_accuracy"] == 1.0

    # summary_refresh integrates with CS-15 sqlite_store, uses the lowest token budget,
    # and beats full_audio_history on early referent recall.
    assert summary["total_tokens_after"] < text_only["total_tokens_after"]
    assert summary["total_tokens_after"] < full["total_tokens_after"]
    assert summary["early_referent_accuracy"] > full["early_referent_accuracy"]
    assert summary["referent_accuracy"] > full["referent_accuracy"]
    for detail in summary["script_details"]:
        assert detail["summary_source"] == "sqlite_store"
