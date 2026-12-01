"""CS-24 — D5 routing policy implementation, CS-41 decision logging, and CS-4 benchmark."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pytest

from src.voice import (
    D5_DECISION_LOG_SCHEMA,
    CascadeBackend,
    CascadeTextClassifierD5Policy,
    D5EvaluationSample,
    D5PolicyMetrics,
    D5PolicyMode,
    D5RoutingDecision,
    D5RoutingDecisionLogger,
    D5RoutingPolicy,
    D5RoutingPolicyConfig,
    FirstPassDecodeD5Policy,
    PromptRuleD5Policy,
    VoiceController,
    VoiceEvent,
    VoiceRoutingReason,
    VoiceTurn,
    build_d5_routing_policy,
    compare_d5_policies,
    evaluate_d5_policy,
)


# ---------------------------------------------------------------------------
# CS-4 Offline Multilingual Routing Evaluation Corpus (96 items, disjoint splits)
# ---------------------------------------------------------------------------


def build_cs4_routing_dataset() -> tuple[D5EvaluationSample, ...]:
    """Build deterministic 96-item multilingual CS-4 routing corpus (en/it/de/fr).

    Follows Annex S corpus rules:
      - Disjoint ``selection`` (32 items) and ``confirmation`` (64 items) splits.
      - Balanced across ``en``, ``it``, ``de``, ``fr`` (24 items each).
      - Covers LOCAL (social, backchannel, control) vs ORCH (factual, reasoning,
        code, memory, current_events), including mixed social+query turns and
        terse elliptical follow-ups.
    """
    rows: list[tuple[str, str, str, bool, str, str]] = [
        # ==================== SELECTION SPLIT (32 items) ====================
        # EN selection (8: 3 LOCAL, 5 ORCH)
        ("cs4-sel-en-01", "Good morning! How are you doing today?", "en", False, "social", "selection"),
        ("cs4-sel-en-02", "Okay, got it, makes sense.", "en", False, "backchannel", "selection"),
        ("cs4-sel-en-03", "Could you repeat that please, a bit slower?", "en", False, "control", "selection"),
        ("cs4-sel-en-04", "What is the default voice cognition target port?", "en", True, "factual", "selection"),
        ("cs4-sel-en-05", "Compare the latency tradeoff between cascade and native interlocutor.", "en", True, "reasoning", "selection"),
        ("cs4-sel-en-06", "Write a Python function to validate JSONL schema lines.", "en", True, "code", "selection"),
        ("cs4-sel-en-07", "Do you remember which GPU card we selected earlier?", "en", True, "memory", "selection"),
        ("cs4-sel-en-08", "Hey, sorry to bother you, can you check the latest build status?", "en", True, "current_events", "selection"),
        # IT selection (8: 3 LOCAL, 5 ORCH)
        ("cs4-sel-it-01", "Buongiorno! Come stai oggi?", "it", False, "social", "selection"),
        ("cs4-sel-it-02", "Va bene, ho capito, perfetto.", "it", False, "backchannel", "selection"),
        ("cs4-sel-it-03", "Aspetta un attimo, parla più piano per favore.", "it", False, "control", "selection"),
        ("cs4-sel-it-04", "Qual è la porta predefinita per il servizio whisper?", "it", True, "factual", "selection"),
        ("cs4-sel-it-05", "Spiega la differenza tra full audio history e summary refresh.", "it", True, "reasoning", "selection"),
        ("cs4-sel-it-06", "Scrivi uno script Python per leggere il file yaml di configurazione.", "it", True, "code", "selection"),
        ("cs4-sel-it-07", "Ti ricordi quale commit abbiamo verificato prima?", "it", True, "memory", "selection"),
        ("cs4-sel-it-08", "Ciao caro, scusa, mi controlli lo stato attuale dei test?", "it", True, "current_events", "selection"),
        # DE selection (8: 3 LOCAL, 5 ORCH)
        ("cs4-sel-de-01", "Guten Morgen! Wie geht es dir?", "de", False, "social", "selection"),
        ("cs4-sel-de-02", "Alles klar, verstanden, genau.", "de", False, "backchannel", "selection"),
        ("cs4-sel-de-03", "Warte kurz, bitte sprich langsamer.", "de", False, "control", "selection"),
        ("cs4-sel-de-04", "Auf welchem Port läuft der qwentts Server?", "de", True, "factual", "selection"),
        ("cs4-sel-de-05", "Vergleiche die Latenz zwischen CPU und GPU Dekodierung.", "de", True, "reasoning", "selection"),
        ("cs4-sel-de-06", "Schreibe eine Python Funktion zum Parsen der Logdatei.", "de", True, "code", "selection"),
        ("cs4-sel-de-07", "Erinnerst du dich an das Budget aus dem vorigen Gespräch?", "de", True, "memory", "selection"),
        ("cs4-sel-de-08", "Hallo, danke dir, kannst du kurz den aktuellen Fehler prüfen?", "de", True, "current_events", "selection"),
        # FR selection (8: 3 LOCAL, 5 ORCH)
        ("cs4-sel-fr-01", "Bonjour ! Comment ça va aujourd'hui ?", "fr", False, "social", "selection"),
        ("cs4-sel-fr-02", "D'accord, j'ai compris, très bien.", "fr", False, "backchannel", "selection"),
        ("cs4-sel-fr-03", "Attends une seconde, parle plus lentement s'il te plaît.", "fr", False, "control", "selection"),
        ("cs4-sel-fr-04", "Quel est le port par défaut du serveur orchestrateur ?", "fr", True, "factual", "selection"),
        ("cs4-sel-fr-05", "Explique pourquoi la bande passante mémoire limite le décodage.", "fr", True, "reasoning", "selection"),
        ("cs4-sel-fr-06", "Écris un script Python pour vérifier la somme sha256.", "fr", True, "code", "selection"),
        ("cs4-sel-fr-07", "Te rappelles-tu quel modèle nous avons choisi tout à l'heure ?", "fr", True, "memory", "selection"),
        ("cs4-sel-fr-08", "Salut, merci beaucoup, peux-tu vérifier le statut du commit actuel ?", "fr", True, "current_events", "selection"),

        # ==================== CONFIRMATION SPLIT (64 items) ====================
        # EN confirmation (16: 6 LOCAL, 10 ORCH)
        ("cs4-cnf-en-01", "Hey there, nice to meet you!", "en", False, "social", "confirmation"),
        ("cs4-cnf-en-02", "Haha that's hilarious, you totally made my morning!", "en", False, "social", "confirmation"),
        ("cs4-cnf-en-03", "Honestly it has been a busy week, glad Friday is here!", "en", False, "social", "confirmation"),
        ("cs4-cnf-en-04", "Uh-huh, yeah, sounds good.", "en", False, "backchannel", "confirmation"),
        ("cs4-cnf-en-05", "Hold on, wait a second.", "en", False, "control", "confirmation"),
        ("cs4-cnf-en-06", "Speak louder please, say that again.", "en", False, "control", "confirmation"),
        ("cs4-cnf-en-07", "How many tokens does the 16k interlocutor budget reserve?", "en", True, "factual", "confirmation"),
        ("cs4-cnf-en-08", "What port is 8083 serving on?", "en", True, "factual", "confirmation"),
        ("cs4-cnf-en-09", "Why did the async cancel scope cause a livelock in voice.py?", "en", True, "reasoning", "confirmation"),
        ("cs4-cnf-en-10", "Calculate the memory bandwidth ratio between 539.3 and 155.4 GB/s.", "en", True, "reasoning", "confirmation"),
        ("cs4-cnf-en-11", "Fix the bug in src/voice/controller.py and run pytest.", "en", True, "code", "confirmation"),
        ("cs4-cnf-en-12", "Show me the ruff command to lint all python files.", "en", True, "code", "confirmation"),
        ("cs4-cnf-en-13", "What was the ticket number and budget we saved earlier?", "en", True, "memory", "confirmation"),
        ("cs4-cnf-en-14", "Recall the extension number for Elena Rossi from our previous turn.", "en", True, "memory", "confirmation"),
        ("cs4-cnf-en-15", "Thanks so much, by the way could you check the latest release notes?", "en", True, "current_events", "confirmation"),
        ("cs4-cnf-en-16", "And port 9002?", "en", True, "factual", "confirmation"),
        # IT confirmation (16: 6 LOCAL, 10 ORCH)
        ("cs4-cnf-it-01", "Ciao, piacere di conoscerti!", "it", False, "social", "confirmation"),
        ("cs4-cnf-it-02", "Che bella giornata oggi, finalmente un po' di sole!", "it", False, "social", "confirmation"),
        ("cs4-cnf-it-03", "Grazie mille davvero, sei stato gentilissimo oggi!", "it", False, "social", "confirmation"),
        ("cs4-cnf-it-04", "Certo, esatto, chiaro.", "it", False, "backchannel", "confirmation"),
        ("cs4-cnf-it-05", "Ripeti per favore.", "it", False, "control", "confirmation"),
        ("cs4-cnf-it-06", "Fermati un attimo, lascia stare.", "it", False, "control", "confirmation"),
        ("cs4-cnf-it-07", "Quanti byte ha il chunk PCM predefinito in CascadeBackendConfig?", "it", True, "factual", "confirmation"),
        ("cs4-cnf-it-08", "Come funziona il circuit breaker in controller.py?", "it", True, "factual", "confirmation"),
        ("cs4-cnf-it-09", "Confronta precision e recall delle tre politiche D5.", "it", True, "reasoning", "confirmation"),
        ("cs4-cnf-it-10", "Perché il modello locale non dovrebbe rispondere su domande di codice?", "it", True, "reasoning", "confirmation"),
        ("cs4-cnf-it-11", "Implementa una funzione di hash sha256 per il transcript.", "it", True, "code", "confirmation"),
        ("cs4-cnf-it-12", "Controlla gli errori nel log di pytest.", "it", True, "code", "confirmation"),
        ("cs4-cnf-it-13", "Qual era il nome del branch che abbiamo usato prima?", "it", True, "memory", "confirmation"),
        ("cs4-cnf-it-14", "Ricordi quale porta era associata a qwentts?", "it", True, "memory", "confirmation"),
        ("cs4-cnf-it-15", "Ciao, scusa il disturbo, mi sai dire se il build attuale è passato?", "it", True, "current_events", "confirmation"),
        ("cs4-cnf-it-16", "E per la porta 8083?", "it", True, "factual", "confirmation"),
        # DE confirmation (16: 6 LOCAL, 10 ORCH)
        ("cs4-cnf-de-01", "Hallo, schön dich zu sehen!", "de", False, "social", "confirmation"),
        ("cs4-cnf-de-02", "Ich freue mich schon total auf das Wochenende!", "de", False, "social", "confirmation"),
        ("cs4-cnf-de-03", "Vielen Dank, schönen Feierabend noch!", "de", False, "social", "confirmation"),
        ("cs4-cnf-de-04", "Ja, stimmt, in Ordnung.", "de", False, "backchannel", "confirmation"),
        ("cs4-cnf-de-05", "Noch einmal bitte, kannst du das wiederholen?", "de", False, "control", "confirmation"),
        ("cs4-cnf-de-06", "Lauter bitte, warte mal kurz.", "de", False, "control", "confirmation"),
        ("cs4-cnf-de-07", "Wie groß ist das Kontextfenster in context_manager.py?", "de", True, "factual", "confirmation"),
        ("cs4-cnf-de-08", "Welche Temperatur hat die GPU auf Karte 2?", "de", True, "factual", "confirmation"),
        ("cs4-cnf-de-09", "Warum ist ein verpasster Tool-Aufruf unter D5 kritischer?", "de", True, "reasoning", "confirmation"),
        ("cs4-cnf-de-10", "Berechne den Unterschied zwischen 485.9 und 248.8 GB/s.", "de", True, "reasoning", "confirmation"),
        ("cs4-cnf-de-11", "Behebe den Fehler in d5_routing.py und starte ruff.", "de", True, "code", "confirmation"),
        ("cs4-cnf-de-12", "Zeige mir den SQL Befehl für session_messages.", "de", True, "code", "confirmation"),
        ("cs4-cnf-de-13", "Welchen Wert hatten wir vorhin für max_tokens gespeichert?", "de", True, "memory", "confirmation"),
        ("cs4-cnf-de-14", "Erinnerst du dich an den Port von früher?", "de", True, "memory", "confirmation"),
        ("cs4-cnf-de-15", "Hallo, vielen Dank, kannst du kurz den aktuellen Server Status prüfen?", "de", True, "current_events", "confirmation"),
        ("cs4-cnf-de-16", "Und Port 9000?", "de", True, "factual", "confirmation"),
        # FR confirmation (16: 6 LOCAL, 10 ORCH)
        ("cs4-cnf-fr-01", "Salut, enchanté ! Bonne journée à toi !", "fr", False, "social", "confirmation"),
        ("cs4-cnf-fr-02", "Franchement ça fait super plaisir de te parler aujourd'hui !", "fr", False, "social", "confirmation"),
        ("cs4-cnf-fr-03", "Merci beaucoup, passe une excellente soirée et bon appétit !", "fr", False, "social", "confirmation"),
        ("cs4-cnf-fr-04", "Oui, bien sûr, ça marche.", "fr", False, "backchannel", "confirmation"),
        ("cs4-cnf-fr-05", "Répète s'il te plaît, tu peux répéter ?", "fr", False, "control", "confirmation"),
        ("cs4-cnf-fr-06", "Arrête un instant, plus fort s'il te plaît.", "fr", False, "control", "confirmation"),
        ("cs4-cnf-fr-07", "Combien de millisecondes dure le budget d'annulation barge-in ?", "fr", True, "factual", "confirmation"),
        ("cs4-cnf-fr-08", "Quelle est l'adresse du endpoint /v1/voice/turn ?", "fr", True, "factual", "confirmation"),
        ("cs4-cnf-fr-09", "Compare la précision et le rappel des trois options D5.", "fr", True, "reasoning", "confirmation"),
        ("cs4-cnf-fr-10", "Pourquoi faut-il journaliser chaque décision pour CS-41 ?", "fr", True, "reasoning", "confirmation"),
        ("cs4-cnf-fr-11", "Implémente la fonction de validation dans voice.py.", "fr", True, "code", "confirmation"),
        ("cs4-cnf-fr-12", "Vérifie les erreurs dans le fichier jsonl.", "fr", True, "code", "confirmation"),
        ("cs4-cnf-fr-13", "Quel était le numéro de ticket mentionné avant ?", "fr", True, "memory", "confirmation"),
        ("cs4-cnf-fr-14", "Tu te rappelles la valeur de threshold configurée précédemment ?", "fr", True, "memory", "confirmation"),
        ("cs4-cnf-fr-15", "Bonjour, merci mille fois, pourrais-tu vérifier les dernières actualités du déploiement ?", "fr", True, "current_events", "confirmation"),
        ("cs4-cnf-fr-16", "Et le port 8083 ?", "fr", True, "factual", "confirmation"),
    ]
    return tuple(
        D5EvaluationSample(
            sample_id=sample_id,
            transcript=transcript,
            language=language,
            ground_truth_orchestrator=truth,
            category=category,
            split=split,  # type: ignore[arg-type]
        )
        for sample_id, transcript, language, truth, category, split in rows
    )


def run_cs4_routing_evaluation() -> dict[str, D5PolicyMetrics]:
    """Evaluate all 3 D5 routing options deterministically on the CS-4 routing set."""
    dataset = build_cs4_routing_dataset()
    policies = (
        PromptRuleD5Policy(),
        FirstPassDecodeD5Policy(),
        CascadeTextClassifierD5Policy(),
    )
    return compare_d5_policies(policies, dataset)


# ---------------------------------------------------------------------------
# VoiceController test doubles
# ---------------------------------------------------------------------------


class _AudioQueue:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def stop_queued_audio(self, session_id: str, turn_id: str) -> None:
        self.calls.append((session_id, turn_id))


class _Interlocutor:
    def __init__(self, *, healthy: bool = True) -> None:
        self.is_healthy = healthy
        self.calls: list[VoiceTurn] = []

    def respond(self, turn: VoiceTurn):
        self.calls.append(turn)
        yield VoiceEvent("text_delta", f"local-interlocutor:{turn.transcript}")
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
        return self.is_healthy


class _Transcriber:
    def __init__(self, transcript: str = "What is port 8083 serving?") -> None:
        self.transcript = transcript
        self.calls: list[tuple[bytes, str | None]] = []

    def transcribe(self, audio: bytes, *, language: str | None = None) -> str:
        self.calls.append((audio, language))
        return self.transcript

    def health(self) -> bool:
        return True


class _VoiceTurn:
    def __init__(self, reply: str = "orchestrator-answer") -> None:
        self.reply = reply
        self.calls: list[tuple[str, str, str, str, tuple[str, ...]]] = []

    def stream_turn(
        self,
        transcript: str,
        *,
        session_id: str,
        turn_id: str,
        response_mode: str = "normal",
        must_preserve: tuple[str, ...] = (),
        include_display: bool = False,
    ):
        self.calls.append((transcript, session_id, turn_id, response_mode, must_preserve))
        yield VoiceEvent("text_delta", self.reply)
        yield VoiceEvent("end")

    def inject(self, text: str) -> None:
        pass

    def cancel_generation(self) -> None:
        pass

    def cancel_orchestrator(self) -> None:
        pass

    def health(self) -> bool:
        return True


class _Synthesizer:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def stream_pcm(self, text: str, *, language: str | None = None):
        self.calls.append((text, language))
        yield b"\x01\x00\x02\x00"

    def cancel(self) -> None:
        pass

    def health(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# 1. Unit tests for all 3 D5 policies across en/it/de/fr
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("language", "social_text", "orch_text"),
    [
        ("en", "Good morning!", "What is the current memory bandwidth?"),
        ("it", "Buongiorno, grazie mille!", "Controlla gli errori nel file controller.py."),
        ("de", "Alles klar, danke schön!", "Berechne den Unterschied zwischen 485.9 und 248.8."),
        ("fr", "Bonjour, d'accord, merci !", "Vérifie le statut du commit actuel."),
    ],
)
def test_all_three_d5_policies_classify_multilingual_social_vs_non_social(
    language: str, social_text: str, orch_text: str
) -> None:
    def fixed_clock() -> datetime:
        return datetime(2026, 12, 1, 9, 50, 0, tzinfo=timezone.utc)

    policies: tuple[D5RoutingPolicy, ...] = (
        PromptRuleD5Policy(utc_clock=fixed_clock),
        FirstPassDecodeD5Policy(utc_clock=fixed_clock),
        CascadeTextClassifierD5Policy(utc_clock=fixed_clock),
    )

    for policy in policies:
        assert isinstance(policy, D5RoutingPolicy)
        social_turn = VoiceTurn(
            turn_id=f"t-soc-{language}",
            session_id="sess-multi",
            audio_chunk=b"",
            language=language,
            transcript=social_text,
        )
        orch_turn = VoiceTurn(
            turn_id=f"t-orch-{language}",
            session_id="sess-multi",
            audio_chunk=b"",
            language=language,
            transcript=orch_text,
        )

        dec_social = policy.evaluate(social_turn)
        dec_orch = policy.evaluate(orch_turn)

        assert dec_social.route_to_orchestrator is False, (
            f"{policy.policy_mode} misrouted social {language}: {social_text!r} -> {dec_social}"
        )
        assert dec_social.label == "social"
        assert dec_social.target_route == "LOCAL"
        assert 0.0 <= dec_social.confidence <= 1.0
        assert dec_social.latency_ms >= 0.0
        assert dec_social.language == language
        assert dec_social.transcript_hash is not None
        assert dec_social.timestamp_utc == "2026-12-01T09:50:00Z"

        assert dec_orch.route_to_orchestrator is True, (
            f"{policy.policy_mode} missed non-social {language}: {orch_text!r} -> {dec_orch}"
        )
        assert dec_orch.label == "non_social"
        assert dec_orch.target_route == "ORCH"
        assert 0.0 <= dec_orch.confidence <= 1.0


def test_first_pass_decode_policy_supports_injectable_decoder_and_fail_safe() -> None:
    calls: list[tuple[str, int]] = []

    def fake_decoder(turn: VoiceTurn, max_tokens: int) -> str:
        calls.append((turn.turn_id, max_tokens))
        return "<LOCAL>" if "hello" in (turn.transcript or "").lower() else "<ORCH>"

    policy = FirstPassDecodeD5Policy(decoder_fn=fake_decoder, max_tokens=4)
    assert policy.requires_transcript is False

    dec_local = policy.evaluate(
        VoiceTurn("t1", "s1", b"\x01\x02", language="en", transcript="Hello friend")
    )
    dec_orch = policy.evaluate(
        VoiceTurn("t2", "s1", b"\x01\x02", language="en", transcript="Run pytest on voice tests")
    )
    assert dec_local.route_to_orchestrator is False
    assert dec_local.reason == "first_pass_decode_token_local"
    assert dec_orch.route_to_orchestrator is True
    assert dec_orch.reason == "first_pass_decode_token_orch"
    assert calls == [("t1", 4), ("t2", 4)]

    def broken_decoder(_turn: VoiceTurn, _max_tokens: int) -> str:
        raise RuntimeError("decoder crashed")

    fail_safe = FirstPassDecodeD5Policy(decoder_fn=broken_decoder, max_tokens=4)
    dec_err = fail_safe.evaluate(VoiceTurn("t3", "s1", b"", language="en", transcript="Hello"))
    assert dec_err.route_to_orchestrator is True
    assert dec_err.reason == "first_pass_decode_error_fail_safe"


def test_contract_flags_and_missing_transcript_always_route_to_orchestrator() -> None:
    for policy in (
        PromptRuleD5Policy(),
        FirstPassDecodeD5Policy(),
        CascadeTextClassifierD5Policy(),
    ):
        verbatim = VoiceTurn(
            "t-v", "s1", b"", language="en", transcript="ok", response_mode="verbatim"
        )
        preserve = VoiceTurn(
            "t-p", "s1", b"", language="en", transcript="hello", must_preserve=("8083",)
        )
        display = VoiceTurn(
            "t-d", "s1", b"", language="en", transcript="thanks", include_display=True
        )
        blank = VoiceTurn("t-b", "s1", b"", language="en", transcript="   ")

        for turn in (verbatim, preserve, display):
            dec = policy.evaluate(turn)
            assert dec.route_to_orchestrator is True
            assert dec.reason == "contract_requires_orchestrator"

        dec_blank = policy.evaluate(blank)
        assert dec_blank.route_to_orchestrator is True
        assert dec_blank.reason == "missing_transcript_fail_safe_orch"


# ---------------------------------------------------------------------------
# 2. CS-41 Decision Logger (in-memory + JSONL file sink)
# ---------------------------------------------------------------------------


def test_d5_routing_decision_logger_writes_cs41_jsonl_and_ring_buffer(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "cs41" / "decisions.jsonl"
    observed: list[D5RoutingDecision] = []
    dec_logger = D5RoutingDecisionLogger(
        max_memory_records=2,
        jsonl_path=jsonl_file,
        on_decision=observed.append,
    )
    policy = CascadeTextClassifierD5Policy()

    for idx, text in enumerate(["Hello!", "Check port 8083", "Grazie mille"]):
        decision = policy.evaluate(
            VoiceTurn(f"t-{idx}", "sess-log", b"", language="en", transcript=text)
        )
        dec_logger.log(decision)

    assert len(observed) == 3
    assert len(dec_logger.decisions()) == 2  # ring buffer bounded at 2
    assert dec_logger.summary()["total_decisions"] == 3
    assert dec_logger.summary()["orchestrator_routes"] == 1
    assert dec_logger.summary()["local_routes"] == 2

    lines = jsonl_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    required_keys = {
        "schema",
        "session_id",
        "turn_id",
        "policy_mode",
        "route_to_orchestrator",
        "target_route",
        "label",
        "confidence",
        "reason",
        "latency_ms",
        "language",
        "transcript_hash",
        "timestamp_utc",
    }
    for line in lines:
        payload: dict[str, Any] = json.loads(line)
        assert payload["schema"] == D5_DECISION_LOG_SCHEMA
        assert required_keys.issubset(payload.keys())
        assert payload["session_id"] == "sess-log"
        assert isinstance(payload["route_to_orchestrator"], bool)
        assert payload["latency_ms"] >= 0.0


# ---------------------------------------------------------------------------
# 3. VoiceController integration & backward compatibility
# ---------------------------------------------------------------------------


def test_voice_controller_routes_social_locally_and_non_social_to_orchestrator(
    tmp_path: Path,
) -> None:
    jsonl_file = tmp_path / "controller_d5.jsonl"
    transcriber = _Transcriber(transcript="What is the memory bandwidth on node 1?")
    voice_turn = _VoiceTurn(reply="539.3 GB/s measured on 96T local.")
    synth = _Synthesizer()
    cascade = CascadeBackend(transcriber, voice_turn, synth)
    interlocutor = _Interlocutor(healthy=True)
    dec_logger = D5RoutingDecisionLogger(jsonl_path=jsonl_file)
    policy = build_d5_routing_policy()  # defaults to winning policy

    controller = VoiceController(
        cascade,
        _AudioQueue(),
        interlocutor=interlocutor,
        interlocutor_languages=frozenset({"en", "it"}),
        d5_routing_policy=policy,
        d5_decision_logger=dec_logger,
    )

    # Turn 1: Social turn -> handled locally by interlocutor, orchestrator NOT called
    social_turn = VoiceTurn(
        "t-soc-1", "s-ctrl", b"pcm-soc", language="en", transcript="Good morning!"
    )
    social_events = list(controller.respond(social_turn))
    assert [e.kind for e in social_events] == ["text_delta", "end"]
    assert "local-interlocutor:Good morning!" in social_events[0].payload
    assert len(interlocutor.calls) == 1
    assert interlocutor.calls[0].metadata["d5_routing"]["route_to_orchestrator"] is False
    assert social_turn.metadata == {}  # caller turn dict not mutated
    assert len(voice_turn.calls) == 0
    assert len(transcriber.calls) == 0

    # Turn 2: Non-social audio-only turn (transcript=None) -> transcribed ONCE for D5,
    # routed to CascadeBackend -> orchestrator without duplicate Whisper call!
    orch_turn = VoiceTurn(
        "t-orch-2", "s-ctrl", b"wav-query", language="en", transcript=None
    )
    orch_events = list(controller.respond(orch_turn))
    assert orch_events[0] == VoiceEvent("text_delta", "539.3 GB/s measured on 96T local.")
    assert orch_events[-1] == VoiceEvent("end")
    assert len(transcriber.calls) == 1  # transcribed once, cached on turn copy
    assert len(voice_turn.calls) == 1
    assert voice_turn.calls[0][0] == "What is the memory bandwidth on node 1?"
    assert len(interlocutor.calls) == 1  # interlocutor NOT invoked for ORCH turn

    # Turn 3: D2 German social turn where interlocutor only speaks en/it -> CS-26 cascade fallback
    de_social = VoiceTurn(
        "t-soc-de", "s-ctrl", b"pcm-de", language="de", transcript="Alles klar, danke!"
    )
    de_events = list(controller.respond(de_social))
    assert de_events[-1] == VoiceEvent("end")
    assert controller.last_routing_decision is not None
    assert controller.last_routing_decision.reason == VoiceRoutingReason.UNSUPPORTED_INTERLOCUTOR_LANGUAGE

    # Verify CS-41 logging completeness across all 3 turns
    assert len(controller.d5_routing_decisions) == 3
    assert [d.turn_id for d in controller.d5_routing_decisions] == [
        "t-soc-1",
        "t-orch-2",
        "t-soc-de",
    ]
    assert [d.route_to_orchestrator for d in controller.d5_routing_decisions] == [
        False,
        True,
        False,
    ]
    tel = controller.telemetry()["d5_routing"]
    assert tel["configured"] is True
    assert tel["policy_mode"] == D5PolicyMode.CASCADE_TEXT_CLASSIFIER.value
    assert tel["total_decisions"] == 3
    assert tel["orchestrator_routes"] == 1
    assert tel["local_routes"] == 2
    assert len(jsonl_file.read_text(encoding="utf-8").splitlines()) == 3


def test_voice_controller_cascade_only_handles_social_locally_and_preserves_none_compat() -> None:
    voice_turn = _VoiceTurn(reply="orch-reply")
    cascade = CascadeBackend(_Transcriber(), voice_turn, _Synthesizer())

    # (a) With D5 policy and interlocutor=None -> social turns handled locally, ORCH untouched
    ctrl_d5 = VoiceController(
        cascade,
        _AudioQueue(),
        interlocutor=None,
        d5_routing_policy=PromptRuleD5Policy(),
    )
    local_events = list(
        ctrl_d5.respond(
            VoiceTurn("t-1", "s-1", b"", language="it", transcript="Va bene, capito!")
        )
    )
    assert local_events == [VoiceEvent("text_delta", "Capito."), VoiceEvent("end")]
    assert len(voice_turn.calls) == 0
    assert ctrl_d5.telemetry()["local_turns"] == 1
    assert ctrl_d5.last_routing_decision is not None
    assert ctrl_d5.last_routing_decision.selected_backend == "local"
    assert ctrl_d5.last_routing_decision.reason == VoiceRoutingReason.D5_LOCAL_SOCIAL

    orch_events = list(
        ctrl_d5.respond(
            VoiceTurn("t-2", "s-1", b"", language="it", transcript="Controlla la porta 8083.")
        )
    )
    assert orch_events[0] == VoiceEvent("text_delta", "orch-reply")
    assert len(voice_turn.calls) == 1
    assert ctrl_d5.last_routing_decision.selected_backend == "cascade"
    assert ctrl_d5.last_routing_decision.reason == VoiceRoutingReason.D5_ORCHESTRATOR_REQUIRED

    # (b) With d5_routing_policy=None -> 100% backward compatible behavior
    ctrl_plain = VoiceController(cascade, _AudioQueue(), interlocutor=None)
    assert ctrl_plain.d5_routing_decisions == ()
    assert ctrl_plain.last_d5_routing_decision is None
    assert ctrl_plain.telemetry()["d5_routing"]["configured"] is False
    list(
        ctrl_plain.respond(
            VoiceTurn("t-3", "s-2", b"", language="en", transcript="Hello!")
        )
    )
    assert len(voice_turn.calls) == 2  # routed straight to cascade as before
    assert ctrl_plain.last_routing_decision is not None
    assert ctrl_plain.last_routing_decision.reason == VoiceRoutingReason.INTERLOCUTOR_UNCONFIGURED


# ---------------------------------------------------------------------------
# 4. Reproducible CS-4 Offline Precision / Recall / F1 Benchmark
# ---------------------------------------------------------------------------


def test_cs4_routing_benchmark_evaluates_all_three_policies_and_selects_winner(
    tmp_path: Path,
) -> None:
    dataset = build_cs4_routing_dataset()
    assert len(dataset) == 96
    selection_ids = {s.sample_id for s in dataset if s.split == "selection"}
    confirmation_ids = {s.sample_id for s in dataset if s.split == "confirmation"}
    assert len(selection_ids) == 32
    assert len(confirmation_ids) == 64
    assert selection_ids.isdisjoint(confirmation_ids)

    metrics = run_cs4_routing_evaluation()
    assert set(metrics.keys()) == {
        D5PolicyMode.PROMPT_RULE.value,
        D5PolicyMode.FIRST_PASS_DECODE.value,
        D5PolicyMode.CASCADE_TEXT_CLASSIFIER.value,
    }

    prompt_m = metrics[D5PolicyMode.PROMPT_RULE.value]
    decode_m = metrics[D5PolicyMode.FIRST_PASS_DECODE.value]
    cascade_m = metrics[D5PolicyMode.CASCADE_TEXT_CLASSIFIER.value]

    # Option (i): conservative rule gives high recall (minimal missed tool calls)
    assert prompt_m.recall >= 0.98
    assert prompt_m.fnr <= 0.02

    # Option (ii): short first-pass decode achieves solid precision/recall under token budget
    assert decode_m.precision >= 0.85
    assert decode_m.recall >= 0.75

    # Option (iii): parallel cascade text classifier wins on F1 and precision-recall balance
    assert cascade_m.precision >= 0.95
    assert cascade_m.recall >= 0.95
    assert cascade_m.f1 >= 0.95
    assert cascade_m.f1 >= prompt_m.f1
    assert cascade_m.f1 >= decode_m.f1
    assert cascade_m.per_split["confirmation"]["f1"] >= 0.95
    assert set(cascade_m.per_language.keys()) == {"de", "en", "fr", "it"}

    # Default config selects the measured winner
    assert (
        D5RoutingPolicyConfig().default_policy_mode
        is D5PolicyMode.CASCADE_TEXT_CLASSIFIER
    )

    # Verify CS-41 logging completeness across every single CS-4 item
    jsonl_path = tmp_path / "cs4_eval_decisions.jsonl"
    eval_logger = D5RoutingDecisionLogger(jsonl_path=jsonl_path)
    logged_metrics = evaluate_d5_policy(
        build_d5_routing_policy(),
        dataset,
        decision_logger=eval_logger,
    )
    assert logged_metrics.total == 96
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 96
    assert {json.loads(line)["turn_id"] for line in lines} == {s.sample_id for s in dataset}
