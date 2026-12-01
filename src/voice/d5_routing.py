"""D5 voice routing policies, CS-41 decision logging, and offline CS-4 evaluator (CS-24).

Implements the three candidate D5 routing policies for deciding whether an
incoming voice turn can be answered locally by the interlocutor (social,
backchannel, interaction-control) or must be routed to the orchestrator:

  (i)   ``PromptRuleD5Policy`` — conservative prompt-level rule: call the
        orchestrator for any non-social turn.
  (ii)  ``FirstPassDecodeD5Policy`` — bounded short first-pass classification
        decode (with injectable decoder callback and deterministic bounded
        token-logit fallback).
  (iii) ``CascadeTextClassifierD5Policy`` — calibrated multilingual parallel
        text classifier over the full cascade transcript.

Every routing decision is recorded via ``D5RoutingDecisionLogger`` using schema
``epyc.voice.d5_routing_decision.v1`` so CS-41 can audit precision/recall before
reassessing model-decided LOCAL answers.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Literal, Protocol, runtime_checkable

from src.voice.contracts import VoiceTurn
from src.voice.language import normalize_language_tag, primary_language_tag


D5_DECISION_LOG_SCHEMA = "epyc.voice.d5_routing_decision.v1"
DEFAULT_D5_CLASSIFIER_THRESHOLD = 0.45
DEFAULT_D5_FIRST_PASS_MAX_TOKENS = 4
DEFAULT_D5_FIRST_PASS_MAX_PREFIX_TOKENS = 6
DEFAULT_D5_FIRST_PASS_MAX_LATENCY_MS = 25.0
DEFAULT_D5_LOG_RING_CAPACITY = 1024


class D5PolicyMode(str, Enum):
    """Supported D5 routing policy options from CS-24."""

    PROMPT_RULE = "prompt_rule"
    FIRST_PASS_DECODE = "first_pass_decode"
    CASCADE_TEXT_CLASSIFIER = "cascade_text_classifier"


@dataclass(frozen=True)
class D5RoutingDecision:
    """Typed D5 per-turn routing decision emitted by any ``D5RoutingPolicy``."""

    policy_mode: str
    route_to_orchestrator: bool
    label: Literal["non_social", "social"]
    confidence: float
    latency_ms: float
    reason: str
    language: str | None
    transcript_hash: str | None
    session_id: str
    turn_id: str
    timestamp_utc: str
    category: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.policy_mode, str) or not self.policy_mode.strip():
            raise ValueError("policy_mode must be a non-empty string")
        if not isinstance(self.route_to_orchestrator, bool):
            raise TypeError("route_to_orchestrator must be a bool")
        if self.label not in {"non_social", "social"}:
            raise ValueError("label must be 'non_social' or 'social'")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(self.confidence)
            or not (0.0 <= float(self.confidence) <= 1.0)
        ):
            raise ValueError("confidence must be a finite float in [0.0, 1.0]")
        if (
            isinstance(self.latency_ms, bool)
            or not isinstance(self.latency_ms, (int, float))
            or not math.isfinite(self.latency_ms)
            or float(self.latency_ms) < 0.0
        ):
            raise ValueError("latency_ms must be a finite float >= 0.0")

    @property
    def target_route(self) -> Literal["ORCH", "LOCAL"]:
        return "ORCH" if self.route_to_orchestrator else "LOCAL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_mode": self.policy_mode,
            "route_to_orchestrator": self.route_to_orchestrator,
            "target_route": self.target_route,
            "label": self.label,
            "confidence": round(float(self.confidence), 6),
            "latency_ms": round(float(self.latency_ms), 6),
            "reason": self.reason,
            "language": self.language,
            "transcript_hash": self.transcript_hash,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "timestamp_utc": self.timestamp_utc,
            "category": self.category,
        }

    def to_jsonl_record(self) -> dict[str, Any]:
        return {
            "schema": D5_DECISION_LOG_SCHEMA,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "policy_mode": self.policy_mode,
            "route_to_orchestrator": self.route_to_orchestrator,
            "target_route": self.target_route,
            "label": self.label,
            "confidence": round(float(self.confidence), 6),
            "reason": self.reason,
            "latency_ms": round(float(self.latency_ms), 6),
            "language": self.language,
            "transcript_hash": self.transcript_hash,
            "timestamp_utc": self.timestamp_utc,
            "category": self.category,
        }


@runtime_checkable
class D5RoutingPolicy(Protocol):
    """Protocol implemented by all CS-24 D5 routing policy strategies."""

    @property
    def policy_mode(self) -> str: ...

    @property
    def requires_transcript(self) -> bool: ...

    def evaluate(self, turn: VoiceTurn) -> D5RoutingDecision: ...


class D5RoutingDecisionLogger:
    """Thread-safe CS-41 decision logger with ring buffer and optional JSONL sink."""

    def __init__(
        self,
        *,
        max_memory_records: int = DEFAULT_D5_LOG_RING_CAPACITY,
        jsonl_path: Path | str | None = None,
        on_decision: Callable[[D5RoutingDecision], None] | None = None,
    ) -> None:
        if isinstance(max_memory_records, bool) or not isinstance(max_memory_records, int) or max_memory_records < 1:
            raise ValueError("max_memory_records must be an integer >= 1")
        self._lock = threading.Lock()
        self._decisions: deque[D5RoutingDecision] = deque(maxlen=max_memory_records)
        self._records: deque[dict[str, Any]] = deque(maxlen=max_memory_records)
        self._jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self._on_decision = on_decision
        self._total_decisions = 0
        self._orchestrator_routes = 0
        self._local_routes = 0
        self._policy_mode_counts: dict[str, int] = {}
        self._reason_counts: dict[str, int] = {}

    @property
    def jsonl_path(self) -> Path | None:
        return self._jsonl_path

    def log(self, decision: D5RoutingDecision) -> dict[str, Any]:
        if not isinstance(decision, D5RoutingDecision):
            raise TypeError("decision must be a D5RoutingDecision")
        record = decision.to_jsonl_record()
        line = json.dumps(record, ensure_ascii=False, sort_keys=False)
        with self._lock:
            self._decisions.append(decision)
            self._records.append(record)
            self._total_decisions += 1
            if decision.route_to_orchestrator:
                self._orchestrator_routes += 1
            else:
                self._local_routes += 1
            self._policy_mode_counts[decision.policy_mode] = (
                self._policy_mode_counts.get(decision.policy_mode, 0) + 1
            )
            self._reason_counts[decision.reason] = (
                self._reason_counts.get(decision.reason, 0) + 1
            )
            if self._jsonl_path is not None:
                self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with self._jsonl_path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
                    handle.flush()
            callback = self._on_decision

        if callback is not None:
            callback(decision)
        return record

    def decisions(self) -> tuple[D5RoutingDecision, ...]:
        with self._lock:
            return tuple(self._decisions)

    def records(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(self._records)

    def last_decision(self) -> D5RoutingDecision | None:
        with self._lock:
            return self._decisions[-1] if self._decisions else None

    def summary(self) -> dict[str, Any]:
        with self._lock:
            last = self._decisions[-1] if self._decisions else None
            return {
                "schema": D5_DECISION_LOG_SCHEMA,
                "total_decisions": self._total_decisions,
                "orchestrator_routes": self._orchestrator_routes,
                "local_routes": self._local_routes,
                "policy_mode_counts": dict(self._policy_mode_counts),
                "reason_counts": dict(self._reason_counts),
                "jsonl_path": str(self._jsonl_path) if self._jsonl_path is not None else None,
                "last_decision": last.to_dict() if last is not None else None,
            }


def _default_utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _format_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().casefold().split())


def _hash_transcript(transcript: str | None) -> str | None:
    if transcript is None:
        return None
    normalized = _normalize_text(transcript)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _resolve_turn_language(language: str | None) -> str | None:
    if language is None:
        return None
    try:
        return primary_language_tag(normalize_language_tag(language))
    except (TypeError, ValueError):
        return language.strip().casefold() or None


def _build_decision(
    *,
    turn: VoiceTurn,
    policy_mode: str,
    route_to_orchestrator: bool,
    confidence: float,
    reason: str,
    start_ns: int,
    utc_clock: Callable[[], datetime],
    category: str | None = None,
) -> D5RoutingDecision:
    elapsed_ms = max(0.0, (time.perf_counter_ns() - start_ns) / 1_000_000.0)
    clipped_conf = min(1.0, max(0.0, float(confidence)))
    return D5RoutingDecision(
        policy_mode=policy_mode,
        route_to_orchestrator=route_to_orchestrator,
        label="non_social" if route_to_orchestrator else "social",
        confidence=clipped_conf,
        latency_ms=elapsed_ms,
        reason=reason,
        language=_resolve_turn_language(turn.language),
        transcript_hash=_hash_transcript(turn.transcript),
        session_id=turn.session_id,
        turn_id=turn.turn_id,
        timestamp_utc=_format_utc(utc_clock()),
        category=category,
    )


def _contract_requires_orchestrator(turn: VoiceTurn) -> bool:
    return (
        turn.response_mode == "verbatim"
        or bool(turn.must_preserve)
        or turn.include_display
    )


# ---------------------------------------------------------------------------
# Multilingual linguistic & structural cues (en / it / de / fr)
# ---------------------------------------------------------------------------

_PUNCT_EDGE_RE = re.compile(r"^[\s.,!?;:\"'`()\[\]{}…-]+|[\s.,!?;:\"'`()\[\]{}…-]+$")
_WORD_RE = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*", re.UNICODE)

# Option (i) explicit pure-social / pure-backchannel / pure-control templates.
# Intentionally conservative: only bounded, unambiguous social/control utterances
# route locally; anything else falls through to ORCH.
_PURE_GREETING_OR_FAREWELL_SET = frozenset({
    # English
    "hi", "hello", "hey", "hey there", "hi there", "hello there", "good morning",
    "good afternoon", "good evening", "good night", "how are you",
    "how are you doing", "how is it going", "how's it going", "nice to meet you",
    "bye", "goodbye", "see you", "see you soon", "see you later", "take care",
    "thanks", "thank you", "thank you very much", "thanks a lot", "much appreciated",
    "you're welcome", "you are welcome", "no problem", "sorry", "my apologies",
    "excuse me", "pardon", "cheers",
    # Italian
    "ciao", "salve", "buongiorno", "buon pomeriggio", "buonasera", "buonanotte",
    "come stai", "come va", "tutto bene", "piacere", "a presto", "arrivederci",
    "ci sentiamo", "grazie", "grazie mille", "molto gentile", "prego",
    "di niente", "figurati", "scusa", "scusami", "mi dispiace",
    # German
    "hallo", "hi hallo", "guten morgen", "guten tag", "guten abend", "gute nacht",
    "wie geht es dir", "wie geht's", "wie gehts", "alles gut", "tschüss", "tschau",
    "auf wiedersehen", "bis bald", "bis später", "danke", "vielen dank",
    "danke schön", "dankeschön", "bitte schön", "gern geschehen", "kein problem",
    "entschuldigung", "tut mir leid",
    # French
    "bonjour", "salut", "coucou", "bonsoir", "bonne nuit", "comment vas-tu",
    "comment allez-vous", "ça va", "ca va", "comment ça va", "enchanté",
    "au revoir", "à bientôt", "a bientot", "à plus tard", "merci",
    "merci beaucoup", "de rien", "je t'en prie", "pas de souci", "pardon",
    "désolé", "desole", "excuse-moi",
})

_PURE_BACKCHANNEL_SET = frozenset({
    # English
    "ok", "okay", "uh-huh", "uh huh", "mm-hmm", "mm hmm", "mhm", "yeah", "yes",
    "yep", "yup", "right", "got it", "understood", "makes sense", "sounds good",
    "alright", "all right", "i see", "cool", "great", "perfect", "fine", "sure",
    # Italian
    "va bene", "ok va bene", "capito", "ho capito", "certo", "esatto", "giusto",
    "perfetto", "bene", "ottimo", "d'accordo", "daccordo", "chiaro", "sì", "si",
    # German
    "alles klar", "verstanden", "ich verstehe", "genau", "stimmt", "richtig",
    "gut", "super", "prima", "einverstanden", "ja", "jawohl", "in ordnung",
    # French
    "d'accord", "daccord", "compris", "j'ai compris", "bien sûr", "entendu",
    "parfait", "très bien", "tres bien", "oui", "ouais", "ça marche", "ca marche",
    "c'est clair",
})

_PURE_CONTROL_SET = frozenset({
    # English
    "repeat", "repeat that", "repeat that please", "say that again",
    "can you repeat that", "could you repeat that", "slow down",
    "speak slower", "speak louder", "wait", "wait a second", "hold on",
    "one moment", "pause", "stop", "never mind", "nevermind",
    # Italian
    "ripeti", "ripeti per favore", "puoi ripetere", "più piano", "piu piano",
    "parla più piano", "parla più forte", "aspetta", "aspetta un attimo",
    "un momento", "ferma", "fermati", "lascia stare",
    # German
    "nochmal", "noch einmal", "bitte wiederholen", "kannst du das wiederholen",
    "langsamer", "langsamer bitte", "sprich langsamer", "lauter bitte",
    "warte", "warte kurz", "einen moment", "stopp", "halt", "schon gut",
    # French
    "répète", "repete", "répète s'il te plaît", "tu peux répéter",
    "plus lentement", "parle plus lentement", "plus fort s'il te plaît",
    "attends", "attends une seconde", "un instant", "arrête", "arrete",
    "laisse tomber",
})

_CONVERSATIONAL_GREETING_OPENERS = frozenset({
    "hi", "hello", "hey", "ciao", "salve", "buongiorno", "buonasera",
    "hallo", "guten", "bonjour", "salut", "coucou", "bonsoir",
    "thanks", "thank", "grazie", "danke", "merci",
    "ok", "okay", "va", "alles", "d'accord", "yes", "yeah", "sì", "ja", "oui",
    "sorry", "scusa", "entschuldigung", "pardon", "désolé",
})

_SOCIAL_FILLER_WORDS = frozenset({
    "hi", "hello", "hey", "there", "morning", "afternoon", "evening", "night",
    "bye", "goodbye", "later", "soon", "care", "thanks", "thank", "you",
    "appreciate", "appreciated", "welcome", "sorry", "excuse", "pardon",
    "okay", "ok", "yeah", "yep", "yup", "sure", "cool", "great", "nice",
    "awesome", "lovely", "wonderful", "glad", "happy", "weekend", "friday",
    "monday", "day", "today", "haha", "hehe", "lol", "hilarious", "funny",
    "cheers", "friend", "buddy", "dear", "pleasure",
    "ciao", "salve", "buongiorno", "buonasera", "buonanotte", "pomeriggio",
    "grazie", "mille", "prego", "gentile", "gentilissimo", "scusa", "scusami",
    "giornata", "serata", "sole", "settimana", "piacere", "caro", "cara",
    "arrivederci", "presto", "perfetto", "ottimo", "bravo", "brava",
    "hallo", "morgen", "tag", "abend", "nacht", "tschüss", "tschau",
    "wiedersehen", "danke", "dankeschön", "vielen", "bitte", "gerne",
    "wochenende", "feierabend", "freue", "schönes", "schön", "super", "prima",
    "tolle", "toll", "nett", "lieb", "entschuldigung", "klar",
    "bonjour", "salut", "coucou", "bonsoir", "nuit", "merci", "beaucoup",
    "revoir", "bientôt", "soirée", "journée", "plaisir", "génial", "genial",
    "sympa", "bon", "appétit", "week-end", "weekend", "parfait", "super",
    "content", "désolé", "pardon",
})

_SOCIAL_GREETING_QUESTIONS = (
    re.compile(
        r"^(?:(?:hey|hi|hello|good morning|good afternoon|good evening|ciao|salve|buongiorno|buonasera|"
        r"hallo|guten morgen|guten tag|guten abend|bonjour|salut|bonsoir)[!,.\s]+)*"
        r"(?:how are you(?: doing)?|how(?:'s| is) it going|how was your (?:day|weekend)|"
        r"come stai|come va|tutto bene|wie geht(?:'s|s| es dir| es ihnen)|alles gut|"
        r"comment (?:vas-tu|allez-vous|ça va)|ça va)"
        r"(?:\s+(?:today|oggi|heute|aujourd'hui))?\s*\??$"
    ),
)

_CONTROL_PHRASE_RE = re.compile(
    r"\b(?:repeat(?:\s+that)?|say\s+(?:that|it)\s+again|slow\s+down|speak\s+(?:slower|louder)|"
    r"hold\s+on|wait\s+a\s+(?:sec|second|moment)|never\s*mind|"
    r"ripeti|puoi\s+ripetere|pi[uù]\s+(?:piano|forte)|aspetta\s+un\s+(?:attimo|secondo)|fermati|"
    r"wiederholen|nochmal|noch\s+einmal|langsamer|lauter|warte\s+(?:kurz|mal)|einen\s+moment|stopp|"
    r"r[ée]p[èe]te|r[ée]p[ée]ter|plus\s+(?:lentement|fort)|attends(?:\s+une\s+seconde)?|un\s+instant|arr[êe]te)\b"
)

_TECH_TOKEN_RE = re.compile(
    r"(?:`[^`]+`|\b\d+(?:\.\d+)*\b|:\d{2,5}\b|/[A-Za-z0-9_.-]+|"
    r"\b[A-Za-z0-9_-]+\.(?:py|json|yaml|yml|md|sh|ts|js|cpp|h|gguf|onnx|log|jsonl|wav)\b|"
    r"\b(?:[a-z]+_[a-z0-9_]+|[A-Z]{2,}[A-Z0-9_-]*)\b|--[a-z0-9-]+)"
)

_SUBSTANTIVE_WORDS = frozenset({
    # English
    "what", "why", "how", "when", "where", "which", "who", "whose", "whom",
    "explain", "compare", "calculate", "compute", "count", "sum", "check",
    "verify", "inspect", "debug", "fix", "write", "refactor", "implement",
    "search", "find", "lookup", "look", "read", "list", "show", "tell",
    "summarize", "recall", "remember", "forgot", "earlier", "previous",
    "status", "latest", "recent", "current", "news", "weather", "price",
    "release", "version", "commit", "branch", "error", "bug", "failure",
    "failed", "test", "pytest", "ruff", "port", "latency", "memory", "ram",
    "cpu", "gpu", "mi210", "vram", "bandwidth", "kernel", "server", "api",
    "route", "endpoint", "database", "sqlite", "sql", "script", "function",
    "class", "file", "config", "model", "quant", "gguf", "token", "tokens",
    "budget", "temperature", "watt", "power", "benchmark", "score", "metric",
    "precision", "recall", "deploy", "build", "compile", "run", "execute",
    "analyze", "difference", "tradeoff", "between", "should", "need",
    "schedule", "ticket", "deadline", "report", "log", "logs", "stdout",
    # Italian (exclude ambiguous "che"/"stato" except when unambiguous query/status)
    "cosa", "perché", "perche", "come", "quando", "dove", "quale",
    "quali", "chi", "quanto", "quanti", "spiega", "confronta", "calcola",
    "controlla", "verifica", "ispeziona", "correggi", "scrivi", "implementa",
    "cerca", "trova", "leggi", "elenca", "mostra", "dimmi", "riassumi",
    "ricorda", "ricordi", "prima", "precedente", "ultimo", "ultima",
    "recente", "attuale", "notizie", "meteo", "prezzo", "versione", "errore",
    "fallito", "porta", "latenza", "memoria", "server", "modello", "scheda",
    "file", "funzione", "codice", "comando", "temperatura", "differenza",
    "percorso", "numero", "porte", "log",
    # German
    "was", "warum", "wieso", "weshalb", "wie", "wann", "wo", "welche",
    "welcher", "welches", "wer", "wieviel", "erkläre", "erklare", "vergleiche",
    "berechne", "prüfe", "prufe", "überprüfe", "kontrolliere", "untersuche",
    "behebe", "schreibe", "implementiere", "suche", "finde", "lies", "zeige",
    "sag", "fasse", "erinnere", "erinnerst", "vorhin", "früher", "status",
    "aktuell", "aktuelle", "neuesten", "nachrichten", "wetter", "preis",
    "fehler", "port", "latenz", "speicher", "datei", "funktion", "skript",
    "befehl", "temperatur", "unterschied", "zwischen", "wert",
    # French
    "quoi", "pourquoi", "comment", "quand", "où", "ou", "quel", "quelle",
    "quels", "quelles", "qui", "combien", "explique", "compare", "calcule",
    "vérifie", "verifie", "contrôle", "inspecte", "corrige", "écris", "ecris",
    "implémente", "cherche", "trouve", "lis", "affiche", "montre", "dis-moi",
    "résume", "rappelle", "rappelles", "précédent", "avant", "état", "etat",
    "dernier", "dernière", "récent", "actuel", "actualités", "météo", "prix",
    "erreur", "latence", "mémoire", "memoire", "fichier", "fonction", "script",
    "commande", "température", "différence", "entre", "valeur", "numéro",
})

_POLITE_REQUEST_RE = re.compile(
    r"\b(?:"
    r"(?:could|can|would)\s+you\s+(?!repeat|say\s+(?:that|it)\s+again|slow\s+down|speak\s+(?:slower|louder)|hold\s+on|wait)|"
    r"please\s+(?:check|tell|explain|find|run|show|list|summarize|verify|calculate|compare)|"
    r"mi\s+(?:controlli|dici|spieghi|trovi|verifichi)|puoi\s+(?!ripetere)|potresti\s+(?!ripetere)|"
    r"kannst\s+du\s+(?!das\s+wiederholen)|k[öo]nntest\s+du|sag\s+mir|bitte\s+(?:pr[üu]fe|erkl[äa]re|zeig|berechne)|"
    r"peux-tu\s+(?!r[ée]p[ée]ter)|pourrais-tu|tu\s+peux\s+(?!r[ée]p[ée]ter)|dis-moi)\b"
)


def _strip_leading_social_clauses(normalized: str) -> str:
    """Split on punctuation and drop purely social leading clauses."""
    parts = [p.strip() for p in re.split(r"[.!?,;]+", normalized) if p.strip()]
    kept: list[str] = []
    for idx, part in enumerate(parts):
        cleaned = _PUNCT_EDGE_RE.sub("", part).strip()
        if not cleaned:
            continue
        if cleaned in _PURE_GREETING_OR_FAREWELL_SET or cleaned in _PURE_BACKCHANNEL_SET:
            continue
        words = _WORD_RE.findall(cleaned)
        if idx == 0 and words and all(w in _SOCIAL_FILLER_WORDS for w in words):
            continue
        kept.append(cleaned)
    return " ".join(kept)


class PromptRuleD5Policy:
    """Option (i): prompt-level policy — call orchestrator for any non-social turn."""

    def __init__(
        self,
        *,
        utc_clock: Callable[[], datetime] = _default_utc_now,
    ) -> None:
        self._utc_clock = utc_clock

    @property
    def policy_mode(self) -> str:
        return D5PolicyMode.PROMPT_RULE.value

    @property
    def requires_transcript(self) -> bool:
        return True

    def evaluate(self, turn: VoiceTurn) -> D5RoutingDecision:
        start_ns = time.perf_counter_ns()
        if _contract_requires_orchestrator(turn):
            return _build_decision(
                turn=turn,
                policy_mode=self.policy_mode,
                route_to_orchestrator=True,
                confidence=1.0,
                reason="contract_requires_orchestrator",
                start_ns=start_ns,
                utc_clock=self._utc_clock,
                category="contract",
            )
        if turn.transcript is None or not turn.transcript.strip():
            return _build_decision(
                turn=turn,
                policy_mode=self.policy_mode,
                route_to_orchestrator=True,
                confidence=0.85,
                reason="missing_transcript_fail_safe_orch",
                start_ns=start_ns,
                utc_clock=self._utc_clock,
                category="fallback",
            )

        normalized = _normalize_text(turn.transcript)
        stripped = _PUNCT_EDGE_RE.sub("", normalized).strip()

        if any(rx.match(normalized) for rx in _SOCIAL_GREETING_QUESTIONS):
            return _build_decision(
                turn=turn,
                policy_mode=self.policy_mode,
                route_to_orchestrator=False,
                confidence=0.96,
                reason="prompt_rule_pure_social_greeting",
                start_ns=start_ns,
                utc_clock=self._utc_clock,
                category="social",
            )

        if stripped in _PURE_CONTROL_SET:
            return _build_decision(
                turn=turn,
                policy_mode=self.policy_mode,
                route_to_orchestrator=False,
                confidence=0.97,
                reason="prompt_rule_pure_interaction_control",
                start_ns=start_ns,
                utc_clock=self._utc_clock,
                category="control",
            )

        if stripped in _PURE_BACKCHANNEL_SET:
            return _build_decision(
                turn=turn,
                policy_mode=self.policy_mode,
                route_to_orchestrator=False,
                confidence=0.97,
                reason="prompt_rule_pure_backchannel",
                start_ns=start_ns,
                utc_clock=self._utc_clock,
                category="backchannel",
            )

        if stripped in _PURE_GREETING_OR_FAREWELL_SET:
            return _build_decision(
                turn=turn,
                policy_mode=self.policy_mode,
                route_to_orchestrator=False,
                confidence=0.98,
                reason="prompt_rule_pure_social",
                start_ns=start_ns,
                utc_clock=self._utc_clock,
                category="social",
            )

        # Compound pure-social/backchannel/control chains (e.g. "ok, got it, thanks!")
        clauses = [
            _PUNCT_EDGE_RE.sub("", p).strip()
            for p in re.split(r"[.!?,;]+", normalized)
            if _PUNCT_EDGE_RE.sub("", p).strip()
        ]
        if clauses and all(
            c in _PURE_GREETING_OR_FAREWELL_SET
            or c in _PURE_BACKCHANNEL_SET
            or c in _PURE_CONTROL_SET
            for c in clauses
        ):
            category = (
                "control"
                if any(c in _PURE_CONTROL_SET for c in clauses)
                else "backchannel"
                if all(c in _PURE_BACKCHANNEL_SET for c in clauses)
                else "social"
            )
            return _build_decision(
                turn=turn,
                policy_mode=self.policy_mode,
                route_to_orchestrator=False,
                confidence=0.93,
                reason=f"prompt_rule_compound_{category}",
                start_ns=start_ns,
                utc_clock=self._utc_clock,
                category=category,
            )

        return _build_decision(
            turn=turn,
            policy_mode=self.policy_mode,
            route_to_orchestrator=True,
            confidence=0.90,
            reason="prompt_rule_non_social_turn",
            start_ns=start_ns,
            utc_clock=self._utc_clock,
            category="non_social",
        )


class FirstPassDecodeD5Policy:
    """Option (ii): short first-pass classification decode (bounded tokens/latency)."""

    def __init__(
        self,
        *,
        decoder_fn: Callable[[VoiceTurn, int], Any] | None = None,
        max_tokens: int = DEFAULT_D5_FIRST_PASS_MAX_TOKENS,
        max_prefix_tokens: int = DEFAULT_D5_FIRST_PASS_MAX_PREFIX_TOKENS,
        max_latency_ms: float = DEFAULT_D5_FIRST_PASS_MAX_LATENCY_MS,
        utc_clock: Callable[[], datetime] = _default_utc_now,
    ) -> None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not (1 <= max_tokens <= 16):
            raise ValueError("max_tokens must be an integer in [1, 16]")
        if isinstance(max_prefix_tokens, bool) or not isinstance(max_prefix_tokens, int) or max_prefix_tokens < 2:
            raise ValueError("max_prefix_tokens must be an integer >= 2")
        if isinstance(max_latency_ms, bool) or not isinstance(max_latency_ms, (int, float)) or max_latency_ms <= 0:
            raise ValueError("max_latency_ms must be > 0")
        self._decoder_fn = decoder_fn
        self._max_tokens = max_tokens
        self._max_prefix_tokens = max_prefix_tokens
        self._max_latency_ms = float(max_latency_ms)
        self._utc_clock = utc_clock

    @property
    def policy_mode(self) -> str:
        return D5PolicyMode.FIRST_PASS_DECODE.value

    @property
    def requires_transcript(self) -> bool:
        # When an external audio-capable decoder_fn is injected, it may decode directly
        # from turn.audio_chunk; the deterministic fallback inspects the transcript prefix.
        return self._decoder_fn is None

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def _parse_external_decoder_output(self, raw: Any) -> tuple[bool, float, str]:
        if isinstance(raw, tuple) and len(raw) >= 2:
            route = bool(raw[0])
            conf = float(raw[1])
            reason = str(raw[2]) if len(raw) >= 3 else "first_pass_external_decoder"
            return route, conf, reason
        if isinstance(raw, dict):
            if "route_to_orchestrator" in raw:
                route = bool(raw["route_to_orchestrator"])
            elif "label" in raw:
                route = str(raw["label"]).strip().upper() in {"ORCH", "TOOL", "NON_SOCIAL"}
            else:
                raise ValueError("decoder dict missing route_to_orchestrator or label")
            conf = float(raw.get("confidence", 0.85))
            reason = str(raw.get("reason", "first_pass_external_decoder"))
            return route, conf, reason
        if isinstance(raw, bool):
            return raw, 0.85, "first_pass_external_decoder"
        if isinstance(raw, str):
            token = raw.strip().upper()
            if any(marker in token for marker in ("<ORCH>", "ORCH", "TOOL", "NON_SOCIAL")):
                return True, 0.88, "first_pass_decode_token_orch"
            if any(marker in token for marker in ("<LOCAL>", "LOCAL", "SOCIAL")):
                return False, 0.88, "first_pass_decode_token_local"
        raise ValueError(f"unsupported first-pass decoder output: {raw!r}")

    def _bounded_prefix_logit_decode(self, turn: VoiceTurn) -> tuple[bool, float, str, str]:
        """Deterministic bounded-prefix token-logit classification pass."""
        assert turn.transcript is not None
        normalized = _normalize_text(turn.transcript)
        all_words = _WORD_RE.findall(normalized)
        prefix_words = all_words[: self._max_prefix_tokens]
        prefix_text = " ".join(prefix_words)

        # Simulate short first-pass autoregressive classification steps (<= max_tokens)
        # scoring [LOCAL, ORCH] logits strictly from the bounded prefix window.
        local_logit = 0.25
        orch_logit = 0.0
        for step in range(min(self._max_tokens, max(1, len(prefix_words)))):
            step_slice = prefix_words[: step + 2]
            for tok in step_slice:
                if tok in _SOCIAL_FILLER_WORDS or tok in _CONVERSATIONAL_GREETING_OPENERS:
                    local_logit += 0.48
                if tok in _SUBSTANTIVE_WORDS:
                    orch_logit += 0.82
            if _CONTROL_PHRASE_RE.search(prefix_text):
                local_logit += 1.4
            if _TECH_TOKEN_RE.search(prefix_text):
                orch_logit += 1.55

        if any(rx.match(normalized) for rx in _SOCIAL_GREETING_QUESTIONS):
            local_logit += 2.2
        elif "?" in normalized and len(all_words) <= self._max_prefix_tokens + 2:
            orch_logit += 1.05
        elif len(all_words) <= 2 and all_words and all_words[0] in _PURE_BACKCHANNEL_SET:
            local_logit += 1.8

        max_logit = max(local_logit, orch_logit)
        exp_local = math.exp(local_logit - max_logit)
        exp_orch = math.exp(orch_logit - max_logit)
        prob_orch = exp_orch / (exp_local + exp_orch)
        route_orch = prob_orch >= 0.50
        conf = prob_orch if route_orch else (1.0 - prob_orch)
        if route_orch:
            return True, conf, "first_pass_decode_orch_logits", "non_social"
        if _CONTROL_PHRASE_RE.search(prefix_text):
            return False, conf, "first_pass_decode_local_control", "control"
        return False, conf, "first_pass_decode_local_social", "social"

    def evaluate(self, turn: VoiceTurn) -> D5RoutingDecision:
        start_ns = time.perf_counter_ns()
        if _contract_requires_orchestrator(turn):
            return _build_decision(
                turn=turn,
                policy_mode=self.policy_mode,
                route_to_orchestrator=True,
                confidence=1.0,
                reason="contract_requires_orchestrator",
                start_ns=start_ns,
                utc_clock=self._utc_clock,
                category="contract",
            )

        if self._decoder_fn is not None:
            try:
                raw = self._decoder_fn(turn, self._max_tokens)
                elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                if elapsed_ms > self._max_latency_ms:
                    return _build_decision(
                        turn=turn,
                        policy_mode=self.policy_mode,
                        route_to_orchestrator=True,
                        confidence=0.6,
                        reason="first_pass_decode_budget_exceeded_fail_safe",
                        start_ns=start_ns,
                        utc_clock=self._utc_clock,
                        category="fallback",
                    )
                route_orch, conf, reason = self._parse_external_decoder_output(raw)
                return _build_decision(
                    turn=turn,
                    policy_mode=self.policy_mode,
                    route_to_orchestrator=route_orch,
                    confidence=conf,
                    reason=reason,
                    start_ns=start_ns,
                    utc_clock=self._utc_clock,
                    category="non_social" if route_orch else "social",
                )
            except Exception:
                return _build_decision(
                    turn=turn,
                    policy_mode=self.policy_mode,
                    route_to_orchestrator=True,
                    confidence=0.6,
                    reason="first_pass_decode_error_fail_safe",
                    start_ns=start_ns,
                    utc_clock=self._utc_clock,
                    category="fallback",
                )

        if turn.transcript is None or not turn.transcript.strip():
            return _build_decision(
                turn=turn,
                policy_mode=self.policy_mode,
                route_to_orchestrator=True,
                confidence=0.80,
                reason="missing_transcript_fail_safe_orch",
                start_ns=start_ns,
                utc_clock=self._utc_clock,
                category="fallback",
            )

        route_orch, conf, reason, category = self._bounded_prefix_logit_decode(turn)
        return _build_decision(
            turn=turn,
            policy_mode=self.policy_mode,
            route_to_orchestrator=route_orch,
            confidence=conf,
            reason=reason,
            start_ns=start_ns,
            utc_clock=self._utc_clock,
            category=category,
        )


class CascadeTextClassifierD5Policy:
    """Option (iii): parallel multilingual text classifier on cascade transcript."""

    def __init__(
        self,
        *,
        threshold: float = DEFAULT_D5_CLASSIFIER_THRESHOLD,
        fail_safe_on_missing: bool = True,
        utc_clock: Callable[[], datetime] = _default_utc_now,
    ) -> None:
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not (0.0 < float(threshold) < 1.0)
        ):
            raise ValueError("threshold must be a finite float in (0.0, 1.0)")
        self._threshold = float(threshold)
        self._fail_safe_on_missing = bool(fail_safe_on_missing)
        self._utc_clock = utc_clock

    @property
    def policy_mode(self) -> str:
        return D5PolicyMode.CASCADE_TEXT_CLASSIFIER.value

    @property
    def requires_transcript(self) -> bool:
        return True

    @property
    def threshold(self) -> float:
        return self._threshold

    def score_transcript(self, transcript: str) -> tuple[float, str, str]:
        """Return ``(prob_orchestrator, reason, category)`` for a full transcript."""
        normalized = _normalize_text(transcript)
        stripped = _PUNCT_EDGE_RE.sub("", normalized).strip()

        if any(rx.match(normalized) for rx in _SOCIAL_GREETING_QUESTIONS):
            return 0.04, "classifier_social_greeting_question", "social"

        if stripped in _PURE_CONTROL_SET:
            return 0.03, "classifier_interaction_control", "control"

        if stripped in _PURE_BACKCHANNEL_SET:
            return 0.03, "classifier_backchannel", "backchannel"

        if stripped in _PURE_GREETING_OR_FAREWELL_SET:
            return 0.02, "classifier_social_salutation", "social"

        # Inspect full utterance plus post-greeting residue so polite openings
        # cannot mask downstream substantive tasks.
        residue = _strip_leading_social_clauses(normalized)
        full_words = _WORD_RE.findall(normalized)
        residue_words = _WORD_RE.findall(residue) if residue else []

        # Base log-odds prior (slightly negative; evidence pushes above threshold)
        logit = -1.15
        substantive_hits = sum(1 for w in full_words if w in _SUBSTANTIVE_WORDS)
        residue_substantive_hits = sum(1 for w in residue_words if w in _SUBSTANTIVE_WORDS)
        social_hits = sum(1 for w in full_words if w in _SOCIAL_FILLER_WORDS)
        tech_hits = len(_TECH_TOKEN_RE.findall(transcript))
        has_question = "?" in normalized
        has_polite_request = bool(_POLITE_REQUEST_RE.search(normalized))
        has_control = bool(_CONTROL_PHRASE_RE.search(normalized)) and substantive_hits == 0 and tech_hits == 0

        if has_control and not has_polite_request and tech_hits == 0:
            logit -= 2.2
        if substantive_hits:
            logit += min(3.6, 1.35 * substantive_hits)
        if residue_substantive_hits:
            logit += min(1.8, 0.75 * residue_substantive_hits)
        if tech_hits:
            logit += min(3.2, 1.65 * tech_hits)
        if has_polite_request:
            logit += 2.35
        if has_question:
            logit += 1.45

        # Social/affective weight only offsets when no substantive/request/tech signal exists.
        if substantive_hits == 0 and tech_hits == 0 and not has_polite_request:
            logit -= min(2.8, 0.72 * social_hits)
            if not has_question and residue_words and all(w in _SOCIAL_FILLER_WORDS for w in residue_words):
                logit -= 1.35
        elif residue and (substantive_hits > 0 or tech_hits > 0 or has_polite_request):
            # Mixed social-opener + substantive turn: ensure social opener does not pull down logit.
            logit += 0.45

        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
        if prob >= self._threshold:
            if has_polite_request and social_hits > 0:
                return prob, "classifier_polite_prefixed_orchestrator_request", "mixed_query"
            if tech_hits > 0 and substantive_hits == 0:
                return prob, "classifier_technical_or_numeric_query", "factual"
            if substantive_hits > 0:
                return prob, "classifier_substantive_intent", "non_social"
            return prob, "classifier_score_above_threshold", "non_social"

        if has_control:
            return prob, "classifier_interaction_control", "control"
        if social_hits > 0:
            return prob, "classifier_social_chitchat", "social"
        return prob, "classifier_score_below_threshold", "social"

    def evaluate(self, turn: VoiceTurn) -> D5RoutingDecision:
        start_ns = time.perf_counter_ns()
        if _contract_requires_orchestrator(turn):
            return _build_decision(
                turn=turn,
                policy_mode=self.policy_mode,
                route_to_orchestrator=True,
                confidence=1.0,
                reason="contract_requires_orchestrator",
                start_ns=start_ns,
                utc_clock=self._utc_clock,
                category="contract",
            )
        if turn.transcript is None or not turn.transcript.strip():
            return _build_decision(
                turn=turn,
                policy_mode=self.policy_mode,
                route_to_orchestrator=self._fail_safe_on_missing,
                confidence=0.85 if self._fail_safe_on_missing else 0.55,
                reason="missing_transcript_fail_safe_orch",
                start_ns=start_ns,
                utc_clock=self._utc_clock,
                category="fallback",
            )

        prob_orch, reason, category = self.score_transcript(turn.transcript)
        route_orch = prob_orch >= self._threshold
        conf = prob_orch if route_orch else (1.0 - prob_orch)
        return _build_decision(
            turn=turn,
            policy_mode=self.policy_mode,
            route_to_orchestrator=route_orch,
            confidence=conf,
            reason=reason,
            start_ns=start_ns,
            utc_clock=self._utc_clock,
            category=category,
        )


@dataclass(frozen=True)
class D5RoutingPolicyConfig:
    """Configuration selecting and parameterizing the D5 routing policy."""

    default_policy_mode: D5PolicyMode = D5PolicyMode.CASCADE_TEXT_CLASSIFIER
    classifier_threshold: float = DEFAULT_D5_CLASSIFIER_THRESHOLD
    first_pass_max_tokens: int = DEFAULT_D5_FIRST_PASS_MAX_TOKENS
    first_pass_max_prefix_tokens: int = DEFAULT_D5_FIRST_PASS_MAX_PREFIX_TOKENS
    first_pass_max_latency_ms: float = DEFAULT_D5_FIRST_PASS_MAX_LATENCY_MS
    transcribe_missing_transcript: bool = True
    fail_safe_route_to_orchestrator: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.default_policy_mode, D5PolicyMode):
            object.__setattr__(
                self,
                "default_policy_mode",
                D5PolicyMode(str(self.default_policy_mode)),
            )

    def build_policy(
        self,
        mode: D5PolicyMode | str | None = None,
        *,
        decoder_fn: Callable[[VoiceTurn, int], Any] | None = None,
        utc_clock: Callable[[], datetime] = _default_utc_now,
    ) -> D5RoutingPolicy:
        selected = self.default_policy_mode if mode is None else D5PolicyMode(str(mode))
        if selected is D5PolicyMode.PROMPT_RULE:
            return PromptRuleD5Policy(utc_clock=utc_clock)
        if selected is D5PolicyMode.FIRST_PASS_DECODE:
            return FirstPassDecodeD5Policy(
                decoder_fn=decoder_fn,
                max_tokens=self.first_pass_max_tokens,
                max_prefix_tokens=self.first_pass_max_prefix_tokens,
                max_latency_ms=self.first_pass_max_latency_ms,
                utc_clock=utc_clock,
            )
        return CascadeTextClassifierD5Policy(
            threshold=self.classifier_threshold,
            fail_safe_on_missing=self.fail_safe_route_to_orchestrator,
            utc_clock=utc_clock,
        )


def build_d5_routing_policy(
    mode: D5PolicyMode | str | None = None,
    *,
    config: D5RoutingPolicyConfig | None = None,
    decoder_fn: Callable[[VoiceTurn, int], Any] | None = None,
    utc_clock: Callable[[], datetime] = _default_utc_now,
) -> D5RoutingPolicy:
    """Construct a D5 routing policy (defaults to CS-24 winning policy)."""
    cfg = config if config is not None else D5RoutingPolicyConfig()
    return cfg.build_policy(mode, decoder_fn=decoder_fn, utc_clock=utc_clock)


def d5_local_response_for_turn(turn: VoiceTurn, decision: D5RoutingDecision) -> str:
    """Deterministic lightweight local reply when no interlocutor backend is attached."""
    lang = _resolve_turn_language(turn.language) or "en"
    if decision.category == "control":
        return {
            "en": "Okay, adjusting now.",
            "it": "Va bene, mi adeguo subito.",
            "de": "Alles klar, ich passe das an.",
            "fr": "D'accord, j'ajuste tout de suite.",
        }.get(lang, "Okay, adjusting now.")
    if decision.category == "backchannel":
        return {
            "en": "Got it.",
            "it": "Capito.",
            "de": "Alles klar.",
            "fr": "Compris.",
        }.get(lang, "Got it.")
    return {
        "en": "Sure, happy to chat.",
        "it": "Certo, con piacere.",
        "de": "Gerne, sehr gern.",
        "fr": "Bien sûr, avec plaisir.",
    }.get(lang, "Sure, happy to chat.")


# ---------------------------------------------------------------------------
# Offline CS-4 evaluation metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class D5EvaluationSample:
    """Single labelled utterance in the CS-4 routing evaluation corpus."""

    sample_id: str
    transcript: str
    language: str
    ground_truth_orchestrator: bool
    category: str
    split: Literal["selection", "confirmation"] = "confirmation"

    def to_voice_turn(self, *, session_id: str = "cs4-eval-session") -> VoiceTurn:
        return VoiceTurn(
            turn_id=self.sample_id,
            session_id=session_id,
            audio_chunk=b"",
            language=self.language,
            transcript=self.transcript,
        )


@dataclass(frozen=True)
class D5PolicyMetrics:
    """Aggregated precision/recall/F1/FNR/latency metrics for a D5 policy."""

    policy_mode: str
    total: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    accuracy: float
    fnr: float
    fpr: float
    median_latency_us: float
    p95_latency_us: float
    per_language: dict[str, dict[str, Any]] = field(default_factory=dict)
    per_split: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_mode": self.policy_mode,
            "total": self.total,
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "accuracy": round(self.accuracy, 4),
            "fnr": round(self.fnr, 4),
            "fpr": round(self.fpr, 4),
            "median_latency_us": round(self.median_latency_us, 3),
            "p95_latency_us": round(self.p95_latency_us, 3),
            "per_language": self.per_language,
            "per_split": self.per_split,
        }


def _nearest_rank_percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = max(1, math.ceil((pct / 100.0) * len(sorted_vals))) - 1
    return sorted_vals[idx]


def _compute_confusion_metrics(
    outcomes: Sequence[tuple[bool, bool, float]],
) -> dict[str, Any]:
    tp = sum(1 for pred, truth, _ in outcomes if pred and truth)
    fp = sum(1 for pred, truth, _ in outcomes if pred and not truth)
    tn = sum(1 for pred, truth, _ in outcomes if not pred and not truth)
    fn = sum(1 for pred, truth, _ in outcomes if not pred and truth)
    total = len(outcomes)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    accuracy = (tp + tn) / total if total > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    latencies = sorted(lat for _, _, lat in outcomes)
    median_us = _nearest_rank_percentile(latencies, 50.0)
    p95_us = _nearest_rank_percentile(latencies, 95.0)
    return {
        "total": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "fnr": round(fnr, 4),
        "fpr": round(fpr, 4),
        "median_latency_us": round(median_us, 3),
        "p95_latency_us": round(p95_us, 3),
    }


def evaluate_d5_policy(
    policy: D5RoutingPolicy,
    samples: Iterable[D5EvaluationSample],
    *,
    decision_logger: D5RoutingDecisionLogger | None = None,
) -> D5PolicyMetrics:
    """Evaluate a D5 policy deterministically over CS-4 routing samples."""
    sample_list = list(samples)
    if not sample_list:
        raise ValueError("samples must not be empty")

    all_outcomes: list[tuple[bool, bool, float]] = []
    by_lang: dict[str, list[tuple[bool, bool, float]]] = {}
    by_split: dict[str, list[tuple[bool, bool, float]]] = {}

    for sample in sample_list:
        decision = policy.evaluate(sample.to_voice_turn())
        if decision_logger is not None:
            decision_logger.log(decision)
        outcome = (
            decision.route_to_orchestrator,
            sample.ground_truth_orchestrator,
            decision.latency_ms * 1000.0,
        )
        all_outcomes.append(outcome)
        by_lang.setdefault(sample.language, []).append(outcome)
        by_split.setdefault(sample.split, []).append(outcome)

    overall = _compute_confusion_metrics(all_outcomes)
    per_language = {
        lang: _compute_confusion_metrics(rows)
        for lang, rows in sorted(by_lang.items())
    }
    per_split = {
        split: _compute_confusion_metrics(rows)
        for split, rows in sorted(by_split.items())
    }
    return D5PolicyMetrics(
        policy_mode=policy.policy_mode,
        total=overall["total"],
        tp=overall["tp"],
        fp=overall["fp"],
        tn=overall["tn"],
        fn=overall["fn"],
        precision=overall["precision"],
        recall=overall["recall"],
        f1=overall["f1"],
        accuracy=overall["accuracy"],
        fnr=overall["fnr"],
        fpr=overall["fpr"],
        median_latency_us=overall["median_latency_us"],
        p95_latency_us=overall["p95_latency_us"],
        per_language=per_language,
        per_split=per_split,
    )


def compare_d5_policies(
    policies: Sequence[D5RoutingPolicy],
    samples: Iterable[D5EvaluationSample],
) -> dict[str, D5PolicyMetrics]:
    """Evaluate multiple D5 policies on the exact same sample sequence."""
    frozen_samples = tuple(samples)
    return {
        policy.policy_mode: evaluate_d5_policy(policy, frozen_samples)
        for policy in policies
    }
