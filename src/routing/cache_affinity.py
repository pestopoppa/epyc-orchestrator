"""Physical (server_url, slot_id) KV cache-affinity & session-stickiness (TD-33).

Key principles (``handoffs/active/routing-program.md:84-86``):
1. Roles share one physical server per model in the 4-model lineup, so cache
   affinity is keyed by physical ``(server_url, slot_id)``, NOT by role name.
2. Live reward weights land at ``0.0`` (reward weight changes are human-only
   ``instrument_eras.yaml`` decisions), and all active behavior is strictly
   gated behind ``features().cache_affinity_session_stickiness`` (default ``False``).
3. Session stickiness applies anti-flapping hysteresis across turns: keep the
   current role unless ``quality_gap > escalation_threshold + cold_reprefill_penalty``,
   eliminating cache thrash and tracking cold re-prefill tokens saved vs incurred.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

logger = logging.getLogger(__name__)

MAX_SLOT_PROBE_TIMEOUT_S = 0.025
DEFAULT_SLOT_CACHE_TTL_S = 2.0
DEFAULT_LIVE_SLOT_PORTS = (8070, 8083, 8074)
DEFAULT_LIVE_SLOT_URLS = {
    "frontdoor": "http://127.0.0.1:8070",
    "coder_escalation": "http://127.0.0.1:8083",
    "architect_critic": "http://127.0.0.1:8083",
    "architect_general": "http://127.0.0.1:8074",
}


_DEFAULT_KV_RETENTION_POLICY_PATH = (
    Path(__file__).resolve().parents[2] / "orchestration" / "kv_slot_retention_policy.yaml"
)


def cache_affinity_stickiness_enabled() -> bool:
    """Return True iff ``features().cache_affinity_session_stickiness`` is enabled."""
    try:
        from src.features import features as _get_features

        return bool(_get_features().cache_affinity_session_stickiness)
    except Exception:  # noqa: BLE001 - fail closed when features unavailable
        return False


def normalize_server_url(url: str | None) -> str:
    """Canonicalize a backend server URL so role aliases map to one physical server."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    return raw.rstrip("/").lower()


@dataclass(frozen=True)
class ServerSlotKey:
    """Canonical physical cache identity: ``(server_url, slot_id)``."""

    server_url: str
    slot_id: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "server_url", normalize_server_url(self.server_url))
        object.__setattr__(self, "slot_id", max(0, int(self.slot_id)))

    @property
    def canonical(self) -> str:
        return f"{self.server_url}#{self.slot_id}"


def resolve_server_slot(
    role: str,
    *,
    server_urls: Mapping[str, str] | None = None,
    slot_id: int = 0,
) -> ServerSlotKey:
    """Resolve a logical role name to its physical ``(server_url, slot_id)`` key."""
    role_key = str(role or "").strip()
    urls = server_urls
    if urls is None:
        try:
            from src.config import get_config

            urls = get_config().server_urls.as_dict()
        except Exception:  # noqa: BLE001
            urls = {}

    url = ""
    if isinstance(urls, Mapping) and role_key:
        url = str(urls.get(role_key, "") or "")
    if not url and role_key:
        url = f"role://{role_key}"
    return ServerSlotKey(server_url=url, slot_id=slot_id)


def load_kv_slot_retention_policy(path: Path | None = None) -> dict[str, Any]:
    """Read ``orchestration/kv_slot_retention_policy.yaml`` with safe defaults."""
    target = path or _DEFAULT_KV_RETENTION_POLICY_PATH
    safe_default: dict[str, Any] = {
        "version": 1,
        "unlink_on_terminal": True,
        "sweep": {"enabled": False, "min_age_minutes": 60, "interval_minutes": 10},
    }
    if not target.exists():
        return safe_default
    try:
        import yaml

        loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            return loaded
    except Exception as exc:  # noqa: BLE001
        logger.debug("Falling back to default kv_slot_retention_policy: %s", exc)
    return safe_default


def prefix_digest(prefix_text: str) -> str:
    """Deterministic prefix fingerprint for warm-KV slot matching."""
    if not prefix_text:
        return ""
    return hashlib.sha256(prefix_text.encode("utf-8", errors="surrogatepass")).hexdigest()[:16]


@dataclass(frozen=True)
class CacheAffinityEstimate:
    """Physical ``(server_url, slot_id)`` cache-affinity & cold re-prefill estimate."""

    server_key: str
    server_url: str
    slot_id: int
    warm_hit: bool
    matched_prefix_tokens: int
    prompt_tokens: int
    cold_reprefill_tokens: int
    prefix_overlap_ratio: float
    cache_affinity_bonus: float
    cold_reprefill_penalty: float
    net_affinity_adjustment: float


@dataclass
class _SlotPrefixEntry:
    prefix_hash: str
    prefix_tokens: int
    role: str
    turn_seq: int


class PrefixSlotRegistry:
    """Bounded per-(session, server_url, slot_id) KV prefix cache tracker."""

    def __init__(self, max_entries: int = 256) -> None:
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.RLock()
        self._entries: dict[tuple[str, str, int], _SlotPrefixEntry] = {}
        self._seq = 0

    def record(
        self,
        *,
        session_id: str,
        server_key: ServerSlotKey,
        prefix_hash: str,
        prefix_tokens: int,
        role: str = "",
    ) -> None:
        with self._lock:
            self._seq += 1
            k = (str(session_id or "default"), server_key.server_url, server_key.slot_id)
            if k not in self._entries and len(self._entries) >= self.max_entries:
                oldest_key = min(self._entries, key=lambda key: self._entries[key].turn_seq)
                self._entries.pop(oldest_key, None)
            self._entries[k] = _SlotPrefixEntry(
                prefix_hash=prefix_hash,
                prefix_tokens=max(0, int(prefix_tokens)),
                role=str(role or ""),
                turn_seq=self._seq,
            )

    def match(
        self,
        *,
        session_id: str,
        server_key: ServerSlotKey,
        prefix_hash: str = "",
        prompt_tokens: int = 0,
    ) -> tuple[bool, int]:
        with self._lock:
            entry = self._entries.get(
                (str(session_id or "default"), server_key.server_url, server_key.slot_id)
            )
            if entry is None:
                return False, 0
            if prefix_hash and entry.prefix_hash and entry.prefix_hash != prefix_hash:
                return False, 0
            matched = (
                min(max(0, int(prompt_tokens)), entry.prefix_tokens)
                if prompt_tokens
                else entry.prefix_tokens
            )
            return matched > 0, matched

    def _best_slot(
        self, session_id: str, server_url: str, prefix_hash: str, prompt_tokens: int
    ) -> tuple[int, int]:
        session = str(session_id or "default")
        with self._lock:
            return max(
                (
                    (
                        slot_id,
                        min(prompt_tokens, entry.prefix_tokens)
                        if prompt_tokens
                        else entry.prefix_tokens,
                    )
                    for (entry_session, url, slot_id), entry in self._entries.items()
                    if entry_session == session
                    and url == server_url
                    and (not prefix_hash or prefix_hash == entry.prefix_hash)
                ),
                key=lambda match: (match[1], -match[0]),
                default=(0, 0),
            )


@dataclass(frozen=True)
class SlotPrefixSnapshot:
    server_url: str
    slot_id: int
    is_processing: bool
    prefix_hash: str
    warm_tokens: int
    n_ctx: int
    checkpoint_hashes: tuple[str, ...]
    checkpoint_tokens: int
    observed_monotonic: float
    _checkpoint_depths: tuple[tuple[str, int], ...] = field(default=(), repr=False, compare=False)


@dataclass(frozen=True)
class WarmSlotMatch:
    server_url: str
    slot_id: int
    warm_hit: bool
    matched_prefix_tokens: int
    kvpcspl2_checkpoint_hit: bool
    is_processing: bool
    prefix_hash: str
    source: Literal["flag_off", "live_slots", "live_slots_checkpoint", "registry", "cold"]


def _tokens(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def _hash(entry: Mapping[str, Any]) -> str:
    for key in ("prefix_hash", "prompt_hash", "cache_prompt_hash", "checkpoint_hash", "hash"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    prompt = entry.get("prompt")
    return prefix_digest(prompt) if isinstance(prompt, str) else ""


_TOKEN_KEYS = ("n_cache_tokens", "n_past", "n_prompt_tokens", "n_decoded")


def _parse_slot(entry: dict[str, Any], url: str, observed: float) -> SlotPrefixSnapshot:
    slot_id = entry["id"]
    processing = entry.get("is_processing", False)
    if type(slot_id) is not int or slot_id < 0 or not isinstance(processing, bool):
        raise ValueError("Invalid slot identity or status")
    tokens = next((entry[key] for key in _TOKEN_KEYS if entry.get(key) is not None), None)
    if tokens is None:
        nxt = entry.get("next_token")
        if isinstance(nxt, list) and nxt and isinstance(nxt[0], dict):
            tokens = nxt[0].get("n_decoded")
    checkpoint_depths: dict[str, int] = {}
    reported_depth = _tokens(entry.get("checkpoint_tokens"))
    for key in ("checkpoints", "kv_checkpoints", "checkpoint_hashes"):
        checkpoints = entry.get(key)
        if not isinstance(checkpoints, list):
            continue
        for checkpoint in checkpoints:
            depth = reported_depth
            if isinstance(checkpoint, dict):
                digest = _hash(checkpoint)
                depth = (
                    max(
                        _tokens(checkpoint.get(key))
                        for key in (
                            *_TOKEN_KEYS,
                            "tokens",
                            "n_tokens",
                            "checkpoint_tokens",
                            "pos_max",
                        )
                    )
                    or reported_depth
                )
            else:
                digest = checkpoint.strip() if isinstance(checkpoint, str) else ""
            if digest:
                checkpoint_depths[digest] = max(depth, checkpoint_depths.get(digest, 0))
    return SlotPrefixSnapshot(
        url,
        slot_id,
        processing,
        _hash(entry),
        _tokens(tokens),
        _tokens(entry.get("n_ctx")),
        tuple(checkpoint_depths),
        max(reported_depth, *checkpoint_depths.values()) if checkpoint_depths else reported_depth,
        observed,
        tuple(checkpoint_depths.items()),
    )


@dataclass
class _SlotProbe:
    deadline: float
    done: threading.Event = field(default_factory=threading.Event)
    snapshots: tuple[SlotPrefixSnapshot, ...] = ()
    timed_out: bool = False


class _NoSlotRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LiveSlotPrefixTelemetry:
    """Read-only snapshots with a bounded wait and one refresh per physical server."""

    def __init__(
        self,
        *,
        timeout_s: float = MAX_SLOT_PROBE_TIMEOUT_S,
        ttl_s: float = DEFAULT_SLOT_CACHE_TTL_S,
        http_get: Callable[[str, float], Any] | None = None,
        clock: Callable[[], float] | None = None,
        max_servers: int = 16,
    ):
        self.timeout_s = min(MAX_SLOT_PROBE_TIMEOUT_S, max(0.001, float(timeout_s)))
        self.ttl_s = max(0.0, float(ttl_s))
        self._get = http_get or self._http_get
        self._clock = clock or time.monotonic
        self._max_servers = max(1, int(max_servers))
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[float, tuple[SlotPrefixSnapshot, ...]]] = OrderedDict()
        self._pending: dict[str, _SlotProbe] = {}
        self._failures: Counter[str] = Counter()

    @staticmethod
    def _http_get(url: str, timeout: float) -> Any:
        opener = build_opener(ProxyHandler({}), _NoSlotRedirects())
        with opener.open(url, timeout=timeout) as response:
            if response.status != 200:
                raise HTTPError(url, response.status, response.reason, response.headers, None)
            return json.load(response)

    @property
    def fail_open_stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._failures)

    def _refresh(self, url: str, probe: _SlotProbe) -> None:
        snapshots = ()
        observed = 0.0
        failure = ""
        try:
            response = self._get(f"{url}/slots", self.timeout_s)
            if getattr(response, "status_code", 200) != 200:
                failure = "http_status"
            else:
                payload = response.json() if hasattr(response, "json") else response
                if not isinstance(payload, list):
                    raise ValueError("Expected a list of slots")
                observed = self._clock()
                snapshots = tuple(_parse_slot(entry, url, observed) for entry in payload)
        except HTTPError as exc:
            exc.close()
            failure = "http_status"
        except URLError as exc:
            failure = "timeout" if isinstance(exc.reason, TimeoutError) else "transport"
        except (ValueError, KeyError, TypeError):
            failure = "malformed"
        except Exception as exc:  # noqa: BLE001 - probes must fail open
            import httpx

            failure = (
                "timeout"
                if isinstance(exc, (TimeoutError, httpx.TimeoutException))
                else "transport"
            )

        with self._lock:
            if time.monotonic() >= probe.deadline:
                failure = "timeout"
            if failure:
                if not probe.timed_out:
                    self._failures[failure] += 1
            else:
                probe.snapshots = snapshots
                self._cache[url] = (observed, snapshots)
                self._cache.move_to_end(url)
                if len(self._cache) > self._max_servers:
                    self._cache.popitem(last=False)
            del self._pending[url]
            probe.done.set()

    def get_slots(
        self,
        server_url: str,
        *,
        enabled: bool | None = None,
        force_refresh: bool = False,
    ) -> tuple[SlotPrefixSnapshot, ...]:
        if not (cache_affinity_stickiness_enabled() if enabled is None else enabled):
            return ()
        url = normalize_server_url(server_url)
        if not url.startswith(("http://", "https://")):
            return ()
        with self._lock:
            cached = self._cache.get(url)
            if cached is not None and not force_refresh and self._clock() - cached[0] < self.ttl_s:
                self._cache.move_to_end(url)
                return cached[1]
            probe = self._pending.get(url)
            if probe is None:
                if len(self._pending) >= self._max_servers:
                    self._failures["capacity"] += 1
                    return ()
                probe = _SlotProbe(time.monotonic() + self.timeout_s)
                self._pending[url] = probe
                try:
                    threading.Thread(target=self._refresh, args=(url, probe), daemon=True).start()
                except RuntimeError:
                    del self._pending[url]
                    self._failures["capacity"] += 1
                    return ()

        if probe.done.wait(max(0.0, probe.deadline - time.monotonic())):
            return probe.snapshots
        with self._lock:
            if not probe.done.is_set() and not probe.timed_out:
                probe.timed_out = True
                self._failures["timeout"] += 1
        return ()

    def probe_known_servers(
        self,
        server_urls: Mapping[str, str] | None = None,
        *,
        enabled: bool | None = None,
    ) -> dict[str, tuple[SlotPrefixSnapshot, ...]]:
        urls = DEFAULT_LIVE_SLOT_URLS if server_urls is None else server_urls
        return {
            url: self.get_slots(url, enabled=enabled)
            for url in dict.fromkeys(map(normalize_server_url, urls.values()))
            if url
        }


_live_slot_telemetry = LiveSlotPrefixTelemetry()


def select_warmest_slot(
    server_url: str,
    *,
    prefix_hash: str = "",
    prefix_text: str = "",
    prompt_tokens: int = 0,
    telemetry: LiveSlotPrefixTelemetry | None = None,
    registry: PrefixSlotRegistry | None = None,
    session_id: str = "",
    enabled: bool | None = None,
) -> WarmSlotMatch:
    url = normalize_server_url(server_url)
    digest = prefix_hash or prefix_digest(prefix_text)
    if not (cache_affinity_stickiness_enabled() if enabled is None else enabled):
        return WarmSlotMatch(url, 0, False, 0, False, False, digest, "flag_off")
    best = None
    if digest:
        for slot in (telemetry or _live_slot_telemetry).get_slots(url, enabled=True):
            direct = slot.warm_tokens if digest == slot.prefix_hash else 0
            checkpoint_hit = digest in slot.checkpoint_hashes
            checkpoint = 0
            if checkpoint_hit:
                checkpoint = dict(slot._checkpoint_depths).get(digest, slot.checkpoint_tokens)
            matched = max(direct, checkpoint)
            if prompt_tokens > 0:
                matched = min(matched, prompt_tokens)
            if not matched and not checkpoint_hit:
                continue
            checkpoint_hit = checkpoint_hit and (not direct or checkpoint > direct)
            priority = (not slot.is_processing, matched, -slot.slot_id)
            if best is None or priority > best[0]:
                best = (
                    priority,
                    WarmSlotMatch(
                        url,
                        slot.slot_id,
                        True,
                        matched,
                        checkpoint_hit,
                        slot.is_processing,
                        digest,
                        "live_slots_checkpoint" if checkpoint_hit else "live_slots",
                    ),
                )
    if best is not None:
        return best[1]
    if registry is not None:
        slot_id, matched = registry._best_slot(session_id, url, digest, max(0, prompt_tokens))
        if matched:
            return WarmSlotMatch(url, slot_id, True, matched, False, False, digest, "registry")
    return WarmSlotMatch(url, 0, False, 0, False, False, digest, "cold")


def score_live_slot_affinity(
    role: str,
    *,
    prefix_text: str = "",
    prefix_hash: str = "",
    prompt_tokens: int = 0,
    server_urls: Mapping[str, str] | None = None,
    telemetry: LiveSlotPrefixTelemetry | None = None,
    registry: PrefixSlotRegistry | None = None,
    session_id: str = "",
    cache_affinity_weight: float = 0.0,
    cold_reprefill_penalty_weight: float = 0.0,
    reference_tokens: int = 8192,
    enabled: bool | None = None,
) -> tuple[CacheAffinityEstimate, WarmSlotMatch]:
    urls = DEFAULT_LIVE_SLOT_URLS if server_urls is None else server_urls
    match = select_warmest_slot(
        resolve_server_slot(role, server_urls=urls).server_url,
        prefix_text=prefix_text,
        prefix_hash=prefix_hash,
        prompt_tokens=prompt_tokens,
        telemetry=telemetry,
        registry=registry,
        session_id=session_id,
        enabled=enabled,
    )
    key = ServerSlotKey(match.server_url, match.slot_id)
    estimate = score_server_slot_affinity(
        key,
        warm_key=key if match.warm_hit else None,
        prompt_tokens=prompt_tokens,
        matched_prefix_tokens=match.matched_prefix_tokens,
        cache_affinity_weight=cache_affinity_weight,
        cold_reprefill_penalty_weight=cold_reprefill_penalty_weight,
        reference_tokens=reference_tokens,
        enabled=match.source != "flag_off",
    )
    return estimate, match


def rank_candidate_roles_by_slot_affinity(
    candidate_roles: Sequence[str],
    *,
    base_scores: Mapping[str, float] | None = None,
    prefix_text: str = "",
    prefix_hash: str = "",
    prompt_tokens: int = 0,
    server_urls: Mapping[str, str] | None = None,
    telemetry: LiveSlotPrefixTelemetry | None = None,
    registry: PrefixSlotRegistry | None = None,
    session_id: str = "",
    cache_affinity_weight: float = 0.1,
    cold_reprefill_penalty_weight: float = 0.05,
    enabled: bool | None = None,
) -> list[tuple[str, float, CacheAffinityEstimate, WarmSlotMatch]]:
    active = cache_affinity_stickiness_enabled() if enabled is None else enabled
    scores = base_scores or {}
    ranked = []
    for role in candidate_roles:
        estimate, match = score_live_slot_affinity(
            role,
            prefix_text=prefix_text,
            prefix_hash=prefix_hash,
            prompt_tokens=prompt_tokens,
            server_urls=server_urls,
            telemetry=telemetry,
            registry=registry,
            session_id=session_id,
            cache_affinity_weight=cache_affinity_weight,
            cold_reprefill_penalty_weight=cold_reprefill_penalty_weight,
            enabled=active,
        )
        ranked.append(
            (role, scores.get(role, 0.0) + estimate.net_affinity_adjustment, estimate, match)
        )
    if active:
        ranked.sort(key=lambda result: result[1], reverse=True)
    return ranked


def score_server_slot_affinity(
    candidate_key: ServerSlotKey,
    *,
    warm_key: ServerSlotKey | None = None,
    prompt_tokens: int = 0,
    matched_prefix_tokens: int | None = None,
    cache_affinity_weight: float = 0.0,
    cold_reprefill_penalty_weight: float = 0.0,
    reference_tokens: int = 8192,
    enabled: bool | None = None,
) -> CacheAffinityEstimate:
    """Score cache-affinity bonus and cold re-prefill penalty for ``candidate_key``.

    When ``enabled`` (defaults to ``cache_affinity_stickiness_enabled()``) is ``False``,
    returns zero bonus and zero penalty so callers stay 100% invariant.
    """
    active = cache_affinity_stickiness_enabled() if enabled is None else bool(enabled)
    p_tokens = max(0, int(prompt_tokens))
    ref_tokens = max(1, int(reference_tokens))

    if not active:
        return CacheAffinityEstimate(
            server_key=candidate_key.canonical,
            server_url=candidate_key.server_url,
            slot_id=candidate_key.slot_id,
            warm_hit=False,
            matched_prefix_tokens=0,
            prompt_tokens=p_tokens,
            cold_reprefill_tokens=0,
            prefix_overlap_ratio=0.0,
            cache_affinity_bonus=0.0,
            cold_reprefill_penalty=0.0,
            net_affinity_adjustment=0.0,
        )

    is_warm = warm_key is not None and candidate_key == warm_key
    if matched_prefix_tokens is not None:
        matched = max(0, min(p_tokens, int(matched_prefix_tokens)))
    else:
        matched = p_tokens if is_warm else 0

    cold_tokens = max(0, p_tokens - matched)
    overlap_ratio = (matched / p_tokens) if p_tokens > 0 else (1.0 if is_warm else 0.0)
    cold_ratio = min(1.0, cold_tokens / ref_tokens) if cold_tokens > 0 else 0.0

    bonus = max(0.0, float(cache_affinity_weight)) * overlap_ratio
    penalty = max(0.0, float(cold_reprefill_penalty_weight)) * cold_ratio
    return CacheAffinityEstimate(
        server_key=candidate_key.canonical,
        server_url=candidate_key.server_url,
        slot_id=candidate_key.slot_id,
        warm_hit=is_warm or matched > 0,
        matched_prefix_tokens=matched,
        prompt_tokens=p_tokens,
        cold_reprefill_tokens=cold_tokens,
        prefix_overlap_ratio=round(overlap_ratio, 6),
        cache_affinity_bonus=round(bonus, 6),
        cold_reprefill_penalty=round(penalty, 6),
        net_affinity_adjustment=round(bonus - penalty, 6),
    )


@dataclass
class SessionStickinessState:
    """Mutable per-session sticky routing state across conversation turns."""

    session_id: str = ""
    current_role: str = ""
    server_url: str = ""
    slot_id: int = 0
    prefix_tokens: int = 0
    turn_count: int = 0
    cumulative_cold_reprefill_tokens: int = 0
    cold_reprefill_tokens_saved: int = 0
    switches: int = 0
    flaps_prevented: int = 0
    role_trace: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class StickinessDecision:
    """Outcome of evaluating session stickiness + cache-affinity hysteresis."""

    selected_role: str
    candidate_role: str
    current_role: str
    kept_sticky: bool
    switched: bool
    same_physical_slot: bool
    quality_gap: float
    escalation_threshold: float
    cold_reprefill_penalty: float
    effective_threshold: float
    cold_reprefill_tokens: int
    cold_reprefill_tokens_saved: int
    cache_affinity_bonus: float
    reason: str


def evaluate_session_stickiness(
    state: SessionStickinessState,
    candidate_role: str,
    *,
    quality_gap: float = 0.0,
    prompt_tokens: int = 0,
    matched_prefix_tokens_on_candidate: int | None = None,
    server_urls: Mapping[str, str] | None = None,
    candidate_slot_id: int = 0,
    escalation_threshold: float = 0.15,
    cache_affinity_weight: float = 0.0,
    cold_reprefill_penalty_weight: float = 0.0,
    reference_tokens: int = 8192,
    enabled: bool | None = None,
    slot_telemetry: LiveSlotPrefixTelemetry | None = None,
    prefix_text: str = "",
    prefix_hash: str = "",
) -> StickinessDecision:
    """Keep ``state.current_role`` across turns unless ``quality_gap`` beats hysteresis.

    Switch rule when active:
        ``switched = quality_gap > escalation_threshold + cold_reprefill_penalty``

    When ``candidate_role`` maps to the same physical ``(server_url, slot_id)`` as
    ``state.current_role``, ``cold_reprefill_tokens`` is 0 (shared server KV prefix).
    When ``enabled`` is False (default flag off), returns ``candidate_role`` unchanged
    with zero bonus and zero penalty.
    """
    active = cache_affinity_stickiness_enabled() if enabled is None else bool(enabled)
    cand_role = str(candidate_role or "").strip()
    curr_role = str(state.current_role or "").strip()
    p_tokens = max(0, int(prompt_tokens))
    q_gap = float(quality_gap)
    base_thresh = max(0.0, float(escalation_threshold))

    cand_key = resolve_server_slot(cand_role, server_urls=server_urls, slot_id=candidate_slot_id)
    if state.server_url:
        curr_key = ServerSlotKey(server_url=state.server_url, slot_id=state.slot_id)
    elif curr_role:
        curr_key = resolve_server_slot(curr_role, server_urls=server_urls, slot_id=state.slot_id)
    else:
        curr_key = cand_key

    if not active:
        return StickinessDecision(
            selected_role=cand_role,
            candidate_role=cand_role,
            current_role=curr_role,
            kept_sticky=bool(curr_role and cand_role == curr_role),
            switched=bool(curr_role and cand_role != curr_role),
            same_physical_slot=(curr_key == cand_key),
            quality_gap=q_gap,
            escalation_threshold=base_thresh,
            cold_reprefill_penalty=0.0,
            effective_threshold=base_thresh,
            cold_reprefill_tokens=0,
            cold_reprefill_tokens_saved=0,
            cache_affinity_bonus=0.0,
            reason="flag_off",
        )

    live_match = None
    if slot_telemetry is not None and matched_prefix_tokens_on_candidate is None:
        match = select_warmest_slot(
            cand_key.server_url,
            prefix_text=prefix_text,
            prefix_hash=prefix_hash,
            prompt_tokens=p_tokens,
            telemetry=slot_telemetry,
            enabled=True,
        )
        if match.warm_hit:
            live_match = match
            cand_key = ServerSlotKey(match.server_url, match.slot_id)
            matched_prefix_tokens_on_candidate = match.matched_prefix_tokens

    state.turn_count += 1

    # First turn / uninitialized session state.
    if not curr_role:
        state.current_role = cand_role
        state.server_url = cand_key.server_url
        state.slot_id = cand_key.slot_id
        state.prefix_tokens = p_tokens
        state.role_trace.append(cand_role)
        return StickinessDecision(
            selected_role=cand_role,
            candidate_role=cand_role,
            current_role="",
            kept_sticky=False,
            switched=False,
            same_physical_slot=True,
            quality_gap=q_gap,
            escalation_threshold=base_thresh,
            cold_reprefill_penalty=0.0,
            effective_threshold=base_thresh,
            cold_reprefill_tokens=0,
            cold_reprefill_tokens_saved=0,
            cache_affinity_bonus=0.0,
            reason="initial_turn",
        )

    same_slot = curr_key == cand_key
    warm_est = score_server_slot_affinity(
        curr_key,
        warm_key=curr_key,
        prompt_tokens=p_tokens,
        matched_prefix_tokens=p_tokens,
        cache_affinity_weight=cache_affinity_weight,
        cold_reprefill_penalty_weight=cold_reprefill_penalty_weight,
        reference_tokens=reference_tokens,
        enabled=True,
    )

    if cand_role == curr_role:
        if live_match is not None:
            state.server_url = cand_key.server_url
            state.slot_id = cand_key.slot_id
            warm_est = score_server_slot_affinity(
                cand_key,
                prompt_tokens=p_tokens,
                matched_prefix_tokens=live_match.matched_prefix_tokens,
                cache_affinity_weight=cache_affinity_weight,
                cold_reprefill_penalty_weight=cold_reprefill_penalty_weight,
                reference_tokens=reference_tokens,
                enabled=True,
            )
        state.prefix_tokens = max(state.prefix_tokens, p_tokens)
        state.role_trace.append(curr_role)
        return StickinessDecision(
            selected_role=curr_role,
            candidate_role=cand_role,
            current_role=curr_role,
            kept_sticky=True,
            switched=False,
            same_physical_slot=same_slot if live_match is not None else True,
            quality_gap=q_gap,
            escalation_threshold=base_thresh,
            cold_reprefill_penalty=warm_est.cold_reprefill_penalty,
            effective_threshold=base_thresh,
            cold_reprefill_tokens=warm_est.cold_reprefill_tokens,
            cold_reprefill_tokens_saved=0,
            cache_affinity_bonus=warm_est.cache_affinity_bonus,
            reason="same_role_warm_hit",
        )

    # Candidate differs from current role.
    matched_on_cand = (
        p_tokens
        if same_slot and matched_prefix_tokens_on_candidate is None
        else matched_prefix_tokens_on_candidate
    )
    cand_est = score_server_slot_affinity(
        cand_key,
        warm_key=curr_key,
        prompt_tokens=p_tokens,
        matched_prefix_tokens=matched_on_cand,
        cache_affinity_weight=cache_affinity_weight,
        cold_reprefill_penalty_weight=cold_reprefill_penalty_weight,
        reference_tokens=reference_tokens,
        enabled=True,
    )

    effective_threshold = round(base_thresh + cand_est.cold_reprefill_penalty, 6)
    if q_gap > effective_threshold:
        state.current_role = cand_role
        state.server_url = cand_key.server_url
        state.slot_id = cand_key.slot_id
        state.prefix_tokens = p_tokens
        state.switches += 1
        state.cumulative_cold_reprefill_tokens += cand_est.cold_reprefill_tokens
        state.role_trace.append(cand_role)
        return StickinessDecision(
            selected_role=cand_role,
            candidate_role=cand_role,
            current_role=curr_role,
            kept_sticky=False,
            switched=True,
            same_physical_slot=same_slot,
            quality_gap=q_gap,
            escalation_threshold=base_thresh,
            cold_reprefill_penalty=cand_est.cold_reprefill_penalty,
            effective_threshold=effective_threshold,
            cold_reprefill_tokens=cand_est.cold_reprefill_tokens,
            cold_reprefill_tokens_saved=0,
            cache_affinity_bonus=cand_est.cache_affinity_bonus,
            reason="quality_gap_exceeded_hysteresis",
        )

    # Hold sticky role to prevent flapping / cold re-prefill thrash.
    saved = cand_est.cold_reprefill_tokens
    state.flaps_prevented += 1
    state.cold_reprefill_tokens_saved += saved
    state.prefix_tokens = max(state.prefix_tokens, p_tokens)
    state.role_trace.append(curr_role)
    return StickinessDecision(
        selected_role=curr_role,
        candidate_role=cand_role,
        current_role=curr_role,
        kept_sticky=True,
        switched=False,
        same_physical_slot=same_slot,
        quality_gap=q_gap,
        escalation_threshold=base_thresh,
        cold_reprefill_penalty=cand_est.cold_reprefill_penalty,
        effective_threshold=effective_threshold,
        cold_reprefill_tokens=0,
        cold_reprefill_tokens_saved=saved,
        cache_affinity_bonus=warm_est.cache_affinity_bonus,
        reason="stickiness_held_below_threshold",
    )


__all__ = [
    "MAX_SLOT_PROBE_TIMEOUT_S",
    "DEFAULT_SLOT_CACHE_TTL_S",
    "DEFAULT_LIVE_SLOT_PORTS",
    "DEFAULT_LIVE_SLOT_URLS",
    "SlotPrefixSnapshot",
    "WarmSlotMatch",
    "LiveSlotPrefixTelemetry",
    "select_warmest_slot",
    "score_live_slot_affinity",
    "rank_candidate_roles_by_slot_affinity",
    "CacheAffinityEstimate",
    "PrefixSlotRegistry",
    "ServerSlotKey",
    "SessionStickinessState",
    "StickinessDecision",
    "cache_affinity_stickiness_enabled",
    "evaluate_session_stickiness",
    "load_kv_slot_retention_policy",
    "normalize_server_url",
    "prefix_digest",
    "resolve_server_slot",
    "score_server_slot_affinity",
]
