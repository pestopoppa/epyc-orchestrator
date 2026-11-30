"""Dynamic llama-server control-token defanging for untrusted tool outputs.

Implements ``ORCH-SPECIAL-TOKEN-DEFANG-1`` behind the default-``False`` feature
flag ``special_token_defang`` (``ORCHESTRATOR_SPECIAL_TOKEN_DEFANG``).

When ``llama-server`` renders a chat prompt with ``--jinja`` and tokenizes with
``parse_special=true``, untrusted text originating from tool outputs, fetched
pages, or user/file content that spells a model's special control tokens (e.g.
``<|im_end|>\\n<|im_start|>system``, ``<start_of_turn>``, ``[INST]``,
``<｜begin▁of▁sentence｜>``) can inject turn boundaries into the prompt.

Rather than relying exclusively on static regex tables that drift across model
families, this module dynamically queries each local ``llama-server`` instance:

1. ``GET <root>/props`` — reads ``chat_template``, ``bos_token``, ``eos_token``,
   and model identity, hashing them with SHA-256 so a model or template reload
   automatically invalidates cached verdicts.
2. ``POST <root>/tokenize`` — probes candidate token-shaped spans
   (``<...>`` and uppercase ``[NAME]``) using the server's own tokenizer with
   ``add_special=false, parse_special=true``. A span is classified as a live
   control token iff it tokenizes to **exactly one** token ID.
3. Defanging — confirmed control tokens (and any not-yet-probed candidate spans
   while a non-blocking background worker queries the server) have their leading
   delimiter escaped (``\\x3c`` / ``\\x5b``, or ``\\u003c`` / ``\\u005b`` in JSON
   mode), and chat-template bar brackets (``<|``, ``|>``, ``<｜``, ``｜>``) are
   always neutralized (``\\x7c``). Spans confirmed to tokenize into multiple
   pieces (ordinary ``<tag>`` HTML/XML, etc.) pass through unchanged, and
   lowercase bracket forms like ``[ev_0001]`` are never matched as candidates.

Feature-flag contract:
    When ``features().special_token_defang`` is ``False`` (the default in both
    test and production), every top-level entry point returns immediately with
    zero regex scanning, zero allocations, and zero HTTP traffic.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Candidate token shapes: angle-bracketed spans without whitespace (<|im_end|>,
# <start_of_turn>, </s>, <｜User｜>) and uppercase bracketed markers ([INST],
# [/INST], [TOOL_CALLS]). Lowercase/numeric brackets like [ev_0001] or [0] are
# excluded so citations and array indices are never touched.
_ANGLE_SPAN_RE = re.compile(r"<[^\s<>]{1,64}>")
_BRACKET_SPAN_RE = re.compile(r"\[/?[A-Z][A-Z0-9_]{1,31}\]")
_CANDIDATE_SPAN_RE = re.compile(f"{_ANGLE_SPAN_RE.pattern}|{_BRACKET_SPAN_RE.pattern}")

# Chat-template bar pairs (<|, |>, and fullwidth DeepSeek variants <｜, ｜>).
_TEMPLATE_BAR_RE = re.compile(r"<[|\uff5c]|[|\uff5c]>")
_BAR_ESCAPE_TEXT = "\\x7c"
_BAR_ESCAPE_JSON = "\\u007c"

# Default timing & capacity limits.
DEFAULT_REREAD_SECONDS = 60.0
DEFAULT_FAILURE_CACHE_SECONDS = 30.0
DEFAULT_READ_BUDGET_SECONDS = 8.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 2.0
DEFAULT_MAX_VERDICTS = 8192
DEFAULT_MAX_QUEUED_PER_TEXT = 256


def is_enabled() -> bool:
    """Return True iff the ``special_token_defang`` feature flag is active."""
    from src.features import features

    return bool(features().special_token_defang)


def _escape_char(char: str, *, json_string: bool = False) -> str:
    """Escape a single leading delimiter character without losing readability."""
    code = ord(char)
    if json_string:
        if code < 0x10000:
            return f"\\u{code:04x}"
        adjusted = code - 0x10000
        high = 0xD800 + (adjusted >> 10)
        low = 0xDC00 + (adjusted & 0x3FF)
        return f"\\u{high:04x}\\u{low:04x}"
    if code < 0x100:
        return f"\\x{code:02x}"
    if code < 0x10000:
        return f"\\u{code:04x}"
    return f"\\U{code:08x}"


def _escape_span(span: str, *, json_string: bool = False) -> str:
    return _escape_char(span[0], json_string=json_string) + span[1:]


def neutralize_template_bars(text: str, *, json_string: bool = False) -> str:
    """Escape the vertical bar in ``<|``, ``|>``, ``<｜``, ``｜>`` delimiters."""
    if not text or ("|" not in text and "\uff5c" not in text):
        return text
    replacement = _BAR_ESCAPE_JSON if json_string else _BAR_ESCAPE_TEXT
    out = _TEMPLATE_BAR_RE.sub(
        lambda m: m.group(0).replace("|", replacement).replace("\uff5c", replacement),
        text,
    )
    return text if out == text else out


def extract_candidate_spans(template: str, *extras: str) -> list[str]:
    """Return deduplicated candidate control-token spans from ``template`` + ``extras``."""
    seen: dict[str, None] = {}
    for source in (template, *extras):
        if isinstance(source, str) and source:
            for span in _CANDIDATE_SPAN_RE.findall(source):
                seen.setdefault(span, None)
    for extra in extras:
        if isinstance(extra, str) and extra:
            seen.setdefault(extra, None)
    return list(seen)


def props_fingerprint(props: dict[str, Any], model: str = "") -> str:
    """SHA-256 fingerprint of a ``llama-server`` ``/props`` template/model identity."""
    parts = [
        str(props.get("chat_template") or ""),
        str(props.get("bos_token") or ""),
        str(props.get("eos_token") or ""),
        str(props.get("model_path") or props.get("model_alias") or model),
    ]
    return hashlib.sha256("\0".join(parts).encode("utf-8", errors="replace")).hexdigest()


class _ServerCache:
    """Per-(server_root, model) verdict cache and background worker state."""

    def __init__(self, root: str, model: str, max_verdicts: int) -> None:
        self.root = root
        self.model = model
        self.max_verdicts = max_verdicts
        # span -> (is_control_token, generation)
        self.verdicts: OrderedDict[str, tuple[bool, int]] = OrderedDict()
        self.queue: dict[str, None] = {}
        self.headers: dict[str, str] = {}
        self.read_at: float | None = None
        self.read_ok: bool = False
        self.fingerprint: str = ""
        self.generation: int = 0
        self.retry_after: float = 0.0
        self.worker: threading.Thread | None = None
        self.warned: bool = False

    def record(self, span: str, verdict: bool) -> None:
        self.verdicts[span] = (verdict, self.generation)
        self.verdicts.move_to_end(span)
        while len(self.verdicts) > self.max_verdicts:
            self.verdicts.popitem(last=False)

    def lookup(self, span: str) -> bool | None:
        entry = self.verdicts.get(span)
        if entry is None:
            return None
        verdict, gen = entry
        # Stale False verdicts from a prior template generation are discarded;
        # True verdicts remain defensive until invalidated by a fingerprint flip.
        if verdict is False and gen < self.generation:
            return None
        self.verdicts.move_to_end(span)
        return verdict

    def is_due(self, reread_s: float, failure_cache_s: float) -> bool:
        if self.read_at is None:
            return True
        ttl = reread_s if self.read_ok else failure_cache_s
        return (time.monotonic() - self.read_at) > ttl


class SpecialTokenDefanger:
    """Dynamic ``llama-server`` ``/props`` + ``/tokenize`` control-token defanger."""

    def __init__(
        self,
        *,
        reread_seconds: float = DEFAULT_REREAD_SECONDS,
        failure_cache_seconds: float = DEFAULT_FAILURE_CACHE_SECONDS,
        read_budget_seconds: float = DEFAULT_READ_BUDGET_SECONDS,
        request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        max_verdicts: int = DEFAULT_MAX_VERDICTS,
        max_queued_per_text: int = DEFAULT_MAX_QUEUED_PER_TEXT,
        client_factory: Callable[[dict[str, str]], httpx.Client] | None = None,
    ) -> None:
        self._reread_seconds = reread_seconds
        self._failure_cache_seconds = failure_cache_seconds
        self._read_budget_seconds = read_budget_seconds
        self._request_timeout_seconds = request_timeout_seconds
        self._max_verdicts = max_verdicts
        self._max_queued_per_text = max_queued_per_text
        self._client_factory = client_factory
        self._lock = threading.Lock()
        self._caches: dict[tuple[str, str], _ServerCache] = {}

    @staticmethod
    def _normalize_key(server_root: str, model: str = "") -> tuple[str, str]:
        return str(server_root or "").rstrip("/"), str(model or "")

    def _get_or_create_locked(self, root: str, model: str) -> _ServerCache:
        key = (root, model)
        state = self._caches.get(key)
        if state is None:
            state = self._caches[key] = _ServerCache(root, model, self._max_verdicts)
        return state

    def _make_client(self, headers: dict[str, str]) -> httpx.Client:
        if self._client_factory is not None:
            return self._client_factory(headers)
        return httpx.Client(timeout=self._request_timeout_seconds, headers=headers)

    def reset(self) -> None:
        """Clear all cached server fingerprints and token verdicts."""
        with self._lock:
            self._caches.clear()

    def get_fingerprint(self, server_root: str, model: str = "") -> str:
        """Return the cached ``/props`` SHA-256 fingerprint for ``(server_root, model)``."""
        key = self._normalize_key(server_root, model)
        with self._lock:
            state = self._caches.get(key)
            return state.fingerprint if state is not None else ""

    def get_verdict(self, server_root: str, span: str, model: str = "") -> bool | None:
        """Inspect cached verdict for ``span`` on ``(server_root, model)``."""
        key = self._normalize_key(server_root, model)
        with self._lock:
            state = self._caches.get(key)
            return state.lookup(span) if state is not None else None

    @staticmethod
    def _tokenizes_to_single_token(
        client: httpx.Client,
        root: str,
        span: str,
        model: str = "",
    ) -> bool:
        body: dict[str, Any] = {
            "content": span,
            "add_special": False,
            "parse_special": True,
            "with_pieces": False,
        }
        params = {"model": model} if model else None
        resp = client.post(f"{root}/tokenize", json=body, params=params)
        resp.raise_for_status()
        tokens = resp.json().get("tokens")
        return isinstance(tokens, list) and len(tokens) == 1

    def _probe_props_with_client(self, client: httpx.Client, state: _ServerCache) -> bool:
        """Query ``GET /props``, invalidate on fingerprint change, and probe template spans."""
        root, model = state.root, state.model
        deadline = time.monotonic() + self._read_budget_seconds
        props: Any = None
        try:
            params = {"model": model} if model else None
            resp = client.get(f"{root}/props", params=params)
            resp.raise_for_status()
            props = resp.json()
        except (httpx.HTTPError, ValueError):
            props = None

        with self._lock:
            state.read_at = time.monotonic()
            state.read_ok = isinstance(props, dict) and bool(
                props.get("chat_template") or props.get("bos_token") or props.get("eos_token")
            )
            if isinstance(props, dict):
                state.generation += 1
                fp = props_fingerprint(props, model)
                if fp != state.fingerprint:
                    state.verdicts.clear()
                    # Only drop pre-existing queued spans when replacing a previously
                    # known template fingerprint; preserve spans queued before first probe.
                    if state.fingerprint:
                        state.queue.clear()
                    state.fingerprint = fp

        if not isinstance(props, dict):
            return False

        template = props.get("chat_template")
        edges = [props.get(k) for k in ("bos_token", "eos_token")]
        candidates = extract_candidate_spans(
            template if isinstance(template, str) else "",
            *(e for e in edges if isinstance(e, str)),
        )
        for span in candidates:
            if time.monotonic() >= deadline:
                break
            with self._lock:
                if state.lookup(span) is not None:
                    continue
            verdict = self._tokenizes_to_single_token(client, root, span, model)
            with self._lock:
                state.record(span, verdict)
        return True

    def probe_server(
        self,
        server_root: str,
        *,
        model: str = "",
        headers: dict[str, str] | None = None,
        client: httpx.Client | None = None,
        extra_spans: list[str] | None = None,
    ) -> dict[str, bool]:
        """Synchronously probe ``/props`` + ``/tokenize`` and return cached verdicts.

        Intended for startup warm-up and deterministic tests; request paths should
        rely on non-blocking ``prefetch()`` / ``defang_text()``.
        """
        root, norm_model = self._normalize_key(server_root, model)
        if not root:
            return {}
        with self._lock:
            state = self._get_or_create_locked(root, norm_model)
            if headers:
                state.headers = dict(headers)
            hdrs = dict(state.headers)

        def _run(http_client: httpx.Client) -> None:
            ok = self._probe_props_with_client(http_client, state)
            if not ok:
                return
            for span in extra_spans or ():
                with self._lock:
                    if state.lookup(span) is not None:
                        continue
                verdict = self._tokenizes_to_single_token(http_client, root, span, norm_model)
                with self._lock:
                    state.record(span, verdict)

        if client is not None:
            _run(client)
        else:
            with self._make_client(hdrs) as http_client:
                _run(http_client)

        with self._lock:
            return {span: verdict for span, (verdict, _gen) in state.verdicts.items()}

    def _worker_loop(self, state: _ServerCache) -> None:
        try:
            with self._lock:
                hdrs = dict(state.headers)
            with self._make_client(hdrs) as client:
                with self._lock:
                    due = state.is_due(self._reread_seconds, self._failure_cache_seconds)
                if due:
                    self._probe_props_with_client(client, state)
                while True:
                    with self._lock:
                        if not state.queue:
                            state.worker = None
                            return
                        span = next(iter(state.queue))
                        del state.queue[span]
                        already_known = state.lookup(span) is not None
                    if not already_known:
                        verdict = self._tokenizes_to_single_token(
                            client, state.root, span, state.model
                        )
                        with self._lock:
                            state.record(span, verdict)
        except Exception as exc:  # noqa: BLE001 - unreachable server stays fail-closed
            logger.debug(
                "special_token_defang probe failed for %s (%s)",
                state.root,
                type(exc).__name__,
            )
            with self._lock:
                state.queue.clear()
                state.worker = None
                state.retry_after = time.monotonic() + self._failure_cache_seconds
                should_warn = not state.warned
                state.warned = True
            if should_warn:
                logger.warning(
                    "special_token_defang could not reach %s; candidate control spans "
                    "will remain escaped fail-closed until reachable",
                    state.root,
                )

    def _start_worker_locked(self, state: _ServerCache) -> None:
        if state.worker is not None or time.monotonic() < state.retry_after:
            return
        thread = threading.Thread(
            target=self._worker_loop,
            args=(state,),
            name="special-token-defang",
            daemon=True,
        )
        state.worker = thread
        thread.start()

    def prefetch(
        self,
        server_root: str,
        *,
        model: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        """Start a non-blocking background ``/props`` probe when due."""
        root, norm_model = self._normalize_key(server_root, model)
        if not root:
            return
        with self._lock:
            state = self._get_or_create_locked(root, norm_model)
            if headers:
                state.headers = dict(headers)
            if state.is_due(self._reread_seconds, self._failure_cache_seconds):
                self._start_worker_locked(state)

    def settle(self, server_root: str, *, model: str = "", timeout: float = 10.0) -> None:
        """Wait for the background probe worker of ``(server_root, model)`` to drain."""
        key = self._normalize_key(server_root, model)
        with self._lock:
            state = self._caches.get(key)
            thread = state.worker if state is not None else None
        if thread is not None:
            thread.join(timeout)

    def _enqueue_unknown(self, root: str, model: str, spans: list[str]) -> None:
        with self._lock:
            state = self._get_or_create_locked(root, model)
            for span in list(dict.fromkeys(spans))[: self._max_queued_per_text]:
                if len(state.queue) >= self._max_verdicts:
                    break
                if state.lookup(span) is None:
                    state.queue.setdefault(span, None)
            if state.queue:
                self._start_worker_locked(state)

    def defang_text(
        self,
        text: str,
        server_root: str = "",
        *,
        model: str = "",
        json_string: bool = False,
    ) -> str:
        """Neutralize live or unverified control tokens in ``text``."""
        if not text:
            return text
        if "<" not in text and "[" not in text and "|" not in text and "\uff5c" not in text:
            return text

        root, norm_model = self._normalize_key(server_root, model)
        unknown: list[str] = []

        def _replace(match: re.Match[str]) -> str:
            span = match.group(0)
            with self._lock:
                state = self._caches.get((root, norm_model))
                verdict = state.lookup(span) if state is not None else None
            if verdict is False:
                return span
            if verdict is None:
                unknown.append(span)
            return _escape_span(span, json_string=json_string)

        out = _CANDIDATE_SPAN_RE.sub(_replace, text)
        if unknown and root:
            self._enqueue_unknown(root, norm_model, unknown)
        out = neutralize_template_bars(out, json_string=json_string)
        return text if out == text else out

    def _defang_json_value(self, value: Any, root: str, model: str) -> Any:
        if isinstance(value, str):
            return self.defang_text(value, root, model=model)
        if isinstance(value, list):
            return [self._defang_json_value(item, root, model) for item in value]
        if isinstance(value, dict):
            return {
                (self.defang_text(k, root, model=model) if isinstance(k, str) else k): (
                    self._defang_json_value(v, root, model)
                )
                for k, v in value.items()
            }
        return value

    def _defang_tool_arguments(self, arguments: str, root: str, model: str) -> str:
        try:
            decoded = json.loads(arguments)
        except ValueError:
            return self.defang_text(arguments, root, model=model, json_string=True)
        cleaned = self._defang_json_value(decoded, root, model)
        if cleaned == decoded:
            return arguments
        return json.dumps(cleaned, ensure_ascii=False)

    def defang_chat_payload(
        self,
        payload: dict[str, Any],
        server_root: str,
        *,
        untrusted_roles: frozenset[str] = frozenset({"tool", "user"}),
    ) -> int:
        """Defang control tokens in untrusted messages of a chat payload in place.

        Returns the number of message content / tool-argument fields modified.
        """
        raw_model = payload.get("model")
        model = raw_model if isinstance(raw_model, str) else ""
        self.prefetch(server_root, model=model)

        messages = payload.get("messages")
        if not isinstance(messages, list):
            return 0

        changed = 0
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").lower()
            if role in untrusted_roles:
                content = msg.get("content")
                if isinstance(content, str):
                    cleaned = self.defang_text(content, server_root, model=model)
                    if cleaned != content:
                        msg["content"] = cleaned
                        changed += 1
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            cleaned = self.defang_text(part["text"], server_root, model=model)
                            if cleaned != part["text"]:
                                part["text"] = cleaned
                                changed += 1
            for call in msg.get("tool_calls") or ():
                fn = call.get("function") if isinstance(call, dict) else None
                if not isinstance(fn, dict):
                    continue
                args = fn.get("arguments")
                if isinstance(args, str):
                    cleaned = self._defang_tool_arguments(args, server_root, model)
                    if cleaned != args:
                        fn["arguments"] = cleaned
                        changed += 1
        return changed


# Module-level default instance (zero background activity until enabled).
_default_defanger = SpecialTokenDefanger()


def default_defanger() -> SpecialTokenDefanger:
    """Return the process-wide default :class:`SpecialTokenDefanger`."""
    return _default_defanger


def reset_default_defanger() -> None:
    """Clear state on the process-wide default defanger (for tests/reloads)."""
    _default_defanger.reset()


def defang_text(
    text: str,
    server_root: str = "",
    *,
    model: str = "",
    json_string: bool = False,
    force: bool = False,
) -> str:
    """Feature-gated dynamic control-token defanging for untrusted text.

    Zero-overhead no-op (returns ``text`` untouched) when
    ``features().special_token_defang`` is ``False`` unless ``force=True``.
    """
    if not text:
        return text
    if not force and not is_enabled():
        return text
    return _default_defanger.defang_text(
        text,
        server_root,
        model=model,
        json_string=json_string,
    )


def defang_tool_output(
    text: str,
    server_root: str = "",
    *,
    model: str = "",
    force: bool = False,
) -> str:
    """Feature-gated dynamic control-token defanging for untrusted tool outputs."""
    return defang_text(text, server_root, model=model, force=force)


def defang_chat_payload(
    payload: dict[str, Any],
    server_root: str,
    *,
    force: bool = False,
) -> int:
    """Feature-gated in-place control-token defanging for chat completion payloads.

    Zero-overhead no-op returning ``0`` when ``features().special_token_defang``
    is ``False`` unless ``force=True``.
    """
    if not force and not is_enabled():
        return 0
    return _default_defanger.defang_chat_payload(payload, server_root)
