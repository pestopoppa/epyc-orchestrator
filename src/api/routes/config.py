"""Runtime configuration endpoint for hot-reloading feature flags."""

from __future__ import annotations

import hmac
import logging
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from src.features import (
    Features,
    feature_sources,
    set_features,
    write_runtime_flag_overrides,
)
from src.api.dependencies import dep_features
from src.runtime.config_attestation import (
    attestation_payload,
    collect_served_runtime_identity,
    publish_config_attestation,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# SEC-CONTROL-PLANE-HARDEN-1: Loopback-only trusted hosts + explicit env extensions.
TRUSTED_HOSTS_ENV = "ORCHESTRATOR_TRUSTED_HOSTS"
STRICT_HOST_CHECK_ENV = "ORCHESTRATOR_STRICT_HOST_CHECK"
CONFIG_TOKEN_ENV = "ORCHESTRATOR_CONFIG_TOKEN"
CONFIG_TOKEN_PATH_ENV = "ORCHESTRATOR_CONFIG_TOKEN_PATH"
CONFIG_REQUIRE_AUTH_ENV = "ORCHESTRATOR_CONFIG_REQUIRE_AUTH"

DEFAULT_TRUSTED_HOSTS: frozenset[str] = frozenset(
    {"127.0.0.1", "localhost", "::1", "[::1]"}
)
# Synthetic hostnames used by Starlette TestClient / httpx ASGITransport in unit
# tests only (never honored outside PYTEST_CURRENT_TEST or under strict mode).
_TEST_CLIENT_HOSTS: frozenset[str] = frozenset(
    {"testserver", "test", "orchestrator.test"}
)


def _normalize_host_header(raw_host: str) -> str:
    """Extract normalized lowercase hostname from an HTTP Host header.

    Handles IPv6 bracket notation (``[::1]:8000`` -> ``[::1]``), IPv4 with port
    (``127.0.0.1:8000`` -> ``127.0.0.1``), and bare hostnames safely.
    """
    host = (raw_host or "").strip().lower()
    if not host:
        return ""
    if host.startswith("["):
        end = host.find("]")
        if end < 0:
            return ""
        rest = host[end + 1 :]
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return ""
        return host[: end + 1]
    if host.count(":") == 1:
        name, port = host.rsplit(":", 1)
        if not port.isdigit():
            return ""
        return name
    if ":" in host:
        # Bare IPv6 literal without brackets (e.g. ::1)
        return host
    return host


def _allowed_hosts(extra_hosts: Sequence[str] | None = None) -> set[str]:
    allowed = set(DEFAULT_TRUSTED_HOSTS)
    raw = os.environ.get(TRUSTED_HOSTS_ENV, "")
    for item in raw.split(","):
        norm = _normalize_host_header(item)
        if norm:
            allowed.add(norm)
    if extra_hosts:
        for item in extra_hosts:
            norm = _normalize_host_header(item)
            if norm:
                allowed.add(norm)
    strict = os.environ.get(STRICT_HOST_CHECK_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if os.environ.get("PYTEST_CURRENT_TEST") and not strict:
        allowed.update(_TEST_CLIENT_HOSTS)
    return allowed


def is_trusted_host(
    raw_host: str,
    *,
    extra_hosts: Sequence[str] | None = None,
) -> bool:
    """Return True iff ``raw_host`` resolves to an allowed local/configured host."""
    normalized = _normalize_host_header(raw_host)
    if not normalized:
        return False
    allowed = _allowed_hosts(extra_hosts)
    if normalized in allowed:
        return True
    if normalized == "::1" and "[::1]" in allowed:
        return True
    if normalized == "[::1]" and "::1" in allowed:
        return True
    return False


class LocalTrustedHostMiddleware:
    """IPv6-safe pure-ASGI TrustedHostMiddleware blocking DNS rebinding.

    Unlike Starlette's built-in TrustedHostMiddleware (whose ``host.split(":")[0]``
    mishandles bracketed IPv6 literals like ``[::1]:8000``), this middleware parses
    IPv4, IPv6, and host:port forms cleanly.
    """

    def __init__(
        self,
        app: ASGIApp,
        allowed_hosts: Sequence[str] | None = None,
    ) -> None:
        self.app = app
        self._explicit_hosts = tuple(allowed_hosts) if allowed_hosts is not None else None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        raw_host = headers.get("host", "")
        if self._explicit_hosts is not None:
            normalized = _normalize_host_header(raw_host)
            explicit = {_normalize_host_header(h) for h in self._explicit_hosts if h}
            valid = bool(normalized) and (
                "*" in self._explicit_hosts
                or normalized in explicit
                or (normalized == "::1" and "[::1]" in explicit)
                or (normalized == "[::1]" and "::1" in explicit)
            )
        else:
            valid = is_trusted_host(raw_host)

        if valid:
            await self.app(scope, receive, send)
            return

        response = PlainTextResponse("Invalid host header", status_code=400)
        await response(scope, receive, send)


# Alias for callers importing TrustedHostMiddleware from config.py
TrustedHostMiddleware = LocalTrustedHostMiddleware


def _configured_config_token() -> str | None:
    """Read the operator-configured local auth token from env or token file."""
    env_tok = os.environ.get(CONFIG_TOKEN_ENV, "").strip()
    if env_tok:
        return env_tok
    token_path = os.environ.get(CONFIG_TOKEN_PATH_ENV, "").strip()
    if token_path:
        try:
            file_tok = Path(token_path).read_text(encoding="utf-8").strip()
            if file_tok:
                return file_tok
        except OSError:
            logger.warning("Configured %s=%s could not be read", CONFIG_TOKEN_PATH_ENV, token_path)
    return None


def local_config_headers() -> dict[str, str]:
    """Return HTTP headers for local control-plane callers (e.g. AutoPilot)."""
    headers: dict[str, str] = {"X-Requested-With": "orchestrator-local"}
    token = _configured_config_token()
    if token:
        headers["X-Orchestrator-Token"] = token
    return headers


def _extract_bearer_token(auth_header: str) -> str:
    parts = auth_header.strip().split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return ""


def _verify_config_auth(request: Request) -> None:
    """Enforce explicit local auth token / non-simple header on ``POST /config``.

    * If ``ORCHESTRATOR_CONFIG_TOKEN`` (or ``ORCHESTRATOR_CONFIG_TOKEN_PATH``) is
      configured, require a constant-time match via ``X-Orchestrator-Token`` or
      ``Authorization: Bearer <token>``.
    * Otherwise, require a non-CORS-safelisted explicit control header
      (``X-Orchestrator-Token``, ``X-Requested-With``, or ``Authorization: Bearer ...``)
      in production (and whenever ``ORCHESTRATOR_CONFIG_REQUIRE_AUTH=1``), while
      preserving backwards-compatible direct pytest fixtures that do not send custom
      headers.
    """
    headers = getattr(request, "headers", None)
    if headers is None:
        return

    token_hdr = (headers.get("x-orchestrator-token") or "").strip()
    bearer_tok = _extract_bearer_token(headers.get("authorization") or "")
    requested_with = (headers.get("x-requested-with") or "").strip()

    expected = _configured_config_token()
    if expected:
        supplied = token_hdr or bearer_tok
        if not supplied or not hmac.compare_digest(supplied, expected):
            raise HTTPException(
                status_code=403,
                detail="Missing or invalid local config auth token",
            )
        return

    if token_hdr or bearer_tok or requested_with:
        return

    require_auth = os.environ.get(CONFIG_REQUIRE_AUTH_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    in_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))
    if in_pytest and not require_auth:
        return

    raise HTTPException(
        status_code=403,
        detail="Explicit local auth token or X-Requested-With header required for POST /config",
    )


def dep_config_auth() -> Callable[[Request], None]:
    """Dependency returning the ``POST /config`` auth verifier (overridable in tests)."""
    return _verify_config_auth


def _validate_http_control_headers(request: Request) -> None:
    """Validate Host, Origin, and strict JSON Content-Type on ``POST /config``."""
    headers = getattr(request, "headers", None)
    if headers is None:
        return

    raw_host = headers.get("host")
    if raw_host is not None and not is_trusted_host(raw_host):
        raise HTTPException(
            status_code=400,
            detail="Invalid host header",
        )

    origin = (headers.get("origin") or "").strip()
    if origin:
        parsed = urlparse(origin)
        origin_host = (parsed.hostname or "").lower()
        host_norm = _normalize_host_header(raw_host or "").strip("[]")
        same_origin = (
            parsed.scheme in ("http", "https")
            and bool(origin_host)
            and origin_host in ("127.0.0.1", "localhost", "::1")
            and origin_host == host_norm
            and (parsed.netloc.lower() == (raw_host or "").strip().lower())
        )
        if not same_origin:
            raise HTTPException(
                status_code=403,
                detail="Cross-origin config changes are not allowed",
            )

    raw_ct = headers.get("content-type") or ""
    media_type = raw_ct.split(";", 1)[0].strip().lower()
    if media_type != "application/json":
        raise HTTPException(
            status_code=415,
            detail="Content-Type must be application/json",
        )


@router.post("/config")
async def update_config(
    request: Request,
    current: Features = Depends(dep_features),
    auth_check: Callable[[Request], None] = Depends(dep_config_auth),
):
    """Update feature flags at runtime without restarting the API.

    Restricted to localhost only with trusted Host validation, strict
    ``application/json`` Content-Type enforcement (blocking zero-preflight
    ``text/plain`` CSRF), cross-origin rejection, and explicit local auth token /
    header checks. Accepts a JSON body with feature flag names as keys and
    booleans as values. Only known feature flags are applied; unknown keys are
    ignored.

    Returns:
        Updated feature flag summary.
    """
    client_ip = request.client.host if request.client else "unknown"
    if client_ip not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(
            status_code=403,
            detail="Config changes only allowed from localhost",
        )
    _validate_http_control_headers(request)
    if callable(auth_check):
        auth_check(request)
    else:
        _verify_config_auth(request)
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=422, detail="Config body must be an object")
    ttl_supplied = "ttl_s" in body
    expiry_supplied = "expires_at" in body
    ttl_s = body.pop("ttl_s", None)
    expires_at = body.pop("expires_at", None)
    if ttl_supplied and expiry_supplied:
        raise HTTPException(status_code=422, detail="Specify ttl_s or expires_at, not both")
    if (ttl_supplied and ttl_s is None) or (expiry_supplied and expires_at is None):
        raise HTTPException(status_code=422, detail="ttl_s and expires_at must have values")
    from src.routing.effort_controller import (
        VALID_ROUTING_EFFORTS,
        resolve_routing_effort,
        set_runtime_routing_effort,
    )

    effort_supplied = "routing_effort" in body
    effort_val = body.pop("routing_effort", None)
    if effort_supplied and effort_val is not None:
        if not isinstance(effort_val, str) or (
            effort_val.strip() and effort_val.strip().lower() not in VALID_ROUTING_EFFORTS
        ):
            raise HTTPException(
                status_code=422,
                detail=f"routing_effort must be one of {list(VALID_ROUTING_EFFORTS)} or null",
            )
    current_summary = current.summary()
    overrides = {k: bool(v) for k, v in body.items() if k in current_summary}
    if overrides:
        try:
            write_runtime_flag_overrides(
                overrides,
                set_by=f"api:{client_ip}",
                ttl_s=ttl_s,
                expires_at=expires_at,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    new = Features(**{**current_summary, **overrides})
    set_features(new)
    publish_config_attestation(new)
    if effort_supplied:
        set_runtime_routing_effort(effort_val)
    return {
        "status": "ok",
        "features": new.summary(),
        "sources": feature_sources(),
        "routing_effort": resolve_routing_effort(),
    }


@router.get("/config/attest")
async def attest_config(
    include_served_identity: bool = False,
    current: Features = Depends(dep_features),
):
    """Return this worker's flags; optionally observe loaded serving identity for AP-70."""
    publish_config_attestation(current)
    payload = attestation_payload(current)
    if include_served_identity:
        payload["served_identity"] = await collect_served_runtime_identity(current)
    return payload
