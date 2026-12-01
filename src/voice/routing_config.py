"""Configuration-driven voice cognition target resolution (CS-17).

The default voice cognition target is ``architect_critic`` (per KVU-11 and
ARCHSWAP-20260927), resolved dynamically against stack priors, server URLs,
and registry metadata so operator selection (e.g. moving to 35B-A3B after
CS-12) is purely a configuration change with zero code edits.

Unknown, retired, non-serving, or unconfigured targets fail closed with
``VoiceRoutingConfigError`` rather than silently falling back to another role.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse

import yaml

from src.registry.stack_priors import (
    DEFAULT_OUTPUT as DEFAULT_STACK_PRIORS_PATH,
    live_stack_role_records,
    stack_prior_primary_port,
    stack_prior_serving,
    stack_prior_serving_ports,
    stack_prior_serving_url_value,
)
from src.roles import Role


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VOICE_ROUTING_CONFIG_PATH = REPO_ROOT / "orchestration" / "voice_routing.yaml"
DEFAULT_VOICE_COGNITION_TARGET = Role.ARCHITECT_CRITIC.value
DEFAULT_VOICE_MAX_TOKENS = 2048

VOICE_COGNITION_TARGET_ENV = "ORCHESTRATOR_VOICE_COGNITION_TARGET"
VOICE_ROUTING_CONFIG_PATH_ENV = "ORCHESTRATOR_VOICE_ROUTING_CONFIG"

_ROLE_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class VoiceRoutingConfigError(ValueError):
    """Raised when voice cognition routing config or target resolution fails closed."""


@dataclass(frozen=True)
class VoiceRoutingConfig:
    """Typed declarative voice-routing configuration."""

    cognition_target: str = DEFAULT_VOICE_COGNITION_TARGET
    max_tokens: int = DEFAULT_VOICE_MAX_TOKENS
    config_path: Path | None = None
    source: str = "default"


@dataclass(frozen=True)
class VoiceCognitionRoute:
    """Resolved voice cognition target role and endpoint metadata."""

    role: str
    canonical_role: str
    endpoint: str
    server_url: str
    port: int | None
    ports: tuple[int, ...]
    server_role: str | None = None
    model_id: str | None = None
    model_name: str | None = None
    timeout_s: int = 600
    max_tokens: int = DEFAULT_VOICE_MAX_TOKENS
    source: str = "default"
    endpoint_source: str = "stack_priors"

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "canonical_role": self.canonical_role,
            "endpoint": self.endpoint,
            "server_url": self.server_url,
            "port": self.port,
            "ports": list(self.ports),
            "server_role": self.server_role,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "timeout_s": self.timeout_s,
            "max_tokens": self.max_tokens,
            "source": self.source,
            "endpoint_source": self.endpoint_source,
        }


def _validate_role_token(raw: Any, *, origin: str) -> str:
    if isinstance(raw, Role):
        raw = raw.value
    if not isinstance(raw, str):
        raise VoiceRoutingConfigError(
            f"{origin} must be a role string, got {type(raw).__name__}"
        )
    if not raw or raw != raw.strip():
        raise VoiceRoutingConfigError(
            f"{origin} must be a non-empty role string without surrounding whitespace"
        )
    if not _ROLE_TOKEN_RE.match(raw):
        raise VoiceRoutingConfigError(
            f"{origin} contains invalid role characters: {raw!r}"
        )
    return raw


def _validate_max_tokens(raw: Any, *, origin: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise VoiceRoutingConfigError(
            f"{origin} must be a positive integer, got {raw!r}"
        )
    return raw


def load_voice_routing_config(
    config_path: Path | str | None = None,
) -> VoiceRoutingConfig:
    """Load voice-routing configuration from YAML, failing closed on invalid input."""
    explicit_path = config_path is not None
    if config_path is not None:
        resolved_path = Path(config_path)
    elif VOICE_ROUTING_CONFIG_PATH_ENV in os.environ:
        env_path = os.environ[VOICE_ROUTING_CONFIG_PATH_ENV]
        if not isinstance(env_path, str) or not env_path.strip():
            raise VoiceRoutingConfigError(
                f"{VOICE_ROUTING_CONFIG_PATH_ENV} must not be blank"
            )
        explicit_path = True
        resolved_path = Path(env_path.strip())
    else:
        resolved_path = DEFAULT_VOICE_ROUTING_CONFIG_PATH

    if not resolved_path.exists():
        if explicit_path:
            raise VoiceRoutingConfigError(
                f"Voice routing config file not found: {resolved_path}"
            )
        return VoiceRoutingConfig(
            cognition_target=DEFAULT_VOICE_COGNITION_TARGET,
            max_tokens=DEFAULT_VOICE_MAX_TOKENS,
            config_path=None,
            source="default",
        )

    try:
        loaded = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise VoiceRoutingConfigError(
            f"Failed to load voice routing config {resolved_path}: {exc}"
        ) from exc

    if not isinstance(loaded, dict):
        raise VoiceRoutingConfigError(
            f"Voice routing config {resolved_path} must parse to a YAML mapping"
        )

    section = loaded.get("voice_routing", loaded)
    if "voice_routing" in loaded and not isinstance(loaded["voice_routing"], dict):
        raise VoiceRoutingConfigError(
            f"Voice routing config {resolved_path} 'voice_routing' must be a mapping"
        )

    if "cognition_target" not in section:
        raise VoiceRoutingConfigError(
            f"Voice routing config {resolved_path} is missing 'cognition_target'"
        )
    target = _validate_role_token(
        section["cognition_target"],
        origin=f"{resolved_path}:cognition_target",
    )
    max_tokens = DEFAULT_VOICE_MAX_TOKENS
    if "max_tokens" in section and section["max_tokens"] is not None:
        max_tokens = _validate_max_tokens(
            section["max_tokens"],
            origin=f"{resolved_path}:max_tokens",
        )

    return VoiceRoutingConfig(
        cognition_target=target,
        max_tokens=max_tokens,
        config_path=resolved_path,
        source="config_file",
    )


def parse_server_url_endpoints(server_url: str) -> tuple[str, tuple[int, ...]]:
    """Parse an orchestrator server_urls entry into primary endpoint + ports."""
    if not isinstance(server_url, str) or not server_url.strip():
        raise VoiceRoutingConfigError("Voice target server URL must be a non-empty string")

    cleaned_urls: list[str] = []
    ports: list[int] = []
    for raw_part in server_url.split(","):
        part = raw_part.strip()
        if part.startswith("full:"):
            part = part[len("full:") :].strip()
        if not part:
            raise VoiceRoutingConfigError(
                f"Voice target server URL contains an empty entry: {server_url!r}"
            )
        parsed = urlparse(part)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise VoiceRoutingConfigError(
                f"Voice target server URL must be an http(s) URL: {part!r}"
            )
        try:
            port = parsed.port
        except ValueError as exc:
            raise VoiceRoutingConfigError(
                f"Voice target server URL has an invalid port: {part!r}"
            ) from exc
        if port is not None and port not in ports:
            ports.append(port)
        cleaned_urls.append(part)

    if not cleaned_urls:
        raise VoiceRoutingConfigError(
            f"Voice target server URL resolved zero endpoints: {server_url!r}"
        )
    return cleaned_urls[0], tuple(ports)


def _lookup_registry_role(registry: Any, role_name: str, canonical_role: str) -> Any | None:
    if registry is None:
        return None
    get_role = getattr(registry, "get_role", None)
    if callable(get_role):
        for candidate in dict.fromkeys((role_name, canonical_role)):
            try:
                found = get_role(candidate)
            except KeyError:
                continue
            except Exception:
                continue
            if found is not None:
                return found
    return None


def _check_not_retired_or_non_serving(
    role_name: str,
    canonical_role: str,
    *,
    registry: Any | None,
) -> None:
    canonical = Role.from_string(role_name)
    if canonical is Role.THINKING_REASONING:
        raise VoiceRoutingConfigError(
            f"Voice cognition target role {role_name!r} is retired and cannot serve"
        )

    raw = getattr(registry, "_raw", None) if registry is not None else None
    if isinstance(raw, dict):
        deprecated_models = raw.get("deprecated_models")
        if isinstance(deprecated_models, dict) and (
            role_name in deprecated_models or canonical_role in deprecated_models
        ):
            raise VoiceRoutingConfigError(
                f"Voice cognition target role {role_name!r} is deprecated"
            )
        roles_raw = raw.get("roles")
        if isinstance(roles_raw, dict):
            for candidate in dict.fromkeys((role_name, canonical_role)):
                entry = roles_raw.get(candidate)
                if isinstance(entry, dict) and entry.get("deprecated") is True:
                    raise VoiceRoutingConfigError(
                        f"Voice cognition target role {role_name!r} is deprecated"
                    )

    role_cfg = _lookup_registry_role(registry, role_name, canonical_role)
    if role_cfg is not None:
        tier = getattr(role_cfg, "tier", None)
        if str(tier).upper() == "D":
            raise VoiceRoutingConfigError(
                f"Voice cognition target role {role_name!r} is a draft role (Tier D), not a serving target"
            )


def _resolve_timeout(role_name: str, cfg: Any | None) -> int:
    timeouts = getattr(cfg, "timeouts", None) if cfg is not None else None
    for_role = getattr(timeouts, "for_role", None)
    if callable(for_role):
        try:
            value = int(for_role(role_name))
            if value > 0:
                return value
        except Exception:
            pass
    try:
        from src.api.routes.chat_utils import role_timeout_for

        value = int(role_timeout_for(role_name))
        if value > 0:
            return value
    except Exception:
        pass
    return 600


def resolve_voice_cognition_target(
    override: str | Role | None = None,
    *,
    config: Any | None = None,
    registry: Any | None = None,
    server_urls: Mapping[str, str] | None = None,
    priors_path: Path | None = None,
    config_path: Path | str | None = None,
) -> VoiceCognitionRoute:
    """Resolve and validate the configured voice cognition target role and endpoint.

    Target role precedence (highest first):
      1. Explicit ``override`` argument
      2. ``ORCHESTRATOR_VOICE_COGNITION_TARGET`` environment variable
      3. Explicit ``config_path`` or ``ORCHESTRATOR_VOICE_ROUTING_CONFIG`` YAML
      4. ``config.voice.cognition_target`` (when ``config`` is supplied)
      5. ``orchestration/voice_routing.yaml`` (defaults to ``architect_critic``)

    Raises ``VoiceRoutingConfigError`` (fail-closed) when the target role is
    unknown, retired, draft-only, or lacks a valid configured serving endpoint.
    """
    cfg = config
    if cfg is None:
        try:
            from src.config import get_config

            cfg = get_config()
        except Exception:
            cfg = None

    file_cfg: VoiceRoutingConfig | None = None
    explicit_file_requested = (
        config_path is not None or VOICE_ROUTING_CONFIG_PATH_ENV in os.environ
    )

    def _get_file_cfg() -> VoiceRoutingConfig:
        nonlocal file_cfg
        if file_cfg is None:
            file_cfg = load_voice_routing_config(config_path)
        return file_cfg

    cfg_voice = getattr(cfg, "voice", None) if cfg is not None else None
    max_tokens = DEFAULT_VOICE_MAX_TOKENS
    if cfg_voice is not None and getattr(cfg_voice, "max_tokens", None) is not None:
        max_tokens = _validate_max_tokens(
            cfg_voice.max_tokens, origin="config.voice.max_tokens"
        )

    if override is not None:
        role_name = _validate_role_token(override, origin="voice cognition override")
        source = "override"
        if explicit_file_requested:
            max_tokens = _get_file_cfg().max_tokens
    elif VOICE_COGNITION_TARGET_ENV in os.environ:
        role_name = _validate_role_token(
            os.environ[VOICE_COGNITION_TARGET_ENV],
            origin=VOICE_COGNITION_TARGET_ENV,
        )
        source = "env"
        if explicit_file_requested:
            max_tokens = _get_file_cfg().max_tokens
    elif explicit_file_requested:
        loaded = _get_file_cfg()
        role_name = loaded.cognition_target
        max_tokens = loaded.max_tokens
        source = loaded.source
    elif config is not None and cfg_voice is not None and getattr(
        cfg_voice, "cognition_target", None
    ) is not None:
        role_name = _validate_role_token(
            cfg_voice.cognition_target,
            origin="config.voice.cognition_target",
        )
        source = "config"
    else:
        loaded = _get_file_cfg()
        role_name = loaded.cognition_target
        max_tokens = loaded.max_tokens
        source = loaded.source

    canonical_enum = Role.from_string(role_name)
    canonical_role = canonical_enum.value if canonical_enum is not None else role_name

    _check_not_retired_or_non_serving(role_name, canonical_role, registry=registry)

    effective_priors_path = (
        Path(priors_path) if priors_path is not None else DEFAULT_STACK_PRIORS_PATH
    )
    priors_records = live_stack_role_records(effective_priors_path)
    prior_record = priors_records.get(role_name)
    if prior_record is None and canonical_role != role_name:
        prior_record = priors_records.get(canonical_role)

    explicit_server_urls = server_urls is not None
    if server_urls is not None:
        urls_map = dict(server_urls)
    else:
        cfg_server_urls = getattr(cfg, "server_urls", None) if cfg is not None else None
        as_dict = getattr(cfg_server_urls, "as_dict", None)
        if callable(as_dict):
            urls_map = dict(as_dict())
        elif isinstance(cfg_server_urls, Mapping):
            urls_map = dict(cfg_server_urls)
        else:
            urls_map = {}

    server_url: str | None = None
    endpoint_source = "stack_priors"

    if explicit_server_urls:
        if role_name in urls_map:
            server_url = urls_map[role_name]
            endpoint_source = "server_urls"
        elif canonical_role in urls_map and prior_record is None:
            server_url = urls_map[canonical_role]
            endpoint_source = "server_urls"
        elif canonical_role in urls_map and role_name not in priors_records:
            server_url = urls_map[canonical_role]
            endpoint_source = "server_urls"
    else:
        for env_key in dict.fromkeys(
            (
                f"ORCHESTRATOR_SERVER_URLS_{role_name.upper()}",
                f"ORCHESTRATOR_SERVER_URLS_{canonical_role.upper()}",
            )
        ):
            if env_key in os.environ:
                env_val = os.environ[env_key]
                if not env_val.strip():
                    raise VoiceRoutingConfigError(
                        f"{env_key} must not be blank for voice cognition target {role_name!r}"
                    )
                server_url = env_val.strip()
                endpoint_source = "env"
                break

        if server_url is None and priors_path is not None and prior_record is not None:
            prior_url = stack_prior_serving_url_value(stack_prior_serving(prior_record))
            if prior_url:
                server_url = prior_url
                endpoint_source = "stack_priors"

        if server_url is None:
            if role_name in urls_map and urls_map[role_name]:
                server_url = urls_map[role_name]
                endpoint_source = "server_urls"
            elif prior_record is not None:
                prior_url = stack_prior_serving_url_value(stack_prior_serving(prior_record))
                if prior_url:
                    server_url = prior_url
                    endpoint_source = "stack_priors"
            elif canonical_role in urls_map and urls_map[canonical_role]:
                server_url = urls_map[canonical_role]
                endpoint_source = "server_urls"

    known_serving_role = (
        prior_record is not None
        or (server_url is not None and (role_name in urls_map or canonical_role in urls_map))
    )
    if not known_serving_role or not server_url:
        available = sorted(set(priors_records.keys()) | set(urls_map.keys()))
        raise VoiceRoutingConfigError(
            f"Unknown or unconfigured voice cognition target role {role_name!r}; "
            f"available serving roles: {', '.join(available) or 'none'}"
        )

    endpoint, parsed_ports = parse_server_url_endpoints(server_url)

    serving_block = stack_prior_serving(prior_record) if prior_record is not None else {}
    ports = parsed_ports or tuple(stack_prior_serving_ports(serving_block))
    port = ports[0] if ports else stack_prior_primary_port(serving_block)

    model_id = (
        prior_record.get("model_id")
        if isinstance(prior_record, dict) and isinstance(prior_record.get("model_id"), str)
        else None
    )
    model_name: str | None = None
    role_cfg = _lookup_registry_role(registry, role_name, canonical_role)
    if role_cfg is not None:
        model_obj = getattr(role_cfg, "model", None)
        raw_model_name = getattr(model_obj, "name", None)
        if isinstance(raw_model_name, str) and raw_model_name.strip():
            model_name = raw_model_name.strip()
    if model_name is None and isinstance(prior_record, dict):
        display_name = prior_record.get("display_name")
        if isinstance(display_name, str) and display_name.strip():
            model_name = display_name.strip()

    server_role = (
        serving_block.get("server_role")
        if isinstance(serving_block.get("server_role"), str)
        else None
    )
    timeout_s = _resolve_timeout(role_name, cfg)

    return VoiceCognitionRoute(
        role=role_name,
        canonical_role=canonical_role,
        endpoint=endpoint,
        server_url=server_url,
        port=port,
        ports=ports,
        server_role=server_role,
        model_id=model_id,
        model_name=model_name,
        timeout_s=timeout_s,
        max_tokens=max_tokens,
        source=source,
        endpoint_source=endpoint_source,
    )
