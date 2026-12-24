"""Parse manifest-declared outbound origins for a future isolated runner."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from ipaddress import ip_address
from urllib.parse import urlsplit

_DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_LEGACY_IP_END = re.compile(r"(?:[0-9]+|0x[0-9a-f]*)")


@dataclass(frozen=True, order=True)
class OutboundOrigin:
    scheme: str
    host: str
    port: int


def _parse_origin(value: object) -> OutboundOrigin:
    if (
        not isinstance(value, str)
        or not value.isascii()
        or any(not 33 <= ord(char) <= 126 for char in value)
        or any(char in value for char in "\\%@?#*")
    ):
        raise ValueError("outbound URL must be an explicit ASCII HTTP(S) URL")
    try:
        url = urlsplit(value)
        host = url.hostname
        port = url.port
    except ValueError as exc:
        raise ValueError("invalid outbound URL authority") from exc

    if url.scheme not in {"http", "https"} or not host:
        raise ValueError("outbound URL requires an HTTP(S) scheme and host")
    authority = re.fullmatch(r"(\[[^\[\]]+\]|[^:\[\]]+)(?::([0-9]+))?", url.netloc)
    if authority is None or port == 0:
        raise ValueError("invalid outbound URL authority")

    try:
        address = ip_address(host)
    except ValueError:
        labels = host.split(".")
        if (
            url.netloc.startswith("[")
            or len(host) > 253
            or not all(_DNS_LABEL.fullmatch(label) for label in labels)
            or _LEGACY_IP_END.fullmatch(labels[-1])
        ):
            raise ValueError("outbound host must be an exact DNS name or IP address") from None
    else:
        if address.version == 6 and address.ipv4_mapped is not None:
            raise ValueError("use canonical IPv4 instead of an IPv4-mapped IPv6 address")
        host = address.compressed

    default_port = 443 if url.scheme == "https" else 80
    return OutboundOrigin(url.scheme, host, port if port is not None else default_port)


def parse_pier_allowlist(manifest: Mapping[str, object]) -> tuple[OutboundOrigin, ...]:
    """Read only [pier_allowlist]. Missing/disabled settings yield an empty plan."""
    if "pier_allowlist" not in manifest:
        return ()

    config = manifest["pier_allowlist"]
    if not isinstance(config, Mapping) or config.keys() - {"enabled", "outbound_urls"}:
        raise ValueError("pier_allowlist must be a table with only enabled and outbound_urls")
    enabled = config.get("enabled", False)
    urls = config.get("outbound_urls", [])
    if type(enabled) is not bool or not isinstance(urls, list):
        raise ValueError("pier_allowlist requires boolean enabled and a list of outbound_urls")
    if not enabled:
        if urls:
            raise ValueError("outbound_urls require pier_allowlist.enabled = true")
        return ()
    if manifest.get("allow_internet") is not False:
        raise ValueError("pier_allowlist requires explicit allow_internet = false")
    if not urls:
        raise ValueError("enabled pier_allowlist requires at least one outbound URL")
    return tuple(sorted({_parse_origin(url) for url in urls}))
