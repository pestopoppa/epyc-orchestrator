import pytest
from fastapi import HTTPException

from src.api.routes.passthrough import _require_local


class _Req:
    def __init__(self, host, headers=None):
        self.client = type("C", (), {"host": host})()
        self.headers = headers or {}


@pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
def test_loopback_direct_allowed(host):
    assert _require_local(_Req(host)) == host


@pytest.mark.parametrize("hdr", ["X-Forwarded-For", "forwarded", "X-REAL-IP", "Tailscale-User-Login",
                                 "tailscale-app-capabilities"])
def test_loopback_with_proxy_header_rejected(hdr):
    with pytest.raises(HTTPException) as e:
        _require_local(_Req("127.0.0.1", {hdr: "1.2.3.4"}))
    assert e.value.status_code == 403


def test_non_loopback_rejected():
    with pytest.raises(HTTPException) as e:
        _require_local(_Req("10.0.0.5"))
    assert e.value.status_code == 403
