"""Offline-testable lifecycle contract for the exclusive ROCm1 drawer slot."""

from __future__ import annotations

import asyncio
import base64
import binascii
import math
import re
import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from io import BytesIO
from statistics import median
from types import MappingProxyType
from typing import Any, Literal, Protocol, get_args

from src.api.a2ui_preference_capture import A2UIFrame, A2UIValidationError, validate_a2ui_frame

DrawerState = Literal["cold", "warming", "warm", "evicting"]
DrawerTenant = Literal["worker_vision", "ernie_image_turbo"]
VoiceLayout = Literal["option_a_pure_cpu", "option_b_gpu_qwentts"]
DrainCallback = Callable[[], Awaitable[bool]]
LatencyPhase = Literal["cold_start", "warm"]

DEFAULT_VOICE_LAYOUT: VoiceLayout = "option_a_pure_cpu"
TTS_VRAM_RESERVATION_GIB = MappingProxyType({"option_a_pure_cpu": 0.0, "option_b_gpu_qwentts": 2.4})
_IMAGE_SHAPE = {"width": 1024, "height": 1024, "steps": 8}
_IMAGE_FORMATS = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
_MAX_IMAGE_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class DrawerPlacement:
    device_index: int = 1
    port: int = 8083
    hip_visible_devices: str = "1"

    def __post_init__(self) -> None:
        if self.device_index != 1 or self.port != 8083 or self.hip_visible_devices != "1":
            raise ValueError('drawer placement requires ROCm1 :8083 and HIP_VISIBLE_DEVICES="1"')

    @property
    def env(self) -> dict[str, str]:
        return {"HIP_VISIBLE_DEVICES": self.hip_visible_devices}


class DrawerBackend(Protocol):
    """Managed slot adapter. Load claims the exclusive slot at placement or raises.

    A failed or cancelled load must release any partial allocation. Unload must
    be retryable after failure and may only perform a graceful stop.
    """

    async def load(self, tenant: DrawerTenant, placement: DrawerPlacement) -> None: ...

    async def invoke(self, tenant: DrawerTenant, payload: dict[str, Any]) -> Any: ...

    async def unload(self, tenant: DrawerTenant) -> None: ...


class DrawerUnavailableError(RuntimeError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.detail: dict[str, Any] = {"reason": reason}


class VramBudgetError(DrawerUnavailableError):
    def __init__(
        self,
        *,
        free_vram_gib: float,
        model_need_gib: float,
        headroom_gib: float,
        tts_reservation_gib: float,
    ) -> None:
        super().__init__("insufficient_vram")
        self.detail.update(
            free_vram_gib=free_vram_gib,
            model_need_gib=model_need_gib,
            headroom_gib=headroom_gib,
            tts_reservation_gib=tts_reservation_gib,
            required_vram_gib=model_need_gib + headroom_gib + tts_reservation_gib,
        )


class DrawerDrainError(DrawerUnavailableError):
    force_kill_used = False

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.detail["force_kill_used"] = self.force_kill_used


@dataclass(frozen=True)
class EvictionResult:
    evicted: bool
    force_kill_used: bool = False


def image_a2ui_frame(image: bytes | str, *, component_id: str = "drawer-image") -> A2UIFrame:
    """Validate raster bytes or plain base64 and return an allowlisted card."""
    from PIL import Image

    if not re.fullmatch(r"[a-zA-Z0-9_-]+", component_id):
        raise A2UIValidationError("invalid image component id")
    try:
        if isinstance(image, str) and len(image) <= 4 * ((_MAX_IMAGE_BYTES + 2) // 3):
            image = base64.b64decode(image.encode("ascii"), validate=True)
        if not isinstance(image, bytes) or not 0 < len(image) <= _MAX_IMAGE_BYTES:
            raise A2UIValidationError("invalid image reference or size")
        with Image.open(BytesIO(image), formats=tuple(_IMAGE_FORMATS)) as raster:
            width, height = raster.size
            if not (0 < width <= _IMAGE_SHAPE["width"] and 0 < height <= _IMAGE_SHAPE["height"]):
                raise A2UIValidationError("invalid image dimensions")
            mime_type = _IMAGE_FORMATS[raster.format]
            raster.load()
    except (binascii.Error, UnicodeEncodeError, OSError, Image.DecompressionBombError) as exc:
        raise A2UIValidationError("invalid raster image") from exc

    return validate_a2ui_frame(
        A2UIFrame(
            component="card",
            component_id=component_id,
            props={
                "image": {
                    "media_type": mime_type,
                    "width": width,
                    "height": height,
                    "base64": base64.b64encode(image).decode("ascii"),
                }
            },
        )
    )


class MultimodalDrawer:
    def __init__(
        self,
        *,
        backend: DrawerBackend | None = None,
        query_free_vram_gib: Callable[[], float] | None = None,
        model_need_gib: Mapping[DrawerTenant, float] | None = None,
        headroom_gib: float = 0.0,
        voice_layout: VoiceLayout = DEFAULT_VOICE_LAYOUT,
        drain_callback: DrainCallback | None = None,
        drain_timeout_s: float = 30.0,
        device_index: int = 1,
        port: int = 8083,
        hip_visible_devices: str = "1",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._placement = DrawerPlacement(device_index, port, hip_visible_devices)
        self._backend = backend
        self._query_free_vram_gib = query_free_vram_gib
        self._model_need_gib = dict(model_need_gib or {})
        if any(not math.isfinite(value) or value < 0 for value in self._model_need_gib.values()):
            raise ValueError("invalid model VRAM budget")
        if not math.isfinite(headroom_gib) or headroom_gib < 0:
            raise ValueError("invalid VRAM headroom")
        if not math.isfinite(drain_timeout_s) or drain_timeout_s <= 0:
            raise ValueError("invalid drain timeout")
        self._headroom_gib = headroom_gib
        self._tts_reservation_gib = TTS_VRAM_RESERVATION_GIB[voice_layout]
        self._voice_layout = voice_layout
        self._drain_callback = drain_callback
        self._drain_timeout_s = drain_timeout_s
        self._clock = clock
        self._lock = asyncio.Lock()
        self._state: DrawerState = "cold"
        self._active_tenant: DrawerTenant | None = None
        self._latencies: dict[tuple[DrawerTenant, LatencyPhase, str], deque[float]] = defaultdict(
            lambda: deque(maxlen=1024)
        )

    def status(self) -> dict[str, Any]:
        stats = {"cold_start": [], "warm": []}
        for (tenant, phase, shape), samples in sorted(self._latencies.items()):
            ordered = sorted(samples)
            stats[phase].append(
                {
                    "tenant": tenant,
                    "shape": shape,
                    "n": len(ordered),
                    "median_ms": median(ordered),
                    "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1],
                }
            )
        return {
            "state": self._state,
            "active_tenant": self._active_tenant,
            "voice_layout": self._voice_layout,
            "tts_reservation_gib": self._tts_reservation_gib,
            "latency_stats": stats,
        }

    def _check_vram(self, tenant: DrawerTenant) -> None:
        if self._query_free_vram_gib is None or tenant not in self._model_need_gib:
            raise DrawerUnavailableError("vram_budget_unconfigured")
        try:
            free = self._query_free_vram_gib()
        except OSError as exc:
            raise DrawerUnavailableError("vram_query_unavailable") from exc
        if not math.isfinite(free) or free < 0:
            raise DrawerUnavailableError("vram_query_unavailable")
        model_need = self._model_need_gib[tenant]
        if free < model_need + self._headroom_gib + self._tts_reservation_gib:
            raise VramBudgetError(
                free_vram_gib=free,
                model_need_gib=model_need,
                headroom_gib=self._headroom_gib,
                tts_reservation_gib=self._tts_reservation_gib,
            )

    async def _evict(
        self, backend: DrawerBackend, drain_callback: DrainCallback | None
    ) -> EvictionResult:
        tenant = self._active_tenant
        if tenant is None:
            return EvictionResult(evicted=False)
        if drain_callback is None:
            raise DrawerDrainError("drain_callback_unconfigured")
        previous_state = self._state
        self._state = "evicting"
        drained = False
        try:
            async with asyncio.timeout(self._drain_timeout_s) as timeout:
                confirmed = await drain_callback()
            if timeout.expired():
                raise DrawerDrainError("drain_timeout")
            if confirmed is not True:
                raise DrawerDrainError("drain_not_confirmed")
            drained = True
        except TimeoutError as exc:
            raise DrawerDrainError("drain_timeout") from exc
        finally:
            if not drained:
                self._state = previous_state

        # A failed unload may leave a partially stopped backend. Keep the slot
        # in evicting so any retry drains and unloads before serving again.
        await backend.unload(tenant)
        self._active_tenant = None
        self._state = "cold"
        return EvictionResult(evicted=True)

    async def evict_active_tenant(
        self, *, drain_callback: DrainCallback | None = None
    ) -> EvictionResult:
        if self._backend is None:
            return EvictionResult(evicted=False)
        try:
            async with asyncio.timeout(self._drain_timeout_s):
                await self._lock.acquire()
        except TimeoutError as exc:
            raise DrawerDrainError("drain_timeout") from exc
        try:
            return await self._evict(self._backend, drain_callback or self._drain_callback)
        finally:
            self._lock.release()

    async def invoke(
        self,
        tenant: DrawerTenant,
        payload: dict[str, Any],
        *,
        shape: str | None = None,
    ) -> Any:
        if tenant not in get_args(DrawerTenant):
            raise ValueError("unknown drawer tenant")
        if self._backend is None:
            raise DrawerUnavailableError("drawer_backend_unconfigured")
        if tenant == "ernie_image_turbo":
            payload = {**payload, **_IMAGE_SHAPE}
            shape = "1024x1024/8-step"
        shape = shape or "vision"
        async with self._lock:
            started = self._clock()
            cold = self._state != "warm" or tenant != self._active_tenant
            if cold:
                await self._evict(self._backend, self._drain_callback)
                self._check_vram(tenant)
                self._state = "warming"
                try:
                    await self._backend.load(tenant, self._placement)
                except (Exception, asyncio.CancelledError):
                    self._state = "cold"
                    raise
                self._active_tenant = tenant
                self._state = "warm"
            result = await self._backend.invoke(tenant, payload)
            if tenant == "ernie_image_turbo":
                result = image_a2ui_frame(result)
                image = result.props["image"]
                if (image["width"], image["height"]) != (1024, 1024):
                    raise A2UIValidationError("ERNIE output must be 1024x1024")
            phase = "cold_start" if cold else "warm"
            self._latencies[tenant, phase, shape].append((self._clock() - started) * 1000)
            return result


# -- Managed ROCm1 :8083 HTTP backend ---------------------------------------------------

#: Conservative per-tenant weight budgets (GiB) used by the default drawer factory.
DEFAULT_MODEL_NEED_GIB = MappingProxyType({"worker_vision": 8.0, "ernie_image_turbo": 12.0})
_TENANT_PATHS = MappingProxyType(
    {"worker_vision": "/v1/chat/completions", "ernie_image_turbo": "/v1/images/generations"}
)


class ManagedRocm1DrawerBackend:
    """HTTP adapter for the exclusive ROCm1 drawer slot (``:8083``, HIP_VISIBLE_DEVICES=1).

    No network or subprocess activity happens at construction. The HTTP client
    (``http(method, url, json) -> dict``) and VRAM probe (``smi() -> str`` rocm-smi JSON)
    are injectable; the defaults only run when a request is actually made.
    """

    def __init__(
        self,
        *,
        placement: DrawerPlacement | None = None,
        http: Callable[[str, str, dict[str, Any] | None], dict[str, Any]] | None = None,
        smi: Callable[[], str] | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self.placement = placement or DrawerPlacement()
        self._http = http or self._urllib_http
        self._smi = smi or self._rocm_smi
        self._timeout_s = timeout_s
        self.loaded: DrawerTenant | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.placement.port}"

    def _urllib_http(self, method: str, url: str, body: dict[str, Any] | None) -> dict[str, Any]:
        import json as _json
        import urllib.request

        data = None if body is None else _json.dumps(body).encode()
        req = urllib.request.Request(
            url, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:  # noqa: S310
            return _json.loads(resp.read() or b"{}")

    def _rocm_smi(self) -> str:
        import os
        import subprocess

        env = {**os.environ, **self.placement.env}
        out = subprocess.run(  # noqa: S603
            ["rocm-smi", "-d", str(self.placement.device_index), "--showmeminfo", "vram", "--json"],
            capture_output=True, text=True, timeout=10, check=True, env=env,
        )
        return out.stdout

    def query_free_vram_gib(self) -> float:
        import json as _json

        try:
            data = _json.loads(self._smi())
            card = next(iter(data.values()))
            total = float(card["VRAM Total Memory (B)"])
            used = float(card["VRAM Total Used Memory (B)"])
        except (OSError, ValueError, KeyError, StopIteration, TypeError) as exc:
            raise OSError("rocm-smi VRAM probe failed") from exc
        return max(total - used, 0.0) / 2**30

    async def drain(self) -> bool:
        """Drain-preempt: ask the slot to finish in-flight work; True only if confirmed."""
        try:
            reply = await asyncio.to_thread(
                self._http, "POST", f"{self.base_url}/drain", {"preempt": True}
            )
        except OSError:
            return False
        return reply.get("drained") is True

    async def load(self, tenant: DrawerTenant, placement: DrawerPlacement) -> None:
        if placement != self.placement:
            raise DrawerUnavailableError("placement_mismatch")
        try:
            await asyncio.to_thread(
                self._http, "POST", f"{self.base_url}/models/load", {"tenant": tenant}
            )
        except OSError as exc:
            raise DrawerUnavailableError("drawer_backend_unreachable") from exc
        self.loaded = tenant

    async def invoke(self, tenant: DrawerTenant, payload: dict[str, Any]) -> Any:
        try:
            reply = await asyncio.to_thread(
                self._http, "POST", f"{self.base_url}{_TENANT_PATHS[tenant]}", payload
            )
        except OSError as exc:
            raise DrawerUnavailableError("drawer_backend_unreachable") from exc
        if tenant == "ernie_image_turbo":
            return reply.get("image") or (reply.get("data") or [{}])[0].get("b64_json", "")
        return reply

    async def unload(self, tenant: DrawerTenant) -> None:
        try:
            await asyncio.to_thread(
                self._http, "POST", f"{self.base_url}/models/unload", {"tenant": tenant}
            )
        except OSError as exc:
            raise DrawerUnavailableError("drawer_unload_failed") from exc
        self.loaded = None


def default_drawer() -> MultimodalDrawer:
    """Default factory: managed ROCm1 backend, Option A (0.0 GiB TTS reservation)."""
    backend = ManagedRocm1DrawerBackend()
    return MultimodalDrawer(
        backend=backend,
        query_free_vram_gib=backend.query_free_vram_gib,
        model_need_gib=DEFAULT_MODEL_NEED_GIB,
        drain_callback=backend.drain,
    )
