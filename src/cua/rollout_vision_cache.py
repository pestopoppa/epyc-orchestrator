# SPDX-License-Identifier: Apache-2.0
"""Per-rollout cache for immutable frozen-encoder outputs."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from time import perf_counter


class VisionMode(StrEnum):
    FAST = "fast"
    NATIVE = "native"
    DUAL = "dual"


@dataclass(frozen=True)
class VisionFeatures:
    """Serialized merged and pre-merger features with exact payload sizes."""

    merged: bytes
    pre_merger: bytes = b""

    def __post_init__(self) -> None:
        if not isinstance(self.merged, bytes) or not isinstance(self.pre_merger, bytes):
            raise TypeError("vision features must be immutable bytes")

    @property
    def nbytes(self) -> int:
        return len(self.merged) + len(self.pre_merger)


@dataclass
class _Timing:
    hits: int = 0
    misses: int = 0
    hit_seconds: float = 0.0
    miss_seconds: float = 0.0


@dataclass(frozen=True)
class VisionTiming:
    hits: int
    misses: int
    hit_seconds: float
    miss_seconds: float

    @property
    def mean_hit_seconds(self) -> float | None:
        return self.hit_seconds / self.hits if self.hits else None

    @property
    def mean_miss_seconds(self) -> float | None:
        return self.miss_seconds / self.misses if self.misses else None

    @property
    def mean_seconds(self) -> float | None:
        samples = self.hits + self.misses
        return (self.hit_seconds + self.miss_seconds) / samples if samples else None

    @property
    def cache_speedup(self) -> float | None:
        """Mean miss latency divided by mean hit latency."""
        hit = self.mean_hit_seconds
        miss = self.mean_miss_seconds
        return miss / hit if hit and miss is not None else None


class RolloutVisionCache:
    """Cache one rollout's encoded pixels across all routes, with serialized access.

    Pass canonical pixel bytes that distinguish shape and dtype. Callers attest
    that the encoder is frozen and change encoder_version whenever the weights,
    preprocessor, or execution settings change feature values.
    """

    def __init__(
        self,
        *,
        encoder_frozen: bool,
        max_entries: int = 32,
        max_bytes: int = 256 * 1024 * 1024,
        clock: Callable[[], float] = perf_counter,
    ) -> None:
        if encoder_frozen is not True:
            raise ValueError("vision caching requires a frozen encoder")
        if max_entries < 0 or max_bytes < 0:
            raise ValueError("cache limits must be nonnegative")
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._clock = clock
        self._entries: OrderedDict[tuple[str, str], VisionFeatures] = OrderedDict()
        self._current_bytes = 0
        self._evictions = 0
        self._evicted_bytes = 0
        self._timings = {mode: _Timing() for mode in VisionMode}

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def current_bytes(self) -> int:
        return self._current_bytes

    @property
    def evictions(self) -> int:
        return self._evictions

    @property
    def evicted_bytes(self) -> int:
        return self._evicted_bytes

    def get_or_encode(
        self,
        pixels: bytes,
        encoder_version: str,
        encode: Callable[[bytes], VisionFeatures],
        *,
        mode: VisionMode,
    ) -> VisionFeatures:
        timing = self._timings[VisionMode(mode)]
        started = self._clock()
        key = (sha256(pixels).hexdigest(), encoder_version)
        if key in self._entries:
            self._entries.move_to_end(key)
            timing.hits += 1
            timing.hit_seconds += self._clock() - started
            return self._entries[key]
        timing.misses += 1
        try:
            features = encode(pixels)
            if self._max_entries and self._max_bytes and features.nbytes <= self._max_bytes:
                while (
                    len(self._entries) >= self._max_entries
                    or self._current_bytes + features.nbytes > self._max_bytes
                ):
                    _, evicted = self._entries.popitem(last=False)
                    self._current_bytes -= evicted.nbytes
                    self._evictions += 1
                    self._evicted_bytes += evicted.nbytes
                self._entries[key] = features
                self._current_bytes += features.nbytes
            return features
        finally:
            timing.miss_seconds += self._clock() - started

    def timing(self, mode: VisionMode) -> VisionTiming:
        stats = self._timings[VisionMode(mode)]
        return VisionTiming(stats.hits, stats.misses, stats.hit_seconds, stats.miss_seconds)

    def speedup(
        self, mode: VisionMode, *, baseline: VisionMode = VisionMode.NATIVE
    ) -> float | None:
        """Ratio of observed mean vision lookup latencies between rollout modes."""
        baseline_time = self.timing(baseline).mean_seconds
        mode_time = self.timing(mode).mean_seconds
        return baseline_time / mode_time if mode_time and baseline_time is not None else None
