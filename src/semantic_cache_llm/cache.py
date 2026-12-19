"""Bounded, in-process cache for explicitly scoped LLM responses."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from json import dumps
from math import fsum, isfinite, sqrt
from threading import Lock
from time import monotonic

from .embedding import Embedder

_MAX_PROMPT_CHARS = 16_384
_MAX_SCOPE_CHARS = 128


@dataclass(frozen=True, slots=True)
class CacheScope:
    """Reuse boundary owned and populated by the application."""

    tenant: str
    model: str
    namespace: str
    config_digest: str

    @classmethod
    def from_request(
        cls,
        *,
        tenant: str,
        model: str,
        namespace: str,
        system_prompt: str = "",
        settings: Mapping[str, object] | None = None,
    ) -> CacheScope:
        """Hash system instructions and canonical JSON generation settings."""
        for field, value in (("tenant", tenant), ("model", model), ("namespace", namespace)):
            if not value.strip() or len(value) > _MAX_SCOPE_CHARS:
                raise ValueError(f"{field} must contain 1 to {_MAX_SCOPE_CHARS} characters")
        if settings is not None and any(not isinstance(key, str) for key in settings):
            raise ValueError("settings keys must be strings")
        encoded = dumps(
            [system_prompt, dict(settings or {})],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return cls(tenant, model, namespace, sha256(encoded.encode()).hexdigest())


class CacheMode(StrEnum):
    SEMANTIC = "semantic"
    EXACT_ONLY = "exact_only"
    BYPASS = "bypass"


class CacheStatus(StrEnum):
    EXACT_HIT = "exact_hit"
    SEMANTIC_HIT = "semantic_hit"
    MISS = "miss"
    BYPASS = "bypass"


@dataclass(frozen=True, slots=True)
class CacheResult:
    response: str
    status: CacheStatus
    similarity: float | None = None


@dataclass(frozen=True, slots=True)
class CacheMetrics:
    exact_hits: int
    semantic_hits: int
    misses: int
    bypasses: int
    evictions: int
    expirations: int
    entries: int

    @property
    def hit_rate(self) -> float:
        hits = self.exact_hits + self.semantic_hits
        lookups = hits + self.misses
        return hits / lookups if lookups else 0.0


@dataclass(slots=True)
class _Entry:
    response: str
    expires_at: float
    vector: tuple[float, ...] | None


_Key = tuple[CacheScope, CacheMode, str]


class SemanticCache:
    """An in-memory exact cache with opt-in nearest-neighbor reuse."""

    def __init__(
        self,
        embedder: Embedder,
        *,
        threshold: float = 0.92,
        ttl_seconds: float = 300.0,
        capacity: int = 256,
        max_response_chars: int = 16_384,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be greater than zero and at most one")
        if not isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be finite and positive")
        if capacity < 1 or max_response_chars < 1:
            raise ValueError("capacity and max_response_chars must be positive")
        if not 1 <= embedder.dimension <= 4096:
            raise ValueError("embedding dimension must be between 1 and 4096")

        self._embedder = embedder
        self._dimension = embedder.dimension
        self._threshold = threshold
        self._ttl = ttl_seconds
        self._capacity = capacity
        self._max_response_chars = max_response_chars
        self._clock = clock
        self._entries: OrderedDict[_Key, _Entry] = OrderedDict()
        self._lock = Lock()
        self._counts = dict.fromkeys(CacheStatus, 0)
        self._evictions = 0
        self._expirations = 0

    def complete(
        self,
        scope: CacheScope,
        prompt: str,
        generate: Callable[[str], str],
        *,
        mode: CacheMode = CacheMode.EXACT_ONLY,
    ) -> CacheResult:
        """Return a cached completion or call the supplied generator."""
        mode = CacheMode(mode)
        if not prompt.strip() or len(prompt) > _MAX_PROMPT_CHARS:
            raise ValueError(f"prompt must contain 1 to {_MAX_PROMPT_CHARS} characters")
        if mode is CacheMode.BYPASS:
            with self._lock:
                self._counts[CacheStatus.BYPASS] += 1
            return CacheResult(generate(prompt), CacheStatus.BYPASS)

        key = (scope, mode, sha256(prompt.encode()).hexdigest())
        with self._lock:
            self._prune(self._clock())
            hit = self._exact_result(key)
            if hit is not None:
                return hit

        vector = self._normalize(prompt) if mode is CacheMode.SEMANTIC else None
        with self._lock:
            self._prune(self._clock())
            hit = self._exact_result(key)
            if hit is not None:
                return hit
            if vector is not None:
                hit = self._nearest_result(scope, vector)
                if hit is not None:
                    return hit
            self._counts[CacheStatus.MISS] += 1

        response = generate(prompt)
        if len(response) <= self._max_response_chars:
            with self._lock:
                now = self._clock()
                self._prune(now)
                if key not in self._entries:
                    self._entries[key] = _Entry(response, now + self._ttl, vector)
                    if len(self._entries) > self._capacity:
                        self._entries.popitem(last=False)
                        self._evictions += 1
        return CacheResult(response, CacheStatus.MISS)

    def metrics(self) -> CacheMetrics:
        """Return a coherent snapshot of counters and live entry count."""
        with self._lock:
            self._prune(self._clock())
            return CacheMetrics(
                exact_hits=self._counts[CacheStatus.EXACT_HIT],
                semantic_hits=self._counts[CacheStatus.SEMANTIC_HIT],
                misses=self._counts[CacheStatus.MISS],
                bypasses=self._counts[CacheStatus.BYPASS],
                evictions=self._evictions,
                expirations=self._expirations,
                entries=len(self._entries),
            )

    def _exact_result(self, key: _Key) -> CacheResult | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        self._counts[CacheStatus.EXACT_HIT] += 1
        return CacheResult(entry.response, CacheStatus.EXACT_HIT, 1.0)

    def _nearest_result(self, scope: CacheScope, vector: tuple[float, ...]) -> CacheResult | None:
        best_key = None
        best_score = self._threshold
        # Iteration is oldest to newest. Equally close matches prefer the most recently used.
        for candidate_key, entry in self._entries.items():
            if candidate_key[0] != scope or entry.vector is None:
                continue
            if vector == entry.vector:
                score = 1.0
            else:
                product = fsum(a * b for a, b in zip(vector, entry.vector, strict=True))
                score = max(-1.0, min(1.0, product))
            if score >= best_score:
                best_key, best_score = candidate_key, score

        if best_key is None:
            return None
        self._entries.move_to_end(best_key)
        self._counts[CacheStatus.SEMANTIC_HIT] += 1
        return CacheResult(self._entries[best_key].response, CacheStatus.SEMANTIC_HIT, best_score)

    def _normalize(self, prompt: str) -> tuple[float, ...] | None:
        values = self._embedder.encode(prompt)
        if len(values) != self._dimension or not all(isfinite(value) for value in values):
            raise ValueError("embedder must return a finite vector of the configured dimension")
        scale = max(abs(value) for value in values)
        if not scale:
            return None
        scaled = tuple(value / scale for value in values)
        length = sqrt(fsum(value * value for value in scaled))
        return tuple(value / length for value in scaled)

    def _prune(self, now: float) -> None:
        expired = [key for key, entry in self._entries.items() if entry.expires_at <= now]
        for key in expired:
            del self._entries[key]
        self._expirations += len(expired)
