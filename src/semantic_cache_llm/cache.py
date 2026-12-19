"""Bounded, in-process cache for explicitly scoped LLM responses."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from json import dumps
from math import fsum, isfinite, sqrt
from threading import Lock, get_ident
from time import monotonic

from .embedding import Embedder

_MAX_PROMPT_CHARS = 16_384
_MAX_SCOPE_CHARS = 128
_MAX_SETTINGS_DEPTH = 32


def _validate_json_keys(value: object, depth: int = 0) -> None:
    if depth > _MAX_SETTINGS_DEPTH:
        raise ValueError("settings exceed maximum nesting depth")
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("settings keys must be strings")
        for child in value.values():
            _validate_json_keys(child, depth + 1)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _validate_json_keys(child, depth + 1)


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
        generation_settings = dict(settings or {})
        _validate_json_keys(generation_settings)
        encoded = dumps(
            [system_prompt, generation_settings],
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
    COALESCED = "coalesced"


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
    coalesced: int = 0

    @property
    def hit_rate(self) -> float:
        hits = self.exact_hits + self.semantic_hits
        lookups = hits + self.misses + self.coalesced
        return hits / lookups if lookups else 0.0


@dataclass(slots=True)
class _Entry:
    response: str
    vector: tuple[float, ...] | None


@dataclass(slots=True)
class _Flight:
    owner: int
    outcome: Future[CacheResult]


_Key = tuple[CacheScope, CacheMode, str]


def _generate_text(generate: Callable[[str], str], prompt: str) -> str:
    result = generate(prompt)
    if not isinstance(result, str):
        raise TypeError("generator must return a string")
    return result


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
        join_timeout_seconds: float = 30.0,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be greater than zero and at most one")
        if not isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be finite and positive")
        if not isfinite(join_timeout_seconds) or join_timeout_seconds <= 0:
            raise ValueError("join_timeout_seconds must be finite and positive")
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
        self._join_timeout = join_timeout_seconds
        self._clock = clock
        self._entries: OrderedDict[_Key, _Entry] = OrderedDict()
        self._expirations_by_key: OrderedDict[_Key, float] = OrderedDict()
        self._in_flight: dict[_Key, _Flight] = {}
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
            return CacheResult(_generate_text(generate, prompt), CacheStatus.BYPASS)

        key = (scope, mode, sha256(prompt.encode()).hexdigest())
        with self._lock:
            self._prune(self._clock())
            hit = self._exact_result(key)
            if hit is not None:
                return hit
            flight = self._in_flight.get(key)
            if flight is None:
                flight = _Flight(get_ident(), Future())
                self._in_flight[key] = flight
                lead = True
            else:
                lead = False

        if not lead:
            if flight.owner == get_ident():
                raise RuntimeError("a cache callback cannot join its own request")
            result = flight.outcome.result(timeout=self._join_timeout)
            with self._lock:
                self._counts[CacheStatus.COALESCED] += 1
            return CacheResult(result.response, CacheStatus.COALESCED, result.similarity)

        try:
            result = self._complete_miss(key, prompt, generate)
        except BaseException as exc:
            with self._lock:
                del self._in_flight[key]
                flight.outcome.set_exception(exc)
            raise
        else:
            with self._lock:
                del self._in_flight[key]
                flight.outcome.set_result(result)
            return result

    def _complete_miss(self, key: _Key, prompt: str, generate: Callable[[str], str]) -> CacheResult:
        scope, mode, _ = key
        vector = self._normalize(prompt) if mode is CacheMode.SEMANTIC else None
        with self._lock:
            self._prune(self._clock())
            if vector is not None:
                hit = self._nearest_result(scope, vector)
                if hit is not None:
                    return hit
            self._counts[CacheStatus.MISS] += 1

        response = _generate_text(generate, prompt)
        if len(response) <= self._max_response_chars:
            with self._lock:
                now = self._clock()
                self._prune(now)
                self._entries[key] = _Entry(response, vector)
                self._expirations_by_key[key] = now + self._ttl
                if len(self._entries) > self._capacity:
                    evicted_key, _ = self._entries.popitem(last=False)
                    del self._expirations_by_key[evicted_key]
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
                coalesced=self._counts[CacheStatus.COALESCED],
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
        values = tuple(self._embedder.encode(prompt))
        if len(values) != self._dimension or not all(isfinite(value) for value in values):
            raise ValueError("embedder must return a finite vector of the configured dimension")
        scale = max(abs(value) for value in values)
        if not scale:
            return None
        scaled = tuple(value / scale for value in values)
        length = sqrt(fsum(value * value for value in scaled))
        return tuple(value / length for value in scaled)

    def _prune(self, now: float) -> None:
        # Fixed TTL and monotonic insertion times keep deadlines in insertion order.
        while self._expirations_by_key:
            key, deadline = next(iter(self._expirations_by_key.items()))
            if deadline > now:
                break
            del self._expirations_by_key[key]
            del self._entries[key]
            self._expirations += 1
