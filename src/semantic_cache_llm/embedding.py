"""An embedding interface and a small offline implementation for demos."""

import re
from collections.abc import Sequence
from hashlib import blake2s
from typing import Protocol

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_STOP_WORDS = frozenset({"a", "an", "can", "do", "how", "i", "is", "my", "the", "to"})
_SYNONYMS = {
    "change": "reset",
    "forgot": "reset",
    "passcode": "password",
    "shipment": "delivery",
    "track": "status",
}


class Embedder(Protocol):
    """Fixed-dimensional embedding backend used by a single cache instance."""

    dimension: int

    def encode(self, text: str) -> Sequence[float]:
        """Embed one request using the backend's fixed model and dimensions."""
        ...


class HashingEmbedder:
    """Deterministic token hashing with a tiny demo vocabulary."""

    def __init__(self, dimension: int = 256) -> None:
        if not 1 <= dimension <= 4096:
            raise ValueError("dimension must be between 1 and 4096")
        self.dimension = dimension

    def encode(self, text: str) -> Sequence[float]:
        features = [0.0] * self.dimension
        for raw_token in _TOKEN.findall(text.casefold()):
            if raw_token in _STOP_WORDS:
                continue
            token = _SYNONYMS.get(raw_token, raw_token)
            digest = blake2s(token.encode(), digest_size=4).digest()
            bucket = int.from_bytes(digest, "big") % self.dimension
            features[bucket] += 1.0
        return features
