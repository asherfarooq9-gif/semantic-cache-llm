# Semantic Cache for LLMs

Reuse completions for identical requests and, when explicitly enabled, high-similarity paraphrases. The demo uses a synthetic FAQ, a deterministic hashing embedder, and a local fake generator. Running it requires no API key and makes no network calls.

## Run

Use Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run --locked semantic-cache-demo
```

The JSON report shows each request's cache status, its source similarity when applicable, how many times the fake generator ran, and the observed hit rate. The workload includes an exact repeat, a paraphrase, an unrelated question, a different tenant, and an explicit bypass. It measures this workload only.

## Use the cache

```python
from semantic_cache_llm import CacheMode, CacheScope, HashingEmbedder, SemanticCache

cache = SemanticCache(HashingEmbedder(), threshold=0.92, ttl_seconds=300)
scope = CacheScope.from_request(
    tenant="tenant-from-auth-context",
    model="fake-faq-v1",
    namespace="faq-rules-v1",
    system_prompt="Answer using the public support FAQ.",
    settings={"temperature": 0, "max_tokens": 100},
)


def fake_faq(prompt: str) -> str:
    return "Select Reset password on the sign-in screen."


result = cache.complete(scope, "How do I reset my password?", fake_faq, mode=CacheMode.SEMANTIC)
print(result.status, result.response)
```

Cache exact prompts with the default mode. Enable semantic reuse for workloads where similar questions may safely receive the same answer. Use `BYPASS` for personalized, sensitive, or freshness-critical requests.

Authenticate tenant identity in the calling application. A cache scope includes the tenant, model, namespace, and a digest of system instructions and JSON-serializable generation settings. Include the applicable data version, permissions, locale, or conversation context in these inputs whenever they can affect the response. Exact-only and semantic modes keep independent entries. Use a separate instance when changing the embedding model.

A caller can pass its model invocation as the `generate(prompt) -> str` function. To use a trained embedding model, pass an object with a fixed `dimension` and an `encode(text)` method returning a numeric vector. The example embedder has a small synonym map for the FAQ demonstration.

## Cache behavior

- Exact lookup uses a digest of the original prompt. The exact-hit path avoids calling the embedder.
- Semantic lookup scores vectors with cosine similarity inside the same scope. A semantic hit refreshes the source entry's LRU position without adding a new vector, avoiding chains of approximate matches.
- Each response has a fixed TTL measured from insertion. Expired entries are removed on access and capacity pressure evicts the least recently used entry. Failed and oversized completions are never inserted.
- Concurrent requests for the same scoped key share in-flight work. A successful join reports `coalesced`. A join waits up to `join_timeout_seconds`, which defaults to 30 seconds, and raises `TimeoutError` if the request is still running. Set timeouts on the embedding and generation adapters as well.
- Hit rate is cache hits divided by cache hits, misses, and successful joins. A miss counts when the generator is called, including a call that fails. Bypasses have a separate counter.

Storage and in-flight coordination are process-local, and capacity is shared across tenants. Cached responses and vectors remain in memory until eviction or expiry cleanup. Limit concurrent requests at the application boundary. Semantic lookup is a linear scan, and cosine similarity can give high scores to prompts that require different answers. See [interview notes](docs/interview-notes.md) for trade-offs and how to evaluate reuse safely.

## Verification

```sh
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked bandit -r src
```

See the [local verification report](docs/verification.md) for the recorded checks.
