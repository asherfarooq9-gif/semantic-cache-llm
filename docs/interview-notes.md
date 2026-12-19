# Interview notes

## Explain the request path

Choose the reuse policy from application context. Build a scope from authenticated tenant identity, the model revision, the application namespace, and generation configuration. Look up the exact digest first. On an eligible miss, compute and normalize an embedding, rank candidates in the same scope, and apply a similarity threshold. Call the generator for a miss and insert a bounded-lifetime response.

The exact fast path avoids both embedding and generation. A semantic hit trades one embedding call and a bounded linear search for a cached completion. The value of that trade depends on embedding and generation cost, request repetition, and the error rate of reuse.

## Discuss design trade-offs

- **Quality.** A single cosine threshold misses subtle distinctions such as negation, amounts, dates, and scope changes. Use exact-only or bypass for sensitive requests. Evaluate semantic reuse on labeled request pairs before broadening eligibility.
- **Isolation.** The cache consumes tenant identity from a trusted caller and keys entries by tenant and generation context. Per-tenant limits or separate stores would give stronger resource isolation and retention controls.
- **Freshness.** Fixed expiry bounds reuse duration. Include content or policy versions in the scope when a change should invalidate previous answers immediately.
- **Concurrency.** State changes and metrics are synchronized. Embedding and generation run outside the cache lock. Two requests can generate in parallel for a cold key, and the first inserted result becomes the reusable response. An in-flight map keyed by exact request identity could coalesce duplicate work.
- **Scale.** Exact lookup is constant-time on average. Expiry cleanup is linear in the current entry count, and semantic lookup scans same-scope vectors after inspecting the entry keys. Larger deployments can use separate expiry indexing and partitioned vector search with post-retrieval scope and threshold checks.

## Evaluate against a baseline

Use a representative held-out request stream with labeled pairs that should and should never share a response. Include policy changes, numeric differences, different tenants, and new data versions. Replay the same stream with bypass, exact-only, and several semantic thresholds. Record exact and semantic hits separately. Report wrong reuse and missed safe reuse by scenario. If provider calls are available, measure end-to-end latency and charged usage against the bypass baseline. The repository's offline demo reports counters from its synthetic workload.

## Walk through the code

1. Run `uv run --locked semantic-cache-demo` and inspect the request outcomes.
2. Walk through `CacheScope.from_request` and the exact lookup.
3. Explain why a semantic hit reuses the stored source without inserting a new vector.
4. Show the tests for semantic thresholding, invalid vectors, expiry, and isolation.
