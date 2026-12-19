"""Run a synthetic FAQ workload and report observed reuse."""

from dataclasses import asdict
from json import dumps

from .cache import CacheMode, CacheScope, SemanticCache
from .embedding import HashingEmbedder

_REQUESTS = (
    ("sample-tenant", "How do I reset my password?", CacheMode.SEMANTIC),
    ("sample-tenant", "How do I reset my password?", CacheMode.SEMANTIC),
    ("sample-tenant", "Can I change my passcode?", CacheMode.SEMANTIC),
    ("sample-tenant", "How do I track my shipment?", CacheMode.SEMANTIC),
    ("other-tenant", "How do I reset my password?", CacheMode.SEMANTIC),
    ("sample-tenant", "Can I change my passcode?", CacheMode.BYPASS),
)


def run_demo() -> dict[str, object]:
    cache = SemanticCache(HashingEmbedder())
    generator_calls = 0
    observations = []

    def fake_llm(prompt: str) -> str:
        nonlocal generator_calls
        generator_calls += 1
        if "shipment" in prompt:
            return "Open the order confirmation and select Track delivery."
        return "Select Reset password on the sign-in screen."

    for tenant, prompt, mode in _REQUESTS:
        scope = CacheScope.from_request(
            tenant=tenant,
            model="fake-faq-v1",
            namespace="public-faq-v1",
            settings={"temperature": 0},
        )
        result = cache.complete(scope, prompt, fake_llm, mode=mode)
        observations.append({"tenant": tenant, "prompt": prompt, **asdict(result)})

    metrics = cache.metrics()
    return {
        "observations": observations,
        "generator_calls": generator_calls,
        "metrics": {**asdict(metrics), "hit_rate": metrics.hit_rate},
    }


def main() -> None:
    print(dumps(run_demo(), indent=2))


if __name__ == "__main__":
    main()
