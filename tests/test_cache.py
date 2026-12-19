from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from semantic_cache_llm import CacheMode, CacheScope, CacheStatus, SemanticCache
from semantic_cache_llm.demo import run_demo


class FakeClock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


class FakeEmbedder:
    dimension = 2

    def __init__(self) -> None:
        self.calls: list[str] = []

    def encode(self, text: str) -> Sequence[float]:
        self.calls.append(text)
        return {
            "source": (1.0, 0.0),
            "same": (1e308, 0.0),
            "diagonal": (1.0, 1.0),
            "scaled diagonal": (1e308, 1e308),
            "paraphrase": (4.0, 3.0),
            "bridge": (0.28, 0.96),
            "unrelated": (0.0, 1.0),
            "empty": (0.0, 0.0),
            "nan": (float("nan"), 1.0),
            "short": (1.0,),
        }[text]


def _scope(**overrides: str) -> CacheScope:
    fields = {"tenant": "one", "model": "model-v1", "namespace": "faq-v1"}
    return CacheScope.from_request(**(fields | overrides))


def _generate(prompt: str) -> str:
    return f"Completion for {prompt}"


def test_exact_fast_path_and_semantic_threshold() -> None:
    embedder = FakeEmbedder()
    cache = SemanticCache(embedder, threshold=0.8)

    original = cache.complete(_scope(), "source", _generate, mode=CacheMode.SEMANTIC)
    exact = cache.complete(_scope(), "source", _generate, mode=CacheMode.SEMANTIC)
    paraphrase = cache.complete(_scope(), "paraphrase", _generate, mode=CacheMode.SEMANTIC)
    unrelated = cache.complete(_scope(), "unrelated", _generate, mode=CacheMode.SEMANTIC)

    assert original.status is CacheStatus.MISS
    assert exact.status is CacheStatus.EXACT_HIT
    assert paraphrase.status is CacheStatus.SEMANTIC_HIT
    assert paraphrase.response == exact.response == original.response
    assert paraphrase.similarity == pytest.approx(0.8)
    assert unrelated.status is CacheStatus.MISS
    assert embedder.calls == ["source", "paraphrase", "unrelated"]
    assert cache.metrics().hit_rate == 0.5


def test_semantic_hit_does_not_add_a_new_candidate() -> None:
    cache = SemanticCache(FakeEmbedder(), threshold=0.79)
    for prompt, expected in (
        ("source", CacheStatus.MISS),
        ("paraphrase", CacheStatus.SEMANTIC_HIT),
        ("bridge", CacheStatus.MISS),
    ):
        assert (
            cache.complete(_scope(), prompt, _generate, mode=CacheMode.SEMANTIC).status is expected
        )
    assert cache.metrics().entries == 2


def test_identical_directions_pass_the_maximum_threshold() -> None:
    cache = SemanticCache(FakeEmbedder(), threshold=1.0)
    cache.complete(_scope(), "diagonal", _generate, mode=CacheMode.SEMANTIC)
    result = cache.complete(_scope(), "scaled diagonal", _generate, mode=CacheMode.SEMANTIC)
    assert result.status is CacheStatus.SEMANTIC_HIT
    assert result.similarity == 1.0


@pytest.mark.parametrize(
    "other",
    [
        _scope(tenant="two"),
        _scope(model="model-v2"),
        _scope(namespace="other"),
        CacheScope.from_request(
            tenant="one", model="model-v1", namespace="faq-v1", system_prompt="New instructions"
        ),
        CacheScope.from_request(
            tenant="one", model="model-v1", namespace="faq-v1", settings={"temperature": 0.5}
        ),
    ],
)
@pytest.mark.parametrize("prompt", ["source", "same"])
def test_exact_and_semantic_results_are_scoped(other: CacheScope, prompt: str) -> None:
    cache = SemanticCache(FakeEmbedder())
    cache.complete(_scope(), "source", _generate, mode=CacheMode.SEMANTIC)
    result = cache.complete(other, prompt, lambda _: "Scoped result", mode=CacheMode.SEMANTIC)
    assert result.status is CacheStatus.MISS
    assert result.response == "Scoped result"


def test_settings_order_does_not_change_scope() -> None:
    args = {"tenant": "one", "model": "model-v1", "namespace": "faq-v1"}
    assert CacheScope.from_request(**args, settings={"a": 1, "b": 2}) == CacheScope.from_request(
        **args, settings={"b": 2, "a": 1}
    )


def test_expiry_is_inclusive_and_hits_do_not_extend_it() -> None:
    clock = FakeClock()
    cache = SemanticCache(FakeEmbedder(), ttl_seconds=10, clock=clock)
    assert cache.complete(_scope(), "source", _generate).status is CacheStatus.MISS
    clock.now = 9
    assert cache.complete(_scope(), "source", _generate).status is CacheStatus.EXACT_HIT
    clock.now = 10
    assert cache.complete(_scope(), "source", _generate).status is CacheStatus.MISS
    assert cache.metrics().expirations == 1


def test_capacity_evicts_least_recently_used() -> None:
    cache = SemanticCache(FakeEmbedder(), capacity=2)
    cache.complete(_scope(), "old", _generate)
    cache.complete(_scope(), "middle", _generate)
    cache.complete(_scope(), "old", _generate)
    cache.complete(_scope(), "new", _generate)
    assert cache.complete(_scope(), "old", _generate).status is CacheStatus.EXACT_HIT
    assert cache.complete(_scope(), "middle", _generate).status is CacheStatus.MISS
    assert cache.metrics().evictions == 2
    assert cache.metrics().entries == 2


def test_policy_modes_do_not_share_entries_and_bypass_ignores_cache() -> None:
    embedder = FakeEmbedder()
    cache = SemanticCache(embedder)
    assert cache.complete(_scope(), "source", _generate, mode=CacheMode.BYPASS).status == "bypass"
    assert cache.complete(_scope(), "source", _generate).status is CacheStatus.MISS
    assert cache.complete(_scope(), "source", _generate, mode=CacheMode.BYPASS).status == "bypass"
    assert cache.complete(_scope(), "source", _generate, mode=CacheMode.SEMANTIC).status == "miss"
    assert cache.complete(_scope(), "source", _generate).status is CacheStatus.EXACT_HIT
    assert cache.complete(_scope(), "Source", _generate).status is CacheStatus.MISS
    assert embedder.calls == ["source"]
    assert cache.metrics().bypasses == 2
    assert cache.metrics().hit_rate == 0.25


def test_generator_errors_and_oversized_responses_are_not_cached() -> None:
    cache = SemanticCache(FakeEmbedder(), max_response_chars=3)

    def unavailable(prompt: str) -> str:
        msg = "Provider unavailable"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="Provider unavailable"):
        cache.complete(_scope(), "source", unavailable)
    assert cache.complete(_scope(), "source", _generate).status is CacheStatus.MISS
    assert cache.complete(_scope(), "source", lambda _: "yes").status is CacheStatus.MISS
    assert cache.complete(_scope(), "source", _generate).response == "yes"
    assert cache.metrics().misses == 3


def test_zero_vectors_support_only_exact_hits() -> None:
    cache = SemanticCache(FakeEmbedder())
    assert cache.complete(_scope(), "empty", _generate, mode=CacheMode.SEMANTIC).status == "miss"
    assert cache.complete(_scope(), "source", _generate, mode=CacheMode.SEMANTIC).status == "miss"
    assert (
        cache.complete(_scope(), "empty", _generate, mode=CacheMode.SEMANTIC).status == "exact_hit"
    )


@pytest.mark.parametrize("invalid", ["short", "nan"])
def test_invalid_embedding_does_not_create_an_entry(invalid: str) -> None:
    cache = SemanticCache(FakeEmbedder())
    with pytest.raises(ValueError, match="finite vector"):
        cache.complete(_scope(), invalid, _generate, mode=CacheMode.SEMANTIC)
    assert cache.metrics().entries == 0


def test_concurrent_cold_calls_leave_one_entry() -> None:
    cache = SemanticCache(FakeEmbedder())
    barrier = Barrier(2)

    def generate(prompt: str) -> str:
        barrier.wait(timeout=5)
        return _generate(prompt)

    with ThreadPoolExecutor(2) as executor:
        calls = [executor.submit(cache.complete, _scope(), "source", generate) for _ in range(2)]
        assert all(call.result(timeout=6).status is CacheStatus.MISS for call in calls)
    assert cache.metrics().entries == 1
    assert cache.metrics().misses == 2
    assert cache.complete(_scope(), "source", _generate).status is CacheStatus.EXACT_HIT


def test_demo_reports_observed_workload() -> None:
    results = run_demo()
    assert results["generator_calls"] == 4
    assert results["metrics"] == {
        "exact_hits": 1,
        "semantic_hits": 1,
        "misses": 3,
        "bypasses": 1,
        "evictions": 0,
        "expirations": 0,
        "entries": 3,
        "hit_rate": 0.4,
    }
