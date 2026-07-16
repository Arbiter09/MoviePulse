"""Unit tests for the Redis caching layer, using fakeredis so no real
Redis server is required to run the test suite."""

from __future__ import annotations

import fakeredis
import pytest

from moviepulse.caching.recommendation_cache import RecommendationCache


@pytest.fixture
def cache() -> RecommendationCache:
    client = fakeredis.FakeRedis(decode_responses=True)
    return RecommendationCache(client, ttl_seconds=60, model_version="test-v1")


def test_cache_miss_returns_none(cache: RecommendationCache):
    assert cache.get(user_id=1, top_n=10) is None


def test_cache_set_then_get_roundtrips(cache: RecommendationCache):
    recs = [{"movie_id": 1, "title": "A", "genres": "Comedy", "score": 4.5, "rank": 1}]
    cache.set(user_id=1, top_n=10, recommendations=recs)

    result = cache.get(user_id=1, top_n=10)
    assert result == recs


def test_cache_keys_are_isolated_by_top_n(cache: RecommendationCache):
    cache.set(user_id=1, top_n=5, recommendations=[{"movie_id": 1}])
    cache.set(user_id=1, top_n=10, recommendations=[{"movie_id": 2}])

    assert cache.get(user_id=1, top_n=5) == [{"movie_id": 1}]
    assert cache.get(user_id=1, top_n=10) == [{"movie_id": 2}]


def test_cache_keys_are_isolated_by_user(cache: RecommendationCache):
    cache.set(user_id=1, top_n=10, recommendations=[{"movie_id": 1}])
    assert cache.get(user_id=2, top_n=10) is None


def test_cache_respects_ttl(cache: RecommendationCache):
    cache.set(user_id=1, top_n=10, recommendations=[{"movie_id": 1}])
    ttl = cache.client.ttl(cache._key(user_id=1, top_n=10))
    assert 0 < ttl <= 60


def test_invalidate_single_top_n(cache: RecommendationCache):
    cache.set(user_id=1, top_n=10, recommendations=[{"movie_id": 1}])
    cache.set(user_id=1, top_n=5, recommendations=[{"movie_id": 2}])

    cache.invalidate(user_id=1, top_n=10)

    assert cache.get(user_id=1, top_n=10) is None
    assert cache.get(user_id=1, top_n=5) == [{"movie_id": 2}]


def test_invalidate_all_top_n_for_user(cache: RecommendationCache):
    cache.set(user_id=1, top_n=10, recommendations=[{"movie_id": 1}])
    cache.set(user_id=1, top_n=5, recommendations=[{"movie_id": 2}])
    cache.set(user_id=2, top_n=10, recommendations=[{"movie_id": 3}])

    cache.invalidate(user_id=1)

    assert cache.get(user_id=1, top_n=10) is None
    assert cache.get(user_id=1, top_n=5) is None
    assert cache.get(user_id=2, top_n=10) == [{"movie_id": 3}]


def test_ping_returns_true_for_healthy_connection(cache: RecommendationCache):
    assert cache.ping() is True


def test_different_model_versions_do_not_collide():
    client = fakeredis.FakeRedis(decode_responses=True)
    cache_v1 = RecommendationCache(client, model_version="v1")
    cache_v2 = RecommendationCache(client, model_version="v2")

    cache_v1.set(user_id=1, top_n=10, recommendations=[{"movie_id": 1}])
    assert cache_v2.get(user_id=1, top_n=10) is None
