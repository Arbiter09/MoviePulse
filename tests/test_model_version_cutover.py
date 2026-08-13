"""Tests for the model-version cutover.

The claim under test: a retrain cannot serve stale or half-written
recommendations. The batch job writes every key under a new version while
the pointer still names the old one, then flips the pointer once. These
tests assert that traffic sees exactly one of the two versions and never
a mixture.
"""

from __future__ import annotations

import sys
from pathlib import Path

import fakeredis
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.caching.recommendation_cache import (  # noqa: E402
    CURRENT_VERSION_KEY,
    RecommendationCache,
    rec_key,
)


@pytest.fixture
def client():
    return fakeredis.FakeRedis(decode_responses=True)


def items(title: str):
    return [{"movie_id": 1, "title": title, "genres": "Drama", "score": 4.5, "rank": 1}]


def test_key_format_matches_the_documented_contract():
    assert rec_key(42, 10, "als-v2") == "rec:42:10:als-v2"


def test_reader_sees_nothing_before_any_version_is_published(client):
    cache = RecommendationCache(client)
    assert cache.current_version() is None
    assert cache.get(1, 10) is None


def test_falls_back_only_until_a_version_is_published(client):
    cache = RecommendationCache(client, fallback_version="als-v1")
    assert cache.model_version == "als-v1"

    cache.publish_version("als-v2")
    # The published pointer wins over the fallback.
    assert cache.model_version == "als-v2"


def test_staged_writes_are_invisible_until_the_pointer_flips(client):
    reader = RecommendationCache(client, fallback_version="als-v1")
    reader.publish_version("als-v1")
    reader.set(1, 10, items("old"))

    # The batch writer stages v2 while v1 is still live.
    writer = RecommendationCache(client, model_version="als-v2")
    writer.set(1, 10, items("new"))

    assert reader.get(1, 10)[0]["title"] == "old"

    writer.publish_version("als-v2")
    assert reader.get(1, 10)[0]["title"] == "new"


def test_partial_batch_is_never_served(client):
    """A job that dies mid-write must not expose the users it did reach."""
    reader = RecommendationCache(client, fallback_version="als-v1")
    reader.publish_version("als-v1")
    for user in (1, 2, 3):
        reader.set(user, 10, items("old"))

    writer = RecommendationCache(client, model_version="als-v2")
    writer.set(1, 10, items("new"))  # then the job crashes; no publish

    # Every user still reads the complete old version.
    assert [reader.get(u, 10)[0]["title"] for u in (1, 2, 3)] == ["old", "old", "old"]


def test_cutover_is_all_or_nothing_across_users(client):
    reader = RecommendationCache(client, fallback_version="als-v1")
    reader.publish_version("als-v1")
    writer = RecommendationCache(client, model_version="als-v2")

    for user in (1, 2, 3):
        reader.set(user, 10, items("old"))
        writer.set(user, 10, items("new"))

    writer.publish_version("als-v2")
    titles = {reader.get(u, 10)[0]["title"] for u in (1, 2, 3)}
    assert titles == {"new"}


def test_rollback_by_republishing_the_previous_version(client):
    reader = RecommendationCache(client, fallback_version="als-v1")
    reader.publish_version("als-v1")
    reader.set(1, 10, items("old"))

    writer = RecommendationCache(client, model_version="als-v2")
    writer.set(1, 10, items("new"))
    writer.publish_version("als-v2")
    assert reader.get(1, 10)[0]["title"] == "new"

    # The old keys were never deleted, so a rollback is one pointer write.
    reader.publish_version("als-v1")
    assert reader.get(1, 10)[0]["title"] == "old"


def test_top_n_does_not_collide_across_versions(client):
    writer_v1 = RecommendationCache(client, model_version="als-v1")
    writer_v2 = RecommendationCache(client, model_version="als-v2")
    writer_v1.set(1, 10, items("v1-10"))
    writer_v1.set(1, 20, items("v1-20"))
    writer_v2.set(1, 10, items("v2-10"))

    assert client.get("rec:1:10:als-v1") is not None
    assert client.get("rec:1:20:als-v1") is not None
    assert client.get("rec:1:10:als-v2") is not None


def test_pointer_key_is_not_matched_by_a_rec_scan(client):
    """A `rec:*` cleanup sweep must not delete the pointer."""
    cache = RecommendationCache(client, model_version="als-v1")
    cache.publish_version("als-v1")
    cache.set(1, 10, items("x"))

    assert CURRENT_VERSION_KEY not in list(client.scan_iter(match="rec:*"))


def test_writing_without_any_version_raises(client):
    cache = RecommendationCache(client)
    with pytest.raises(ValueError):
        cache.set(1, 10, items("x"))


def test_invalidate_only_touches_the_named_version(client):
    v1 = RecommendationCache(client, model_version="als-v1")
    v2 = RecommendationCache(client, model_version="als-v2")
    v1.set(1, 10, items("old"))
    v2.set(1, 10, items("new"))

    v1.invalidate(1)
    assert client.get("rec:1:10:als-v1") is None
    assert client.get("rec:1:10:als-v2") is not None
