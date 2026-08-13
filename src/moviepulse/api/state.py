"""Application state assembled once at startup: the trained model,
MongoDB-backed ID/metadata lookups, and the Redis cache client. Held on
`app.state` so request handlers never re-load any of this per-request.
"""

from __future__ import annotations

from dataclasses import dataclass

import redis

from moviepulse.caching.recommendation_cache import RecommendationCache
from moviepulse.config import Settings, get_settings
from moviepulse.db.mongo import movies_collection, ratings_collection
from moviepulse.models.hybrid import HybridRecommender
from moviepulse.models.persistence import load_hybrid_model

MODEL_VERSION = "hybrid-v1"


@dataclass
class MovieMeta:
    movie_id: int
    movie_idx: int
    title: str
    genres: str


@dataclass
class AppState:
    model: HybridRecommender
    cache: RecommendationCache
    user_id_to_idx: dict[int, int]
    movie_idx_to_meta: dict[int, MovieMeta]
    settings: Settings


def load_id_lookups() -> tuple[dict[int, int], dict[int, MovieMeta]]:
    """Build the dense-index lookups the factor matrices are addressed by.

    Matrix factorization needs contiguous zero-based row indices, but
    MovieLens IDs are sparse. The convention — fixed here and in the Spark
    ETL — is rank in sorted ID order: users over the IDs present in the
    ratings log, movies over the full catalog (so a movie with no ratings
    still holds a stable row and can be scored by the content path).

    These indices are derived from MongoDB rather than stored in it: they
    are an artifact of how a model is laid out, not a property of the
    domain data, and persisting them would make the movie documents
    invalid the moment the catalog grew.
    """
    user_ids = sorted(ratings_collection().distinct("userId"))
    user_id_to_idx = {int(uid): i for i, uid in enumerate(user_ids)}

    movie_idx_to_meta: dict[int, MovieMeta] = {}
    cursor = movies_collection().find({}, {"movieId": 1, "title": 1, "genres": 1}).sort("movieId", 1)
    for idx, doc in enumerate(cursor):
        movie_idx_to_meta[idx] = MovieMeta(
            movie_id=int(doc["movieId"]),
            movie_idx=idx,
            title=doc.get("title", ""),
            # Stored as an array in MongoDB; the API contract is a
            # pipe-delimited string, so join on read.
            genres="|".join(doc.get("genres") or []),
        )

    return user_id_to_idx, movie_idx_to_meta


def build_app_state(settings: Settings | None = None) -> AppState:
    settings = settings or get_settings()

    model_path = settings.resolve_path(settings.hybrid_model_path)
    model = load_hybrid_model(model_path)

    user_id_to_idx, movie_idx_to_meta = load_id_lookups()

    redis_client = redis.Redis.from_url(settings.redis_connection_url, decode_responses=True)
    cache = RecommendationCache(redis_client, ttl_seconds=settings.redis_ttl_seconds, model_version=MODEL_VERSION)

    return AppState(
        model=model,
        cache=cache,
        user_id_to_idx=user_id_to_idx,
        movie_idx_to_meta=movie_idx_to_meta,
        settings=settings,
    )
