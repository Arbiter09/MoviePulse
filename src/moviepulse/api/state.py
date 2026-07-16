"""Application state assembled once at startup: the trained model,
DB-backed ID/metadata lookups, and the Redis cache client. Held on
`app.state` so request handlers never re-load any of this per-request.
"""

from __future__ import annotations

from dataclasses import dataclass

import redis
from sqlalchemy import select

from moviepulse.caching.recommendation_cache import RecommendationCache
from moviepulse.config import Settings, get_settings
from moviepulse.db.models import Movie, User
from moviepulse.db.session import get_engine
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


def _load_id_lookups() -> tuple[dict[int, int], dict[int, MovieMeta]]:
    engine = get_engine()
    user_id_to_idx: dict[int, int] = {}
    movie_idx_to_meta: dict[int, MovieMeta] = {}

    with engine.connect() as conn:
        for user_id, user_idx in conn.execute(select(User.user_id, User.user_idx)):
            user_id_to_idx[user_id] = user_idx

        for movie_id, movie_idx, title, genres in conn.execute(
            select(Movie.movie_id, Movie.movie_idx, Movie.title, Movie.genres)
        ):
            movie_idx_to_meta[movie_idx] = MovieMeta(
                movie_id=movie_id, movie_idx=movie_idx, title=title, genres=genres or ""
            )

    return user_id_to_idx, movie_idx_to_meta


def build_app_state(settings: Settings | None = None) -> AppState:
    settings = settings or get_settings()

    model_path = settings.resolve_path(settings.hybrid_model_path)
    model = load_hybrid_model(model_path)

    user_id_to_idx, movie_idx_to_meta = _load_id_lookups()

    redis_client = redis.Redis.from_url(settings.redis_connection_url, decode_responses=True)
    cache = RecommendationCache(redis_client, ttl_seconds=settings.redis_ttl_seconds, model_version=MODEL_VERSION)

    return AppState(
        model=model,
        cache=cache,
        user_id_to_idx=user_id_to_idx,
        movie_idx_to_meta=movie_idx_to_meta,
        settings=settings,
    )
