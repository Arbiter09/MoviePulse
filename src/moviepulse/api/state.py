"""Application state assembled once at startup: the trained model,
MongoDB-backed metadata lookups, and the Redis cache client. Held on
`app.state` so request handlers never re-load any of this per-request.
"""

from __future__ import annotations

from dataclasses import dataclass

import redis

from moviepulse.caching.recommendation_cache import RecommendationCache
from moviepulse.config import Settings, get_settings
from moviepulse.db.mongo import movies_collection
from moviepulse.models.als_factors import ALSFactorModel, load_als_model

MODEL_VERSION = "als-v1"


@dataclass
class MovieMeta:
    movie_id: int
    movie_idx: int
    title: str
    genres: str


@dataclass
class AppState:
    model: ALSFactorModel
    cache: RecommendationCache
    user_id_to_idx: dict[int, int]
    movie_idx_to_meta: dict[int, MovieMeta]
    settings: Settings


def load_id_lookups(model: ALSFactorModel) -> tuple[dict[int, int], dict[int, MovieMeta]]:
    """Map MovieLens IDs onto the model's factor-matrix row indices.

    The index space belongs to the model, not to the database: Spark emits
    factor rows only for users and items it actually saw in training, so
    the catalog in MongoDB is strictly larger than the item factor matrix
    (movies whose every rating landed in the test split have no row at
    all). Deriving the lookups from `model.user_ids` / `model.movie_ids`
    keeps the two aligned by construction — building them from a database
    ordering instead would silently offset every recommendation the moment
    a movie went unrated.
    """
    user_id_to_idx = {int(uid): row for row, uid in enumerate(model.user_ids)}

    wanted = [int(m) for m in model.movie_ids]
    docs = {
        int(d["movieId"]): d
        for d in movies_collection().find({"movieId": {"$in": wanted}}, {"movieId": 1, "title": 1, "genres": 1})
    }

    movie_idx_to_meta: dict[int, MovieMeta] = {}
    for row, movie_id in enumerate(wanted):
        doc = docs.get(movie_id)
        movie_idx_to_meta[row] = MovieMeta(
            movie_id=movie_id,
            movie_idx=row,
            title=doc.get("title", "") if doc else "",
            # Stored as an array in MongoDB; the API contract is a
            # pipe-delimited string, so join on read.
            genres="|".join(doc.get("genres") or []) if doc else "",
        )

    return user_id_to_idx, movie_idx_to_meta


def build_app_state(settings: Settings | None = None) -> AppState:
    settings = settings or get_settings()

    model = load_als_model(settings.resolve_path(settings.als_model_path))
    user_id_to_idx, movie_idx_to_meta = load_id_lookups(model)

    redis_client = redis.Redis.from_url(settings.redis_connection_url, decode_responses=True)
    # Note: no pinned version. The cache resolves
    # `moviepulse:current_model_version` on every read, so a batch job that
    # publishes a new version cuts traffic over without restarting the API.
    # MODEL_VERSION is only the fallback for a deployment where the batch
    # has never run.
    cache = RecommendationCache(
        redis_client, ttl_seconds=settings.redis_ttl_seconds, fallback_version=MODEL_VERSION
    )

    return AppState(
        model=model,
        cache=cache,
        user_id_to_idx=user_id_to_idx,
        movie_idx_to_meta=movie_idx_to_meta,
        settings=settings,
    )
