#!/usr/bin/env python
"""Precompute top-N recommendations for every user.

Writes results to two places:
  1. Redis, using the exact same cache key format the API's live cache
     check uses, so every user is a guaranteed cache hit immediately
     after this script runs (no "cold" first request per user).
  2. Postgres `recommendations` table, as a durable, queryable record of
     what was recommended, by which model version, and when.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import redis
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.api.state import MODEL_VERSION, load_id_lookups  # noqa: E402
from moviepulse.caching.recommendation_cache import RecommendationCache  # noqa: E402
from moviepulse.config import get_settings  # noqa: E402
from moviepulse.db.session import get_engine  # noqa: E402
from moviepulse.models.persistence import load_hybrid_model  # noqa: E402


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--skip-db", action="store_true", help="Only write to Redis, skip Postgres.")
    args = parser.parse_args()

    settings = get_settings()

    print("Loading trained model and DB-backed ID lookups...")
    model = load_hybrid_model(settings.resolve_path(settings.hybrid_model_path))
    user_id_to_idx, movie_idx_to_meta = load_id_lookups()
    idx_to_user_id = {idx: uid for uid, idx in user_id_to_idx.items()}

    redis_client = redis.Redis.from_url(settings.redis_connection_url, decode_responses=True)
    cache = RecommendationCache(redis_client, ttl_seconds=settings.redis_ttl_seconds, model_version=MODEL_VERSION)

    print(f"Precomputing top-{args.top_n} recommendations for {model.n_users:,} users...")
    t0 = time.time()

    db_rows: list[dict] = []
    for user_idx in range(model.n_users):
        user_id = idx_to_user_id.get(user_idx)
        if user_id is None:
            continue

        seen = model.seen_items(user_idx)
        recs = model.recommend(user_idx, top_n=args.top_n, exclude_movie_idx=seen)

        items = []
        for rank, (movie_idx, score) in enumerate(recs, start=1):
            meta = movie_idx_to_meta.get(movie_idx)
            if meta is None:
                continue
            items.append(
                {"movie_id": meta.movie_id, "title": meta.title, "genres": meta.genres, "score": score, "rank": rank}
            )
            db_rows.append(
                {
                    "user_id": user_id,
                    "movie_id": meta.movie_id,
                    "rank": rank,
                    "score": score,
                    "model_version": MODEL_VERSION,
                }
            )

        cache.set(user_id, args.top_n, items)

    elapsed = time.time() - t0
    print(f"Wrote {model.n_users:,} users' recommendations to Redis in {elapsed:.1f}s.")

    if not args.skip_db:
        print(f"Writing {len(db_rows):,} recommendation rows to Postgres...")
        engine = get_engine()
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM recommendations WHERE model_version = :mv"), {"mv": MODEL_VERSION})
            conn.execute(
                text(
                    """
                    INSERT INTO recommendations (user_id, movie_id, rank, score, model_version)
                    VALUES (:user_id, :movie_id, :rank, :score, :model_version)
                    """
                ),
                db_rows,
            )
        print("Done writing to Postgres.")

    print(f"\nTotal precomputation time: {elapsed:.1f}s for {model.n_users:,} users "
          f"({elapsed / model.n_users * 1000:.2f}ms/user)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
