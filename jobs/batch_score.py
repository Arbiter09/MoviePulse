#!/usr/bin/env python
"""Nightly batch: score every user with Spark and fill the Redis cache.

Trains (or loads) an ALS model, calls `recommendForAllUsers(n)`, joins the
result to movie metadata, and writes one Redis key per user:

    rec:{user_id}:{top_n}:{model_version}

The write is staged. Every key is written under `--model-version` while
the pointer `moviepulse:current_model_version` still names the previous
version, so nothing being written is visible to traffic. Only after the
last user is written does the job flip the pointer, which is the cutover.
If the job dies partway, the half-written version is simply never
published and the API keeps serving the old one.

Usage:
    python jobs/batch_score.py --model-version als-v2
    python jobs/batch_score.py --model-version als-v2 --no-publish   # stage only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import redis
from pyspark.ml.recommendation import ALS
from pyspark.sql import Window
from pyspark.sql import functions as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.caching.recommendation_cache import CURRENT_VERSION_KEY, RecommendationCache  # noqa: E402
from moviepulse.config import get_settings  # noqa: E402
from moviepulse.spark.session import build_spark, table_name  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"
REDIS_BATCH = 1000


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-version", required=True, help="version to write under, e.g. als-v2")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--rank", type=int, default=80, help="CV-selected default; see results/tuning_summary.json")
    parser.add_argument("--reg-param", type=float, default=0.08)
    parser.add_argument("--max-iter", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-publish", action="store_true", help="stage keys but do not flip the pointer")
    args = parser.parse_args()

    settings = get_settings()
    spark = build_spark("moviepulse-batch-score", settings, with_mongo=False)

    redis_client = redis.Redis.from_url(settings.redis_connection_url, decode_responses=True)
    # Pinned to the version being written: this writer must not follow the
    # pointer, because the whole point is to write somewhere not yet live.
    cache = RecommendationCache(
        redis_client, ttl_seconds=settings.redis_ttl_seconds, model_version=args.model_version
    )
    previous_version = redis_client.get(CURRENT_VERSION_KEY)

    try:
        train = spark.table(table_name("ratings_train", settings)).cache()
        movies = spark.table(table_name("movies", settings))

        print(f"Training ALS (rank={args.rank}, regParam={args.reg_param})...")
        t0 = time.time()
        model = ALS(
            rank=args.rank,
            regParam=args.reg_param,
            maxIter=args.max_iter,
            userCol="userId",
            itemCol="movieId",
            ratingCol="rating",
            coldStartStrategy="drop",
            seed=args.seed,
        ).fit(train)
        train_seconds = time.time() - t0

        # Ask for extra candidates so that after removing items the user has
        # already rated there are still top_n left.
        print(f"recommendForAllUsers({args.top_n * 4})...")
        t0 = time.time()
        raw = model.recommendForAllUsers(args.top_n * 4)
        seen = train.groupBy("userId").agg(F.collect_set("movieId").alias("seen"))

        exploded = (
            raw.join(seen, "userId", "left")
            .withColumn("seen", F.coalesce("seen", F.array()))
            .select("userId", "seen", F.explode("recommendations").alias("r"))
            .select("userId", "seen", F.col("r.movieId").alias("movieId"), F.col("r.rating").alias("score"))
            .where(~F.array_contains(F.col("seen"), F.col("movieId")))
            .drop("seen")
        )

        ranked = (
            exploded.withColumn(
                "rank",
                F.row_number().over(Window.partitionBy("userId").orderBy(F.desc("score"))),
            )
            .where(F.col("rank") <= args.top_n)
            .join(movies, "movieId", "left")
            .select(
                "userId",
                "rank",
                "movieId",
                F.coalesce("title", F.lit("")).alias("title"),
                F.coalesce(F.concat_ws("|", "genres"), F.lit("")).alias("genres"),
                "score",
            )
        )

        # Collapse to one row per user so the driver receives 6k rows, not 60k.
        per_user = ranked.groupBy("userId").agg(
            F.sort_array(
                F.collect_list(F.struct("rank", "movieId", "title", "genres", "score"))
            ).alias("items")
        )
        score_seconds = time.time() - t0

        print(f"Writing to Redis under version '{args.model_version}'...")
        t0 = time.time()
        written = 0
        pipe = redis_client.pipeline(transaction=False)
        for row in per_user.toLocalIterator():
            payload = [
                {
                    "movie_id": int(i["movieId"]),
                    "title": i["title"],
                    "genres": i["genres"],
                    "score": float(i["score"]),
                    "rank": int(i["rank"]),
                }
                for i in row["items"]
            ]
            pipe.set(
                f"rec:{row['userId']}:{args.top_n}:{args.model_version}",
                json.dumps(payload),
                ex=settings.redis_ttl_seconds,
            )
            written += 1
            if written % REDIS_BATCH == 0:
                pipe.execute()
                pipe = redis_client.pipeline(transaction=False)
                print(f"  ...{written:,} users", end="\r", flush=True)
        pipe.execute()
        write_seconds = time.time() - t0
        print(f"  wrote {written:,} users in {write_seconds:.1f}s")

        # --- the cutover -----------------------------------------------------
        if args.no_publish:
            print(f"\n--no-publish: staged only. Live version is still {previous_version!r}.")
        else:
            cache.publish_version(args.model_version)
            print(f"\nPublished: {previous_version!r} -> {args.model_version!r}")

        summary = {
            "model_version": args.model_version,
            "previous_version": previous_version,
            "published": not args.no_publish,
            "top_n": args.top_n,
            "users_written": written,
            "config": {"rank": args.rank, "reg_param": args.reg_param, "max_iter": args.max_iter},
            "timings_seconds": {
                "train": round(train_seconds, 1),
                "score": round(score_seconds, 1),
                "redis_write": round(write_seconds, 1),
            },
        }
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / "batch_score_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
    finally:
        spark.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
