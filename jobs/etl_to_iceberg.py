#!/usr/bin/env python
"""PySpark ETL: MongoDB (raw) -> Apache Iceberg (curated).

Reads the ratings and movies collections through the mongo-spark
connector, cleans and deduplicates them, produces a user-stratified
train/test split, and writes four Iceberg tables:

    <catalog>.<namespace>.ratings        all clean ratings
    <catalog>.<namespace>.ratings_train  training split
    <catalog>.<namespace>.ratings_test   held-out split
    <catalog>.<namespace>.movies         catalog with nested genres

The split is stratified *within* each user rather than taken globally: a
global random split would leave some users with no training history at
all, and ALS cannot produce a factor vector for a user it never saw. Each
user's ratings are ordered by time and the most recent `--test-fraction`
of them are held out, which also keeps the evaluation honest by never
training on a rating that postdates one being predicted.

Usage:
    python jobs/etl_to_iceberg.py
    python jobs/etl_to_iceberg.py --test-fraction 0.2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.config import get_settings  # noqa: E402
from moviepulse.spark.session import build_spark, read_mongo, table_name  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"


def clean_ratings(df: DataFrame) -> DataFrame:
    """Drop nulls, enforce the 1-5 rating range, and deduplicate."""
    cleaned = (
        df.select("userId", "movieId", "rating", "timestamp")
        .where(F.col("userId").isNotNull() & F.col("movieId").isNotNull() & F.col("rating").isNotNull())
        .where((F.col("rating") >= 1) & (F.col("rating") <= 5))
    )
    # The (userId, movieId) `_id` already guarantees uniqueness in MongoDB,
    # but the ETL must not assume its source stays well-formed.
    return cleaned.dropDuplicates(["userId", "movieId"])


def stratified_split(ratings: DataFrame, test_fraction: float) -> tuple[DataFrame, DataFrame]:
    """Hold out each user's most recent `test_fraction` of ratings.

    Users with a single rating contribute it entirely to train — holding it
    out would create a user with no history, which is the exact failure the
    stratification exists to prevent.
    """
    by_user_time = Window.partitionBy("userId").orderBy(F.col("timestamp").asc(), F.col("movieId").asc())

    ranked = ratings.withColumn("rn", F.row_number().over(by_user_time)).withColumn(
        "n_ratings", F.count("*").over(Window.partitionBy("userId"))
    )

    # Number of training rows for this user: everything except the trailing
    # test_fraction, and never fewer than one.
    ranked = ranked.withColumn(
        "n_train",
        F.greatest(F.lit(1), F.floor(F.col("n_ratings") * F.lit(1.0 - test_fraction)).cast("int")),
    )

    train = ranked.where(F.col("rn") <= F.col("n_train")).drop("rn", "n_ratings", "n_train")
    test = ranked.where(F.col("rn") > F.col("n_train")).drop("rn", "n_ratings", "n_train")
    return train, test


def write_iceberg(df: DataFrame, table: str, partition_by: str | None = None) -> None:
    writer = df.writeTo(table).using("iceberg").tableProperty("format-version", "2")
    if partition_by:
        writer = writer.partitionedBy(F.col(partition_by))
    writer.createOrReplace()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    args = parser.parse_args()

    settings = get_settings()
    spark = build_spark("moviepulse-etl", settings)

    try:
        spark.sql(f"CREATE NAMESPACE IF NOT EXISTS {settings.iceberg_catalog}.{settings.iceberg_namespace}")

        print("Reading from MongoDB...")
        raw_ratings = read_mongo(spark, "ratings", settings)
        raw_movies = read_mongo(spark, "movies", settings)

        n_raw = raw_ratings.count()
        ratings = clean_ratings(raw_ratings).cache()
        n_clean = ratings.count()
        print(f"  ratings: {n_raw:,} raw -> {n_clean:,} clean ({n_raw - n_clean:,} dropped)")

        movies = raw_movies.select(
            F.col("movieId").cast("int").alias("movieId"),
            F.col("title"),
            F.col("year").cast("int").alias("year"),
            # Preserved as an array end to end; Iceberg stores it natively.
            F.col("genres"),
        ).dropDuplicates(["movieId"])

        train, test = stratified_split(ratings, args.test_fraction)
        train = train.cache()
        test = test.cache()
        n_train, n_test = train.count(), test.count()

        users_total = ratings.select("userId").distinct().count()
        users_train = train.select("userId").distinct().count()
        users_test = test.select("userId").distinct().count()

        print(f"  train: {n_train:,} ({n_train / n_clean:.1%})   test: {n_test:,} ({n_test / n_clean:.1%})")
        print(f"  users -> total {users_total:,} | in train {users_train:,} | in test {users_test:,}")

        if users_train != users_total:
            # The whole point of stratifying is that this cannot happen.
            raise SystemExit(f"Stratification failed: {users_total - users_train} users missing from train")

        print("Writing Iceberg tables...")
        # Partitioned by rating so the writes exercise real partitioning on a
        # low-cardinality column; userId would produce 6,040 partitions and
        # movieId 3,706, both far too many files for a dataset this size.
        write_iceberg(ratings, table_name("ratings", settings), partition_by="rating")
        write_iceberg(train, table_name("ratings_train", settings), partition_by="rating")
        write_iceberg(test, table_name("ratings_test", settings), partition_by="rating")
        write_iceberg(movies, table_name("movies", settings))

        summary = {
            "ratings_raw": n_raw,
            "ratings_clean": n_clean,
            "train_rows": n_train,
            "test_rows": n_test,
            "test_fraction_requested": args.test_fraction,
            "test_fraction_actual": round(n_test / n_clean, 4),
            "users_total": users_total,
            "users_in_train": users_train,
            "users_in_test": users_test,
            "movies_in_catalog": movies.count(),
            "movies_rated": ratings.select("movieId").distinct().count(),
            "warehouse": settings.iceberg_warehouse,
        }
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / "etl_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))

        for table in ("ratings", "ratings_train", "ratings_test", "movies"):
            print(f"  wrote {table_name(table, settings)}")
    finally:
        spark.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
