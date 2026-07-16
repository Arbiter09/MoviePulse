#!/usr/bin/env python
"""Seed PostgreSQL with the processed MovieLens 1M data.

Loads data/processed/{users,movies,train,test}.csv into the users,
movies, and ratings tables. Uses psycopg2's fast COPY path rather than
row-by-row INSERTs — with ~1M rating rows, ORM inserts would take
minutes; COPY takes seconds.

Idempotent: truncates the target tables first, so re-running this script
gives a clean, reproducible seed rather than duplicate rows.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.db.models import Base  # noqa: E402
from moviepulse.db.session import get_engine  # noqa: E402
from moviepulse.models.content_features import extract_year  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"


def _copy_dataframe(conn, df: pd.DataFrame, table: str, columns: list[str]) -> None:
    buf = io.StringIO()
    df[columns].to_csv(buf, index=False, header=False)
    buf.seek(0)
    raw_conn = conn.connection.dbapi_connection
    with raw_conn.cursor() as cur:
        cur.copy_expert(f"COPY {table} ({', '.join(columns)}) FROM STDIN WITH CSV", buf)


def main() -> int:
    users_path = PROCESSED_DIR / "users.csv"
    if not users_path.exists():
        print(f"Processed data not found at {users_path}. Run scripts/preprocess_data.py first.", file=sys.stderr)
        return 1

    engine = get_engine()

    print("Creating tables if they don't already exist (Base.metadata.create_all)...")
    Base.metadata.create_all(engine)

    users_df = pd.read_csv(users_path)
    movies_df = pd.read_csv(PROCESSED_DIR / "movies.csv")
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    movies_df["release_year"] = movies_df["title"].apply(extract_year)

    ratings_df = pd.concat([train_df, test_df], ignore_index=True)
    ratings_df["rated_at"] = pd.to_datetime(ratings_df["timestamp"], unit="s", utc=True)

    with engine.begin() as conn:
        print("Truncating existing rows (recommendations, ratings, movies, users)...")
        conn.execute(text("TRUNCATE recommendations, ratings, movies, users RESTART IDENTITY CASCADE"))

        print(f"Seeding users ({len(users_df):,} rows)...")
        _copy_dataframe(conn, users_df, "users", ["user_id", "user_idx", "gender", "age", "occupation", "zip_code"])

        print(f"Seeding movies ({len(movies_df):,} rows)...")
        _copy_dataframe(conn, movies_df, "movies", ["movie_id", "movie_idx", "title", "genres", "release_year"])

        print(f"Seeding ratings ({len(ratings_df):,} rows)...")
        ratings_for_copy = ratings_df.rename(columns={"user_idx": "_u", "movie_idx": "_m"})
        # ratings.user_id/movie_id are the *original* MovieLens IDs (FKs
        # into users.user_id/movies.movie_id), not the dense idx columns
        # used only by the trained models, so translate before loading.
        user_idx_to_id = dict(zip(users_df["user_idx"], users_df["user_id"]))
        movie_idx_to_id = dict(zip(movies_df["movie_idx"], movies_df["movie_id"]))
        ratings_for_copy["user_id"] = ratings_for_copy["_u"].map(user_idx_to_id)
        ratings_for_copy["movie_id"] = ratings_for_copy["_m"].map(movie_idx_to_id)
        _copy_dataframe(conn, ratings_for_copy, "ratings", ["user_id", "movie_id", "rating", "rated_at"])

    with engine.connect() as conn:
        counts = {
            table: conn.execute(text(f"SELECT count(*) FROM {table}")).scalar()
            for table in ("users", "movies", "ratings")
        }
    print(f"Done. Row counts: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
