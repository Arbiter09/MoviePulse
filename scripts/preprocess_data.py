#!/usr/bin/env python
"""Preprocess the raw MovieLens 1M data into train/test splits.

Reads data/raw/ml-1m/*.dat, builds dense user/movie index mappings, splits
ratings into a per-user train/test set, and writes everything needed by
downstream training/evaluation code to data/processed/.

Outputs:
  data/processed/train.csv       user_idx, movie_idx, rating, timestamp
  data/processed/test.csv        user_idx, movie_idx, rating, timestamp
  data/processed/movies.csv      movie_idx, movie_id, title, genres (pipe-joined)
  data/processed/users.csv       user_idx, user_id, gender, age, occupation, zip_code
  data/processed/id_maps.json    user_to_idx / movie_to_idx mappings
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.data.preprocessing import (  # noqa: E402
    apply_id_maps,
    build_id_maps,
    load_movies,
    load_ratings,
    load_users,
    train_test_split_per_user,
)

RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    ratings_path = RAW_DIR / "ml-1m" / "ratings.dat"
    if not ratings_path.exists():
        print(f"Raw data not found at {ratings_path}. Run scripts/download_data.py first.", file=sys.stderr)
        return 1

    print("Loading raw MovieLens 1M files...")
    ratings = load_ratings(RAW_DIR)
    movies = load_movies(RAW_DIR)
    users = load_users(RAW_DIR)
    print(f"  ratings: {len(ratings):,} rows")
    print(f"  movies:  {len(movies):,} rows")
    print(f"  users:   {len(users):,} rows")

    print("Building dense user/movie index mappings...")
    id_maps = build_id_maps(ratings, movies)
    print(f"  n_users={id_maps.n_users}  n_movies={id_maps.n_movies}")

    ratings = apply_id_maps(ratings, id_maps)

    print(f"Splitting per-user into train/test (test_fraction={args.test_fraction})...")
    train_df, test_df = train_test_split_per_user(
        ratings, test_fraction=args.test_fraction, random_state=args.random_state
    )
    print(f"  train: {len(train_df):,} rows  ({len(train_df) / len(ratings):.1%})")
    print(f"  test:  {len(test_df):,} rows  ({len(test_df) / len(ratings):.1%})")

    n_users_in_train = train_df["user_idx"].nunique()
    n_users_in_test = test_df["user_idx"].nunique()
    print(f"  users covered -> train: {n_users_in_train}, test: {n_users_in_test}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    cols = ["user_idx", "movie_idx", "rating", "timestamp"]
    train_df[cols].to_csv(PROCESSED_DIR / "train.csv", index=False)
    test_df[cols].to_csv(PROCESSED_DIR / "test.csv", index=False)

    movies_out = movies.copy()
    movies_out["movie_idx"] = movies_out["movie_id"].map(id_maps.movie_to_idx)
    movies_out["genres"] = movies_out["genres"].apply(lambda g: "|".join(g))
    movies_out[["movie_idx", "movie_id", "title", "genres"]].sort_values("movie_idx").to_csv(
        PROCESSED_DIR / "movies.csv", index=False
    )

    users_out = users.copy()
    users_out["user_idx"] = users_out["user_id"].map(id_maps.user_to_idx)
    users_out = users_out.dropna(subset=["user_idx"])
    users_out["user_idx"] = users_out["user_idx"].astype(int)
    users_out[["user_idx", "user_id", "gender", "age", "occupation", "zip_code"]].sort_values(
        "user_idx"
    ).to_csv(PROCESSED_DIR / "users.csv", index=False)

    with open(PROCESSED_DIR / "id_maps.json", "w") as fh:
        json.dump(
            {
                "user_to_idx": {str(k): v for k, v in id_maps.user_to_idx.items()},
                "movie_to_idx": {str(k): v for k, v in id_maps.movie_to_idx.items()},
                "n_users": id_maps.n_users,
                "n_movies": id_maps.n_movies,
            },
            fh,
        )

    print(f"Wrote processed data to {PROCESSED_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
