#!/usr/bin/env python
"""Fit the global-mean and user-mean baselines and report RMSE on the test split.

This is the reference point every other model in this project is
measured against.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.evaluation.metrics import rmse  # noqa: E402
from moviepulse.models.baseline import GlobalMeanBaseline, UserMeanBaseline  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"


def main() -> int:
    with open(PROCESSED_DIR / "id_maps.json") as fh:
        meta = json.load(fh)
    n_users, n_movies = meta["n_users"], meta["n_movies"]

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    global_mean = GlobalMeanBaseline().fit(train_df, n_users, n_movies)
    global_pred = global_mean.predict(test_df["user_idx"].to_numpy(), test_df["movie_idx"].to_numpy())
    global_rmse = rmse(test_df["rating"].to_numpy(), global_pred)

    user_mean = UserMeanBaseline().fit(train_df, n_users, n_movies)
    user_pred = user_mean.predict(test_df["user_idx"].to_numpy(), test_df["movie_idx"].to_numpy())
    user_rmse = rmse(test_df["rating"].to_numpy(), user_pred)

    print(f"Global-mean baseline RMSE: {global_rmse:.4f}  (mean rating = {global_mean.global_mean_:.4f})")
    print(f"User-mean baseline RMSE:   {user_rmse:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
