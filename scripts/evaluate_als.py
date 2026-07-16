#!/usr/bin/env python
"""Fit the ALS recommender on the training split and report test RMSE.

Useful as a quick sanity check independent of the full hyperparameter
search (see scripts/tune_hyperparameters.py for that).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.evaluation.metrics import improvement_pct, rmse  # noqa: E402
from moviepulse.models.als import ALSRecommender  # noqa: E402
from moviepulse.models.baseline import GlobalMeanBaseline  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-factors", type=int, default=50)
    parser.add_argument("--reg", type=float, default=0.08)
    parser.add_argument("--bias-reg", type=float, default=5.0)
    parser.add_argument("--n-iterations", type=int, default=15)
    args = parser.parse_args()

    with open(PROCESSED_DIR / "id_maps.json") as fh:
        meta = json.load(fh)
    n_users, n_movies = meta["n_users"], meta["n_movies"]

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    baseline = GlobalMeanBaseline().fit(train_df, n_users, n_movies)
    baseline_pred = baseline.predict(test_df["user_idx"].to_numpy(), test_df["movie_idx"].to_numpy())
    baseline_rmse = rmse(test_df["rating"].to_numpy(), baseline_pred)

    t0 = time.time()
    model = ALSRecommender(
        n_factors=args.n_factors,
        reg=args.reg,
        bias_reg=args.bias_reg,
        n_iterations=args.n_iterations,
        verbose=True,
    )
    model.fit(train_df, n_users, n_movies)
    fit_time = time.time() - t0

    pred = model.predict(test_df["user_idx"].to_numpy(), test_df["movie_idx"].to_numpy())
    als_rmse = rmse(test_df["rating"].to_numpy(), pred)

    print()
    print(f"Global-mean baseline RMSE: {baseline_rmse:.4f}")
    print(f"ALS RMSE:                  {als_rmse:.4f}")
    print(f"Improvement over baseline: {improvement_pct(baseline_rmse, als_rmse):.2f}%")
    print(f"Fit time: {fit_time:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
