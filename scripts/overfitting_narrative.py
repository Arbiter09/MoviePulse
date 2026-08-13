#!/usr/bin/env python
"""Reproduce the regularization finding: plain L2 ALS overfits, ALS-WR fixes it.

Trains three models on the same Iceberg train/test split and reports train
and test RMSE for each:

  1. global-mean baseline   - predicts the training mean for everything
  2. plain L2 ALS           - one fixed lambda for every user and item
  3. ALS-WR                 - lambda scaled by each user's/item's rating count

The finding is the *gap*: plain L2 drives training error far below its
test error, and is beaten on test by predicting the global mean. Scaling
the penalty by rating count closes most of that gap.

Why this uses the NumPy implementation rather than Spark MLlib: MLlib's
ALS always applies the count-scaled (ALS-WR) penalty and exposes no flag
to disable it, so the plain-L2 arm of this comparison cannot be expressed
in MLlib at all. The production training path is Spark
(jobs/train_als.py); this script exists so the claim about regularization
is reproducible rather than merely asserted.

Usage:
    python scripts/overfitting_narrative.py
    python scripts/overfitting_narrative.py --n-factors 50 --iterations 15
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.evaluation.metrics import rmse  # noqa: E402
from moviepulse.models.als import ALSRecommender  # noqa: E402
from moviepulse.models.baseline import GlobalMeanBaseline  # noqa: E402
from moviepulse.spark.session import build_spark, table_name  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """Pull the curated Iceberg split into pandas and densify the IDs.

    Reading the same Iceberg tables the Spark trainer uses is what makes
    these numbers comparable to jobs/train_als.py; a second, independently
    computed split would silently change the target.
    """
    spark = build_spark("moviepulse-narrative", with_mongo=False)
    try:
        train = spark.table(table_name("ratings_train")).toPandas()
        test = spark.table(table_name("ratings_test")).toPandas()
    finally:
        spark.stop()

    # The NumPy model is addressed by contiguous zero-based indices.
    user_ids = np.sort(pd.concat([train["userId"], test["userId"]]).unique())
    movie_ids = np.sort(pd.concat([train["movieId"], test["movieId"]]).unique())
    user_to_idx = {int(u): i for i, u in enumerate(user_ids)}
    movie_to_idx = {int(m): i for i, m in enumerate(movie_ids)}

    for df in (train, test):
        df["user_idx"] = df["userId"].map(user_to_idx)
        df["movie_idx"] = df["movieId"].map(movie_to_idx)

    return train, test, len(user_ids), len(movie_ids)


def evaluate(model, train: pd.DataFrame, test: pd.DataFrame) -> dict[str, float]:
    train_pred = model.predict(train["user_idx"].to_numpy(), train["movie_idx"].to_numpy())
    test_pred = model.predict(test["user_idx"].to_numpy(), test["movie_idx"].to_numpy())
    train_rmse = float(rmse(train["rating"].to_numpy(dtype=float), train_pred))
    test_rmse = float(rmse(test["rating"].to_numpy(dtype=float), test_pred))
    return {
        "train_rmse": round(train_rmse, 4),
        "test_rmse": round(test_rmse, 4),
        "generalization_gap": round(test_rmse - train_rmse, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-factors", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--reg", type=float, default=0.1)
    args = parser.parse_args()

    print("Loading curated split from Iceberg...")
    train, test, n_users, n_movies = load_splits()
    print(f"  train {len(train):,} rows | test {len(test):,} rows | {n_users:,} users | {n_movies:,} movies")

    results: dict[str, dict] = {}

    print("\n[1/3] Global-mean baseline...")
    baseline = GlobalMeanBaseline().fit(train, n_users, n_movies)
    results["global_mean_baseline"] = evaluate(baseline, train, test)

    print(f"[2/3] Plain L2 ALS (reg={args.reg}, fixed lambda)...")
    t0 = time.time()
    l2 = ALSRecommender(
        n_factors=args.n_factors,
        reg=args.reg,
        n_iterations=args.iterations,
        scale_reg=False,
    ).fit(train, n_users, n_movies)
    results["plain_l2_als"] = evaluate(l2, train, test) | {"fit_seconds": round(time.time() - t0, 1)}

    print(f"[3/3] ALS-WR (reg={args.reg}, lambda scaled by rating count)...")
    t0 = time.time()
    wr = ALSRecommender(
        n_factors=args.n_factors,
        reg=args.reg,
        n_iterations=args.iterations,
        scale_reg=True,
    ).fit(train, n_users, n_movies)
    results["als_wr"] = evaluate(wr, train, test) | {"fit_seconds": round(time.time() - t0, 1)}

    baseline_test = results["global_mean_baseline"]["test_rmse"]
    l2_test = results["plain_l2_als"]["test_rmse"]

    summary = {
        "config": {"n_factors": args.n_factors, "reg": args.reg, "iterations": args.iterations},
        "models": results,
        "findings": {
            "l2_overfits": results["plain_l2_als"]["generalization_gap"]
            > results["als_wr"]["generalization_gap"],
            "l2_worse_than_baseline_on_test": l2_test > baseline_test,
            "als_wr_improvement_over_l2_pct": round((l2_test - results["als_wr"]["test_rmse"]) / l2_test * 100, 2),
        },
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "overfitting_narrative.json").write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 66)
    print(f"{'model':<26}{'train RMSE':>12}{'test RMSE':>12}{'gap':>10}")
    print("-" * 66)
    for name, key in (
        ("global-mean baseline", "global_mean_baseline"),
        ("plain L2 ALS", "plain_l2_als"),
        ("ALS-WR", "als_wr"),
    ):
        r = results[key]
        print(f"{name:<26}{r['train_rmse']:>12}{r['test_rmse']:>12}{r['generalization_gap']:>10}")
    print("=" * 66)
    print(f"Plain L2 worse than global mean on test : {summary['findings']['l2_worse_than_baseline_on_test']}")
    print(f"ALS-WR improvement over plain L2        : {summary['findings']['als_wr_improvement_over_l2_pct']}%")
    print(f"\nWrote {RESULTS_DIR / 'overfitting_narrative.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
