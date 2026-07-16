#!/usr/bin/env python
"""Hyperparameter search for the ALS model + Precision@10 comparison.

1. 5-fold cross-validation over a grid of (n_factors, reg) combinations
   (56 combinations x 5 folds = 280 fits), logging every fold's RMSE to
   results/cv_trials.csv for reproducibility.
2. Aggregate to pick the config with the lowest mean CV RMSE.
3. Refit the best config and a deliberately under-tuned "before tuning"
   config on the full training set, and report Precision@10 for both on
   the real held-out test split.
"""

from __future__ import annotations

import os

# Must be set before numpy is imported in *this* process and, more
# importantly, before joblib spawns worker processes: each worker fits
# its own ALS model and, left unset, Apple's Accelerate BLAS (and
# OpenBLAS/MKL on other platforms) spawns multiple threads per process.
# With n_jobs=-1 (10 worker processes on a 10-core machine) that meant
# up to 10x thread oversubscription — a real run of this script took
# 22 minutes with individual fits ballooning to 100-300s before this
# fix, vs the ~1-15s per fit measured when run single-process. Pinning
# each worker to one BLAS thread lets the process-level parallelism
# (which is the right level to parallelize at here, since each fold's
# ALS fit is single-threaded Python) actually pay off.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.evaluation.cross_validation import ParamGrid, run_hyperparameter_search  # noqa: E402
from moviepulse.evaluation.metrics import improvement_pct, rmse  # noqa: E402
from moviepulse.evaluation.ranking import precision_at_k  # noqa: E402
from moviepulse.models.als import ALSRecommender  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results"

# Deliberately weak/under-tuned starting point, representing "what you'd
# ship before running a real search" — few factors, heavy regularization.
UNTUNED_CONFIG = {"n_factors": 10, "reg": 0.3, "bias_reg": 5.0}
CV_N_ITERATIONS = 10
FINAL_N_ITERATIONS = 15
N_FOLDS = 5


def main() -> int:
    with open(PROCESSED_DIR / "id_maps.json") as fh:
        meta = json.load(fh)
    n_users, n_movies = meta["n_users"], meta["n_movies"]

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    grid = ParamGrid(
        n_factors=[10, 20, 30, 40, 50, 60, 80, 100],
        reg=[0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3],
        bias_reg=[5.0],
    )
    n_combos = len(grid.combinations())
    print(f"Parameter grid has {n_combos} combinations (>= 50 required).")

    t0 = time.time()
    trials_df = run_hyperparameter_search(
        train_df, n_users, n_movies, grid, n_folds=N_FOLDS, n_iterations=CV_N_ITERATIONS, n_jobs=-1
    )
    search_seconds = time.time() - t0

    RESULTS_DIR.mkdir(exist_ok=True)
    trials_path = RESULTS_DIR / "cv_trials.csv"
    trials_df.to_csv(trials_path, index=False)
    print(f"Wrote {len(trials_df)} trial rows to {trials_path}")

    summary_df = (
        trials_df.groupby(["n_factors", "reg", "bias_reg"])
        .agg(mean_rmse=("rmse", "mean"), std_rmse=("rmse", "std"), mean_fit_seconds=("fit_seconds", "mean"))
        .reset_index()
        .sort_values("mean_rmse")
    )
    summary_path = RESULTS_DIR / "cv_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Wrote aggregated CV summary to {summary_path}")
    print("\nTop 10 configurations by mean CV RMSE:")
    print(summary_df.head(10).to_string(index=False))

    best_row = summary_df.iloc[0]
    best_config = {
        "n_factors": int(best_row["n_factors"]),
        "reg": float(best_row["reg"]),
        "bias_reg": float(best_row["bias_reg"]),
    }
    print(f"\nBest config by CV RMSE: {best_config}  (mean_rmse={best_row['mean_rmse']:.4f})")

    print("\nRefitting best config and untuned baseline config on the full training set...")
    best_model = ALSRecommender(n_iterations=FINAL_N_ITERATIONS, **best_config).fit(train_df, n_users, n_movies)
    baseline_model = ALSRecommender(n_iterations=FINAL_N_ITERATIONS, **UNTUNED_CONFIG).fit(
        train_df, n_users, n_movies
    )

    best_test_rmse = rmse(
        test_df["rating"].to_numpy(),
        best_model.predict(test_df["user_idx"].to_numpy(), test_df["movie_idx"].to_numpy()),
    )
    baseline_test_rmse = rmse(
        test_df["rating"].to_numpy(),
        baseline_model.predict(test_df["user_idx"].to_numpy(), test_df["movie_idx"].to_numpy()),
    )

    print("Computing Precision@10 for best vs untuned config on the test split...")
    best_precision = precision_at_k(best_model, train_df, test_df, k=10, relevance_threshold=4.0)
    baseline_precision = precision_at_k(baseline_model, train_df, test_df, k=10, relevance_threshold=4.0)

    # improvement_pct is defined as (a-b)/a for error-like metrics (lower
    # is better); for precision (higher is better) compute the direct
    # relative lift instead.
    precision_lift_pct = (
        (best_precision["precision_at_k"] - baseline_precision["precision_at_k"])
        / baseline_precision["precision_at_k"]
        * 100.0
        if baseline_precision["precision_at_k"] > 0
        else float("nan")
    )

    print("\n=== Hyperparameter tuning result ===")
    print(f"Best config:    {best_config}")
    print(f"Untuned config: {UNTUNED_CONFIG}")
    print(f"{'Metric':<28}{'Untuned':>12}{'Tuned (best)':>16}")
    print(f"{'Test RMSE':<28}{baseline_test_rmse:>12.4f}{best_test_rmse:>16.4f}")
    print(
        f"{'Precision@10':<28}{baseline_precision['precision_at_k']:>12.4f}"
        f"{best_precision['precision_at_k']:>16.4f}"
    )
    print(f"Precision@10 relative lift: {precision_lift_pct:.2f}%")
    print(f"\nTotal CV search time: {search_seconds:.1f}s for {len(trials_df)} fits")

    result = {
        "search_seconds": search_seconds,
        "n_combinations": n_combos,
        "n_folds": N_FOLDS,
        "n_fits": len(trials_df),
        "best_config": best_config,
        "best_config_cv_rmse": float(best_row["mean_rmse"]),
        "untuned_config": UNTUNED_CONFIG,
        "best_test_rmse": best_test_rmse,
        "untuned_test_rmse": baseline_test_rmse,
        "best_precision_at_10": best_precision["precision_at_k"],
        "untuned_precision_at_10": baseline_precision["precision_at_k"],
        "precision_at_10_relative_lift_pct": precision_lift_pct,
        "n_users_evaluated_precision": best_precision["n_users_evaluated"],
    }
    with open(RESULTS_DIR / "hyperparameter_tuning_summary.json", "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"\nWrote {RESULTS_DIR / 'hyperparameter_tuning_summary.json'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
