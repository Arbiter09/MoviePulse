#!/usr/bin/env python
"""End-to-end hybrid model evaluation.

1. Carve a validation slice out of the training data (test.csv is never
   touched here) and tune the ALS/content blend weight `alpha` against
   it.
2. Refit ALS + content-based models on the *full* training set with the
   tuned alpha.
3. Report RMSE for baseline, ALS-only, content-only, and hybrid on the
   real held-out test split, plus % improvement over baseline.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.data.preprocessing import train_test_split_per_user  # noqa: E402
from moviepulse.evaluation.metrics import improvement_pct, rmse  # noqa: E402
from moviepulse.models.als import ALSRecommender  # noqa: E402
from moviepulse.models.baseline import GlobalMeanBaseline  # noqa: E402
from moviepulse.models.content import ContentBasedRecommender  # noqa: E402
from moviepulse.models.content_features import build_item_features  # noqa: E402
from moviepulse.models.hybrid import HybridRecommender, tune_hybrid_weight  # noqa: E402
from moviepulse.evaluation.ranking import precision_at_k  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results"

# n_factors/reg here come straight from the winning configuration in
# results/hyperparameter_tuning_summary.json (56-combo x 5-fold search),
# so this script's final numbers reflect the actual tuned model.
ALS_PARAMS = dict(n_factors=100, reg=0.08, bias_reg=5.0, n_iterations=15)
CONTENT_PARAMS = dict(top_k=50)


def main() -> int:
    with open(PROCESSED_DIR / "id_maps.json") as fh:
        meta = json.load(fh)
    n_users, n_movies = meta["n_users"], meta["n_movies"]

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    movies_df = pd.read_csv(PROCESSED_DIR / "movies.csv").sort_values("movie_idx").reset_index(drop=True)

    item_features, _ = build_item_features(movies_df)

    print("Carving validation split out of training data for alpha tuning...")
    inner_train_df, val_df = train_test_split_per_user(train_df, test_fraction=0.1, random_state=7)
    print(f"  inner_train: {len(inner_train_df):,}  val: {len(val_df):,}")

    print("Fitting ALS + content models on inner_train for alpha tuning...")
    als_tune = ALSRecommender(**ALS_PARAMS).fit(inner_train_df, n_users, n_movies)
    content_tune = ContentBasedRecommender(**CONTENT_PARAMS).fit(
        inner_train_df, n_users, n_movies, item_features=item_features
    )

    als_val_pred = als_tune.predict(val_df["user_idx"].to_numpy(), val_df["movie_idx"].to_numpy())
    content_val_pred = content_tune.predict(val_df["user_idx"].to_numpy(), val_df["movie_idx"].to_numpy())
    val_ratings = val_df["rating"].to_numpy()
    inner_item_counts = np.bincount(inner_train_df["movie_idx"].to_numpy(), minlength=n_movies)
    val_item_counts = inner_item_counts[val_df["movie_idx"].to_numpy()]

    best_alpha_max, best_tau, sweep = tune_hybrid_weight(
        als_val_pred, content_val_pred, val_ratings, val_item_counts
    )
    print(f"Best (alpha_max, tau) on validation split: ({best_alpha_max:.2f}, {best_tau:.1f})")
    for row in sorted(sweep, key=lambda r: r["val_rmse"])[:8]:
        marker = "  <== best" if row["alpha_max"] == best_alpha_max and row["tau"] == best_tau else ""
        print(f"  alpha_max={row['alpha_max']:.2f}  tau={row['tau']:.1f}  val_rmse={row['val_rmse']:.4f}{marker}")

    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(sweep).to_csv(RESULTS_DIR / "hybrid_alpha_sweep.csv", index=False)

    print("\nRefitting ALS + content on the full training set with tuned weighting...")
    t0 = time.time()
    hybrid = HybridRecommender(**ALS_PARAMS, content_top_k=CONTENT_PARAMS["top_k"], alpha_max=best_alpha_max, tau=best_tau)
    hybrid.fit(train_df, n_users, n_movies, item_features=item_features)
    print(f"  fit time: {time.time() - t0:.1f}s")

    test_user = test_df["user_idx"].to_numpy()
    test_movie = test_df["movie_idx"].to_numpy()
    test_rating = test_df["rating"].to_numpy()

    baseline = GlobalMeanBaseline().fit(train_df, n_users, n_movies)
    baseline_rmse = rmse(test_rating, baseline.predict(test_user, test_movie))

    components = hybrid.predict_components(test_user, test_movie)
    als_rmse = rmse(test_rating, components["als"])
    content_rmse = rmse(test_rating, components["content"])
    hybrid_rmse = rmse(test_rating, components["hybrid"])

    print("\n=== Final test-set RMSE (never touched during tuning) ===")
    print(f"{'Model':<20}{'RMSE':>10}{'Improvement':>16}")
    for name, value in [
        ("Global-mean baseline", baseline_rmse),
        ("ALS only", als_rmse),
        ("Content-based only", content_rmse),
        (f"Hybrid (a_max={best_alpha_max:.2f},tau={best_tau:.0f})", hybrid_rmse),
    ]:
        print(f"{name:<28}{value:>8.4f}{improvement_pct(baseline_rmse, value):>15.2f}%")

    print("\nComputing Precision@10 for the hybrid model on the test split...")
    precision_hybrid = precision_at_k(hybrid, train_df, test_df, k=10, relevance_threshold=4.0)
    precision_baseline = precision_at_k(baseline, train_df, test_df, k=10, relevance_threshold=4.0)
    print(f"  Hybrid Precision@10:   {precision_hybrid['precision_at_k']:.4f}"
          f"  ({precision_hybrid['n_users_evaluated']:,} users evaluated)")
    print(f"  Baseline Precision@10: {precision_baseline['precision_at_k']:.4f}")

    summary = {
        "best_alpha_max": best_alpha_max,
        "best_tau": best_tau,
        "baseline_rmse": baseline_rmse,
        "als_rmse": als_rmse,
        "content_rmse": content_rmse,
        "hybrid_rmse": hybrid_rmse,
        "als_improvement_pct": improvement_pct(baseline_rmse, als_rmse),
        "hybrid_improvement_pct": improvement_pct(baseline_rmse, hybrid_rmse),
        "hybrid_precision_at_10": precision_hybrid["precision_at_k"],
        "baseline_precision_at_10": precision_baseline["precision_at_k"],
        "n_users_evaluated_precision": precision_hybrid["n_users_evaluated"],
        "precision_at_10_relative_lift_pct": (
            (precision_hybrid["precision_at_k"] - precision_baseline["precision_at_k"])
            / precision_baseline["precision_at_k"]
            * 100
        ),
        "als_params": ALS_PARAMS,
        "content_params": CONTENT_PARAMS,
    }
    with open(RESULTS_DIR / "rmse_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nWrote {RESULTS_DIR / 'rmse_summary.json'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
