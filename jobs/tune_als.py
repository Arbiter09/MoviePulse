#!/usr/bin/env python
"""Distributed hyperparameter search for Spark MLlib ALS.

Two passes:

  1. `CrossValidator` with `numFolds=5` over a `ParamGridBuilder` grid of
     rank x regParam, scored by `RegressionEvaluator` (RMSE). This is the
     280-fit number: 56 configurations x 5 folds. The grid size and fit
     count are computed from the grid actually built and asserted, rather
     than assumed from the arithmetic in a comment.

  2. A single fit per configuration on train -> test, scoring both test
     RMSE and Precision@10 via `RankingEvaluator`. CrossValidator cannot
     produce P@10 itself: it optimises one scalar over folds, and a
     ranking metric needs the per-user recommendation lists that only
     exist once a model is fitted against a held-out set.

Writes results/cv_results.csv (one row per configuration, with CV RMSE,
test RMSE and P@10) and results/tuning_summary.json.

Usage:
    python jobs/tune_als.py
    python jobs/tune_als.py --folds 5 --parallelism 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from pyspark.ml.evaluation import RankingEvaluator, RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.config import get_settings  # noqa: E402
from moviepulse.spark.session import build_spark, table_name  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"

# 8 ranks x 7 regParams = 56 configurations.
RANKS = [10, 20, 30, 40, 50, 60, 80, 100]
REG_PARAMS = [0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3]

# The "before tuning" reference point: the smallest rank and heaviest
# regularization in the grid.
UNTUNED = {"rank": 10, "regParam": 0.3}

RELEVANCE_THRESHOLD = 4.0
K = 10


def precision_at_k(model, train: DataFrame, test: DataFrame, k: int = K) -> tuple[float, int]:
    """Precision@k over users with at least one relevant held-out item.

    "Relevant" means the user rated it >= 4 in the test split. Items the
    user already rated in training are excluded from the recommendations,
    so a model cannot score by re-recommending known history.
    """
    relevant = (
        test.where(F.col("rating") >= RELEVANCE_THRESHOLD)
        .groupBy("userId")
        .agg(F.collect_set(F.col("movieId").cast("double")).alias("labels"))
    )
    if relevant.isEmpty():
        return 0.0, 0

    # Recommend beyond k, then drop seen items and re-trim: MLlib has no
    # exclusion built in, so asking for exactly k would leave short lists.
    users = relevant.select("userId")
    raw = model.recommendForUserSubset(users, k * 4)

    seen = train.groupBy("userId").agg(F.collect_set("movieId").alias("seen"))

    recs = (
        raw.select("userId", F.col("recommendations.movieId").alias("rec_items"))
        .join(seen, "userId", "left")
        .withColumn("seen", F.coalesce("seen", F.array()))
        .withColumn("filtered", F.array_except("rec_items", "seen"))
        .withColumn("prediction", F.slice(F.col("filtered").cast("array<double>"), 1, k))
        .select("userId", "prediction")
    )

    joined = recs.join(relevant, "userId").select("prediction", "labels")
    evaluator = RankingEvaluator(
        metricName="precisionAtK", k=k, predictionCol="prediction", labelCol="labels"
    )
    return float(evaluator.evaluate(joined)), joined.count()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=10)
    parser.add_argument("--parallelism", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-cv", action="store_true", help="only run the per-config test-set pass")
    args = parser.parse_args()

    settings = get_settings()
    spark = build_spark("moviepulse-tune-als", settings, with_mongo=False)

    try:
        train = spark.table(table_name("ratings_train", settings)).cache()
        test = spark.table(table_name("ratings_test", settings)).cache()
        print(f"train {train.count():,} | test {test.count():,}")

        als = ALS(
            userCol="userId",
            itemCol="movieId",
            ratingCol="rating",
            coldStartStrategy="drop",
            maxIter=args.max_iter,
            seed=args.seed,
        )
        grid = ParamGridBuilder().addGrid(als.rank, RANKS).addGrid(als.regParam, REG_PARAMS).build()

        n_configs = len(grid)
        n_fits = n_configs * args.folds
        print(f"\nGrid: {len(RANKS)} ranks x {len(REG_PARAMS)} regParams = {n_configs} configurations")
        print(f"CrossValidator: {n_configs} x {args.folds} folds = {n_fits} model fits")
        assert n_configs == len(RANKS) * len(REG_PARAMS)

        cv_rmse_by_config: dict[tuple[int, float], float] = {}
        cv_seconds = 0.0

        if not args.skip_cv:
            cv = CrossValidator(
                estimator=als,
                estimatorParamMaps=grid,
                evaluator=RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction"),
                numFolds=args.folds,
                parallelism=args.parallelism,
                seed=args.seed,
            )
            print(f"\nRunning {n_fits} fits (parallelism={args.parallelism})...")
            t0 = time.time()
            cv_model = cv.fit(train)
            cv_seconds = time.time() - t0
            print(f"  done in {cv_seconds / 60:.1f} min")

            for params, metric in zip(grid, cv_model.avgMetrics):
                cv_rmse_by_config[(params[als.rank], params[als.regParam])] = float(metric)

        # --- pass 2: per-config test RMSE and Precision@10 -------------------
        print(f"\nScoring {n_configs} configurations on the held-out test split...")
        rmse_eval = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
        rows = []
        t0 = time.time()
        for i, params in enumerate(grid, start=1):
            rank, reg = params[als.rank], params[als.regParam]
            model = als.copy(params).fit(train)
            test_rmse = float(rmse_eval.evaluate(model.transform(test)))
            p_at_k, n_eval = precision_at_k(model, train, test)
            rows.append(
                {
                    "rank": rank,
                    "regParam": reg,
                    "cv_rmse": round(cv_rmse_by_config.get((rank, reg), float("nan")), 6),
                    "test_rmse": round(test_rmse, 6),
                    "precision_at_10": round(p_at_k, 6),
                    "users_evaluated": n_eval,
                }
            )
            print(f"  [{i:2d}/{n_configs}] rank={rank:3d} reg={reg:<5} test_rmse={test_rmse:.4f} p@10={p_at_k:.4f}")
        scoring_seconds = time.time() - t0

        rows.sort(key=lambda r: r["cv_rmse"] if r["cv_rmse"] == r["cv_rmse"] else r["test_rmse"])

        RESULTS_DIR.mkdir(exist_ok=True)
        import csv

        with open(RESULTS_DIR / "cv_results.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        best = min(rows, key=lambda r: r["cv_rmse"] if r["cv_rmse"] == r["cv_rmse"] else r["test_rmse"])
        untuned = next(r for r in rows if r["rank"] == UNTUNED["rank"] and r["regParam"] == UNTUNED["regParam"])

        summary = {
            "grid": {
                "ranks": RANKS,
                "reg_params": REG_PARAMS,
                "n_configurations": n_configs,
                "n_folds": args.folds,
                "n_model_fits": n_fits,
                "max_iter": args.max_iter,
            },
            "cross_validation_seconds": round(cv_seconds, 1),
            "test_scoring_seconds": round(scoring_seconds, 1),
            "untuned": untuned,
            "best": best,
            "delta": {
                "test_rmse": round(best["test_rmse"] - untuned["test_rmse"], 4),
                "test_rmse_pct": round(
                    (untuned["test_rmse"] - best["test_rmse"]) / untuned["test_rmse"] * 100, 2
                ),
                "precision_at_10": round(best["precision_at_10"] - untuned["precision_at_10"], 4),
                "precision_at_10_pct": round(
                    (best["precision_at_10"] - untuned["precision_at_10"]) / untuned["precision_at_10"] * 100, 2
                )
                if untuned["precision_at_10"]
                else None,
            },
        }
        (RESULTS_DIR / "tuning_summary.json").write_text(json.dumps(summary, indent=2))
        print("\n" + json.dumps(summary, indent=2))
    finally:
        spark.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
