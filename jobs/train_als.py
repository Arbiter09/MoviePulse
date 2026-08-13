#!/usr/bin/env python
"""Train Spark MLlib ALS on the curated Iceberg tables.

Fits `pyspark.ml.recommendation.ALS` on ratings_train, evaluates on
ratings_test, and writes a compact factor artifact the API loads at
startup.

Two variants are trained and both are reported:

  als          plain MLlib ALS. MLlib factorizes the rating matrix
               directly and has no bias terms, so a user who rates
               everything highly and an item everyone likes are
               representable only through the latent factors.

  als_bias     the same model fitted to *residuals* after removing a
               damped global/user/item bias, with the bias added back at
               prediction time. This is the structure the NumPy
               implementation uses (mu + b_u + b_i + p.q), and it is
               reported separately because the difference between the two
               numbers is entirely attributable to the bias terms rather
               than to anything about Spark.

`coldStartStrategy="drop"` is required: without it, any test row whose
user or item was absent from training yields a NaN prediction, and a
single NaN makes the aggregate RMSE NaN.

Usage:
    python jobs/train_als.py
    python jobs/train_als.py --rank 100 --reg-param 0.08 --max-iter 15
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.config import get_settings  # noqa: E402
from moviepulse.spark.session import build_spark, table_name  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"
BIAS_DAMPING = 5.0


def compute_biases(train: DataFrame, damping: float = BIAS_DAMPING) -> tuple[float, DataFrame, DataFrame]:
    """Damped global/user/item biases.

    Dividing by (count + damping) rather than count shrinks the estimate
    toward zero for users/items with little evidence, which is the same
    guard the count-scaled regularization provides for the factors.
    """
    mu = train.agg(F.avg("rating")).first()[0]

    user_bias = train.groupBy("userId").agg(
        (F.sum(F.col("rating") - F.lit(mu)) / (F.count("*") + F.lit(damping))).alias("bu")
    )

    # Item bias is estimated after removing the user bias, so a niche item
    # rated mostly by generous users isn't credited for their generosity.
    item_bias = (
        train.join(user_bias, "userId")
        .groupBy("movieId")
        .agg((F.sum(F.col("rating") - F.lit(mu) - F.col("bu")) / (F.count("*") + F.lit(damping))).alias("bi"))
    )

    return float(mu), user_bias, item_bias


def with_bias(df: DataFrame, mu: float, user_bias: DataFrame, item_bias: DataFrame) -> DataFrame:
    """Attach the bias prediction, defaulting to 0 for unseen users/items."""
    return (
        df.join(user_bias, "userId", "left")
        .join(item_bias, "movieId", "left")
        .withColumn("bu", F.coalesce("bu", F.lit(0.0)))
        .withColumn("bi", F.coalesce("bi", F.lit(0.0)))
        .withColumn("bias", F.lit(mu) + F.col("bu") + F.col("bi"))
    )


def build_als(rank: int, reg_param: float, max_iter: int, seed: int, rating_col: str = "rating") -> ALS:
    return ALS(
        rank=rank,
        regParam=reg_param,
        maxIter=max_iter,
        userCol="userId",
        itemCol="movieId",
        ratingCol=rating_col,
        # Without this a single unseen user or item makes the RMSE NaN.
        coldStartStrategy="drop",
        nonnegative=False,
        seed=seed,
    )


def rmse_of(predictions: DataFrame, label_col: str = "rating", pred_col: str = "prediction") -> float:
    evaluator = RegressionEvaluator(metricName="rmse", labelCol=label_col, predictionCol=pred_col)
    return float(evaluator.evaluate(predictions))


def save_factors(model, path: Path, train: DataFrame, mu: float = 0.0, user_bias=None, item_bias=None) -> dict:
    """Export factor matrices to a compact npz the API can load at startup.

    Spark's own model format needs a SparkSession to read, which the API
    process must not require. The dense matrices are small — 6,040 and
    ~3,700 rows — so a plain npz is both smaller and faster to load.
    """
    user_rows = model.userFactors.orderBy("id").collect()
    item_rows = model.itemFactors.orderBy("id").collect()

    user_ids = np.array([r["id"] for r in user_rows], dtype=np.int32)
    item_ids = np.array([r["id"] for r in item_rows], dtype=np.int32)
    P = np.array([r["features"] for r in user_rows], dtype=np.float32)
    Q = np.array([r["features"] for r in item_rows], dtype=np.float32)

    payload = {"user_ids": user_ids, "movie_ids": item_ids, "P": P, "Q": Q, "mu": np.float32(mu)}

    if user_bias is not None and item_bias is not None:
        bu_map = {r["userId"]: r["bu"] for r in user_bias.collect()}
        bi_map = {r["movieId"]: r["bi"] for r in item_bias.collect()}
        payload["b_u"] = np.array([bu_map.get(int(u), 0.0) for u in user_ids], dtype=np.float32)
        payload["b_i"] = np.array([bi_map.get(int(m), 0.0) for m in item_ids], dtype=np.float32)

    # Already-rated items must be excluded from recommendations, so the
    # artifact carries the training interactions as a CSR-style pair of
    # arrays indexed by user row. ~800k int32 is a few MB and avoids the
    # API needing to query MongoDB per request to find them.
    user_row = {int(u): i for i, u in enumerate(user_ids)}
    item_row = {int(m): i for i, m in enumerate(item_ids)}

    seen_by_user: list[list[int]] = [[] for _ in user_ids]
    for row in train.select("userId", "movieId").toLocalIterator():
        u, m = user_row.get(row.userId), item_row.get(row.movieId)
        if u is not None and m is not None:
            seen_by_user[u].append(m)

    indptr = np.zeros(len(user_ids) + 1, dtype=np.int64)
    for i, items in enumerate(seen_by_user):
        indptr[i + 1] = indptr[i] + len(items)
    indices = np.fromiter((m for items in seen_by_user for m in items), dtype=np.int32, count=int(indptr[-1]))

    payload["seen_indptr"] = indptr
    payload["seen_indices"] = indices

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return {
        "n_users": len(user_ids),
        "n_movies": len(item_ids),
        "rank": P.shape[1],
        "seen_interactions": int(indptr[-1]),
        "path": str(path),
        "size_mb": round(path.stat().st_size / 1e6, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, default=80, help="CV-selected default; see results/tuning_summary.json")
    parser.add_argument("--reg-param", type=float, default=0.08)
    parser.add_argument("--max-iter", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    settings = get_settings()
    spark = build_spark("moviepulse-train-als", settings, with_mongo=False)

    try:
        train = spark.table(table_name("ratings_train", settings)).cache()
        test = spark.table(table_name("ratings_test", settings)).cache()
        print(f"train {train.count():,} | test {test.count():,}")

        # --- variant 1: plain MLlib ALS -------------------------------------
        print(f"\n[1/2] MLlib ALS (rank={args.rank}, regParam={args.reg_param}, maxIter={args.max_iter})")
        t0 = time.time()
        model = build_als(args.rank, args.reg_param, args.max_iter, args.seed).fit(train)
        fit_plain = time.time() - t0

        plain_test = rmse_of(model.transform(test))
        plain_train = rmse_of(model.transform(train))
        print(f"      train RMSE {plain_train:.4f} | test RMSE {plain_test:.4f} | {fit_plain:.0f}s")

        # --- variant 2: ALS on bias residuals -------------------------------
        print("\n[2/2] MLlib ALS on bias residuals (mu + b_u + b_i + p.q)")
        mu, user_bias, item_bias = compute_biases(train)
        user_bias, item_bias = user_bias.cache(), item_bias.cache()

        train_resid = with_bias(train, mu, user_bias, item_bias).withColumn(
            "residual", F.col("rating") - F.col("bias")
        )

        t0 = time.time()
        bias_model = build_als(args.rank, args.reg_param, args.max_iter, args.seed, rating_col="residual").fit(
            train_resid
        )
        fit_bias = time.time() - t0

        def eval_bias(df: DataFrame) -> float:
            scored = bias_model.transform(with_bias(df, mu, user_bias, item_bias))
            # Reconstruct the rating scale, then clip: ALS is unconstrained
            # but ratings only exist in [1, 5].
            final = scored.withColumn(
                "final", F.least(F.lit(5.0), F.greatest(F.lit(1.0), F.col("bias") + F.col("prediction")))
            )
            return rmse_of(final, pred_col="final")

        bias_test = eval_bias(test)
        bias_train = eval_bias(train)
        print(f"      train RMSE {bias_train:.4f} | test RMSE {bias_test:.4f} | {fit_bias:.0f}s")

        # The artifact the API serves from is the better of the two.
        best = "als_bias" if bias_test < plain_test else "als"
        artifact_path = settings.resolve_path(settings.als_model_path)
        if best == "als_bias":
            artifact = save_factors(bias_model, artifact_path, train, mu, user_bias, item_bias)
        else:
            artifact = save_factors(model, artifact_path, train)

        summary = {
            "config": {
                "rank": args.rank,
                "reg_param": args.reg_param,
                "max_iter": args.max_iter,
                "seed": args.seed,
                "bias_damping": BIAS_DAMPING,
            },
            "als": {
                "train_rmse": round(plain_train, 4),
                "test_rmse": round(plain_test, 4),
                "fit_seconds": round(fit_plain, 1),
            },
            "als_bias": {
                "train_rmse": round(bias_train, 4),
                "test_rmse": round(bias_test, 4),
                "fit_seconds": round(fit_bias, 1),
            },
            "serving_variant": best,
            "artifact": artifact,
        }
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / "als_training.json").write_text(json.dumps(summary, indent=2))
        print("\n" + json.dumps(summary, indent=2))
    finally:
        spark.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
