#!/usr/bin/env python
"""Cross-check Precision@10 against a second, independent implementation.

A ranking metric is easy to get quietly wrong — an off-by-one in the
denominator, forgetting to exclude items the user already rated, or
truncating the candidate list before filtering — and the failure mode is a
number that looks plausible. So P@10 is computed twice, by code that
shares nothing:

  Spark   `RankingEvaluator(metricName="precisionAtK")` over
          `recommendForUserSubset`, as used by jobs/tune_als.py
  NumPy   `moviepulse.evaluation.ranking.precision_at_k`, which scores the
          full catalog per user and excludes training items directly

They should agree to within tie-breaking among equal scores.

A popularity baseline is also reported, because it is the number that
makes ALS's ranking performance interpretable: recommending the most-rated
films to everyone is the bar a personalized model has to clear.

Usage:
    python scripts/verify_precision_at_k.py
    python scripts/verify_precision_at_k.py --rank 100 --reg-param 0.08
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pyspark.ml.evaluation import RankingEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.sql import functions as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "jobs"))

from moviepulse.evaluation.ranking import precision_at_k as numpy_precision_at_k  # noqa: E402
from moviepulse.models.als_factors import ALSFactorModel  # noqa: E402
from moviepulse.spark.session import build_spark, table_name  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"
K = 10
RELEVANCE = 4.0


def popularity_baseline_p_at_k(train, test, k: int = K) -> float:
    """Recommend the globally most-rated films to everyone."""
    relevant = (
        test.where(F.col("rating") >= RELEVANCE)
        .groupBy("userId")
        .agg(F.collect_set(F.col("movieId").cast("double")).alias("labels"))
    )
    seen = train.groupBy("userId").agg(F.collect_set("movieId").alias("seen"))
    popular = [
        int(r.movieId) for r in train.groupBy("movieId").count().orderBy(F.desc("count")).limit(k * 6).collect()
    ]

    recs = (
        relevant.select("userId")
        .join(seen, "userId", "left")
        .withColumn("seen", F.coalesce("seen", F.array()))
        .withColumn("filtered", F.array_except(F.array(*[F.lit(m) for m in popular]), F.col("seen")))
        .withColumn("prediction", F.slice(F.col("filtered").cast("array<double>"), 1, k))
    )
    joined = recs.join(relevant, "userId").select("prediction", "labels")
    return float(
        RankingEvaluator(metricName="precisionAtK", k=k, predictionCol="prediction", labelCol="labels").evaluate(
            joined
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, default=80, help="CV-selected default; see results/tuning_summary.json")
    parser.add_argument("--reg-param", type=float, default=0.08)
    parser.add_argument("--max-iter", type=int, default=10)
    args = parser.parse_args()

    from tune_als import precision_at_k as spark_precision_at_k

    spark = build_spark("moviepulse-verify-p10", with_mongo=False)
    try:
        train = spark.table(table_name("ratings_train")).cache()
        test = spark.table(table_name("ratings_test")).cache()

        model = ALS(
            rank=args.rank,
            regParam=args.reg_param,
            maxIter=args.max_iter,
            userCol="userId",
            itemCol="movieId",
            ratingCol="rating",
            coldStartStrategy="drop",
            seed=42,
        ).fit(train)

        spark_p10, n_users = spark_precision_at_k(model, train, test, k=K)
        popularity_p10 = popularity_baseline_p_at_k(train, test, k=K)

        # Rebuild the same fitted model as a NumPy factor model, then score
        # it with the independent implementation.
        user_rows = model.userFactors.orderBy("id").collect()
        item_rows = model.itemFactors.orderBy("id").collect()
        user_ids = np.array([r["id"] for r in user_rows], dtype=np.int32)
        item_ids = np.array([r["id"] for r in item_rows], dtype=np.int32)
        user_row = {int(u): i for i, u in enumerate(user_ids)}
        item_row = {int(m): i for i, m in enumerate(item_ids)}

        train_pd = train.toPandas()
        test_pd = test.toPandas()
        for frame in (train_pd, test_pd):
            frame["user_idx"] = frame["userId"].map(user_row)
            frame["movie_idx"] = frame["movieId"].map(item_row)
        train_pd = train_pd.dropna(subset=["user_idx", "movie_idx"]).astype({"user_idx": int, "movie_idx": int})
        test_pd = test_pd.dropna(subset=["user_idx", "movie_idx"]).astype({"user_idx": int, "movie_idx": int})

        numpy_model = ALSFactorModel(
            user_ids=user_ids,
            movie_ids=item_ids,
            P=np.array([r["features"] for r in user_rows], dtype=np.float32),
            Q=np.array([r["features"] for r in item_rows], dtype=np.float32),
        )
        numpy_result = numpy_precision_at_k(numpy_model, train_pd, test_pd, k=K, relevance_threshold=RELEVANCE)
        numpy_p10 = float(numpy_result["precision_at_k"])
    finally:
        spark.stop()

    delta = abs(spark_p10 - numpy_p10)
    summary = {
        "config": {"rank": args.rank, "reg_param": args.reg_param, "max_iter": args.max_iter},
        "k": K,
        "spark_ranking_evaluator": round(spark_p10, 6),
        "numpy_reimplementation": round(numpy_p10, 6),
        "absolute_difference": round(delta, 6),
        "agree": delta < 0.002,
        "users_evaluated": {"spark": n_users, "numpy": numpy_result["n_users_evaluated"]},
        "popularity_baseline": round(popularity_p10, 6),
        "als_beats_popularity": spark_p10 > popularity_p10,
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "precision_at_k_verification.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
