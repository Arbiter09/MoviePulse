#!/usr/bin/env python
"""Measure the cold-start problem, and whether the content blend helps.

Three things get reported, all measured rather than assumed:

  1. How much of the catalog is cold — items with fewer than
     COLD_START_MIN_RATINGS training ratings. This is the honest ceiling
     on what the feature can recover.

  2. Test RMSE bucketed by an item's training rating count. This is the
     evidence for where the threshold belongs: it shows the count at which
     ALS's per-item error stops improving.

  3. ALS alone vs the ALS/content blend **on the cold slice only**.
     Aggregate metrics are the wrong lens here — cold items are a large
     share of the catalog but a small share of what actually gets served,
     so an overall number would wash the effect out either way.

Usage:
    python scripts/measure_cold_start.py
    python scripts/measure_cold_start.py --threshold 20 --neighbours 20
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.config import get_settings  # noqa: E402
from moviepulse.db.mongo import movies_collection  # noqa: E402
from moviepulse.models.als_factors import load_als_model  # noqa: E402
from moviepulse.models.cold_start import (  # noqa: E402
    blend,
    content_score_from_neighbours,
    summarize_cold_items,
)
from moviepulse.spark.session import build_spark, table_name  # noqa: E402
from moviepulse.vector.search import index_exists, similar_movies  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"
BUCKETS = [(0, 1), (1, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 500), (500, 10**9)]


def rmse(actual: list[float], predicted: list[float]) -> float:
    if not actual:
        return float("nan")
    a, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    return float(np.sqrt(np.mean((a - p) ** 2)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=int, default=None)
    parser.add_argument("--neighbours", type=int, default=20)
    args = parser.parse_args()

    settings = get_settings()
    threshold = args.threshold or settings.cold_start_min_ratings

    spark = build_spark("moviepulse-cold-start", settings, with_mongo=False)
    try:
        train = spark.table(table_name("ratings_train", settings)).toPandas()
        test = spark.table(table_name("ratings_test", settings)).toPandas()
    finally:
        spark.stop()

    model = load_als_model(settings.resolve_path(settings.als_model_path))
    user_row = {int(u): i for i, u in enumerate(model.user_ids)}
    item_row = {int(m): i for i, m in enumerate(model.movie_ids)}

    # --- 1. how much of the catalog is cold --------------------------------
    counts: dict[int, int] = defaultdict(int)
    for movie_id in train["movieId"]:
        counts[int(movie_id)] += 1

    catalog_size = movies_collection().count_documents({})
    stats = summarize_cold_items(dict(counts), catalog_size, threshold)
    print(json.dumps(stats.as_dict(), indent=2))

    # --- 2. test RMSE by training rating count -----------------------------
    by_bucket: dict[str, tuple[list[float], list[float]]] = {}
    for lo, hi in BUCKETS:
        by_bucket[f"{lo}-{hi if hi < 10**9 else '+'}"] = ([], [])

    user_ratings: dict[int, dict[int, float]] = defaultdict(dict)
    for u, m, r in zip(train["userId"], train["movieId"], train["rating"]):
        user_ratings[int(u)][int(m)] = float(r)

    cold_rows = []
    for u, m, r in zip(test["userId"], test["movieId"], test["rating"]):
        ur, ir = user_row.get(int(u)), item_row.get(int(m))
        if ur is None or ir is None:
            continue
        pred = float(model.predict(np.array([ur]), np.array([ir]))[0])
        n = counts.get(int(m), 0)
        for lo, hi in BUCKETS:
            if lo <= n < hi:
                key = f"{lo}-{hi if hi < 10**9 else '+'}"
                by_bucket[key][0].append(float(r))
                by_bucket[key][1].append(pred)
                break
        if n < threshold:
            cold_rows.append((int(u), int(m), float(r), pred, n))

    bucket_report = {
        key: {"n": len(a), "rmse": round(rmse(a, p), 4)} for key, (a, p) in by_bucket.items() if a
    }
    print("\nTest RMSE by item training-rating count:")
    for key, row in bucket_report.items():
        print(f"  {key:>10}  n={row['n']:>7,}  rmse={row['rmse']}")

    # --- 3. ALS vs blend on the cold slice ---------------------------------
    blend_report: dict = {"evaluated": False}
    if not index_exists():
        print("\nNo vector index — skipping the blend comparison.")
        print("Run scripts/embed_movies.py and scripts/create_vector_index.py first.")
    elif not cold_rows:
        print("\nNo cold test rows to evaluate.")
    else:
        enriched = movies_collection().count_documents({"embeddingHasOverview": True})
        print(f"\nCold test rows: {len(cold_rows):,}")
        print(f"Evaluating blend (threshold={threshold}, k={args.neighbours})...")

        neighbour_cache: dict[int, list[dict]] = {}
        actual, als_pred, blend_pred = [], [], []

        for user_id, movie_id, rating, pred, n in cold_rows:
            if movie_id not in neighbour_cache:
                neighbour_cache[movie_id] = similar_movies(movie_id, k=args.neighbours)
            content = content_score_from_neighbours(neighbour_cache[movie_id], user_ratings[user_id])
            actual.append(rating)
            als_pred.append(pred)
            blend_pred.append(blend(pred, content, n, threshold))

        als_rmse, blend_rmse = rmse(actual, als_pred), rmse(actual, blend_pred)
        blend_report = {
            "evaluated": True,
            "embeddings_with_overview": enriched,
            "cold_rows": len(actual),
            "als_only_rmse": round(als_rmse, 4),
            "blended_rmse": round(blend_rmse, 4),
            "improvement_pct": round((als_rmse - blend_rmse) / als_rmse * 100, 2),
            "blend_helps": blend_rmse < als_rmse,
        }
        print(f"  ALS only : {als_rmse:.4f}")
        print(f"  Blended  : {blend_rmse:.4f}")
        print(f"  Change   : {blend_report['improvement_pct']:+.2f}%")
        if enriched == 0:
            print(
                "\n  NOTE: no embedding here was built from plot text, so the content\n"
                "        signal is title wording and genre only. This number measures\n"
                "        the plumbing, not semantic retrieval."
            )

    summary = {
        "threshold": threshold,
        "catalog": stats.as_dict(),
        "rmse_by_rating_count": bucket_report,
        "cold_slice_blend": blend_report,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "cold_start.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {RESULTS_DIR / 'cold_start.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
