#!/usr/bin/env python
"""Train the final hybrid model with tuned hyperparameters and persist it.

Reads the winning ALS config from results/hyperparameter_tuning_summary.json
(falls back to sane defaults if that file doesn't exist yet), retrains on
*all* available ratings (train + test combined — evaluation is done, so a
deployed model should see every rating we have), and saves the artifact
the FastAPI service loads at startup.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.config import get_settings  # noqa: E402
from moviepulse.models.content_features import build_item_features  # noqa: E402
from moviepulse.models.hybrid import HybridRecommender  # noqa: E402
from moviepulse.models.persistence import save_hybrid_model  # noqa: E402

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results"

DEFAULT_ALS_CONFIG = {"n_factors": 50, "reg": 0.08, "bias_reg": 5.0}
DEFAULT_HYBRID_CONFIG = {"content_top_k": 50, "alpha_max": 1.0, "tau": 3.0}
N_ITERATIONS = 15


def load_tuned_als_config() -> dict:
    tuning_path = RESULTS_DIR / "hyperparameter_tuning_summary.json"
    if not tuning_path.exists():
        print(f"No tuning summary found at {tuning_path}, using defaults: {DEFAULT_ALS_CONFIG}")
        return DEFAULT_ALS_CONFIG
    with open(tuning_path) as fh:
        summary = json.load(fh)
    return summary["best_config"]


def load_tuned_hybrid_config() -> dict:
    sweep_path = RESULTS_DIR / "rmse_summary.json"
    if not sweep_path.exists():
        return DEFAULT_HYBRID_CONFIG
    with open(sweep_path) as fh:
        summary = json.load(fh)
    return {
        "content_top_k": summary.get("content_params", {}).get("top_k", DEFAULT_HYBRID_CONFIG["content_top_k"]),
        "alpha_max": summary.get("best_alpha_max", DEFAULT_HYBRID_CONFIG["alpha_max"]),
        "tau": summary.get("best_tau", DEFAULT_HYBRID_CONFIG["tau"]),
    }


def main() -> int:
    settings = get_settings()

    with open(PROCESSED_DIR / "id_maps.json") as fh:
        meta = json.load(fh)
    n_users, n_movies = meta["n_users"], meta["n_movies"]

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    all_ratings_df = pd.concat([train_df, test_df], ignore_index=True)

    movies_df = pd.read_csv(PROCESSED_DIR / "movies.csv").sort_values("movie_idx").reset_index(drop=True)
    item_features, _ = build_item_features(movies_df)

    als_config = load_tuned_als_config()
    hybrid_config = load_tuned_hybrid_config()
    print(f"ALS config (from hyperparameter search): {als_config}")
    print(f"Hybrid blend config (from validation sweep): {hybrid_config}")
    print(f"Training on {len(all_ratings_df):,} ratings (train + test combined) for deployment...")

    t0 = time.time()
    model = HybridRecommender(n_iterations=N_ITERATIONS, **als_config, **hybrid_config)
    model.fit(all_ratings_df, n_users, n_movies, item_features=item_features)
    fit_time = time.time() - t0
    print(f"Fit time: {fit_time:.1f}s")

    artifact_path = settings.resolve_path(settings.hybrid_model_path)
    save_hybrid_model(model, artifact_path)
    print(f"Saved model artifact to {artifact_path} (+ {artifact_path.with_suffix('.meta.json').name})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
