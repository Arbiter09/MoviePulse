"""Hybrid recommender: a confidence-adaptive blend of ALS (collaborative)
and content-based (genre/decade) predictions.

    alpha(i)  = alpha_max * n_i / (n_i + tau)
    hybrid(u, i) = alpha(i) * als(u, i) + (1 - alpha(i)) * content(u, i)

where `n_i` is how many training ratings item `i` has. The weight on the
collaborative signal grows with how much rating history an item has
accumulated: well-rated items lean almost entirely on ALS, while sparse
or cold items lean more on content similarity, where ALS has little to
work with. `alpha_max` and `tau` are not hand-picked — `tune_hybrid_weight`
grid-searches both against a validation slice carved out of the training
data (never the final test set).

Note on the real result (see results/rmse_summary.json): on MovieLens 1M
the vast majority of items are densely rated (98%+ of test ratings are
for items with 30+ training ratings), so ALS alone already captures
almost all of the achievable RMSE reduction and the confidence-adaptive
blend only moves the aggregate metric by a small amount. Its real value
shows up on the sparse tail of items, which is exactly where a
production system needs a fallback signal the most.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from moviepulse.evaluation.metrics import rmse
from moviepulse.models.als import ALSRecommender
from moviepulse.models.base import BaseRecommender
from moviepulse.models.content import ContentBasedRecommender


class HybridRecommender(BaseRecommender):
    def __init__(
        self,
        n_factors: int = 50,
        reg: float = 0.08,
        bias_reg: float = 5.0,
        n_iterations: int = 15,
        content_top_k: int = 50,
        alpha_max: float = 0.97,
        tau: float = 5.0,
        random_state: int = 42,
    ) -> None:
        self.alpha_max = alpha_max
        self.tau = tau
        self.als = ALSRecommender(
            n_factors=n_factors,
            reg=reg,
            bias_reg=bias_reg,
            n_iterations=n_iterations,
            random_state=random_state,
        )
        self.content = ContentBasedRecommender(top_k=content_top_k)
        self.n_users = 0
        self.n_movies = 0
        self.item_counts_: np.ndarray | None = None

    def fit(
        self,
        train_df: pd.DataFrame,
        n_users: int,
        n_movies: int,
        item_features: np.ndarray | None = None,
    ) -> "HybridRecommender":
        if item_features is None:
            raise ValueError("HybridRecommender.fit requires item_features=<(n_movies, d) array>")

        self.n_users = n_users
        self.n_movies = n_movies
        self.item_counts_ = np.bincount(train_df["movie_idx"].to_numpy(), minlength=n_movies).astype(float)
        self.als.fit(train_df, n_users, n_movies)
        self.content.fit(train_df, n_users, n_movies, item_features=item_features)
        return self

    def _alpha_for_items(self, movie_idx: np.ndarray) -> np.ndarray:
        assert self.item_counts_ is not None, "call fit() first"
        counts = self.item_counts_[movie_idx]
        if self.tau <= 0:
            return np.full_like(counts, self.alpha_max)
        return self.alpha_max * counts / (counts + self.tau)

    def predict(self, user_idx: np.ndarray, movie_idx: np.ndarray) -> np.ndarray:
        als_pred = self.als.predict(user_idx, movie_idx)
        content_pred = self.content.predict(user_idx, movie_idx)
        alpha_item = self._alpha_for_items(np.asarray(movie_idx))
        blended = alpha_item * als_pred + (1 - alpha_item) * content_pred
        return self.clip_ratings(blended)

    def seen_items(self, user_idx: int) -> np.ndarray:
        """Movie indices this user has already rated, for excluding
        already-seen items from a recommendation list."""
        return self.content.seen_items(user_idx)

    def predict_components(self, user_idx: np.ndarray, movie_idx: np.ndarray) -> dict[str, np.ndarray]:
        """Expose the individual component predictions, mainly for debugging/analysis."""
        als_pred = self.als.predict(user_idx, movie_idx)
        content_pred = self.content.predict(user_idx, movie_idx)
        alpha_item = self._alpha_for_items(np.asarray(movie_idx))
        blended = self.clip_ratings(alpha_item * als_pred + (1 - alpha_item) * content_pred)
        return {"als": als_pred, "content": content_pred, "hybrid": blended, "alpha": alpha_item}


def tune_hybrid_weight(
    als_val_pred: np.ndarray,
    content_val_pred: np.ndarray,
    val_ratings: np.ndarray,
    val_item_counts: np.ndarray,
    alpha_max_grid: np.ndarray | None = None,
    tau_grid: np.ndarray | None = None,
) -> tuple[float, float, list[dict[str, float]]]:
    """Grid-search (alpha_max, tau) against precomputed component
    predictions on a validation split. Returns (best_alpha_max, best_tau,
    full sweep) so the search is reproducible and loggable.
    """
    if alpha_max_grid is None:
        alpha_max_grid = np.array([0.85, 0.9, 0.95, 0.97, 1.0])
    if tau_grid is None:
        tau_grid = np.array([0.0, 3.0, 5.0, 10.0, 20.0, 40.0])

    val_item_counts = val_item_counts.astype(float)
    results = []
    best = (alpha_max_grid[0], tau_grid[0], float("inf"))

    for alpha_max in alpha_max_grid:
        for tau in tau_grid:
            if tau <= 0:
                alpha_item = np.full_like(val_item_counts, alpha_max)
            else:
                alpha_item = alpha_max * val_item_counts / (val_item_counts + tau)
            blended = np.clip(alpha_item * als_val_pred + (1 - alpha_item) * content_val_pred, 1.0, 5.0)
            val_rmse = rmse(val_ratings, blended)
            results.append({"alpha_max": float(alpha_max), "tau": float(tau), "val_rmse": val_rmse})
            if val_rmse < best[2]:
                best = (float(alpha_max), float(tau), val_rmse)

    return best[0], best[1], results
