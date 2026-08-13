"""Shared interface for all recommenders in this project.

Every model (global-mean baseline, the NumPy ALS used for the
regularization comparison, and the served Spark ALS factors) implements
the same small contract so the evaluation harness and API layer can work
with any of them interchangeably.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class BaseRecommender(ABC):
    """Common interface: fit on a ratings frame, predict, and rank."""

    n_users: int
    n_movies: int

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, n_users: int, n_movies: int) -> "BaseRecommender":
        """Fit the model on a train_df with columns [user_idx, movie_idx, rating]."""

    @abstractmethod
    def predict(self, user_idx: np.ndarray, movie_idx: np.ndarray) -> np.ndarray:
        """Predict ratings for parallel arrays of (user_idx, movie_idx) pairs."""

    def predict_scores_for_user(self, user_idx: int) -> np.ndarray:
        """Predicted score for every movie for a single user. Shape: (n_movies,)."""
        movie_ids = np.arange(self.n_movies)
        user_ids = np.full_like(movie_ids, fill_value=user_idx)
        return self.predict(user_ids, movie_ids)

    def recommend(
        self,
        user_idx: int,
        top_n: int = 10,
        exclude_movie_idx: np.ndarray | None = None,
    ) -> list[tuple[int, float]]:
        """Return the top_n (movie_idx, score) pairs for a user, highest first."""
        scores = self.predict_scores_for_user(user_idx).astype(float)
        n_excluded = 0
        if exclude_movie_idx is not None and len(exclude_movie_idx) > 0:
            scores[exclude_movie_idx] = -np.inf
            n_excluded = len(np.unique(exclude_movie_idx))
        # Cap top_n to the number of *eligible* (non-excluded) candidates,
        # otherwise a small catalog with heavy exclusions could return
        # -inf-scored, already-excluded items to pad out the list.
        top_n = max(0, min(top_n, len(scores) - n_excluded))
        if top_n == 0:
            return []
        top_idx = np.argpartition(-scores, top_n - 1)[:top_n]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(int(i), float(scores[i])) for i in top_idx]

    def clip_ratings(self, values: np.ndarray, lo: float = 1.0, hi: float = 5.0) -> np.ndarray:
        return np.clip(values, lo, hi)
