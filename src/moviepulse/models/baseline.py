"""Global-mean baseline predictor.

The simplest possible rating predictor: always predict the mean rating
observed in the training set. Every other model in this project is
benchmarked against this baseline to quantify actual lift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from moviepulse.models.base import BaseRecommender


class GlobalMeanBaseline(BaseRecommender):
    def __init__(self) -> None:
        self.global_mean_: float = 0.0
        self.n_users = 0
        self.n_movies = 0

    def fit(self, train_df: pd.DataFrame, n_users: int, n_movies: int) -> "GlobalMeanBaseline":
        self.n_users = n_users
        self.n_movies = n_movies
        self.global_mean_ = float(train_df["rating"].mean())
        return self

    def predict(self, user_idx: np.ndarray, movie_idx: np.ndarray) -> np.ndarray:
        user_idx = np.asarray(user_idx)
        return np.full(shape=user_idx.shape, fill_value=self.global_mean_, dtype=float)


class UserMeanBaseline(BaseRecommender):
    """Slightly stronger baseline: predict each user's own mean rating.

    Falls back to the global mean for users with no training ratings.
    Used as an additional sanity-check baseline alongside the pure
    global-mean predictor.
    """

    def __init__(self) -> None:
        self.global_mean_: float = 0.0
        self.user_means_: np.ndarray | None = None
        self.n_users = 0
        self.n_movies = 0

    def fit(self, train_df: pd.DataFrame, n_users: int, n_movies: int) -> "UserMeanBaseline":
        self.n_users = n_users
        self.n_movies = n_movies
        self.global_mean_ = float(train_df["rating"].mean())

        means = train_df.groupby("user_idx")["rating"].mean()
        self.user_means_ = np.full(n_users, self.global_mean_, dtype=float)
        self.user_means_[means.index.to_numpy()] = means.to_numpy()
        return self

    def predict(self, user_idx: np.ndarray, movie_idx: np.ndarray) -> np.ndarray:
        assert self.user_means_ is not None, "call fit() first"
        user_idx = np.asarray(user_idx)
        return self.user_means_[user_idx]
