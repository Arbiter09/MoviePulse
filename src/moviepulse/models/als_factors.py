"""Serving-side view of a Spark MLlib ALS model.

The API must not depend on a SparkSession, so `jobs/train_als.py` exports
the fitted factor matrices to an npz and this class scores from them with
plain NumPy. Prediction is a dot product; a full-catalog scoring pass for
one user is a single (n_movies x rank) matrix-vector product, which is
what makes the uncached request path fast enough to be worth measuring
against the Redis path.

The artifact optionally carries bias vectors. When present the model is
`mu + b_u + b_i + p.q` (ALS fitted to bias residuals); when absent it is
the plain factorization `p.q`. Which one was exported is decided by the
training job on test RMSE.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from moviepulse.models.base import BaseRecommender


class ALSFactorModel(BaseRecommender):
    def __init__(
        self,
        user_ids: np.ndarray,
        movie_ids: np.ndarray,
        P: np.ndarray,
        Q: np.ndarray,
        mu: float = 0.0,
        b_u: np.ndarray | None = None,
        b_i: np.ndarray | None = None,
        seen_indptr: np.ndarray | None = None,
        seen_indices: np.ndarray | None = None,
    ) -> None:
        self.user_ids = user_ids
        self.movie_ids = movie_ids
        self.P = P
        self.Q = Q
        self.mu = float(mu)
        self.b_u = b_u
        self.b_i = b_i
        self.seen_indptr = seen_indptr
        self.seen_indices = seen_indices

        self.n_users = int(P.shape[0])
        self.n_movies = int(Q.shape[0])
        self.rank = int(P.shape[1])

    @property
    def has_bias(self) -> bool:
        return self.b_u is not None and self.b_i is not None

    @classmethod
    def load(cls, path: str | Path) -> "ALSFactorModel":
        data = np.load(Path(path))
        return cls(
            user_ids=data["user_ids"],
            movie_ids=data["movie_ids"],
            P=data["P"],
            Q=data["Q"],
            mu=float(data["mu"]) if "mu" in data else 0.0,
            b_u=data["b_u"] if "b_u" in data else None,
            b_i=data["b_i"] if "b_i" in data else None,
            seen_indptr=data["seen_indptr"] if "seen_indptr" in data else None,
            seen_indices=data["seen_indices"] if "seen_indices" in data else None,
        )

    def fit(self, train_df, n_users: int, n_movies: int):  # pragma: no cover - training lives in Spark
        raise NotImplementedError("Training happens in jobs/train_als.py; this class only serves a fitted model.")

    def predict(self, user_idx: np.ndarray, movie_idx: np.ndarray) -> np.ndarray:
        user_idx = np.asarray(user_idx)
        movie_idx = np.asarray(movie_idx)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            raw = np.sum(self.P[user_idx] * self.Q[movie_idx], axis=1)
        if self.has_bias:
            raw = self.mu + self.b_u[user_idx] + self.b_i[movie_idx] + raw
        return self.clip_ratings(self._check_finite(raw))

    def predict_scores_for_user(self, user_idx: int) -> np.ndarray:
        """Score the whole catalog for one user in a single matmul."""
        # Apple's Accelerate BLAS (numpy's default on macOS/arm64) reports
        # spurious divide/overflow/invalid warnings for float32 matmuls of
        # this shape. The factors here peak near 1.0 and a rank-100 dot
        # product cannot approach the float32 range, so the flags are noise
        # — but _check_finite verifies that rather than assuming it.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            raw = self.Q @ self.P[user_idx]
        if self.has_bias:
            raw = self.mu + self.b_u[user_idx] + self.b_i + raw
        return self.clip_ratings(self._check_finite(raw))

    @staticmethod
    def _check_finite(values: np.ndarray) -> np.ndarray:
        if not np.all(np.isfinite(values)):
            raise FloatingPointError("Non-finite ALS scores; the factor artifact is corrupt.")
        return values

    def seen_items(self, user_idx: int) -> np.ndarray:
        """Row indices of the movies this user rated in training."""
        if self.seen_indptr is None or self.seen_indices is None:
            return np.empty(0, dtype=np.int32)
        start, end = self.seen_indptr[user_idx], self.seen_indptr[user_idx + 1]
        return self.seen_indices[start:end]


def load_als_model(path: str | Path) -> ALSFactorModel:
    return ALSFactorModel.load(path)
