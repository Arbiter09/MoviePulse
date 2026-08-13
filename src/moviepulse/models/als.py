"""Regularized Alternating Least Squares (ALS) matrix factorization.

Explicit-feedback ALS with global/user/item bias terms:

    r_hat(u, i) = mu + b_u[u] + b_i[i] + p_u . q_i

Each ALS sweep alternately re-estimates:
  1. user biases  b_u  (closed-form, vectorized over all users at once)
  2. item biases   b_i  (closed-form, vectorized over all items at once)
  3. user factors  P    (per-user regularized least squares against the
                          items that user rated)
  4. item factors  Q    (per-item regularized least squares against the
                          users who rated that item)

Biases are cheap to vectorize fully with `np.bincount`. The factor steps
require solving one small (k x k) linear system per user/item because
each user/item has a different subset of the training matrix; this is
the standard ALS pattern (same shape of computation as Spark MLlib's
ALS-WR) and is fast because k is small relative to the number of users
and items.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from moviepulse.models.base import BaseRecommender


class ALSRecommender(BaseRecommender):
    def __init__(
        self,
        n_factors: int = 50,
        reg: float = 0.1,
        bias_reg: float = 5.0,
        n_iterations: int = 15,
        random_state: int = 42,
        verbose: bool = False,
        scale_reg: bool = True,
    ) -> None:
        """
        scale_reg
            True  -> ALS-WR (Zhou et al. 2008): the ridge penalty on each
                     user/item is multiplied by that entity's rating count.
            False -> plain L2: one fixed lambda for everyone, regardless of
                     how much evidence supports the row.

            This toggle exists to make the overfitting comparison in
            scripts/overfitting_narrative.py reproducible. It is not
            expressible in Spark MLlib, whose ALS always applies the
            count-scaled form with no option to disable it — which is why
            this NumPy implementation is retained alongside the MLlib
            training path.
        """
        self.n_factors = n_factors
        self.reg = reg
        self.bias_reg = bias_reg
        self.n_iterations = n_iterations
        self.random_state = random_state
        self.verbose = verbose
        self.scale_reg = scale_reg

        self.n_users = 0
        self.n_movies = 0
        self.mu_: float = 0.0
        self.b_u_: np.ndarray | None = None
        self.b_i_: np.ndarray | None = None
        self.P_: np.ndarray | None = None
        self.Q_: np.ndarray | None = None

    def fit(self, train_df: pd.DataFrame, n_users: int, n_movies: int) -> "ALSRecommender":
        self.n_users = n_users
        self.n_movies = n_movies

        user_idx = train_df["user_idx"].to_numpy()
        movie_idx = train_df["movie_idx"].to_numpy()
        ratings = train_df["rating"].to_numpy(dtype=float)

        self.mu_ = float(ratings.mean())

        rng = np.random.default_rng(self.random_state)
        k = self.n_factors
        self.P_ = rng.normal(scale=0.1, size=(n_users, k))
        self.Q_ = rng.normal(scale=0.1, size=(n_movies, k))
        self.b_u_ = np.zeros(n_users)
        self.b_i_ = np.zeros(n_movies)

        user_counts = np.bincount(user_idx, minlength=n_users).astype(float)
        item_counts = np.bincount(movie_idx, minlength=n_movies).astype(float)

        # CSR by user gives, for each user, the (item, rating) pairs needed
        # for that user's least-squares solve; CSR by item gives the
        # symmetric view for item updates.
        by_user = sp.csr_matrix((ratings, (user_idx, movie_idx)), shape=(n_users, n_movies))
        by_item = sp.csr_matrix((ratings, (movie_idx, user_idx)), shape=(n_movies, n_users))

        eye_k = np.eye(k)

        for iteration in range(self.n_iterations):
            t0 = time.time()

            pred = self.mu_ + self.b_u_[user_idx] + self.b_i_[movie_idx] + np.sum(
                self.P_[user_idx] * self.Q_[movie_idx], axis=1
            )

            target_bu = ratings - self.mu_ - self.b_i_[movie_idx] - np.sum(
                self.P_[user_idx] * self.Q_[movie_idx], axis=1
            )
            self.b_u_ = np.bincount(user_idx, weights=target_bu, minlength=n_users) / (
                user_counts + self.bias_reg
            )

            target_bi = ratings - self.mu_ - self.b_u_[user_idx] - np.sum(
                self.P_[user_idx] * self.Q_[movie_idx], axis=1
            )
            self.b_i_ = np.bincount(movie_idx, weights=target_bi, minlength=n_movies) / (
                item_counts + self.bias_reg
            )

            self.P_ = self._solve_factors(by_user, self.Q_, self.b_u_, self.b_i_, self.mu_, eye_k)
            self.Q_ = self._solve_factors(by_item, self.P_, self.b_i_, self.b_u_, self.mu_, eye_k)

            if self.verbose:
                train_rmse = float(np.sqrt(np.mean((ratings - pred) ** 2)))
                print(f"  [ALS] iter {iteration + 1}/{self.n_iterations}  train_rmse={train_rmse:.4f}  ({time.time() - t0:.1f}s)")

        return self

    def _solve_factors(
        self,
        by_row: sp.csr_matrix,
        other_factors: np.ndarray,
        row_bias: np.ndarray,
        col_bias: np.ndarray,
        mu: float,
        eye_k: np.ndarray,
    ) -> np.ndarray:
        """Closed-form regularized least squares, one row (user or item) at a time.

        `by_row` is CSR with each row holding the ratings for one entity
        (a user or an item) against the *other* entity's index in its
        column positions. `other_factors` is that other entity's current
        factor matrix.

        With `scale_reg=True` (the default) this is ALS-WR regularization
        (Zhou et al., 2008): the ridge penalty for a row is scaled by that
        row's own rating count, so heavily-rated and sparsely-rated
        users/items are regularized proportionally rather than with one
        fixed lambda for everyone. With `scale_reg=False` it is plain L2.
        """
        n_rows = by_row.shape[0]
        k = other_factors.shape[1]
        out = np.empty((n_rows, k))

        indptr = by_row.indptr
        indices = by_row.indices
        data = by_row.data

        # Apple's Accelerate BLAS (used by numpy on macOS/arm64) emits
        # spurious divide/overflow/invalid RuntimeWarnings for some small
        # matmul shapes (e.g. a single-rating row's 1xk @ kx1). Values
        # stay finite; we verify that explicitly below rather than trust
        # the warning.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            for row in range(n_rows):
                start, end = indptr[row], indptr[row + 1]
                if start == end:
                    out[row] = 0.0
                    continue
                cols = indices[start:end]
                vals = data[start:end]
                F = other_factors[cols]  # (n_ratings_for_row, k)
                residual = vals - mu - row_bias[row] - col_bias[cols]
                # ALS-WR scales the penalty by this row's rating count;
                # plain L2 applies the same lambda to every row.
                penalty = self.reg * (len(cols) if self.scale_reg else 1.0)
                A = F.T @ F + penalty * eye_k
                b = F.T @ residual
                out[row] = np.linalg.solve(A, b)

        if not np.all(np.isfinite(out)):
            raise FloatingPointError("Non-finite values produced during ALS factor update; check regularization.")

        return out

    def predict(self, user_idx: np.ndarray, movie_idx: np.ndarray) -> np.ndarray:
        assert self.P_ is not None and self.Q_ is not None, "call fit() first"
        user_idx = np.asarray(user_idx)
        movie_idx = np.asarray(movie_idx)
        raw = (
            self.mu_
            + self.b_u_[user_idx]
            + self.b_i_[movie_idx]
            + np.sum(self.P_[user_idx] * self.Q_[movie_idx], axis=1)
        )
        return self.clip_ratings(raw)
