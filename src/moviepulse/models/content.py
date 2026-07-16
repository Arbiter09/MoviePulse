"""Content-based recommender: item-item similarity in genre/decade space.

For a candidate movie `i`, the predicted rating for user `u` is a
similarity-weighted average of the ratings `u` already gave to movies
similar to `i` in content space (restricted to the `top_k` most similar
rated movies, to keep predictions local to genuinely-related titles).
This never looks at other users' ratings — it is a pure content model,
meant to complement (not replace) the collaborative ALS component.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from moviepulse.models.base import BaseRecommender


class ContentBasedRecommender(BaseRecommender):
    def __init__(self, top_k: int = 50) -> None:
        self.top_k = top_k
        self.n_users = 0
        self.n_movies = 0
        self.item_features_: np.ndarray | None = None
        self.similarity_: np.ndarray | None = None
        self.global_mean_: float = 0.0
        self.user_means_: np.ndarray | None = None
        self._by_user: sp.csr_matrix | None = None

    def fit(
        self,
        train_df: pd.DataFrame,
        n_users: int,
        n_movies: int,
        item_features: np.ndarray | None = None,
    ) -> "ContentBasedRecommender":
        if item_features is None:
            raise ValueError("ContentBasedRecommender.fit requires item_features=<(n_movies, d) array>")

        self.n_users = n_users
        self.n_movies = n_movies
        self.item_features_ = item_features
        # Rows of item_features are already L2-normalized, so the dot
        # product below is exactly cosine similarity. (np.errstate here
        # silences spurious divide/overflow RuntimeWarnings that Apple's
        # Accelerate BLAS emits for some matmul shapes; see als.py for
        # the same issue with a longer explanation.)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            self.similarity_ = item_features @ item_features.T
        if not np.all(np.isfinite(self.similarity_)):
            raise FloatingPointError("Non-finite values in item-item content similarity matrix.")

        user_idx = train_df["user_idx"].to_numpy()
        movie_idx = train_df["movie_idx"].to_numpy()
        ratings = train_df["rating"].to_numpy(dtype=float)

        self.global_mean_ = float(ratings.mean())
        means = train_df.groupby("user_idx")["rating"].mean()
        self.user_means_ = np.full(n_users, self.global_mean_, dtype=float)
        self.user_means_[means.index.to_numpy()] = means.to_numpy()

        self._by_user = sp.csr_matrix((ratings, (user_idx, movie_idx)), shape=(n_users, n_movies))
        return self

    def seen_items(self, user_idx: int) -> np.ndarray:
        """Movie indices this user has already rated (train-time), used to
        exclude already-seen items from recommendations."""
        assert self._by_user is not None, "call fit() first"
        indptr, indices = self._by_user.indptr, self._by_user.indices
        return indices[indptr[user_idx] : indptr[user_idx + 1]]

    def predict(self, user_idx: np.ndarray, movie_idx: np.ndarray) -> np.ndarray:
        assert self.similarity_ is not None and self._by_user is not None, "call fit() first"
        user_idx = np.asarray(user_idx)
        movie_idx = np.asarray(movie_idx)
        out = np.empty(len(user_idx), dtype=float)

        indptr, indices, data = self._by_user.indptr, self._by_user.indices, self._by_user.data

        # Group query pairs by user so the (rated-items x candidate-items)
        # similarity slice is only built once per user, not once per pair.
        order = np.argsort(user_idx, kind="stable")
        sorted_users = user_idx[order]
        boundaries = np.searchsorted(sorted_users, np.unique(sorted_users))
        unique_users = np.unique(sorted_users)
        boundaries = np.append(boundaries, len(sorted_users))

        for pos, u in enumerate(unique_users):
            start_q, end_q = boundaries[pos], boundaries[pos + 1]
            query_positions = order[start_q:end_q]
            query_movies = movie_idx[query_positions]

            r_start, r_end = indptr[u], indptr[u + 1]
            rated_items = indices[r_start:r_end]
            rated_values = data[r_start:r_end]

            if len(rated_items) == 0:
                out[query_positions] = self.global_mean_
                continue

            sims = self.similarity_[np.ix_(query_movies, rated_items)]  # (n_query, n_rated)

            if self.top_k < sims.shape[1]:
                k = self.top_k
                top_idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
                mask = np.zeros_like(sims, dtype=bool)
                np.put_along_axis(mask, top_idx, True, axis=1)
                sims = np.where(mask, sims, 0.0)

            sims = np.clip(sims, 0.0, None)  # ignore negative similarity, keep weights non-negative
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                weighted_sum = sims @ rated_values
            weight_total = sims.sum(axis=1)

            preds = np.divide(
                weighted_sum,
                weight_total,
                out=np.full(len(query_movies), self.user_means_[u]),
                where=weight_total > 1e-9,
            )
            out[query_positions] = preds

        return self.clip_ratings(out)
