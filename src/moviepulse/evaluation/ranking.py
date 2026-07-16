"""Top-N ranking metrics (Precision@K) for recommender evaluation.

Rating-prediction RMSE tells you how close predicted scores are to true
ratings, but it says nothing about whether the *top of the ranked list*
that gets shown to a user is actually good. Precision@K measures that
directly: of the K items the model would surface, how many did the user
actually enjoy in the held-out test data?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from moviepulse.models.base import BaseRecommender


def _items_by_user(df: pd.DataFrame, user_col: str = "user_idx", item_col: str = "movie_idx") -> dict[int, np.ndarray]:
    return {user: group[item_col].to_numpy() for user, group in df.groupby(user_col)}


def precision_at_k(
    model: BaseRecommender,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    k: int = 10,
    relevance_threshold: float = 4.0,
    user_sample: np.ndarray | None = None,
) -> dict[str, float]:
    """Average Precision@K over users who have at least one "relevant"
    (rating >= relevance_threshold) item in the test set.

    For each such user we ask the model for its top-K recommendations
    from the full catalog, excluding items the user already rated in
    training, and measure what fraction of those K recommendations land
    on an item the user actually rated >= relevance_threshold in the
    held-out test data.
    """
    seen_by_user = _items_by_user(train_df)

    relevant_test = test_df[test_df["rating"] >= relevance_threshold]
    relevant_by_user = _items_by_user(relevant_test)

    eligible_users = np.array(sorted(relevant_by_user.keys()))
    if user_sample is not None:
        eligible_users = np.intersect1d(eligible_users, user_sample)

    if len(eligible_users) == 0:
        return {"precision_at_k": 0.0, "n_users_evaluated": 0, "k": k}

    total_hits = 0
    for user in eligible_users:
        train_items = seen_by_user.get(int(user), np.array([], dtype=int))
        recs = model.recommend(int(user), top_n=k, exclude_movie_idx=train_items)
        rec_items = {movie_idx for movie_idx, _ in recs}
        relevant_items = set(relevant_by_user[user].tolist())
        total_hits += len(rec_items & relevant_items)

    precision = total_hits / (len(eligible_users) * k)
    return {
        "precision_at_k": float(precision),
        "n_users_evaluated": int(len(eligible_users)),
        "k": k,
    }
