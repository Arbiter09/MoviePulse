import numpy as np
import pandas as pd
import pytest

from moviepulse.evaluation.ranking import precision_at_k
from moviepulse.models.base import BaseRecommender


class _StubRecommender(BaseRecommender):
    """A tiny fixed-scoring stub so precision_at_k can be tested without
    needing a real trained model."""

    def __init__(self, scores: dict[int, np.ndarray]) -> None:
        self.scores = scores  # user_idx -> array of length n_movies
        self.n_users = len(scores)
        self.n_movies = len(next(iter(scores.values())))

    def fit(self, train_df, n_users, n_movies):
        return self

    def predict(self, user_idx, movie_idx):
        return np.array([self.scores[u][m] for u, m in zip(user_idx, movie_idx)])

    def predict_scores_for_user(self, user_idx: int) -> np.ndarray:
        return self.scores[user_idx]


@pytest.fixture
def train_df() -> pd.DataFrame:
    return pd.DataFrame({"user_idx": [0, 0, 1], "movie_idx": [0, 1, 2], "rating": [5.0, 4.0, 3.0]})


@pytest.fixture
def test_df() -> pd.DataFrame:
    # user 0 considers movies 2 and 3 relevant (>=4); user 1 has nothing relevant.
    return pd.DataFrame(
        {
            "user_idx": [0, 0, 1],
            "movie_idx": [2, 3, 0],
            "rating": [5.0, 4.0, 2.0],
        }
    )


def test_precision_at_k_perfect_ranking(train_df, test_df):
    # 5 movies total; user 0's top-2 recs (after excluding train items 0,1)
    # are exactly the two relevant test items {2, 3}.
    scores = {
        0: np.array([0.0, 0.0, 10.0, 9.0, 1.0]),
        1: np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
    }
    model = _StubRecommender(scores)
    result = precision_at_k(model, train_df, test_df, k=2, relevance_threshold=4.0)

    # only user 0 has a relevant test item, and both top-2 recs are hits.
    assert result["n_users_evaluated"] == 1
    assert result["precision_at_k"] == pytest.approx(1.0)


def test_precision_at_k_no_hits():
    train_df = pd.DataFrame({"user_idx": [0], "movie_idx": [0], "rating": [5.0]})
    test_df = pd.DataFrame({"user_idx": [0], "movie_idx": [1], "rating": [5.0]})
    scores = {0: np.array([0.0, 0.0, 10.0])}  # top rec is movie 2, not the relevant movie 1
    model = _StubRecommender(scores)

    result = precision_at_k(model, train_df, test_df, k=1, relevance_threshold=4.0)
    assert result["precision_at_k"] == pytest.approx(0.0)


def test_precision_at_k_no_eligible_users_returns_zero():
    train_df = pd.DataFrame({"user_idx": [0], "movie_idx": [0], "rating": [5.0]})
    test_df = pd.DataFrame({"user_idx": [0], "movie_idx": [1], "rating": [1.0]})  # below threshold
    scores = {0: np.array([0.0, 0.0])}
    model = _StubRecommender(scores)

    result = precision_at_k(model, train_df, test_df, k=1, relevance_threshold=4.0)
    assert result["n_users_evaluated"] == 0
    assert result["precision_at_k"] == 0.0


def test_precision_at_k_excludes_training_items():
    train_df = pd.DataFrame({"user_idx": [0], "movie_idx": [2], "rating": [5.0]})
    test_df = pd.DataFrame({"user_idx": [0], "movie_idx": [1], "rating": [5.0]})
    # movie 2 (already seen in training) scores highest but must be excluded.
    scores = {0: np.array([0.0, 5.0, 10.0])}
    model = _StubRecommender(scores)

    result = precision_at_k(model, train_df, test_df, k=1, relevance_threshold=4.0)
    assert result["precision_at_k"] == pytest.approx(1.0)
