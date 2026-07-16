import numpy as np

from moviepulse.models.base import BaseRecommender


class _FixedScoreModel(BaseRecommender):
    def __init__(self, scores: np.ndarray) -> None:
        self.n_users = 1
        self.n_movies = len(scores)
        self._scores = scores

    def fit(self, train_df, n_users, n_movies):
        return self

    def predict(self, user_idx, movie_idx):
        return self._scores[movie_idx]

    def predict_scores_for_user(self, user_idx: int) -> np.ndarray:
        return self._scores


def test_recommend_caps_top_n_to_non_excluded_candidates():
    # 4 movies total; 3 are excluded, leaving only 1 eligible candidate.
    model = _FixedScoreModel(np.array([5.0, 4.0, 3.0, 2.0]))
    recs = model.recommend(0, top_n=10, exclude_movie_idx=np.array([0, 1, 2]))

    assert len(recs) == 1
    assert recs[0][0] == 3
    assert np.isfinite(recs[0][1])


def test_recommend_returns_empty_list_when_everything_excluded():
    model = _FixedScoreModel(np.array([5.0, 4.0]))
    recs = model.recommend(0, top_n=5, exclude_movie_idx=np.array([0, 1]))
    assert recs == []


def test_recommend_handles_duplicate_exclude_indices():
    model = _FixedScoreModel(np.array([5.0, 4.0, 3.0]))
    recs = model.recommend(0, top_n=5, exclude_movie_idx=np.array([0, 0, 0]))
    assert len(recs) == 2
    assert {m for m, _ in recs} == {1, 2}


def test_recommend_without_exclusions_returns_top_n_sorted_desc():
    model = _FixedScoreModel(np.array([1.0, 5.0, 3.0, 2.0]))
    recs = model.recommend(0, top_n=2)
    assert [m for m, _ in recs] == [1, 2]
