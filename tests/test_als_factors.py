"""Tests for the serving-side ALS factor model.

The artifact these read is produced by jobs/train_als.py; the fixtures
here build the same structure by hand so the tests need neither Spark nor
a trained model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.models.als_factors import ALSFactorModel, load_als_model  # noqa: E402


@pytest.fixture
def model() -> ALSFactorModel:
    # 3 users x 4 movies, rank 2. User 0 likes the first latent dimension,
    # which movies 0 and 1 carry.
    P = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
    Q = np.array([[2.0, 0.0], [1.5, 0.0], [0.0, 2.0], [0.0, 1.0]], dtype=np.float32)
    return ALSFactorModel(
        user_ids=np.array([10, 20, 30], dtype=np.int32),
        movie_ids=np.array([100, 200, 300, 400], dtype=np.int32),
        P=P,
        Q=Q,
        seen_indptr=np.array([0, 1, 1, 3], dtype=np.int64),
        seen_indices=np.array([0, 2, 3], dtype=np.int32),
    )


def test_shapes(model):
    assert (model.n_users, model.n_movies, model.rank) == (3, 4, 2)


def test_predict_is_dot_product(model):
    scores = model.predict(np.array([0, 1]), np.array([0, 2]))
    # user0.movie0 = 1*2 = 2 ; user1.movie2 = 1*2 = 2
    assert scores == pytest.approx([2.0, 2.0])


def test_predictions_are_clipped_to_rating_scale(model):
    scores = model.predict(np.arange(3), np.array([0, 0, 0]))
    assert np.all(scores >= 1.0) and np.all(scores <= 5.0)


def test_scores_for_user_matches_pairwise_predict(model):
    full = model.predict_scores_for_user(0)
    pairwise = model.predict(np.zeros(4, dtype=int), np.arange(4))
    assert full == pytest.approx(pairwise)


def test_seen_items_returns_that_users_training_rows(model):
    assert model.seen_items(0).tolist() == [0]
    assert model.seen_items(1).tolist() == []
    assert model.seen_items(2).tolist() == [2, 3]


def test_recommend_excludes_seen(model):
    recs = model.recommend(0, top_n=4, exclude_movie_idx=model.seen_items(0))
    assert 0 not in [idx for idx, _ in recs]
    assert len(recs) == 3


def test_recommend_is_sorted_descending(model):
    scores = [s for _, s in model.recommend(0, top_n=4)]
    assert scores == sorted(scores, reverse=True)


def test_bias_variant_adds_bias_terms():
    P = np.array([[1.0]], dtype=np.float32)
    Q = np.array([[1.0]], dtype=np.float32)
    m = ALSFactorModel(
        user_ids=np.array([1], dtype=np.int32),
        movie_ids=np.array([1], dtype=np.int32),
        P=P,
        Q=Q,
        mu=3.0,
        b_u=np.array([0.2], dtype=np.float32),
        b_i=np.array([0.1], dtype=np.float32),
    )
    assert m.has_bias
    # 3.0 + 0.2 + 0.1 + (1*1) = 4.3
    assert m.predict(np.array([0]), np.array([0])) == pytest.approx([4.3], abs=1e-5)


def test_roundtrip_through_npz(model, tmp_path):
    path = tmp_path / "factors.npz"
    np.savez_compressed(
        path,
        user_ids=model.user_ids,
        movie_ids=model.movie_ids,
        P=model.P,
        Q=model.Q,
        mu=np.float32(0.0),
        seen_indptr=model.seen_indptr,
        seen_indices=model.seen_indices,
    )
    loaded = load_als_model(path)
    assert loaded.predict_scores_for_user(0) == pytest.approx(model.predict_scores_for_user(0))
    assert loaded.seen_items(2).tolist() == [2, 3]


def test_non_finite_factors_raise_rather_than_serve_garbage():
    m = ALSFactorModel(
        user_ids=np.array([1], dtype=np.int32),
        movie_ids=np.array([1], dtype=np.int32),
        P=np.array([[np.inf]], dtype=np.float32),
        Q=np.array([[1.0]], dtype=np.float32),
    )
    with pytest.raises(FloatingPointError):
        m.predict_scores_for_user(0)
