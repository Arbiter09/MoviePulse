import numpy as np
import pandas as pd
import pytest

from moviepulse.models.content_features import build_item_features
from moviepulse.models.hybrid import HybridRecommender, tune_hybrid_weight


@pytest.fixture
def toy_movies() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "movie_idx": [0, 1, 2, 3, 4],
            "title": [f"Movie {i} (199{i})" for i in range(5)],
            "genres": ["Action|Thriller", "Action|Comedy", "Romance", "Comedy", "Drama|Romance"],
        }
    )


@pytest.fixture
def toy_ratings() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for u in range(10):
        for m in rng.choice(5, size=3, replace=False):
            rows.append((u, int(m), float(rng.integers(1, 6))))
    return pd.DataFrame(rows, columns=["user_idx", "movie_idx", "rating"])


def test_hybrid_fit_and_predict_shapes(toy_movies, toy_ratings):
    feats, _ = build_item_features(toy_movies)
    model = HybridRecommender(n_factors=4, reg=0.1, n_iterations=5, content_top_k=3)
    model.fit(toy_ratings, n_users=10, n_movies=5, item_features=feats)

    preds = model.predict(toy_ratings["user_idx"].to_numpy(), toy_ratings["movie_idx"].to_numpy())
    assert preds.shape == (len(toy_ratings),)
    assert preds.min() >= 1.0
    assert preds.max() <= 5.0


def test_hybrid_alpha_shifts_toward_content_for_sparse_items(toy_movies, toy_ratings):
    feats, _ = build_item_features(toy_movies)
    model = HybridRecommender(n_factors=4, reg=0.1, n_iterations=5, content_top_k=3, alpha_max=0.9, tau=5.0)
    model.fit(toy_ratings, n_users=10, n_movies=5, item_features=feats)

    counts = model.item_counts_
    sparsest_item = int(np.argmin(counts))
    densest_item = int(np.argmax(counts))

    alpha_sparse = model._alpha_for_items(np.array([sparsest_item]))[0]
    alpha_dense = model._alpha_for_items(np.array([densest_item]))[0]
    assert alpha_sparse <= alpha_dense


def test_hybrid_predict_components_matches_blend_formula(toy_movies, toy_ratings):
    feats, _ = build_item_features(toy_movies)
    model = HybridRecommender(n_factors=4, reg=0.1, n_iterations=5, content_top_k=3, alpha_max=0.8, tau=2.0)
    model.fit(toy_ratings, n_users=10, n_movies=5, item_features=feats)

    u = toy_ratings["user_idx"].to_numpy()
    m = toy_ratings["movie_idx"].to_numpy()
    comps = model.predict_components(u, m)

    expected = np.clip(comps["alpha"] * comps["als"] + (1 - comps["alpha"]) * comps["content"], 1.0, 5.0)
    assert np.allclose(comps["hybrid"], expected)


def test_tune_hybrid_weight_picks_best_by_rmse():
    als_pred = np.array([4.0, 4.0, 4.0, 4.0])
    content_pred = np.array([1.0, 1.0, 1.0, 1.0])
    val_ratings = np.array([4.0, 4.0, 4.0, 4.0])  # matches ALS perfectly
    item_counts = np.array([100, 100, 100, 100])

    best_alpha_max, best_tau, sweep = tune_hybrid_weight(
        als_pred, content_pred, val_ratings, item_counts,
        alpha_max_grid=np.array([0.0, 0.5, 1.0]),
        tau_grid=np.array([0.0]),
    )
    assert best_alpha_max == 1.0
    assert len(sweep) == 3
