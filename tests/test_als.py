import numpy as np
import pandas as pd
import pytest

from moviepulse.models.als import ALSRecommender


@pytest.fixture
def synthetic_ratings() -> tuple[pd.DataFrame, int, int]:
    """A small but structured ratings frame: two clear user 'taste' clusters."""
    rng = np.random.default_rng(0)
    n_users, n_movies = 40, 25
    true_p = rng.normal(size=(n_users, 3))
    true_q = rng.normal(size=(n_movies, 3))
    rows = []
    for u in range(n_users):
        rated_movies = rng.choice(n_movies, size=12, replace=False)
        for m in rated_movies:
            raw = 3.0 + true_p[u] @ true_q[m]
            rating = float(np.clip(round(raw), 1, 5))
            rows.append((u, m, rating))
    df = pd.DataFrame(rows, columns=["user_idx", "movie_idx", "rating"])
    return df, n_users, n_movies


def test_als_fit_produces_correct_shapes(synthetic_ratings):
    df, n_users, n_movies = synthetic_ratings
    model = ALSRecommender(n_factors=5, reg=0.1, n_iterations=5, random_state=1)
    model.fit(df, n_users, n_movies)

    assert model.P_.shape == (n_users, 5)
    assert model.Q_.shape == (n_movies, 5)
    assert model.b_u_.shape == (n_users,)
    assert model.b_i_.shape == (n_movies,)
    assert np.isfinite(model.P_).all()
    assert np.isfinite(model.Q_).all()


def test_als_predictions_are_clipped_to_rating_range(synthetic_ratings):
    df, n_users, n_movies = synthetic_ratings
    model = ALSRecommender(n_factors=5, reg=0.1, n_iterations=5, random_state=1)
    model.fit(df, n_users, n_movies)

    preds = model.predict(
        np.repeat(np.arange(n_users), n_movies), np.tile(np.arange(n_movies), n_users)
    )
    assert preds.min() >= 1.0
    assert preds.max() <= 5.0


def test_als_recovers_structure_better_than_global_mean(synthetic_ratings):
    """ALS should fit training data much better than a constant predictor,
    confirming the factor updates are actually learning something."""
    df, n_users, n_movies = synthetic_ratings
    model = ALSRecommender(n_factors=5, reg=0.05, n_iterations=15, random_state=1)
    model.fit(df, n_users, n_movies)

    preds = model.predict(df["user_idx"].to_numpy(), df["movie_idx"].to_numpy())
    als_rmse = np.sqrt(np.mean((df["rating"].to_numpy() - preds) ** 2))

    global_mean = df["rating"].mean()
    baseline_rmse = np.sqrt(np.mean((df["rating"].to_numpy() - global_mean) ** 2))

    assert als_rmse < baseline_rmse * 0.9


def test_als_recommend_excludes_seen_items(synthetic_ratings):
    df, n_users, n_movies = synthetic_ratings
    model = ALSRecommender(n_factors=5, reg=0.1, n_iterations=5, random_state=1)
    model.fit(df, n_users, n_movies)

    seen = df[df["user_idx"] == 0]["movie_idx"].to_numpy()
    recs = model.recommend(0, top_n=5, exclude_movie_idx=seen)
    rec_movie_ids = {m for m, _ in recs}
    assert rec_movie_ids.isdisjoint(set(seen))
    assert len(recs) == 5
