import numpy as np
import pandas as pd
import pytest

from moviepulse.models.content_features import build_item_features
from moviepulse.models.hybrid import HybridRecommender
from moviepulse.models.persistence import load_hybrid_model, save_hybrid_model


@pytest.fixture
def trained_model_and_data() -> tuple[HybridRecommender, pd.DataFrame, int, int]:
    movies_df = pd.DataFrame(
        {
            "movie_idx": [0, 1, 2, 3, 4],
            "title": [f"Movie {i} (199{i})" for i in range(5)],
            "genres": ["Action|Thriller", "Action|Comedy", "Romance", "Comedy", "Drama|Romance"],
        }
    )
    rng = np.random.default_rng(0)
    rows = []
    for u in range(12):
        for m in rng.choice(5, size=3, replace=False):
            rows.append((u, int(m), float(rng.integers(1, 6))))
    ratings_df = pd.DataFrame(rows, columns=["user_idx", "movie_idx", "rating"])

    feats, _ = build_item_features(movies_df)
    model = HybridRecommender(n_factors=4, reg=0.1, n_iterations=5, content_top_k=3, alpha_max=0.9, tau=3.0)
    model.fit(ratings_df, n_users=12, n_movies=5, item_features=feats)
    return model, ratings_df, 12, 5


def test_save_and_load_roundtrip_predictions_match(trained_model_and_data, tmp_path):
    model, ratings_df, n_users, n_movies = trained_model_and_data

    users = ratings_df["user_idx"].to_numpy()
    movies = ratings_df["movie_idx"].to_numpy()
    original_preds = model.predict(users, movies)

    artifact_path = tmp_path / "model.npz"
    save_hybrid_model(model, artifact_path)
    assert artifact_path.exists()
    assert artifact_path.with_suffix(".meta.json").exists()

    loaded = load_hybrid_model(artifact_path)
    loaded_preds = loaded.predict(users, movies)

    assert np.allclose(original_preds, loaded_preds)
    assert loaded.n_users == n_users
    assert loaded.n_movies == n_movies


def test_save_and_load_roundtrip_recommend_matches(trained_model_and_data, tmp_path):
    model, _, _, _ = trained_model_and_data

    artifact_path = tmp_path / "model.npz"
    save_hybrid_model(model, artifact_path)
    loaded = load_hybrid_model(artifact_path)

    original_recs = model.recommend(0, top_n=3)
    loaded_recs = loaded.recommend(0, top_n=3)
    assert original_recs == loaded_recs
