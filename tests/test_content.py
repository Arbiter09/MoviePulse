import numpy as np
import pandas as pd
import pytest

from moviepulse.models.content import ContentBasedRecommender
from moviepulse.models.content_features import build_item_features, extract_year


def test_extract_year_parses_trailing_parenthesized_year():
    assert extract_year("Toy Story (1995)") == 1995
    assert extract_year("Some Movie Without Year") is None
    assert extract_year("Movie: With (Parens) In Title (2001)") == 2001


@pytest.fixture
def toy_movies() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "movie_idx": [0, 1, 2, 3],
            "title": ["Action Flick (1999)", "Action Flick 2 (2000)", "Romance Movie (1999)", "No Year Movie"],
            "genres": ["Action|Thriller", "Action|Thriller", "Romance", "Comedy"],
        }
    )


def test_build_item_features_shape_and_normalization(toy_movies):
    feats, names = build_item_features(toy_movies)
    assert feats.shape[0] == len(toy_movies)
    assert len(names) == feats.shape[1]
    # rows should be L2-normalized (or all-zero if a movie had no features)
    norms = np.linalg.norm(feats, axis=1)
    assert np.all((np.isclose(norms, 1.0)) | (norms == 0.0))


def test_similar_genre_movies_have_higher_similarity_than_dissimilar(toy_movies):
    feats, _ = build_item_features(toy_movies)
    sim = feats @ feats.T
    # movie 0 and 1 share genres (Action|Thriller); movie 2 is Romance.
    assert sim[0, 1] > sim[0, 2]


@pytest.fixture
def toy_ratings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_idx": [0, 0, 1],
            "movie_idx": [0, 1, 2],
            "rating": [5.0, 4.0, 2.0],
        }
    )


def test_content_model_predicts_using_similar_rated_items(toy_movies, toy_ratings):
    feats, _ = build_item_features(toy_movies)
    model = ContentBasedRecommender(top_k=5)
    model.fit(toy_ratings, n_users=2, n_movies=4, item_features=feats)

    # user 0 rated movies 0 (5.0) and 1 (4.0), both Action|Thriller.
    # Predicting for movie 1 itself should land close to what similar
    # movie 0 was rated, i.e. nearer to 5 than to the global mean alone.
    pred = model.predict(np.array([0]), np.array([1]))
    assert 4.0 <= pred[0] <= 5.0


def test_content_model_falls_back_for_user_with_no_ratings(toy_movies, toy_ratings):
    feats, _ = build_item_features(toy_movies)
    model = ContentBasedRecommender(top_k=5)
    model.fit(toy_ratings, n_users=3, n_movies=4, item_features=feats)

    pred = model.predict(np.array([2]), np.array([0]))
    assert pred[0] == pytest.approx(model.global_mean_)


def test_content_model_predictions_within_rating_bounds(toy_movies, toy_ratings):
    feats, _ = build_item_features(toy_movies)
    model = ContentBasedRecommender(top_k=5)
    model.fit(toy_ratings, n_users=2, n_movies=4, item_features=feats)

    preds = model.predict(np.array([0, 0, 1, 1]), np.array([0, 3, 1, 2]))
    assert preds.min() >= 1.0
    assert preds.max() <= 5.0
