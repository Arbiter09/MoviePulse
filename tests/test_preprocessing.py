import pandas as pd

from moviepulse.data.preprocessing import (
    apply_id_maps,
    build_id_maps,
    train_test_split_per_user,
)


def _toy_ratings() -> pd.DataFrame:
    # user 101 has 5 ratings, user 202 has a single rating.
    return pd.DataFrame(
        {
            "user_id": [101, 101, 101, 101, 101, 202],
            "movie_id": [10, 20, 30, 40, 50, 10],
            "rating": [5, 4, 3, 2, 1, 5],
            "timestamp": [0, 1, 2, 3, 4, 5],
        }
    )


def _toy_movies() -> pd.DataFrame:
    return pd.DataFrame({"movie_id": [10, 20, 30, 40, 50], "title": ["a", "b", "c", "d", "e"]})


def test_build_id_maps_is_dense_and_zero_based():
    ratings = _toy_ratings()
    movies = _toy_movies()
    id_maps = build_id_maps(ratings, movies)

    assert id_maps.n_users == 2
    assert id_maps.n_movies == 5
    assert set(id_maps.user_to_idx.values()) == {0, 1}
    assert set(id_maps.movie_to_idx.values()) == {0, 1, 2, 3, 4}
    # round-trip
    for user_id, idx in id_maps.user_to_idx.items():
        assert id_maps.idx_to_user[idx] == user_id


def test_apply_id_maps_adds_dense_columns():
    ratings = _toy_ratings()
    movies = _toy_movies()
    id_maps = build_id_maps(ratings, movies)
    mapped = apply_id_maps(ratings, id_maps)

    assert "user_idx" in mapped.columns
    assert "movie_idx" in mapped.columns
    assert mapped["user_idx"].notna().all()
    assert mapped["movie_idx"].notna().all()


def test_train_test_split_keeps_every_user_in_train():
    ratings = _toy_ratings()
    movies = _toy_movies()
    id_maps = build_id_maps(ratings, movies)
    mapped = apply_id_maps(ratings, id_maps)

    train, test = train_test_split_per_user(mapped, test_fraction=0.2, random_state=0)

    # every user must retain at least one training rating
    assert set(train["user_idx"].unique()) == set(mapped["user_idx"].unique())
    # the single-rating user should never be pulled into test
    single_rating_user_idx = id_maps.user_to_idx[202]
    assert single_rating_user_idx not in test["user_idx"].unique()
    assert single_rating_user_idx in train["user_idx"].unique()


def test_train_test_split_is_disjoint_and_complete():
    ratings = _toy_ratings()
    movies = _toy_movies()
    id_maps = build_id_maps(ratings, movies)
    mapped = apply_id_maps(ratings, id_maps)

    train, test = train_test_split_per_user(mapped, test_fraction=0.2, random_state=0)

    assert len(train) + len(test) == len(mapped)
    train_keys = set(zip(train["user_idx"], train["movie_idx"], train["timestamp"]))
    test_keys = set(zip(test["user_idx"], test["movie_idx"], test["timestamp"]))
    assert train_keys.isdisjoint(test_keys)
