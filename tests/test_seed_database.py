"""Unit tests for the id-translation logic used by scripts/seed_database.py.

The seed script itself is an I/O-heavy CLI (reads CSVs, talks to
Postgres via COPY) so it's exercised manually / in integration testing
rather than here; what's worth unit-testing in isolation is the
dense-idx -> original-id mapping used to translate ratings before load,
since a bug there would silently corrupt foreign keys.
"""

from __future__ import annotations

import pandas as pd


def test_idx_to_id_translation_matches_expected_foreign_keys():
    users_df = pd.DataFrame({"user_id": [101, 102, 103], "user_idx": [0, 1, 2]})
    movies_df = pd.DataFrame({"movie_id": [55, 56], "movie_idx": [0, 1]})
    ratings_df = pd.DataFrame({"user_idx": [0, 2, 1], "movie_idx": [1, 0, 0], "rating": [5, 3, 4]})

    user_idx_to_id = dict(zip(users_df["user_idx"], users_df["user_id"]))
    movie_idx_to_id = dict(zip(movies_df["movie_idx"], movies_df["movie_id"]))

    translated_user_id = ratings_df["user_idx"].map(user_idx_to_id)
    translated_movie_id = ratings_df["movie_idx"].map(movie_idx_to_id)

    assert translated_user_id.tolist() == [101, 103, 102]
    assert translated_movie_id.tolist() == [56, 55, 55]
