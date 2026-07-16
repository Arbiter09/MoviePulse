"""Load and preprocess the raw MovieLens 1M `.dat` files.

Responsibilities:
  * parse ratings/movies/users into pandas DataFrames
  * remap sparse original MovieLens user/movie IDs to dense, zero-based
    indices (required for matrix factorization)
  * split ratings into train/test sets on a per-user basis so every user
    with enough history appears in both splits
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RATINGS_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]
MOVIES_COLUMNS = ["movie_id", "title", "genres"]
USERS_COLUMNS = ["user_id", "gender", "age", "occupation", "zip_code"]


def load_ratings(raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / "ml-1m" / "ratings.dat"
    df = pd.read_csv(
        path,
        sep="::",
        names=RATINGS_COLUMNS,
        engine="python",
        encoding="latin-1",
    )
    return df


def load_movies(raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / "ml-1m" / "movies.dat"
    df = pd.read_csv(
        path,
        sep="::",
        names=MOVIES_COLUMNS,
        engine="python",
        encoding="latin-1",
    )
    df["genres"] = df["genres"].str.split("|")
    return df


def load_users(raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / "ml-1m" / "users.dat"
    df = pd.read_csv(
        path,
        sep="::",
        names=USERS_COLUMNS,
        engine="python",
        encoding="latin-1",
    )
    return df


@dataclass
class IdMaps:
    """Bidirectional mapping between raw MovieLens IDs and dense 0-based indices."""

    user_to_idx: dict[int, int]
    idx_to_user: dict[int, int]
    movie_to_idx: dict[int, int]
    idx_to_movie: dict[int, int]

    @property
    def n_users(self) -> int:
        return len(self.user_to_idx)

    @property
    def n_movies(self) -> int:
        return len(self.movie_to_idx)


def build_id_maps(ratings: pd.DataFrame, movies: pd.DataFrame) -> IdMaps:
    """Build dense index mappings.

    Movie indices are built from the full movie catalog (not just rated
    movies) so content-based features stay aligned even for movies with
    no ratings. User indices are built from users present in the ratings
    log.
    """

    unique_users = np.sort(ratings["user_id"].unique())
    unique_movies = np.sort(movies["movie_id"].unique())

    user_to_idx = {int(u): i for i, u in enumerate(unique_users)}
    idx_to_user = {i: int(u) for u, i in user_to_idx.items()}

    movie_to_idx = {int(m): i for i, m in enumerate(unique_movies)}
    idx_to_movie = {i: int(m) for m, i in movie_to_idx.items()}

    return IdMaps(user_to_idx, idx_to_user, movie_to_idx, idx_to_movie)


def apply_id_maps(ratings: pd.DataFrame, id_maps: IdMaps) -> pd.DataFrame:
    out = ratings.copy()
    out["user_idx"] = out["user_id"].map(id_maps.user_to_idx)
    out["movie_idx"] = out["movie_id"].map(id_maps.movie_to_idx)
    return out


def train_test_split_per_user(
    ratings: pd.DataFrame,
    test_fraction: float = 0.2,
    min_test_ratings: int = 1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out a fraction of each user's ratings as test data.

    A per-user split (rather than a global random split) guarantees every
    user has some training history, which is required for both the ALS
    and content-based components to make a meaningful prediction for that
    user at evaluation time.
    """

    rng = np.random.default_rng(random_state)
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, group in ratings.groupby("user_idx", sort=False):
        n = len(group)
        n_test = max(min_test_ratings, int(round(n * test_fraction))) if n > 1 else 0
        n_test = min(n_test, n - 1) if n > 1 else 0

        if n_test == 0:
            train_parts.append(group)
            continue

        shuffled_idx = rng.permutation(n)
        test_rows = group.iloc[shuffled_idx[:n_test]]
        train_rows = group.iloc[shuffled_idx[n_test:]]
        train_parts.append(train_rows)
        test_parts.append(test_rows)

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else ratings.iloc[0:0]
    return train_df, test_df
