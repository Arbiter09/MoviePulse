"""Build item content-feature vectors from movie metadata (genres + release decade).

These features drive the content-based recommender: movies are
represented as vectors in genre/decade space, and item-item cosine
similarity in that space stands in for "these movies are alike" when no
collaborative rating signal is available.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def extract_year(title: str) -> int | None:
    match = _YEAR_RE.search(title.strip())
    return int(match.group(1)) if match else None


def build_item_features(
    movies_df: pd.DataFrame,
    genre_weight: float = 1.0,
    decade_weight: float = 0.35,
) -> tuple[np.ndarray, list[str]]:
    """Return an (n_movies, n_features) L2-normalized content matrix.

    `movies_df` must be indexed/sorted by movie_idx (0..n_movies-1) and
    have `genres` (pipe-separated string) and `title` columns.

    Genres are TF-IDF weighted so rare genres (e.g. Film-Noir) count for
    more than ubiquitous ones (e.g. Drama) when computing similarity —
    the same intuition as TF-IDF for documents, applied to "genre
    documents". Release decade is appended as a lightly-weighted one-hot
    block so movies from the same era get a small similarity boost.
    """

    genre_docs = movies_df["genres"].fillna("").astype(str)
    genre_vectorizer = TfidfVectorizer(tokenizer=lambda s: s.split("|"), lowercase=False, token_pattern=None)
    genre_matrix = genre_vectorizer.fit_transform(genre_docs).toarray()
    genre_names = [f"genre:{g}" for g in genre_vectorizer.get_feature_names_out()]

    years = movies_df["title"].astype(str).apply(extract_year)
    decades = years.apply(lambda y: (y // 10) * 10 if y is not None else -1)
    decade_dummies = pd.get_dummies(decades, prefix="decade")
    decade_matrix = decade_dummies.to_numpy(dtype=float)
    decade_names = list(decade_dummies.columns)

    combined = np.hstack([genre_matrix * genre_weight, decade_matrix * decade_weight])
    combined = normalize(combined, norm="l2", axis=1)

    feature_names = genre_names + decade_names
    return combined, feature_names
