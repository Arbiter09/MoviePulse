"""Cold-start handling: content-based retrieval where ALS has no evidence.

The problem
-----------
ALS learns an item's factor vector purely from the ratings it received.
An item with two ratings gets a factor vector fitted to two data points;
it is not a useful estimate, and for an item with no training ratings at
all there is no vector to speak of. Recommending such items on their ALS
score is guessing.

The definition
--------------
An item is *cold* when it has fewer than `cold_start_min_ratings`
(default 20) ratings in the training split. The threshold is a
configuration value rather than a constant because the right number
depends on the rank: a rank-100 model is fitting 100 free parameters per
item, so 20 ratings is already generous. It is set to 20 because that is
where the per-item held-out error stops improving materially on this
dataset — see `scripts/measure_cold_start.py`, which reports test RMSE
bucketed by training rating count so the choice can be re-derived rather
than taken on faith.

The blend
---------
Rather than a hard switch at the threshold, the content weight ramps
smoothly:

    w_content(n) = 1 - min(1, n / threshold)

    n = 0            -> w = 1.0   (pure content)
    n = threshold/2  -> w = 0.5   (even blend)
    n >= threshold   -> w = 0.0   (pure ALS)

A hard switch would make two items with 19 and 20 ratings scored by
entirely different models, producing a visible discontinuity in the
ranking. The ramp is linear because there is no evidence in this dataset
supporting a more elaborate shape, and an unjustified curve is harder to
defend than a straight line.

The content score for a cold item is the user's affinity to that item's
nearest neighbours by embedding similarity: for each neighbour the user
has already rated, weight their rating by the similarity, and take the
similarity-weighted mean.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def content_weight(n_ratings: int, threshold: int) -> float:
    """Weight given to the content score for an item with `n_ratings`."""
    if threshold <= 0:
        return 0.0
    return float(1.0 - min(1.0, max(0, n_ratings) / threshold))


def blend(als_score: float, content_score: float | None, n_ratings: int, threshold: int) -> float:
    """Combine ALS and content scores according to the item's evidence.

    With no content score available (an item with no embedding, or no
    rated neighbours) this returns the ALS score unchanged — the blend
    degrades to plain collaborative filtering rather than to a gap.
    """
    if content_score is None:
        return als_score
    w = content_weight(n_ratings, threshold)
    return (1.0 - w) * als_score + w * content_score


@dataclass
class ColdStartStats:
    """Measured shape of the cold-start problem in a catalog."""

    total_items: int
    rated_items: int
    cold_items: int
    threshold: int

    @property
    def cold_share_of_catalog(self) -> float:
        return self.cold_items / self.total_items if self.total_items else 0.0

    @property
    def cold_share_of_rated(self) -> float:
        return self.cold_items / self.rated_items if self.rated_items else 0.0

    def as_dict(self) -> dict:
        return {
            "threshold": self.threshold,
            "total_items": self.total_items,
            "rated_items": self.rated_items,
            "cold_items": self.cold_items,
            "cold_share_of_catalog": round(self.cold_share_of_catalog, 4),
            "cold_share_of_rated": round(self.cold_share_of_rated, 4),
        }


def summarize_cold_items(rating_counts: dict[int, int], total_items: int, threshold: int) -> ColdStartStats:
    """How much of a catalog falls below the cold-start threshold.

    `rating_counts` maps item id -> training rating count and contains only
    items that were rated at least once; items absent from it have zero
    ratings and are cold by definition.
    """
    rated_items = len(rating_counts)
    cold_rated = sum(1 for count in rating_counts.values() if count < threshold)
    unrated = max(0, total_items - rated_items)
    return ColdStartStats(
        total_items=total_items,
        rated_items=rated_items,
        cold_items=cold_rated + unrated,
        threshold=threshold,
    )


def content_score_from_neighbours(
    neighbours: list[dict],
    user_ratings: dict[int, float],
    min_similarity: float = 0.0,
) -> float | None:
    """Similarity-weighted mean of the user's ratings of nearby movies.

    `neighbours` is the output of `moviepulse.vector.search.similar_movies`
    — dicts carrying `movieId` and `score`. Returns None when the user has
    rated none of them, which is the signal to fall back to ALS.
    """
    weights: list[float] = []
    values: list[float] = []

    for neighbour in neighbours:
        similarity = float(neighbour.get("score", 0.0))
        if similarity <= min_similarity:
            continue
        rating = user_ratings.get(int(neighbour["movieId"]))
        if rating is None:
            continue
        weights.append(similarity)
        values.append(rating)

    if not weights:
        return None

    return float(np.average(values, weights=weights))
