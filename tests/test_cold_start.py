"""Tests for the cold-start blend rule and its measurement helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.models.cold_start import (  # noqa: E402
    blend,
    content_score_from_neighbours,
    content_weight,
    summarize_cold_items,
)


class TestContentWeight:
    def test_no_ratings_is_pure_content(self):
        assert content_weight(0, threshold=20) == 1.0

    def test_at_threshold_is_pure_als(self):
        assert content_weight(20, threshold=20) == 0.0

    def test_above_threshold_stays_pure_als(self):
        assert content_weight(500, threshold=20) == 0.0

    def test_half_threshold_is_an_even_blend(self):
        assert content_weight(10, threshold=20) == pytest.approx(0.5)

    def test_weight_decreases_monotonically(self):
        weights = [content_weight(n, threshold=20) for n in range(0, 25)]
        assert weights == sorted(weights, reverse=True)

    def test_ramp_has_no_discontinuity_at_the_threshold(self):
        """A hard switch would score 19- and 20-rating items incompatibly."""
        just_below = content_weight(19, threshold=20)
        at = content_weight(20, threshold=20)
        assert abs(just_below - at) < 0.06

    def test_zero_threshold_disables_the_blend(self):
        assert content_weight(0, threshold=0) == 0.0

    def test_negative_counts_are_treated_as_zero(self):
        assert content_weight(-5, threshold=20) == 1.0


class TestBlend:
    def test_cold_item_uses_content_score(self):
        assert blend(als_score=2.0, content_score=5.0, n_ratings=0, threshold=20) == pytest.approx(5.0)

    def test_warm_item_uses_als_score(self):
        assert blend(als_score=2.0, content_score=5.0, n_ratings=100, threshold=20) == pytest.approx(2.0)

    def test_midpoint_is_the_average(self):
        assert blend(als_score=2.0, content_score=4.0, n_ratings=10, threshold=20) == pytest.approx(3.0)

    def test_missing_content_falls_back_to_als_untouched(self):
        """No neighbours must degrade to plain CF, not to a gap."""
        assert blend(als_score=3.7, content_score=None, n_ratings=0, threshold=20) == 3.7


class TestContentScoreFromNeighbours:
    def test_weights_by_similarity(self):
        neighbours = [{"movieId": 1, "score": 0.9}, {"movieId": 2, "score": 0.1}]
        score = content_score_from_neighbours(neighbours, {1: 5.0, 2: 1.0})
        # Pulled toward the 5.0 the similar neighbour carries.
        assert score == pytest.approx((0.9 * 5.0 + 0.1 * 1.0) / 1.0)

    def test_ignores_neighbours_the_user_has_not_rated(self):
        neighbours = [{"movieId": 1, "score": 0.9}, {"movieId": 99, "score": 0.95}]
        assert content_score_from_neighbours(neighbours, {1: 4.0}) == pytest.approx(4.0)

    def test_returns_none_when_no_neighbour_was_rated(self):
        assert content_score_from_neighbours([{"movieId": 7, "score": 0.9}], {1: 4.0}) is None

    def test_returns_none_for_empty_neighbours(self):
        assert content_score_from_neighbours([], {1: 4.0}) is None

    def test_drops_non_positive_similarities(self):
        neighbours = [{"movieId": 1, "score": 0.0}, {"movieId": 2, "score": 0.5}]
        assert content_score_from_neighbours(neighbours, {1: 1.0, 2: 5.0}) == pytest.approx(5.0)


class TestSummarizeColdItems:
    def test_counts_unrated_items_as_cold(self):
        stats = summarize_cold_items({1: 100, 2: 50}, total_items=10, threshold=20)
        # 8 never rated + 0 rated-but-sparse
        assert stats.cold_items == 8

    def test_counts_sparse_items_as_cold(self):
        stats = summarize_cold_items({1: 5, 2: 50}, total_items=2, threshold=20)
        assert stats.cold_items == 1

    def test_shares_are_fractions_of_the_right_denominators(self):
        stats = summarize_cold_items({1: 5, 2: 50}, total_items=4, threshold=20)
        # cold = 1 sparse + 2 unrated = 3
        assert stats.cold_share_of_catalog == pytest.approx(3 / 4)
        assert stats.cold_share_of_rated == pytest.approx(3 / 2)

    def test_handles_an_empty_catalog(self):
        stats = summarize_cold_items({}, total_items=0, threshold=20)
        assert stats.cold_share_of_catalog == 0.0
        assert stats.as_dict()["cold_items"] == 0
