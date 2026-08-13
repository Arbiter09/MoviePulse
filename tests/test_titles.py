"""Tests for MovieLens title normalization.

Match rate against TMDB is only as good as this parsing, and it is the
one part of the enrichment pipeline that can be tested without an API
key, so it is tested thoroughly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.vector.titles import (  # noqa: E402
    embedding_text,
    move_article_to_front,
    parse_title,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Shawshank Redemption, The", "The Shawshank Redemption"),
        ("Godfather, The", "The Godfather"),
        ("Misérables, Les", "Les Misérables"),
        ("Femme Nikita, La", "La Femme Nikita"),
        ("Boot, Das", "Das Boot"),
        ("Postino, Il", "Il Postino"),
        # No trailing article: leave alone.
        ("Toy Story", "Toy Story"),
        ("Good, the Bad and the Ugly", "Good, the Bad and the Ugly"),
    ],
)
def test_move_article_to_front(raw, expected):
    assert move_article_to_front(raw) == expected


def test_apostrophe_article_binds_without_space():
    assert move_article_to_front("Enfant, L'") == "L'Enfant"


def test_parse_extracts_year_and_reorders_article():
    parsed = parse_title("Shawshank Redemption, The (1994)")
    assert parsed.year == 1994
    assert parsed.primary == "The Shawshank Redemption"


def test_parse_captures_alternate_title():
    parsed = parse_title("Cyclo (Xich lo) (1995)")
    assert parsed.year == 1995
    assert parsed.primary == "Cyclo"
    assert "Xich lo" in parsed.alternates


def test_parse_handles_missing_year():
    parsed = parse_title("Some Untitled Film")
    assert parsed.year is None
    assert parsed.primary == "Some Untitled Film"


def test_alternate_titles_also_get_article_reordered():
    parsed = parse_title("Postman, The (Postino, Il) (1994)")
    assert parsed.primary == "The Postman"
    assert "Il Postino" in parsed.alternates


def test_queries_are_ordered_and_deduplicated():
    parsed = parse_title("Toy Story (1995)")
    assert parsed.queries[0] == "Toy Story"
    assert len(parsed.queries) == len(set(q.lower() for q in parsed.queries))


def test_queries_include_the_raw_form_as_a_fallback():
    """If reordering guessed wrong, the untouched title is still tried."""
    parsed = parse_title("Amityville 3-D (1983)")
    assert "Amityville 3-D" in parsed.queries


def test_embedding_text_includes_overview_when_present():
    text = embedding_text("The Godfather", ["Crime", "Drama"], "The aging patriarch of an organized crime dynasty.")
    assert "The Godfather" in text
    assert "Crime, Drama" in text
    assert "organized crime dynasty" in text


def test_embedding_text_degrades_without_overview():
    text = embedding_text("The Godfather", ["Crime", "Drama"], None)
    assert text == "The Godfather. Crime, Drama"


def test_embedding_text_skips_empty_fields():
    assert embedding_text("Solo", [], None) == "Solo"
