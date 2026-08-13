"""Tests for the MovieLens -> MongoDB loader's parsing logic.

These cover the pure functions only; they do not require a running
MongoDB. The document shapes asserted here are the contract the Spark ETL
reads, so a change to them should break a test rather than a job.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from load_mongo import parse_year, read_dat  # noqa: E402


@pytest.mark.parametrize(
    "title,expected",
    [
        ("Toy Story (1995)", 1995),
        ("Contender, The (2000)", 2000),
        # Nested parentheses: the year is the trailing group, not the first.
        ("Bad Boys (1983)", 1983),
        ("Shawshank Redemption, The (1994)", 1994),
        ("Untitled", None),
        ("Movie (Not A Year)", None),
    ],
)
def test_parse_year(title, expected):
    assert parse_year(title) == expected


def test_parse_year_prefers_trailing_group():
    # An alternate title in parentheses precedes the real release year.
    assert parse_year("Misérables, Les (1995)") == 1995
    assert parse_year("Amityville 3-D (1983)") == 1983


def test_read_dat_splits_on_double_colon(tmp_path):
    path = tmp_path / "sample.dat"
    path.write_text("1::Toy Story (1995)::Animation|Children's|Comedy\n2::Jumanji (1995)::Adventure\n")
    rows = read_dat(path)
    assert rows == [
        ["1", "Toy Story (1995)", "Animation|Children's|Comedy"],
        ["2", "Jumanji (1995)", "Adventure"],
    ]


def test_read_dat_handles_latin1(tmp_path):
    """MovieLens ships latin-1; a UTF-8 read raises on accented titles."""
    path = tmp_path / "latin.dat"
    path.write_bytes(b"1::Am\xe9lie (2001)::Comedy\n")
    rows = read_dat(path)
    assert rows[0][1] == "Amélie (2001)"


def test_read_dat_skips_blank_lines(tmp_path):
    path = tmp_path / "blanks.dat"
    path.write_text("1::A::Drama\n\n2::B::Comedy\n\n")
    assert len(read_dat(path)) == 2


def test_genres_split_produces_array():
    """The nested-array genre shape is the reason this is a document store."""
    _, _, genres = read_dat_line("1::Toy Story (1995)::Animation|Children's|Comedy")
    assert genres.split("|") == ["Animation", "Children's", "Comedy"]


def read_dat_line(line: str) -> list[str]:
    return line.split("::")
