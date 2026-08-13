"""Normalization of MovieLens titles for matching against TMDB.

MovieLens stores titles with the leading article moved to the end and the
release year appended — `"Shawshank Redemption, The (1994)"` — and many
foreign films carry a transliterated or original-language alternate title
in a second parenthesized group: `"Cyclo (Xich lo) (1995)"`. Neither form
matches TMDB's `"The Shawshank Redemption"` on a literal search, so the
title has to be taken apart before it is sent.

Nothing here talks to the network, so the parsing rules are unit-testable
on their own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

YEAR_RE = re.compile(r"\s*\((\d{4})\)\s*$")
PAREN_RE = re.compile(r"\s*\(([^()]*)\)\s*")

# Articles MovieLens moves to the end of a title, across the languages
# present in the 1M catalog.
ARTICLES = {
    "the", "a", "an",
    "le", "la", "les", "l'", "un", "une",
    "der", "die", "das", "ein", "eine",
    "il", "lo", "gli", "i", "gl'",
    "el", "los", "las",
    "de", "het", "een",
    "o", "os", "as",
}


@dataclass
class ParsedTitle:
    """A MovieLens title split into the parts TMDB can be queried with."""

    raw: str
    primary: str
    year: int | None = None
    alternates: list[str] = field(default_factory=list)

    @property
    def queries(self) -> list[str]:
        """Candidate titles to try against TMDB, best first."""
        seen: set[str] = set()
        out: list[str] = []
        for candidate in [self.primary, *self.alternates, self.raw_without_year]:
            key = candidate.lower().strip()
            if candidate and key not in seen:
                seen.add(key)
                out.append(candidate)
        return out

    @property
    def raw_without_year(self) -> str:
        return YEAR_RE.sub("", self.raw).strip()


def move_article_to_front(title: str) -> str:
    """`"Shawshank Redemption, The"` -> `"The Shawshank Redemption"`.

    Only the final comma-separated fragment is considered, and only when
    it is a known article — `"Good, the Bad and the Ugly"` must not be
    rearranged on its first comma.
    """
    if "," not in title:
        return title

    head, _, tail = title.rpartition(",")
    article = tail.strip()
    if article.lower() not in ARTICLES:
        return title

    # An apostrophe article binds directly to the word: "L'Enfant".
    if article.endswith("'"):
        return f"{article}{head.strip()}"
    return f"{article} {head.strip()}"


def parse_title(raw: str) -> ParsedTitle:
    """Split a MovieLens title into primary title, year, and alternates."""
    working = raw.strip()

    year_match = YEAR_RE.search(working)
    year = int(year_match.group(1)) if year_match else None
    if year_match:
        working = working[: year_match.start()].strip()

    # Whatever parenthesized groups remain are alternate titles.
    alternates_raw = PAREN_RE.findall(working)
    primary = PAREN_RE.sub(" ", working).strip()

    alternates = [move_article_to_front(a.strip()) for a in alternates_raw if a.strip()]

    return ParsedTitle(
        raw=raw,
        primary=move_article_to_front(primary),
        year=year,
        alternates=alternates,
    )


def embedding_text(title: str, genres: list[str], overview: str | None) -> str:
    """The text that actually gets embedded for a movie.

    Title and genres alone produce a genre-similarity model dressed up as
    semantic search, so the plot overview carries most of the signal here;
    the other fields are context. When the overview is missing this
    returns the thin version, and callers are expected to record that
    those movies are not semantically comparable to enriched ones.
    """
    parts = [title]
    if genres:
        parts.append(", ".join(genres))
    if overview:
        parts.append(overview)
    return ". ".join(p.strip() for p in parts if p and p.strip())
