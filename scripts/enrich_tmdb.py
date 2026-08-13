#!/usr/bin/env python
"""Enrich MongoDB movie documents with TMDB plot overviews.

MovieLens 1M ships title and genres only — no plot text, no tags, and no
`links.csv` (that arrives in ml-25m), so there is no ID join available and
movies have to be matched by title and year.

Matching strategy, best candidate first:
  1. `/search/movie` with the normalized primary title + `year`
  2. the same query without the year filter, accepting a hit whose release
     year is within +/-1 (MovieLens and TMDB disagree on some releases)
  3. each alternate title from the parenthesized group, same two steps

Every response is cached under data/tmdb_cache/ keyed by request, so a
re-run costs no API calls for movies already attempted, and the job is
resumable: movies that already carry an `overview` are skipped.

The match rate is written to results/tmdb_match_rate.json. It is a real
measurement and belongs in the README as one — a title-and-year match
against a catalog this old does not reach 100%.

Requires TMDB_API_KEY. Without it the script explains what is missing and
exits non-zero without touching the database.

Usage:
    python scripts/enrich_tmdb.py
    python scripts/enrich_tmdb.py --limit 50 --force
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.config import get_settings  # noqa: E402
from moviepulse.db.mongo import movies_collection  # noqa: E402
from moviepulse.vector.titles import parse_title  # noqa: E402

CACHE_DIR = REPO_ROOT / "data" / "tmdb_cache"
RESULTS_DIR = REPO_ROOT / "results"
SEARCH_URL = "https://api.themoviedb.org/3/search/movie"

# TMDB allows ~50 requests/second; this is deliberately far below that.
REQUEST_DELAY_SECONDS = 0.05
YEAR_TOLERANCE = 1


def cache_path(query: str, year: int | None) -> Path:
    digest = hashlib.sha256(f"{query}|{year}".encode()).hexdigest()[:20]
    return CACHE_DIR / f"{digest}.json"


def tmdb_search(api_key: str, query: str, year: int | None, session: requests.Session) -> dict:
    """Search TMDB, returning the cached response when one exists."""
    path = cache_path(query, year)
    if path.exists():
        return json.loads(path.read_text())

    params = {"api_key": api_key, "query": query}
    if year:
        params["year"] = year

    response = session.get(SEARCH_URL, params=params, timeout=20)
    response.raise_for_status()
    payload = response.json()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    time.sleep(REQUEST_DELAY_SECONDS)
    return payload


def pick_result(payload: dict, want_year: int | None) -> dict | None:
    """Choose a search hit, preferring one whose release year is close."""
    results = payload.get("results") or []
    if not results:
        return None
    if want_year is None:
        return results[0]

    for result in results:
        release = (result.get("release_date") or "")[:4]
        if release.isdigit() and abs(int(release) - want_year) <= YEAR_TOLERANCE:
            return result
    return None


def match_movie(api_key: str, title: str, session: requests.Session) -> tuple[dict | None, str | None]:
    """Return (tmdb_result, query_that_matched) for one MovieLens title."""
    parsed = parse_title(title)

    for query in parsed.queries:
        # With the year filter first — it is the stronger signal.
        if parsed.year:
            hit = pick_result(tmdb_search(api_key, query, parsed.year, session), parsed.year)
            if hit:
                return hit, query
        # Then unfiltered, still requiring the year to be close.
        hit = pick_result(tmdb_search(api_key, query, None, session), parsed.year)
        if hit:
            return hit, query

    return None, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="only process this many movies")
    parser.add_argument("--force", action="store_true", help="re-enrich movies that already have an overview")
    args = parser.parse_args()

    settings = get_settings()
    if not settings.tmdb_api_key:
        print(
            "TMDB_API_KEY is not set — skipping enrichment.\n"
            "\n"
            "MovieLens 1M has no plot text, so the embedding pipeline has\n"
            "nothing meaningful to embed until this runs. Get a free key at\n"
            "https://www.themoviedb.org/settings/api and add it to .env:\n"
            "\n"
            "    TMDB_API_KEY=your_key_here\n",
            file=sys.stderr,
        )
        return 1

    coll = movies_collection()
    query = {} if args.force else {"overview": {"$exists": False}}
    movies = list(coll.find(query, {"movieId": 1, "title": 1}).limit(args.limit or 0))
    total_catalog = coll.count_documents({})

    print(f"Enriching {len(movies):,} of {total_catalog:,} movies from TMDB...")

    session = requests.Session()
    matched = failed = 0
    failures: list[str] = []

    for i, doc in enumerate(movies, start=1):
        try:
            hit, used_query = match_movie(settings.tmdb_api_key, doc["title"], session)
        except requests.RequestException as exc:
            print(f"\n  request failed for {doc['title']!r}: {exc}", file=sys.stderr)
            failed += 1
            failures.append(doc["title"])
            continue

        if hit is None:
            failed += 1
            failures.append(doc["title"])
        else:
            coll.update_one(
                {"_id": doc["_id"]},
                {
                    "$set": {
                        "tmdbId": hit.get("id"),
                        "overview": hit.get("overview") or "",
                        "tmdbTitle": hit.get("title"),
                        "tmdbReleaseDate": hit.get("release_date"),
                        "tmdbMatchedQuery": used_query,
                    }
                },
            )
            matched += 1

        if i % 50 == 0:
            print(f"  {i:,}/{len(movies):,}  matched={matched:,} failed={failed:,}", end="\r", flush=True)

    # Coverage is measured over the whole catalog, not just this run, since
    # the job is resumable and may have been run in slices.
    with_overview = coll.count_documents({"overview": {"$nin": [None, ""]}})

    summary = {
        "attempted_this_run": len(movies),
        "matched_this_run": matched,
        "failed_this_run": failed,
        "catalog_size": total_catalog,
        "catalog_with_overview": with_overview,
        "match_rate": round(with_overview / total_catalog, 4) if total_catalog else 0.0,
        "sample_failures": failures[:25],
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "tmdb_match_rate.json").write_text(json.dumps(summary, indent=2))

    print(f"\n\nMatched {matched:,}, failed {failed:,}")
    print(f"Catalog coverage: {with_overview:,}/{total_catalog:,} = {summary['match_rate']:.1%}")
    print(f"Wrote {RESULTS_DIR / 'tmdb_match_rate.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
