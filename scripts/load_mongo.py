#!/usr/bin/env python
"""Ingest the raw MovieLens 1M files into MongoDB.

Reads data/raw/ml-1m/{movies,ratings,users}.dat and writes three
collections. This is the single source of truth for the rest of the
pipeline: the PySpark ETL (jobs/etl_to_iceberg.py) reads from MongoDB, not
from the raw files.

Movies are stored with `genres` as a **nested array** rather than a
pipe-delimited string or a join table, which is what lets a genre filter be
a plain multikey index lookup.

Usage:
    python scripts/load_mongo.py            # load everything (idempotent)
    python scripts/load_mongo.py --drop     # drop collections first
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from pymongo import UpdateOne
from pymongo.errors import BulkWriteError

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.config import get_settings  # noqa: E402
from moviepulse.db.mongo import (  # noqa: E402
    ensure_indexes,
    movies_collection,
    ratings_collection,
    users_collection,
)

RAW_DIR = REPO_ROOT / "data" / "raw" / "ml-1m"
BATCH_SIZE = 10_000

# MovieLens titles carry a trailing release year: "Toy Story (1995)".
YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def parse_year(title: str) -> int | None:
    match = YEAR_RE.search(title.strip())
    return int(match.group(1)) if match else None


def read_dat(path: Path) -> list[list[str]]:
    """Parse a MovieLens `::`-separated file.

    The files are latin-1, not UTF-8 — several titles carry accented
    characters that raise UnicodeDecodeError under a UTF-8 read.
    """
    rows: list[list[str]] = []
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line:
                rows.append(line.split("::"))
    return rows


def load_movies(drop: bool) -> int:
    coll = movies_collection()
    if drop:
        coll.drop()

    ops = []
    for movie_id, title, genres in read_dat(RAW_DIR / "movies.dat"):
        mid = int(movie_id)
        doc = {
            "movieId": mid,
            "title": title,
            "year": parse_year(title),
            # Nested array — the reason this is a document store.
            "genres": genres.split("|") if genres else [],
        }
        ops.append(UpdateOne({"_id": mid}, {"$set": doc}, upsert=True))

    return _execute(coll, ops)


def load_users(drop: bool) -> int:
    coll = users_collection()
    if drop:
        coll.drop()

    ops = []
    for user_id, gender, age, occupation, zip_code in read_dat(RAW_DIR / "users.dat"):
        uid = int(user_id)
        doc = {
            "userId": uid,
            "gender": gender,
            "age": int(age),
            "occupation": int(occupation),
            "zipCode": zip_code,
        }
        ops.append(UpdateOne({"_id": uid}, {"$set": doc}, upsert=True))

    return _execute(coll, ops)


def load_ratings() -> int:
    """Bulk-load the ratings log, replacing whatever was there.

    Ratings are always fully replaced rather than upserted. MovieLens 1M is
    an immutable published dataset, so there is no incremental case to
    serve, and upserting a million rows against the unique
    (userId, movieId) index is roughly two orders of magnitude slower than
    inserting into an unindexed collection and building the index after.
    """
    coll = ratings_collection()
    coll.drop()

    docs = []
    written = 0
    for user_id, movie_id, rating, timestamp in read_dat(RAW_DIR / "ratings.dat"):
        uid, mid = int(user_id), int(movie_id)
        docs.append(
            {
                "_id": {"u": uid, "m": mid},
                "userId": uid,
                "movieId": mid,
                "rating": float(rating),
                "timestamp": int(timestamp),
            }
        )
        # A million docs in one request would be a multi-hundred-MB payload.
        if len(docs) >= BATCH_SIZE:
            written += _insert_ignoring_dups(coll, docs)
            docs = []
            print(f"  ...{written:,} ratings", end="\r", flush=True)

    if docs:
        written += _insert_ignoring_dups(coll, docs)
    return written


def _insert_ignoring_dups(coll, docs: list[dict]) -> int:
    """Insert a batch, treating duplicate-key errors as already-done.

    With a deterministic `_id`, a replayed batch collides instead of
    duplicating. `ordered=False` means the non-colliding documents in the
    batch are still inserted, so swallowing 11000 here is safe; any other
    write error is re-raised.
    """
    try:
        coll.insert_many(docs, ordered=False)
        return len(docs)
    except BulkWriteError as exc:
        errors = exc.details.get("writeErrors", [])
        non_dup = [e for e in errors if e.get("code") != 11000]
        if non_dup:
            raise
        return len(docs) - len(errors)


def _execute(coll, ops) -> int:
    if not ops:
        return 0
    result = coll.bulk_write(ops, ordered=False)
    return result.upserted_count + result.modified_count + result.matched_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drop", action="store_true", help="drop collections before loading")
    args = parser.parse_args()

    if not (RAW_DIR / "ratings.dat").exists():
        print(f"Raw data not found at {RAW_DIR}. Run scripts/download_data.py first.", file=sys.stderr)
        return 1

    settings = get_settings()
    print(f"Loading MovieLens 1M into {settings.mongodb_uri} db={settings.mongodb_db}")

    n_movies = load_movies(args.drop)
    print(f"  movies:  {n_movies:,}")
    n_users = load_users(args.drop)
    print(f"  users:   {n_users:,}")
    n_ratings = load_ratings()
    print(f"  ratings: {n_ratings:,}          ")

    # Indexes are built after the bulk insert, not before: maintaining them
    # during a 1M-row load is far slower than one pass at the end.
    print("Building indexes...")
    ensure_indexes()

    # Report the two movie counts that are easy to conflate: the catalog
    # size vs. the number of movies that actually appear in the ratings log.
    rated = len(ratings_collection().distinct("movieId"))
    print("\nDataset summary (measured, not assumed):")
    print(f"  ratings              : {ratings_collection().count_documents({}):,}")
    print(f"  users                : {users_collection().count_documents({}):,}")
    print(f"  movies in catalog    : {movies_collection().count_documents({}):,}")
    print(f"  movies with >=1 rating: {rated:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
