"""MongoDB access layer.

MoviePulse stores its raw domain data in MongoDB rather than a relational
store because a movie is naturally a single document: its genres are a
nested array on the movie itself, and (once the TMDB enrichment in
`scripts/enrich_tmdb.py` has run) so are its plot text and embedding
vector. There is no movie_genre join table, and the embedding lives on the
same document that `$vectorSearch` indexes.

Collections
-----------
movies   {_id: <movieId>, movieId, title, year, genres: [str, ...]}
ratings  {_id: {u: <userId>, m: <movieId>}, userId, movieId, rating, timestamp}
users    {_id: <userId>, userId, gender, age, occupation, zipCode}

`_id` is derived from the natural MovieLens key in every collection, so
re-running a loader is idempotent and lookups by ID hit the primary index
directly. For ratings the natural key is the (user, movie) pair, so `_id`
is a subdocument. This is deliberate: an auto-generated ObjectId would let
a retried `insert_many` silently duplicate rows — MongoDB's retryable
writes replay a batch whose acknowledgement was lost, which duplicated
1,962 ratings during development before the key was made deterministic.
"""

from __future__ import annotations

from functools import lru_cache

from pymongo import ASCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

from moviepulse.config import Settings, get_settings

MOVIES = "movies"
RATINGS = "ratings"
USERS = "users"


@lru_cache
def get_client(uri: str | None = None) -> MongoClient:
    """Process-wide MongoClient.

    PyMongo's client is thread-safe and maintains its own connection pool,
    so a single cached instance is the intended usage pattern; creating one
    per request would defeat pooling.
    """
    settings = get_settings()
    return MongoClient(uri or settings.mongodb_uri, tz_aware=False)


def get_database(settings: Settings | None = None) -> Database:
    settings = settings or get_settings()
    return get_client(settings.mongodb_uri)[settings.mongodb_db]


def movies_collection(settings: Settings | None = None) -> Collection:
    return get_database(settings)[MOVIES]


def ratings_collection(settings: Settings | None = None) -> Collection:
    return get_database(settings)[RATINGS]


def users_collection(settings: Settings | None = None) -> Collection:
    return get_database(settings)[USERS]


def ensure_indexes(settings: Settings | None = None) -> None:
    """Create the indexes the ETL and serving paths rely on.

    Safe to call repeatedly — createIndex is a no-op when the index already
    exists with the same spec.
    """
    db = get_database(settings)

    # The Spark ETL scans ratings by user to build the per-user split, and
    # the cold-start job aggregates them by movie. Uniqueness of
    # (userId, movieId) needs no index of its own — it is enforced by the
    # compound `_id` described in the module docstring.
    db[RATINGS].create_index([("userId", ASCENDING)], name="idx_ratings_user")
    db[RATINGS].create_index([("movieId", ASCENDING)], name="idx_ratings_movie")

    # Genre filtering reads the nested array directly; a multikey index on
    # an array field is what makes that possible without a join table.
    db[MOVIES].create_index([("genres", ASCENDING)], name="idx_movies_genres")


def ping(settings: Settings | None = None) -> bool:
    """Liveness probe used by the /health endpoint."""
    try:
        get_database(settings).command("ping")
        return True
    except Exception:
        return False
