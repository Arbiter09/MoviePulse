"""Vector similarity search over movie embeddings.

Backed by MongoDB's `$vectorSearch`, which runs against the `mongot`
process. `docker compose up` starts a deployment that bundles it, so this
works on a self-managed local instance and does not require Atlas.

The index is HNSW with cosine similarity. Embeddings are written already
L2-normalized by scripts/embed_movies.py, so cosine and dot product agree;
cosine is still the declared metric because it stays correct if a future
model emits unnormalized vectors.
"""

from __future__ import annotations

from typing import Any

from moviepulse.config import Settings, get_settings
from moviepulse.db.mongo import movies_collection

VECTOR_INDEX_NAME = "movie_embedding_index"
EMBEDDING_FIELD = "embedding"

# Candidates to examine per query. HNSW is approximate: numCandidates
# trades recall for latency, and the usual guidance is comfortably more
# than the requested k.
CANDIDATE_MULTIPLIER = 10
MIN_CANDIDATES = 100


def vector_index_definition(dimensions: int) -> dict[str, Any]:
    """The `$vectorSearch` index definition, used to create and to verify."""
    return {
        "fields": [
            {
                "type": "vector",
                "path": EMBEDDING_FIELD,
                "numDimensions": dimensions,
                "similarity": "cosine",
            }
        ]
    }


def index_exists(settings: Settings | None = None) -> bool:
    coll = movies_collection(settings)
    try:
        return any(idx.get("name") == VECTOR_INDEX_NAME for idx in coll.list_search_indexes())
    except Exception:
        return False


def create_vector_index(settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    coll = movies_collection(settings)
    coll.create_search_index(
        {
            "name": VECTOR_INDEX_NAME,
            "type": "vectorSearch",
            "definition": vector_index_definition(settings.embedding_dim),
        }
    )
    return VECTOR_INDEX_NAME


def similar_movies(
    movie_id: int,
    k: int = 10,
    settings: Settings | None = None,
    exclude_self: bool = True,
) -> list[dict[str, Any]]:
    """The k nearest movies to `movie_id` by embedding cosine similarity.

    Returns [] when the query movie has no embedding, rather than raising:
    a partially embedded catalog is a normal state during enrichment, and
    the cold-start blend treats "no neighbours" as "fall back to ALS".
    """
    settings = settings or get_settings()
    coll = movies_collection(settings)

    source = coll.find_one({"movieId": movie_id}, {EMBEDDING_FIELD: 1})
    if not source or not source.get(EMBEDDING_FIELD):
        return []

    limit = k + 1 if exclude_self else k
    pipeline = [
        {
            "$vectorSearch": {
                "index": VECTOR_INDEX_NAME,
                "path": EMBEDDING_FIELD,
                "queryVector": source[EMBEDDING_FIELD],
                "numCandidates": max(MIN_CANDIDATES, limit * CANDIDATE_MULTIPLIER),
                "limit": limit,
            }
        },
        {
            "$project": {
                "_id": 0,
                "movieId": 1,
                "title": 1,
                "genres": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]

    results = list(coll.aggregate(pipeline))
    if exclude_self:
        # The query movie is its own nearest neighbour at similarity 1.0.
        results = [r for r in results if r.get("movieId") != movie_id][:k]
    return results


def neighbours_for_vector(
    vector: list[float],
    k: int = 10,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """k nearest movies to an arbitrary query vector."""
    settings = settings or get_settings()
    coll = movies_collection(settings)
    pipeline = [
        {
            "$vectorSearch": {
                "index": VECTOR_INDEX_NAME,
                "path": EMBEDDING_FIELD,
                "queryVector": vector,
                "numCandidates": max(MIN_CANDIDATES, k * CANDIDATE_MULTIPLIER),
                "limit": k,
            }
        },
        {"$project": {"_id": 0, "movieId": 1, "title": 1, "score": {"$meta": "vectorSearchScore"}}},
    ]
    return list(coll.aggregate(pipeline))
