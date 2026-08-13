#!/usr/bin/env python
"""Create the MongoDB `$vectorSearch` index over movie embeddings.

The index is HNSW with cosine similarity, sized to EMBEDDING_DIM. It is
served by the `mongot` process that ships inside the
`mongodb/mongodb-atlas-local` image started by `docker compose up`, so no
Atlas account is involved.

Index builds are asynchronous — the index is queryable a few seconds after
creation returns — so this waits for it to report ready before exiting.

Usage:
    python scripts/create_vector_index.py
    python scripts/create_vector_index.py --check    # report status only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.config import get_settings  # noqa: E402
from moviepulse.db.mongo import movies_collection  # noqa: E402
from moviepulse.vector.search import (  # noqa: E402
    VECTOR_INDEX_NAME,
    create_vector_index,
    index_exists,
)

READY_TIMEOUT_SECONDS = 180


def describe(coll) -> dict | None:
    for idx in coll.list_search_indexes():
        if idx.get("name") == VECTOR_INDEX_NAME:
            return idx
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report index status without creating it")
    args = parser.parse_args()

    settings = get_settings()
    coll = movies_collection()

    embedded = coll.count_documents({"embedding": {"$exists": True}})
    total = coll.count_documents({})
    print(f"Movies with an embedding: {embedded:,}/{total:,}")

    if args.check:
        info = describe(coll)
        print(f"Index {VECTOR_INDEX_NAME!r}: {info['status'] if info else 'MISSING'}")
        return 0 if info else 1

    if embedded == 0:
        print(
            "No embeddings present. Run scripts/embed_movies.py first "
            "(and scripts/enrich_tmdb.py before that, for plot text).",
            file=sys.stderr,
        )
        return 1

    if index_exists():
        print(f"Index {VECTOR_INDEX_NAME!r} already exists; dropping and recreating.")
        coll.drop_search_index(VECTOR_INDEX_NAME)
        # The drop is asynchronous too; recreating immediately can collide.
        deadline = time.time() + 60
        while index_exists() and time.time() < deadline:
            time.sleep(2)

    print(f"Creating {VECTOR_INDEX_NAME!r} (HNSW, cosine, {settings.embedding_dim} dims)...")
    create_vector_index(settings)

    deadline = time.time() + READY_TIMEOUT_SECONDS
    while time.time() < deadline:
        info = describe(coll)
        status = info.get("status") if info else None
        if status == "READY":
            print(f"Index is READY over {embedded:,} documents.")
            return 0
        print(f"  status={status}", end="\r", flush=True)
        time.sleep(3)

    print(f"\nIndex did not become READY within {READY_TIMEOUT_SECONDS}s.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
