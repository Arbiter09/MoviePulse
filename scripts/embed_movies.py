#!/usr/bin/env python
"""Embed movie documents and write the vectors back to MongoDB.

Each movie's embedding text is title + genres + TMDB overview (see
`moviepulse.vector.titles.embedding_text`). The model name and
dimensionality are stored on the document alongside the vector, because
embeddings from different models are not comparable and this catalog will
be re-embedded at least once — without the stamp there is no way to tell
a stale vector from a current one.

The job is resumable and batched: movies already embedded with the
current model are skipped unless `--force` is given, so an interrupted run
resumes rather than restarting, and re-running after enriching a few more
movies costs only those movies.

If TMDB enrichment has not run, this still works but embeds title and
genres alone. That produces a genre-similarity model wearing a
semantic-search costume, so the script reports how many documents were
embedded without an overview and refuses to pretend otherwise.

Usage:
    python scripts/embed_movies.py
    python scripts/embed_movies.py --batch-size 128 --limit 500
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pymongo import UpdateOne

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.config import get_settings  # noqa: E402
from moviepulse.db.mongo import movies_collection  # noqa: E402
from moviepulse.vector.titles import embedding_text  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="re-embed documents that already have a vector")
    args = parser.parse_args()

    settings = get_settings()

    try:
        # Imported lazily: torch is a heavy dependency and every other
        # script in this repo runs without it.
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print(
            "sentence-transformers is not installed.\n    pip install sentence-transformers",
            file=sys.stderr,
        )
        return 1

    coll = movies_collection()
    selector = (
        {}
        if args.force
        else {"$or": [{"embedding": {"$exists": False}}, {"embeddingModel": {"$ne": settings.embedding_model}}]}
    )
    docs = list(coll.find(selector, {"movieId": 1, "title": 1, "genres": 1, "overview": 1}).limit(args.limit or 0))

    if not docs:
        print("Nothing to embed — every movie already carries a current vector.")
        return 0

    print(f"Loading {settings.embedding_model}...")
    model = SentenceTransformer(settings.embedding_model)
    # Renamed in sentence-transformers 5.x; support both so the pin can move.
    get_dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    dim = get_dim()

    if dim != settings.embedding_dim:
        # The vector index is created with a fixed dimensionality; a
        # mismatch here would be rejected at query time, far from the cause.
        print(
            f"Model dimensionality {dim} != configured EMBEDDING_DIM {settings.embedding_dim}. "
            "Update the setting and recreate the vector index.",
            file=sys.stderr,
        )
        return 1

    print(f"Embedding {len(docs):,} movies (dim={dim}, batch={args.batch_size})...")

    without_overview = 0
    written = 0

    for start in range(0, len(docs), args.batch_size):
        batch = docs[start : start + args.batch_size]
        texts = []
        for doc in batch:
            overview = doc.get("overview") or ""
            if not overview:
                without_overview += 1
            texts.append(embedding_text(doc.get("title", ""), doc.get("genres") or [], overview))

        vectors = model.encode(texts, batch_size=args.batch_size, show_progress_bar=False, normalize_embeddings=True)

        coll.bulk_write(
            [
                UpdateOne(
                    {"_id": doc["_id"]},
                    {
                        "$set": {
                            "embedding": [float(x) for x in vector],
                            "embeddingModel": settings.embedding_model,
                            "embeddingDim": dim,
                            "embeddingHasOverview": bool(doc.get("overview")),
                        }
                    },
                )
                for doc, vector in zip(batch, vectors)
            ],
            ordered=False,
        )
        written += len(batch)
        print(f"  {written:,}/{len(docs):,}", end="\r", flush=True)

    total = coll.count_documents({})
    embedded = coll.count_documents({"embeddingModel": settings.embedding_model})
    with_overview = coll.count_documents({"embeddingHasOverview": True})

    summary = {
        "embedding_model": settings.embedding_model,
        "embedding_dim": dim,
        "embedded_this_run": written,
        "embedded_without_overview_this_run": without_overview,
        "catalog_size": total,
        "catalog_embedded": embedded,
        "catalog_embedded_with_overview": with_overview,
        "semantic_coverage": round(with_overview / total, 4) if total else 0.0,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "embedding_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n\nEmbedded {written:,} movies with {settings.embedding_model} ({dim}-dim)")
    if without_overview:
        print(
            f"WARNING: {without_overview:,} had no TMDB overview and were embedded from title+genres only.\n"
            "         Those vectors encode genre similarity, not plot semantics.\n"
            "         Run scripts/enrich_tmdb.py first for meaningful neighbours."
        )
    print(f"Wrote {RESULTS_DIR / 'embedding_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
