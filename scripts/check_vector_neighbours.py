#!/usr/bin/env python
"""Eyeball the vector index: are the nearest neighbours defensible?

Section 3.10 of the spec asks for this check by hand — pick films you know
and confirm the neighbours make sense. It is scripted here so the answer
is reproducible and so re-running after TMDB enrichment shows the
difference.

Interpretation matters more than the numbers. Without plot text the
embedding sees only `"<title>. <genres>"`, so high similarity can come
from a shared title token rather than from anything semantic. Sequels
score well for the wrong reason: "Airplane II" is near "Airplane!"
because of the word, not the humour. The giveaway is a neighbour that
shares a token but nothing else.

Usage:
    python scripts/check_vector_neighbours.py
    python scripts/check_vector_neighbours.py --k 8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moviepulse.db.mongo import movies_collection  # noqa: E402
from moviepulse.vector.search import index_exists, similar_movies  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"

PROBES = [
    "Die Hard (1988)",
    "Toy Story (1995)",
    "Alien (1979)",
    "Godfather, The (1972)",
    "Airplane! (1980)",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    if not index_exists():
        print("No vector index. Run scripts/create_vector_index.py first.", file=sys.stderr)
        return 1

    coll = movies_collection()
    enriched = coll.count_documents({"embeddingHasOverview": True})
    total = coll.count_documents({})

    print(f"Embeddings built from plot text: {enriched:,}/{total:,}")
    if enriched == 0:
        print("None of these embeddings include plot text — neighbours below reflect")
        print("title wording and genre only, and are NOT semantic similarity.\n")

    report = {"embeddings_with_overview": enriched, "catalog": total, "probes": []}

    for title in PROBES:
        doc = coll.find_one({"title": title}, {"movieId": 1, "genres": 1})
        if not doc:
            print(f"{title}: not in catalog")
            continue

        neighbours = similar_movies(doc["movieId"], k=args.k)
        print(f"\n{title}  [{'|'.join(doc.get('genres') or [])}]")
        for n in neighbours:
            print(f"   {n['score']:.3f}  {n['title']:<45} [{'|'.join(n.get('genres') or [])}]")

        report["probes"].append(
            {
                "title": title,
                "genres": doc.get("genres") or [],
                "neighbours": [
                    {"title": n["title"], "score": round(float(n["score"]), 4), "genres": n.get("genres") or []}
                    for n in neighbours
                ],
            }
        )

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "vector_neighbour_check.json").write_text(json.dumps(report, indent=2))
    print(f"\nWrote {RESULTS_DIR / 'vector_neighbour_check.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
