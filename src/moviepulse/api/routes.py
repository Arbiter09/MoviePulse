"""API routes: recommendations and health check."""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, Request

from moviepulse.api.schemas import HealthResponse, RecommendationItem, RecommendationResponse
from moviepulse.api.state import AppState

router = APIRouter()


def _get_state(request: Request) -> AppState:
    return request.app.state.moviepulse


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    state = _get_state(request)
    return HealthResponse(
        status="ok",
        model_loaded=state.model is not None,
        redis_connected=state.cache.ping(),
        n_users=state.model.n_users,
        n_movies=state.model.n_movies,
    )


@router.get("/recommendations/{user_id}", response_model=RecommendationResponse)
def get_recommendations(request: Request, user_id: int, top_n: int = 10) -> RecommendationResponse:
    if top_n < 1 or top_n > 100:
        raise HTTPException(status_code=400, detail="top_n must be between 1 and 100")

    state = _get_state(request)
    t0 = time.perf_counter()

    user_idx = state.user_id_to_idx.get(user_id)
    if user_idx is None:
        raise HTTPException(status_code=404, detail=f"Unknown user_id: {user_id}")

    cached = state.cache.get(user_id, top_n)
    if cached is not None:
        latency_ms = (time.perf_counter() - t0) * 1000
        return RecommendationResponse(
            user_id=user_id,
            top_n=top_n,
            recommendations=[RecommendationItem(**item) for item in cached],
            cached=True,
            latency_ms=latency_ms,
        )

    seen = state.model.seen_items(user_idx)
    recs = state.model.recommend(user_idx, top_n=top_n, exclude_movie_idx=seen)

    items: list[RecommendationItem] = []
    for rank, (movie_idx, score) in enumerate(recs, start=1):
        meta = state.movie_idx_to_meta.get(movie_idx)
        if meta is None:
            continue
        items.append(
            RecommendationItem(movie_id=meta.movie_id, title=meta.title, genres=meta.genres, score=score, rank=rank)
        )

    state.cache.set(user_id, top_n, [item.model_dump() for item in items])

    latency_ms = (time.perf_counter() - t0) * 1000
    return RecommendationResponse(
        user_id=user_id, top_n=top_n, recommendations=items, cached=False, latency_ms=latency_ms
    )
