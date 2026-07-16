"""Pydantic request/response models for the API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class RecommendationItem(BaseModel):
    movie_id: int = Field(..., description="Original MovieLens movie ID")
    title: str
    genres: str
    score: float = Field(..., description="Predicted rating from the hybrid model, in [1, 5]")
    rank: int


class RecommendationResponse(BaseModel):
    user_id: int
    top_n: int
    recommendations: list[RecommendationItem]
    cached: bool = Field(..., description="Whether this response was served from the Redis cache")
    latency_ms: float


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool
    redis_connected: bool
    n_users: int
    n_movies: int
