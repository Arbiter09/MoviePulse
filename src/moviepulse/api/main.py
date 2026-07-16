"""FastAPI application entry point.

Run locally with:
    uvicorn moviepulse.api.main:app --reload

The trained model, DB-backed ID/metadata lookups, and Redis client are
all loaded once at startup (see `lifespan` below) rather than per
request.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from moviepulse.api.routes import router
from moviepulse.api.state import build_app_state


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.moviepulse = build_app_state()
    yield


app = FastAPI(
    title="MoviePulse",
    description="Hybrid movie recommendation engine (ALS + content-based) serving layer.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "MoviePulse", "docs": "/docs"}
