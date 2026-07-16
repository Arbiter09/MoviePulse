"""API tests using a fake AppState so they don't require a live Postgres
connection or a trained model artifact on disk — just the routing,
validation, and response-shaping logic in routes.py."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from moviepulse.api.routes import router
from moviepulse.api.state import MovieMeta
from moviepulse.models.base import BaseRecommender


class _FakeModel(BaseRecommender):
    def __init__(self) -> None:
        self.n_users = 3
        self.n_movies = 4
        self._seen = {0: np.array([1])}

    def fit(self, train_df, n_users, n_movies):
        return self

    def predict(self, user_idx, movie_idx):
        return np.array([4.5] * len(user_idx))

    def seen_items(self, user_idx: int) -> np.ndarray:
        return self._seen.get(user_idx, np.array([], dtype=int))

    def predict_scores_for_user(self, user_idx: int) -> np.ndarray:
        # movie 2 always scores highest, to make ranking deterministic.
        return np.array([1.0, 2.0, 5.0, 3.0])


class _FakeCache:
    """In-memory stand-in for RecommendationCache, so routes tests don't
    need a live Redis connection."""

    def __init__(self) -> None:
        self._store: dict[tuple[int, int], list[dict]] = {}
        self.set_calls = 0

    def get(self, user_id: int, top_n: int):
        return self._store.get((user_id, top_n))

    def set(self, user_id: int, top_n: int, recommendations) -> None:
        self._store[(user_id, top_n)] = recommendations
        self.set_calls += 1

    def ping(self) -> bool:
        return True


class _FakeAppState:
    def __init__(self) -> None:
        self.model = _FakeModel()
        self.cache = _FakeCache()
        self.user_id_to_idx = {101: 0, 102: 1}
        self.movie_idx_to_meta = {
            0: MovieMeta(movie_id=10, movie_idx=0, title="Movie A", genres="Comedy"),
            1: MovieMeta(movie_id=11, movie_idx=1, title="Movie B", genres="Drama"),
            2: MovieMeta(movie_id=12, movie_idx=2, title="Movie C", genres="Action"),
            3: MovieMeta(movie_id=13, movie_idx=3, title="Movie D", genres="Horror"),
        }
        self.settings = None


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.state.moviepulse = _FakeAppState()
    return TestClient(app)


def test_health_endpoint(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["n_users"] == 3
    assert body["n_movies"] == 4


def test_recommendations_happy_path(client: TestClient):
    resp = client.get("/recommendations/101?top_n=2")
    assert resp.status_code == 200
    body = resp.json()
    assert body["user_id"] == 101
    assert body["top_n"] == 2
    assert len(body["recommendations"]) == 2
    # movie_idx 2 (highest score) should rank first, movie_idx 1 excluded (seen)
    assert body["recommendations"][0]["movie_id"] == 12
    assert body["recommendations"][0]["rank"] == 1
    assert body["cached"] is False
    assert body["latency_ms"] >= 0


def test_recommendations_excludes_seen_items(client: TestClient):
    resp = client.get("/recommendations/101?top_n=4")
    movie_ids = [item["movie_id"] for item in resp.json()["recommendations"]]
    assert 11 not in movie_ids  # movie_idx 1 was "seen" by user 101 (idx 0)


def test_recommendations_unknown_user_returns_404(client: TestClient):
    resp = client.get("/recommendations/999999")
    assert resp.status_code == 404


@pytest.mark.parametrize("top_n", [0, 101, -1])
def test_recommendations_rejects_invalid_top_n(client: TestClient, top_n):
    resp = client.get(f"/recommendations/101?top_n={top_n}")
    assert resp.status_code == 400


def test_root_endpoint_not_registered_on_bare_router(client: TestClient):
    # "/" is defined on the app in main.py, not the router under test here.
    resp = client.get("/")
    assert resp.status_code == 404


def test_recommendations_are_cached_after_first_request(client: TestClient):
    app_state: _FakeAppState = client.app.state.moviepulse
    assert app_state.cache.set_calls == 0

    first = client.get("/recommendations/101?top_n=2")
    assert first.json()["cached"] is False
    assert app_state.cache.set_calls == 1

    second = client.get("/recommendations/101?top_n=2")
    assert second.json()["cached"] is True
    # cached response body (minus cached flag/latency) matches the original
    assert second.json()["recommendations"] == first.json()["recommendations"]
    # set() should not be called again on a cache hit
    assert app_state.cache.set_calls == 1
