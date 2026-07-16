"""Redis-backed cache for precomputed top-N recommendation lists.

Keyed by `(user_id, top_n, model_version)` so a change to either the
requested list length or the deployed model can't silently serve stale
recommendations shaped for a different request.
"""

from __future__ import annotations

import json
from typing import Any

import redis


class RecommendationCache:
    def __init__(self, client: "redis.Redis", ttl_seconds: int = 86400, model_version: str = "v1") -> None:
        self.client = client
        self.ttl_seconds = ttl_seconds
        self.model_version = model_version

    def _key(self, user_id: int, top_n: int) -> str:
        return f"moviepulse:recs:{self.model_version}:user:{user_id}:top:{top_n}"

    def get(self, user_id: int, top_n: int) -> list[dict[str, Any]] | None:
        raw = self.client.get(self._key(user_id, top_n))
        if raw is None:
            return None
        return json.loads(raw)

    def set(self, user_id: int, top_n: int, recommendations: list[dict[str, Any]]) -> None:
        key = self._key(user_id, top_n)
        self.client.set(key, json.dumps(recommendations), ex=self.ttl_seconds)

    def invalidate(self, user_id: int, top_n: int | None = None) -> None:
        if top_n is not None:
            self.client.delete(self._key(user_id, top_n))
            return
        pattern = f"moviepulse:recs:{self.model_version}:user:{user_id}:top:*"
        keys = list(self.client.scan_iter(match=pattern))
        if keys:
            self.client.delete(*keys)

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except redis.RedisError:
            return False
