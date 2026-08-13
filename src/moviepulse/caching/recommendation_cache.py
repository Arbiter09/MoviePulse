"""Redis-backed cache for precomputed top-N recommendation lists.

Keys are `rec:{user_id}:{top_n}:{model_version}`, so neither a change to
the requested list length nor a redeployed model can serve a list shaped
for a different request.

Version cutover
---------------
The model version is *not* baked into the reading client. It is held in a
single Redis pointer key, `moviepulse:current_model_version`, and the API
resolves it per request. The nightly batch writes every user's list under
the new version first and flips the pointer only once that write has
finished, so a retrain that is half-written — or that fails partway — is
invisible to traffic. Readers see the old version until the instant the
pointer moves, and the new one immediately after; there is no window in
which some users are served a new model and others an old one.

`CURRENT_VERSION_KEY` is deliberately not namespaced under `rec:` so a
`rec:*` scan during cleanup cannot delete the pointer.
"""

from __future__ import annotations

import json
from typing import Any

import redis

CURRENT_VERSION_KEY = "moviepulse:current_model_version"


def rec_key(user_id: int, top_n: int, model_version: str) -> str:
    """The one place the cache key format is defined."""
    return f"rec:{user_id}:{top_n}:{model_version}"


class RecommendationCache:
    def __init__(
        self,
        client: "redis.Redis",
        ttl_seconds: int = 86400,
        model_version: str | None = None,
        fallback_version: str | None = None,
    ) -> None:
        """
        model_version
            Pin the cache to one version, ignoring the pointer. Used by the
            batch writer, which must write to a version that is not yet
            live.
        fallback_version
            Used by readers only when no version has been published yet, so
            a freshly deployed API can still cache write-through results
            before the first batch run.
        """
        self.client = client
        self.ttl_seconds = ttl_seconds
        self._pinned_version = model_version
        self._fallback_version = fallback_version

    @property
    def model_version(self) -> str | None:
        """The version reads and writes resolve to, right now."""
        if self._pinned_version is not None:
            return self._pinned_version
        return self.current_version() or self._fallback_version

    def current_version(self) -> str | None:
        """The model version currently live, or None if none published."""
        value = self.client.get(CURRENT_VERSION_KEY)
        if value is None:
            return None
        return value.decode() if isinstance(value, bytes) else str(value)

    def publish_version(self, model_version: str) -> None:
        """Make a version live. This is the cutover."""
        self.client.set(CURRENT_VERSION_KEY, model_version)

    def _key(self, user_id: int, top_n: int, model_version: str | None = None) -> str | None:
        version = model_version or self.model_version
        if version is None:
            return None
        return rec_key(user_id, top_n, version)

    def get(self, user_id: int, top_n: int) -> list[dict[str, Any]] | None:
        key = self._key(user_id, top_n)
        if key is None:
            # No version published yet — treat as a miss rather than
            # guessing, so the API falls back to scoring the model.
            return None
        raw = self.client.get(key)
        if raw is None:
            return None
        return json.loads(raw)

    def set(
        self,
        user_id: int,
        top_n: int,
        recommendations: list[dict[str, Any]],
        model_version: str | None = None,
    ) -> None:
        key = self._key(user_id, top_n, model_version)
        if key is None:
            raise ValueError("Cannot write to the cache without a model version.")
        self.client.set(key, json.dumps(recommendations), ex=self.ttl_seconds)

    def invalidate(self, user_id: int, top_n: int | None = None, model_version: str | None = None) -> None:
        version = model_version or self.model_version
        if version is None:
            return
        if top_n is not None:
            self.client.delete(rec_key(user_id, top_n, version))
            return
        pattern = f"rec:{user_id}:*:{version}"
        keys = list(self.client.scan_iter(match=pattern))
        if keys:
            self.client.delete(*keys)

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except redis.RedisError:
            return False
